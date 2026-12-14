#include "model/StepCosts.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <iomanip>
#include <iterator>
#include <optional>
#include <queue>
#include <sstream>
#include <stdexcept>

namespace splash::model {
namespace {

// A step of each rows T over `chances.size()` lanes of up to `cap` rows a
// lane, each lane's chances its first cap - 1 (which its tree took in
// order): T's expected accepted tokens, its anchors and its T - lanes
// largest chances, expected[T - lanes]; and the most rows a lane of it
// holds, its anchor and its chances among them, widest[T - lanes].
struct Pool final {
  static constexpr size_t kMaxEntries = StepCosts::kLanes * StepCosts::kWideCap + 1;
  std::array<double, kMaxEntries> expected{};
  std::array<uint32_t, kMaxEntries> widest{};
  // Its passes over history, the sum over lanes of a lane's history in
  // thousands of tokens times the passes its rows take (`contexts` given).
  std::array<double, kMaxEntries> passes{};
  uint32_t size = 0;
};

// The passes a lane of `rows` rows takes, a pass a draft's block of rows.
uint32_t passesOf(uint32_t rows) { return (rows + StepCosts::kNarrowCap - 1) / StepCosts::kNarrowCap; }

const Pool &poolOf(std::span<const std::span<const float>> chances, uint32_t cap,
                   std::span<const uint64_t> contexts = {}) {
  const auto history = [&](size_t lane) { return lane < contexts.size() ? double(contexts[lane]) / 1000.0 : 0.0; };
  double anchors = 0.0;
  for (size_t lane = 0; lane < chances.size(); ++lane)
    anchors += history(lane);
  thread_local Pool pool;
  pool.expected[0] = double(chances.size());
  pool.widest[0] = 1;
  pool.passes[0] = anchors;
  pool.size = 1;
  std::array<uint32_t, StepCosts::kLanes> held{};
  std::fill_n(held.begin(), chances.size(), 1U);
  struct Entry {
    float chance;
    uint32_t held;
    uint32_t lane;
    bool operator<(const Entry &other) const noexcept {
      // Max-heap: higher chance first, then fewer held rows, then earlier lane.
      if (chance != other.chance) return chance < other.chance;
      if (held != other.held) return held > other.held;
      return lane > other.lane;
    }
  };
  thread_local std::vector<Entry> heapStorage;
  heapStorage.clear();
  heapStorage.reserve(chances.size());
  for (size_t lane = 0; lane < chances.size(); ++lane) {
    if (1U < std::min<size_t>(chances[lane].size() + 1, cap))
      heapStorage.push_back({chances[lane][0], 1U, static_cast<uint32_t>(lane)});
  }
  std::make_heap(heapStorage.begin(), heapStorage.end());
  while (!heapStorage.empty()) {
    std::pop_heap(heapStorage.begin(), heapStorage.end());
    const Entry top = heapStorage.back();
    heapStorage.pop_back();
    const uint32_t prevSize = pool.size;
    pool.expected[prevSize] = pool.expected[prevSize - 1] + std::clamp(double(top.chance), 0.0, 1.0);
    const uint32_t nowHeld = ++held[top.lane];
    pool.widest[prevSize] = std::max(pool.widest[prevSize - 1], nowHeld);
    pool.passes[prevSize] = pool.passes[prevSize - 1] +
                            (passesOf(nowHeld) - passesOf(nowHeld - 1)) * history(top.lane);
    ++pool.size;
    if (nowHeld < std::min<size_t>(chances[top.lane].size() + 1, cap)) {
      heapStorage.push_back({chances[top.lane][nowHeld - 1], nowHeld, top.lane});
      std::push_heap(heapStorage.begin(), heapStorage.end());
    }
  }
  return pool;
}

} // namespace

namespace {

// The same classes for every lane count.
std::array<std::vector<uint32_t>, SPLASH_MAXIMUM_BATCH_WIDTH> everyLane(std::span<const uint32_t> classes) {
  std::array<std::vector<uint32_t>, SPLASH_MAXIMUM_BATCH_WIDTH> each;
  each.fill({classes.begin(), classes.end()});
  return each;
}

// Throws unless each lane count's classes start a step of one row and rise.
void requireClasses(std::span<const std::vector<uint32_t>, SPLASH_MAXIMUM_BATCH_WIDTH> classes) {
  for (const std::vector<uint32_t> &each : classes)
    if (each.empty() || each.front() != 1 || !std::ranges::is_sorted(each))
      throw std::invalid_argument("invalid step classes");
}

} // namespace

StepCosts::StepCosts(std::span<const uint32_t> classes, uint32_t mostRows, bool rising, uint32_t maxLanes)
    : StepCosts(everyLane(classes), mostRows, rising, maxLanes) {}

StepCosts::StepCosts(std::span<const std::vector<uint32_t>, kLanes> classesOf, uint32_t mostRows, bool rising,
                     uint32_t maxLanes) {
  requireClasses(classesOf);
  if (!mostRows || !maxLanes || maxLanes > kLanes)
    throw std::invalid_argument("invalid step classes");
  for (uint32_t lanes = 1; lanes <= maxLanes; ++lanes) {
    const std::vector<uint32_t> &classes = classesOf[lanes - 1];
    std::vector<Point> &points = tables_[lanes - 1];
    // The narrow cap's last step: a draft's block a lane, or the most rows
    // where they hold less (the tables of more lanes than a runtime of few
    // runs, whose steps hold its most rows), where the wide cap's point is
    // measured too.
    const uint32_t most = std::min(lanes * kWideCap, mostRows), narrow = std::min(lanes * kNarrowCap, most);
    if (most <= lanes)
      throw std::invalid_argument("a step's most rows hold nothing past its lanes' anchors");
    // A class starts where the kernels change and where the cap does.
    const uint32_t compactCap = lanes >= 448u ? 2u : lanes >= 192u ? 4u : 0u;
    const uint32_t compact = compactCap && lanes * compactCap < narrow ? lanes * compactCap : 0u;
    std::vector<uint32_t> starts(classes.begin(), classes.end());
    if (compact)
      starts.push_back(compact + 1);
    starts.push_back(narrow + 1);
    std::ranges::sort(starts);
    const auto [end, last] = std::ranges::unique(starts);
    starts.erase(end, last);
    for (size_t i = 0; i < starts.size(); ++i) {
      const uint32_t first = std::max(starts[i], lanes);
      const uint32_t lastRow = std::min(i + 1 < starts.size() ? starts[i + 1] - 1 : most, most);
      // A class of the anchors alone yields a token a lane: the next class
      // beats it wherever a lane's best row has a chance of a few percent.
      if (first > lastRow || lastRow == lanes)
        continue;
      const uint32_t cap = lastRow <= narrow ? (compact && lastRow <= compact ? compactCap : kNarrowCap) : kWideCap;
      if (rising && first < lastRow) {
        points.push_back({.first = first, .last = first, .cap = cap});
        points.push_back({.first = first + 1, .last = lastRow, .cap = cap, .rises = true});
      } else {
        points.push_back({.first = first, .last = lastRow, .cap = cap});
      }
    }
    // What the wide cap adds to a step of a draft's block a lane, where a
    // lane takes more than a draft's block: from two lanes, after the narrow
    // cap's point there.
    const auto atNarrow = std::ranges::find(points, narrow, &Point::last);
    if (lanes > 1 && atNarrow != points.end())
      points.insert(atNarrow + 1, {.first = narrow, .last = narrow, .cap = kWideCap});
  }
}

std::vector<StepCosts::Point> &StepCosts::table(uint32_t lanes) {
  if (!lanes || lanes > kLanes)
    throw std::invalid_argument("invalid step lane count");
  return tables_[lanes - 1];
}

const std::vector<StepCosts::Point> &StepCosts::table(uint32_t lanes) const {
  if (!lanes || lanes > kLanes)
    throw std::invalid_argument("invalid step lane count");
  return tables_[lanes - 1];
}

std::span<const StepCosts::Point> StepCosts::points(uint32_t lanes) const { return table(lanes); }

std::vector<ops::StepRows> StepCosts::steps(uint32_t lanes) const {
  std::vector<ops::StepRows> steps;
  for (const Point &point : table(lanes))
    steps.push_back({lanes, point.last, point.cap});
  return steps;
}

uint32_t StepCosts::lanePages(size_t points) {
  return static_cast<uint32_t>((1 + (points + 1) * kWideCap + SPLASH_TARGET_KV_BLOCK_TOKENS - 1) /
                               SPLASH_TARGET_KV_BLOCK_TOKENS);
}

void StepCosts::requireRunway(uint32_t first, uint32_t runway, uint32_t lanes) const {
  for (uint32_t count = 1; count <= lanes; ++count)
    if (first + count * lanePages(table(count).size()) > runway)
      throw std::logic_error("a lane count's step costs take more pages than the startup runway");
}

namespace {

double median(std::vector<double> times) {
  std::ranges::sort(times);
  const size_t half = times.size() / 2;
  return times.size() % 2 ? times[half] : 0.5 * (times[half - 1] + times[half]);
}

bool timed(double ms) { return std::isfinite(ms) && ms > 0.0; }

} // namespace

void StepCosts::measure(uint32_t lanes, std::span<const std::vector<double>> replays) {
  std::vector<Point> &points = table(lanes);
  if (replays.empty() || std::ranges::any_of(replays, [&](const std::vector<double> &replay) {
        return replay.size() != points.size() ||
               !std::ranges::all_of(replay, timed);
      }))
    throw std::invalid_argument("invalid step replays");
  for (size_t point = 0; point < points.size(); ++point) {
    std::vector<double> times;
    for (const std::vector<double> &replay : replays)
      times.push_back(replay[point]);
    points[point].milliseconds = median(std::move(times));
  }
}

void StepCosts::interpolate(uint32_t lanes, uint32_t lo, uint32_t hi) {
  if (!lo || lo >= lanes || lanes >= hi || hi > kLanes || !measured(lo) || !measured(hi))
    throw std::invalid_argument("invalid step interpolation bounds");
  std::vector<Point> &points = table(lanes);
  const double alpha = double(lanes - lo) / double(hi - lo);
  const uint32_t loMax = table(lo).back().last;
  const uint32_t hiMax = table(hi).back().last;
  for (Point &point : points) {
    const uint32_t loRows = std::clamp(point.last, lo, loMax);
    const uint32_t hiRows = std::clamp(point.last, hi, hiMax);
    const double loMs = price(lo, loRows, point.cap);
    const double hiMs = price(hi, hiRows, point.cap);
    point.milliseconds = loMs + alpha * (hiMs - loMs);
  }
}

double StepCosts::level(uint32_t lanes, std::span<const double> replays) const {
  if (!measured(lanes) || replays.empty() || !std::ranges::all_of(replays, timed))
    throw std::invalid_argument("invalid level check");
  return table(lanes).back().milliseconds / median({replays.begin(), replays.end()});
}

void StepCosts::forget() {
  for (std::vector<Point> &points : tables_)
    for (Point &point : points) point.milliseconds = 0.0;
}

std::string StepCosts::text(uint32_t lanes) const {
  if (!measured(lanes))
    throw std::logic_error("an unmeasured lane count has no costs to keep");
  std::ostringstream line;
  line << std::setprecision(9);
  const char *separator = "";
  for (const Point &point : table(lanes)) {
    line << separator << point.last << ':' << point.cap << ':' << point.milliseconds;
    separator = " ";
  }
  return line.str();
}

void StepCosts::recall(uint32_t lanes, std::string_view line) {
  std::vector<Point> &points = table(lanes);
  std::istringstream text{std::string(line)};
  std::vector<double> costs;
  for (const Point &point : points) {
    uint32_t last = 0, cap = 0;
    double milliseconds = 0.0;
    char colon = 0, second = 0;
    if (!(text >> last >> colon >> cap >> second >> milliseconds) || colon != ':' || second != ':' ||
        last != point.last || cap != point.cap || !std::isfinite(milliseconds) || milliseconds <= 0.0)
      return;
    costs.push_back(milliseconds);
  }
  if (!(text >> std::ws).eof())
    return;
  for (size_t point = 0; point < points.size(); ++point)
    points[point].milliseconds = costs[point];
}

ops::StepRows StepCosts::block(std::span<const uint32_t> holds) {
  uint32_t maxHeld = 0;
  ops::StepRows step{.lanes = uint32_t(holds.size()), .rows = 0, .laneCap = kNarrowCap};
  for (const uint32_t held : holds) {
    const uint32_t clamped = std::min(held, kNarrowCap);
    maxHeld = std::max(maxHeld, clamped);
    step.rows += clamped;
  }
  if (step.lanes >= 448u && maxHeld <= 2u)
    step.laneCap = 2u;
  else if (step.lanes >= 192u && maxHeld <= 4u)
    step.laneCap = 4u;
  ops::requireStepRows(step);
  return step;
}

ops::StepRows StepCosts::forced(uint32_t lanes, uint32_t rows, std::optional<uint32_t> laneCap) {
  const uint32_t clamped = std::clamp(rows, lanes, lanes * laneCap.value_or(kWideCap));
  const uint32_t cap = laneCap.value_or(
      (lanes >= 448u && clamped <= uint64_t{2u} * lanes) ? 2u
      : (lanes >= 192u && clamped <= uint64_t{4u} * lanes) ? 4u
                                                           : ops::verifyLaneCap(clamped, lanes));
  return {lanes, clamped, cap};
}

bool StepCosts::measured(uint32_t lanes) const {
  const std::vector<Point> &points = table(lanes);
  return !points.empty() && std::ranges::all_of(points, [](const Point &point) { return point.milliseconds > 0.0; });
}

double StepCosts::price(uint32_t lanes, uint32_t rows, uint32_t cap) const {
  const std::vector<Point> &points = table(lanes);
  const uint32_t narrow = std::min(lanes * kNarrowCap, points.back().last);
  // What the wide cap adds at a draft's block a lane (or the most rows), which a narrow class's
  // step at the wide cap adds to its point (none at one lane, whose narrow
  // steps hold no lane past the narrow cap). The wide cap runs the narrow
  // cap's kernels over more rows a lane, so it adds no less than none: a
  // measurement below that is noise (Qwen3.6-35B-A3B's three lanes, -0.4%).
  const auto atNarrow = [&](uint32_t c) {
    return std::ranges::find_if(points, [&](const Point &p) { return p.last == narrow && p.cap == c; });
  };
  const double wider = atNarrow(kWideCap) == points.end()
                           ? 0.0
                           : std::max(atNarrow(kWideCap)->milliseconds - atNarrow(kNarrowCap)->milliseconds, 0.0);
  // The anchors alone, a class no table measures, cost at most the lowest
  // point.
  if (rows <= lanes)
    return points.front().milliseconds;
  auto point = points.begin();
  while (point != points.end() && point->last < rows)
    ++point;
  if (point == points.end())
    throw std::invalid_argument("a step of more rows than its lane count's table");
  // A rising class's step costs the line from its first rows' point.
  const double atRows = point->rises && point != points.begin()
                            ? std::prev(point)->milliseconds +
                                  (point->milliseconds - std::prev(point)->milliseconds) *
                                      (double(rows) - std::prev(point)->last) / (point->last - std::prev(point)->last)
                            : point->milliseconds;
  return atRows + (cap > point->cap ? wider : 0.0);
}

void StepCosts::observeContext(const ops::StepRows &step, std::span<const uint32_t> laneRows,
                               std::span<const uint64_t> contexts, double milliseconds) {
  if (!std::isfinite(milliseconds) || milliseconds <= 0.0 || laneRows.size() != step.lanes ||
      contexts.size() != step.lanes)
    throw std::invalid_argument("invalid step sample");
  if (!measured(step.lanes))
    return;
  double passes = 0.0;
  for (size_t lane = 0; lane < step.lanes; ++lane)
    passes += passesOf(std::max(laneRows[lane], 1U)) * double(contexts[lane]) / 1000.0;
  // A stall counts at twice the cycle's predicted cost, as 1.6.2's line
  // counted one: dropped, every cycle at a history whose passes the table
  // lacks would read as a stall from a k of none, which would never learn.
  const double table = price(step.lanes, step.rows, step.laneCap);
  const double wall = std::min(milliseconds, 2.0 * (table + perPass_ * passes));
  passesTimesExcess_ = kContextDecay * passesTimesExcess_ + passes * (wall - table);
  passesSquared_ = kContextDecay * passesSquared_ + passes * passes;
  perPass_ = passesSquared_ > 0.0 ? std::max(passesTimesExcess_ / passesSquared_, 0.0) : 0.0;
}

StepCosts::Choice StepCosts::choose(std::span<const std::span<const float>> chances,
                                    std::span<const uint64_t> contexts) const {
  const auto lanes = static_cast<uint32_t>(chances.size());
  const std::vector<Point> &points = table(lanes);
  if (!measured(lanes)) {
    // A draft's block a lane at the narrow cap, --verify-rows all's step, as
    // far as the lanes' chances fill it.
    const Pool &block = poolOf(chances, kNarrowCap);
    const uint32_t rows = std::min(lanes - 1 + block.size, points.back().last);
    return {.step = {lanes, rows, kNarrowCap}, .expected = block.expected[rows - lanes]};
  }
  const Pool &pool = poolOf(chances, kWideCap, contexts);
  // The most rows the lanes' chances fill.
  const uint32_t bound = lanes - 1 + pool.size;
  // Precompute the wide-cap surcharge once for this lane count instead of
  // rescanning `points` on every candidate row count.
  const uint32_t narrow = std::min(lanes * kNarrowCap, points.back().last);
  const auto atNarrow = [&](uint32_t c) {
    return std::ranges::find_if(points, [&](const Point &p) { return p.last == narrow && p.cap == c; });
  };
  const double wider = atNarrow(kWideCap) == points.end()
                           ? 0.0
                           : std::max(atNarrow(kWideCap)->milliseconds - atNarrow(kNarrowCap)->milliseconds, 0.0);
  // A step of `rows` rows takes the wide cap where a lane of it holds more
  // than a draft's block.
  const auto capOf = [&](uint32_t rows) {
    const uint32_t w = pool.widest[rows - lanes];
    return w > kNarrowCap ? kWideCap
           : (lanes >= 448u && w <= 2u) ? 2u
           : (lanes >= 192u && w <= 4u) ? 4u
                                        : kNarrowCap;
  };
  // Every step the chances fill, at its price and its passes over history.
  Choice best{.step = {lanes, lanes, capOf(lanes)},
              .expected = double(lanes),
              .milliseconds = points.front().milliseconds + perPass_ * pool.passes[0]};
  size_t pointIndex = 0;
  const uint32_t maxRows = std::min(bound, points.back().last);
  for (uint32_t rows = lanes + 1; rows <= maxRows; ++rows) {
    while (points[pointIndex].last < rows)
      ++pointIndex;
    const Point &point = points[pointIndex];
    const double atRows = point.rises && pointIndex > 0
                              ? points[pointIndex - 1].milliseconds +
                                    (point.milliseconds - points[pointIndex - 1].milliseconds) *
                                        (double(rows) - points[pointIndex - 1].last) /
                                        (point.last - points[pointIndex - 1].last)
                              : point.milliseconds;
    const uint32_t cap = capOf(rows);
    const double milliseconds = atRows + (cap > point.cap ? wider : 0.0) + perPass_ * pool.passes[rows - lanes];
    if (pool.expected[rows - lanes] / milliseconds > best.expected / best.milliseconds)
      best = {.step = {lanes, rows, cap}, .expected = pool.expected[rows - lanes], .milliseconds = milliseconds};
  }
  return best;
}

namespace {

// A cycle's cost at 1, 2, 4 and 8 rows a lane, for one to eight lanes
// (every row costs 1): the mean shape of Qwen3.8-Flash-Next's cycles
// (resident and with 12 GB of experts) and Qwen3.6-35B-A3B's (resident and
// with 4 GB), 1.6.2's seed, which measured one to four lanes; five to eight
// take four lanes' shape until their own cycles move the line.
constexpr std::array<std::array<double, 4>, CostLine::kLanes> kSeed{{
    {0.60, 0.69, 0.85, 1.0},
    {0.50, 0.58, 0.74, 1.0},
    {0.45, 0.52, 0.70, 1.0},
    {0.40, 0.47, 0.67, 1.0},
    {0.40, 0.47, 0.67, 1.0},
    {0.40, 0.47, 0.67, 1.0},
    {0.40, 0.47, 0.67, 1.0},
    {0.40, 0.47, 0.67, 1.0},
}};

} // namespace

CostLine::CostLine(std::span<const uint32_t> classes) : CostLine(everyLane(classes)) {}

CostLine::CostLine(std::span<const std::vector<uint32_t>, kLanes> classes) {
  requireClasses(classes);
  std::ranges::copy(classes, classes_.begin());
}

double CostLine::seed(uint32_t lanes, uint32_t rows) {
  if (!lanes || lanes > kLanes || rows < lanes || rows > lanes * kBlockRows)
    throw std::invalid_argument("invalid cost line rows");
  const double perLane = double(rows) / lanes;
  const std::array<double, 4> knots{1.0, 2.0, 4.0, 8.0};
  const std::array<double, 4> &shape = kSeed[lanes - 1];
  uint32_t upper = 1;
  while (upper < 3 && perLane > knots[upper])
    ++upper;
  const double t = (perLane - knots[upper - 1]) / (knots[upper] - knots[upper - 1]);
  return shape[upper - 1] + t * (shape[upper] - shape[upper - 1]);
}

double CostLine::seedSlope(uint32_t lanes) {
  const uint32_t first = lanes, last = lanes * kBlockRows;
  return (seed(lanes, last) - seed(lanes, first)) / double(last - first);
}

const CostLine::Cost &CostLine::table(uint32_t lanes, bool constrained) const {
  if (!lanes || lanes > kLanes)
    throw std::invalid_argument("invalid cost line lane count");
  return tables_[constrained ? 1 : 0][lanes - 1];
}

std::optional<std::pair<double, double>> CostLine::line(uint32_t lanes, bool constrained) const {
  const Cost &cost = table(lanes, constrained);
  if (cost.weight <= 0.0)
    return std::nullopt;
  const double meanRows = cost.rows / cost.weight, meanTime = cost.time / cost.weight;
  const double spread = std::max(cost.rowsSquared / cost.weight - meanRows * meanRows, 0.0);
  const double covariance = cost.rowsTime / cost.weight - meanRows * meanTime;
  // The seed's slope at the cycles' level, worth kPriorCycles cycles whose
  // rows spread by a row a lane.
  const double priorSlope =
      seedSlope(lanes) * meanTime / seed(lanes, static_cast<uint32_t>(std::lround(meanRows)));
  const double priorSpread = double(lanes) * lanes;
  const double slope = std::max(
      (cost.weight * covariance + kPriorCycles * priorSpread * priorSlope) /
          (cost.weight * spread + kPriorCycles * priorSpread),
      0.0);
  return std::pair{meanTime - slope * meanRows, slope};
}

double CostLine::floor(uint32_t lanes, bool constrained) const {
  const Cost &cost = table(lanes, constrained);
  if (cycles_[constrained ? 1 : 0][lanes - 1] % kExploreCycles == kExploreCycles - 1)
    return 0.0;
  // Before a sample, the seed's slope at the rate of the one cycle whose
  // tokens need none: the anchors alone, a token a lane at the seed's cost of
  // a row a lane.
  const auto fit = line(lanes, constrained);
  if (!fit)
    return seedSlope(lanes) * lanes / seed(lanes, lanes);
  // A cycle of no rows costs no less than nothing, so a row costs at most the
  // cycles' time a row. A slope past that (after a stall, or a cold start at
  // many rows) would put the floor over the cycles' tokens a row, and over 1
  // where they retained every row, which leaves out a forced chain's rows,
  // estimated 1, that the target is certain to accept.
  return std::min(fit->second, cost.time / cost.rows) * cost.tokens / cost.time;
}

StepCosts::Choice CostLine::choose(std::span<const std::span<const float>> chances, std::span<const uint32_t> holds,
                                   bool constrained) const {
  const auto lanes = static_cast<uint32_t>(chances.size());
  const auto floor = static_cast<float>(this->floor(lanes, constrained));
  if (holds.size() != chances.size())
    throw std::invalid_argument("a step's lanes hold no rows of their own");
  // Without a floor, a draft's block a lane.
  StepCosts::Choice choice{.step = StepCosts::block(holds), .floor = floor};
  if (!(floor > 0.0F))
    return choice;
  // The lanes' anchors and their chances the floor passes, no more of a lane
  // than the block gives it, or a draft's block of rows in all where they
  // are fewer, and the last rows of the class that holds them.
  uint32_t passed = 0;
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    const auto above = std::ranges::count_if(chances[lane], [&](float chance) { return chance >= floor; });
    passed += std::min({1 + static_cast<uint32_t>(above), holds[lane], kBlockRows});
  }
  passed = std::max(passed, kBlockRows);
  if (const auto next = std::ranges::upper_bound(classes_[lanes - 1], passed); next != classes_[lanes - 1].end())
    choice.step.rows = std::min(choice.step.rows, *next - 1);
  return choice;
}

void CostLine::observe(uint32_t lanes, bool constrained, uint32_t rows, uint32_t tokens, double milliseconds) {
  static_cast<void>(table(lanes, constrained));
  if (rows < lanes || rows > lanes * kBlockRows || tokens < lanes || tokens > rows || !std::isfinite(milliseconds) ||
      milliseconds <= 0.0)
    throw std::invalid_argument("invalid cost line cycle");
  const size_t policy = constrained ? 1 : 0;
  ++cycles_[policy][lanes - 1];
  Cost &cost = tables_[policy][lanes - 1];
  // A cycle counts at most twice the larger of its line's price and the
  // mean: the mean keeps the bound up where a stall tilted the line to next
  // to nothing, since a bound at the line alone would hold it there, and a
  // cycle the bound cuts still counts, so that costs that step up and stay
  // up move the line.
  double counted = milliseconds;
  if (const auto fit = line(lanes, constrained))
    counted = std::min(counted, 2.0 * std::max(fit->first + fit->second * rows, cost.time / cost.weight));
  cost.weight = kDecay * cost.weight + 1.0;
  cost.rows = kDecay * cost.rows + rows;
  cost.rowsSquared = kDecay * cost.rowsSquared + double(rows) * rows;
  cost.time = kDecay * cost.time + counted;
  cost.rowsTime = kDecay * cost.rowsTime + rows * counted;
  cost.tokens = kDecay * cost.tokens + tokens;
}

} // namespace splash::model
