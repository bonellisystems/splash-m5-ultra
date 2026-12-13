#include "ops/DraftAttention.hpp"

#include "metal/abi/DraftAttention.h"
#include "metal/abi/RoPE.h"
#include "ops/BufferExtent.hpp"
#include "ops/LaneBindings.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace splash::ops {
namespace {

constexpr uint32_t kMaximumLanes = SPLASH_MAXIMUM_BATCH_WIDTH;
constexpr uint32_t kRows = SPLASH_DRAFT_QUERY_ROWS;
// A lane's RoPE rows hold its verify block's positions: its draft's rows take
// the first kRows, and its context commit one per row it retains.
constexpr uint32_t kRopeRows = SPLASH_TARGET_VERIFY_ROWS;
constexpr uint32_t kWindow = SPLASH_DRAFT_SLIDING_WINDOW;
constexpr uint32_t kThreads = metal::CommandGraph::kDefaultThreads;
constexpr uint32_t kWindowThreads = SPLASH_DRAFT_CONTEXT_SIMDGROUPS * 32;
// Each split leaves a partial of its attention rows x (head dimensions + max
// + sum) fp32 values behind the grouped queries.
constexpr uint32_t kMostSplits = SPLASH_DRAFT_ATTENTION_MOST_SPLITS;
constexpr uint64_t kPartialBytes = uint64_t{SPLASH_DRAFT_ATTENTION_ROWS} *
                                   (SPLASH_DRAFT_HEAD_DIMENSION + 2) * sizeof(float);

// Dispatch width of one surrounding phase per lane: one 256-thread group per
// 256 elements and at least one group per whole-group task.
uint32_t phaseGroups(uint64_t elements, uint32_t tasks = 0) {
  return static_cast<uint32_t>(
      std::max<uint64_t>((elements + kThreads - 1) / kThreads, tasks));
}

// One lane's keys, or values, of one layer: the kernels place a position in
// slot position % kWindow of each KV head's ring.
uint64_t ringBytes(DraftAttentionShape shape) {
  return uint64_t{shape.kvHeads} * kWindow * shape.headDimension * 2;
}

// What the context writers read: the key and value rows up to `rows`, the
// key norm and the rows' RoPE tables up to `ropeRows`
// (kernels/common/draft_context_kv.h).
void requireContextInputs(const metal::MetalBuffer &contextKv,
                          const metal::MetalBuffer &keyNorm,
                          const metal::MetalBuffer &ropeCos,
                          const metal::MetalBuffer &ropeSin, uint64_t rows,
                          uint64_t ropeRows, DraftAttentionShape shape) {
  requireBytes(contextKv, rows * (shape.qkvSize - shape.attentionSize) * 2, "draft context K/V");
  requireBytes(keyNorm, uint64_t{shape.headDimension} * 2, "draft key norm");
  const uint64_t ropeBytes = ropeRows * SPLASH_DRAFT_ROPE_PAIRS * 4;
  requireBytes(ropeCos, ropeBytes, "draft RoPE cosine");
  requireBytes(ropeSin, ropeBytes, "draft RoPE sine");
}

// The threadgroups of a context window transfer, one simdgroup per row and
// 64-value group, after checking its buffers.
metal::DispatchSize windowGroups(const metal::MetalBuffer &context, const metal::MetalBuffer &window,
                                 uint32_t rows, uint32_t width) {
  const uint64_t windowBytes = DraftAttention::contextWindowBytes(width);
  if (!rows || rows > kWindow)
    throw std::invalid_argument("a context window holds one ring's rows");
  requireBytes(context, uint64_t{rows} * width * 2, "draft context rows");
  requireBytes(window, windowBytes, "draft context window");
  const uint64_t tasks = uint64_t{rows} * (width / SPLASH_DRAFT_CONTEXT_GROUP);
  return {(tasks + SPLASH_DRAFT_CONTEXT_SIMDGROUPS - 1) / SPLASH_DRAFT_CONTEXT_SIMDGROUPS, 1, 1};
}

void requireLanes(uint32_t lanes) {
  if (!lanes || lanes > kMaximumLanes)
    throw std::invalid_argument("invalid draft batch width");
}

// A draft attention the kernels are built for (metal/abi/DraftAttention.h):
// one of their head pairs, causal or not, over a hidden state of any whole
// number of convolution groups.
// The head pairs the draft kernels are compiled for (SPLASH_DRAFT_HEAD_PAIRS)
// and their kernels' name suffixes: a pair's, and its context writers', which
// read the KV heads alone.
struct CompiledDraftHeads final {
  uint32_t queryHeads;
  uint32_t kvHeads;
  std::string_view suffix;
  std::string_view kvSuffix;
};
#define SPLASH_COMPILED_DRAFT_HEADS(q, kv, suffix, kv_suffix) CompiledDraftHeads{q, kv, #suffix, #kv_suffix},
constexpr std::array kCompiledDraftHeads{SPLASH_DRAFT_HEAD_PAIRS(SPLASH_COMPILED_DRAFT_HEADS)};
#undef SPLASH_COMPILED_DRAFT_HEADS

const CompiledDraftHeads *compiledHeads(DraftAttentionShape shape) {
  for (const CompiledDraftHeads &compiled : kCompiledDraftHeads)
    if (compiled.queryHeads == shape.queryHeads && compiled.kvHeads == shape.kvHeads) return &compiled;
  return nullptr;
}

void requireCompiledShape(DraftAttentionShape shape) {
  const DraftAttentionShape compiled{shape.hiddenSize,
                                     draft_dynamic_width(shape.hiddenSize),
                                     draft_qkv_width(shape.queryHeads, shape.kvHeads),
                                     draft_attention_width(shape.queryHeads),
                                     shape.queryHeads,
                                     shape.kvHeads,
                                     SPLASH_DRAFT_HEAD_DIMENSION,
                                     shape.causal};
  if (!shape.hiddenSize || shape.hiddenSize % SPLASH_DRAFT_CONVOLUTION_GROUP ||
      !compiledHeads(shape) || shape != compiled)
    throw std::invalid_argument("unsupported compiled draft attention shape");
}

// A draft kernel's name for the shape: its head pair's suffix, or its KV
// suffix for a context writer (kvOnly); a causal attention core's split adds
// _causal (metal/abi/DraftAttention.h).
std::string kernelName(std::string_view name, DraftAttentionShape shape, bool kvOnly = false) {
  const CompiledDraftHeads &compiled = *compiledHeads(shape);
  return std::string(name) + std::string(kvOnly ? compiled.kvSuffix : compiled.suffix);
}

} // namespace

DraftAttentionWorkspace DraftAttentionPlan::workspace() const noexcept {
  const uint64_t rows = uint64_t{lanes_} * kRows;
  const uint64_t kvBytes = rows * shape_.kvHeads * shape_.headDimension * 2;
  const uint64_t partialBytes =
      uint64_t{lanes_} * draft_query_groups(shape_.queryHeads) * splits_ * kPartialBytes;
  return {rows * shape_.hiddenSize * 2, rows * shape_.qkvSize * 2,
          rows * shape_.attentionSize * 2 + partialBytes, kvBytes, kvBytes};
}

DraftAttentionPlan DraftAttention::plan(DraftAttentionShape shape, uint32_t lanes, uint32_t splits) {
  requireLanes(lanes);
  requireCompiledShape(shape);
  if (!splits || splits > kMostSplits)
    throw std::invalid_argument("a draft attention plan splits a ring into 1 to its tiles");
  return {shape, lanes, splits};
}

void DraftAttention::addConvolution(metal::CommandGraph &graph,
                                    DraftConvolutionBuffers buffers,
                                    const DraftAttentionPlan &plan,
                                    DraftConvolutionStage stage,
                                    uint32_t queryRows) {
  if (queryRows != kRows && queryRows != 4u)
    throw std::invalid_argument("draft convolution supports 4 or 8 query rows");
  // Every stage has a case, so a new one fails -Wswitch here.
  uint32_t finish = 0;
  switch (stage) {
  case DraftConvolutionStage::Prepare:
    break;
  case DraftConvolutionStage::Residual:
    finish = 1;
    break;
  }
  const auto shape = plan.shape();
  const uint32_t groups = phaseGroups(uint64_t{queryRows} * shape.hiddenSize);
  const uint32_t lanes = plan.lanes();
  const uint64_t convBytes = uint64_t{lanes} * queryRows * shape.hiddenSize * 2;
  requireBytes(buffers.input, convBytes, "draft convolution input");
  requireBytes(buffers.output, convBytes, "draft convolution output");
  requireBytes(buffers.residual, convBytes, "draft convolution residual");
  requireBytes(buffers.dynamic, uint64_t{lanes} * queryRows * shape.dynamicSize * 2, "draft dynamic convolution");
  requireBytes(buffers.weights,
               uint64_t{SPLASH_DRAFT_CONVOLUTION_STAGES} * SPLASH_DRAFT_CONVOLUTION_TAPS * shape.hiddenSize * 2,
               "draft convolution weight");
  const DraftConvBatchParams params{finish, shape.hiddenSize};
  graph.add(queryRows == 4u ? "draft_conv_r4" : "draft_conv",
            {std::move(buffers.input), std::move(buffers.dynamic),
             std::move(buffers.weights), std::move(buffers.residual),
             std::move(buffers.output)},
            params, {groups, lanes, 1});
}

void DraftAttention::addPrepare(metal::CommandGraph &graph,
                                DraftPrepareBuffers buffers,
                                const DraftAttentionPlan &plan,
                                uint32_t queryRows) {
  if (queryRows != kRows && queryRows != 4u)
    throw std::invalid_argument("draft attention prepare supports 4 or 8 query rows");
  const auto shape = plan.shape();
  // The prepare kernel copies one element of the value rows per thread and
  // normalizes one (row, head) per group.
  const uint32_t groups = phaseGroups(
      uint64_t{queryRows} * shape.kvHeads * shape.headDimension,
      queryRows * (shape.queryHeads + shape.kvHeads));
  const uint32_t lanes = plan.lanes();
  const uint64_t rows = uint64_t{lanes} * queryRows;
  requireBytes(buffers.qkv, rows * shape.qkvSize * 2, "draft q/k/v");
  requireBytes(buffers.groupedQueries, rows * shape.attentionSize * 2, "draft grouped queries");
  requireBytes(buffers.queryKeys, rows * shape.kvHeads * shape.headDimension * 2, "draft query keys");
  requireBytes(buffers.queryValues, rows * shape.kvHeads * shape.headDimension * 2, "draft query values");
  requireBytes(buffers.queryNorm, uint64_t{shape.headDimension} * 2, "draft query norm");
  requireBytes(buffers.keyNorm, uint64_t{shape.headDimension} * 2, "draft key norm");
  const uint64_t ropeBytes = (uint64_t{lanes - 1} * kRopeRows + queryRows) * SPLASH_DRAFT_ROPE_PAIRS * 4;
  requireBytes(buffers.ropeCos, ropeBytes, "draft RoPE cosine");
  requireBytes(buffers.ropeSin, ropeBytes, "draft RoPE sine");
  graph.add(kernelName("draft_attention_qkv", shape) + (queryRows == 4u ? "_r4" : ""),
            {std::move(buffers.qkv), std::move(buffers.groupedQueries),
             std::move(buffers.queryNorm), std::move(buffers.keyNorm),
             std::move(buffers.ropeCos), std::move(buffers.ropeSin),
             std::move(buffers.queryKeys), std::move(buffers.queryValues)},
            {groups, lanes, 1});
}

void DraftAttention::addDecode(
    metal::CommandGraph &graph, DraftDecodeAttentionBuffers buffers,
    std::span<const uint32_t> cacheLengths, const DraftAttentionPlan &plan,
    uint32_t queryRows) {
  if (queryRows != kRows && queryRows != 4u)
    throw std::invalid_argument("draft attention decode supports 4 or 8 query rows");
  const auto shape = plan.shape();
  if (queryRows == 4u && !shape.causal)
    throw std::invalid_argument("4-row draft attention requires causal attention");
  const uint32_t lanes = plan.lanes();
  if (cacheLengths.size() != lanes ||
      buffers.persistentKeys.size() != kMaximumLanes ||
      buffers.persistentValues.size() != kMaximumLanes)
    throw std::invalid_argument("invalid draft attention geometry");
  const uint64_t rows = uint64_t{lanes} * queryRows;
  const uint64_t attentionM = uint64_t{SPLASH_DRAFT_GROUP_QUERY_HEADS} * queryRows;
  const uint64_t partialBytes = uint64_t{lanes} * draft_query_groups(shape.queryHeads) * plan.splits() *
                                attentionM * (SPLASH_DRAFT_HEAD_DIMENSION + 2) * sizeof(float);
  requireBytes(buffers.groupedQueries, rows * shape.attentionSize * 2 + partialBytes, "draft grouped queries");
  requireBytes(buffers.queryKeys, rows * shape.kvHeads * shape.headDimension * 2, "draft query keys");
  requireBytes(buffers.queryValues, rows * shape.kvHeads * shape.headDimension * 2, "draft query values");
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    if (cacheLengths[lane] > SPLASH_MAXIMUM_CONTEXT_TOKENS)
      throw std::invalid_argument("draft attention cache length exceeds limit");
    requireBytes(buffers.persistentKeys[lane], ringBytes(shape), "draft key ring");
    requireBytes(buffers.persistentValues[lane], ringBytes(shape), "draft value ring");
  }
  DraftAttentionBatchParams params{kWindow, lanes, plan.splits(), {}};
  std::copy(cacheLengths.begin(), cacheLengths.end(),
            std::begin(params.cache_length));
  metal::BufferList bindings{buffers.groupedQueries, buffers.queryKeys, buffers.queryValues};
  // A grid of the query groups, each four query heads of one KV head.
  const uint32_t groups = draft_query_groups(shape.queryHeads);
  const std::string r4 = queryRows == 4u ? "_r4" : "";
  graph.add(kernelName("draft_attention_bf16_split", shape) + (shape.causal ? "_causal" : "") + r4,
            std::move(bindings), params, {groups, lanes, plan.splits()});
  graph.addresses(laneTable(buffers.persistentKeys, buffers.persistentValues), false);
  graph.add(kernelName("draft_attention_bf16_reduce", shape) + r4, {buffers.groupedQueries}, params,
            {groups, lanes, 1}, {queryRows == 4u ? 128u : kThreads, 1, 1});
}

void DraftAttention::addContextPrefill(
    metal::CommandGraph &graph, metal::MetalBuffer contextKv,
    metal::MetalBuffer keyNorm, metal::MetalBuffer ropeCos,
    metal::MetalBuffer ropeSin, metal::MetalBuffer keys,
    metal::MetalBuffer values, uint32_t tokens, uint32_t startPosition,
    DraftAttentionShape shape) {
  requireCompiledShape(shape);
  if (!tokens)
    throw std::invalid_argument("invalid draft context prefill geometry");
  requireContextInputs(contextKv, keyNorm, ropeCos, ropeSin, tokens, tokens, shape);
  requireBytes(keys, ringBytes(shape), "draft key ring");
  requireBytes(values, ringBytes(shape), "draft value ring");
  const DraftContextParams params{tokens, startPosition};
  graph.add(kernelName("prefill_draft_context_kv", shape, true),
            {std::move(contextKv), std::move(keyNorm), std::move(ropeCos),
             std::move(ropeSin), std::move(keys), std::move(values)},
            params, {uint64_t{tokens} * shape.kvHeads, 1, 1});
}

void DraftAttention::addContextPrefillBatch(
    metal::CommandGraph &graph, metal::MetalBuffer contextKv,
    metal::MetalBuffer keyNorm, metal::MetalBuffer ropeCos,
    metal::MetalBuffer ropeSin, uint32_t totalRows,
    std::span<const ContextPrefillSpan> spans, DraftAttentionShape shape) {
  requireCompiledShape(shape);
  if (spans.empty() || spans.size() > SPLASH_MAXIMUM_BATCH_WIDTH || !totalRows)
    throw std::invalid_argument("invalid batched draft context prefill geometry");
  requireContextInputs(contextKv, keyNorm, ropeCos, ropeSin, totalRows, totalRows, shape);
  DraftContextPrefillBatchParams params{};
  params.spans = static_cast<uint32_t>(spans.size());
  std::vector<metal::MetalBuffer> keys, values;
  keys.reserve(spans.size());
  values.reserve(spans.size());
  for (uint32_t i = 0; i < spans.size(); ++i) {
    const ContextPrefillSpan &s = spans[i];
    if (!s.rows || uint64_t{s.compactRow} + s.rows > totalRows)
      throw std::invalid_argument("invalid draft context prefill span");
    requireBytes(s.keys, ringBytes(shape), "draft key ring");
    requireBytes(s.values, ringBytes(shape), "draft value ring");
    params.compact_row[i] = s.compactRow;
    params.rows[i] = s.rows;
    params.start_position[i] = s.startPosition;
    params.max_rows = std::max(params.max_rows, s.rows);
    keys.push_back(s.keys);
    values.push_back(s.values);
  }
  graph.add(kernelName("prefill_draft_context_kv_batch", shape, true),
            {std::move(contextKv), std::move(keyNorm), std::move(ropeCos), std::move(ropeSin)},
            params, {uint64_t{params.max_rows} * shape.kvHeads, spans.size(), 1});
  graph.addresses(laneTable(keys, values), true);
}

void DraftAttention::addContextCommit(
    metal::CommandGraph &graph, metal::MetalBuffer contextKv,
    metal::MetalBuffer keyNorm, metal::MetalBuffer ropeCos,
    metal::MetalBuffer ropeSin,
    std::span<const metal::MetalBuffer> persistentKeys,
    std::span<const metal::MetalBuffer> persistentValues,
    metal::MetalBuffer retainedRows, metal::MetalBuffer laneRows,
    std::span<const uint32_t> startPositions, const StepRows &step,
    DraftAttentionShape shape) {
  const auto lanes = static_cast<uint32_t>(startPositions.size());
  requireLanes(lanes);
  requireCompiledShape(shape);
  requireStepRows(step);
  if (persistentKeys.size() != kMaximumLanes ||
      persistentValues.size() != kMaximumLanes || step.lanes != lanes)
    throw std::invalid_argument("invalid draft context commit geometry");
  // Each lane commits up to its rows of the step, at most a verify block's:
  // its context rows among the step's, its RoPE rows from its lane's first.
  const uint64_t ropeRows = uint64_t{lanes - 1} * kRopeRows + step.laneCap;
  requireContextInputs(contextKv, keyNorm, ropeCos, ropeSin, step.rows, ropeRows, shape);
  requireBytes(retainedRows, uint64_t{lanes} * sizeof(uint32_t), "draft retained rows");
  requireBytes(laneRows, uint64_t{lanes} * sizeof(LaneRows), "draft lane rows");
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    requireBytes(persistentKeys[lane], ringBytes(shape), "draft key ring");
    requireBytes(persistentValues[lane], ringBytes(shape), "draft value ring");
  }
  DraftContextBatchParams params{};
  std::copy(startPositions.begin(), startPositions.end(),
            std::begin(params.start_position));
  metal::BufferList bindings{
      std::move(contextKv), std::move(keyNorm), std::move(ropeCos),
      std::move(ropeSin), std::move(retainedRows), std::move(laneRows)};
  graph.add(kernelName("draft_context_kv_commit", shape, true), std::move(bindings), params,
            {uint64_t{step.laneCap} * shape.kvHeads, lanes, 1});
  graph.addresses(laneTable(persistentKeys, persistentValues), true);
}

uint64_t DraftAttention::contextWindowBytes(uint32_t width) {
  if (!width || width % SPLASH_DRAFT_CONTEXT_GROUP)
    throw std::invalid_argument("draft context rows are whole 64-value groups");
  return draft_context_window_bytes(width);
}

void DraftAttention::addWindowStore(metal::CommandGraph &graph,
                                    metal::MetalBuffer context,
                                    metal::MetalBuffer window, uint32_t rows,
                                    uint32_t startPosition, uint32_t width) {
  const metal::DispatchSize groups = windowGroups(context, window, rows, width);
  graph.add("prefill_draft_context_store", {std::move(context), std::move(window)},
            DraftContextWindowParams{rows, startPosition, width}, groups, {kWindowThreads, 1, 1});
}

void DraftAttention::addWindowCommit(metal::CommandGraph &graph,
                                     metal::MetalBuffer context,
                                     metal::MetalBuffer window,
                                     metal::MetalBuffer retained,
                                     metal::MetalBuffer laneRows,
                                     uint32_t contextRows, uint32_t rows,
                                     uint32_t startPosition, uint32_t width) {
  // A grid of the rows it stores, of a lane's rows of the step.
  if (!rows || rows > SPLASH_TARGET_VERIFY_ROWS || rows > contextRows)
    throw std::invalid_argument("invalid draft context window commit");
  requireBytes(context, uint64_t{contextRows} * width * 2, "draft context rows");
  const metal::DispatchSize groups = windowGroups(context, window, rows, width);
  requireBytes(retained, sizeof(uint32_t), "draft retained rows");
  requireBytes(laneRows, sizeof(LaneRows), "draft lane rows");
  graph.add("draft_context_window_commit",
            {std::move(context), std::move(window), std::move(retained), std::move(laneRows)},
            DraftContextWindowParams{rows, startPosition, width}, groups, {kWindowThreads, 1, 1});
}

void DraftAttention::addWindowCommitBatch(metal::CommandGraph &graph,
                                          metal::MetalBuffer context,
                                          std::span<const metal::MetalBuffer> windows,
                                          metal::MetalBuffer retainedRows,
                                          metal::MetalBuffer laneRows,
                                          uint32_t contextRows, uint32_t rows,
                                          std::span<const uint32_t> startPositions,
                                          uint32_t width) {
  const auto lanes = static_cast<uint32_t>(startPositions.size());
  requireLanes(lanes);
  if (!contextRows || !rows || rows > kRopeRows || rows > contextRows || windows.size() < lanes)
    throw std::invalid_argument("invalid batched draft context window commit geometry");
  requireBytes(context, uint64_t{contextRows} * width * sizeof(uint16_t), "draft context");
  requireBytes(retainedRows, uint64_t{lanes} * sizeof(uint32_t), "draft retained rows");
  requireBytes(laneRows, uint64_t{lanes} * sizeof(LaneRows), "draft lane rows");
  DraftContextWindowBatchParams params{};
  params.lanes = lanes;
  params.rows = rows;
  params.width = width;
  std::vector<metal::MetalBuffer> validWindows;
  validWindows.reserve(lanes);
  metal::MetalBuffer fallback;
  uint32_t activeCount = 0;
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    params.start_position[lane] = startPositions[lane];
    if (windows[lane]) {
      requireBytes(windows[lane], contextWindowBytes(width), "draft context window");
      params.active_mask[lane >> 5] |= uint32_t{1} << (lane & 31u);
      if (!fallback) fallback = windows[lane];
      ++activeCount;
    }
  }
  if (!activeCount) return;
  for (uint32_t lane = 0; lane < lanes; ++lane)
    validWindows.push_back(windows[lane] ? windows[lane] : fallback);
  const metal::DispatchSize groups = windowGroups(context, fallback, rows, width);
  graph.add("draft_context_window_commit_batch",
            {std::move(context), std::move(retainedRows), std::move(laneRows)},
            params, {groups.x, lanes, 1}, {kWindowThreads, 1, 1});
  graph.addresses(laneTable(validWindows), true);
}

void DraftAttention::addWindowLoad(metal::CommandGraph &graph,
                                   metal::MetalBuffer window,
                                   metal::MetalBuffer context, uint32_t rows,
                                   uint32_t startPosition, uint32_t width) {
  const metal::DispatchSize groups = windowGroups(context, window, rows, width);
  graph.add("prefill_draft_context_load", {std::move(window), std::move(context)},
            DraftContextWindowParams{rows, startPosition, width}, groups, {kWindowThreads, 1, 1});
}

void DraftAttention::addWindowStoreBatch(metal::CommandGraph &graph,
                                         metal::MetalBuffer context,
                                         uint32_t totalRows,
                                         std::span<const WindowStoreSpan> spans,
                                         uint32_t width) {
  if (spans.empty() || spans.size() > SPLASH_MAXIMUM_BATCH_WIDTH || !totalRows)
    throw std::invalid_argument("invalid batched draft context window store geometry");
  requireBytes(context, uint64_t{totalRows} * width * sizeof(uint16_t), "draft context");
  DraftContextPrefillBatchParams params{};
  params.spans = static_cast<uint32_t>(spans.size());
  params.width = width;
  std::vector<metal::MetalBuffer> windows;
  windows.reserve(spans.size());
  for (uint32_t i = 0; i < spans.size(); ++i) {
    const WindowStoreSpan &s = spans[i];
    if (!s.rows || uint64_t{s.compactRow} + s.rows > totalRows)
      throw std::invalid_argument("invalid draft context window store span");
    requireBytes(s.window, contextWindowBytes(width), "draft context window");
    params.compact_row[i] = s.compactRow;
    params.rows[i] = s.rows;
    params.start_position[i] = s.startPosition;
    params.max_rows = std::max(params.max_rows, s.rows);
    windows.push_back(s.window);
  }
  const metal::DispatchSize groups = windowGroups(context, windows.front(), params.max_rows, width);
  graph.add("prefill_draft_context_store_batch", {std::move(context)}, params,
            {groups.x, spans.size(), 1}, {kWindowThreads, 1, 1});
  graph.addresses(laneTable(windows), true);
}

} // namespace splash::ops
