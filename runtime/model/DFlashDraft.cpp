#include "DFlashDraft.hpp"
#include "Checked.hpp"
#include "DraftCheckpoint.hpp"
#include "metal/abi/DraftAttention.h"
#include "ops/Embedding.hpp"
#include "ops/RowCopy.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace splash::model {
namespace {

// At >= 32 lanes, pack only the real proposal rows (1..activePos) and skip the unused anchor row 0;
// at >= 96 lanes, VerifyBudget rarely verifies beyond depth 4 (3 at >= 192..640 lanes -> 4 rows/lane,
// keeping totalRows <= 2560 at 640 lanes), cutting draft LM head work with zero target-model loss.
uint32_t packedDraftPositions(uint32_t lanes) noexcept {
  return lanes >= 192u ? 3u : lanes >= 96u ? 4u : lanes >= 32u ? 7u : 0u;
}

void requireLayout(const DFlashDraftLayout &layout) {
  if (!layout.layers || !layout.hiddenSize || !layout.vocabularySize ||
      !layout.dynamicSize || !layout.qkvSize || !layout.attentionSize ||
      !layout.intermediateSize || !layout.attentionHeadDimension ||
      !(layout.rotaryTheta > 0.0F) ||
      !layout.targetLayerCount || !layout.selectorRank ||
      !layout.kvHeads) {
    throw WeightStoreError("DFlash draft layout contains a zero dimension");
  }
  if (layout.selectorRank != SPLASH_DRAFT_SELECTOR_RANK) {
    throw WeightStoreError("draft selector kernels are compiled for rank " +
                           std::to_string(SPLASH_DRAFT_SELECTOR_RANK));
  }
}

// The key and value rows of each layer's fused QKV projection, a view of its
// rows (ops::Projection::rows) without a copy.
std::vector<ops::Projection> contextKvRows(const metal::MetalBackend &backend,
                                           const DFlashDraftWeights &weights) {
  const DFlashDraftLayout &layout = weights.layout;
  std::vector<ops::Projection> result;
  result.reserve(weights.layers.size());
  for (const DFlashDraftLayerWeights &layer : weights.layers)
    result.push_back(layer.qkvProjection.rows(backend, {{layout.attentionSize, layout.contextKvSize()}}));
  return result;
}

// The head's rows of the subset's tokens (ops::DraftVocabulary::rows); the
// head itself for the whole vocabulary.
ops::Projection subsetRows(const metal::MetalBackend &backend, const ops::Projection &head,
                           ops::DraftVocabulary subset) {
  if (subset == ops::DraftVocabulary{}) return head;
  const std::array<ops::Projection::RowRange, 2> rows = subset.rows(head.outputSize);
  return head.rows(backend, {rows[0], rows[1]});
}

} // namespace

DFlashDraftLayout draftLayout(uint32_t hiddenSize, uint32_t vocabularySize, uint32_t layers,
                              uint32_t intermediateSize, float rotaryTheta, std::span<const uint32_t> targetLayers,
                              DraftAttentionHeads heads) {
  constexpr uint32_t most = ExecutionLimits::maximumDraftTargetLayers;
  if (targetLayers.empty() || targetLayers.size() > most ||
      std::ranges::adjacent_find(targetLayers, std::ranges::greater_equal{}) != targetLayers.end())
    throw std::invalid_argument("a DFlash2 draft reads 1 to " + std::to_string(most) +
                                " target layers, ascending");
  if (!layers) throw std::invalid_argument("a DFlash2 draft has at least one layer");
  // Its projections quantize in groups of 64 columns (DraftCheckpoint.cpp).
  if (!intermediateSize || intermediateSize % 64)
    throw std::invalid_argument("a DFlash2 draft's intermediate size is a positive multiple of 64");
  if (!(rotaryTheta > 0)) throw std::invalid_argument("a DFlash2 draft's rotary theta is positive");
  if (!draft_heads_compiled(heads.query, heads.kv)) {
    std::vector<std::string> pairs;
#define SPLASH_DRAFT_HEADS_NAME(q, kv, suffix, kv_suffix) pairs.push_back(std::to_string(q) + " over " + std::to_string(kv));
    SPLASH_DRAFT_HEAD_PAIRS(SPLASH_DRAFT_HEADS_NAME)
#undef SPLASH_DRAFT_HEADS_NAME
    std::string compiled = pairs.front();
    for (size_t i = 1; i < pairs.size(); ++i) compiled += (i + 1 == pairs.size() ? " and " : ", ") + pairs[i];
    throw std::invalid_argument("a DFlash2 draft's attention has " + std::to_string(heads.query) + " query heads over " +
                                std::to_string(heads.kv) + " KV heads; the draft kernels are built for " + compiled);
  }
  DFlashDraftLayout layout{.layers = layers,
                           .hiddenSize = hiddenSize,
                           .vocabularySize = vocabularySize,
                           .dynamicSize = draft_dynamic_width(hiddenSize),
                           .qkvSize = draft_qkv_width(heads.query, heads.kv),
                           .attentionSize = draft_attention_width(heads.query),
                           .intermediateSize = intermediateSize,
                           .attentionHeadDimension = SPLASH_DRAFT_HEAD_DIMENSION,
                           .rotaryTheta = rotaryTheta,
                           .selectorRank = SPLASH_DRAFT_SELECTOR_RANK,
                           .kvHeads = heads.kv,
                           .causalAttention = heads.causal,
                           .targetLayerCount = static_cast<uint32_t>(targetLayers.size())};
  std::ranges::copy(targetLayers, layout.targetLayers.begin());
  requireLayout(layout);
  return layout;
}

DFlashDraftRing::DFlashDraftRing(
    metal::MetalBackend &backend, std::shared_ptr<StateAllocationTracker> tracker,
    DraftStateLayout layout, std::string_view label)
    : tracker_(std::move(tracker)), layers_(layout.layers) {
  if (!tracker_)
    throw std::invalid_argument("draft state allocation tracker is empty");
  const uint64_t before = backend.memoryStats().allocatedBytes;
  const metal::MetalBuffer base = backend.allocateBuffer(
      layout.ringBytes(), metal::BufferStorage::Shared, label);
  uint64_t cursor = 0;
  for (DFlashDraftRingLayer &layer : layers_) {
    layer.keys = backend.view(base, cursor, layout.tensorBytes());
    cursor += layout.tensorBytes();
    layer.values = backend.view(base, cursor, layout.tensorBytes());
    cursor += layout.tensorBytes();
  }
  if (cursor != layout.ringBytes())
    throw std::logic_error("draft ring accounting mismatch");
  actualAllocatedBytes_ =
      metal::allocationDelta(before, backend.memoryStats().allocatedBytes);
  if (actualAllocatedBytes_ < layout.ringBytes())
    throw std::logic_error("draft ring allocation is below declared bytes");
  tracker_->bytes.fetch_add(actualAllocatedBytes_, std::memory_order_relaxed);
}

DFlashDraftRing::~DFlashDraftRing() {
  tracker_->bytes.fetch_sub(actualAllocatedBytes_, std::memory_order_relaxed);
}

DFlashContextWindow::DFlashContextWindow(
    metal::MetalBackend &backend, std::shared_ptr<StateAllocationTracker> tracker,
    DraftStateLayout layout, std::string_view label)
    : tracker_(std::move(tracker)) {
  if (!tracker_)
    throw std::invalid_argument("draft state allocation tracker is empty");
  const uint64_t before = backend.memoryStats().allocatedBytes;
  buffer_ = backend.allocateBuffer(layout.windowBytes(), metal::BufferStorage::Shared, label);
  actualAllocatedBytes_ =
      metal::allocationDelta(before, backend.memoryStats().allocatedBytes);
  if (actualAllocatedBytes_ < layout.windowBytes())
    throw std::logic_error("context window allocation is below declared bytes");
  tracker_->bytes.fetch_add(actualAllocatedBytes_, std::memory_order_relaxed);
}

DFlashContextWindow::~DFlashContextWindow() {
  tracker_->bytes.fetch_sub(actualAllocatedBytes_, std::memory_order_relaxed);
}

DFlashDraft::DFlashDraft(const DFlashDraftWeights &weights,
                         metal::MetalBackend &backend,
                         const ops::ExecutionPlans &operators,
                         const ops::Projection &head, ops::DraftVocabulary subset,
                         ops::LogitFinishValues finish, ops::StopTokens stopTokens)
    : weights_(weights), backend_(backend), operators_(operators),
      selector_(finish.tokens, stopTokens), head_(head), subset_(subset),
      midSubset_(subset.leading > 98'304u ? ops::DraftVocabulary{98'304u, subset.trailing} : ops::DraftVocabulary{}),
      fastSubset_(subset.leading > 65'536u ? ops::DraftVocabulary{65'536u, subset.trailing} : ops::DraftVocabulary{}),
      finish_(finish),
      subsetHead_(subsetRows(backend, head, subset)),
      midSubsetHead_(midSubset_ != ops::DraftVocabulary{} ? subsetRows(backend, head, midSubset_) : head),
      fastSubsetHead_(fastSubset_ != ops::DraftVocabulary{} ? subsetRows(backend, head, fastSubset_) : head),
      contextKvProjections_(contextKvRows(backend, weights)) {
  if (head.outputSize != weights.layout.vocabularySize)
    throw std::invalid_argument("a draft's head is its vocabulary's");
  if (!finish.tokens || finish.tokens > head.outputSize || !(finish.softcap >= 0.0F) ||
      (finish.tokens != head.outputSize && subset != ops::DraftVocabulary{}))
    throw std::invalid_argument("a draft's head finish holds its tokens, a padded head's over its whole vocabulary");
}

ops::DraftVocabulary DFlashDraft::vocabulary(ops::DraftVocabulary subset,
                                             std::span<const std::span<const uint32_t>> tokens,
                                             std::span<const uint32_t> anchors) {
  if (tokens.size() != anchors.size())
    throw std::invalid_argument("a draft step's lanes each have tokens and an anchor");
  const auto holds = [&](uint32_t token) { return subset.holds(token); };
  for (size_t lane = 0; lane < anchors.size(); ++lane) {
    const std::span<const uint32_t> read = tokens[lane];
    if (!holds(anchors[lane]) ||
        !std::ranges::all_of(read.last(std::min<size_t>(read.size(), kVocabularyWindow - 1)), holds))
      return {};
  }
  return subset;
}

DFlashDraftStep DFlashDraft::step(std::span<const uint32_t> cacheLengths,
                                  std::span<const std::span<const uint32_t>> tokens,
                                  std::span<const ops::DraftTreeLane> lanes) const {
  std::array<uint32_t, ExecutionLimits::maximumBatchWidth> anchors{};
  if (cacheLengths.size() != lanes.size() || lanes.size() > anchors.size())
    throw std::invalid_argument("a draft step's lanes, a batch's at most, each have a cache length and a tree");
  std::ranges::transform(lanes, anchors.begin(), &ops::DraftTreeLane::anchor);
  const auto anchorSpan = std::span(anchors).first(lanes.size());
  ops::DraftVocabulary chosen{};
  if (fastSubset_ != ops::DraftVocabulary{}) chosen = vocabulary(fastSubset_, tokens, anchorSpan);
  if (chosen == ops::DraftVocabulary{} && midSubset_ != ops::DraftVocabulary{})
    chosen = vocabulary(midSubset_, tokens, anchorSpan);
  if (chosen == ops::DraftVocabulary{}) chosen = vocabulary(subset_, tokens, anchorSpan);
  return {cacheLengths, lanes, chosen};
}

const ops::Projection &DFlashDraft::head(ops::DraftVocabulary vocabulary) const {
  if (fastSubset_ != ops::DraftVocabulary{} && vocabulary == fastSubset_) return fastSubsetHead_;
  if (midSubset_ != ops::DraftVocabulary{} && vocabulary == midSubset_) return midSubsetHead_;
  if (vocabulary == subset_) return subsetHead_;
  if (vocabulary == ops::DraftVocabulary{}) return head_;
  throw std::invalid_argument("a draft proposes from the whole vocabulary or its subset");
}

void DFlashDraft::addSelection(metal::CommandGraph &graph, const ops::DraftSelectorBuffers &buffers,
                               const DFlashDraftStep &step) const {
  const auto lanes = static_cast<uint32_t>(step.lanes.size());
  const uint32_t activePos = packedDraftPositions(lanes);
  const uint32_t selectorStride =
      (activePos > 0u && activePos <= 3u && weights_.layout.attentionShape().causal) ? 4u
                                                                                     : ExecutionLimits::draftQueryRows;
  selector_.add(graph, buffers, {weights_.predecessorCodebook, weights_.successorCodebook}, step.vocabulary,
                head(step.vocabulary).outputSize, step.lanes,
                operators_.draftSelectorShards(lanes), finish_.softcap, activePos, selectorStride);
}

void DFlashDraft::addContextPrefill(
    metal::CommandGraph &graph, DFlashPrefillBuffers buffers, uint32_t rows,
    std::span<const DFlashPrefillSpan> spans,
    std::span<const DFlashWindowCapture> windowCaptures) const {
  if (!rows || rows > ExecutionLimits::prefillTokenBudget || spans.empty())
    throw std::invalid_argument("invalid draft context prefill");
  const DFlashDraftLayout &layout = weights_.layout;
  for (const DFlashPrefillSpan &span : spans) {
    if (span.ring.size() != layout.layers)
      throw std::invalid_argument("draft prefill ring layer mismatch");
  }
  operators_.draftLinear().addProjection(graph, buffers.capturedTargetHidden, weights_.contextProjection,
                                         buffers.projected, rows, buffers.linearScratch);
  ops::Normalization::addRms(graph, buffers.projected, weights_.hiddenNorm, buffers.hidden, layout.hiddenSize,
                             rows);
  const uint64_t rowBytes = uint64_t{layout.hiddenSize} * sizeof(uint16_t);
  const size_t totalStores = spans.size() + windowCaptures.size();
  if (totalStores > 1 && totalStores <= ExecutionLimits::maximumBatchWidth) {
    std::vector<ops::DraftAttention::WindowStoreSpan> storeSpans;
    storeSpans.reserve(totalStores);
    for (const DFlashPrefillSpan &span : spans)
      storeSpans.push_back({span.compactRow, span.rows, span.startPosition, span.window});
    for (const DFlashWindowCapture &capture : windowCaptures)
      storeSpans.push_back({capture.compactRow, capture.rows, capture.startPosition, capture.window});
    ops::DraftAttention::addWindowStoreBatch(graph, buffers.hidden, rows, storeSpans, layout.hiddenSize);
  } else {
    const auto store = [&](uint32_t compactRow, uint32_t count, uint32_t startPosition,
                           const metal::MetalBuffer &window) {
      ops::DraftAttention::addWindowStore(graph,
                                          backend_.view(buffers.hidden, compactRow * rowBytes, count * rowBytes),
                                          window, count, startPosition, layout.hiddenSize);
    };
    for (const DFlashPrefillSpan &span : spans)
      store(span.compactRow, span.rows, span.startPosition, span.window);
    // Only the window: a cached state keeps no rings.
    for (const DFlashWindowCapture &capture : windowCaptures)
      store(capture.compactRow, capture.rows, capture.startPosition, capture.window);
  }
  addContextKv(graph, buffers, rows, spans);
}

void DFlashDraft::addContextRebuild(metal::CommandGraph &graph,
                                    DFlashPrefillBuffers buffers,
                                    const metal::MetalBuffer &window,
                                    std::span<const DFlashDraftRingLayer> ring,
                                    uint32_t rows, uint32_t startPosition) const {
  static_assert(ExecutionLimits::draftContextTokens <= ExecutionLimits::prefillTokenBudget,
                "a whole draft window passes through buffers of one prefill chunk's rows");
  const DFlashDraftLayout &layout = weights_.layout;
  if (!rows || rows > ExecutionLimits::draftContextTokens || ring.size() != layout.layers)
    throw std::invalid_argument("invalid draft context rebuild");
  ops::DraftAttention::addWindowLoad(graph, window, buffers.hidden, rows, startPosition,
                                     layout.hiddenSize);
  const DFlashPrefillSpan span{0, rows, startPosition, ring, window};
  addContextKv(graph, buffers, rows, {&span, 1});
}

void DFlashDraft::addContextKv(metal::CommandGraph &graph,
                               const DFlashPrefillBuffers &buffers, uint32_t rows,
                               std::span<const DFlashPrefillSpan> spans) const {
  const DFlashDraftLayout &layout = weights_.layout;
  for (uint32_t layer = 0; layer < layout.layers; ++layer) {
    operators_.draftLinear().addProjection(graph, buffers.hidden, contextKvProjections_[layer], buffers.contextKv,
                                           rows, buffers.linearScratch);
    if (spans.size() > 1 && spans.size() <= ExecutionLimits::maximumBatchWidth) {
      std::vector<ops::DraftAttention::ContextPrefillSpan> kvSpans;
      kvSpans.reserve(spans.size());
      for (const DFlashPrefillSpan &span : spans)
        kvSpans.push_back({span.compactRow, span.rows, span.startPosition,
                           span.ring[layer].keys, span.ring[layer].values});
      ops::DraftAttention::addContextPrefillBatch(
          graph, buffers.contextKv, weights_.layers[layer].keyNorm, buffers.ropeCos, buffers.ropeSin,
          rows, kvSpans, layout.attentionShape());
    } else {
      for (const DFlashPrefillSpan &span : spans) {
        const uint64_t kvOffset =
            uint64_t{span.compactRow} * layout.contextKvSize() * sizeof(uint16_t);
        const uint64_t ropeOffset =
            uint64_t{span.compactRow} * (layout.attentionHeadDimension / 2) * sizeof(float);
        ops::DraftAttention::addContextPrefill(
            graph,
            backend_.view(buffers.contextKv, kvOffset,
                          uint64_t{span.rows} * layout.contextKvSize() *
                              sizeof(uint16_t)),
            weights_.layers[layer].keyNorm,
            backend_.view(buffers.ropeCos, ropeOffset,
                          uint64_t{span.rows} * (layout.attentionHeadDimension / 2) * sizeof(float)),
            backend_.view(buffers.ropeSin, ropeOffset,
                          uint64_t{span.rows} * (layout.attentionHeadDimension / 2) * sizeof(float)),
            span.ring[layer].keys, span.ring[layer].values, span.rows,
            span.startPosition, layout.attentionShape());
      }
    }
  }
}

void DFlashDraft::addDecode(metal::CommandGraph &graph, DFlashDecodeBuffers buffers,
                            const DFlashDraftStep &step) const {
  const std::span<const uint32_t> cacheLengths = step.cacheLengths;
  const uint32_t lanes = static_cast<uint32_t>(cacheLengths.size());
  if (!lanes || lanes > ExecutionLimits::maximumBatchWidth ||
      buffers.persistentKeys.size() != weights_.layout.layers ||
      buffers.persistentValues.size() != weights_.layout.layers) {
    throw std::invalid_argument("invalid draft decode batch");
  }
  const DFlashDraftLayout &layout = weights_.layout;
  const uint32_t activePos = packedDraftPositions(lanes);
  const bool compactR4 = (activePos > 0u && activePos <= 3u && layout.attentionShape().causal);
  const uint32_t queryRows = compactR4 ? 4u : ExecutionLimits::draftQueryRows;
  const uint32_t rows = lanes * queryRows;
  const auto attentionPlan =
      operators_.draftAttention(layout.attentionShape(), lanes);
  const ops::Linear &linear = operators_.draftDecodeLinear();
  const ops::LinearScratch &scratch = buffers.linearScratch;

  uint32_t phaseOffset = 0u;
  if (compactR4) {
    // Causal draft with 3 active proposals: pack [anchor, mask1, mask2, mask3] into hidden[1]
    // and run all 5 draft layers on 4 rows/lane instead of 8 (bit-identical to positions 0..3!).
    ops::RowCopy::addDraftPrefix(graph, buffers.hidden[0], buffers.hidden[1], lanes, queryRows,
                                 ExecutionLimits::draftQueryRows, layout.hiddenSize);
    phaseOffset = 1u;
  }

  for (uint32_t layer = 0; layer < layout.layers; ++layer) {
    const uint32_t current = (layer + phaseOffset) & 1u;
    const uint32_t next = current ^ 1u;
    const DFlashDraftLayerWeights &weights = weights_.layers[layer];
    const ops::LinearPlan attentionDynamicPlan = linear.plan(weights.attentionDynamic, rows);
    const ops::PreparedInput attentionNormalized = ops::Normalization::addRms(
        graph, buffers.hidden[current], weights.inputNorm, buffers.normalized,
        layout.hiddenSize, rows, scratch, attentionDynamicPlan.input());
    linear.add(graph,
               {.input = buffers.normalized, .output = buffers.dynamic, .scratch = scratch,
                .prepared = attentionNormalized},
               weights.attentionDynamic, attentionDynamicPlan);
    ops::DraftAttention::addConvolution(
        graph,
        {buffers.normalized, buffers.dynamic, weights.attentionConvolution,
         buffers.hidden[current], buffers.convolved},
        attentionPlan, ops::DraftConvolutionStage::Prepare, queryRows);
    linear.add(graph, {.input = buffers.convolved, .output = buffers.proposalQkv, .scratch = scratch},
               weights.qkvProjection, linear.plan(weights.qkvProjection, rows));
    ops::DraftAttention::addPrepare(
        graph,
        {buffers.proposalQkv, buffers.attention, weights.queryNorm,
         weights.keyNorm, buffers.ropeCos, buffers.ropeSin, buffers.queryKeys,
         buffers.queryValues},
        attentionPlan, queryRows);
    ops::DraftAttention::addDecode(
        graph,
        {buffers.attention, buffers.persistentKeys[layer],
         buffers.persistentValues[layer], buffers.queryKeys,
         buffers.queryValues},
        cacheLengths, attentionPlan, queryRows);
    linear.add(graph, {.input = buffers.attention, .output = buffers.projected, .scratch = scratch},
               weights.outputProjection, linear.plan(weights.outputProjection, rows));
    ops::DraftAttention::addConvolution(
        graph,
        {buffers.projected, buffers.dynamic, weights.attentionConvolution,
         buffers.hidden[current], buffers.residual},
        attentionPlan, ops::DraftConvolutionStage::Residual, queryRows);
    const ops::LinearPlan mlpDynamicPlan = linear.plan(weights.mlpDynamic, rows);
    const ops::PreparedInput mlpNormalized = ops::Normalization::addRms(
        graph, buffers.residual, weights.postAttentionNorm, buffers.normalized,
        layout.hiddenSize, rows, scratch, mlpDynamicPlan.input());
    linear.add(graph,
               {.input = buffers.normalized, .output = buffers.dynamic, .scratch = scratch,
                .prepared = mlpNormalized},
               weights.mlpDynamic, mlpDynamicPlan);
    ops::DraftAttention::addConvolution(
        graph,
        {buffers.normalized, buffers.dynamic, weights.mlpConvolution,
         buffers.residual, buffers.convolved},
        attentionPlan, ops::DraftConvolutionStage::Prepare, queryRows);
    if (rows <= ops::kMaximumDecodeTileRows) {
      linear.add(graph,
                 {.input = buffers.convolved, .output = buffers.intermediate, .gateScratch = buffers.gateScratch,
                  .scratch = scratch},
                 weights.upProjection,
                 linear.plan(weights.upProjection, rows, ops::LinearEpilogue::GateUp, &weights.gateProjection),
                 &weights.gateProjection);
    } else {
      const ops::PreparedInput gatePrepared =
          linear.add(graph, {.input = buffers.convolved, .output = buffers.gateScratch, .scratch = scratch},
                     weights.gateProjection, linear.plan(weights.gateProjection, rows));
      linear.add(graph,
                 {.input = buffers.convolved, .output = buffers.intermediate, .gateScratch = buffers.gateScratch,
                  .scratch = scratch, .prepared = gatePrepared},
                 weights.upProjection, linear.plan(weights.upProjection, rows, ops::LinearEpilogue::UpWithGate));
    }
    linear.add(graph, {.input = buffers.intermediate, .output = buffers.projected, .scratch = scratch},
               weights.downProjection, linear.plan(weights.downProjection, rows));
    ops::DraftAttention::addConvolution(
        graph,
        {buffers.projected, buffers.dynamic, weights.mlpConvolution,
         buffers.residual, buffers.hidden[next]},
        attentionPlan, ops::DraftConvolutionStage::Residual, queryRows);
  }

  // The final norm feeds the shared vocabulary head and then the selector;
  // the selector reuses whatever table the head leaves when the layouts match.
  // The head is the target's weights, so it runs on the target's plans of a
  // decode step, as its storage and scratch are sized (draftStepLanes,
  // DecodeArena::linearScratchSize): only the draft's own projections keep
  // bf16 activations.
  const ops::Linear &target = operators_.decodeLinear();
  const ops::Projection &vocabularyProjection = head(step.vocabulary);
  const uint32_t headRows = activePos ? lanes * activePos : rows;
  const uint32_t finalSlot = (weights_.layout.layers + phaseOffset) & 1u;
  ops::PreparedInput afterHead{};
  if (activePos) {
    ops::Normalization::addRms(
        graph, buffers.hidden[finalSlot], weights_.finalNorm,
        buffers.finalHidden, layout.hiddenSize, rows);
    // Pack proposal rows 1..activePos into buffers.normalized (dead after final layer).
    ops::RowCopy::addDraftProposals(graph, buffers.finalHidden, buffers.normalized, lanes, activePos,
                                    queryRows, layout.hiddenSize);
    if (target.singlePassHead(vocabularyProjection, headRows)) {
      const ops::LinearPlan headPlan = target.plan(vocabularyProjection, headRows);
      target.add(graph, {.input = buffers.normalized, .output = buffers.logits, .scratch = scratch},
                 vocabularyProjection, headPlan);
    } else {
      const uint32_t passStep = target.singlePassHead(vocabularyProjection, ops::kMaximumMatrixRows)
                                    ? ops::kMaximumMatrixRows
                                    : ops::kMaximumDecodeTileRows;
      for (uint32_t first = 0; first < headRows; first += passStep) {
        const ops::LinearPlan headPlan =
            target.plan(vocabularyProjection, std::min(headRows - first, passStep));
        const uint32_t chunkRows = headPlan.storageRows();
        target.add(
            graph,
            {.input = backend_.view(buffers.normalized, uint64_t{first} * layout.hiddenSize * sizeof(uint16_t),
                                    uint64_t{chunkRows} * layout.hiddenSize * sizeof(uint16_t)),
             .output = backend_.view(buffers.logits, uint64_t{first} * vocabularyProjection.outputSize * sizeof(float),
                                     uint64_t{chunkRows} * vocabularyProjection.outputSize * sizeof(float)),
             .scratch = scratch},
            vocabularyProjection, headPlan);
      }
    }
  } else if (target.singlePassHead(vocabularyProjection, rows)) {
    const ops::LinearPlan headPlan = target.plan(vocabularyProjection, rows);
    const ops::PreparedInput finalHidden = ops::Normalization::addRms(
        graph, buffers.hidden[weights_.layout.layers & 1], weights_.finalNorm,
        buffers.finalHidden, layout.hiddenSize, rows, scratch, headPlan.input());
    afterHead = target.add(
        graph, {.input = buffers.finalHidden, .output = buffers.logits, .scratch = scratch, .prepared = finalHidden},
        vocabularyProjection, headPlan);
  } else {
    ops::Normalization::addRms(
        graph, buffers.hidden[weights_.layout.layers & 1], weights_.finalNorm,
        buffers.finalHidden, layout.hiddenSize, rows);
    const uint32_t passStep = target.singlePassHead(vocabularyProjection, ops::kMaximumMatrixRows)
                                  ? ops::kMaximumMatrixRows
                                  : ops::kMaximumDecodeTileRows;
    for (uint32_t first = 0; first < rows; first += passStep) {
      const ops::LinearPlan headPlan =
          target.plan(vocabularyProjection, std::min(rows - first, passStep));
      const uint32_t chunkRows = headPlan.storageRows();
      target.add(
          graph,
          {.input = backend_.view(buffers.finalHidden, uint64_t{first} * layout.hiddenSize * sizeof(uint16_t),
                                  uint64_t{chunkRows} * layout.hiddenSize * sizeof(uint16_t)),
           .output = backend_.view(buffers.logits, uint64_t{first} * vocabularyProjection.outputSize * sizeof(float),
                                   uint64_t{chunkRows} * vocabularyProjection.outputSize * sizeof(float)),
           .scratch = scratch},
          vocabularyProjection, headPlan);
    }
  }
  // The logits are left as the head writes them: the selector reads only its
  // tokens' columns of a padded head's rows (the constructor holds such a
  // head to its whole vocabulary: a view of the head holds whole tiles of its
  // rows, QUANT_TILE_ROWS, which need not end at its tokens), and the softcap
  // waits for the selector's edges (addSelection).
  linear.add(graph,
             {.input = buffers.finalHidden, .output = buffers.selectorHidden, .scratch = scratch,
              .prepared = afterHead},
             weights_.selectorProjection, linear.plan(weights_.selectorProjection, rows));
}

void DFlashDraft::addMaskRows(metal::CommandGraph &graph, metal::MetalBuffer rows, uint32_t lanes) const {
  if (!weights_.maskEmbedding) return;
  ops::Embedding::addDraftMaskRows(graph, weights_.maskEmbedding, std::move(rows), weights_.layout.hiddenSize,
                                   lanes);
}

void DFlashDraft::addContextCommit(
    metal::CommandGraph &graph, DFlashContextBuffers buffers,
    std::span<const uint32_t> startPositions, const ops::StepRows &step) const {
  const uint32_t lanes = static_cast<uint32_t>(startPositions.size());
  if (!lanes || lanes > ExecutionLimits::maximumBatchWidth || step.lanes != lanes ||
      buffers.persistentKeys.size() != weights_.layout.layers ||
      buffers.persistentValues.size() != weights_.layout.layers) {
    throw std::invalid_argument("invalid draft context batch");
  }
  ops::requireStepRows(step);
  const DFlashDraftLayout &layout = weights_.layout;
  // The context projections run over the step's rows, on the draft's plans
  // of a decode step.
  const uint32_t rows = step.rows;
  const ops::Linear &linear = operators_.draftDecodeLinear();
  const ops::LinearScratch &scratch = buffers.linearScratch;
  linear.add(graph, {.input = buffers.capturedTargetHidden, .output = buffers.projected, .scratch = scratch},
             weights_.contextProjection, linear.plan(weights_.contextProjection, rows));
  // Every layer's key and value projection reads the same normalized rows,
  // prepared for the first layer's plan.
  ops::LinearPlan kvPlan = linear.plan(contextKvProjections_[0], rows);
  ops::PreparedInput hidden = ops::Normalization::addRms(
      graph, buffers.projected, weights_.hiddenNorm, buffers.hidden, layout.hiddenSize, rows,
      scratch, kvPlan.input());
  // A lane holds at most the cap's rows and the step's: a one-lane step of
  // 9 to 15 rows takes the cap of 16.
  ops::DraftAttention::addWindowCommitBatch(
      graph, buffers.hidden, std::span(buffers.windows).first(lanes),
      buffers.retainedRows, buffers.laneRows, rows,
      std::min(step.laneCap, rows), startPositions, layout.hiddenSize);

  for (uint32_t layer = 0; layer < layout.layers; ++layer) {
    const ops::Projection &projection = contextKvProjections_[layer];
    if (layer) kvPlan = linear.plan(projection, rows);
    hidden = linear.add(graph,
                        {.input = buffers.hidden, .output = buffers.contextKv, .scratch = scratch,
                         .prepared = hidden},
                        projection, kvPlan);
    ops::DraftAttention::addContextCommit(
        graph, buffers.contextKv, weights_.layers[layer].keyNorm, buffers.ropeCos,
        buffers.ropeSin, buffers.persistentKeys[layer],
        buffers.persistentValues[layer], buffers.retainedRows, buffers.laneRows,
        startPositions, step, layout.attentionShape());
  }
}

// Reads a draft's images in their section order: each layer, then model.bin.
DFlashDraftWeights loadDFlashDraftWeights(metal::MetalBackend &backend,
                                          DraftCheckpointLoader &files,
                                          DFlashDraftLayout layout) {
  requireLayout(layout);
  const uint64_t allocationBaseline = backend.memoryStats().allocatedBytes;
  DFlashDraftWeights result;
  result.layout = layout;
  result.layers.reserve(layout.layers);
  const uint64_t convolutionBytes = checkedMultiply<WeightStoreError>(
      checkedMultiply<WeightStoreError>(SPLASH_DRAFT_CONVOLUTION_STAGES * SPLASH_DRAFT_CONVOLUTION_TAPS,
                                        layout.hiddenSize, "draft convolution elements"),
      kBFloat16Bytes, "draft convolution bytes");
  const uint64_t headNormBytes = checkedMultiply<WeightStoreError>(
      layout.attentionHeadDimension, kBFloat16Bytes,
      "draft head norm bytes");

  for (uint32_t layerIndex = 0; layerIndex < layout.layers; ++layerIndex) {
    WeightFile file = files.layer(layerIndex);
    DFlashDraftLayerWeights layer;
    layer.inputNorm = readNorm(file, layout.hiddenSize, false, "input-norm");
    layer.attentionConvolution =
        file.section(convolutionBytes, "attention-convolution");
    layer.attentionDynamic = readBlockProjection(
        file, layout.dynamicSize, layout.hiddenSize,
        "attention-dynamic");
    layer.qkvProjection = readBlockProjection(
        file, layout.qkvSize, layout.hiddenSize, "qkv");
    layer.queryNorm = file.section(headNormBytes, "query-norm");
    layer.keyNorm = file.section(headNormBytes, "key-norm");
    layer.outputProjection = readBlockProjection(
        file, layout.hiddenSize, layout.attentionSize,
        "attention-output");
    layer.postAttentionNorm =
        readNorm(file, layout.hiddenSize, false, "post-attention-norm");
    layer.mlpConvolution = file.section(convolutionBytes, "mlp-convolution");
    layer.mlpDynamic = readBlockProjection(
        file, layout.dynamicSize, layout.hiddenSize, "mlp-dynamic");
    layer.gateProjection = readBlockProjection(
        file, layout.intermediateSize, layout.hiddenSize, "mlp-gate");
    layer.upProjection = readBlockProjection(
        file, layout.intermediateSize, layout.hiddenSize, "mlp-up");
    layer.downProjection = readBlockProjection(
        file, layout.hiddenSize, layout.intermediateSize, "mlp-down");
    file.finish();
    result.files.push_back(file.record());
    result.layers.push_back(std::move(layer));
  }

  {
    WeightFile file = files.model();
    result.contextProjection = readBlockProjection(
        file, layout.hiddenSize, layout.targetHiddenSize(),
        "context-projection");
    result.hiddenNorm = readNorm(file, layout.hiddenSize, false, "hidden-norm");
    result.finalNorm = readNorm(file, layout.hiddenSize, false, "final-norm");
    result.selectorProjection = readBlockProjection(
        file, layout.selectorRank, layout.hiddenSize, "selector");
    const uint64_t codebookBytes = checkedMultiply<WeightStoreError>(
        checkedMultiply<WeightStoreError>(layout.vocabularySize,
                                          layout.selectorRank,
                                          "draft codebook elements"),
        kBFloat16Bytes, "draft codebook bytes");
    result.predecessorCodebook =
        file.section(codebookBytes, "predecessor-codebook");
    result.successorCodebook =
        file.section(codebookBytes, "successor-codebook");
    if (files.hasMaskEmbedding())
      result.maskEmbedding = file.section(uint64_t{layout.hiddenSize} * kBFloat16Bytes, "mask-embedding");
    file.finish();
    result.files.push_back(file.record());
  }

  result.actualAllocatedBytes = metal::allocationDelta(
      allocationBaseline, backend.memoryStats().allocatedBytes);
  return result;
}

} // namespace splash::model
