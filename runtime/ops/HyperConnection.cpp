#include "ops/HyperConnection.hpp"

#include "metal/abi/HyperConnection.h"
#include "ops/BufferExtent.hpp"

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace splash::ops {
namespace {

constexpr uint32_t kThreads = HYPER_CONNECTION_ROW_THREADS;

void requireShape(HyperShape shape) {
  if (!shape.hidden || !shape.streams || shape.streams > HYPER_CONNECTION_MAXIMUM_STREAMS)
    throw std::invalid_argument("invalid hyper-connection shape");
}

uint32_t groups(uint32_t width) { return (width + kThreads - 1) / kThreads; }

HyperConnectionParams hyperParams(HyperShape shape, uint32_t rows, bool inject = false) {
  return {rows, shape.hidden, shape.streams, shape.rank, inject ? 1u : 0u};
}

// The bytes of `rows` rows of the fp32 streams, of `rows` bf16 rows of
// `width` values, and of `rows` rows' injection weights, an fp32 per stream.
uint64_t streamBytes(HyperShape shape, uint32_t rows) { return uint64_t{rows} * shape.width() * sizeof(float); }
uint64_t bfloat16Bytes(uint32_t rows, uint32_t width) { return uint64_t{rows} * width * sizeof(uint16_t); }
uint64_t weightBytes(HyperShape shape, uint32_t rows) { return uint64_t{rows} * shape.streams * sizeof(float); }

// The loop adapter's kernels are the norm's shapes (hyper_connection_norm_compiled).
void requireLoopShape(HyperShape shape) {
  requireShape(shape);
  if (shape.streams != HYPER_CONNECTION_MAXIMUM_STREAMS || !hyper_connection_norm_compiled(shape.hidden))
    throw std::invalid_argument("no loop adapter kernel for the shape");
}

} // namespace

std::string hyperNormKernel(bool quarters, uint32_t hidden, bool combines) {
  return std::string(combines ? "hyper_connection_combine_norm_" : "hyper_connection_norm_") +
         (quarters ? "quarters_" : "loaded_") + std::to_string(hidden);
}

void HyperConnection::addInit(metal::CommandGraph &graph, metal::MetalBuffer embedding, metal::MetalBuffer streams,
                              HyperShape shape, uint32_t rows, bool bf16Streams) {
  requireShape(shape);
  requireBytes(embedding, bfloat16Bytes(rows, shape.hidden), "hyper-connection embedding");
  requireBytes(streams, bf16Streams ? bfloat16Bytes(rows, shape.width()) : streamBytes(shape, rows),
               "hyper-connection streams");
  if (bf16Streams && shape.hidden % 4u == 0u) {
    graph.add("hyper_connection_init_bf16", {std::move(embedding), std::move(streams)}, hyperParams(shape, rows),
              {rows, groups(shape.hidden / 4u), 1}, {kThreads, 1, 1});
    return;
  }
  graph.add("hyper_connection_init", {std::move(embedding), std::move(streams)}, hyperParams(shape, rows),
            {rows, groups(shape.hidden), 1}, {kThreads, 1, 1});
}

void HyperConnection::addNorm(metal::CommandGraph &graph, metal::MetalBuffer streams, const NormWeights &norm,
                              metal::MetalBuffer inject, metal::MetalBuffer normalized, metal::MetalBuffer weights,
                              HyperShape shape, uint32_t rows, metal::MetalBuffer branch) {
  requireShape(shape);
  if (shape.streams != HYPER_CONNECTION_MAXIMUM_STREAMS || !hyper_connection_norm_compiled(shape.hidden))
    throw std::invalid_argument("no hyper-connection norm kernel for the shape");
  if (!norm.float32) throw std::invalid_argument("the hyper-connection norm is not F32");
  const bool injects = static_cast<bool>(inject), combines = static_cast<bool>(branch);
  requireBytes(streams, streamBytes(shape, rows), "hyper-connection streams");
  requireBytes(norm.buffer, norm.bytes(shape.width()), "hyper-connection norm");
  requireBytes(normalized, bfloat16Bytes(rows, shape.width()), "hyper-connection normalized");
  if (injects)
    requireBytes(inject, uint64_t{shape.streams} * shape.width() * sizeof(float), "hyper-connection injection");
  if (injects || combines) requireBytes(weights, weightBytes(shape, rows), "hyper-connection weight");
  if (combines) requireBytes(branch, bfloat16Bytes(rows, shape.hidden), "hyper-connection branch");
  // A mix binds its norm in the slots it does not use.
  std::vector<metal::MetalBuffer> bindings{std::move(streams),
                                           norm.buffer,
                                           injects ? inject : norm.buffer,
                                           std::move(normalized),
                                           injects || combines ? weights : norm.buffer,
                                           combines ? branch : norm.buffer};
  // An injecting mix of decode's few rows runs a threadgroup of a quarter per
  // stream each, the rest one of kThreads (kernels/shared/hyper_connection.metal).
  const bool quarters = injects && rows <= HYPER_CONNECTION_NORM_QUARTER_ROWS;
  graph.add(hyperNormKernel(quarters, shape.hidden, combines), std::move(bindings),
            hyperParams(shape, rows, injects), {rows, 1, 1},
            {quarters ? HYPER_CONNECTION_NORM_QUARTER_THREADS : kThreads, 1, 1});
}

PreparedInput HyperConnection::addNormPrefillInt8(metal::CommandGraph &graph, metal::MetalBuffer streams,
                                                  const NormWeights &norm, metal::MetalBuffer inject,
                                                  metal::MetalBuffer normalized, metal::MetalBuffer weights,
                                                  HyperShape shape, uint32_t rows, LinearScratch scratch,
                                                  uint32_t storageRows, metal::MetalBuffer branch) {
  requireShape(shape);
  if (shape.streams != HYPER_CONNECTION_MAXIMUM_STREAMS || !hyper_connection_norm_compiled(shape.hidden))
    throw std::invalid_argument("no hyper-connection norm kernel for the shape");
  if (!norm.float32) throw std::invalid_argument("the hyper-connection norm is not F32");
  const bool injects = static_cast<bool>(inject), combines = static_cast<bool>(branch);
  requireBytes(streams, streamBytes(shape, rows), "hyper-connection streams");
  requireBytes(norm.buffer, norm.bytes(shape.width()), "hyper-connection norm");
  requireBytes(normalized, bfloat16Bytes(rows, shape.width()), "hyper-connection normalized");
  requireBytes(scratch.input, gguf_prefill_int8_table_bytes(shape.width(), storageRows), "prefill int8 codes");
  requireBytes(scratch.sums, gguf_prefill_int8_scale_bytes(shape.width(), storageRows), "prefill int8 scales");
  if (injects)
    requireBytes(inject, uint64_t{shape.streams} * shape.width() * sizeof(float), "hyper-connection injection");
  if (injects || combines) requireBytes(weights, weightBytes(shape, rows), "hyper-connection weight");
  if (combines) requireBytes(branch, bfloat16Bytes(rows, shape.hidden), "hyper-connection branch");
  std::vector<metal::MetalBuffer> bindings{std::move(streams),
                                           norm.buffer,
                                           injects ? inject : norm.buffer,
                                           normalized,
                                           injects || combines ? weights : norm.buffer,
                                           combines ? branch : norm.buffer,
                                           scratch.input,
                                           scratch.sums};
  const std::string kernel = std::string(combines ? "hyper_connection_combine_norm_loaded_q8_"
                                                  : "hyper_connection_norm_loaded_q8_") +
                             std::to_string(shape.hidden);
  graph.add(kernel, std::move(bindings), HyperConnectionQ8Params{hyperParams(shape, rows, injects), storageRows},
            {rows, 1, 1}, {kThreads, 1, 1});
  return {std::move(normalized), LinearInput::PrefillInt8};
}

PreparedInput HyperConnection::addNormPlain8(metal::CommandGraph &graph, metal::MetalBuffer streams,
                                             const NormWeights &norm, metal::MetalBuffer inject,
                                             metal::MetalBuffer normalized, metal::MetalBuffer weights,
                                             HyperShape shape, uint32_t rows, LinearScratch scratch,
                                             metal::MetalBuffer branch, bool q8Only, bool bf16Streams) {
  requireShape(shape);
  if (shape.streams != HYPER_CONNECTION_MAXIMUM_STREAMS || !hyper_connection_norm_compiled(shape.hidden))
    throw std::invalid_argument("no hyper-connection norm kernel for the shape");
  if (!norm.float32) throw std::invalid_argument("the hyper-connection norm is not F32");
  if (bf16Streams && shape.hidden != 2048u)
    throw std::invalid_argument("bf16 streams require hidden 2048");
  const bool injects = static_cast<bool>(inject), combines = static_cast<bool>(branch);
  requireBytes(streams, bf16Streams ? bfloat16Bytes(rows, shape.width()) : streamBytes(shape, rows),
               "hyper-connection streams");
  requireBytes(norm.buffer, norm.bytes(shape.width()), "hyper-connection norm");
  requireBytes(normalized, bfloat16Bytes(rows, shape.width()), "hyper-connection normalized");
  requireBytes(scratch.input, uint64_t{rows} * shape.width(), "plain8 hyper codes");
  requireBytes(scratch.sums, uint64_t{rows} * shape.streams * sizeof(float), "plain8 hyper scales");
  if (injects)
    requireBytes(inject, uint64_t{shape.streams} * shape.width() * sizeof(float), "hyper-connection injection");
  if (injects || combines) requireBytes(weights, weightBytes(shape, rows), "hyper-connection weight");
  if (combines) requireBytes(branch, bfloat16Bytes(rows, shape.hidden), "hyper-connection branch");
  std::vector<metal::MetalBuffer> bindings{std::move(streams),
                                           norm.buffer,
                                           injects ? inject : norm.buffer,
                                           normalized,
                                           injects || combines ? weights : norm.buffer,
                                           combines ? branch : norm.buffer,
                                           scratch.input,
                                           scratch.sums};
  // Wave 20C-v2: For hidden == 2048, prefer the 2-barrier float4-vectorized 256-thread loaded kernel over the
  // 1024-thread scalar mem_device-flushing quarters kernel (halves memory traffic, eliminates 4x x re-reads & L1 flush).
  const bool quarters = !q8Only && injects && rows <= HYPER_CONNECTION_NORM_QUARTER_ROWS && shape.hidden != 2048u;
  const bool useQ8Only = q8Only && !quarters && shape.hidden == 2048u;
  const std::string kernel = std::string(combines ? "hyper_connection_combine_norm_" : "hyper_connection_norm_") +
                             (quarters ? "quarters_plain8_" : (useQ8Only ? "loaded_plain8_q8only_" : "loaded_plain8_")) +
                             (bf16Streams ? "bf16_" : "") + std::to_string(shape.hidden);
  graph.add(kernel, std::move(bindings), hyperParams(shape, rows, injects), {rows, 1, 1},
            {quarters ? HYPER_CONNECTION_NORM_QUARTER_THREADS : kThreads, 1, 1});
  return {std::move(normalized), LinearInput::PrefillInt8};
}

PreparedInput HyperConnection::addMoeCombineNormPlain8(
    metal::CommandGraph &graph, metal::MetalBuffer streams, const NormWeights &norm, metal::MetalBuffer inject,
    metal::MetalBuffer normalized, metal::MetalBuffer weights, HyperShape shape, uint32_t rows, LinearScratch scratch,
    metal::MetalBuffer expertOutput, metal::MetalBuffer routeRows, metal::MetalBuffer routingWeights,
    uint32_t routesPerRow, bool q8Only, bool bf16Streams) {
  requireShape(shape);
  if (shape.streams != HYPER_CONNECTION_MAXIMUM_STREAMS || shape.hidden != 2048u || !routesPerRow)
    throw std::invalid_argument("no fused MoE hyper-connection norm kernel for the shape");
  if (!norm.float32) throw std::invalid_argument("the hyper-connection norm is not F32");
  const bool injects = static_cast<bool>(inject);
  requireBytes(streams, bf16Streams ? bfloat16Bytes(rows, shape.width()) : streamBytes(shape, rows),
               "hyper-connection streams");
  requireBytes(norm.buffer, norm.bytes(shape.width()), "hyper-connection norm");
  requireBytes(normalized, bfloat16Bytes(rows, shape.width()), "hyper-connection normalized");
  requireBytes(weights, weightBytes(shape, rows), "hyper-connection weight");
  requireBytes(scratch.input, uint64_t{rows} * shape.width(), "plain8 hyper codes");
  requireBytes(scratch.sums, uint64_t{rows} * shape.streams * sizeof(float), "plain8 hyper scales");
  const uint64_t routes = uint64_t{rows} * routesPerRow;
  requireBytes(expertOutput, routes * shape.hidden * sizeof(uint16_t), "moe hyper expert output");
  requireBytes(routeRows, routes * sizeof(uint32_t), "moe hyper route rows");
  requireBytes(routingWeights, routes * sizeof(float), "moe hyper routing weights");
  if (injects)
    requireBytes(inject, uint64_t{shape.streams} * shape.width() * sizeof(float), "hyper-connection injection");
  std::vector<metal::MetalBuffer> bindings{std::move(streams),
                                           norm.buffer,
                                           injects ? inject : norm.buffer,
                                           normalized,
                                           std::move(weights),
                                           std::move(expertOutput),
                                           std::move(routeRows),
                                           std::move(routingWeights),
                                           scratch.input,
                                           scratch.sums};
  // Wave 20C-v2: Always use the 2-barrier float4-vectorized 256-thread loaded kernel (simd_shuffle MoE combine,
  // zero b_tg scatter, zero mem_device flush, zero 4x x DRAM re-reads).
  const bool quarters = false;
  const char *kernel =
      bf16Streams
          ? (quarters ? "hyper_connection_moe_combine_norm_quarters_plain8_bf16_2048"
                      : (q8Only ? "hyper_connection_moe_combine_norm_loaded_plain8_q8only_bf16_2048"
                                : "hyper_connection_moe_combine_norm_loaded_plain8_bf16_2048"))
          : (quarters ? "hyper_connection_moe_combine_norm_quarters_plain8_2048"
                      : (q8Only ? "hyper_connection_moe_combine_norm_loaded_plain8_q8only_2048"
                                : "hyper_connection_moe_combine_norm_loaded_plain8_2048"));
  graph.add(kernel, std::move(bindings), HyperConnectionMoeParams{hyperParams(shape, rows, injects), routesPerRow},
            {rows, 1, 1}, {quarters ? HYPER_CONNECTION_NORM_QUARTER_THREADS : kThreads, 1, 1});
  return {std::move(normalized), LinearInput::PrefillInt8};
}

PreparedInput HyperConnection::addLow(metal::CommandGraph &graph, metal::MetalBuffer low, HyperShape shape,
                                      uint32_t rows, LinearScratch scratch, LinearInput layout) {
  requireShape(shape);
  requireBytes(low, bfloat16Bytes(rows, shape.rank), "hyper-connection low");
  if (layout == LinearInput::Plain) {
    graph.add("hyper_connection_low", {std::move(low)}, hyperParams(shape, rows), {groups(rows * shape.rank), 1, 1},
              {kThreads, 1, 1});
    return {};
  }
  requireTableScratch(scratch, layout, shape.rank, rows);
  graph.add(std::string("hyper_connection_low") + tableSuffix(layout), {low, scratch.input, scratch.sums},
            hyperParams(shape, rows), {rows, 1, 1}, {kThreads, 1, 1});
  return {std::move(low), layout};
}

PreparedInput HyperConnection::addLowPrefillInt8(metal::CommandGraph &graph, metal::MetalBuffer low, HyperShape shape,
                                                 uint32_t rows, LinearScratch scratch, uint32_t storageRows) {
  requireShape(shape);
  requireBytes(low, bfloat16Bytes(rows, shape.rank), "hyper-connection low");
  requireBytes(scratch.input, gguf_prefill_int8_table_bytes(shape.rank, storageRows), "prefill int8 codes");
  requireBytes(scratch.sums, gguf_prefill_int8_scale_bytes(shape.rank, storageRows), "prefill int8 scales");
  graph.add("hyper_connection_low_q8", {low, scratch.input, scratch.sums},
            HyperConnectionQ8Params{hyperParams(shape, rows), storageRows}, {rows, 1, 1}, {128, 1, 1});
  return {std::move(low), LinearInput::PrefillInt8};
}

PreparedInput HyperConnection::addMix(metal::CommandGraph &graph, metal::MetalBuffer normalized,
                                      metal::MetalBuffer gate, metal::MetalBuffer mixed, HyperShape shape,
                                      uint32_t rows, LinearScratch scratch, LinearInput layout) {
  requireShape(shape);
  requireBytes(normalized, bfloat16Bytes(rows, shape.width()), "hyper-connection normalized");
  requireBytes(gate, bfloat16Bytes(rows, shape.width()), "hyper-connection gate");
  requireBytes(mixed, bfloat16Bytes(rows, shape.hidden), "hyper-connection mix");
  if (layout == LinearInput::Plain) {
    if (rows >= 64 && shape.hidden % 4 == 0) {
      graph.add("hyper_connection_mix_vec4", {std::move(normalized), std::move(gate), std::move(mixed)},
                hyperParams(shape, rows), {rows, groups(shape.hidden / 4), 1}, {kThreads, 1, 1});
    } else {
      graph.add("hyper_connection_mix", {std::move(normalized), std::move(gate), std::move(mixed)},
                hyperParams(shape, rows), {rows, groups(shape.hidden), 1}, {kThreads, 1, 1});
    }
    return {};
  }
  // Each threadgroup writes whole spans of its 256 values.
  if (shape.hidden % kThreads) throw std::invalid_argument("a mix table takes whole threadgroups of values");
  requireTableScratch(scratch, layout, shape.hidden, rows);
  graph.add(std::string("hyper_connection_mix") + tableSuffix(layout),
            {std::move(normalized), std::move(gate), mixed, scratch.input, scratch.sums}, hyperParams(shape, rows),
            {rows, groups(shape.hidden), 1}, {kThreads, 1, 1});
  return {std::move(mixed), layout};
}

void HyperConnection::addCombine(metal::CommandGraph &graph, metal::MetalBuffer streams, metal::MetalBuffer branch,
                                 metal::MetalBuffer weights, HyperShape shape, uint32_t rows, bool bf16Streams) {
  requireShape(shape);
  requireBytes(streams, bf16Streams ? bfloat16Bytes(rows, shape.width()) : streamBytes(shape, rows),
               "hyper-connection streams");
  requireBytes(branch, bfloat16Bytes(rows, shape.hidden), "hyper-connection branch");
  requireBytes(weights, weightBytes(shape, rows), "hyper-connection weight");
  if (rows >= 64 && shape.hidden % 4 == 0) {
    graph.add(bf16Streams ? "hyper_connection_combine_vec4_bf16" : "hyper_connection_combine_vec4",
              {std::move(streams), std::move(branch), std::move(weights)},
              hyperParams(shape, rows), {rows, groups(shape.hidden / 4), 1}, {kThreads, 1, 1});
  } else {
    graph.add(bf16Streams ? "hyper_connection_combine_bf16" : "hyper_connection_combine",
              {std::move(streams), std::move(branch), std::move(weights)},
              hyperParams(shape, rows), {rows, groups(shape.hidden), 1}, {kThreads, 1, 1});
  }
}

void HyperConnection::addStreamMean(metal::CommandGraph &graph, metal::MetalBuffer streams,
                                    metal::MetalBuffer destination, RowRegion to, HyperShape shape, uint32_t rows,
                                    bool bf16Streams) {
  requireShape(shape);
  if (!rows || uint64_t{to.column} + shape.hidden > to.stride) throw std::invalid_argument("invalid stream mean");
  requireBytes(streams, bf16Streams ? bfloat16Bytes(rows, shape.width()) : streamBytes(shape, rows),
               "stream mean input");
  requireBytes(destination, (uint64_t{to.row} + rows) * to.stride * sizeof(uint16_t), "stream mean output");
  const HyperStreamMeanParams mean{rows, shape.hidden, shape.streams, to.row, to.stride, to.column};
  if (bf16Streams && shape.hidden % 4u == 0u) {
    graph.add("hyper_connection_stream_mean_bf16", {std::move(streams), std::move(destination)}, mean,
              {rows, groups(shape.hidden / 4u), 1}, {kThreads, 1, 1});
    return;
  }
  graph.add("hyper_connection_stream_mean", {std::move(streams), std::move(destination)}, mean,
            {rows, groups(shape.hidden), 1}, {kThreads, 1, 1});
}

void HyperConnection::addLoopEntry(metal::CommandGraph &graph, const HyperLoopEntry &entry, HyperShape shape,
                                   uint32_t rows) {
  requireLoopShape(shape);
  const uint64_t streams = streamBytes(shape, rows), gate = streamBytes(shape, 1);
  requireBytes(entry.streams, streams, "loop entry streams");
  requireBytes(entry.exits, streams, "loop entry exits");
  requireBytes(entry.anchor, streams, "loop entry anchor");
  requireBytes(entry.delta, streams, "loop entry delta");
  if (!entry.exitNorm.float32) throw std::invalid_argument("the loop entry's norm is not F32");
  requireBytes(entry.exitNorm.buffer, gate, "loop entry norm");
  requireBytes(entry.stateGate, gate, "loop entry state gate");
  requireBytes(entry.mixGate, gate, "loop entry mix gate");
  graph.add("loop_adapter_entry_" + std::to_string(shape.hidden),
            {entry.streams, entry.exits, entry.anchor, entry.delta, entry.exitNorm.buffer, entry.stateGate,
             entry.mixGate},
            hyperParams(shape, rows), {rows, 1, 1}, {kThreads, 1, 1});
}

void HyperConnection::addLoopMixer(metal::CommandGraph &graph, metal::MetalBuffer streams, metal::MetalBuffer delta,
                                   metal::MetalBuffer kappa, metal::MetalBuffer gamma, HyperShape shape,
                                   uint32_t rows) {
  requireLoopShape(shape);
  requireBytes(streams, streamBytes(shape, rows), "loop mixer streams");
  requireBytes(delta, streamBytes(shape, rows), "loop mixer delta");
  requireBytes(kappa, streamBytes(shape, 1), "loop mixer kappa");
  requireBytes(gamma, streamBytes(shape, 1), "loop mixer gamma");
  graph.add("loop_adapter_mixer_" + std::to_string(shape.hidden),
            {std::move(streams), std::move(delta), std::move(kappa), std::move(gamma)}, hyperParams(shape, rows),
            {rows, 1, 1}, {kThreads, 1, 1});
}

void HyperConnection::addLoopContrastive(metal::CommandGraph &graph, metal::MetalBuffer streams,
                                         metal::MetalBuffer reference, HyperShape shape, uint32_t rows, float omega,
                                         bool rmsMatch) {
  requireLoopShape(shape);
  requireBytes(streams, streamBytes(shape, rows), "loop contrastive streams");
  requireBytes(reference, streamBytes(shape, rows), "loop contrastive reference");
  graph.add("loop_adapter_cd_" + std::to_string(shape.hidden), {std::move(streams), std::move(reference)},
            HyperLoopContrastiveParams{hyperParams(shape, rows), omega, rmsMatch ? 1u : 0u}, {rows, 1, 1},
            {kThreads, 1, 1});
}

} // namespace splash::ops
