#include "metal/abi/HyperConnection.h"
#include "metal/abi/KernelABI.h"
#include "metal/abi/QuantFormat.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/gguf_sgmatrix.h"
#include "metal/kernels/common/hyper_streams.h"
#include "metal/kernels/common/int8_activations.h"
#include "metal/kernels/common/rms_inverse.h"

#include <metal_stdlib>

using namespace metal;

// Hyper-connections (metal/abi/HyperConnection.h, the Qwen4 architecture's:
// model/Qwen4Exp.hpp). The residual streams are fp32 [rows][streams][hidden];
// the projections between these kernels read and write bf16 rows.

// Writes the lane's two values of span `span` of row `row` into the row's
// 8-row tile of the Table16 table the register-tile projection reading the
// rows takes (gguf_sg::Table16, as decode_linear_gguf_prepare writes it).
inline void hyper_table16_write(device bfloat *table, device float *sums, uint width, uint span, uint row,
                                uint lane, bfloat a, bfloat b) {
  gguf_sg::Table16::write(table + ulong(row / gguf_sg::kRows) * width * gguf_sg::kRows,
                          sums + ulong(row / gguf_sg::kRows) * gguf_sg::Table16::sums_per_tile(width), width,
                          span, row % gguf_sg::kRows, lane, a, b);
}

// The first mix step of a row: each stream's RMS norm times the mix's norm
// weights (the GGUF stores 1 + w) into bf16 rows of streams * hidden, and, when
// it injects, the injection weights 2 sigmoid(inject(normalized) / streams) of
// the block's output into each stream. Its kernels are compiled for kStreams
// streams of kNormHidden values, a kernel pair for each width of
// HYPER_CONNECTION_NORM_WIDTHS, as a thread holds kNormValues of each stream.
// Each takes every load of a pass before the pass's arithmetic: at decode's few
// rows, a threadgroup per row that waits on each load in turn runs
// latency-bound. The two sum alike, so a row's output and weights are bit for
// bit the same whichever of them runs it. They write no table: a register-tile
// down projection prepares its own (decode_linear_gguf_prepare, a simdgroup per
// span and row over the whole GPU). A threadgroup per row writing its row's
// table stores two bytes at a time into a lane's eight-row tiles from one core,
// which costs 1.5 to 5.2 us per mix more than the plain norm and that
// preparation.
//
// A combining pair (kCombines, hyper_connection_combine_norm_*) first adds the
// block output before the mix into the streams, as hyper_connection_combine
// does, by the injection weights the mix before wrote, and stores the streams
// it then normalizes: a combine of its own took 2.2 us a mix at 16 rows on a
// 16-core M5 Pro, nearly all of it its dispatch. A row's threads read those
// weights before any of them writes the mix's own.

// A stream value after the combine of a block's output `branch` by the
// stream's injection weight.
inline float hyper_combined(float x, float branch, float weight) { return x + branch * weight; }

// Prefill's rows, and a mix that injects nothing: a threadgroup of
// kRowThreads threads per row; vectorized float4/bfloat4 coalesced memory ops when hidden is a multiple of 4*kRowThreads.
template <uint kNormHidden, bool kCombines>
inline void hyper_norm_loaded_row(device float *streams, device const float *norm, device const float *inject,
                                  device bfloat *normalized, device float *weights, device const bfloat *branch,
                                  constant HyperConnectionParams &p, uint row, uint tid, uint lane, uint sg,
                                  threadgroup float *scratch) {
  constexpr uint kNormValues = kNormHidden / kRowThreads; // per thread and stream
  static_assert(kNormHidden % kRowThreads == 0, "a thread's values per stream are whole");
  if (row >= p.rows) return;
  const uint width = kStreams * kNormHidden;
  device float *x = streams + ulong(row) * width;
  if constexpr (kNormHidden % (kRowThreads * 4) == 0) {
    constexpr uint kNormVecs = kNormValues / 4;
    float4 xs[kStreams][kNormVecs];
    for (uint s = 0; s < kStreams; ++s)
      for (uint v = 0; v < kNormVecs; ++v)
        xs[s][v] = *reinterpret_cast<device const float4 *>(x + s * kNormHidden + (tid + v * kRowThreads) * 4);
    if (kCombines) {
      float4 b[kNormVecs];
      float w[kStreams];
      for (uint v = 0; v < kNormVecs; ++v)
        b[v] = float4(*reinterpret_cast<device const bfloat4 *>(branch + ulong(row) * kNormHidden + (tid + v * kRowThreads) * 4));
      for (uint s = 0; s < kStreams; ++s) w[s] = weights[row * kStreams + s];
      for (uint s = 0; s < kStreams; ++s)
        for (uint v = 0; v < kNormVecs; ++v) {
          xs[s][v] = xs[s][v] + b[v] * w[s];
          *reinterpret_cast<device float4 *>(x + s * kNormHidden + (tid + v * kRowThreads) * 4) = xs[s][v];
        }
    }
    float sums[kStreams] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint s = 0; s < kStreams; ++s)
      for (uint v = 0; v < kNormVecs; ++v) {
#pragma clang fp reassociate(off) contract(off)
        const float4 sq = xs[s][v] * xs[s][v];
        sums[s] += (sq.x + sq.y) + (sq.z + sq.w);
      }
    reduce_streams(sums, kStreams, scratch, lane, sg);
    float scale[kStreams];
    for (uint s = 0; s < kStreams; ++s) scale[s] = rsqrt(sums[s] / kNormHidden + kRmsEpsilon);
    float dots[kStreams] = {0.0f, 0.0f, 0.0f, 0.0f};
    device bfloat *out = normalized + ulong(row) * width;
    for (uint s = 0; s < kStreams; ++s) {
      float4 ns[kNormVecs];
      for (uint v = 0; v < kNormVecs; ++v)
        ns[v] = *reinterpret_cast<device const float4 *>(norm + s * kNormHidden + (tid + v * kRowThreads) * 4);
      for (uint v = 0; v < kNormVecs; ++v) {
        const uint c = s * kNormHidden + (tid + v * kRowThreads) * 4;
        const float4 val = xs[s][v] * scale[s] * ns[v];
        *reinterpret_cast<device bfloat4 *>(out + c) = bfloat4(val);
        if (p.inject) {
          for (uint j = 0; j < kStreams; ++j) {
#pragma clang fp reassociate(off) contract(off)
            const float4 wj = *reinterpret_cast<device const float4 *>(inject + ulong(j) * width + c);
            const float4 prod = wj * val;
            dots[j] += (prod.x + prod.y) + (prod.z + prod.w);
          }
        }
      }
    }
    if (!p.inject) return;
    reduce_streams(dots, kStreams, scratch, lane, sg);
    if (tid < kStreams) weights[row * kStreams + tid] = 2.0f * splash_sigmoid(dots[tid] / kStreams);
    return;
  }
  float xs[kStreams][kNormValues];
  for (uint s = 0; s < kStreams; ++s)
    for (uint i = 0; i < kNormValues; ++i) xs[s][i] = x[s * kNormHidden + tid + i * kRowThreads];
  if (kCombines) {
    float b[kNormValues], w[kStreams];
    for (uint i = 0; i < kNormValues; ++i) b[i] = float(branch[ulong(row) * kNormHidden + tid + i * kRowThreads]);
    for (uint s = 0; s < kStreams; ++s) w[s] = weights[row * kStreams + s];
    for (uint s = 0; s < kStreams; ++s)
      for (uint i = 0; i < kNormValues; ++i) {
        xs[s][i] = hyper_combined(xs[s][i], b[i], w[s]);
        x[s * kNormHidden + tid + i * kRowThreads] = xs[s][i];
      }
  }
  float sums[kStreams] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint s = 0; s < kStreams; ++s)
    for (uint i = 0; i < kNormValues; ++i) sums[s] += xs[s][i] * xs[s][i];
  reduce_streams(sums, kStreams, scratch, lane, sg);
  float scale[kStreams];
  for (uint s = 0; s < kStreams; ++s) scale[s] = rsqrt(sums[s] / kNormHidden + kRmsEpsilon);
  float dots[kStreams] = {0.0f, 0.0f, 0.0f, 0.0f};
  device bfloat *out = normalized + ulong(row) * width;
  for (uint s = 0; s < kStreams; ++s) {
    float ns[kNormValues];
    for (uint i = 0; i < kNormValues; ++i) ns[i] = norm[s * kNormHidden + tid + i * kRowThreads];
    for (uint i = 0; i < kNormValues; ++i) {
      const uint c = s * kNormHidden + tid + i * kRowThreads;
      const float v = xs[s][i] * scale[s] * ns[i];
      out[c] = bfloat(v);
      if (p.inject)
        for (uint j = 0; j < kStreams; ++j) dots[j] += inject[ulong(j) * width + c] * v;
    }
  }
  if (!p.inject) return;
  reduce_streams(dots, kStreams, scratch, lane, sg);
  if (tid < kStreams) weights[row * kStreams + tid] = 2.0f * splash_sigmoid(dots[tid] / kStreams);
}

// Decode's rows of an injecting mix: a threadgroup of
// HYPER_CONNECTION_NORM_QUARTER_THREADS threads per row, whose quarter q stands for the
// loaded row's threadgroup in stream q's sum and in injection weight q's dot:
// each of its threads sums its values of stream q, then runs injection dot q
// over every stream's values in order, and writes stream q's normalized
// values. Combining, each thread stores its values of stream q, which the
// dots of every quarter read once the threadgroup's stores are in memory.
template <uint kNormHidden, bool kCombines>
inline void hyper_norm_quarter_row(device float *streams, device const float *norm, device const float *inject,
                                   device bfloat *normalized, device float *weights, device const bfloat *branch,
                                   constant HyperConnectionParams &p, uint row, uint thread_id, uint lane,
                                   uint simdgroup, threadgroup float *scratch, threadgroup float *scales) {
  constexpr uint kNormValues = kNormHidden / kRowThreads; // per thread and stream
  static_assert(kNormHidden % kRowThreads == 0, "a thread's values per stream are whole");
  if (row >= p.rows) return;
  const uint q = thread_id / kRowThreads, tid = thread_id % kRowThreads;
  const uint width = kStreams * kNormHidden;
  device float *x = streams + ulong(row) * width;
  if constexpr (kNormHidden % (kRowThreads * 4) == 0) {
    constexpr uint kNormVecs = kNormValues / 4;
    float4 mine[kNormVecs];
    for (uint v = 0; v < kNormVecs; ++v)
      mine[v] = *reinterpret_cast<device const float4 *>(x + q * kNormHidden + (tid + v * kRowThreads) * 4);
    if (kCombines) {
      float4 b[kNormVecs];
      for (uint v = 0; v < kNormVecs; ++v)
        b[v] = float4(*reinterpret_cast<device const bfloat4 *>(branch + ulong(row) * kNormHidden + (tid + v * kRowThreads) * 4));
      const float w = weights[row * kStreams + q];
      for (uint v = 0; v < kNormVecs; ++v) {
        mine[v] = mine[v] + b[v] * w;
        *reinterpret_cast<device float4 *>(x + q * kNormHidden + (tid + v * kRowThreads) * 4) = mine[v];
      }
    }
    float sum = 0.0f;
    for (uint v = 0; v < kNormVecs; ++v) {
#pragma clang fp reassociate(off) contract(off)
      const float4 sq = mine[v] * mine[v];
      sum += (sq.x + sq.y) + (sq.z + sq.w);
    }
    sum = simd_sum(sum);
    if (lane == 0) scratch[simdgroup] = sum;
    if (kCombines) threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    else threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
      float total = 0.0f;
      for (uint g = 0; g < kSimdgroups; ++g) total += scratch[q * kSimdgroups + g];
      scales[q] = rsqrt(total / kNormHidden + kRmsEpsilon);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device bfloat *out = normalized + ulong(row) * width;
    float dot = 0.0f;
    if (!p.inject) {
      for (uint v = 0; v < kNormVecs; ++v) {
        const uint c = q * kNormHidden + (tid + v * kRowThreads) * 4;
        const float4 n4 = *reinterpret_cast<device const float4 *>(norm + c);
        *reinterpret_cast<device bfloat4 *>(out + c) = bfloat4(mine[v] * scales[q] * n4);
      }
      return;
    }
    device const float *w = inject + ulong(q) * width;
    for (uint s = 0; s < kStreams; ++s) {
      const float scale = scales[s];
      float4 xv[kNormVecs], ns[kNormVecs], ws[kNormVecs];
      for (uint v = 0; v < kNormVecs; ++v) {
        const uint c = s * kNormHidden + (tid + v * kRowThreads) * 4;
        xv[v] = *reinterpret_cast<device const float4 *>(x + c);
        ns[v] = *reinterpret_cast<device const float4 *>(norm + c);
        ws[v] = *reinterpret_cast<device const float4 *>(w + c);
      }
      for (uint v = 0; v < kNormVecs; ++v) {
#pragma clang fp reassociate(off) contract(off)
        const uint c = s * kNormHidden + (tid + v * kRowThreads) * 4;
        const float4 val = xv[v] * scale * ns[v];
        if (s == q) *reinterpret_cast<device bfloat4 *>(out + c) = bfloat4(val);
        const float4 prod = ws[v] * val;
        dot += (prod.x + prod.y) + (prod.z + prod.w);
      }
    }
    dot = simd_sum(dot);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) scratch[simdgroup] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != 0) return;
    float total = 0.0f;
    for (uint g = 0; g < kSimdgroups; ++g) total += scratch[q * kSimdgroups + g];
    weights[row * kStreams + q] = 2.0f * splash_sigmoid(total / kStreams);
    return;
  }
  float mine[kNormValues];
  for (uint i = 0; i < kNormValues; ++i) mine[i] = x[q * kNormHidden + tid + i * kRowThreads];
  if (kCombines) {
    float b[kNormValues];
    for (uint i = 0; i < kNormValues; ++i) b[i] = float(branch[ulong(row) * kNormHidden + tid + i * kRowThreads]);
    const float w = weights[row * kStreams + q];
    for (uint i = 0; i < kNormValues; ++i) {
      mine[i] = hyper_combined(mine[i], b[i], w);
      x[q * kNormHidden + tid + i * kRowThreads] = mine[i];
    }
  }
  float sum = 0.0f;
  for (uint i = 0; i < kNormValues; ++i) sum += mine[i] * mine[i];
  // The threadgroup's simdgroup `simdgroup` is quarter q's simdgroup
  // simdgroup % kSimdgroups.
  sum = simd_sum(sum);
  if (lane == 0) scratch[simdgroup] = sum;
  if (kCombines) threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  else threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float total = 0.0f;
    for (uint g = 0; g < kSimdgroups; ++g) total += scratch[q * kSimdgroups + g];
    scales[q] = rsqrt(total / kNormHidden + kRmsEpsilon);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device bfloat *out = normalized + ulong(row) * width;
  float dot = 0.0f;
  if (!p.inject) {
    for (uint i = 0; i < kNormValues; ++i) {
      const uint c = q * kNormHidden + tid + i * kRowThreads;
      out[c] = bfloat(mine[i] * scales[q] * norm[c]);
    }
  } else {
    device const float *w = inject + ulong(q) * width;
    for (uint s = 0; s < kStreams; ++s) {
      const float scale = scales[s];
      float xv[kNormValues], ns[kNormValues], ws[kNormValues];
      for (uint i = 0; i < kNormValues; ++i) {
        const uint c = s * kNormHidden + tid + i * kRowThreads;
        xv[i] = x[c];
        ns[i] = norm[c];
        ws[i] = w[c];
      }
      for (uint i = 0; i < kNormValues; ++i) {
        const uint c = s * kNormHidden + tid + i * kRowThreads;
        const float v = xv[i] * scale * ns[i];
        if (s == q) out[c] = bfloat(v);
        dot += ws[i] * v;
      }
    }
  }
  if (!p.inject) return;
  dot = simd_sum(dot);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) scratch[simdgroup] = dot;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid != 0) return;
  float total = 0.0f;
  for (uint g = 0; g < kSimdgroups; ++g) total += scratch[q * kSimdgroups + g];
  weights[row * kStreams + q] = 2.0f * splash_sigmoid(total / kStreams);
}

// Bindings: the streams, the norm, the injection weights, the normalized
// rows, the mix's weights (combining, the mix before's until it writes its
// own) and the branch a combining pair adds (any buffer for the rest).
#define HYPER_NORM_ARGUMENTS                                                                                     \
  device float *streams [[buffer(0)]], device const float *norm [[buffer(1)]],                                  \
      device const float *inject [[buffer(2)]], device bfloat *normalized [[buffer(3)]],                        \
      device float *weights [[buffer(4)]], device const bfloat *branch [[buffer(5)]]

#define HYPER_NORM_KERNEL_PAIR(name, hidden, combines)                                                          \
  kernel void name##_loaded_##hidden(                                                                             \
      HYPER_NORM_ARGUMENTS, constant HyperConnectionParams &p [[buffer(6)]],                                      \
      uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],                        \
      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {                      \
    threadgroup float scratch[kSimdgroups * kStreams];                                                            \
    hyper_norm_loaded_row<hidden, combines>(streams, norm, inject, normalized, weights, branch, p, row, tid,      \
                                            lane, sg, scratch);                                                   \
  }                                                                                                               \
  kernel void name##_quarters_##hidden(                                                                           \
      HYPER_NORM_ARGUMENTS, constant HyperConnectionParams &p [[buffer(6)]],                                      \
      uint row [[threadgroup_position_in_grid]], uint thread_id [[thread_index_in_threadgroup]],                  \
      uint lane [[thread_index_in_simdgroup]], uint simdgroup [[simdgroup_index_in_threadgroup]]) {               \
    threadgroup float scratch[kStreams * kSimdgroups];                                                            \
    threadgroup float scales[kStreams];                                                                           \
    hyper_norm_quarter_row<hidden, combines>(streams, norm, inject, normalized, weights, branch, p, row,          \
                                             thread_id, lane, simdgroup, scratch, scales);                        \
  }
#define HYPER_NORM_KERNELS(hidden)                                                                              \
  HYPER_NORM_KERNEL_PAIR(hyper_connection_norm, hidden, false)                                                  \
  HYPER_NORM_KERNEL_PAIR(hyper_connection_combine_norm, hidden, true)

HYPER_CONNECTION_NORM_WIDTHS(HYPER_NORM_KERNELS)

#undef HYPER_NORM_KERNELS
#undef HYPER_NORM_KERNEL_PAIR
#undef HYPER_NORM_ARGUMENTS

// Fused hyper-connection norm (+ optional combine) + prefill int8 activation quantization for hyper.down.
// Each of the 8 simdgroups owns (kNormHidden / 512) contiguous 64-element groups per stream (lane l owns l and 32 + l),
// producing bit-identical int8 codes and scales to running gguf_prefill_int8_quantize afterwards with zero extra DRAM reads.
template <uint kNormHidden, bool kCombines>
inline void hyper_norm_loaded_q8_row(device float *streams, device const float *norm, device const float *inject,
                                     device bfloat *normalized, device float *weights, device const bfloat *branch,
                                     device char *codes, device float2 *scales,
                                     constant HyperConnectionQ8Params &qp, uint row, uint tid, uint lane, uint sg,
                                     threadgroup float *scratch, threadgroup uchar *qbuf_all) {
  constant HyperConnectionParams &p = qp.hyper;
  constexpr uint kGroupsPerStream = kNormHidden / 64u;
  constexpr uint kGroupsPerSG = kGroupsPerStream / kSimdgroups;
  static_assert(kNormHidden % (kSimdgroups * 64u) == 0, "each simdgroup owns whole 64-element groups");
  if (row >= p.rows) return;
  const uint width = kStreams * kNormHidden;
  device float *x = streams + ulong(row) * width;
  if constexpr (kGroupsPerSG % 2u == 0u) {
    // Dual-group float4 vectorized path: 16 lanes x float4 = one 64-element group, two groups per simdgroup in parallel.
    // Doubles memory vector width (float4/bfloat4), halves simdgroup_barriers, and hits 100% SIMD utilization on 128B codes stores.
    constexpr uint kPairsPerSG = kGroupsPerSG / 2u;
    const uint half_sg = lane >> 4;
    const uint in16 = lane & 15u;
    const uint half32 = (in16 >> 3) * 32u;
    const uint in32 = (in16 & 7u) * 4u;
    const uint pos0 = half32 + prefill_int8_position(quant_slot(in32 + 0u));
    const uint pos1 = half32 + prefill_int8_position(quant_slot(in32 + 1u));
    const uint pos2 = half32 + prefill_int8_position(quant_slot(in32 + 2u));
    const uint pos3 = half32 + prefill_int8_position(quant_slot(in32 + 3u));
    float4 xs[kStreams][kPairsPerSG];
    for (uint s = 0; s < kStreams; ++s) {
      for (uint pr = 0; pr < kPairsPerSG; ++pr) {
        const uint g_stream = sg * kGroupsPerSG + pr * 2u + half_sg;
        const uint base = s * kNormHidden + g_stream * 64u + in16 * 4u;
        xs[s][pr] = *reinterpret_cast<device const float4 *>(x + base);
      }
    }
    if constexpr (kCombines) {
      float4 b[kPairsPerSG];
      float w[kStreams];
      for (uint pr = 0; pr < kPairsPerSG; ++pr) {
        const uint g_stream = sg * kGroupsPerSG + pr * 2u + half_sg;
        const uint base = g_stream * 64u + in16 * 4u;
        b[pr] = float4(*reinterpret_cast<device const bfloat4 *>(branch + ulong(row) * kNormHidden + base));
      }
      for (uint s = 0; s < kStreams; ++s) w[s] = weights[row * kStreams + s];
      for (uint s = 0; s < kStreams; ++s) {
        for (uint pr = 0; pr < kPairsPerSG; ++pr) {
          const uint g_stream = sg * kGroupsPerSG + pr * 2u + half_sg;
          const uint base = s * kNormHidden + g_stream * 64u + in16 * 4u;
          xs[s][pr] = xs[s][pr] + b[pr] * w[s];
          *reinterpret_cast<device float4 *>(x + base) = xs[s][pr];
        }
      }
    }
    float sums[kStreams] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint s = 0; s < kStreams; ++s)
      for (uint pr = 0; pr < kPairsPerSG; ++pr) {
        const float4 sq = xs[s][pr] * xs[s][pr];
        sums[s] += (sq.x + sq.y) + (sq.z + sq.w);
      }
    reduce_streams(sums, kStreams, scratch, lane, sg);
    float scale[kStreams];
    for (uint s = 0; s < kStreams; ++s) scale[s] = rsqrt(sums[s] / kNormHidden + kRmsEpsilon);
    float dots[kStreams] = {0.0f, 0.0f, 0.0f, 0.0f};
    device bfloat *out = normalized + ulong(row) * width;
    threadgroup uchar *qbuf_pair = qbuf_all + sg * 128u;
    threadgroup uchar *qbuf_grp = qbuf_pair + half_sg * 64u;
    for (uint s = 0; s < kStreams; ++s) {
      for (uint pr = 0; pr < kPairsPerSG; ++pr) {
        const uint g_pair0 = sg * kGroupsPerSG + pr * 2u;
        const uint g_stream = g_pair0 + half_sg;
        const uint c_base = s * kNormHidden + g_stream * 64u + in16 * 4u;
        const float4 n4 = *reinterpret_cast<device const float4 *>(norm + c_base);
        const float4 v4 = xs[s][pr] * scale[s] * n4;
        const bfloat4 bf4 = bfloat4(v4);
        *reinterpret_cast<device bfloat4 *>(out + c_base) = bf4;
        if (p.inject) {
          for (uint j = 0; j < kStreams; ++j) {
            const float4 wj = *reinterpret_cast<device const float4 *>(inject + ulong(j) * width + c_base);
            const float4 prod = wj * v4;
            dots[j] += (prod.x + prod.y) + (prod.z + prod.w);
          }
        }
        const float4 xf = float4(bf4);
        float mval = max(max(fabs(xf.x), fabs(xf.y)), max(fabs(xf.z), fabs(xf.w)));
        mval = max(mval, simd_shuffle_xor(mval, 1));
        mval = max(mval, simd_shuffle_xor(mval, 2));
        mval = max(mval, simd_shuffle_xor(mval, 4));
        mval = max(mval, simd_shuffle_xor(mval, 8));
        const Int8Block blk = int8_activation_block(mval);
        const int q0 = int8_activation_code(xf.x, blk.inverse);
        const int q1 = int8_activation_code(xf.y, blk.inverse);
        const int q2 = int8_activation_code(xf.z, blk.inverse);
        const int q3 = int8_activation_code(xf.w, blk.inverse);
        qbuf_grp[pos0] = uchar(char(q0));
        qbuf_grp[pos1] = uchar(char(q1));
        qbuf_grp[pos2] = uchar(char(q2));
        qbuf_grp[pos3] = uchar(char(q3));
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const ulong at_pair = ulong(row) * width + ulong(s * kGroupsPerStream + g_pair0) * 64u;
        reinterpret_cast<device uint *>(codes + at_pair)[lane] =
            reinterpret_cast<threadgroup const uint *>(qbuf_pair)[lane];
        int sum = (q0 + q1) + (q2 + q3);
        sum += simd_shuffle_xor(sum, 1);
        sum += simd_shuffle_xor(sum, 2);
        sum += simd_shuffle_xor(sum, 4);
        sum += simd_shuffle_xor(sum, 8);
        uint fin = (!int8_activation_not_finite(bf4.x) && !int8_activation_not_finite(bf4.y) &&
                    !int8_activation_not_finite(bf4.z) && !int8_activation_not_finite(bf4.w)) ? 1u : 0u;
        fin &= simd_shuffle_xor(fin, 1);
        fin &= simd_shuffle_xor(fin, 2);
        fin &= simd_shuffle_xor(fin, 4);
        fin &= simd_shuffle_xor(fin, 8);
        if (in16 == 0u) {
          const uint g_global = s * kGroupsPerStream + g_stream;
          const bool finite = (fin != 0u);
          ((device uint2 *)scales)[ulong(g_global) * qp.storage_rows + row] =
              uint2(int8_activation_bits(blk.scale, finite), int8_activation_bits(blk.scale * float(sum), finite));
        }
      }
    }
    if (!p.inject) return;
    reduce_streams(dots, kStreams, scratch, lane, sg);
    if (tid < kStreams) weights[row * kStreams + tid] = 2.0f * splash_sigmoid(dots[tid] / kStreams);
    return;
  }
  const uint l2 = lane * 2u;
  const uint half32 = (lane >> 4) * 32u;
  const uint in32 = (lane & 15u) * 2u;
  const uint pos0 = half32 + prefill_int8_position(quant_slot(in32));
  const uint pos1 = half32 + prefill_int8_position(quant_slot(in32 + 1u));
  float2 xs[kStreams][kGroupsPerSG];
  for (uint s = 0; s < kStreams; ++s) {
    for (uint gg = 0; gg < kGroupsPerSG; ++gg) {
      const uint base = s * kNormHidden + (sg * kGroupsPerSG + gg) * 64u + l2;
      xs[s][gg] = *reinterpret_cast<device const float2 *>(x + base);
    }
  }
  if constexpr (kCombines) {
    float2 b[kGroupsPerSG];
    float w[kStreams];
    for (uint gg = 0; gg < kGroupsPerSG; ++gg) {
      const uint base = (sg * kGroupsPerSG + gg) * 64u + l2;
      b[gg] = float2(*reinterpret_cast<device const bfloat2 *>(branch + ulong(row) * kNormHidden + base));
    }
    for (uint s = 0; s < kStreams; ++s) w[s] = weights[row * kStreams + s];
    for (uint s = 0; s < kStreams; ++s) {
      for (uint gg = 0; gg < kGroupsPerSG; ++gg) {
        const uint base = s * kNormHidden + (sg * kGroupsPerSG + gg) * 64u + l2;
        xs[s][gg] = xs[s][gg] + b[gg] * w[s];
        *reinterpret_cast<device float2 *>(x + base) = xs[s][gg];
      }
    }
  }
  float sums[kStreams] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint s = 0; s < kStreams; ++s)
    for (uint gg = 0; gg < kGroupsPerSG; ++gg)
      sums[s] += xs[s][gg].x * xs[s][gg].x + xs[s][gg].y * xs[s][gg].y;
  reduce_streams(sums, kStreams, scratch, lane, sg);
  float scale[kStreams];
  for (uint s = 0; s < kStreams; ++s) scale[s] = rsqrt(sums[s] / kNormHidden + kRmsEpsilon);
  float dots[kStreams] = {0.0f, 0.0f, 0.0f, 0.0f};
  device bfloat *out = normalized + ulong(row) * width;
  threadgroup uchar *qbuf = qbuf_all + sg * 64u;
  for (uint s = 0; s < kStreams; ++s) {
    for (uint gg = 0; gg < kGroupsPerSG; ++gg) {
      const uint g_stream = sg * kGroupsPerSG + gg;
      const uint c_base = s * kNormHidden + g_stream * 64u + l2;
      const float2 n2 = *reinterpret_cast<device const float2 *>(norm + c_base);
      const float2 v2 = xs[s][gg] * scale[s] * n2;
      const bfloat2 bf2 = bfloat2(v2);
      *reinterpret_cast<device bfloat2 *>(out + c_base) = bf2;
      if (p.inject) {
        for (uint j = 0; j < kStreams; ++j) {
          const float2 wj = *reinterpret_cast<device const float2 *>(inject + ulong(j) * width + c_base);
          dots[j] += wj.x * v2.x + wj.y * v2.y;
        }
      }
      const float2 xf = float2(bf2);
      const Int8Block blk = int8_activation_block(simd_max(max(fabs(xf.x), fabs(xf.y))));
      const int q0 = int8_activation_code(xf.x, blk.inverse), q1 = int8_activation_code(xf.y, blk.inverse);
      const uint g_global = s * kGroupsPerStream + g_stream;
      const ulong at = ulong(row) * width + ulong(g_global) * 64u;
      qbuf[pos0] = uchar(char(q0));
      qbuf[pos1] = uchar(char(q1));
      simdgroup_barrier(mem_flags::mem_threadgroup);
      if (lane < 16u) {
        reinterpret_cast<device uint *>(codes + at)[lane] =
            reinterpret_cast<threadgroup const uint *>(qbuf)[lane];
      }
      const int sum = simd_sum(q0 + q1);
      const bool finite = simd_all(!int8_activation_not_finite(bf2.x) && !int8_activation_not_finite(bf2.y));
      if (lane == 0) {
        ((device uint2 *)scales)[ulong(g_global) * qp.storage_rows + row] =
            uint2(int8_activation_bits(blk.scale, finite), int8_activation_bits(blk.scale * float(sum), finite));
      }
    }
  }
  if (!p.inject) return;
  reduce_streams(dots, kStreams, scratch, lane, sg);
  if (tid < kStreams) weights[row * kStreams + tid] = 2.0f * splash_sigmoid(dots[tid] / kStreams);
}

#define HYPER_NORM_Q8_KERNEL(name, hidden, combines)                                                            \
  kernel void name##_loaded_q8_##hidden(                                                                        \
      device float *streams [[buffer(0)]], device const float *norm [[buffer(1)]],                              \
      device const float *inject [[buffer(2)]], device bfloat *normalized [[buffer(3)]],                        \
      device float *weights [[buffer(4)]], device const bfloat *branch [[buffer(5)]],                           \
      device char *codes [[buffer(6)]], device float2 *scales [[buffer(7)]],                                    \
      constant HyperConnectionQ8Params &qp [[buffer(8)]],                                                       \
      uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],                      \
      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {                    \
    threadgroup float scratch[kSimdgroups * kStreams];                                                          \
    threadgroup uchar qbuf[kSimdgroups * 128u];                                                                 \
    hyper_norm_loaded_q8_row<hidden, combines>(streams, norm, inject, normalized, weights, branch, codes,       \
                                               scales, qp, row, tid, lane, sg, scratch, qbuf);                  \
  }
#define HYPER_NORM_Q8_PAIR(hidden)                                                                              \
  HYPER_NORM_Q8_KERNEL(hyper_connection_norm, hidden, false)                                                    \
  HYPER_NORM_Q8_KERNEL(hyper_connection_combine_norm, hidden, true)
HYPER_CONNECTION_NORM_WIDTHS(HYPER_NORM_Q8_PAIR)
#undef HYPER_NORM_Q8_PAIR
#undef HYPER_NORM_Q8_KERNEL

// Fused hyper-connection norm (+ optional combine) + per-stream symmetric INT8 quantization for PLAIN8 hyper.down.
// Emits contiguous row-major [rows, 4*hidden] int8_t codes and [rows, 4] float per-stream scales directly from
// registers, eliminating 81 separate plain8_quantize_rows dispatches and 41.6 GB of DRAM reads at 32K prefill
// while preserving independent per-stream dynamic range across all 4 HyperConnection streams.
template <uint kNormHidden, bool kCombines, bool kWriteNorm = true, class Stream = float>
inline void hyper_norm_loaded_plain8_row(device Stream *streams, device const float *norm, device const float *inject,
                                         device bfloat *normalized, device float *weights, device const bfloat *branch,
                                         device int8_t *codes, device float *scales,
                                         constant HyperConnectionParams &p, uint row, uint tid, uint lane, uint sg,
                                         threadgroup float *scratch_sum, threadgroup float *scratch_max,
                                         threadgroup uint *fin_tg, threadgroup float *scratch_dot) {
  if (row >= p.rows) return;
  const uint width = kStreams * kNormHidden;
  device Stream *x = streams + ulong(row) * width;
  device bfloat *out = normalized + ulong(row) * width;
  device int8_t *out_c = codes + ulong(row) * width;
  if constexpr (kNormHidden % (kRowThreads * 4u) == 0u) {
    constexpr uint kVecs = kNormHidden / (kRowThreads * 4u);
    float4 b[kVecs];
    float w[kStreams];
    if constexpr (kCombines) {
#pragma unroll
      for (uint v = 0; v < kVecs; ++v) {
        const uint c = (tid + v * kRowThreads) * 4u;
        b[v] = float4(*reinterpret_cast<device const bfloat4 *>(branch + ulong(row) * kNormHidden + c));
      }
#pragma unroll
      for (uint s = 0; s < kStreams; ++s) w[s] = weights[row * kStreams + s];
    }
    float4 xs[kStreams][kVecs];
#pragma unroll
    for (uint s = 0; s < kStreams; ++s) {
#pragma unroll
      for (uint v = 0; v < kVecs; ++v) {
        const uint c = s * kNormHidden + (tid + v * kRowThreads) * 4u;
        xs[s][v] = float4(*reinterpret_cast<device const vec<Stream, 4> *>(x + c));
      }
    }
    float sums[kStreams] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (uint s = 0; s < kStreams; ++s) {
#pragma unroll
      for (uint v = 0; v < kVecs; ++v) {
        if constexpr (kCombines) {
          const uint c = s * kNormHidden + (tid + v * kRowThreads) * 4u;
          xs[s][v] = xs[s][v] + b[v] * w[s];
          *reinterpret_cast<device vec<Stream, 4> *>(x + c) = vec<Stream, 4>(xs[s][v]);
          if constexpr (is_same<Stream, bfloat>::value) xs[s][v] = float4(bfloat4(xs[s][v]));
        }
        {
#pragma clang fp reassociate(off) contract(off)
          const float4 sq = xs[s][v] * xs[s][v];
          sums[s] += (sq.x + sq.y) + (sq.z + sq.w);
        }
      }
      const float sg_sum = simd_sum(sums[s]);
      if (lane == 0u) scratch_sum[sg * kStreams + s] = sg_sum;
    }
    // Barrier #1: finalize per-stream RMS sums across all 8 simdgroups.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scale[kStreams];
#pragma unroll
    for (uint s = 0; s < kStreams; ++s) {
      float total = 0.0f;
#pragma unroll
      for (uint g = 0; g < kSimdgroups; ++g) total += scratch_sum[g * kStreams + s];
      scale[s] = rsqrt(total / kNormHidden + kRmsEpsilon);
    }
    float dots[kStreams] = {0.0f, 0.0f, 0.0f, 0.0f};
    bfloat4 bfs[kStreams][kVecs];
#pragma unroll
    for (uint s = 0; s < kStreams; ++s) {
      float4 n4[kVecs];
#pragma unroll
      for (uint v = 0; v < kVecs; ++v) {
        const uint c = s * kNormHidden + (tid + v * kRowThreads) * 4u;
        n4[v] = *reinterpret_cast<device const float4 *>(norm + c);
      }
      float smax = 0.0f;
      uint sfin = 1u;
#pragma unroll
      for (uint v = 0; v < kVecs; ++v) {
        const uint c = s * kNormHidden + (tid + v * kRowThreads) * 4u;
        const float4 v4 = xs[s][v] * scale[s] * n4[v];
        const bfloat4 bf4 = bfloat4(v4);
        if constexpr (kWriteNorm) *reinterpret_cast<device bfloat4 *>(out + c) = bf4;
        if (p.inject) {
          const float4 w0 = *reinterpret_cast<device const float4 *>(inject + ulong(0) * width + c);
          const float4 w1 = *reinterpret_cast<device const float4 *>(inject + ulong(1) * width + c);
          const float4 w2 = *reinterpret_cast<device const float4 *>(inject + ulong(2) * width + c);
          const float4 w3 = *reinterpret_cast<device const float4 *>(inject + ulong(3) * width + c);
          {
#pragma clang fp reassociate(off) contract(off)
            const float4 p0 = w0 * v4;
            const float4 p1 = w1 * v4;
            const float4 p2 = w2 * v4;
            const float4 p3 = w3 * v4;
            dots[0] += (p0.x + p0.y) + (p0.z + p0.w);
            dots[1] += (p1.x + p1.y) + (p1.z + p1.w);
            dots[2] += (p2.x + p2.y) + (p2.z + p2.w);
            dots[3] += (p3.x + p3.y) + (p3.z + p3.w);
          }
        }
        bfs[s][v] = bf4;
        const float4 xf = float4(bf4);
        if (!isfinite(xf.x) || !isfinite(xf.y) || !isfinite(xf.z) || !isfinite(xf.w)) sfin = 0u;
        smax = max(smax, max(max(fabs(xf.x), fabs(xf.y)), max(fabs(xf.z), fabs(xf.w))));
      }
      smax = simd_max(smax);
      sfin = simd_and(sfin);
      if (lane == 0u) {
        scratch_max[s * kSimdgroups + sg] = smax;
        fin_tg[s * kSimdgroups + sg] = sfin;
      }
    }
    if (p.inject) {
#pragma unroll
      for (uint j = 0; j < kStreams; ++j) {
        const float d = simd_sum(dots[j]);
        if (lane == 0u) scratch_dot[sg * kStreams + j] = d;
      }
    }
    // Barrier #2 (final): fuse quantization max/fin reduction + inject dot reduction into a single barrier.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (p.inject && tid < kStreams) {
      float total = 0.0f;
#pragma unroll
      for (uint g = 0; g < kSimdgroups; ++g) total += scratch_dot[g * kStreams + tid];
      weights[row * kStreams + tid] = 2.0f * splash_sigmoid(total / kStreams);
    }
    float sc_s[kStreams];
    float inv_s[kStreams];
#pragma unroll
    for (uint s = 0; s < kStreams; ++s) {
      float row_max = 0.0f;
      uint row_fin = 1u;
#pragma unroll
      for (uint g = 0; g < kSimdgroups; ++g) {
        row_max = max(row_max, scratch_max[s * kSimdgroups + g]);
        row_fin &= fin_tg[s * kSimdgroups + g];
      }
      sc_s[s] = row_fin ? (row_max / 127.0f) : NAN;
      inv_s[s] = (row_fin && row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
    }
    if (tid < kStreams) scales[ulong(row) * kStreams + tid] = sc_s[tid];
#pragma unroll
    for (uint s = 0; s < kStreams; ++s) {
#pragma unroll
      for (uint v = 0; v < kVecs; ++v) {
        const uint c = s * kNormHidden + (tid + v * kRowThreads) * 4u;
        const float4 q = clamp(rint(float4(bfs[s][v]) * inv_s[s]), float4(-127.0f), float4(127.0f));
        *reinterpret_cast<device char4 *>(out_c + c) = char4(int(q.x), int(q.y), int(q.z), int(q.w));
      }
    }
    return;
  }
  threadgroup float *scratch = scratch_sum;
  constexpr uint kVecs = kNormHidden / (kRowThreads * 2u);
  float2 xs[kStreams][kVecs];
  for (uint s = 0; s < kStreams; ++s) {
    for (uint v = 0; v < kVecs; ++v) {
      const uint c = s * kNormHidden + (tid + v * kRowThreads) * 2u;
      xs[s][v] = float2(*reinterpret_cast<device const vec<Stream, 2> *>(x + c));
    }
  }
  if constexpr (kCombines) {
    float2 b[kVecs];
    float w[kStreams];
    for (uint v = 0; v < kVecs; ++v) {
      const uint c = (tid + v * kRowThreads) * 2u;
      b[v] = float2(*reinterpret_cast<device const bfloat2 *>(branch + ulong(row) * kNormHidden + c));
    }
    for (uint s = 0; s < kStreams; ++s) w[s] = weights[row * kStreams + s];
    for (uint s = 0; s < kStreams; ++s) {
      for (uint v = 0; v < kVecs; ++v) {
        const uint c = s * kNormHidden + (tid + v * kRowThreads) * 2u;
        xs[s][v] = xs[s][v] + b[v] * w[s];
        *reinterpret_cast<device vec<Stream, 2> *>(x + c) = vec<Stream, 2>(xs[s][v]);
        if constexpr (is_same<Stream, bfloat>::value) xs[s][v] = float2(bfloat2(xs[s][v]));
      }
    }
  }
  float sums[kStreams] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint s = 0; s < kStreams; ++s)
    for (uint v = 0; v < kVecs; ++v) sums[s] += xs[s][v].x * xs[s][v].x + xs[s][v].y * xs[s][v].y;
  reduce_streams(sums, kStreams, scratch, lane, sg);
  float scale[kStreams];
  for (uint s = 0; s < kStreams; ++s) scale[s] = rsqrt(sums[s] / kNormHidden + kRmsEpsilon);
  float dots[kStreams] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint s = 0; s < kStreams; ++s) {
    float2 xf[kVecs];
    float smax = 0.0f;
    uint fin = 1u;
    for (uint v = 0; v < kVecs; ++v) {
      const uint c = s * kNormHidden + (tid + v * kRowThreads) * 2u;
      const float2 n2 = *reinterpret_cast<device const float2 *>(norm + c);
      const float2 v2 = xs[s][v] * scale[s] * n2;
      const bfloat2 bf2 = bfloat2(v2);
      if constexpr (kWriteNorm) *reinterpret_cast<device bfloat2 *>(out + c) = bf2;
      if (p.inject) {
        for (uint j = 0; j < kStreams; ++j) {
          const float2 wj = *reinterpret_cast<device const float2 *>(inject + ulong(j) * width + c);
          dots[j] += wj.x * v2.x + wj.y * v2.y;
        }
      }
      xf[v] = float2(bf2);
      if (!isfinite(xf[v].x) || !isfinite(xf[v].y)) fin = 0u;
      smax = max(smax, max(fabs(xf[v].x), fabs(xf[v].y)));
    }
    smax = simd_max(smax);
    fin = simd_and(fin);
    if (lane == 0u) {
      scratch[sg] = smax;
      fin_tg[sg] = fin;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float row_max = 0.0f;
    uint row_fin = 1u;
    for (uint g = 0; g < kSimdgroups; ++g) {
      row_max = max(row_max, scratch[g]);
      row_fin &= fin_tg[g];
    }
    const float sc = row_fin ? (row_max / 127.0f) : NAN;
    const float inv = (row_fin && row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
    if (tid == 0u) scales[ulong(row) * kStreams + s] = sc;
    for (uint v = 0; v < kVecs; ++v) {
      const uint c = s * kNormHidden + (tid + v * kRowThreads) * 2u;
      const float2 q = clamp(rint(xf[v] * inv), float2(-127.0f), float2(127.0f));
      *reinterpret_cast<device char2 *>(out_c + c) = char2(int(q.x), int(q.y));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (!p.inject) return;
  reduce_streams(dots, kStreams, scratch, lane, sg);
  if (tid < kStreams) weights[row * kStreams + tid] = 2.0f * splash_sigmoid(dots[tid] / kStreams);
}

#define HYPER_NORM_PLAIN8_KERNEL(name, hidden, combines)                                                        \
  kernel void name##_loaded_plain8_##hidden(                                                                    \
      device float *streams [[buffer(0)]], device const float *norm [[buffer(1)]],                              \
      device const float *inject [[buffer(2)]], device bfloat *normalized [[buffer(3)]],                        \
      device float *weights [[buffer(4)]], device const bfloat *branch [[buffer(5)]],                           \
      device int8_t *codes [[buffer(6)]], device float *scales [[buffer(7)]],                                   \
      constant HyperConnectionParams &p [[buffer(8)]],                                                          \
      uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],                      \
      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {                    \
    threadgroup float scratch_sum[kSimdgroups * kStreams];                                                      \
    threadgroup float scratch_max[kSimdgroups * kStreams];                                                      \
    threadgroup uint fin_tg[kSimdgroups * kStreams];                                                            \
    threadgroup float scratch_dot[kSimdgroups * kStreams];                                                      \
    hyper_norm_loaded_plain8_row<hidden, combines>(streams, norm, inject, normalized, weights, branch, codes,   \
                                                   scales, p, row, tid, lane, sg, scratch_sum, scratch_max,     \
                                                   fin_tg, scratch_dot);                                        \
  }                                                                                                             \
  kernel void name##_quarters_plain8_##hidden(                                                                  \
      device float *streams [[buffer(0)]], device const float *norm [[buffer(1)]],                              \
      device const float *inject [[buffer(2)]], device bfloat *normalized [[buffer(3)]],                        \
      device float *weights [[buffer(4)]], device const bfloat *branch [[buffer(5)]],                           \
      device int8_t *codes [[buffer(6)]], device float *scales [[buffer(7)]],                                   \
      constant HyperConnectionParams &p [[buffer(8)]],                                                          \
      uint row [[threadgroup_position_in_grid]], uint thread_id [[thread_index_in_threadgroup]],                \
      uint lane [[thread_index_in_simdgroup]], uint simdgroup [[simdgroup_index_in_threadgroup]]) {             \
    threadgroup float scratch[kStreams * kSimdgroups];                                                          \
    threadgroup float rms_scales[kStreams];                                                                     \
    threadgroup uint fin_tg[kStreams * kSimdgroups];                                                            \
    constexpr uint kNormValues = hidden / kRowThreads;                                                          \
    if (row >= p.rows) return;                                                                                  \
    const uint q = thread_id / kRowThreads, tid = thread_id % kRowThreads;                                      \
    const uint width = kStreams * hidden;                                                                       \
    device float *x = streams + ulong(row) * width;                                                             \
    float mine[kNormValues];                                                                                    \
    for (uint i = 0; i < kNormValues; ++i) mine[i] = x[q * hidden + tid + i * kRowThreads];                     \
    if constexpr (combines) {                                                                                   \
      float b[kNormValues];                                                                                     \
      for (uint i = 0; i < kNormValues; ++i) b[i] = float(branch[ulong(row) * hidden + tid + i * kRowThreads]); \
      const float w = weights[row * kStreams + q];                                                              \
      for (uint i = 0; i < kNormValues; ++i) {                                                                  \
        mine[i] = hyper_combined(mine[i], b[i], w);                                                             \
        x[q * hidden + tid + i * kRowThreads] = mine[i];                                                        \
      }                                                                                                         \
    }                                                                                                           \
    float sum = 0.0f;                                                                                           \
    for (uint i = 0; i < kNormValues; ++i) sum += mine[i] * mine[i];                                            \
    sum = simd_sum(sum);                                                                                        \
    if (lane == 0) scratch[simdgroup] = sum;                                                                    \
    if constexpr (combines) threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);            \
    else threadgroup_barrier(mem_flags::mem_threadgroup);                                                       \
    if (tid == 0) {                                                                                             \
      float total = 0.0f;                                                                                       \
      for (uint g = 0; g < kSimdgroups; ++g) total += scratch[q * kSimdgroups + g];                             \
      rms_scales[q] = rsqrt(total / hidden + kRmsEpsilon);                                                      \
    }                                                                                                           \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                                            \
    device bfloat *out = normalized + ulong(row) * width;                                                       \
    device int8_t *out_c = codes + ulong(row) * width;                                                          \
    float own_bf[kNormValues];                                                                                  \
    float smax = 0.0f;                                                                                          \
    uint fin = 1u;                                                                                              \
    float dot = 0.0f;                                                                                           \
    if (!p.inject) {                                                                                            \
      for (uint i = 0; i < kNormValues; ++i) {                                                                  \
        const uint c = q * hidden + tid + i * kRowThreads;                                                      \
        const bfloat bv = bfloat(mine[i] * rms_scales[q] * norm[c]);                                            \
        out[c] = bv;                                                                                            \
        const float xf = float(bv);                                                                             \
        own_bf[i] = xf;                                                                                         \
        if (!isfinite(xf)) fin = 0u;                                                                            \
        smax = max(smax, fabs(xf));                                                                             \
      }                                                                                                         \
    } else {                                                                                                    \
      device const float *w = inject + ulong(q) * width;                                                        \
      for (uint s = 0; s < kStreams; ++s) {                                                                     \
        const float sc = rms_scales[s];                                                                         \
        float xv[kNormValues], ns[kNormValues], ws[kNormValues];                                                \
        for (uint i = 0; i < kNormValues; ++i) {                                                                \
          const uint c = s * hidden + tid + i * kRowThreads;                                                    \
          xv[i] = x[c];                                                                                         \
          ns[i] = norm[c];                                                                                      \
          ws[i] = w[c];                                                                                         \
        }                                                                                                       \
        for (uint i = 0; i < kNormValues; ++i) {                                                                \
          const uint c = s * hidden + tid + i * kRowThreads;                                                    \
          const float v = xv[i] * sc * ns[i];                                                                   \
          if (s == q) {                                                                                         \
            const bfloat bv = bfloat(v);                                                                        \
            out[c] = bv;                                                                                        \
            const float xf = float(bv);                                                                         \
            own_bf[i] = xf;                                                                                     \
            if (!isfinite(xf)) fin = 0u;                                                                        \
            smax = max(smax, fabs(xf));                                                                         \
          }                                                                                                     \
          dot += ws[i] * v;                                                                                     \
        }                                                                                                       \
      }                                                                                                         \
    }                                                                                                           \
    smax = simd_max(smax);                                                                                      \
    fin = simd_and(fin);                                                                                        \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                                            \
    if (lane == 0) {                                                                                            \
      scratch[simdgroup] = smax;                                                                                \
      fin_tg[simdgroup] = fin;                                                                                  \
    }                                                                                                           \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                                            \
    float row_max = 0.0f;                                                                                       \
    uint row_fin = 1u;                                                                                          \
    for (uint g = 0; g < kSimdgroups; ++g) {                                                                    \
      row_max = max(row_max, scratch[q * kSimdgroups + g]);                                                     \
      row_fin &= fin_tg[q * kSimdgroups + g];                                                                   \
    }                                                                                                           \
    const float qsc = row_fin ? (row_max / 127.0f) : NAN;                                                       \
    const float qinv = (row_fin && row_max > 0.0f) ? (127.0f / row_max) : 0.0f;                                 \
    if (tid == 0) scales[ulong(row) * kStreams + q] = qsc;                                                      \
    for (uint i = 0; i < kNormValues; ++i) {                                                                    \
      const uint c = q * hidden + tid + i * kRowThreads;                                                        \
      out_c[c] = int8_t(int(clamp(rint(own_bf[i] * qinv), -127.0f, 127.0f)));                                   \
    }                                                                                                           \
    if (!p.inject) return;                                                                                      \
    dot = simd_sum(dot);                                                                                        \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                                            \
    if (lane == 0) scratch[simdgroup] = dot;                                                                    \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                                            \
    if (tid != 0) return;                                                                                       \
    float total = 0.0f;                                                                                         \
    for (uint g = 0; g < kSimdgroups; ++g) total += scratch[q * kSimdgroups + g];                               \
    weights[row * kStreams + q] = 2.0f * splash_sigmoid(total / kStreams);                                      \
  }
#define HYPER_NORM_PLAIN8_PAIR(hidden)                                                                          \
  HYPER_NORM_PLAIN8_KERNEL(hyper_connection_norm, hidden, false)                                                \
  HYPER_NORM_PLAIN8_KERNEL(hyper_connection_combine_norm, hidden, true)
HYPER_CONNECTION_NORM_WIDTHS(HYPER_NORM_PLAIN8_PAIR)
#undef HYPER_NORM_PLAIN8_PAIR
#undef HYPER_NORM_PLAIN8_KERNEL

kernel void hyper_connection_norm_loaded_plain8_q8only_2048(
    device float *streams [[buffer(0)]], device const float *norm [[buffer(1)]],
    device const float *inject [[buffer(2)]], device bfloat *normalized [[buffer(3)]],
    device float *weights [[buffer(4)]], device const bfloat *branch [[buffer(5)]],
    device int8_t *codes [[buffer(6)]], device float *scales [[buffer(7)]],
    constant HyperConnectionParams &p [[buffer(8)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch_sum[kSimdgroups * kStreams];
  threadgroup float scratch_max[kSimdgroups * kStreams];
  threadgroup uint fin_tg[kSimdgroups * kStreams];
  threadgroup float scratch_dot[kSimdgroups * kStreams];
  hyper_norm_loaded_plain8_row<2048, false, false>(streams, norm, inject, normalized, weights, branch, codes, scales,
                                                   p, row, tid, lane, sg, scratch_sum, scratch_max, fin_tg,
                                                   scratch_dot);
}

kernel void hyper_connection_combine_norm_loaded_plain8_q8only_2048(
    device float *streams [[buffer(0)]], device const float *norm [[buffer(1)]],
    device const float *inject [[buffer(2)]], device bfloat *normalized [[buffer(3)]],
    device float *weights [[buffer(4)]], device const bfloat *branch [[buffer(5)]],
    device int8_t *codes [[buffer(6)]], device float *scales [[buffer(7)]],
    constant HyperConnectionParams &p [[buffer(8)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch_sum[kSimdgroups * kStreams];
  threadgroup float scratch_max[kSimdgroups * kStreams];
  threadgroup uint fin_tg[kSimdgroups * kStreams];
  threadgroup float scratch_dot[kSimdgroups * kStreams];
  hyper_norm_loaded_plain8_row<2048, true, false>(streams, norm, inject, normalized, weights, branch, codes, scales,
                                                  p, row, tid, lane, sg, scratch_sum, scratch_max, fin_tg,
                                                  scratch_dot);
}

// BF16-streams variants (opt-in SPLASH_BF16_STREAMS=1; halves residual stream DRAM 256 -> 128 MiB @ 8K, FP32 compute inside registers).
template <uint kNormHidden, bool kCombines>
inline void hyper_norm_quarters_plain8_bf16_row(
    device bfloat *streams, device const float *norm, device const float *inject, device bfloat *normalized,
    device float *weights, device const bfloat *branch, device int8_t *codes, device float *scales,
    constant HyperConnectionParams &p, uint row, uint thread_id, uint lane, uint simdgroup,
    threadgroup float *scratch, threadgroup float *rms_scales, threadgroup uint *fin_tg) {
  constexpr uint kNormValues = kNormHidden / kRowThreads;
  if (row >= p.rows) return;
  const uint q = thread_id / kRowThreads, tid = thread_id % kRowThreads;
  const uint width = kStreams * kNormHidden;
  device bfloat *x = streams + ulong(row) * width;
  float mine[kNormValues];
  for (uint i = 0; i < kNormValues; ++i) mine[i] = float(x[q * kNormHidden + tid + i * kRowThreads]);
  if constexpr (kCombines) {
    float b[kNormValues];
    for (uint i = 0; i < kNormValues; ++i) b[i] = float(branch[ulong(row) * kNormHidden + tid + i * kRowThreads]);
    const float w = weights[row * kStreams + q];
    for (uint i = 0; i < kNormValues; ++i) {
      const bfloat bv = bfloat(hyper_combined(mine[i], b[i], w));
      mine[i] = float(bv);
      x[q * kNormHidden + tid + i * kRowThreads] = bv;
    }
  }
  float sum = 0.0f;
  for (uint i = 0; i < kNormValues; ++i) sum += mine[i] * mine[i];
  sum = simd_sum(sum);
  if (lane == 0) scratch[simdgroup] = sum;
  if constexpr (kCombines) threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  else threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float total = 0.0f;
    for (uint g = 0; g < kSimdgroups; ++g) total += scratch[q * kSimdgroups + g];
    rms_scales[q] = rsqrt(total / kNormHidden + kRmsEpsilon);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device bfloat *out = normalized + ulong(row) * width;
  device int8_t *out_c = codes + ulong(row) * width;
  float own_bf[kNormValues];
  float smax = 0.0f;
  uint fin = 1u;
  float dot = 0.0f;
  if (!p.inject) {
    for (uint i = 0; i < kNormValues; ++i) {
      const uint c = q * kNormHidden + tid + i * kRowThreads;
      const bfloat bv = bfloat(mine[i] * rms_scales[q] * norm[c]);
      out[c] = bv;
      const float xf = float(bv);
      own_bf[i] = xf;
      if (!isfinite(xf)) fin = 0u;
      smax = max(smax, fabs(xf));
    }
  } else {
    device const float *w = inject + ulong(q) * width;
    for (uint s = 0; s < kStreams; ++s) {
      const float sc = rms_scales[s];
      float xv[kNormValues], ns[kNormValues], ws[kNormValues];
      for (uint i = 0; i < kNormValues; ++i) {
        const uint c = s * kNormHidden + tid + i * kRowThreads;
        xv[i] = float(x[c]);
        ns[i] = norm[c];
        ws[i] = w[c];
      }
      for (uint i = 0; i < kNormValues; ++i) {
        const uint c = s * kNormHidden + tid + i * kRowThreads;
        const float v = xv[i] * sc * ns[i];
        if (s == q) {
          const bfloat bv = bfloat(v);
          out[c] = bv;
          const float xf = float(bv);
          own_bf[i] = xf;
          if (!isfinite(xf)) fin = 0u;
          smax = max(smax, fabs(xf));
        }
        dot += ws[i] * v;
      }
    }
  }
  smax = simd_max(smax);
  fin = simd_and(fin);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) {
    scratch[simdgroup] = smax;
    fin_tg[simdgroup] = fin;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float row_max = 0.0f;
  uint row_fin = 1u;
  for (uint g = 0; g < kSimdgroups; ++g) {
    row_max = max(row_max, scratch[q * kSimdgroups + g]);
    row_fin &= fin_tg[q * kSimdgroups + g];
  }
  const float qsc = row_fin ? (row_max / 127.0f) : NAN;
  const float qinv = (row_fin && row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
  if (tid == 0) scales[ulong(row) * kStreams + q] = qsc;
  for (uint i = 0; i < kNormValues; ++i) {
    const uint c = q * kNormHidden + tid + i * kRowThreads;
    out_c[c] = int8_t(int(clamp(rint(own_bf[i] * qinv), -127.0f, 127.0f)));
  }
  if (!p.inject) return;
  dot = simd_sum(dot);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) scratch[simdgroup] = dot;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid != 0) return;
  float total = 0.0f;
  for (uint g = 0; g < kSimdgroups; ++g) total += scratch[q * kSimdgroups + g];
  weights[row * kStreams + q] = 2.0f * splash_sigmoid(total / kStreams);
}

#define HYPER_NORM_PLAIN8_BF16_ENTRY(name, combines, write_norm)                                                \
  kernel void name(                                                                                             \
      device bfloat *streams [[buffer(0)]], device const float *norm [[buffer(1)]],                             \
      device const float *inject [[buffer(2)]], device bfloat *normalized [[buffer(3)]],                        \
      device float *weights [[buffer(4)]], device const bfloat *branch [[buffer(5)]],                           \
      device int8_t *codes [[buffer(6)]], device float *scales [[buffer(7)]],                                   \
      constant HyperConnectionParams &p [[buffer(8)]],                                                          \
      uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],                      \
      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {                    \
    threadgroup float scratch_sum[kSimdgroups * kStreams];                                                      \
    threadgroup float scratch_max[kSimdgroups * kStreams];                                                      \
    threadgroup uint fin_tg[kSimdgroups * kStreams];                                                            \
    threadgroup float scratch_dot[kSimdgroups * kStreams];                                                      \
    hyper_norm_loaded_plain8_row<2048, combines, write_norm, bfloat>(                                           \
        streams, norm, inject, normalized, weights, branch, codes, scales, p, row, tid, lane, sg, scratch_sum,  \
        scratch_max, fin_tg, scratch_dot);                                                                      \
  }
HYPER_NORM_PLAIN8_BF16_ENTRY(hyper_connection_norm_loaded_plain8_bf16_2048, false, true)
HYPER_NORM_PLAIN8_BF16_ENTRY(hyper_connection_combine_norm_loaded_plain8_bf16_2048, true, true)
HYPER_NORM_PLAIN8_BF16_ENTRY(hyper_connection_norm_loaded_plain8_q8only_bf16_2048, false, false)
HYPER_NORM_PLAIN8_BF16_ENTRY(hyper_connection_combine_norm_loaded_plain8_q8only_bf16_2048, true, false)
#undef HYPER_NORM_PLAIN8_BF16_ENTRY

kernel void hyper_connection_norm_quarters_plain8_bf16_2048(
    device bfloat *streams [[buffer(0)]], device const float *norm [[buffer(1)]],
    device const float *inject [[buffer(2)]], device bfloat *normalized [[buffer(3)]],
    device float *weights [[buffer(4)]], device const bfloat *branch [[buffer(5)]],
    device int8_t *codes [[buffer(6)]], device float *scales [[buffer(7)]],
    constant HyperConnectionParams &p [[buffer(8)]],
    uint row [[threadgroup_position_in_grid]], uint thread_id [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint simdgroup [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch[kStreams * kSimdgroups];
  threadgroup float rms_scales[kStreams];
  threadgroup uint fin_tg[kStreams * kSimdgroups];
  hyper_norm_quarters_plain8_bf16_row<2048, false>(streams, norm, inject, normalized, weights, branch, codes, scales, p,
                                                   row, thread_id, lane, simdgroup, scratch, rms_scales, fin_tg);
}

kernel void hyper_connection_combine_norm_quarters_plain8_bf16_2048(
    device bfloat *streams [[buffer(0)]], device const float *norm [[buffer(1)]],
    device const float *inject [[buffer(2)]], device bfloat *normalized [[buffer(3)]],
    device float *weights [[buffer(4)]], device const bfloat *branch [[buffer(5)]],
    device int8_t *codes [[buffer(6)]], device float *scales [[buffer(7)]],
    constant HyperConnectionParams &p [[buffer(8)]],
    uint row [[threadgroup_position_in_grid]], uint thread_id [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint simdgroup [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch[kStreams * kSimdgroups];
  threadgroup float rms_scales[kStreams];
  threadgroup uint fin_tg[kStreams * kSimdgroups];
  hyper_norm_quarters_plain8_bf16_row<2048, true>(streams, norm, inject, normalized, weights, branch, codes, scales, p,
                                                  row, thread_id, lane, simdgroup, scratch, rms_scales, fin_tg);
}

// Fused MoE combine (zero residual) + hyper-connection combine + RMSNorm + per-stream PLAIN8 INT8 quantization.
// Eliminates 40 moe_combine_vec8 dispatches, 1.34 GB zero-residual reads, and 2.68 GB h.branch round-trip @ 8K!
// Optimized: zero routing barrier (warp simd_broadcast), 9-route hoisted 18-load burst MLP, 2 total barriers,
// packed bfloat4 Phase 2->3 state (-16 regs/thread), bit-exact FP32 reduction pragmas.
template <uint kNormHidden, bool kWriteNorm = true, class Stream = float>
inline void hyper_moe_combine_norm_loaded_plain8_row(
    device Stream *streams, device const float *norm, device const float *inject, device bfloat *normalized,
    device float *weights, device const bfloat *expert_output, device const uint *route_rows,
    device const float *routing_weights, device int8_t *codes, device float *scales,
    constant HyperConnectionMoeParams &mp, uint row, uint tid, uint lane, uint sg,
    threadgroup float *scratch_sum, threadgroup float *scratch_max, threadgroup uint *fin_tg,
    threadgroup float *scratch_dot) {
  constant HyperConnectionParams &p = mp.hyper;
  if (row >= p.rows) return;
  constexpr uint kVecs = kNormHidden / (kRowThreads * 4u);
  static_assert(kNormHidden % (kRowThreads * 4u) == 0u, "vectorized float4 per-row layout");
  const uint width = kStreams * kNormHidden;

  // 1. Fuse moe_combine directly into registers (0-bit exact BF16 match to moe_combine_vec8; 0 barriers).
  float4 b[kVecs];
  const ulong route_base = ulong(row) * mp.routes_per_row;
  if (mp.routes_per_row == 9u && kVecs == 2u) {
    const uint g_lane = (lane < 9u) ? route_rows[route_base + lane] : ~0u;
    const float w_lane = (lane < 9u) ? routing_weights[route_base + lane] : 0.0f;
    const uint g0 = simd_broadcast(g_lane, ushort(0));
    const uint g1 = simd_broadcast(g_lane, ushort(1));
    const uint g2 = simd_broadcast(g_lane, ushort(2));
    const uint g3 = simd_broadcast(g_lane, ushort(3));
    const uint g4 = simd_broadcast(g_lane, ushort(4));
    const uint g5 = simd_broadcast(g_lane, ushort(5));
    const uint g6 = simd_broadcast(g_lane, ushort(6));
    const uint g7 = simd_broadcast(g_lane, ushort(7));
    const uint g8 = simd_broadcast(g_lane, ushort(8));
    const float rw0 = simd_broadcast(w_lane, ushort(0));
    const float rw1 = simd_broadcast(w_lane, ushort(1));
    const float rw2 = simd_broadcast(w_lane, ushort(2));
    const float rw3 = simd_broadcast(w_lane, ushort(3));
    const float rw4 = simd_broadcast(w_lane, ushort(4));
    const float rw5 = simd_broadcast(w_lane, ushort(5));
    const float rw6 = simd_broadcast(w_lane, ushort(6));
    const float rw7 = simd_broadcast(w_lane, ushort(7));
    const float rw8 = simd_broadcast(w_lane, ushort(8));
    const uint c0 = tid * 4u;
    const uint c1 = (tid + kRowThreads) * 4u;
    const bfloat4 zbf = bfloat4(bfloat(0.0f));
    // Hoist all 18 cold DRAM bfloat4 loads (9 scattered expert rows x 2 vecs) for maximum DRAM MLP.
    const bfloat4 e0_0 =
        (g0 != ~0u) ? *reinterpret_cast<device const bfloat4 *>(expert_output + ulong(g0) * kNormHidden + c0) : zbf;
    const bfloat4 e0_1 =
        (g0 != ~0u) ? *reinterpret_cast<device const bfloat4 *>(expert_output + ulong(g0) * kNormHidden + c1) : zbf;
    const bfloat4 e1_0 =
        (g1 != ~0u) ? *reinterpret_cast<device const bfloat4 *>(expert_output + ulong(g1) * kNormHidden + c0) : zbf;
    const bfloat4 e1_1 =
        (g1 != ~0u) ? *reinterpret_cast<device const bfloat4 *>(expert_output + ulong(g1) * kNormHidden + c1) : zbf;
    const bfloat4 e2_0 =
        (g2 != ~0u) ? *reinterpret_cast<device const bfloat4 *>(expert_output + ulong(g2) * kNormHidden + c0) : zbf;
    const bfloat4 e2_1 =
        (g2 != ~0u) ? *reinterpret_cast<device const bfloat4 *>(expert_output + ulong(g2) * kNormHidden + c1) : zbf;
    const bfloat4 e3_0 =
        (g3 != ~0u) ? *reinterpret_cast<device const bfloat4 *>(expert_output + ulong(g3) * kNormHidden + c0) : zbf;
    const bfloat4 e3_1 =
        (g3 != ~0u) ? *reinterpret_cast<device const bfloat4 *>(expert_output + ulong(g3) * kNormHidden + c1) : zbf;
    const bfloat4 e4_0 =
        (g4 != ~0u) ? *reinterpret_cast<device const bfloat4 *>(expert_output + ulong(g4) * kNormHidden + c0) : zbf;
    const bfloat4 e4_1 =
        (g4 != ~0u) ? *reinterpret_cast<device const bfloat4 *>(expert_output + ulong(g4) * kNormHidden + c1) : zbf;
    const bfloat4 e5_0 =
        (g5 != ~0u) ? *reinterpret_cast<device const bfloat4 *>(expert_output + ulong(g5) * kNormHidden + c0) : zbf;
    const bfloat4 e5_1 =
        (g5 != ~0u) ? *reinterpret_cast<device const bfloat4 *>(expert_output + ulong(g5) * kNormHidden + c1) : zbf;
    const bfloat4 e6_0 =
        (g6 != ~0u) ? *reinterpret_cast<device const bfloat4 *>(expert_output + ulong(g6) * kNormHidden + c0) : zbf;
    const bfloat4 e6_1 =
        (g6 != ~0u) ? *reinterpret_cast<device const bfloat4 *>(expert_output + ulong(g6) * kNormHidden + c1) : zbf;
    const bfloat4 e7_0 =
        (g7 != ~0u) ? *reinterpret_cast<device const bfloat4 *>(expert_output + ulong(g7) * kNormHidden + c0) : zbf;
    const bfloat4 e7_1 =
        (g7 != ~0u) ? *reinterpret_cast<device const bfloat4 *>(expert_output + ulong(g7) * kNormHidden + c1) : zbf;
    const bfloat4 e8_0 =
        (g8 != ~0u) ? *reinterpret_cast<device const bfloat4 *>(expert_output + ulong(g8) * kNormHidden + c0) : zbf;
    const bfloat4 e8_1 =
        (g8 != ~0u) ? *reinterpret_cast<device const bfloat4 *>(expert_output + ulong(g8) * kNormHidden + c1) : zbf;
    float4 b0 = float4(0.0f);
    float4 b1 = float4(0.0f);
    if (g0 != ~0u) { b0 = fma(rw0, float4(e0_0), b0); b1 = fma(rw0, float4(e0_1), b1); }
    if (g1 != ~0u) { b0 = fma(rw1, float4(e1_0), b0); b1 = fma(rw1, float4(e1_1), b1); }
    if (g2 != ~0u) { b0 = fma(rw2, float4(e2_0), b0); b1 = fma(rw2, float4(e2_1), b1); }
    if (g3 != ~0u) { b0 = fma(rw3, float4(e3_0), b0); b1 = fma(rw3, float4(e3_1), b1); }
    if (g4 != ~0u) { b0 = fma(rw4, float4(e4_0), b0); b1 = fma(rw4, float4(e4_1), b1); }
    if (g5 != ~0u) { b0 = fma(rw5, float4(e5_0), b0); b1 = fma(rw5, float4(e5_1), b1); }
    if (g6 != ~0u) { b0 = fma(rw6, float4(e6_0), b0); b1 = fma(rw6, float4(e6_1), b1); }
    if (g7 != ~0u) { b0 = fma(rw7, float4(e7_0), b0); b1 = fma(rw7, float4(e7_1), b1); }
    if (g8 != ~0u) { b0 = fma(rw8, float4(e8_0), b0); b1 = fma(rw8, float4(e8_1), b1); }
    b[0] = float4(bfloat4(b0));
    b[1] = float4(bfloat4(b1));
  } else {
#pragma unroll
    for (uint v = 0; v < kVecs; ++v) b[v] = float4(0.0f);
    const bfloat4 zbf = bfloat4(bfloat(0.0f));
    for (uint base = 0u; base < mp.routes_per_row; base += 32u) {
      const uint chunk = min(32u, mp.routes_per_row - base);
      const uint g_lane = (lane < chunk) ? route_rows[route_base + base + lane] : ~0u;
      const float w_lane = (lane < chunk) ? routing_weights[route_base + base + lane] : 0.0f;
      for (uint i = 0u; i < chunk; i += 4u) {
        const uint g0 = simd_broadcast(g_lane, ushort(i + 0u));
        const uint g1 = (i + 1u < chunk) ? simd_broadcast(g_lane, ushort(i + 1u)) : ~0u;
        const uint g2 = (i + 2u < chunk) ? simd_broadcast(g_lane, ushort(i + 2u)) : ~0u;
        const uint g3 = (i + 3u < chunk) ? simd_broadcast(g_lane, ushort(i + 3u)) : ~0u;
        const float rw0 = simd_broadcast(w_lane, ushort(i + 0u));
        const float rw1 = (i + 1u < chunk) ? simd_broadcast(w_lane, ushort(i + 1u)) : 0.0f;
        const float rw2 = (i + 2u < chunk) ? simd_broadcast(w_lane, ushort(i + 2u)) : 0.0f;
        const float rw3 = (i + 3u < chunk) ? simd_broadcast(w_lane, ushort(i + 3u)) : 0.0f;
        bfloat4 e0[kVecs], e1[kVecs], e2[kVecs], e3[kVecs];
#pragma unroll
        for (uint v = 0; v < kVecs; ++v) {
          const uint c = (tid + v * kRowThreads) * 4u;
          e0[v] = (g0 != ~0u)
                      ? *reinterpret_cast<device const bfloat4 *>(expert_output + ulong(g0) * kNormHidden + c)
                      : zbf;
          e1[v] = (g1 != ~0u)
                      ? *reinterpret_cast<device const bfloat4 *>(expert_output + ulong(g1) * kNormHidden + c)
                      : zbf;
          e2[v] = (g2 != ~0u)
                      ? *reinterpret_cast<device const bfloat4 *>(expert_output + ulong(g2) * kNormHidden + c)
                      : zbf;
          e3[v] = (g3 != ~0u)
                      ? *reinterpret_cast<device const bfloat4 *>(expert_output + ulong(g3) * kNormHidden + c)
                      : zbf;
        }
#pragma unroll
        for (uint v = 0; v < kVecs; ++v) {
          if (g0 != ~0u) b[v] += rw0 * float4(e0[v]);
          if (g1 != ~0u) b[v] += rw1 * float4(e1[v]);
          if (g2 != ~0u) b[v] += rw2 * float4(e2[v]);
          if (g3 != ~0u) b[v] += rw3 * float4(e3[v]);
        }
      }
    }
#pragma unroll
    for (uint v = 0; v < kVecs; ++v) b[v] = float4(bfloat4(b[v]));
  }

  // 2. Hyper-connection combine + RMSNorm + PLAIN8 per-stream INT8 quantization (2 barriers total).
  device Stream *x = streams + ulong(row) * width;
  device bfloat *out = normalized + ulong(row) * width;
  device int8_t *out_c = codes + ulong(row) * width;
  float w[kStreams];
#pragma unroll
  for (uint s = 0; s < kStreams; ++s) w[s] = weights[row * kStreams + s];
  float4 xs[kStreams][kVecs];
#pragma unroll
  for (uint s = 0; s < kStreams; ++s) {
#pragma unroll
    for (uint v = 0; v < kVecs; ++v) {
      const uint c = s * kNormHidden + (tid + v * kRowThreads) * 4u;
      xs[s][v] = float4(*reinterpret_cast<device const vec<Stream, 4> *>(x + c));
    }
  }
  float sums[kStreams] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (uint s = 0; s < kStreams; ++s) {
#pragma unroll
    for (uint v = 0; v < kVecs; ++v) {
      const uint c = s * kNormHidden + (tid + v * kRowThreads) * 4u;
      xs[s][v] = xs[s][v] + b[v] * w[s];
      *reinterpret_cast<device vec<Stream, 4> *>(x + c) = vec<Stream, 4>(xs[s][v]);
      if constexpr (is_same<Stream, bfloat>::value) xs[s][v] = float4(bfloat4(xs[s][v]));
      {
#pragma clang fp reassociate(off) contract(off)
        const float4 sq = xs[s][v] * xs[s][v];
        sums[s] += (sq.x + sq.y) + (sq.z + sq.w);
      }
    }
    const float sg_sum = simd_sum(sums[s]);
    if (lane == 0u) scratch_sum[sg * kStreams + s] = sg_sum;
  }
  // Barrier #1: finalize per-stream RMS sums across all 8 simdgroups.
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float scale[kStreams];
#pragma unroll
  for (uint s = 0; s < kStreams; ++s) {
    float total = 0.0f;
#pragma unroll
    for (uint g = 0; g < kSimdgroups; ++g) total += scratch_sum[g * kStreams + s];
    scale[s] = rsqrt(total / kNormHidden + kRmsEpsilon);
  }
  float dots[kStreams] = {0.0f, 0.0f, 0.0f, 0.0f};
  bfloat4 bfs[kStreams][kVecs];
#pragma unroll
  for (uint s = 0; s < kStreams; ++s) {
    float4 n4[kVecs];
#pragma unroll
    for (uint v = 0; v < kVecs; ++v) {
      const uint c = s * kNormHidden + (tid + v * kRowThreads) * 4u;
      n4[v] = *reinterpret_cast<device const float4 *>(norm + c);
    }
    float smax = 0.0f;
    uint sfin = 1u;
#pragma unroll
    for (uint v = 0; v < kVecs; ++v) {
      const uint c = s * kNormHidden + (tid + v * kRowThreads) * 4u;
      const float4 v4 = xs[s][v] * scale[s] * n4[v];
      const bfloat4 bf4 = bfloat4(v4);
      if constexpr (kWriteNorm) *reinterpret_cast<device bfloat4 *>(out + c) = bf4;
      if (p.inject) {
        const float4 w0 = *reinterpret_cast<device const float4 *>(inject + ulong(0) * width + c);
        const float4 w1 = *reinterpret_cast<device const float4 *>(inject + ulong(1) * width + c);
        const float4 w2 = *reinterpret_cast<device const float4 *>(inject + ulong(2) * width + c);
        const float4 w3 = *reinterpret_cast<device const float4 *>(inject + ulong(3) * width + c);
        {
#pragma clang fp reassociate(off) contract(off)
          const float4 p0 = w0 * v4;
          const float4 p1 = w1 * v4;
          const float4 p2 = w2 * v4;
          const float4 p3 = w3 * v4;
          dots[0] += (p0.x + p0.y) + (p0.z + p0.w);
          dots[1] += (p1.x + p1.y) + (p1.z + p1.w);
          dots[2] += (p2.x + p2.y) + (p2.z + p2.w);
          dots[3] += (p3.x + p3.y) + (p3.z + p3.w);
        }
      }
      bfs[s][v] = bf4;
      const float4 xf = float4(bf4);
      if (!isfinite(xf.x) || !isfinite(xf.y) || !isfinite(xf.z) || !isfinite(xf.w)) sfin = 0u;
      smax = max(smax, max(max(fabs(xf.x), fabs(xf.y)), max(fabs(xf.z), fabs(xf.w))));
    }
    smax = simd_max(smax);
    sfin = simd_and(sfin);
    if (lane == 0u) {
      scratch_max[s * kSimdgroups + sg] = smax;
      fin_tg[s * kSimdgroups + sg] = sfin;
    }
  }
  if (p.inject) {
#pragma unroll
    for (uint j = 0; j < kStreams; ++j) {
      const float d = simd_sum(dots[j]);
      if (lane == 0u) scratch_dot[sg * kStreams + j] = d;
    }
  }
  // Barrier #2 (final): fuse quantization max/fin reduction + inject dot reduction into a single barrier.
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (p.inject && tid < kStreams) {
    float total = 0.0f;
#pragma unroll
    for (uint g = 0; g < kSimdgroups; ++g) total += scratch_dot[g * kStreams + tid];
    weights[row * kStreams + tid] = 2.0f * splash_sigmoid(total / kStreams);
  }
  float sc_s[kStreams];
  float inv_s[kStreams];
#pragma unroll
  for (uint s = 0; s < kStreams; ++s) {
    float row_max = 0.0f;
    uint row_fin = 1u;
#pragma unroll
    for (uint g = 0; g < kSimdgroups; ++g) {
      row_max = max(row_max, scratch_max[s * kSimdgroups + g]);
      row_fin &= fin_tg[s * kSimdgroups + g];
    }
    sc_s[s] = row_fin ? (row_max / 127.0f) : NAN;
    inv_s[s] = (row_fin && row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
  }
  if (tid < kStreams) scales[ulong(row) * kStreams + tid] = sc_s[tid];
#pragma unroll
  for (uint s = 0; s < kStreams; ++s) {
#pragma unroll
    for (uint v = 0; v < kVecs; ++v) {
      const uint c = s * kNormHidden + (tid + v * kRowThreads) * 4u;
      const float4 q = clamp(rint(float4(bfs[s][v]) * inv_s[s]), float4(-127.0f), float4(127.0f));
      *reinterpret_cast<device char4 *>(out_c + c) = char4(int(q.x), int(q.y), int(q.z), int(q.w));
    }
  }
}

kernel void hyper_connection_moe_combine_norm_loaded_plain8_2048(
    device float *streams [[buffer(0)]], device const float *norm [[buffer(1)]],
    device const float *inject [[buffer(2)]], device bfloat *normalized [[buffer(3)]],
    device float *weights [[buffer(4)]], device const bfloat *expert_output [[buffer(5)]],
    device const uint *route_rows [[buffer(6)]], device const float *routing_weights [[buffer(7)]],
    device int8_t *codes [[buffer(8)]], device float *scales [[buffer(9)]],
    constant HyperConnectionMoeParams &mp [[buffer(10)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch_sum[kSimdgroups * kStreams];
  threadgroup float scratch_max[kSimdgroups * kStreams];
  threadgroup uint fin_tg[kSimdgroups * kStreams];
  threadgroup float scratch_dot[kSimdgroups * kStreams];
  hyper_moe_combine_norm_loaded_plain8_row<2048, true>(streams, norm, inject, normalized, weights, expert_output,
                                                       route_rows, routing_weights, codes, scales, mp, row, tid, lane,
                                                       sg, scratch_sum, scratch_max, fin_tg, scratch_dot);
}

kernel void hyper_connection_moe_combine_norm_loaded_plain8_q8only_2048(
    device float *streams [[buffer(0)]], device const float *norm [[buffer(1)]],
    device const float *inject [[buffer(2)]], device bfloat *normalized [[buffer(3)]],
    device float *weights [[buffer(4)]], device const bfloat *expert_output [[buffer(5)]],
    device const uint *route_rows [[buffer(6)]], device const float *routing_weights [[buffer(7)]],
    device int8_t *codes [[buffer(8)]], device float *scales [[buffer(9)]],
    constant HyperConnectionMoeParams &mp [[buffer(10)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch_sum[kSimdgroups * kStreams];
  threadgroup float scratch_max[kSimdgroups * kStreams];
  threadgroup uint fin_tg[kSimdgroups * kStreams];
  threadgroup float scratch_dot[kSimdgroups * kStreams];
  hyper_moe_combine_norm_loaded_plain8_row<2048, false>(streams, norm, inject, normalized, weights, expert_output,
                                                        route_rows, routing_weights, codes, scales, mp, row, tid, lane,
                                                        sg, scratch_sum, scratch_max, fin_tg, scratch_dot);
}

kernel void hyper_connection_moe_combine_norm_loaded_plain8_bf16_2048(
    device bfloat *streams [[buffer(0)]], device const float *norm [[buffer(1)]],
    device const float *inject [[buffer(2)]], device bfloat *normalized [[buffer(3)]],
    device float *weights [[buffer(4)]], device const bfloat *expert_output [[buffer(5)]],
    device const uint *route_rows [[buffer(6)]], device const float *routing_weights [[buffer(7)]],
    device int8_t *codes [[buffer(8)]], device float *scales [[buffer(9)]],
    constant HyperConnectionMoeParams &mp [[buffer(10)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch_sum[kSimdgroups * kStreams];
  threadgroup float scratch_max[kSimdgroups * kStreams];
  threadgroup uint fin_tg[kSimdgroups * kStreams];
  threadgroup float scratch_dot[kSimdgroups * kStreams];
  hyper_moe_combine_norm_loaded_plain8_row<2048, true, bfloat>(streams, norm, inject, normalized, weights,
                                                               expert_output, route_rows, routing_weights, codes,
                                                               scales, mp, row, tid, lane, sg, scratch_sum, scratch_max,
                                                               fin_tg, scratch_dot);
}

kernel void hyper_connection_moe_combine_norm_loaded_plain8_q8only_bf16_2048(
    device bfloat *streams [[buffer(0)]], device const float *norm [[buffer(1)]],
    device const float *inject [[buffer(2)]], device bfloat *normalized [[buffer(3)]],
    device float *weights [[buffer(4)]], device const bfloat *expert_output [[buffer(5)]],
    device const uint *route_rows [[buffer(6)]], device const float *routing_weights [[buffer(7)]],
    device int8_t *codes [[buffer(8)]], device float *scales [[buffer(9)]],
    constant HyperConnectionMoeParams &mp [[buffer(10)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch_sum[kSimdgroups * kStreams];
  threadgroup float scratch_max[kSimdgroups * kStreams];
  threadgroup uint fin_tg[kSimdgroups * kStreams];
  threadgroup float scratch_dot[kSimdgroups * kStreams];
  hyper_moe_combine_norm_loaded_plain8_row<2048, false, bfloat>(streams, norm, inject, normalized, weights,
                                                                expert_output, route_rows, routing_weights, codes,
                                                                scales, mp, row, tid, lane, sg, scratch_sum,
                                                                scratch_max, fin_tg, scratch_dot);
}

// B1/B4 Decode Quarters (1024 threads = 4 quarters of 256): fused MoE combine (2048 cols via 4 KiB b_tg) +
// hyper-connection combine + RMSNorm + per-stream PLAIN8 INT8 quantize (eliminates 40 moe_combine dispatches!).
template <class Stream>
inline void hyper_moe_combine_norm_quarters_plain8_2048_impl(
    device Stream *streams, device const float *norm, device const float *inject, device bfloat *normalized,
    device float *weights, device const bfloat *expert_output, device const uint *route_rows,
    device const float *routing_weights, device int8_t *codes, device float *scales,
    constant HyperConnectionMoeParams &mp, uint row, uint thread_id, uint lane, uint simdgroup,
    threadgroup bfloat *b_tg, threadgroup uint *tg_grouped, threadgroup float *tg_weights,
    threadgroup float *scratch, threadgroup float *rms_scales, threadgroup uint *fin_tg) {
  constant HyperConnectionParams &p = mp.hyper;
  constexpr uint hidden = 2048u;
  constexpr uint kNormValues = hidden / kRowThreads; // 8
  if (row >= p.rows) return;

  // 1. All 1024 threads collaboratively combine 2048 MoE cols (2 cols/thread) into 4 KiB b_tg (exact BF16 match).
  const ulong route_base = ulong(row) * mp.routes_per_row;
  float b0 = 0.0f, b1 = 0.0f;
  const uint c0 = thread_id, c1 = thread_id + 1024u;
  for (uint base = 0u; base < mp.routes_per_row; base += 32u) {
    const uint chunk = min(32u, mp.routes_per_row - base);
    if (thread_id < chunk) {
      tg_grouped[thread_id] = route_rows[route_base + base + thread_id];
      tg_weights[thread_id] = routing_weights[route_base + base + thread_id];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0u; i < chunk; ++i) {
      const uint g = tg_grouped[i];
      if (g != ~0u) {
        const float rw = tg_weights[i];
        device const bfloat *erow = expert_output + ulong(g) * hidden;
        b0 += rw * float(erow[c0]);
        b1 += rw * float(erow[c1]);
      }
    }
    if (base + 32u < mp.routes_per_row) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  b_tg[c0] = bfloat(b0);
  b_tg[c1] = bfloat(b1);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 2. Exact quarters combine + RMSNorm + per-stream PLAIN8 INT8 quantize reading branch from b_tg.
  const uint q = thread_id / kRowThreads, tid = thread_id % kRowThreads;
  const uint width = kStreams * hidden;
  device Stream *x = streams + ulong(row) * width;
  float mine[kNormValues];
  const float w_q = weights[row * kStreams + q];
  for (uint i = 0; i < kNormValues; ++i) {
    const uint col = tid + i * kRowThreads;
    const float comb = hyper_combined(float(x[q * hidden + col]), float(b_tg[col]), w_q);
    const Stream stored = Stream(comb);
    mine[i] = float(stored);
    x[q * hidden + col] = stored;
  }
  float sum = 0.0f;
  for (uint i = 0; i < kNormValues; ++i) sum += mine[i] * mine[i];
  sum = simd_sum(sum);
  if (lane == 0) scratch[simdgroup] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  if (tid == 0) {
    float total = 0.0f;
    for (uint g = 0; g < kSimdgroups; ++g) total += scratch[q * kSimdgroups + g];
    rms_scales[q] = rsqrt(total / hidden + kRmsEpsilon);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device bfloat *out = normalized + ulong(row) * width;
  device int8_t *out_c = codes + ulong(row) * width;
  float own_bf[kNormValues];
  float smax = 0.0f;
  uint fin = 1u;
  float dot = 0.0f;
  if (!p.inject) {
    for (uint i = 0; i < kNormValues; ++i) {
      const uint c = q * hidden + tid + i * kRowThreads;
      const bfloat bv = bfloat(mine[i] * rms_scales[q] * norm[c]);
      out[c] = bv;
      const float xf = float(bv);
      own_bf[i] = xf;
      if (!isfinite(xf)) fin = 0u;
      smax = max(smax, fabs(xf));
    }
  } else {
    device const float *w = inject + ulong(q) * width;
    for (uint s = 0; s < kStreams; ++s) {
      const float sc = rms_scales[s];
      float xv[kNormValues], ns[kNormValues], ws[kNormValues];
      for (uint i = 0; i < kNormValues; ++i) {
        const uint c = s * hidden + tid + i * kRowThreads;
        xv[i] = float(x[c]);
        ns[i] = norm[c];
        ws[i] = w[c];
      }
      for (uint i = 0; i < kNormValues; ++i) {
        const uint c = s * hidden + tid + i * kRowThreads;
        const float v = xv[i] * sc * ns[i];
        if (s == q) {
          const bfloat bv = bfloat(v);
          out[c] = bv;
          const float xf = float(bv);
          own_bf[i] = xf;
          if (!isfinite(xf)) fin = 0u;
          smax = max(smax, fabs(xf));
        }
        dot += ws[i] * v;
      }
    }
  }
  smax = simd_max(smax);
  fin = simd_and(fin);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) {
    scratch[simdgroup] = smax;
    fin_tg[simdgroup] = fin;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float row_max = 0.0f;
  uint row_fin = 1u;
  for (uint g = 0; g < kSimdgroups; ++g) {
    row_max = max(row_max, scratch[q * kSimdgroups + g]);
    row_fin &= fin_tg[q * kSimdgroups + g];
  }
  const float qsc = row_fin ? (row_max / 127.0f) : NAN;
  const float qinv = (row_fin && row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
  if (tid == 0) scales[ulong(row) * kStreams + q] = qsc;
  for (uint i = 0; i < kNormValues; ++i) {
    const uint c = q * hidden + tid + i * kRowThreads;
    out_c[c] = int8_t(int(clamp(rint(own_bf[i] * qinv), -127.0f, 127.0f)));
  }
  if (!p.inject) return;
  dot = simd_sum(dot);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) scratch[simdgroup] = dot;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid != 0) return;
  float total = 0.0f;
  for (uint g = 0; g < kSimdgroups; ++g) total += scratch[q * kSimdgroups + g];
  weights[row * kStreams + q] = 2.0f * splash_sigmoid(total / kStreams);
}

kernel void hyper_connection_moe_combine_norm_quarters_plain8_2048(
    device float *streams [[buffer(0)]], device const float *norm [[buffer(1)]],
    device const float *inject [[buffer(2)]], device bfloat *normalized [[buffer(3)]],
    device float *weights [[buffer(4)]], device const bfloat *expert_output [[buffer(5)]],
    device const uint *route_rows [[buffer(6)]], device const float *routing_weights [[buffer(7)]],
    device int8_t *codes [[buffer(8)]], device float *scales [[buffer(9)]],
    constant HyperConnectionMoeParams &mp [[buffer(10)]],
    uint row [[threadgroup_position_in_grid]], uint thread_id [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint simdgroup [[simdgroup_index_in_threadgroup]]) {
  threadgroup bfloat b_tg[2048u];
  threadgroup uint tg_grouped[32];
  threadgroup float tg_weights[32];
  threadgroup float scratch[kStreams * kSimdgroups];
  threadgroup float rms_scales[kStreams];
  threadgroup uint fin_tg[kStreams * kSimdgroups];
  hyper_moe_combine_norm_quarters_plain8_2048_impl<float>(
      streams, norm, inject, normalized, weights, expert_output, route_rows, routing_weights, codes, scales, mp, row,
      thread_id, lane, simdgroup, b_tg, tg_grouped, tg_weights, scratch, rms_scales, fin_tg);
}

kernel void hyper_connection_moe_combine_norm_quarters_plain8_bf16_2048(
    device bfloat *streams [[buffer(0)]], device const float *norm [[buffer(1)]],
    device const float *inject [[buffer(2)]], device bfloat *normalized [[buffer(3)]],
    device float *weights [[buffer(4)]], device const bfloat *expert_output [[buffer(5)]],
    device const uint *route_rows [[buffer(6)]], device const float *routing_weights [[buffer(7)]],
    device int8_t *codes [[buffer(8)]], device float *scales [[buffer(9)]],
    constant HyperConnectionMoeParams &mp [[buffer(10)]],
    uint row [[threadgroup_position_in_grid]], uint thread_id [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint simdgroup [[simdgroup_index_in_threadgroup]]) {
  threadgroup bfloat b_tg[2048u];
  threadgroup uint tg_grouped[32];
  threadgroup float tg_weights[32];
  threadgroup float scratch[kStreams * kSimdgroups];
  threadgroup float rms_scales[kStreams];
  threadgroup uint fin_tg[kStreams * kSimdgroups];
  hyper_moe_combine_norm_quarters_plain8_2048_impl<bfloat>(
      streams, norm, inject, normalized, weights, expert_output, route_rows, routing_weights, codes, scales, mp, row,
      thread_id, lane, simdgroup, b_tg, tg_grouped, tg_weights, scratch, rms_scales, fin_tg);
}

// Fused hyper_connection_low + prefill int8 quantization: 4 simdgroups (128 threads) per row.
kernel void hyper_connection_low_q8(device bfloat *low [[buffer(0)]], device char *codes [[buffer(1)]],
                                    device float2 *scales [[buffer(2)]],
                                    constant HyperConnectionQ8Params &qp [[buffer(3)]],
                                    uint row [[threadgroup_position_in_grid]],
                                    ushort lane [[thread_index_in_simdgroup]],
                                    ushort sg [[simdgroup_index_in_threadgroup]]) {
  constant HyperConnectionParams &p = qp.hyper;
  if (row >= p.rows) return;
  const uint groups = p.rank / 64u;
  const uint pos = prefill_int8_position(quant_slot(lane));
  threadgroup uchar qbuf[4][64];
  for (uint g = sg; g < groups; g += 4u) {
    const ulong at = ulong(row) * p.rank + ulong(g) * 64u;
    const bfloat b0 = bfloat(splash_silu(float(low[at + lane]) / p.streams));
    const bfloat b1 = bfloat(splash_silu(float(low[at + 32u + lane]) / p.streams));
    low[at + lane] = b0;
    low[at + 32u + lane] = b1;
    const float x0 = float(b0), x1 = float(b1);
    const Int8Block blk = int8_activation_block(simd_max(max(fabs(x0), fabs(x1))));
    const int q0 = int8_activation_code(x0, blk.inverse), q1 = int8_activation_code(x1, blk.inverse);
    qbuf[sg][pos] = uchar(char(q0));
    qbuf[sg][32u + pos] = uchar(char(q1));
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < 16u) {
      reinterpret_cast<device uint *>(codes + at)[lane] =
          reinterpret_cast<threadgroup const uint *>(qbuf[sg])[lane];
    }
    const int sum = simd_sum(q0 + q1);
    const bool finite = simd_all(!int8_activation_not_finite(b0) && !int8_activation_not_finite(b1));
    if (lane == 0) {
      ((device uint2 *)scales)[ulong(g) * qp.storage_rows + row] =
          uint2(int8_activation_bits(blk.scale, finite), int8_activation_bits(blk.scale * float(sum), finite));
    }
  }
}

// silu(low / streams) of the mix's low-rank projection, in place, where its
// down projection's tile did not apply it (gguf_epilogue's EpHyperLow).
kernel void hyper_connection_low(device bfloat *low [[buffer(0)]],
                                 constant HyperConnectionParams &p [[buffer(1)]],
                                 uint index [[thread_position_in_grid]]) {
  if (index >= p.rows * p.rank) return;
  low[index] = bfloat(splash_silu(float(low[index]) / p.streams));
}

// The same values into the up projection's table alone (a decode step's
// rows): a threadgroup per row, a simdgroup per 64-value span.
kernel void hyper_connection_low_table16(device const bfloat *low [[buffer(0)]],
                                         device bfloat *table [[buffer(1)]],
                                         device float *sums [[buffer(2)]],
                                         constant HyperConnectionParams &p [[buffer(3)]],
                                         uint row [[threadgroup_position_in_grid]],
                                         uint lane [[thread_index_in_simdgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]]) {
  if (row >= p.rows) return;
  device const bfloat *x = low + ulong(row) * p.rank;
  for (uint g = sg; g < p.rank / 64; g += kSimdgroups) {
    const uint k = g * 64 + 2 * lane;
    hyper_table16_write(table, sums, p.rank, g, row, lane, bfloat(splash_silu(float(x[k]) / p.streams)),
                        bfloat(splash_silu(float(x[k + 1]) / p.streams)));
  }
}

// The block's input: the mean over the streams of the normalized streams
// gated by sigmoid of the mix's up projection.
kernel void hyper_connection_mix(device const bfloat *normalized [[buffer(0)]],
                                 device const bfloat *gate [[buffer(1)]],
                                 device bfloat *mixed [[buffer(2)]],
                                 constant HyperConnectionParams &p [[buffer(3)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x, d = group.y * kRowThreads + tid;
  if (row >= p.rows || d >= p.hidden) return;
  const ulong base = ulong(row) * p.streams * p.hidden + d;
  float sum = 0.0f;
  for (uint s = 0; s < p.streams; ++s)
    sum += float(normalized[base + s * p.hidden]) * splash_sigmoid(float(gate[base + s * p.hidden]));
  mixed[ulong(row) * p.hidden + d] = bfloat(sum / p.streams);
}

kernel void hyper_connection_mix_vec4(device const bfloat *normalized [[buffer(0)]],
                                      device const bfloat *gate [[buffer(1)]],
                                      device bfloat *mixed [[buffer(2)]],
                                      constant HyperConnectionParams &p [[buffer(3)]],
                                      uint2 group [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x, d = (group.y * kRowThreads + tid) * 4u;
  if (row >= p.rows || d >= p.hidden) return;
  const ulong base = ulong(row) * p.streams * p.hidden + d;
  float4 sum = float4(0.0f);
  for (uint s = 0; s < p.streams; ++s) {
    const float4 n = float4(*reinterpret_cast<device const bfloat4 *>(normalized + base + s * p.hidden));
    const float4 g = float4(*reinterpret_cast<device const bfloat4 *>(gate + base + s * p.hidden));
    sum += n * float4(splash_sigmoid(g.x), splash_sigmoid(g.y), splash_sigmoid(g.z), splash_sigmoid(g.w));
  }
  *reinterpret_cast<device bfloat4 *>(mixed + ulong(row) * p.hidden + d) = bfloat4(sum / float(p.streams));
}

// The mix with the next projection's table (a decode step's rows, hidden a
// multiple of the threadgroup): the threadgroup's 256 values are four
// 64-value spans, which its first four simdgroups write.
kernel void hyper_connection_mix_table16(device const bfloat *normalized [[buffer(0)]],
                                         device const bfloat *gate [[buffer(1)]],
                                         device bfloat *mixed [[buffer(2)]],
                                         device bfloat *table [[buffer(3)]],
                                         device float *sums [[buffer(4)]],
                                         constant HyperConnectionParams &p [[buffer(5)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup bfloat values[kRowThreads];
  const uint row = group.x, d = group.y * kRowThreads + tid;
  if (row >= p.rows) return;
  const ulong base = ulong(row) * p.streams * p.hidden + d;
  float sum = 0.0f;
  for (uint s = 0; s < p.streams; ++s)
    sum += float(normalized[base + s * p.hidden]) * splash_sigmoid(float(gate[base + s * p.hidden]));
  const bfloat value = bfloat(sum / p.streams);
  mixed[ulong(row) * p.hidden + d] = value;
  values[tid] = value;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg >= kRowThreads / 64) return;
  const uint k = sg * 64 + 2 * lane;
  hyper_table16_write(table, sums, p.hidden, group.y * (kRowThreads / 64) + sg, row, lane, values[k],
                      values[k + 1]);
}

// Every stream plus the block's output scaled by the stream's injection weight.
kernel void hyper_connection_combine(device float *streams [[buffer(0)]],
                                     device const bfloat *branch [[buffer(1)]],
                                     device const float *weights [[buffer(2)]],
                                     constant HyperConnectionParams &p [[buffer(3)]],
                                     uint2 group [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x, d = group.y * kRowThreads + tid;
  if (row >= p.rows || d >= p.hidden) return;
  const float b = float(branch[ulong(row) * p.hidden + d]);
  device float *x = streams + ulong(row) * p.streams * p.hidden + d;
  for (uint s = 0; s < p.streams; ++s)
    x[s * p.hidden] = hyper_combined(x[s * p.hidden], b, weights[row * p.streams + s]);
}

kernel void hyper_connection_combine_vec4(device float *streams [[buffer(0)]],
                                          device const bfloat *branch [[buffer(1)]],
                                          device const float *weights [[buffer(2)]],
                                          constant HyperConnectionParams &p [[buffer(3)]],
                                          uint2 group [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x, d = (group.y * kRowThreads + tid) * 4u;
  if (row >= p.rows || d >= p.hidden) return;
  const float4 b = float4(*reinterpret_cast<device const bfloat4 *>(branch + ulong(row) * p.hidden + d));
  device float *x = streams + ulong(row) * p.streams * p.hidden + d;
  for (uint s = 0; s < p.streams; ++s) {
    device float4 *xp = reinterpret_cast<device float4 *>(x + s * p.hidden);
    *xp = *xp + b * weights[row * p.streams + s];
  }
}

kernel void hyper_connection_combine_bf16(device bfloat *streams [[buffer(0)]],
                                          device const bfloat *branch [[buffer(1)]],
                                          device const float *weights [[buffer(2)]],
                                          constant HyperConnectionParams &p [[buffer(3)]],
                                          uint2 group [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x, d = group.y * kRowThreads + tid;
  if (row >= p.rows || d >= p.hidden) return;
  const float b = float(branch[ulong(row) * p.hidden + d]);
  device bfloat *x = streams + ulong(row) * p.streams * p.hidden + d;
  for (uint s = 0; s < p.streams; ++s)
    x[s * p.hidden] = bfloat(hyper_combined(float(x[s * p.hidden]), b, weights[row * p.streams + s]));
}

kernel void hyper_connection_combine_vec4_bf16(device bfloat *streams [[buffer(0)]],
                                               device const bfloat *branch [[buffer(1)]],
                                               device const float *weights [[buffer(2)]],
                                               constant HyperConnectionParams &p [[buffer(3)]],
                                               uint2 group [[threadgroup_position_in_grid]],
                                               uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x, d = (group.y * kRowThreads + tid) * 4u;
  if (row >= p.rows || d >= p.hidden) return;
  const float4 b = float4(*reinterpret_cast<device const bfloat4 *>(branch + ulong(row) * p.hidden + d));
  device bfloat *x = streams + ulong(row) * p.streams * p.hidden + d;
  for (uint s = 0; s < p.streams; ++s) {
    device bfloat4 *xp = reinterpret_cast<device bfloat4 *>(x + s * p.hidden);
    *xp = bfloat4(float4(*xp) + b * weights[row * p.streams + s]);
  }
}

// The streams' start: every stream a copy of the token's embedding.
kernel void hyper_connection_init(device const bfloat *embedding [[buffer(0)]],
                                  device float *streams [[buffer(1)]],
                                  constant HyperConnectionParams &p [[buffer(2)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x, d = group.y * kRowThreads + tid;
  if (row >= p.rows || d >= p.hidden) return;
  const float e = float(embedding[ulong(row) * p.hidden + d]);
  device float *x = streams + ulong(row) * p.streams * p.hidden + d;
  for (uint s = 0; s < p.streams; ++s) x[s * p.hidden] = e;
}

kernel void hyper_connection_init_bf16(device const bfloat *embedding [[buffer(0)]],
                                       device bfloat *streams [[buffer(1)]],
                                       constant HyperConnectionParams &p [[buffer(2)]],
                                       uint2 group [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x, d = (group.y * kRowThreads + tid) * 4u;
  if (row >= p.rows || d >= p.hidden) return;
  const bfloat4 e = *reinterpret_cast<device const bfloat4 *>(embedding + ulong(row) * p.hidden + d);
  device bfloat *x = streams + ulong(row) * p.streams * p.hidden + d;
  for (uint s = 0; s < p.streams; ++s) *reinterpret_cast<device bfloat4 *>(x + s * p.hidden) = e;
}

// The mean of each row's streams (bf16), at column p.column of row p.row + r
// of a destination of p.stride values: Qwen3.8-Flash-Next's capture of a
// layer's output, which its DFlash2 draft reads (DFlashDraftLayout's
// target_hidden_reduction).
kernel void hyper_connection_stream_mean(device const float *streams [[buffer(0)]],
                                         device bfloat *destination [[buffer(1)]],
                                         constant HyperStreamMeanParams &p [[buffer(2)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x, d = group.y * kRowThreads + tid;
  if (row >= p.rows || d >= p.hidden) return;
  device const float *x = streams + ulong(row) * p.streams * p.hidden + d;
  float sum = 0.0f;
  for (uint s = 0; s < p.streams; ++s) sum += x[s * p.hidden];
  destination[ulong(p.row + row) * p.stride + p.column + d] = bfloat(sum / float(p.streams));
}

kernel void hyper_connection_stream_mean_bf16(device const bfloat *streams [[buffer(0)]],
                                              device bfloat *destination [[buffer(1)]],
                                              constant HyperStreamMeanParams &p [[buffer(2)]],
                                              uint2 group [[threadgroup_position_in_grid]],
                                              uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x, d = (group.y * kRowThreads + tid) * 4u;
  if (row >= p.rows || d >= p.hidden) return;
  device const bfloat *x = streams + ulong(row) * p.streams * p.hidden + d;
  float4 sum = float4(0.0f);
  for (uint s = 0; s < p.streams; ++s) sum += float4(*reinterpret_cast<device const bfloat4 *>(x + s * p.hidden));
  *reinterpret_cast<device bfloat4 *>(destination + ulong(p.row + row) * p.stride + p.column + d) =
      bfloat4(sum / float(p.streams));
}
