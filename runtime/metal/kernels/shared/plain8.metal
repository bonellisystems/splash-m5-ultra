// Native full-K per-channel symmetric INT8 (GGUF_FMT_PLAIN8) kernels for Apple10 NAX.
// Weights live in contiguous row-major [N][K] int8_t (plane0) with [N] float per-row scales
// at stride (plane_input_size / 256) floats in meta.
// - RMSNorm'd inputs (K <= 2048): single per-row scale -> 209-213 TOPS full-K NAX matmul2d.
// - Multi-stream / post-activation inputs (K >= 4096: hyper.down 4x2048, out_proj/o_proj 4x1024;
//   MoE down_proj 4x128): 4-quarter per-group activation scales -> zero outlier/cross-stream crushing.
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/Gguf.h"
#include "metal/abi/MoE.h"
#include "metal/abi/Plain8.h"
#include "metal/abi/QuantFormat.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/gguf_tile.h"
#include "metal/kernels/common/moe_expert_slab.h"

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
using namespace metal;
using namespace mpp::tensor_ops;

inline float plain8_scale_logit(int dot, float sa, float sb) {
#pragma clang fp reassociate(off)
  return (float(dot) * sa) * sb;
}

// ---- 1. Symmetric INT8 Activation Quantizers ----
// 1a. General per-row quantizer: Grid {rows, 1, 1}, Threads {128, 1, 1}.
// Register-cached single-pass fast paths for K=2048 (4 float4/thread) and K=4096 (8 float4/thread) -> zero 2nd DRAM read!
kernel void plain8_quantize_rows(device const bfloat *input [[buffer(0)]],
                                 device int8_t *out_codes [[buffer(1)]],
                                 device float *out_scales [[buffer(2)]],
                                 constant Plain8QuantParams &p [[buffer(3)]],
                                 uint row [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 ushort lane [[thread_index_in_simdgroup]],
                                 ushort sg [[simdgroup_index_in_threadgroup]]) {
  if (row >= p.rows) return;
  threadgroup float sg_max[4];
  threadgroup uint sg_fin[4];
  const uint K = p.input_size;
  const uint vecs = K / 4u;
  device const bfloat4 *in4 = reinterpret_cast<device const bfloat4 *>(input + ulong(row) * K);
  device char4 *out4 = reinterpret_cast<device char4 *>(out_codes + ulong(row) * K);

  if (K == 2048u) {
    float4 xs[4];
    float amax = 0.0f;
    uint fin = 1u;
#pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
      const float4 x = float4(in4[tid + i * 128u]);
      xs[i] = x;
      if (!isfinite(x.x) || !isfinite(x.y) || !isfinite(x.z) || !isfinite(x.w)) fin = 0u;
      amax = max(amax, max(max(fabs(x.x), fabs(x.y)), max(fabs(x.z), fabs(x.w))));
    }
    amax = simd_max(amax);
    fin = simd_and(fin);
    if (lane == 0u) {
      sg_max[sg] = amax;
      sg_fin[sg] = fin;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float row_max = max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3]));
    const bool row_fin = (sg_fin[0] & sg_fin[1] & sg_fin[2] & sg_fin[3]) != 0u;
    const float scale = row_fin ? (row_max / 127.0f) : NAN;
    const float inv = (row_fin && row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
    if (tid == 0u) out_scales[row] = scale;
#pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
      const float4 q = clamp(rint(xs[i] * inv), float4(-127.0f), float4(127.0f));
      out4[tid + i * 128u] = char4(int(q.x), int(q.y), int(q.z), int(q.w));
    }
    return;
  }

  if (K == 4096u) {
    float4 xs[8];
    float amax = 0.0f;
    uint fin = 1u;
#pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
      const float4 x = float4(in4[tid + i * 128u]);
      xs[i] = x;
      if (!isfinite(x.x) || !isfinite(x.y) || !isfinite(x.z) || !isfinite(x.w)) fin = 0u;
      amax = max(amax, max(max(fabs(x.x), fabs(x.y)), max(fabs(x.z), fabs(x.w))));
    }
    amax = simd_max(amax);
    fin = simd_and(fin);
    if (lane == 0u) {
      sg_max[sg] = amax;
      sg_fin[sg] = fin;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float row_max = max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3]));
    const bool row_fin = (sg_fin[0] & sg_fin[1] & sg_fin[2] & sg_fin[3]) != 0u;
    const float scale = row_fin ? (row_max / 127.0f) : NAN;
    const float inv = (row_fin && row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
    if (tid == 0u) out_scales[row] = scale;
#pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
      const float4 q = clamp(rint(xs[i] * inv), float4(-127.0f), float4(127.0f));
      out4[tid + i * 128u] = char4(int(q.x), int(q.y), int(q.z), int(q.w));
    }
    return;
  }

  float amax = 0.0f;
  uint fin = 1u;
  for (uint v = tid; v < vecs; v += 128u) {
    const float4 x = float4(in4[v]);
    if (!isfinite(x.x) || !isfinite(x.y) || !isfinite(x.z) || !isfinite(x.w)) fin = 0u;
    amax = max(amax, max(max(fabs(x.x), fabs(x.y)), max(fabs(x.z), fabs(x.w))));
  }
  amax = simd_max(amax);
  fin = simd_and(fin);
  if (lane == 0u) {
    sg_max[sg] = amax;
    sg_fin[sg] = fin;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float row_max = max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3]));
  const bool row_fin = (sg_fin[0] & sg_fin[1] & sg_fin[2] & sg_fin[3]) != 0u;
  const float scale = row_fin ? (row_max / 127.0f) : NAN;
  const float inv = (row_fin && row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
  if (tid == 0u) out_scales[row] = scale;

  for (uint v = tid; v < vecs; v += 128u) {
    const float4 x = float4(in4[v]) * inv;
    const float4 q = clamp(rint(x), float4(-127.0f), float4(127.0f));
    out4[v] = char4(int(q.x), int(q.y), int(q.z), int(q.w));
  }
}

// 1b. Barrier-free 4-row-per-TG quantizer for K=256 (hyper.up input h.low):
// Grid {(rows + 3)/4, 1, 1}, Threads {128, 1, 1} (1 SG = 32 lanes x 2 bfloat4 = 256 elems/row).
kernel void plain8_quantize_rows_k256(device const bfloat *input [[buffer(0)]],
                                      device int8_t *out_codes [[buffer(1)]],
                                      device float *out_scales [[buffer(2)]],
                                      constant Plain8QuantParams &p [[buffer(3)]],
                                      uint tg_id [[threadgroup_position_in_grid]],
                                      ushort lane [[thread_index_in_simdgroup]],
                                      ushort sg [[simdgroup_index_in_threadgroup]]) {
  const uint row = tg_id * 4u + sg;
  if (row >= p.rows) return;
  device const bfloat4 *in4 = reinterpret_cast<device const bfloat4 *>(input + ulong(row) * 256u);
  device char4 *out4 = reinterpret_cast<device char4 *>(out_codes + ulong(row) * 256u);
  const float4 x0 = float4(in4[lane]);
  const float4 x1 = float4(in4[lane + 32u]);
  uint fin = (isfinite(x0.x) && isfinite(x0.y) && isfinite(x0.z) && isfinite(x0.w) &&
              isfinite(x1.x) && isfinite(x1.y) && isfinite(x1.z) && isfinite(x1.w)) ? 1u : 0u;
  float amax = max(max(max(fabs(x0.x), fabs(x0.y)), max(fabs(x0.z), fabs(x0.w))),
                   max(max(fabs(x1.x), fabs(x1.y)), max(fabs(x1.z), fabs(x1.w))));
  amax = simd_max(amax);
  fin = simd_and(fin);
  const float scale = fin ? (amax / 127.0f) : NAN;
  const float inv = (fin && amax > 0.0f) ? (127.0f / amax) : 0.0f;
  if (lane == 0u) out_scales[row] = scale;
  const float4 q0 = clamp(rint(x0 * inv), float4(-127.0f), float4(127.0f));
  const float4 q1 = clamp(rint(x1 * inv), float4(-127.0f), float4(127.0f));
  out4[lane] = char4(int(q0.x), int(q0.y), int(q0.z), int(q0.w));
  out4[lane + 32u] = char4(int(q1.x), int(q1.y), int(q1.z), int(q1.w));
}

// 1c. Barrier-free 4-quarter quantizer for K >= 4096 (hyper.down 4x2048, out_proj/o_proj 4x1024):
// 1 SG owns 1 quarter of K -> zero threadgroup_barrier, emits [rows, 4] float scales.
// Grid {rows, 1, 1}, Threads {128, 1, 1}.
kernel void plain8_quantize_rows_s4(device const bfloat *input [[buffer(0)]],
                                    device int8_t *out_codes [[buffer(1)]],
                                    device float *out_scales [[buffer(2)]],
                                    constant Plain8QuantParams &p [[buffer(3)]],
                                    uint row [[threadgroup_position_in_grid]],
                                    ushort lane [[thread_index_in_simdgroup]],
                                    ushort sg [[simdgroup_index_in_threadgroup]]) {
  if (row >= p.rows) return;
  const uint K = p.input_size;
  const uint q_len = K / 4u;
  const uint q_vecs = q_len / 4u;
  const ulong base = ulong(row) * K + ulong(sg) * q_len;
  device const bfloat4 *in4 = reinterpret_cast<device const bfloat4 *>(input + base);
  device char4 *out4 = reinterpret_cast<device char4 *>(out_codes + base);
  float amax = 0.0f;
  uint fin = 1u;
  for (uint v = lane; v < q_vecs; v += 32u) {
    const float4 x = float4(in4[v]);
    if (!isfinite(x.x) || !isfinite(x.y) || !isfinite(x.z) || !isfinite(x.w)) fin = 0u;
    amax = max(amax, max(max(fabs(x.x), fabs(x.y)), max(fabs(x.z), fabs(x.w))));
  }
  amax = simd_max(amax);
  fin = simd_and(fin);
  const float scale = fin ? (amax / 127.0f) : NAN;
  const float inv = (fin && amax > 0.0f) ? (127.0f / amax) : 0.0f;
  if (lane == 0u) out_scales[ulong(row) * 4u + sg] = scale;
  for (uint v = lane; v < q_vecs; v += 32u) {
    const float4 q = clamp(rint(float4(in4[v]) * inv), float4(-127.0f), float4(127.0f));
    out4[v] = char4(int(q.x), int(q.y), int(q.z), int(q.w));
  }
}

// 1d. Packed 1-scale variant for MoE input: codes at byte 0, scales at byte rows * input_size.
// Register-cached single-pass fast path for K=2048.
kernel void plain8_quantize_rows_packed(device const bfloat *input [[buffer(0)]],
                                        device uchar *out_buf [[buffer(1)]],
                                        constant Plain8QuantParams &p [[buffer(2)]],
                                        uint row [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        ushort lane [[thread_index_in_simdgroup]],
                                        ushort sg [[simdgroup_index_in_threadgroup]]) {
  if (row >= p.rows) return;
  threadgroup float sg_max[4];
  threadgroup uint sg_fin[4];
  const uint K = p.input_size;
  const uint vecs = K / 4u;
  device const bfloat4 *in4 = reinterpret_cast<device const bfloat4 *>(input + ulong(row) * K);
  device int8_t *out_codes = reinterpret_cast<device int8_t *>(out_buf);
  device float *out_scales = reinterpret_cast<device float *>(out_buf + ulong(p.rows) * K);
  device char4 *out4 = reinterpret_cast<device char4 *>(out_codes + ulong(row) * K);

  if (K == 2048u) {
    float4 xs[4];
    float amax = 0.0f;
    uint fin = 1u;
#pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
      const float4 x = float4(in4[tid + i * 128u]);
      xs[i] = x;
      if (!isfinite(x.x) || !isfinite(x.y) || !isfinite(x.z) || !isfinite(x.w)) fin = 0u;
      amax = max(amax, max(max(fabs(x.x), fabs(x.y)), max(fabs(x.z), fabs(x.w))));
    }
    amax = simd_max(amax);
    fin = simd_and(fin);
    if (lane == 0u) {
      sg_max[sg] = amax;
      sg_fin[sg] = fin;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float row_max = max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3]));
    const bool row_fin = (sg_fin[0] & sg_fin[1] & sg_fin[2] & sg_fin[3]) != 0u;
    const float scale = row_fin ? (row_max / 127.0f) : NAN;
    const float inv = (row_fin && row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
    if (tid == 0u) out_scales[row] = scale;
#pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
      const float4 q = clamp(rint(xs[i] * inv), float4(-127.0f), float4(127.0f));
      out4[tid + i * 128u] = char4(int(q.x), int(q.y), int(q.z), int(q.w));
    }
    return;
  }

  float amax = 0.0f;
  uint fin = 1u;
  for (uint v = tid; v < vecs; v += 128u) {
    const float4 x = float4(in4[v]);
    if (!isfinite(x.x) || !isfinite(x.y) || !isfinite(x.z) || !isfinite(x.w)) fin = 0u;
    amax = max(amax, max(max(fabs(x.x), fabs(x.y)), max(fabs(x.z), fabs(x.w))));
  }
  amax = simd_max(amax);
  fin = simd_and(fin);
  if (lane == 0u) {
    sg_max[sg] = amax;
    sg_fin[sg] = fin;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float row_max = max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3]));
  const bool row_fin = (sg_fin[0] & sg_fin[1] & sg_fin[2] & sg_fin[3]) != 0u;
  const float scale = row_fin ? (row_max / 127.0f) : NAN;
  const float inv = (row_fin && row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
  if (tid == 0u) out_scales[row] = scale;

  for (uint v = tid; v < vecs; v += 128u) {
    const float4 x = float4(in4[v]) * inv;
    const float4 q = clamp(rint(x), float4(-127.0f), float4(127.0f));
    out4[v] = char4(int(q.x), int(q.y), int(q.z), int(q.w));
  }
}

// 1d2. Barrier-free 4-row-per-TG packed quantizer for K=512 (MoE intermediate):
// 1 SG = 32 lanes x 4 bfloat4 = 512 elements in registers -> zero barrier, zero 2nd DRAM read!
// Grid {(rows + 3)/4, 1, 1}, Threads {128, 1, 1}.
kernel void plain8_quantize_rows_k512_packed(device const bfloat *input [[buffer(0)]],
                                             device uchar *out_buf [[buffer(1)]],
                                             constant Plain8QuantParams &p [[buffer(2)]],
                                             uint tg_id [[threadgroup_position_in_grid]],
                                             ushort lane [[thread_index_in_simdgroup]],
                                             ushort sg [[simdgroup_index_in_threadgroup]]) {
  const uint row = tg_id * 4u + sg;
  if (row >= p.rows) return;
  device const bfloat4 *in4 = reinterpret_cast<device const bfloat4 *>(input + ulong(row) * 512u);
  device int8_t *out_codes = reinterpret_cast<device int8_t *>(out_buf);
  device float *out_scales = reinterpret_cast<device float *>(out_buf + ulong(p.rows) * 512u);
  device char4 *out4 = reinterpret_cast<device char4 *>(out_codes + ulong(row) * 512u);
  float4 xs[4];
  float amax = 0.0f;
  uint fin = 1u;
#pragma unroll
  for (uint i = 0u; i < 4u; ++i) {
    const float4 x = float4(in4[lane + i * 32u]);
    xs[i] = x;
    if (!isfinite(x.x) || !isfinite(x.y) || !isfinite(x.z) || !isfinite(x.w)) fin = 0u;
    amax = max(amax, max(max(fabs(x.x), fabs(x.y)), max(fabs(x.z), fabs(x.w))));
  }
  amax = simd_max(amax);
  fin = simd_and(fin);
  const float scale = fin ? (amax / 127.0f) : NAN;
  const float inv = (fin && amax > 0.0f) ? (127.0f / amax) : 0.0f;
  if (lane == 0u) out_scales[row] = scale;
#pragma unroll
  for (uint i = 0u; i < 4u; ++i) {
    const float4 q = clamp(rint(xs[i] * inv), float4(-127.0f), float4(127.0f));
    out4[lane + i * 32u] = char4(int(q.x), int(q.y), int(q.z), int(q.w));
  }
}

// 1e. Packed 4-group barrier-free quantizer for MoE post-SwiGLU intermediate (K = 512 -> 4 x 128):
// 1 SG = 32 lanes x bfloat4 = 128 elements -> zero barrier, eliminates post-SwiGLU outlier crushing!
kernel void plain8_quantize_rows_g4_packed(device const bfloat *input [[buffer(0)]],
                                           device uchar *out_buf [[buffer(1)]],
                                           constant Plain8QuantParams &p [[buffer(2)]],
                                           uint row [[threadgroup_position_in_grid]],
                                           ushort lane [[thread_index_in_simdgroup]],
                                           ushort sg [[simdgroup_index_in_threadgroup]]) {
  if (row >= p.rows) return;
  const uint K = p.input_size;
  const uint g_len = K / 4u;
  const uint g_vecs = g_len / 4u;
  const ulong base = ulong(row) * K + ulong(sg) * g_len;
  device const bfloat4 *in4 = reinterpret_cast<device const bfloat4 *>(input + base);
  device int8_t *out_codes = reinterpret_cast<device int8_t *>(out_buf);
  device float *out_scales = reinterpret_cast<device float *>(out_buf + ulong(p.rows) * K);
  device char4 *out4 = reinterpret_cast<device char4 *>(out_codes + base);
  float amax = 0.0f;
  uint fin = 1u;
  for (uint v = lane; v < g_vecs; v += 32u) {
    const float4 x = float4(in4[v]);
    if (!isfinite(x.x) || !isfinite(x.y) || !isfinite(x.z) || !isfinite(x.w)) fin = 0u;
    amax = max(amax, max(max(fabs(x.x), fabs(x.y)), max(fabs(x.z), fabs(x.w))));
  }
  amax = simd_max(amax);
  fin = simd_and(fin);
  const float scale = fin ? (amax / 127.0f) : NAN;
  const float inv = (fin && amax > 0.0f) ? (127.0f / amax) : 0.0f;
  if (lane == 0u) out_scales[ulong(row) * 4u + sg] = scale;
  for (uint v = lane; v < g_vecs; v += 32u) {
    const float4 q = clamp(rint(float4(in4[v]) * inv), float4(-127.0f), float4(127.0f));
    out4[v] = char4(int(q.x), int(q.y), int(q.z), int(q.w));
  }
}

// ---- 2. L2-swizzled walk helper (walk=16, hits 209-213 TOPS on Apple10 M5 Ultra) ----
inline uint2 plain8_swizzle_walk(uint at, uint cols, uint row_tiles) {
  constexpr uint W = 16u;
  const uint blk = at / (W * cols);
  const uint h = min(W, row_tiles - blk * W);
  const uint i = at - blk * W * cols;
  return uint2(i / h, blk * W + i % h);
}

template <GgufEpilogue Ep>
inline bfloat plain8_apply_epilogue(float v, device const bfloat *aux, ulong o, uint streams) {
  if constexpr (Ep == EpNone) {
    return bfloat(v);
  } else if constexpr (Ep == EpResidual) {
    return bfloat(v + float(aux[o]));
  } else if constexpr (Ep == EpUpWithGate) {
    return bfloat(float(bfloat(v)) * splash_silu(float(aux[o])));
  } else {
    return bfloat(splash_silu(float(bfloat(v)) / float(streams)));
  }
}

inline uint2 plain8_swizzle_walk32(uint at, uint cols, uint row_tiles) {
  const uint group = at / (row_tiles * 32u);
  const uint rem = at % (row_tiles * 32u);
  const uint w = min(32u, cols - group * 32u);
  return uint2(group * 32u + (rem % w), rem / w);
}

// ---- 3. Dense 1-Scale Full-K NAX GEMM (BM in {16, 32, 64, 128}, BN = 64, 4 SGs = 128 threads, coalesced uint4) ----
template <uint BM, GgufEpilogue Ep, bool Swizzled>
inline void plain8_gemm_impl(device int8_t *codes, device const float *sa, device int8_t *w0,
                             device const float *meta, device bfloat *output, device const bfloat *aux,
                             constant Plain8GemmParams &p, uint2 tid, uint local_tid,
                             threadgroup float *sb_tg, threadgroup float *sa_tg, threadgroup bfloat *out_tg) {
  const uint cols64 = p.columns / 64u;
  const uint row_tiles = (p.rows + BM - 1u) / BM;
  uint2 tile;
  if constexpr (Swizzled) {
    const uint at = tid.y * 16u + tid.x;
    if (at >= cols64 * row_tiles) return;
    tile = (BM == 128u) ? plain8_swizzle_walk32(at, cols64, row_tiles)
                        : plain8_swizzle_walk(at, cols64, row_tiles);
  } else {
    if (tid.x >= cols64 || tid.y >= row_tiles) return;
    tile = uint2(tid.x, tid.y);
  }
  const uint r0 = tile.y * BM;
  const uint c0 = tile.x * 64u;
  const uint live_m = min(BM, p.rows - r0);
  const uint scale_stride = p.plane_input_size / 256u;

  if (local_tid < 64u) sb_tg[local_tid] = meta[ulong(c0 + local_tid) * scale_stride];
  for (uint i = local_tid; i < live_m; i += 128u) sa_tg[i] = sa[r0 + i];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  auto mA = tensor(codes + ulong(r0) * p.input_size, dextents<int, 2>{int(p.input_size), int(live_m)},
                   array<int, 2>{1, int(p.input_size)});
  auto mB = tensor(w0 + ulong(c0) * p.plane_input_size, dextents<int, 2>{int(p.input_size), 64},
                   array<int, 2>{1, int(p.plane_input_size)});
  constexpr auto desc = matmul2d_descriptor(BM, 64, dynamic_length_v<int>, false, true, false,
                                            matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto acc = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
  op.run(mA, mB, acc);

  if constexpr (BM >= 32u && (Ep == EpNone || Ep == EpHyperLow)) {
    if (((p.out_stride | p.out_offset) & 7u) == 0u) {
      for (ushort e = 0; e < acc.get_capacity(); ++e) {
        if (!acc.is_valid_element(e)) continue;
        const auto idx = acc.get_multidimensional_index(e);
        const uint lr = uint(idx[1]), lc = uint(idx[0]);
        if (lr < live_m) {
          const float v = float(acc[e]) * sa_tg[lr] * sb_tg[lc];
          out_tg[lr * 64u + lc] = plain8_apply_epilogue<Ep>(v, aux, 0u, p.extra);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint total_vecs = live_m * 8u;
      for (uint v = local_tid; v < total_vecs; v += 128u) {
        const uint lr = v >> 3u, vc = (v & 7u) * 8u;
        *reinterpret_cast<device uint4 *>(output + ulong(r0 + lr) * p.out_stride + p.out_offset + c0 + vc) =
            *reinterpret_cast<threadgroup const uint4 *>(out_tg + lr * 64u + vc);
      }
      return;
    }
  }
  for (ushort e = 0; e < acc.get_capacity(); ++e) {
    if (!acc.is_valid_element(e)) continue;
    const auto idx = acc.get_multidimensional_index(e);
    const uint lr = uint(idx[1]), lc = uint(idx[0]);
    if (lr < live_m) {
      const ulong o = ulong(r0 + lr) * p.out_stride + p.out_offset + c0 + lc;
      const float v = float(acc[e]) * sa_tg[lr] * sb_tg[lc];
      output[o] = plain8_apply_epilogue<Ep>(v, aux, o, p.extra);
    }
  }
}

#define PLAIN8_GEMM_ENTRY(BM, swiz, ep, Ep)                                                                             \
  kernel void plain8_gemm_##BM##x64_##ep(                                                                               \
      device int8_t *codes [[buffer(0)]], device const float *sa [[buffer(1)]], device int8_t *w0 [[buffer(2)]],        \
      device const float *meta [[buffer(3)]], device bfloat *output [[buffer(4)]],                                      \
      device const bfloat *aux [[buffer(5)]], constant Plain8GemmParams &p [[buffer(6)]],                               \
      uint2 tid [[threadgroup_position_in_grid]], uint local_tid [[thread_index_in_threadgroup]]) {                     \
    threadgroup float sb_tg[64];                                                                                        \
    threadgroup float sa_tg[BM];                                                                                        \
    threadgroup bfloat out_tg[(BM >= 32u && (Ep == EpNone || Ep == EpHyperLow)) ? (BM * 64u) : 1u];                     \
    plain8_gemm_impl<BM, Ep, swiz>(codes, sa, w0, meta, output, aux, p, tid, local_tid, sb_tg, sa_tg, out_tg);          \
  }
#define PLAIN8_GEMM_ALL_EP(BM, swiz)                                                                                    \
  PLAIN8_GEMM_ENTRY(BM, swiz, a, EpNone)                                                                                \
  PLAIN8_GEMM_ENTRY(BM, swiz, r, EpResidual)                                                                            \
  PLAIN8_GEMM_ENTRY(BM, swiz, g, EpUpWithGate)                                                                          \
  PLAIN8_GEMM_ENTRY(BM, swiz, l, EpHyperLow)

PLAIN8_GEMM_ALL_EP(16, false)
PLAIN8_GEMM_ALL_EP(32, true)
PLAIN8_GEMM_ALL_EP(64, true)
PLAIN8_GEMM_ALL_EP(128, true)
#undef PLAIN8_GEMM_ALL_EP
#undef PLAIN8_GEMM_ENTRY

// ---- 3b. Dense 4-Quarter NAX GEMM (hyper.down 4x2048, out_proj/o_proj 4x1024; zero-spill TGEM + coalesced uint4) ----
template <uint BM, uint SGs, GgufEpilogue Ep, bool Swizzled>
inline void plain8_gemm_s4_impl(device int8_t *codes, device const float *sa, device int8_t *w0,
                                device const float *meta, device bfloat *output, device const bfloat *aux,
                                constant Plain8GemmParams &p, uint2 tid, uint local_tid,
                                threadgroup float *sb_tg, threadgroup float *sa_tg, threadgroup int32_t *acc_tg) {
  static_assert(SGs == 4u && BM % 16u == 0u, "4-SG coalesced 8-col-per-thread layout");
  constexpr uint kRowsPerThread = BM / 16u;
  const uint cols64 = p.columns / 64u;
  const uint row_tiles = (p.rows + BM - 1u) / BM;
  uint2 tile;
  if constexpr (Swizzled) {
    const uint at = tid.y * 16u + tid.x;
    if (at >= cols64 * row_tiles) return;
    tile = plain8_swizzle_walk(at, cols64, row_tiles);
  } else {
    if (tid.x >= cols64 || tid.y >= row_tiles) return;
    tile = uint2(tid.x, tid.y);
  }
  const uint r0 = tile.y * BM;
  const uint c0 = tile.x * 64u;
  const uint live_m = min(BM, p.rows - r0);
  const uint k_q = p.input_size / 4u;
  const uint scale_stride = p.plane_input_size / 256u;

  if (local_tid < 64u) sb_tg[local_tid] = meta[ulong(c0 + local_tid) * scale_stride];
  const uint sa_cnt = live_m * 4u;
  for (uint i = local_tid; i < sa_cnt; i += SGs * 32u) sa_tg[i] = sa[ulong(r0) * 4u + i];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto desc = matmul2d_descriptor(BM, 64, dynamic_length_v<int>, false, true, false,
                                            matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<SGs>> op;
  tensor<threadgroup int32_t, dextents<int, 2>, tensor_inline> tAcc(acc_tg, dextents<int, 2>{64, int(BM)},
                                                                    array<int, 2>{1, 64});
  auto mA0 = tensor(codes + ulong(r0) * p.input_size, dextents<int, 2>{int(k_q), int(live_m)},
                    array<int, 2>{1, int(p.input_size)});
  auto mB0 = tensor(w0 + ulong(c0) * p.plane_input_size, dextents<int, 2>{int(k_q), 64},
                    array<int, 2>{1, int(p.plane_input_size)});
  auto acc = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), int32_t>();

  const uint col_off = (local_tid & 7u) * 8u;
  const uint r_base = local_tid >> 3u;
  float4 sum_lo[kRowsPerThread];
  float4 sum_hi[kRowsPerThread];
#pragma unroll
  for (uint rr = 0u; rr < kRowsPerThread; ++rr) {
    sum_lo[rr] = float4(0.0f);
    sum_hi[rr] = float4(0.0f);
  }

#pragma unroll
  for (uint q = 0u; q < 4u; ++q) {
    const uint k0 = q * k_q;
    auto mA = tensor(codes + ulong(r0) * p.input_size + k0, dextents<int, 2>{int(k_q), int(live_m)},
                     array<int, 2>{1, int(p.input_size)});
    auto mB = tensor(w0 + ulong(c0) * p.plane_input_size + k0, dextents<int, 2>{int(k_q), 64},
                     array<int, 2>{1, int(p.plane_input_size)});
    op.run(mA, mB, acc);
    acc.store(tAcc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint rr = 0u; rr < kRowsPerThread; ++rr) {
      const uint lr = r_base + rr * 16u;
      if (lr < live_m) {
        const float sav = sa_tg[lr * 4u + q];
        threadgroup const int4 *ap = reinterpret_cast<threadgroup const int4 *>(acc_tg + lr * 64u + col_off);
        sum_lo[rr] += float4(ap[0]) * sav;
        sum_hi[rr] += float4(ap[1]) * sav;
      }
    }
    if (q < 3u) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const float4 sb_lo = *reinterpret_cast<threadgroup const float4 *>(sb_tg + col_off);
  const float4 sb_hi = *reinterpret_cast<threadgroup const float4 *>(sb_tg + col_off + 4u);
#pragma unroll
  for (uint rr = 0u; rr < kRowsPerThread; ++rr) {
    const uint lr = r_base + rr * 16u;
    if (lr >= live_m) continue;
    const float4 v_lo = sum_lo[rr] * sb_lo;
    const float4 v_hi = sum_hi[rr] * sb_hi;
    const ulong o = ulong(r0 + lr) * p.out_stride + p.out_offset + c0 + col_off;
    bfloat4 out_lo, out_hi;
    if constexpr (Ep == EpNone) {
      out_lo = bfloat4(v_lo);
      out_hi = bfloat4(v_hi);
    } else if constexpr (Ep == EpHyperLow) {
      const float inv_s = 1.0f / float(p.extra);
      const float4 bf_lo = float4(bfloat4(v_lo)) * inv_s;
      const float4 bf_hi = float4(bfloat4(v_hi)) * inv_s;
      out_lo = bfloat4(float4(splash_silu(bf_lo.x), splash_silu(bf_lo.y), splash_silu(bf_lo.z), splash_silu(bf_lo.w)));
      out_hi = bfloat4(float4(splash_silu(bf_hi.x), splash_silu(bf_hi.y), splash_silu(bf_hi.z), splash_silu(bf_hi.w)));
    } else if constexpr (Ep == EpResidual) {
      const uint4 araw = *reinterpret_cast<device const uint4 *>(aux + o);
      out_lo = bfloat4(v_lo + float4(as_type<bfloat4>(araw.xy)));
      out_hi = bfloat4(v_hi + float4(as_type<bfloat4>(araw.zw)));
    } else {
      const uint4 araw = *reinterpret_cast<device const uint4 *>(aux + o);
      const float4 g_lo = float4(as_type<bfloat4>(araw.xy));
      const float4 g_hi = float4(as_type<bfloat4>(araw.zw));
      const float4 u_lo = float4(bfloat4(v_lo));
      const float4 u_hi = float4(bfloat4(v_hi));
      out_lo = bfloat4(float4(u_lo.x * splash_silu(g_lo.x), u_lo.y * splash_silu(g_lo.y), u_lo.z * splash_silu(g_lo.z),
                              u_lo.w * splash_silu(g_lo.w)));
      out_hi = bfloat4(float4(u_hi.x * splash_silu(g_hi.x), u_hi.y * splash_silu(g_hi.y), u_hi.z * splash_silu(g_hi.z),
                              u_hi.w * splash_silu(g_hi.w)));
    }
    uint4 packed;
    packed.xy = as_type<uint2>(out_lo);
    packed.zw = as_type<uint2>(out_hi);
    *reinterpret_cast<device uint4 *>(output + o) = packed;
  }
}

#define PLAIN8_S4_ENTRY(BM, SGs, swiz, ep, Ep)                                                                          \
  kernel void plain8_gemm_s4_##BM##x64_##ep(                                                                            \
      device int8_t *codes [[buffer(0)]], device const float *sa [[buffer(1)]], device int8_t *w0 [[buffer(2)]],        \
      device const float *meta [[buffer(3)]], device bfloat *output [[buffer(4)]],                                      \
      device const bfloat *aux [[buffer(5)]], constant Plain8GemmParams &p [[buffer(6)]],                               \
      uint2 tid [[threadgroup_position_in_grid]], uint local_tid [[thread_index_in_threadgroup]]) {                     \
    threadgroup float sb_tg[64];                                                                                        \
    threadgroup float sa_tg[BM * 4];                                                                                    \
    threadgroup int32_t acc_tg[BM * 64];                                                                                \
    plain8_gemm_s4_impl<BM, SGs, Ep, swiz>(codes, sa, w0, meta, output, aux, p, tid, local_tid, sb_tg, sa_tg, acc_tg);  \
  }
#define PLAIN8_S4_ALL_EP(BM, SGs, swiz)                                                                                 \
  PLAIN8_S4_ENTRY(BM, SGs, swiz, a, EpNone)                                                                             \
  PLAIN8_S4_ENTRY(BM, SGs, swiz, r, EpResidual)                                                                         \
  PLAIN8_S4_ENTRY(BM, SGs, swiz, g, EpUpWithGate)                                                                       \
  PLAIN8_S4_ENTRY(BM, SGs, swiz, l, EpHyperLow)

PLAIN8_S4_ALL_EP(16, 4, false)
PLAIN8_S4_ALL_EP(32, 4, true)
PLAIN8_S4_ALL_EP(64, 4, true)
#undef PLAIN8_S4_ALL_EP
#undef PLAIN8_S4_ENTRY

// ---- 4. K-Split GEMM (BM in {16, 32, 64, 128}) for narrow-N B1/high-batch/prefill (hyper.down N=256/K=8192, out_proj N=2048/K=4096) ----
// Grid: {columns/64, (rows+BM-1)/BM, splits}, Threads: {128, 1, 1}.
// When in s4 mode (K>=8192, or rows<=32 && K>=4096), each K-split lies wholly inside quarter q = k0 / (input_size / 4)!
template <uint BM>
inline void plain8_gemm_split_impl(device int8_t *codes, device const float *sa, device int8_t *w0,
                                   device const float *meta, device float *partials, constant Plain8GemmParams &p,
                                   uint3 tid, uint local_tid, threadgroup float *sb_tg, threadgroup float *sa_tg) {
  const uint cols64 = p.columns / 64u;
  const uint row_tiles = (p.rows + BM - 1u) / BM;
  if (tid.x >= cols64 || tid.y >= row_tiles || tid.z >= p.splits) return;
  const uint r0 = tid.y * BM, c0 = tid.x * 64u;
  const uint live_m = min(BM, p.rows - r0);
  const uint k_per = p.input_size / p.splits;
  const uint k0 = tid.z * k_per;
  const bool use_s4 = (p.input_size >= 8192u && (p.input_size % 1024u) == 0u) ||
                      (p.rows <= 32u && p.input_size >= 4096u && (p.input_size % 1024u) == 0u);
  const uint q = use_s4 ? (k0 / (p.input_size / 4u)) : 0u;
  (void)meta;
  (void)sb_tg;

  if (local_tid < live_m) sa_tg[local_tid] = use_s4 ? sa[ulong(r0 + local_tid) * 4u + q] : sa[r0 + local_tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  auto mA = tensor(codes + ulong(r0) * p.input_size + k0, dextents<int, 2>{int(k_per), int(live_m)},
                   array<int, 2>{1, int(p.input_size)});
  auto mB = tensor(w0 + ulong(c0) * p.plane_input_size + k0, dextents<int, 2>{int(k_per), 64},
                   array<int, 2>{1, int(p.plane_input_size)});
  constexpr auto desc = matmul2d_descriptor(BM, 64, dynamic_length_v<int>, false, true, false,
                                            matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto acc = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
  op.run(mA, mB, acc);

  const ulong split_base = ulong(tid.z) * ulong(p.rows) * p.out_stride;
  for (ushort e = 0; e < acc.get_capacity(); ++e) {
    if (!acc.is_valid_element(e)) continue;
    const auto idx = acc.get_multidimensional_index(e);
    const uint lr = uint(idx[1]), lc = uint(idx[0]);
    if (lr < live_m) {
      const ulong o = split_base + ulong(r0 + lr) * p.out_stride + p.out_offset + c0 + lc;
      partials[o] = float(acc[e]) * sa_tg[lr];
    }
  }
}

#define PLAIN8_SPLIT_ENTRY(BM)                                                                                          \
  kernel void plain8_gemm_##BM##x64_split(device int8_t *codes [[buffer(0)]], device const float *sa [[buffer(1)]],     \
                                          device int8_t *w0 [[buffer(2)]], device const float *meta [[buffer(3)]],      \
                                          device float *partials [[buffer(4)]],                                         \
                                          constant Plain8GemmParams &p [[buffer(5)]],                                   \
                                          uint3 tid [[threadgroup_position_in_grid]],                                   \
                                          uint local_tid [[thread_index_in_threadgroup]]) {                             \
    threadgroup float sb_tg[64];                                                                                        \
    threadgroup float sa_tg[BM];                                                                                        \
    plain8_gemm_split_impl<BM>(codes, sa, w0, meta, partials, p, tid, local_tid, sb_tg, sa_tg);                         \
  }
PLAIN8_SPLIT_ENTRY(16)
PLAIN8_SPLIT_ENTRY(32)
PLAIN8_SPLIT_ENTRY(64)
PLAIN8_SPLIT_ENTRY(128)
#undef PLAIN8_SPLIT_ENTRY

#define PLAIN8_SPLIT_REDUCE_ENTRY(ep, Ep)                                                                               \
  kernel void plain8_split_reduce_##ep(device const float *partials [[buffer(0)]], device bfloat *output [[buffer(1)]], \
                                       device const bfloat *aux [[buffer(2)]], device const float *meta [[buffer(3)]],  \
                                       constant Plain8SplitReduceParams &p [[buffer(4)]],                               \
                                       uint2 gid [[thread_position_in_grid]]) {                                         \
    const uint col = gid.x * 4u, row = gid.y;                                                                           \
    if (row >= p.rows || col >= p.columns) return;                                                                      \
    const ulong base = ulong(row) * p.out_stride + p.out_offset + col;                                                  \
    const ulong split_stride = ulong(p.rows) * p.out_stride;                                                            \
    float4 sum = float4(0.0f);                                                                                          \
    for (uint sp = 0u; sp < p.splits; ++sp)                                                                             \
      sum += *reinterpret_cast<device const float4 *>(partials + ulong(sp) * split_stride + base);                      \
    const uint ss = p.scale_stride;                                                                                     \
    if (ss != 0u) {                                                                                                     \
      const float4 sb(meta[ulong(col + 0u) * ss], meta[ulong(col + 1u) * ss], meta[ulong(col + 2u) * ss],               \
                      meta[ulong(col + 3u) * ss]);                                                                      \
      sum *= sb;                                                                                                        \
    }                                                                                                                   \
    output[base + 0u] = plain8_apply_epilogue<Ep>(sum.x, aux, base + 0u, p.streams);                                    \
    output[base + 1u] = plain8_apply_epilogue<Ep>(sum.y, aux, base + 1u, p.streams);                                    \
    output[base + 2u] = plain8_apply_epilogue<Ep>(sum.z, aux, base + 2u, p.streams);                                    \
    output[base + 3u] = plain8_apply_epilogue<Ep>(sum.w, aux, base + 3u, p.streams);                                    \
  }
PLAIN8_SPLIT_REDUCE_ENTRY(a, EpNone)
PLAIN8_SPLIT_REDUCE_ENTRY(r, EpResidual)
PLAIN8_SPLIT_REDUCE_ENTRY(g, EpUpWithGate)
PLAIN8_SPLIT_REDUCE_ENTRY(l, EpHyperLow)
#undef PLAIN8_SPLIT_REDUCE_ENTRY

// Fused K-split reduce + post-sum column scale + EpHyperLow + barrier-free K=256 PLAIN8 INT8 quantize (4 rows/TG, 1 SG/row):
// Eliminates 81 separate plain8_quantize_rows_k256 dispatches across B1, B256, and B320 (bit-exact with plain8_gemm_s4!).
// Grid: {(rows + 3)/4, 1, 1}, Threads: {128, 1, 1}.
kernel void plain8_split_reduce_l_q8(device const float *partials [[buffer(0)]], device bfloat *output [[buffer(1)]],
                                     device int8_t *out_codes [[buffer(2)]], device float *out_scales [[buffer(3)]],
                                     device const float *meta [[buffer(4)]],
                                     constant Plain8SplitReduceParams &p [[buffer(5)]],
                                     uint tg_id [[threadgroup_position_in_grid]],
                                     ushort lane [[thread_index_in_simdgroup]],
                                     ushort sg [[simdgroup_index_in_threadgroup]]) {
  const uint row = tg_id * 4u + sg;
  if (row >= p.rows) return;
  const ulong row_base = ulong(row) * 256u;
  const ulong split_stride = ulong(p.rows) * 256u;
  const uint c0 = uint(lane) * 4u;
  const uint c1 = (uint(lane) + 32u) * 4u;
  float4 sum0 = float4(0.0f);
  float4 sum1 = float4(0.0f);
  for (uint sp = 0u; sp < p.splits; ++sp) {
    const ulong sp_off = ulong(sp) * split_stride + row_base;
    sum0 += *reinterpret_cast<device const float4 *>(partials + sp_off + c0);
    sum1 += *reinterpret_cast<device const float4 *>(partials + sp_off + c1);
  }
  const uint ss = p.scale_stride;
  if (ss != 0u) {
    const float4 sb0(meta[ulong(c0 + 0u) * ss], meta[ulong(c0 + 1u) * ss], meta[ulong(c0 + 2u) * ss],
                     meta[ulong(c0 + 3u) * ss]);
    const float4 sb1(meta[ulong(c1 + 0u) * ss], meta[ulong(c1 + 1u) * ss], meta[ulong(c1 + 2u) * ss],
                     meta[ulong(c1 + 3u) * ss]);
    sum0 *= sb0;
    sum1 *= sb1;
  }
  const float inv_s = 1.0f / float(p.streams);
  const bfloat4 bf0(bfloat(splash_silu(float(bfloat(sum0.x)) * inv_s)),
                    bfloat(splash_silu(float(bfloat(sum0.y)) * inv_s)),
                    bfloat(splash_silu(float(bfloat(sum0.z)) * inv_s)),
                    bfloat(splash_silu(float(bfloat(sum0.w)) * inv_s)));
  const bfloat4 bf1(bfloat(splash_silu(float(bfloat(sum1.x)) * inv_s)),
                    bfloat(splash_silu(float(bfloat(sum1.y)) * inv_s)),
                    bfloat(splash_silu(float(bfloat(sum1.z)) * inv_s)),
                    bfloat(splash_silu(float(bfloat(sum1.w)) * inv_s)));
  *reinterpret_cast<device bfloat4 *>(output + row_base + c0) = bf0;
  *reinterpret_cast<device bfloat4 *>(output + row_base + c1) = bf1;

  const float4 x0 = float4(bf0);
  const float4 x1 = float4(bf1);
  uint fin = (isfinite(x0.x) && isfinite(x0.y) && isfinite(x0.z) && isfinite(x0.w) &&
              isfinite(x1.x) && isfinite(x1.y) && isfinite(x1.z) && isfinite(x1.w)) ? 1u : 0u;
  float amax = max(max(max(fabs(x0.x), fabs(x0.y)), max(fabs(x0.z), fabs(x0.w))),
                   max(max(fabs(x1.x), fabs(x1.y)), max(fabs(x1.z), fabs(x1.w))));
  amax = simd_max(amax);
  fin = simd_and(fin);
  const float scale = fin ? (amax / 127.0f) : NAN;
  const float inv = (fin && amax > 0.0f) ? (127.0f / amax) : 0.0f;
  if (lane == 0u) out_scales[row] = scale;
  const float4 q0 = clamp(rint(x0 * inv), float4(-127.0f), float4(127.0f));
  const float4 q1 = clamp(rint(x1 * inv), float4(-127.0f), float4(127.0f));
  *reinterpret_cast<device char4 *>(out_codes + row_base + c0) = char4(int(q0.x), int(q0.y), int(q0.z), int(q0.w));
  *reinterpret_cast<device char4 *>(out_codes + row_base + c1) = char4(int(q1.x), int(q1.y), int(q1.z), int(q1.w));
}

// ---- 5. FP32 Output GEMM (sampled lm_head & draft vocabulary head) ----
template <uint BM, bool Swizzled>
inline void plain8_gemm_f32_impl(device int8_t *codes, device const float *sa, device int8_t *w0,
                                 device const float *meta, device float *output, constant Plain8GemmParams &p,
                                 uint2 tid, uint local_tid, threadgroup float *sb_tg, threadgroup float *sa_tg) {
  const uint cols64 = p.columns / 64u;
  const uint row_tiles = (p.rows + BM - 1u) / BM;
  uint2 tile;
  if constexpr (Swizzled) {
    const uint at = tid.y * 16u + tid.x;
    if (at >= cols64 * row_tiles) return;
    tile = plain8_swizzle_walk(at, cols64, row_tiles);
  } else {
    if (tid.x >= cols64 || tid.y >= row_tiles) return;
    tile = uint2(tid.x, tid.y);
  }
  const uint r0 = tile.y * BM, c0 = tile.x * 64u;
  const uint live_m = min(BM, p.rows - r0);
  const uint scale_stride = p.plane_input_size / 256u;

  if (local_tid < 64u) sb_tg[local_tid] = meta[ulong(c0 + local_tid) * scale_stride];
  for (uint i = local_tid; i < live_m; i += 128u) sa_tg[i] = sa[r0 + i];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  auto mA = tensor(codes + ulong(r0) * p.input_size, dextents<int, 2>{int(p.input_size), int(live_m)},
                   array<int, 2>{1, int(p.input_size)});
  auto mB = tensor(w0 + ulong(c0) * p.plane_input_size, dextents<int, 2>{int(p.input_size), 64},
                   array<int, 2>{1, int(p.plane_input_size)});
  constexpr auto desc = matmul2d_descriptor(BM, 64, dynamic_length_v<int>, false, true, false,
                                            matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto acc = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
  op.run(mA, mB, acc);

  for (ushort e = 0; e < acc.get_capacity(); ++e) {
    if (!acc.is_valid_element(e)) continue;
    const auto idx = acc.get_multidimensional_index(e);
    const uint lr = uint(idx[1]), lc = uint(idx[0]);
    if (lr < live_m) {
      output[ulong(r0 + lr) * p.out_stride + p.out_offset + c0 + lc] = float(acc[e]) * sa_tg[lr] * sb_tg[lc];
    }
  }
}

#define PLAIN8_F32_ENTRY(BM, swiz)                                                                                      \
  kernel void plain8_gemm_##BM##x64_f32(                                                                                \
      device int8_t *codes [[buffer(0)]], device const float *sa [[buffer(1)]], device int8_t *w0 [[buffer(2)]],        \
      device const float *meta [[buffer(3)]], device float *output [[buffer(4)]],                                       \
      constant Plain8GemmParams &p [[buffer(5)]], uint2 tid [[threadgroup_position_in_grid]],                           \
      uint local_tid [[thread_index_in_threadgroup]]) {                                                                 \
    threadgroup float sb_tg[64];                                                                                        \
    threadgroup float sa_tg[BM];                                                                                        \
    plain8_gemm_f32_impl<BM, swiz>(codes, sa, w0, meta, output, p, tid, local_tid, sb_tg, sa_tg);                       \
  }
PLAIN8_F32_ENTRY(16, false)
PLAIN8_F32_ENTRY(64, true)
PLAIN8_F32_ENTRY(128, true)
#undef PLAIN8_F32_ENTRY

// ---- 6. Fused Greedy Argmax LM Head (0-bit diff to FP32 argmax, zero TG atomics via TGEM + SIMD shuffle) ----
template <uint BM, bool Swizzled, uint WalkW = 16u>
inline void plain8_argmax_impl(device int8_t *codes, device const float *sa, device int8_t *w0,
                               device const float *meta, device atomic_ulong *packed, constant Plain8GemmParams &p,
                               uint2 tid, uint local_tid, threadgroup int32_t *acc_tg) {
  const uint cols64 = p.columns / 64u;
  const uint row_tiles = (p.rows + BM - 1u) / BM;
  uint2 tile;
  if constexpr (Swizzled) {
    const uint at = tid.y * 16u + tid.x;
    if (at >= cols64 * row_tiles) return;
    const uint blk = at / (WalkW * cols64);
    const uint h = min(WalkW, row_tiles - blk * WalkW);
    const uint i = at - blk * WalkW * cols64;
    tile = uint2(i / h, blk * WalkW + i % h);
  } else {
    if (tid.x >= cols64 || tid.y >= row_tiles) return;
    tile = uint2(tid.x, tid.y);
  }
  const uint r0 = tile.y * BM, c0 = tile.x * 64u;
  const uint live_m = min(BM, p.rows - r0);
  const uint scale_stride = p.plane_input_size / 256u;

  auto mA = tensor(codes + ulong(r0) * p.input_size, dextents<int, 2>{int(p.input_size), int(live_m)},
                   array<int, 2>{1, int(p.input_size)});
  auto mB = tensor(w0 + ulong(c0) * p.plane_input_size, dextents<int, 2>{int(p.input_size), 64},
                   array<int, 2>{1, int(p.plane_input_size)});
  constexpr auto desc = matmul2d_descriptor(BM, 64, dynamic_length_v<int>, false, true, false,
                                            matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto acc = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
  op.run(mA, mB, acc);

  tensor<threadgroup int32_t, dextents<int, 2>, tensor_inline> tAcc(acc_tg, dextents<int, 2>{64, int(BM)},
                                                                    array<int, 2>{1, 64});
  acc.store(tAcc);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint sg = local_tid >> 5u;
  const uint lane = local_tid & 31u;
  const uint col0 = p.out_offset + c0 + lane;
  const uint col1 = p.out_offset + c0 + lane + 32u;
  const float sb0 = meta[ulong(c0 + lane) * scale_stride];
  const float sb1 = meta[ulong(c0 + lane + 32u) * scale_stride];
  const uint shard = (tile.x * SPLASH_TARGET_SAMPLING_SHARDS) / cols64;

  for (uint lr = sg; lr < live_m; lr += 4u) {
    const float sar = sa[r0 + lr];
    uint ord0 = 0u, ord1 = 0u;
    if (col0 < p.out_stride) {
      const float v0 = plain8_scale_logit(acc_tg[lr * 64u + lane], sar, sb0);
      const uint u0 = as_type<uint>(v0 == 0.0f ? 0.0f : v0);
      ord0 = isnan(v0) ? 0u : ((u0 & 0x80000000u) ? ~u0 : (u0 | 0x80000000u));
    }
    if (col1 < p.out_stride) {
      const float v1 = plain8_scale_logit(acc_tg[lr * 64u + lane + 32u], sar, sb1);
      const uint u1 = as_type<uint>(v1 == 0.0f ? 0.0f : v1);
      ord1 = isnan(v1) ? 0u : ((u1 & 0x80000000u) ? ~u1 : (u1 | 0x80000000u));
    }
    const bool take1 = ord1 > ord0;
    const uint best_ord = take1 ? ord1 : ord0;
    const uint best_col = take1 ? col1 : col0;
    const uint max_ord = simd_max(best_ord);
    const uint min_col = simd_min(best_ord == max_ord ? best_col : 0xFFFFFFFFu);
    if (lane == 0u && max_ord != 0u && min_col != 0xFFFFFFFFu) {
      const ulong key = (ulong(max_ord) << 32) | ulong(~min_col);
      const ulong slot = ulong(r0 + lr) * SPLASH_TARGET_SAMPLING_SHARDS + shard;
      const uint cur_ord =
          atomic_load_explicit(reinterpret_cast<device const atomic_uint *>(packed + slot) + 1, memory_order_relaxed);
      if (max_ord >= cur_ord) atomic_max_explicit(packed + slot, key, memory_order_relaxed);
    }
  }
}

kernel void plain8_gemm_16x64_argmax(device int8_t *codes [[buffer(0)]], device const float *sa [[buffer(1)]],
                                     device int8_t *w0 [[buffer(2)]], device const float *meta [[buffer(3)]],
                                     device atomic_ulong *packed [[buffer(4)]], constant Plain8GemmParams &p [[buffer(5)]],
                                     uint2 tid [[threadgroup_position_in_grid]],
                                     uint local_tid [[thread_index_in_threadgroup]]) {
  threadgroup int32_t acc_tg[16 * 64];
  plain8_argmax_impl<16, false>(codes, sa, w0, meta, packed, p, tid, local_tid, acc_tg);
}

kernel void plain8_gemm_64x64_argmax(device int8_t *codes [[buffer(0)]], device const float *sa [[buffer(1)]],
                                     device int8_t *w0 [[buffer(2)]], device const float *meta [[buffer(3)]],
                                     device atomic_ulong *packed [[buffer(4)]], constant Plain8GemmParams &p [[buffer(5)]],
                                     uint2 tid [[threadgroup_position_in_grid]],
                                     uint local_tid [[thread_index_in_threadgroup]]) {
  threadgroup int32_t acc_tg[64 * 64];
  plain8_argmax_impl<64, true, 24u>(codes, sa, w0, meta, packed, p, tid, local_tid, acc_tg);
}

kernel void plain8_gemm_128x64_argmax(device int8_t *codes [[buffer(0)]], device const float *sa [[buffer(1)]],
                                      device int8_t *w0 [[buffer(2)]], device const float *meta [[buffer(3)]],
                                      device atomic_ulong *packed [[buffer(4)]],
                                      constant Plain8GemmParams &p [[buffer(5)]],
                                      uint2 tid [[threadgroup_position_in_grid]],
                                      uint local_tid [[thread_index_in_threadgroup]]) {
  // Keep TGEM <= 1.75 KiB (max occupancy on Apple10; 32 KiB acc_tg drops occupancy by 2x).
  threadgroup float sb_tg[64];
  threadgroup float sa_tg[128];
  threadgroup atomic_uint tg_max_ord[128];
  threadgroup atomic_uint tg_min_col[128];
  const uint cols64 = p.columns / 64u;
  const uint row_tiles = (p.rows + 127u) / 128u;
  const uint at = tid.y * 16u + tid.x;
  if (at >= cols64 * row_tiles) return;
  const uint2 tile = plain8_swizzle_walk(at, cols64, row_tiles);
  const uint r0 = tile.y * 128u, c0 = tile.x * 64u;
  const uint live_m = min(128u, p.rows - r0);
  const uint scale_stride = p.plane_input_size / 256u;

  if (local_tid < 64u) sb_tg[local_tid] = meta[ulong(c0 + local_tid) * scale_stride];
  if (local_tid < live_m) {
    sa_tg[local_tid] = sa[r0 + local_tid];
    atomic_store_explicit(&tg_max_ord[local_tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_min_col[local_tid], 0xFFFFFFFFu, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  auto mA = tensor(codes + ulong(r0) * p.input_size, dextents<int, 2>{int(p.input_size), int(live_m)},
                   array<int, 2>{1, int(p.input_size)});
  auto mB = tensor(w0 + ulong(c0) * p.plane_input_size, dextents<int, 2>{int(p.input_size), 64},
                   array<int, 2>{1, int(p.plane_input_size)});
  constexpr auto desc = matmul2d_descriptor(128, 64, dynamic_length_v<int>, false, true, false,
                                            matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto acc = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
  op.run(mA, mB, acc);

  // Coalesce consecutive elements of the same row in registers before touching TGEM atomics.
  uint cur_lr = 0xFFFFFFFFu;
  uint run_ord = 0u;
  uint run_col = 0xFFFFFFFFu;
  uint saved_lr[16];
  uint saved_ord[16];
  uint saved_col[16];
  uint saved_n = 0u;
  bool overflow = false;
  auto flush_run = [&]() {
    if (cur_lr != 0xFFFFFFFFu && run_ord != 0u) {
      const uint cur = atomic_load_explicit(&tg_max_ord[cur_lr], memory_order_relaxed);
      if (run_ord >= cur) {
        if (run_ord > cur) atomic_fetch_max_explicit(&tg_max_ord[cur_lr], run_ord, memory_order_relaxed);
        if (saved_n < 16u) {
          saved_lr[saved_n] = cur_lr;
          saved_ord[saved_n] = run_ord;
          saved_col[saved_n] = run_col;
          ++saved_n;
        } else {
          overflow = true;
        }
      }
    }
  };
  for (ushort e = 0; e < acc.get_capacity(); ++e) {
    if (!acc.is_valid_element(e)) continue;
    const auto idx = acc.get_multidimensional_index(e);
    const uint lr = uint(idx[1]), lc = uint(idx[0]);
    const uint col = p.out_offset + c0 + lc;
    if (lr >= live_m || col >= p.out_stride) continue;
    const float v = float(acc[e]) * sa_tg[lr] * sb_tg[lc];
    const uint u = as_type<uint>(v == 0.0f ? 0.0f : v);
    const uint ord = isnan(v) ? 0u : ((u & 0x80000000u) ? ~u : (u | 0x80000000u));
    if (ord == 0u) continue;
    if (lr != cur_lr) {
      flush_run();
      cur_lr = lr;
      run_ord = ord;
      run_col = col;
    } else if (ord > run_ord || (ord == run_ord && col < run_col)) {
      run_ord = ord;
      run_col = col;
    }
  }
  flush_run();
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (!overflow) {
    for (uint i = 0u; i < saved_n; ++i) {
      if (saved_ord[i] == atomic_load_explicit(&tg_max_ord[saved_lr[i]], memory_order_relaxed))
        atomic_fetch_min_explicit(&tg_min_col[saved_lr[i]], saved_col[i], memory_order_relaxed);
    }
  } else {
    for (ushort e = 0; e < acc.get_capacity(); ++e) {
      if (!acc.is_valid_element(e)) continue;
      const auto idx = acc.get_multidimensional_index(e);
      const uint lr = uint(idx[1]), lc = uint(idx[0]);
      const uint col = p.out_offset + c0 + lc;
      if (lr < live_m && col < p.out_stride) {
        const float v = float(acc[e]) * sa_tg[lr] * sb_tg[lc];
        const uint u = as_type<uint>(v == 0.0f ? 0.0f : v);
        const uint ord = isnan(v) ? 0u : ((u & 0x80000000u) ? ~u : (u | 0x80000000u));
        if (ord != 0u && ord == atomic_load_explicit(&tg_max_ord[lr], memory_order_relaxed))
          atomic_fetch_min_explicit(&tg_min_col[lr], col, memory_order_relaxed);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint shard = (tile.x * SPLASH_TARGET_SAMPLING_SHARDS) / cols64;
  if (local_tid < live_m) {
    const uint ord = atomic_load_explicit(&tg_max_ord[local_tid], memory_order_relaxed);
    const uint col = atomic_load_explicit(&tg_min_col[local_tid], memory_order_relaxed);
    if (ord != 0u && col != 0xFFFFFFFFu) {
      const ulong key = (ulong(ord) << 32) | ulong(~col);
      const ulong slot = ulong(r0 + local_tid) * SPLASH_TARGET_SAMPLING_SHARDS + shard;
      const uint cur_ord =
          atomic_load_explicit(reinterpret_cast<device const atomic_uint *>(packed + slot) + 1, memory_order_relaxed);
      if (ord >= cur_ord) atomic_max_explicit(packed + slot, key, memory_order_relaxed);
    }
  }
}

// ---- 7. Fused hyper.up + hyper_connection_mix (TGEM-staged coalesced uint4 loads/stores, 4-SG NAX) ----
template <uint BM, uint SGs, bool Swizzled>
inline void plain8_hmix_impl(device int8_t *codes, device const float *sa, device int8_t *w0,
                             device const float *meta, device bfloat *output, device const bfloat *normalized,
                             constant Plain8GemmParams &p, uint2 tid, uint local_tid,
                             threadgroup float *sa_tg, threadgroup float *sb_tg, threadgroup int32_t *acc_tg) {
  static_assert(SGs == 4u && BM % 16u == 0u, "4-SG coalesced 8-col-per-thread layout");
  constexpr uint kRowsPerThread = BM / 16u;
  const uint hidden = p.out_stride;
  const uint cols64 = hidden / 64u;
  const uint row_tiles = (p.rows + BM - 1u) / BM;
  uint2 tile;
  if constexpr (Swizzled) {
    const uint at = tid.y * 16u + tid.x;
    if (at >= cols64 * row_tiles) return;
    tile = plain8_swizzle_walk(at, cols64, row_tiles);
  } else {
    if (tid.x >= cols64 || tid.y >= row_tiles) return;
    tile = uint2(tid.x, tid.y);
  }
  const uint r0 = tile.y * BM, c0 = tile.x * 64u;
  const uint live_m = min(BM, p.rows - r0);
  const uint scale_stride = p.plane_input_size / 256u;
  const uint stream_width = 4u * hidden;

  for (uint i = local_tid; i < live_m; i += SGs * 32u) sa_tg[i] = sa[r0 + i];
  for (uint i = local_tid; i < 256u; i += SGs * 32u) {
    const uint s = i >> 6u;
    const uint lc = i & 63u;
    sb_tg[i] = meta[ulong(s * hidden + c0 + lc) * scale_stride];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  tensor<threadgroup int32_t, dextents<int, 2>, tensor_inline> tAcc(acc_tg, dextents<int, 2>{64, int(BM)},
                                                                    array<int, 2>{1, 64});
  const uint col_off = (local_tid & 7u) * 8u;
  const uint r_base = local_tid >> 3u;
  float4 mix_lo[kRowsPerThread];
  float4 mix_hi[kRowsPerThread];
#pragma unroll
  for (uint rr = 0u; rr < kRowsPerThread; ++rr) {
    mix_lo[rr] = float4(0.0f);
    mix_hi[rr] = float4(0.0f);
  }

  if (p.input_size == 256u) {
    auto mA = tensor(codes + ulong(r0) * 256u, dextents<int, 2>{256, int(live_m)}, array<int, 2>{1, 256});
    auto mB0 = tensor(w0, dextents<int, 2>{256, 64}, array<int, 2>{1, int(p.plane_input_size)});
    constexpr auto desc =
        matmul2d_descriptor(BM, 64, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<SGs>> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB0), int32_t>();

#pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
      const uint s_off = s * hidden + c0;
      auto mB = tensor(w0 + ulong(s_off) * p.plane_input_size, dextents<int, 2>{256, 64},
                       array<int, 2>{1, int(p.plane_input_size)});
      op.run(mA, mB, acc);
      acc.store(tAcc);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const float4 sb_lo = *reinterpret_cast<threadgroup const float4 *>(sb_tg + s * 64u + col_off);
      const float4 sb_hi = *reinterpret_cast<threadgroup const float4 *>(sb_tg + s * 64u + col_off + 4u);
#pragma unroll
      for (uint rr = 0u; rr < kRowsPerThread; ++rr) {
        const uint lr = r_base + rr * 16u;
        if (lr >= live_m) continue;
        const float sav = sa_tg[lr];
        threadgroup const int4 *ap = reinterpret_cast<threadgroup const int4 *>(acc_tg + lr * 64u + col_off);
        const float4 g_lo = float4(bfloat4(float4(ap[0]) * sav * sb_lo));
        const float4 g_hi = float4(bfloat4(float4(ap[1]) * sav * sb_hi));
        const uint4 nraw = *reinterpret_cast<device const uint4 *>(
            normalized + ulong(r0 + lr) * stream_width + s_off + col_off);
        const float4 n_lo = float4(as_type<bfloat4>(nraw.xy));
        const float4 n_hi = float4(as_type<bfloat4>(nraw.zw));
        mix_lo[rr] += float4(n_lo.x * splash_sigmoid(g_lo.x), n_lo.y * splash_sigmoid(g_lo.y),
                             n_lo.z * splash_sigmoid(g_lo.z), n_lo.w * splash_sigmoid(g_lo.w));
        mix_hi[rr] += float4(n_hi.x * splash_sigmoid(g_hi.x), n_hi.y * splash_sigmoid(g_hi.y),
                             n_hi.z * splash_sigmoid(g_hi.z), n_hi.w * splash_sigmoid(g_hi.w));
      }
      if (s < 3u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  } else {
    auto mA = tensor(codes + ulong(r0) * p.input_size, dextents<int, 2>{int(p.input_size), int(live_m)},
                     array<int, 2>{1, int(p.input_size)});
    auto mB0 = tensor(w0, dextents<int, 2>{int(p.input_size), 64}, array<int, 2>{1, int(p.plane_input_size)});
    constexpr auto desc = matmul2d_descriptor(BM, 64, dynamic_length_v<int>, false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<SGs>> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB0), int32_t>();

    for (uint s = 0u; s < 4u; ++s) {
      const uint s_off = s * hidden + c0;
      auto mB = tensor(w0 + ulong(s_off) * p.plane_input_size, dextents<int, 2>{int(p.input_size), 64},
                       array<int, 2>{1, int(p.plane_input_size)});
      op.run(mA, mB, acc);
      acc.store(tAcc);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const float4 sb_lo = *reinterpret_cast<threadgroup const float4 *>(sb_tg + s * 64u + col_off);
      const float4 sb_hi = *reinterpret_cast<threadgroup const float4 *>(sb_tg + s * 64u + col_off + 4u);
#pragma unroll
      for (uint rr = 0u; rr < kRowsPerThread; ++rr) {
        const uint lr = r_base + rr * 16u;
        if (lr >= live_m) continue;
        const float sav = sa_tg[lr];
        threadgroup const int4 *ap = reinterpret_cast<threadgroup const int4 *>(acc_tg + lr * 64u + col_off);
        const float4 g_lo = float4(bfloat4(float4(ap[0]) * sav * sb_lo));
        const float4 g_hi = float4(bfloat4(float4(ap[1]) * sav * sb_hi));
        const uint4 nraw = *reinterpret_cast<device const uint4 *>(
            normalized + ulong(r0 + lr) * stream_width + s_off + col_off);
        const float4 n_lo = float4(as_type<bfloat4>(nraw.xy));
        const float4 n_hi = float4(as_type<bfloat4>(nraw.zw));
        mix_lo[rr] += float4(n_lo.x * splash_sigmoid(g_lo.x), n_lo.y * splash_sigmoid(g_lo.y),
                             n_lo.z * splash_sigmoid(g_lo.z), n_lo.w * splash_sigmoid(g_lo.w));
        mix_hi[rr] += float4(n_hi.x * splash_sigmoid(g_hi.x), n_hi.y * splash_sigmoid(g_hi.y),
                             n_hi.z * splash_sigmoid(g_hi.z), n_hi.w * splash_sigmoid(g_hi.w));
      }
      if (s < 3u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

#pragma unroll
  for (uint rr = 0u; rr < kRowsPerThread; ++rr) {
    const uint lr = r_base + rr * 16u;
    if (lr >= live_m) continue;
    uint4 packed;
    packed.xy = as_type<uint2>(bfloat4(mix_lo[rr] * 0.25f));
    packed.zw = as_type<uint2>(bfloat4(mix_hi[rr] * 0.25f));
    *reinterpret_cast<device uint4 *>(output + ulong(r0 + lr) * hidden + c0 + col_off) = packed;
  }
}

#define PLAIN8_HMIX_ENTRY(BM, SGs, swiz)                                                                                \
  kernel void plain8_hmix_##BM##x64(                                                                                    \
      device int8_t *codes [[buffer(0)]], device const float *sa [[buffer(1)]], device int8_t *w0 [[buffer(2)]],        \
      device const float *meta [[buffer(3)]], device bfloat *output [[buffer(4)]],                                      \
      device const bfloat *normalized [[buffer(5)]], constant Plain8GemmParams &p [[buffer(6)]],                        \
      uint2 tid [[threadgroup_position_in_grid]], uint local_tid [[thread_index_in_threadgroup]]) {                     \
    threadgroup float sa_tg[BM];                                                                                        \
    threadgroup float sb_tg[256];                                                                                       \
    threadgroup int32_t acc_tg[BM * 64];                                                                                \
    plain8_hmix_impl<BM, SGs, swiz>(codes, sa, w0, meta, output, normalized, p, tid, local_tid, sa_tg, sb_tg, acc_tg);  \
  }
PLAIN8_HMIX_ENTRY(16, 4, false)
PLAIN8_HMIX_ENTRY(32, 4, true)
PLAIN8_HMIX_ENTRY(64, 4, true)
#undef PLAIN8_HMIX_ENTRY

// Fused hyper.up + hyper_connection_mix consuming INT8 norm_codes + per-stream norm_scales directly
// (eliminates 128 MB/sublayer BF16 normalized write in HyperConnection + halves DRAM read in plain8_hmix!).
template <uint BM, uint SGs, bool Swizzled>
inline void plain8_hmix_q8_impl(device int8_t *codes, device const float *sa, device int8_t *w0,
                                device const float *meta, device bfloat *output, device const int8_t *norm_codes,
                                device const float *norm_scales, constant Plain8GemmParams &p, uint2 tid,
                                uint local_tid, threadgroup float *sa_tg, threadgroup float *sb_tg,
                                threadgroup float *ns_tg, threadgroup int32_t *acc_tg) {
  static_assert(SGs == 4u && BM % 16u == 0u, "4-SG coalesced 8-col-per-thread layout");
  constexpr uint kRowsPerThread = BM / 16u;
  const uint hidden = p.out_stride;
  const uint cols64 = hidden / 64u;
  const uint row_tiles = (p.rows + BM - 1u) / BM;
  uint2 tile;
  if constexpr (Swizzled) {
    const uint at = tid.y * 16u + tid.x;
    if (at >= cols64 * row_tiles) return;
    tile = plain8_swizzle_walk(at, cols64, row_tiles);
  } else {
    if (tid.x >= cols64 || tid.y >= row_tiles) return;
    tile = uint2(tid.x, tid.y);
  }
  const uint r0 = tile.y * BM, c0 = tile.x * 64u;
  const uint live_m = min(BM, p.rows - r0);
  const uint scale_stride = p.plane_input_size / 256u;
  const uint stream_width = 4u * hidden;

  for (uint i = local_tid; i < live_m; i += SGs * 32u) sa_tg[i] = sa[r0 + i];
  for (uint i = local_tid; i < live_m * 4u; i += SGs * 32u) ns_tg[i] = norm_scales[ulong(r0) * 4u + i];
  for (uint i = local_tid; i < 256u; i += SGs * 32u) {
    const uint s = i >> 6u;
    const uint lc = i & 63u;
    sb_tg[i] = meta[ulong(s * hidden + c0 + lc) * scale_stride];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  tensor<threadgroup int32_t, dextents<int, 2>, tensor_inline> tAcc(acc_tg, dextents<int, 2>{64, int(BM)},
                                                                    array<int, 2>{1, 64});
  const uint col_off = (local_tid & 7u) * 8u;
  const uint r_base = local_tid >> 3u;
  float4 mix_lo[kRowsPerThread];
  float4 mix_hi[kRowsPerThread];
#pragma unroll
  for (uint rr = 0u; rr < kRowsPerThread; ++rr) {
    mix_lo[rr] = float4(0.0f);
    mix_hi[rr] = float4(0.0f);
  }

  auto run_streams = [&](thread auto &mA, thread auto &op) {
    auto mB0 = tensor(w0, dextents<int, 2>{int(p.input_size), 64}, array<int, 2>{1, int(p.plane_input_size)});
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB0), int32_t>();
#pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
      const uint s_off = s * hidden + c0;
      auto mB = tensor(w0 + ulong(s_off) * p.plane_input_size, dextents<int, 2>{int(p.input_size), 64},
                       array<int, 2>{1, int(p.plane_input_size)});
      op.run(mA, mB, acc);
      acc.store(tAcc);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const float4 sb_lo = *reinterpret_cast<threadgroup const float4 *>(sb_tg + s * 64u + col_off);
      const float4 sb_hi = *reinterpret_cast<threadgroup const float4 *>(sb_tg + s * 64u + col_off + 4u);
#pragma unroll
      for (uint rr = 0u; rr < kRowsPerThread; ++rr) {
        const uint lr = r_base + rr * 16u;
        if (lr >= live_m) continue;
        const float sav = sa_tg[lr];
        const float nsc = ns_tg[lr * 4u + s];
        threadgroup const int4 *ap = reinterpret_cast<threadgroup const int4 *>(acc_tg + lr * 64u + col_off);
        const float4 g_lo = float4(bfloat4(float4(ap[0]) * sav * sb_lo));
        const float4 g_hi = float4(bfloat4(float4(ap[1]) * sav * sb_hi));
        const uint2 craw = *reinterpret_cast<device const uint2 *>(
            norm_codes + ulong(r0 + lr) * stream_width + s_off + col_off);
        const char4 c_lo = as_type<char4>(craw.x);
        const char4 c_hi = as_type<char4>(craw.y);
        const float4 n_lo = float4(c_lo) * nsc;
        const float4 n_hi = float4(c_hi) * nsc;
        mix_lo[rr] += float4(n_lo.x * splash_sigmoid(g_lo.x), n_lo.y * splash_sigmoid(g_lo.y),
                             n_lo.z * splash_sigmoid(g_lo.z), n_lo.w * splash_sigmoid(g_lo.w));
        mix_hi[rr] += float4(n_hi.x * splash_sigmoid(g_hi.x), n_hi.y * splash_sigmoid(g_hi.y),
                             n_hi.z * splash_sigmoid(g_hi.z), n_hi.w * splash_sigmoid(g_hi.w));
      }
      if (s < 3u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  };

  if (p.input_size == 256u) {
    auto mA = tensor(codes + ulong(r0) * 256u, dextents<int, 2>{256, int(live_m)}, array<int, 2>{1, 256});
    constexpr auto desc = matmul2d_descriptor(BM, 64, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<SGs>> op;
    run_streams(mA, op);
  } else {
    auto mA = tensor(codes + ulong(r0) * p.input_size, dextents<int, 2>{int(p.input_size), int(live_m)},
                     array<int, 2>{1, int(p.input_size)});
    constexpr auto desc = matmul2d_descriptor(BM, 64, dynamic_length_v<int>, false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<SGs>> op;
    run_streams(mA, op);
  }

#pragma unroll
  for (uint rr = 0u; rr < kRowsPerThread; ++rr) {
    const uint lr = r_base + rr * 16u;
    if (lr >= live_m) continue;
    uint4 packed;
    packed.xy = as_type<uint2>(bfloat4(mix_lo[rr] * 0.25f));
    packed.zw = as_type<uint2>(bfloat4(mix_hi[rr] * 0.25f));
    *reinterpret_cast<device uint4 *>(output + ulong(r0 + lr) * hidden + c0 + col_off) = packed;
  }
}

#define PLAIN8_HMIX_Q8_ENTRY(BM, SGs, swiz)                                                                             \
  kernel void plain8_hmix_q8_##BM##x64(                                                                                 \
      device int8_t *codes [[buffer(0)]], device const float *sa [[buffer(1)]], device int8_t *w0 [[buffer(2)]],        \
      device const float *meta [[buffer(3)]], device bfloat *output [[buffer(4)]],                                      \
      device const int8_t *norm_codes [[buffer(5)]], device const float *norm_scales [[buffer(6)]],                     \
      constant Plain8GemmParams &p [[buffer(7)]], uint2 tid [[threadgroup_position_in_grid]],                           \
      uint local_tid [[thread_index_in_threadgroup]]) {                                                                 \
    threadgroup float sa_tg[BM];                                                                                        \
    threadgroup float sb_tg[256];                                                                                       \
    threadgroup float ns_tg[BM * 4];                                                                                    \
    threadgroup int32_t acc_tg[BM * 64];                                                                                \
    plain8_hmix_q8_impl<BM, SGs, swiz>(codes, sa, w0, meta, output, norm_codes, norm_scales, p, tid, local_tid, sa_tg,  \
                                       sb_tg, ns_tg, acc_tg);                                                           \
  }
PLAIN8_HMIX_Q8_ENTRY(16, 4, false)
PLAIN8_HMIX_Q8_ENTRY(32, 4, true)
PLAIN8_HMIX_Q8_ENTRY(64, 4, true)
#undef PLAIN8_HMIX_Q8_ENTRY

// ---- 8. MoE Routed & Shared Expert Kernels (Full-K NAX Gate/Up + 4-Group NAX Down) ----
kernel void plain8_moe_gather(device const uchar *in_buf [[buffer(0)]],
                              device const uint *grouped_routes [[buffer(1)]],
                              device const MoeTileDescriptor *tiles [[buffer(2)]],
                              device const uint *tile_count [[buffer(3)]],
                              device uchar *grouped_buf [[buffer(4)]],
                              constant Plain8MoeGatherParams &p [[buffer(5)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
  if (group.x >= *tile_count) return;
  const MoeTileDescriptor tile = tiles[group.x];
  device const int8_t *in_codes = reinterpret_cast<device const int8_t *>(in_buf);
  device const float *in_scales = reinterpret_cast<device const float *>(in_buf + ulong(p.rows) * p.input_size);
  device int8_t *out_codes = reinterpret_cast<device int8_t *>(grouped_buf);
  device float *out_scales = reinterpret_cast<device float *>(grouped_buf + ulong(p.routes) * p.input_size);
  const uint lane = tid & 31u, col = group.y * 512u + lane * 16u;
  for (uint row = tile.first_row + (tid >> 5u); row < tile.first_row + tile.rows; row += 8u) {
    const uint src = grouped_routes[row] / p.routes_per_row;
    if (col < p.input_size) {
      *reinterpret_cast<device uint4 *>(out_codes + ulong(row) * p.input_size + col) =
          *reinterpret_cast<device const uint4 *>(in_codes + ulong(src) * p.input_size + col);
    }
    if (group.y == 0u && lane == 0u) out_scales[row] = in_scales[src];
  }
}

struct Plain8MoeWeights {
  device int8_t *w0;
  device const float *meta;
};

inline Plain8MoeWeights plain8_moe_weights(uint expert, constant Plain8MoeParams &p, device const uint *slots,
                                           constant ulong *chunks, uint projection, device uchar *shared_w0,
                                           device uchar *shared_meta) {
  const uint slice = moe_shared_slice(expert, p.experts);
  const uint G = p.input_size / 32u;
  if (slice < p.shared_slices) {
    const ulong row_off = ulong(slice) * p.output_size;
    return {reinterpret_cast<device int8_t *>(shared_w0 + row_off * p.input_size),
            reinterpret_cast<device const float *>(shared_meta + row_off * (G / 8u) * 4u)};
  }
  const MoeExpertChunk c = moe_expert_chunk(chunks, p.floor_slots, p.chunk_slots, slots[expert], projection);
  const ulong row_off = ulong(c.local) * p.output_size;
  return {reinterpret_cast<device int8_t *>(c.w0 + row_off * p.input_size),
          reinterpret_cast<device const float *>(c.meta + row_off * (G / 8u) * 4u)};
}

template <uint SubBM, uint SGs>
inline void plain8_moe_gate_up_step(device int8_t *codes, device int8_t *gw0, device int8_t *uw0, uint first_row,
                                    uint live_rows, uint K, uint c0, threadgroup const float *gsb,
                                    threadgroup const float *usb, threadgroup const float *sa_tg,
                                    threadgroup bfloat *out_tg) {
  auto mA = tensor(codes + ulong(first_row) * K, dextents<int, 2>{int(K), int(live_rows)}, array<int, 2>{1, int(K)});
  auto mBg = tensor(gw0 + ulong(c0) * K, dextents<int, 2>{int(K), 64}, array<int, 2>{1, int(K)});
  auto mBu = tensor(uw0 + ulong(c0) * K, dextents<int, 2>{int(K), 64}, array<int, 2>{1, int(K)});
  constexpr auto desc = matmul2d_descriptor(SubBM, 64, dynamic_length_v<int>, false, true, false,
                                            matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<SGs>> op;
  auto acc = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mBg), int32_t>();
  op.run(mA, mBg, acc);
  for (ushort e = 0; e < acc.get_capacity(); ++e) {
    if (!acc.is_valid_element(e)) continue;
    const auto idx = acc.get_multidimensional_index(e);
    const uint lr = uint(idx[1]), lc = uint(idx[0]);
    if (lr < live_rows) out_tg[lr * 64u + lc] = bfloat(float(acc[e]) * sa_tg[lr] * gsb[lc]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  op.run(mA, mBu, acc);
  for (ushort e = 0; e < acc.get_capacity(); ++e) {
    if (!acc.is_valid_element(e)) continue;
    const auto idx = acc.get_multidimensional_index(e);
    const uint lr = uint(idx[1]), lc = uint(idx[0]);
    if (lr < live_rows) {
      const float gv = float(out_tg[lr * 64u + lc]);
      const float uv = float(bfloat(float(acc[e]) * sa_tg[lr] * usb[lc]));
      out_tg[lr * 64u + lc] = bfloat(splash_silu(gv) * uv);
    }
  }
}

// Fused zero-spill gate + up + SiLU -> coalesced uint4 bfloat expertIntermediate (BM in {16, 32, 64, 128}, 4 SGs).
// Reuses a single cooperative accumulator + TGEM gate staging + dynamic per-tile height sub-tiling!
template <uint BM, uint SGs>
inline void plain8_moe_gate_up_impl(device uchar *grouped_buf, device const MoeTileDescriptor *tiles,
                                    device const uint *tile_count, device uchar *gate_sw0, device uchar *gate_smeta,
                                    device uchar *up_sw0, device uchar *up_smeta, device bfloat *output,
                                    device const uint *slots, device const float *expert_scales,
                                    constant Plain8MoeParams &p, constant ulong *chunks, uint2 group, uint local_tid,
                                    threadgroup float *gsb, threadgroup float *usb, threadgroup float *sa_tg,
                                    threadgroup bfloat *out_tg) {
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const uint c0 = group.x * 64u;
  if (c0 >= p.output_size || tile.rows == 0u) return;

  device int8_t *codes = reinterpret_cast<device int8_t *>(grouped_buf);
  device const float *sa = reinterpret_cast<device const float *>(grouped_buf + ulong(p.routes) * p.input_size);
  const Plain8MoeWeights gw = plain8_moe_weights(tile.expert, p, slots, chunks, 0u, gate_sw0, gate_smeta);
  const Plain8MoeWeights uw = plain8_moe_weights(tile.expert, p, slots, chunks, 1u, up_sw0, up_smeta);
  const float g_exp = moe_expert_scale(expert_scales, tile.expert, p.experts, 0u);
  const float u_exp = moe_expert_scale(expert_scales, tile.expert, p.experts, 1u);
  const uint scale_stride = p.input_size / 256u;

  if (local_tid < 64u) {
    gsb[local_tid] = gw.meta[ulong(c0 + local_tid) * scale_stride] * g_exp;
    usb[local_tid] = uw.meta[ulong(c0 + local_tid) * scale_stride] * u_exp;
  }
  if (local_tid < tile.rows) sa_tg[local_tid] = sa[tile.first_row + local_tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if constexpr (BM == 128u) {
    if (tile.rows <= 32u)
      plain8_moe_gate_up_step<32u, SGs>(codes, gw.w0, uw.w0, tile.first_row, tile.rows, p.input_size, c0, gsb, usb,
                                        sa_tg, out_tg);
    else if (tile.rows <= 64u)
      plain8_moe_gate_up_step<64u, SGs>(codes, gw.w0, uw.w0, tile.first_row, tile.rows, p.input_size, c0, gsb, usb,
                                        sa_tg, out_tg);
    else
      plain8_moe_gate_up_step<128u, SGs>(codes, gw.w0, uw.w0, tile.first_row, tile.rows, p.input_size, c0, gsb, usb,
                                         sa_tg, out_tg);
  } else if constexpr (BM == 64u) {
    if (tile.rows <= 16u)
      plain8_moe_gate_up_step<16u, SGs>(codes, gw.w0, uw.w0, tile.first_row, tile.rows, p.input_size, c0, gsb, usb,
                                        sa_tg, out_tg);
    else if (tile.rows <= 32u)
      plain8_moe_gate_up_step<32u, SGs>(codes, gw.w0, uw.w0, tile.first_row, tile.rows, p.input_size, c0, gsb, usb,
                                        sa_tg, out_tg);
    else
      plain8_moe_gate_up_step<64u, SGs>(codes, gw.w0, uw.w0, tile.first_row, tile.rows, p.input_size, c0, gsb, usb,
                                        sa_tg, out_tg);
  } else if constexpr (BM == 32u) {
    if (tile.rows <= 8u)
      plain8_moe_gate_up_step<8u, SGs>(codes, gw.w0, uw.w0, tile.first_row, tile.rows, p.input_size, c0, gsb, usb, sa_tg,
                                       out_tg);
    else if (tile.rows <= 16u)
      plain8_moe_gate_up_step<16u, SGs>(codes, gw.w0, uw.w0, tile.first_row, tile.rows, p.input_size, c0, gsb, usb,
                                        sa_tg, out_tg);
    else
      plain8_moe_gate_up_step<32u, SGs>(codes, gw.w0, uw.w0, tile.first_row, tile.rows, p.input_size, c0, gsb, usb,
                                        sa_tg, out_tg);
  } else {
    if (tile.rows <= 8u)
      plain8_moe_gate_up_step<8u, SGs>(codes, gw.w0, uw.w0, tile.first_row, tile.rows, p.input_size, c0, gsb, usb, sa_tg,
                                       out_tg);
    else
      plain8_moe_gate_up_step<16u, SGs>(codes, gw.w0, uw.w0, tile.first_row, tile.rows, p.input_size, c0, gsb, usb,
                                        sa_tg, out_tg);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint total_vecs = tile.rows * 8u;
  for (uint v = local_tid; v < total_vecs; v += SGs * 32u) {
    const uint lr = v >> 3u, vc = (v & 7u) * 8u;
    *reinterpret_cast<device uint4 *>(output + ulong(tile.first_row + lr) * p.output_size + c0 + vc) =
        *reinterpret_cast<threadgroup const uint4 *>(out_tg + lr * 64u + vc);
  }
}

// 4-group MoE Down projection (compile-time K=128 when K==512, 4 SGs -> lossless post-SwiGLU precision!).
template <uint BM, uint SGs>
inline void plain8_moe_down_g4_impl(device uchar *inter_buf, device const MoeTileDescriptor *tiles,
                                    device const uint *tile_count, device uchar *down_sw0, device uchar *down_smeta,
                                    device bfloat *output, device const uint *slots, device const float *expert_scales,
                                    constant Plain8MoeParams &p, constant ulong *chunks, uint2 group, uint local_tid,
                                    threadgroup float *dsb, threadgroup float *sa_tg) {
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const uint c0 = group.x * 64u;
  if (c0 >= p.output_size || tile.rows == 0u) return;

  device int8_t *codes = reinterpret_cast<device int8_t *>(inter_buf);
  device const float *sa = reinterpret_cast<device const float *>(inter_buf + ulong(p.routes) * p.input_size);
  const Plain8MoeWeights dw = plain8_moe_weights(tile.expert, p, slots, chunks, 2u, down_sw0, down_smeta);
  const float d_exp = moe_expert_scale(expert_scales, tile.expert, p.experts, 2u);
  const uint scale_stride = p.input_size / 256u;
  const uint k_g = p.input_size / 4u;

  if (local_tid < 64u) dsb[local_tid] = dw.meta[ulong(c0 + local_tid) * scale_stride] * d_exp;
  const uint sa_cnt = tile.rows * 4u;
  for (uint i = local_tid; i < sa_cnt; i += SGs * 32u) sa_tg[i] = sa[ulong(tile.first_row) * 4u + i];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (k_g == 128u) {
    constexpr auto desc = matmul2d_descriptor(BM, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<SGs>> op;
    auto mA0 = tensor(codes + ulong(tile.first_row) * p.input_size, dextents<int, 2>{128, int(tile.rows)},
                      array<int, 2>{1, int(p.input_size)});
    auto mB0 = tensor(dw.w0 + ulong(c0) * p.input_size, dextents<int, 2>{128, 64},
                      array<int, 2>{1, int(p.input_size)});
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), int32_t>();
    auto sum = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), float>();
    for (ushort e = 0; e < sum.get_capacity(); ++e) sum[e] = 0.0f;
    _Pragma("unroll")
    for (uint g = 0u; g < 4u; ++g) {
      const uint k0 = g * 128u;
      auto mA = tensor(codes + ulong(tile.first_row) * p.input_size + k0, dextents<int, 2>{128, int(tile.rows)},
                       array<int, 2>{1, int(p.input_size)});
      auto mB = tensor(dw.w0 + ulong(c0) * p.input_size + k0, dextents<int, 2>{128, 64},
                       array<int, 2>{1, int(p.input_size)});
      op.run(mA, mB, acc);
      for (ushort e = 0; e < acc.get_capacity(); ++e) {
        if (!acc.is_valid_element(e)) continue;
        const auto idx = acc.get_multidimensional_index(e);
        const uint lr = uint(idx[1]);
        if (lr < tile.rows) sum[e] += float(acc[e]) * sa_tg[lr * 4u + g];
      }
    }
    for (ushort e = 0; e < sum.get_capacity(); ++e) {
      if (!sum.is_valid_element(e)) continue;
      const auto idx = sum.get_multidimensional_index(e);
      const uint lr = uint(idx[1]), lc = uint(idx[0]);
      if (lr < tile.rows) output[ulong(tile.first_row + lr) * p.output_size + c0 + lc] = bfloat(sum[e] * dsb[lc]);
    }
    return;
  }

  constexpr auto desc = matmul2d_descriptor(BM, 64, dynamic_length_v<int>, false, true, false,
                                            matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<SGs>> op;
  auto mA0 = tensor(codes + ulong(tile.first_row) * p.input_size, dextents<int, 2>{int(k_g), int(tile.rows)},
                    array<int, 2>{1, int(p.input_size)});
  auto mB0 = tensor(dw.w0 + ulong(c0) * p.input_size, dextents<int, 2>{int(k_g), 64},
                    array<int, 2>{1, int(p.input_size)});
  auto acc = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), int32_t>();
  auto sum = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), float>();
  for (ushort e = 0; e < sum.get_capacity(); ++e) sum[e] = 0.0f;
  for (uint g = 0u; g < 4u; ++g) {
    const uint k0 = g * k_g;
    auto mA = tensor(codes + ulong(tile.first_row) * p.input_size + k0, dextents<int, 2>{int(k_g), int(tile.rows)},
                     array<int, 2>{1, int(p.input_size)});
    auto mB = tensor(dw.w0 + ulong(c0) * p.input_size + k0, dextents<int, 2>{int(k_g), 64},
                     array<int, 2>{1, int(p.input_size)});
    op.run(mA, mB, acc);
    for (ushort e = 0; e < acc.get_capacity(); ++e) {
      if (!acc.is_valid_element(e)) continue;
      const auto idx = acc.get_multidimensional_index(e);
      const uint lr = uint(idx[1]);
      if (lr < tile.rows) sum[e] += float(acc[e]) * sa_tg[lr * 4u + g];
    }
  }
  for (ushort e = 0; e < sum.get_capacity(); ++e) {
    if (!sum.is_valid_element(e)) continue;
    const auto idx = sum.get_multidimensional_index(e);
    const uint lr = uint(idx[1]), lc = uint(idx[0]);
    if (lr < tile.rows) output[ulong(tile.first_row + lr) * p.output_size + c0 + lc] = bfloat(sum[e] * dsb[lc]);
  }
}

template <uint SubBM, uint SGs>
inline void plain8_moe_down_step(device int8_t *codes, device int8_t *dw0, uint first_row, uint live_rows, uint K,
                                 uint c0, threadgroup const float *dsb, threadgroup const float *sa_tg,
                                 threadgroup bfloat *out_tg) {
  auto mA = tensor(codes + ulong(first_row) * K, dextents<int, 2>{int(K), int(live_rows)}, array<int, 2>{1, int(K)});
  auto mB = tensor(dw0 + ulong(c0) * K, dextents<int, 2>{int(K), 64}, array<int, 2>{1, int(K)});
  constexpr auto desc = matmul2d_descriptor(SubBM, 64, dynamic_length_v<int>, false, true, false,
                                            matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<SGs>> op;
  auto acc = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
  op.run(mA, mB, acc);
  for (ushort e = 0; e < acc.get_capacity(); ++e) {
    if (!acc.is_valid_element(e)) continue;
    const auto idx = acc.get_multidimensional_index(e);
    const uint lr = uint(idx[1]), lc = uint(idx[0]);
    if (lr < live_rows) out_tg[lr * 64u + lc] = bfloat(float(acc[e]) * sa_tg[lr] * dsb[lc]);
  }
}

// Full-K MoE Down projection (coalesced uint4 store + dynamic per-tile height sub-tiling, BM in {16, 32, 64, 128}).
template <uint BM, uint SGs>
inline void plain8_moe_down_impl(device uchar *inter_buf, device const MoeTileDescriptor *tiles,
                                 device const uint *tile_count, device uchar *down_sw0, device uchar *down_smeta,
                                 device bfloat *output, device const uint *slots, device const float *expert_scales,
                                 constant Plain8MoeParams &p, constant ulong *chunks, uint2 group, uint local_tid,
                                 threadgroup float *dsb, threadgroup float *sa_tg, threadgroup bfloat *out_tg) {
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const uint c0 = group.x * 64u;
  if (c0 >= p.output_size || tile.rows == 0u) return;

  device int8_t *codes = reinterpret_cast<device int8_t *>(inter_buf);
  device const float *sa = reinterpret_cast<device const float *>(inter_buf + ulong(p.routes) * p.input_size);
  const Plain8MoeWeights dw = plain8_moe_weights(tile.expert, p, slots, chunks, 2u, down_sw0, down_smeta);
  const float d_exp = moe_expert_scale(expert_scales, tile.expert, p.experts, 2u);
  const uint scale_stride = p.input_size / 256u;

  if (local_tid < 64u) dsb[local_tid] = dw.meta[ulong(c0 + local_tid) * scale_stride] * d_exp;
  if (local_tid < tile.rows) sa_tg[local_tid] = sa[tile.first_row + local_tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if constexpr (BM == 128u) {
    if (tile.rows <= 32u)
      plain8_moe_down_step<32u, SGs>(codes, dw.w0, tile.first_row, tile.rows, p.input_size, c0, dsb, sa_tg, out_tg);
    else if (tile.rows <= 64u)
      plain8_moe_down_step<64u, SGs>(codes, dw.w0, tile.first_row, tile.rows, p.input_size, c0, dsb, sa_tg, out_tg);
    else
      plain8_moe_down_step<128u, SGs>(codes, dw.w0, tile.first_row, tile.rows, p.input_size, c0, dsb, sa_tg, out_tg);
  } else if constexpr (BM == 64u) {
    if (tile.rows <= 16u)
      plain8_moe_down_step<16u, SGs>(codes, dw.w0, tile.first_row, tile.rows, p.input_size, c0, dsb, sa_tg, out_tg);
    else if (tile.rows <= 32u)
      plain8_moe_down_step<32u, SGs>(codes, dw.w0, tile.first_row, tile.rows, p.input_size, c0, dsb, sa_tg, out_tg);
    else
      plain8_moe_down_step<64u, SGs>(codes, dw.w0, tile.first_row, tile.rows, p.input_size, c0, dsb, sa_tg, out_tg);
  } else if constexpr (BM == 32u) {
    if (tile.rows <= 8u)
      plain8_moe_down_step<8u, SGs>(codes, dw.w0, tile.first_row, tile.rows, p.input_size, c0, dsb, sa_tg, out_tg);
    else if (tile.rows <= 16u)
      plain8_moe_down_step<16u, SGs>(codes, dw.w0, tile.first_row, tile.rows, p.input_size, c0, dsb, sa_tg, out_tg);
    else
      plain8_moe_down_step<32u, SGs>(codes, dw.w0, tile.first_row, tile.rows, p.input_size, c0, dsb, sa_tg, out_tg);
  } else {
    if (tile.rows <= 8u)
      plain8_moe_down_step<8u, SGs>(codes, dw.w0, tile.first_row, tile.rows, p.input_size, c0, dsb, sa_tg, out_tg);
    else
      plain8_moe_down_step<16u, SGs>(codes, dw.w0, tile.first_row, tile.rows, p.input_size, c0, dsb, sa_tg, out_tg);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint total_vecs = tile.rows * 8u;
  for (uint v = local_tid; v < total_vecs; v += SGs * 32u) {
    const uint lr = v >> 3u, vc = (v & 7u) * 8u;
    *reinterpret_cast<device uint4 *>(output + ulong(tile.first_row + lr) * p.output_size + c0 + vc) =
        *reinterpret_cast<threadgroup const uint4 *>(out_tg + lr * 64u + vc);
  }
}

#define PLAIN8_MOE_ENTRIES(BM, SGs)                                                                                     \
  kernel void plain8_moe_gate_up_m##BM(                                                                                 \
      device uchar *grouped_buf [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],                     \
      device const uint *tile_count [[buffer(2)]], device uchar *gate_sw0 [[buffer(3)]],                                \
      device uchar *gate_smeta [[buffer(4)]], device uchar *up_sw0 [[buffer(5)]],                                       \
      device uchar *up_smeta [[buffer(6)]], device bfloat *output [[buffer(7)]],                                        \
      device const uint *slots [[buffer(8)]], device const float *expert_scales [[buffer(9)]],                          \
      constant Plain8MoeParams &p [[buffer(10)]], constant ulong *chunks [[buffer(11)]],                                \
      uint2 group [[threadgroup_position_in_grid]], uint local_tid [[thread_index_in_threadgroup]]) {                   \
    threadgroup float gsb[64];                                                                                          \
    threadgroup float usb[64];                                                                                          \
    threadgroup float sa_tg[BM];                                                                                        \
    threadgroup bfloat out_tg[BM * 64];                                                                                 \
    plain8_moe_gate_up_impl<BM, SGs>(grouped_buf, tiles, tile_count, gate_sw0, gate_smeta, up_sw0, up_smeta, output,    \
                                     slots, expert_scales, p, chunks, group, local_tid, gsb, usb, sa_tg, out_tg);       \
  }                                                                                                                     \
  kernel void plain8_moe_down_m##BM(                                                                                    \
      device uchar *inter_buf [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],                       \
      device const uint *tile_count [[buffer(2)]], device uchar *down_sw0 [[buffer(3)]],                                \
      device uchar *down_smeta [[buffer(4)]], device bfloat *output [[buffer(5)]],                                      \
      device const uint *slots [[buffer(6)]], device const float *expert_scales [[buffer(7)]],                          \
      constant Plain8MoeParams &p [[buffer(8)]], constant ulong *chunks [[buffer(9)]],                                  \
      uint2 group [[threadgroup_position_in_grid]], uint local_tid [[thread_index_in_threadgroup]]) {                   \
    threadgroup float dsb[64];                                                                                          \
    threadgroup float sa_tg[BM];                                                                                        \
    threadgroup bfloat out_tg[BM * 64];                                                                                 \
    plain8_moe_down_impl<BM, SGs>(inter_buf, tiles, tile_count, down_sw0, down_smeta, output, slots, expert_scales, p,  \
                                  chunks, group, local_tid, dsb, sa_tg, out_tg);                                        \
  }                                                                                                                     \
  kernel void plain8_moe_down_g4_m##BM(                                                                                 \
      device uchar *inter_buf [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],                       \
      device const uint *tile_count [[buffer(2)]], device uchar *down_sw0 [[buffer(3)]],                                \
      device uchar *down_smeta [[buffer(4)]], device bfloat *output [[buffer(5)]],                                      \
      device const uint *slots [[buffer(6)]], device const float *expert_scales [[buffer(7)]],                          \
      constant Plain8MoeParams &p [[buffer(8)]], constant ulong *chunks [[buffer(9)]],                                  \
      uint2 group [[threadgroup_position_in_grid]], uint local_tid [[thread_index_in_threadgroup]]) {                   \
    threadgroup float dsb[64];                                                                                          \
    threadgroup float sa_tg[BM * 4];                                                                                    \
    plain8_moe_down_g4_impl<BM, SGs>(inter_buf, tiles, tile_count, down_sw0, down_smeta, output, slots, expert_scales,  \
                                     p, chunks, group, local_tid, dsb, sa_tg);                                          \
  }
PLAIN8_MOE_ENTRIES(16, 4)
PLAIN8_MOE_ENTRIES(32, 4)
PLAIN8_MOE_ENTRIES(64, 4)
#undef PLAIN8_MOE_ENTRIES

// ---- 8b. Fused Zero-Spill M=128 Prefill MoE Kernels (single acc + 16 KiB TGEM + coalesced uint4 + sub-tiling!) ----
kernel void plain8_moe_gate_up_m128(device uchar *grouped_buf [[buffer(0)]],
                                    device const MoeTileDescriptor *tiles [[buffer(1)]],
                                    device const uint *tile_count [[buffer(2)]], device uchar *gate_sw0 [[buffer(3)]],
                                    device uchar *gate_smeta [[buffer(4)]], device uchar *up_sw0 [[buffer(5)]],
                                    device uchar *up_smeta [[buffer(6)]], device bfloat *output [[buffer(7)]],
                                    device const uint *slots [[buffer(8)]],
                                    device const float *expert_scales [[buffer(9)]],
                                    constant Plain8MoeParams &p [[buffer(10)]], constant ulong *chunks [[buffer(11)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint local_tid [[thread_index_in_threadgroup]]) {
  threadgroup float gsb[64];
  threadgroup float usb[64];
  threadgroup float sa_tg[128];
  threadgroup bfloat out_tg[128 * 64];
  plain8_moe_gate_up_impl<128, 4>(grouped_buf, tiles, tile_count, gate_sw0, gate_smeta, up_sw0, up_smeta, output, slots,
                                  expert_scales, p, chunks, group, local_tid, gsb, usb, sa_tg, out_tg);
}

kernel void plain8_moe_down_m128(device uchar *inter_buf [[buffer(0)]],
                                 device const MoeTileDescriptor *tiles [[buffer(1)]],
                                 device const uint *tile_count [[buffer(2)]], device uchar *down_sw0 [[buffer(3)]],
                                 device uchar *down_smeta [[buffer(4)]], device bfloat *output [[buffer(5)]],
                                 device const uint *slots [[buffer(6)]],
                                 device const float *expert_scales [[buffer(7)]],
                                 constant Plain8MoeParams &p [[buffer(8)]], constant ulong *chunks [[buffer(9)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint local_tid [[thread_index_in_threadgroup]]) {
  threadgroup float dsb[64];
  threadgroup float sa_tg[128];
  threadgroup bfloat out_tg[128 * 64];
  plain8_moe_down_impl<128, 4>(inter_buf, tiles, tile_count, down_sw0, down_smeta, output, slots, expert_scales, p,
                               chunks, group, local_tid, dsb, sa_tg, out_tg);
}

// ---- 8b2. Zero-Intermediate Fused BN=128 Gate+Up+G4-Quantize & Zero-Spill G4 Down (BM in {64, 128}, K_inter=512) ----
// Halves A reads in gate_up (grid.x = 4 instead of 8), eliminates 2.56 GiB BF16 expertIntermediate R+W + 40
// plain8_quantize_rows_k512_packed dispatches, AND upgrades post-SwiGLU quantization from 1-scale to 4-group (g4)!
template <uint SubBM>
inline void plain8_moe_gate_up_g4_step(device int8_t *codes, device int8_t *gw0, device int8_t *uw0, uint first_row,
                                       uint live_rows, uint K, uint c0, threadgroup const float *gsb,
                                       threadgroup const float *usb, threadgroup const float *sa_tg,
                                       threadgroup bfloat *out_tg) {
  auto mA = tensor(codes + ulong(first_row) * K, dextents<int, 2>{int(K), int(live_rows)}, array<int, 2>{1, int(K)});
  auto mBg = tensor(gw0 + ulong(c0) * K, dextents<int, 2>{int(K), 128}, array<int, 2>{1, int(K)});
  auto mBu = tensor(uw0 + ulong(c0) * K, dextents<int, 2>{int(K), 128}, array<int, 2>{1, int(K)});
  constexpr auto desc = matmul2d_descriptor(SubBM, 128, dynamic_length_v<int>, false, true, false,
                                            matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto acc = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mBg), int32_t>();
  op.run(mA, mBg, acc);
  for (ushort e = 0; e < acc.get_capacity(); ++e) {
    if (!acc.is_valid_element(e)) continue;
    const auto idx = acc.get_multidimensional_index(e);
    const uint lr = uint(idx[1]), lc = uint(idx[0]);
    if (lr < live_rows) out_tg[lr * 128u + lc] = bfloat(float(acc[e]) * sa_tg[lr] * gsb[lc]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  op.run(mA, mBu, acc);
  for (ushort e = 0; e < acc.get_capacity(); ++e) {
    if (!acc.is_valid_element(e)) continue;
    const auto idx = acc.get_multidimensional_index(e);
    const uint lr = uint(idx[1]), lc = uint(idx[0]);
    if (lr < live_rows) {
      const float gv = float(out_tg[lr * 128u + lc]);
      const float uv = float(bfloat(float(acc[e]) * sa_tg[lr] * usb[lc]));
      out_tg[lr * 128u + lc] = bfloat(splash_silu(gv) * uv);
    }
  }
}

template <uint BM>
inline void plain8_moe_gate_up_g4_impl(device uchar *grouped_buf, device const MoeTileDescriptor *tiles,
                                       device const uint *tile_count, device uchar *gate_sw0, device uchar *gate_smeta,
                                       device uchar *up_sw0, device uchar *up_smeta, device uchar *out_inter_buf,
                                       device const uint *slots, device const float *expert_scales,
                                       constant Plain8MoeParams &p, constant ulong *chunks, uint2 group,
                                       uint local_tid, uint lane, uint sg, threadgroup float *gsb,
                                       threadgroup float *usb, threadgroup float *sa_tg, threadgroup bfloat *out_tg) {
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const uint g_idx = group.x;
  const uint c0 = g_idx * 128u;
  if (c0 >= p.output_size || tile.rows == 0u) return;

  device int8_t *in_codes = reinterpret_cast<device int8_t *>(grouped_buf);
  device const float *in_sa = reinterpret_cast<device const float *>(grouped_buf + ulong(p.routes) * p.input_size);
  device int8_t *out_codes = reinterpret_cast<device int8_t *>(out_inter_buf);
  device float *out_scales = reinterpret_cast<device float *>(out_inter_buf + ulong(p.routes) * p.output_size);

  const Plain8MoeWeights gw = plain8_moe_weights(tile.expert, p, slots, chunks, 0u, gate_sw0, gate_smeta);
  const Plain8MoeWeights uw = plain8_moe_weights(tile.expert, p, slots, chunks, 1u, up_sw0, up_smeta);
  const float g_exp = moe_expert_scale(expert_scales, tile.expert, p.experts, 0u);
  const float u_exp = moe_expert_scale(expert_scales, tile.expert, p.experts, 1u);
  const uint scale_stride = p.input_size / 256u;

  gsb[local_tid] = gw.meta[ulong(c0 + local_tid) * scale_stride] * g_exp;
  usb[local_tid] = uw.meta[ulong(c0 + local_tid) * scale_stride] * u_exp;
  if (local_tid < tile.rows) sa_tg[local_tid] = in_sa[tile.first_row + local_tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr uint kMaxHalves = (BM == 128u) ? 2u : 1u;
  for (uint h = 0u; h < kMaxHalves; ++h) {
    const uint r_off = h * 64u;
    if (r_off >= tile.rows) break;
    const uint live_m = min(64u, tile.rows - r_off);
    if (live_m <= 16u)
      plain8_moe_gate_up_g4_step<16u>(in_codes, gw.w0, uw.w0, tile.first_row + r_off, live_m, p.input_size, c0, gsb,
                                      usb, sa_tg + r_off, out_tg);
    else if (live_m <= 32u)
      plain8_moe_gate_up_g4_step<32u>(in_codes, gw.w0, uw.w0, tile.first_row + r_off, live_m, p.input_size, c0, gsb,
                                      usb, sa_tg + r_off, out_tg);
    else
      plain8_moe_gate_up_g4_step<64u>(in_codes, gw.w0, uw.w0, tile.first_row + r_off, live_m, p.input_size, c0, gsb,
                                      usb, sa_tg + r_off, out_tg);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 1 warp (32 lanes * bfloat4 = 128 cols) quantizes 1 full g4 group per row with zero cross-SG barrier!
    for (uint lr = sg; lr < live_m; lr += 4u) {
      const float4 xf = float4(*reinterpret_cast<threadgroup const bfloat4 *>(out_tg + lr * 128u + lane * 4u));
      uint fin = (isfinite(xf.x) && isfinite(xf.y) && isfinite(xf.z) && isfinite(xf.w)) ? 1u : 0u;
      float rmax = max(max(fabs(xf.x), fabs(xf.y)), max(fabs(xf.z), fabs(xf.w)));
      rmax = simd_max(rmax);
      fin = simd_and(fin);
      const float sc = fin ? (rmax / 127.0f) : NAN;
      const float inv = (fin && rmax > 0.0f) ? (127.0f / rmax) : 0.0f;
      const ulong dst_row = ulong(tile.first_row + r_off + lr);
      if (lane == 0u) out_scales[dst_row * 4u + g_idx] = sc;
      const float4 q = clamp(rint(xf * inv), float4(-127.0f), float4(127.0f));
      *reinterpret_cast<device char4 *>(out_codes + dst_row * p.output_size + c0 + lane * 4u) =
          char4(int(q.x), int(q.y), int(q.z), int(q.w));
    }
    if (h + 1u < kMaxHalves && tile.rows > 64u) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Zero-spill coalesced uint4 4-group MoE Down step (compile-time K=128 per group, 16 KiB acc_tg, 4 SGs).
template <uint SubBM>
inline void plain8_moe_down_g4_fast_step(device int8_t *codes, device int8_t *dw0, device bfloat *output,
                                         uint first_row, uint live_m, uint K, uint N, uint c0, uint local_tid,
                                         threadgroup const float *dsb, threadgroup const float *sa_tg,
                                         threadgroup int32_t *acc_tg) {
  static_assert(SubBM % 16u == 0u, "16 rows per thread-stripe");
  constexpr uint kRowsPerThread = SubBM / 16u;
  constexpr auto desc = matmul2d_descriptor(SubBM, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  tensor<threadgroup int32_t, dextents<int, 2>, tensor_inline> tAcc(acc_tg, dextents<int, 2>{64, int(SubBM)},
                                                                    array<int, 2>{1, 64});
  auto mA0 = tensor(codes + ulong(first_row) * K, dextents<int, 2>{128, int(live_m)}, array<int, 2>{1, int(K)});
  auto mB0 = tensor(dw0 + ulong(c0) * K, dextents<int, 2>{128, 64}, array<int, 2>{1, int(K)});
  auto acc = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), int32_t>();

  const uint col_off = (local_tid & 7u) * 8u;
  const uint r_base = local_tid >> 3u;
  float4 sum_lo[kRowsPerThread], sum_hi[kRowsPerThread];
#pragma unroll
  for (uint rr = 0u; rr < kRowsPerThread; ++rr) {
    sum_lo[rr] = float4(0.0f);
    sum_hi[rr] = float4(0.0f);
  }
#pragma unroll
  for (uint g = 0u; g < 4u; ++g) {
    const uint k0 = g * 128u;
    auto mA = tensor(codes + ulong(first_row) * K + k0, dextents<int, 2>{128, int(live_m)}, array<int, 2>{1, int(K)});
    auto mB = tensor(dw0 + ulong(c0) * K + k0, dextents<int, 2>{128, 64}, array<int, 2>{1, int(K)});
    op.run(mA, mB, acc);
    acc.store(tAcc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint rr = 0u; rr < kRowsPerThread; ++rr) {
      const uint lr = r_base + rr * 16u;
      if (lr < live_m) {
        const float sav = sa_tg[lr * 4u + g];
        threadgroup const int4 *ap = reinterpret_cast<threadgroup const int4 *>(acc_tg + lr * 64u + col_off);
        sum_lo[rr] += float4(ap[0]) * sav;
        sum_hi[rr] += float4(ap[1]) * sav;
      }
    }
    if (g < 3u) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float4 sb_lo = *reinterpret_cast<threadgroup const float4 *>(dsb + col_off);
  const float4 sb_hi = *reinterpret_cast<threadgroup const float4 *>(dsb + col_off + 4u);
#pragma unroll
  for (uint rr = 0u; rr < kRowsPerThread; ++rr) {
    const uint lr = r_base + rr * 16u;
    if (lr >= live_m) continue;
    uint4 packed;
    packed.xy = as_type<uint2>(bfloat4(sum_lo[rr] * sb_lo));
    packed.zw = as_type<uint2>(bfloat4(sum_hi[rr] * sb_hi));
    *reinterpret_cast<device uint4 *>(output + ulong(first_row + lr) * N + c0 + col_off) = packed;
  }
}

template <uint BM>
inline void plain8_moe_down_g4_fast_impl(device uchar *inter_buf, device const MoeTileDescriptor *tiles,
                                         device const uint *tile_count, device uchar *down_sw0,
                                         device uchar *down_smeta, device bfloat *output, device const uint *slots,
                                         device const float *expert_scales, constant Plain8MoeParams &p,
                                         constant ulong *chunks, uint2 group, uint local_tid, threadgroup float *dsb,
                                         threadgroup float *sa_tg, threadgroup int32_t *acc_tg) {
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const uint c0 = group.x * 64u;
  if (c0 >= p.output_size || tile.rows == 0u) return;

  device int8_t *codes = reinterpret_cast<device int8_t *>(inter_buf);
  device const float *sa = reinterpret_cast<device const float *>(inter_buf + ulong(p.routes) * p.input_size);
  const Plain8MoeWeights dw = plain8_moe_weights(tile.expert, p, slots, chunks, 2u, down_sw0, down_smeta);
  const float d_exp = moe_expert_scale(expert_scales, tile.expert, p.experts, 2u);
  const uint scale_stride = p.input_size / 256u;

  if (local_tid < 64u) dsb[local_tid] = dw.meta[ulong(c0 + local_tid) * scale_stride] * d_exp;
  const uint sa_cnt = tile.rows * 4u;
  for (uint i = local_tid; i < sa_cnt; i += 128u) sa_tg[i] = sa[ulong(tile.first_row) * 4u + i];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr uint kMaxHalves = (BM == 128u) ? 2u : 1u;
  for (uint h = 0u; h < kMaxHalves; ++h) {
    const uint r_off = h * 64u;
    if (r_off >= tile.rows) break;
    const uint live_m = min(64u, tile.rows - r_off);
    if (live_m <= 16u)
      plain8_moe_down_g4_fast_step<16u>(codes, dw.w0, output, tile.first_row + r_off, live_m, p.input_size,
                                        p.output_size, c0, local_tid, dsb, sa_tg + r_off * 4u, acc_tg);
    else if (live_m <= 32u)
      plain8_moe_down_g4_fast_step<32u>(codes, dw.w0, output, tile.first_row + r_off, live_m, p.input_size,
                                        p.output_size, c0, local_tid, dsb, sa_tg + r_off * 4u, acc_tg);
    else
      plain8_moe_down_g4_fast_step<64u>(codes, dw.w0, output, tile.first_row + r_off, live_m, p.input_size,
                                        p.output_size, c0, local_tid, dsb, sa_tg + r_off * 4u, acc_tg);
    if (h + 1u < kMaxHalves && tile.rows > 64u) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

#define PLAIN8_MOE_G4_FAST_ENTRIES(BM)                                                                                  \
  kernel void plain8_moe_gate_up_g4_m##BM(                                                                              \
      device uchar *grouped_buf [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],                     \
      device const uint *tile_count [[buffer(2)]], device uchar *gate_sw0 [[buffer(3)]],                                \
      device uchar *gate_smeta [[buffer(4)]], device uchar *up_sw0 [[buffer(5)]],                                       \
      device uchar *up_smeta [[buffer(6)]], device uchar *out_inter_buf [[buffer(7)]],                                  \
      device const uint *slots [[buffer(8)]], device const float *expert_scales [[buffer(9)]],                          \
      constant Plain8MoeParams &p [[buffer(10)]], constant ulong *chunks [[buffer(11)]],                                \
      uint2 group [[threadgroup_position_in_grid]], uint local_tid [[thread_index_in_threadgroup]],                     \
      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {                            \
    threadgroup float gsb[128];                                                                                         \
    threadgroup float usb[128];                                                                                         \
    threadgroup float sa_tg[BM];                                                                                        \
    threadgroup bfloat out_tg[64 * 128];                                                                                \
    plain8_moe_gate_up_g4_impl<BM>(grouped_buf, tiles, tile_count, gate_sw0, gate_smeta, up_sw0, up_smeta,              \
                                   out_inter_buf, slots, expert_scales, p, chunks, group, local_tid, lane, sg, gsb,     \
                                   usb, sa_tg, out_tg);                                                                 \
  }                                                                                                                     \
  kernel void plain8_moe_down_g4_fast_m##BM(                                                                            \
      device uchar *inter_buf [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],                       \
      device const uint *tile_count [[buffer(2)]], device uchar *down_sw0 [[buffer(3)]],                                \
      device uchar *down_smeta [[buffer(4)]], device bfloat *output [[buffer(5)]],                                      \
      device const uint *slots [[buffer(6)]], device const float *expert_scales [[buffer(7)]],                          \
      constant Plain8MoeParams &p [[buffer(8)]], constant ulong *chunks [[buffer(9)]],                                  \
      uint2 group [[threadgroup_position_in_grid]], uint local_tid [[thread_index_in_threadgroup]]) {                   \
    threadgroup float dsb[64];                                                                                          \
    threadgroup float sa_tg[BM * 4];                                                                                    \
    threadgroup int32_t acc_tg[64 * 64];                                                                                \
    plain8_moe_down_g4_fast_impl<BM>(inter_buf, tiles, tile_count, down_sw0, down_smeta, output, slots, expert_scales,  \
                                     p, chunks, group, local_tid, dsb, sa_tg, acc_tg);                                  \
  }
PLAIN8_MOE_G4_FAST_ENTRIES(64)
PLAIN8_MOE_G4_FAST_ENTRIES(128)
#undef PLAIN8_MOE_G4_FAST_ENTRIES

// ---- 8c. B1/DFlash2 Solo & Narrow Decode (rows <= 16) Per-Simdgroup K-Split NAX (8x32 / 16x32 execution_simdgroup) ----
// Each simdgroup independently runs hardware Apple10 NAX matmul2d(BM, 32, K_slice) on its own K slice (or stream/group),
// reducing across simdgroups in 4-8 KiB TGEM (2-half reduction when BM == 16) with ZERO DRAM partials / ZERO split_reduce!

template <uint BM, GgufEpilogue Ep>
inline void plain8_gemm_sg_impl(device int8_t *codes, device const float *sa, device int8_t *w0,
                                device const float *meta, device bfloat *output, device const bfloat *aux,
                                constant Plain8GemmParams &p, uint tid_x, uint local_tid, ushort sg,
                                threadgroup int *tg_parts, threadgroup float *sb_tg, threadgroup float *sa_tg) {
  const uint c0 = tid_x * 32u;
  if (c0 >= p.columns) return;
  const uint live_m = p.rows;
  const uint K = p.input_size;
  const uint pK = p.plane_input_size;
  const uint k_slice = K / 8u;
  const uint k0 = uint(sg) * k_slice;
  const uint scale_stride = pK / 256u;

  if (local_tid < 32u) sb_tg[local_tid] = meta[ulong(c0 + local_tid) * scale_stride];
  if (local_tid < live_m) sa_tg[local_tid] = sa[local_tid];

  threadgroup int *my_part = tg_parts + uint(sg) * 256u;
  auto emit_halves = [&](thread auto &acc) {
    for (uint r0 = 0u; r0 < BM; r0 += 8u) {
      if (r0 >= live_m) break;
      if (r0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
      for (ushort e = 0; e < acc.get_capacity(); ++e) {
        if (!acc.is_valid_element(e)) continue;
        const auto idx = acc.get_multidimensional_index(e);
        const uint lr = uint(idx[1]), lc = uint(idx[0]);
        if (lr >= r0 && lr < r0 + 8u && lr < live_m) my_part[(lr - r0) * 32u + lc] = acc[e];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint lr = r0 + (local_tid >> 5u);
      const uint lc = local_tid & 31u;
      if (lr < live_m) {
        int sum = 0;
#pragma unroll
        for (uint s = 0u; s < 8u; ++s) sum += tg_parts[s * 256u + local_tid];
        const ulong o = ulong(lr) * p.out_stride + p.out_offset + c0 + lc;
        output[o] = plain8_apply_epilogue<Ep>(float(sum) * sa_tg[lr] * sb_tg[lc], aux, o, p.extra);
      }
    }
  };
  if (k_slice == 256u) {
    auto mA = tensor(codes + k0, dextents<int, 2>{256, int(live_m)}, array<int, 2>{1, int(K)});
    auto mB = tensor(w0 + ulong(c0) * pK + k0, dextents<int, 2>{256, 32}, array<int, 2>{1, int(pK)});
    constexpr auto desc = matmul2d_descriptor(BM, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    op.run(mA, mB, acc);
    emit_halves(acc);
  } else {
    auto mA = tensor(codes + k0, dextents<int, 2>{int(k_slice), int(live_m)}, array<int, 2>{1, int(K)});
    auto mB = tensor(w0 + ulong(c0) * pK + k0, dextents<int, 2>{int(k_slice), 32}, array<int, 2>{1, int(pK)});
    constexpr auto desc = matmul2d_descriptor(BM, 32, dynamic_length_v<int>, false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    op.run(mA, mB, acc);
    emit_halves(acc);
  }
}

#define PLAIN8_SG_ENTRY(BM, ep, Ep)                                                                                     \
  kernel void plain8_gemm_sg_m##BM##_##ep(                                                                              \
      device int8_t *codes [[buffer(0)]], device const float *sa [[buffer(1)]], device int8_t *w0 [[buffer(2)]],        \
      device const float *meta [[buffer(3)]], device bfloat *output [[buffer(4)]],                                      \
      device const bfloat *aux [[buffer(5)]], constant Plain8GemmParams &p [[buffer(6)]],                               \
      uint tid_x [[threadgroup_position_in_grid]], uint local_tid [[thread_index_in_threadgroup]],                      \
      ushort sg [[simdgroup_index_in_threadgroup]]) {                                                                   \
    threadgroup int tg_parts[8 * 256];                                                                                  \
    threadgroup float sb_tg[32];                                                                                        \
    threadgroup float sa_tg[BM];                                                                                        \
    plain8_gemm_sg_impl<BM, Ep>(codes, sa, w0, meta, output, aux, p, tid_x, local_tid, sg, tg_parts, sb_tg, sa_tg);     \
  }
PLAIN8_SG_ENTRY(8, a, EpNone)
PLAIN8_SG_ENTRY(8, r, EpResidual)
PLAIN8_SG_ENTRY(8, g, EpUpWithGate)
PLAIN8_SG_ENTRY(8, l, EpHyperLow)
PLAIN8_SG_ENTRY(16, a, EpNone)
PLAIN8_SG_ENTRY(16, r, EpResidual)
PLAIN8_SG_ENTRY(16, g, EpUpWithGate)
PLAIN8_SG_ENTRY(16, l, EpHyperLow)
#undef PLAIN8_SG_ENTRY

// 4-Quarter s4 Per-Simdgroup K-Split NAX (8 SGs = 2 SGs per quarter, ZERO 4-quarter loop, ZERO split_reduce!).
template <uint BM, GgufEpilogue Ep>
inline void plain8_gemm_s4_sg_impl(device int8_t *codes, device const float *sa, device int8_t *w0,
                                   device const float *meta, device bfloat *output, device const bfloat *aux,
                                   constant Plain8GemmParams &p, uint tid_x, uint local_tid, ushort sg,
                                   threadgroup int *tg_parts, threadgroup float *sb_tg, threadgroup float *sa_tg) {
  const uint c0 = tid_x * 32u;
  if (c0 >= p.columns) return;
  const uint live_m = p.rows;
  const uint K = p.input_size;
  const uint pK = p.plane_input_size;
  const uint k_slice = K / 8u;
  const uint k0 = uint(sg) * k_slice;
  const uint scale_stride = pK / 256u;

  if (local_tid < 32u) sb_tg[local_tid] = meta[ulong(c0 + local_tid) * scale_stride];
  if (local_tid < live_m * 4u) sa_tg[local_tid] = sa[local_tid];

  threadgroup int *my_part = tg_parts + uint(sg) * 256u;
  auto emit_halves = [&](thread auto &acc) {
    for (uint r0 = 0u; r0 < BM; r0 += 8u) {
      if (r0 >= live_m) break;
      if (r0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
      for (ushort e = 0; e < acc.get_capacity(); ++e) {
        if (!acc.is_valid_element(e)) continue;
        const auto idx = acc.get_multidimensional_index(e);
        const uint lr = uint(idx[1]), lc = uint(idx[0]);
        if (lr >= r0 && lr < r0 + 8u && lr < live_m) my_part[(lr - r0) * 32u + lc] = acc[e];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint lr = r0 + (local_tid >> 5u);
      const uint lc = local_tid & 31u;
      if (lr < live_m) {
        float total = 0.0f;
#pragma unroll
        for (uint q = 0u; q < 4u; ++q) {
          const int qsum = tg_parts[(q * 2u) * 256u + local_tid] + tg_parts[(q * 2u + 1u) * 256u + local_tid];
          total += float(qsum) * sa_tg[lr * 4u + q];
        }
        const ulong o = ulong(lr) * p.out_stride + p.out_offset + c0 + lc;
        output[o] = plain8_apply_epilogue<Ep>(total * sb_tg[lc], aux, o, p.extra);
      }
    }
  };
  if (k_slice == 512u) {
    auto mA = tensor(codes + k0, dextents<int, 2>{512, int(live_m)}, array<int, 2>{1, int(K)});
    auto mB = tensor(w0 + ulong(c0) * pK + k0, dextents<int, 2>{512, 32}, array<int, 2>{1, int(pK)});
    constexpr auto desc = matmul2d_descriptor(BM, 32, 512, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    op.run(mA, mB, acc);
    emit_halves(acc);
  } else if (k_slice == 256u) {
    auto mA = tensor(codes + k0, dextents<int, 2>{256, int(live_m)}, array<int, 2>{1, int(K)});
    auto mB = tensor(w0 + ulong(c0) * pK + k0, dextents<int, 2>{256, 32}, array<int, 2>{1, int(pK)});
    constexpr auto desc = matmul2d_descriptor(BM, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    op.run(mA, mB, acc);
    emit_halves(acc);
  } else {
    auto mA = tensor(codes + k0, dextents<int, 2>{int(k_slice), int(live_m)}, array<int, 2>{1, int(K)});
    auto mB = tensor(w0 + ulong(c0) * pK + k0, dextents<int, 2>{int(k_slice), 32}, array<int, 2>{1, int(pK)});
    constexpr auto desc = matmul2d_descriptor(BM, 32, dynamic_length_v<int>, false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    op.run(mA, mB, acc);
    emit_halves(acc);
  }
}

#define PLAIN8_S4_SG_ENTRY(BM, ep, Ep)                                                                                  \
  kernel void plain8_gemm_s4_sg_m##BM##_##ep(                                                                           \
      device int8_t *codes [[buffer(0)]], device const float *sa [[buffer(1)]], device int8_t *w0 [[buffer(2)]],        \
      device const float *meta [[buffer(3)]], device bfloat *output [[buffer(4)]],                                      \
      device const bfloat *aux [[buffer(5)]], constant Plain8GemmParams &p [[buffer(6)]],                               \
      uint tid_x [[threadgroup_position_in_grid]], uint local_tid [[thread_index_in_threadgroup]],                      \
      ushort sg [[simdgroup_index_in_threadgroup]]) {                                                                   \
    threadgroup int tg_parts[8 * 256];                                                                                  \
    threadgroup float sb_tg[32];                                                                                        \
    threadgroup float sa_tg[BM * 4];                                                                                    \
    plain8_gemm_s4_sg_impl<BM, Ep>(codes, sa, w0, meta, output, aux, p, tid_x, local_tid, sg, tg_parts, sb_tg, sa_tg);  \
  }
PLAIN8_S4_SG_ENTRY(8, a, EpNone)
PLAIN8_S4_SG_ENTRY(8, r, EpResidual)
PLAIN8_S4_SG_ENTRY(8, g, EpUpWithGate)
PLAIN8_S4_SG_ENTRY(8, l, EpHyperLow)
PLAIN8_S4_SG_ENTRY(16, a, EpNone)
PLAIN8_S4_SG_ENTRY(16, r, EpResidual)
PLAIN8_S4_SG_ENTRY(16, g, EpUpWithGate)
PLAIN8_S4_SG_ENTRY(16, l, EpHyperLow)
#undef PLAIN8_S4_SG_ENTRY

// Narrow-N K-Split Per-SG NAX for hyper.down (N=256/K=8192): Grid {columns/32, 1, splits=8}, Threads {128, 1, 1} (4 SGs).
// Each split = 1024 elements wholly inside one quarter q; 4 SGs each take 256 elements in parallel!
template <uint BM>
inline void plain8_gemm_sg_split_impl(device int8_t *codes, device const float *sa, device int8_t *w0,
                                      device const float *meta, device float *partials, constant Plain8GemmParams &p,
                                      uint3 tid, uint local_tid, ushort sg, threadgroup int *tg_parts,
                                      threadgroup float *sb_tg, threadgroup float *sa_tg) {
  const uint c0 = tid.x * 32u;
  if (c0 >= p.columns || tid.z >= p.splits) return;
  const uint live_m = p.rows;
  const uint K = p.input_size;
  const uint pK = p.plane_input_size;
  const uint k_per = K / p.splits;
  const uint k_slice = k_per / 4u;
  const uint k_split0 = tid.z * k_per;
  const uint k0 = k_split0 + uint(sg) * k_slice;
  const uint scale_stride = pK / 256u;
  const bool use_s4 = (K >= 4096u && (K % 1024u) == 0u);
  const uint q = use_s4 ? (k_split0 / (K / 4u)) : 0u;

  if (local_tid < 32u) sb_tg[local_tid] = meta[ulong(c0 + local_tid) * scale_stride];
  if (local_tid < live_m) sa_tg[local_tid] = use_s4 ? sa[ulong(local_tid) * 4u + q] : sa[local_tid];

  threadgroup int *my_part = tg_parts + uint(sg) * 256u;
  const ulong split_base = ulong(tid.z) * ulong(live_m) * p.out_stride;
  auto emit_halves = [&](thread auto &acc) {
    for (uint r0 = 0u; r0 < BM; r0 += 8u) {
      if (r0 >= live_m) break;
      if (r0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
      for (ushort e = 0; e < acc.get_capacity(); ++e) {
        if (!acc.is_valid_element(e)) continue;
        const auto idx = acc.get_multidimensional_index(e);
        const uint lr = uint(idx[1]), lc = uint(idx[0]);
        if (lr >= r0 && lr < r0 + 8u && lr < live_m) my_part[(lr - r0) * 32u + lc] = acc[e];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint sub_m = min(live_m - r0, 8u);
      for (uint idx = local_tid; idx < sub_m * 32u; idx += 128u) {
        const uint lr = r0 + (idx >> 5u), lc = idx & 31u;
        const int sum = tg_parts[0 * 256u + idx] + tg_parts[1 * 256u + idx] + tg_parts[2 * 256u + idx] +
                        tg_parts[3 * 256u + idx];
        partials[split_base + ulong(lr) * p.out_stride + p.out_offset + c0 + lc] = float(sum) * sa_tg[lr] * sb_tg[lc];
      }
    }
  };
  if (k_slice == 256u) {
    auto mA = tensor(codes + k0, dextents<int, 2>{256, int(live_m)}, array<int, 2>{1, int(K)});
    auto mB = tensor(w0 + ulong(c0) * pK + k0, dextents<int, 2>{256, 32}, array<int, 2>{1, int(pK)});
    constexpr auto desc = matmul2d_descriptor(BM, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    op.run(mA, mB, acc);
    emit_halves(acc);
  } else {
    auto mA = tensor(codes + k0, dextents<int, 2>{int(k_slice), int(live_m)}, array<int, 2>{1, int(K)});
    auto mB = tensor(w0 + ulong(c0) * pK + k0, dextents<int, 2>{int(k_slice), 32}, array<int, 2>{1, int(pK)});
    constexpr auto desc = matmul2d_descriptor(BM, 32, dynamic_length_v<int>, false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    op.run(mA, mB, acc);
    emit_halves(acc);
  }
}

kernel void plain8_gemm_sg_m8_split(device int8_t *codes [[buffer(0)]], device const float *sa [[buffer(1)]],
                                    device int8_t *w0 [[buffer(2)]], device const float *meta [[buffer(3)]],
                                    device float *partials [[buffer(4)]], constant Plain8GemmParams &p [[buffer(5)]],
                                    uint3 tid [[threadgroup_position_in_grid]],
                                    uint local_tid [[thread_index_in_threadgroup]],
                                    ushort sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup int tg_parts[4 * 256];
  threadgroup float sb_tg[32];
  threadgroup float sa_tg[8];
  plain8_gemm_sg_split_impl<8>(codes, sa, w0, meta, partials, p, tid, local_tid, sg, tg_parts, sb_tg, sa_tg);
}

kernel void plain8_gemm_sg_m16_split(device int8_t *codes [[buffer(0)]], device const float *sa [[buffer(1)]],
                                     device int8_t *w0 [[buffer(2)]], device const float *meta [[buffer(3)]],
                                     device float *partials [[buffer(4)]], constant Plain8GemmParams &p [[buffer(5)]],
                                     uint3 tid [[threadgroup_position_in_grid]],
                                     uint local_tid [[thread_index_in_threadgroup]],
                                     ushort sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup int tg_parts[4 * 256];
  threadgroup float sb_tg[32];
  threadgroup float sa_tg[16];
  plain8_gemm_sg_split_impl<16>(codes, sa, w0, meta, partials, p, tid, local_tid, sg, tg_parts, sb_tg, sa_tg);
}

// B1/DFlash2 Fused hyper.up + hyper_connection_mix Per-Stream Parallel NAX (rows <= 16, K == 256):
// Grid {hidden/32, 1, 1} = 64 TGs, 4 SGs (128 threads): SG s computes stream s in parallel -> ZERO stream loop!
template <uint BM>
inline void plain8_hmix_sg_impl(device int8_t *codes, device const float *sa, device int8_t *w0,
                                device const float *meta, device bfloat *output, device const bfloat *normalized,
                                constant Plain8GemmParams &p, uint tid_x, uint local_tid, ushort sg,
                                threadgroup float *tg_parts, threadgroup float *sb_tg, threadgroup float *sa_tg) {
  const uint hidden = p.out_stride;
  const uint c0 = tid_x * 32u;
  if (c0 >= hidden) return;
  const uint live_m = p.rows;
  const uint pK = p.plane_input_size;
  const uint scale_stride = pK / 256u;
  const uint stream_width = 4u * hidden;

  const uint s_init = local_tid >> 5u, lc_init = local_tid & 31u;
  sb_tg[local_tid] = meta[ulong(s_init * hidden + c0 + lc_init) * scale_stride];
  if (local_tid < live_m) sa_tg[local_tid] = sa[local_tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint s_off = uint(sg) * hidden + c0;
  auto mA = tensor(codes, dextents<int, 2>{256, int(live_m)}, array<int, 2>{1, 256});
  auto mB = tensor(w0 + ulong(s_off) * pK, dextents<int, 2>{256, 32}, array<int, 2>{1, int(pK)});
  constexpr auto desc = matmul2d_descriptor(BM, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  auto acc = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
  op.run(mA, mB, acc);

  threadgroup float *my_part = tg_parts + uint(sg) * 256u;
  threadgroup const float *sbs = sb_tg + uint(sg) * 32u;
  for (uint r0 = 0u; r0 < BM; r0 += 8u) {
    if (r0 >= live_m) break;
    if (r0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort e = 0; e < acc.get_capacity(); ++e) {
      if (!acc.is_valid_element(e)) continue;
      const auto idx = acc.get_multidimensional_index(e);
      const uint lr = uint(idx[1]), lc = uint(idx[0]);
      if (lr >= r0 && lr < r0 + 8u && lr < live_m) {
        const float nrm = float(normalized[ulong(lr) * stream_width + s_off + lc]);
        const float g = float(bfloat(float(acc[e]) * sa_tg[lr] * sbs[lc]));
        my_part[(lr - r0) * 32u + lc] = nrm * splash_sigmoid(g);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint sub_m = min(live_m - r0, 8u);
    for (uint idx = local_tid; idx < sub_m * 32u; idx += 128u) {
      const uint lr = r0 + (idx >> 5u), lc = idx & 31u;
      const float sum = tg_parts[0 * 256u + idx] + tg_parts[1 * 256u + idx] + tg_parts[2 * 256u + idx] +
                        tg_parts[3 * 256u + idx];
      output[ulong(lr) * hidden + c0 + lc] = bfloat(sum * 0.25f);
    }
  }
}

kernel void plain8_hmix_sg_m8(device int8_t *codes [[buffer(0)]], device const float *sa [[buffer(1)]],
                              device int8_t *w0 [[buffer(2)]], device const float *meta [[buffer(3)]],
                              device bfloat *output [[buffer(4)]], device const bfloat *normalized [[buffer(5)]],
                              constant Plain8GemmParams &p [[buffer(6)]], uint tid_x [[threadgroup_position_in_grid]],
                              uint local_tid [[thread_index_in_threadgroup]],
                              ushort sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float tg_parts[4 * 256];
  threadgroup float sb_tg[128];
  threadgroup float sa_tg[8];
  plain8_hmix_sg_impl<8>(codes, sa, w0, meta, output, normalized, p, tid_x, local_tid, sg, tg_parts, sb_tg, sa_tg);
}

kernel void plain8_hmix_sg_m16(device int8_t *codes [[buffer(0)]], device const float *sa [[buffer(1)]],
                               device int8_t *w0 [[buffer(2)]], device const float *meta [[buffer(3)]],
                               device bfloat *output [[buffer(4)]], device const bfloat *normalized [[buffer(5)]],
                               constant Plain8GemmParams &p [[buffer(6)]], uint tid_x [[threadgroup_position_in_grid]],
                               uint local_tid [[thread_index_in_threadgroup]],
                               ushort sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float tg_parts[4 * 256];
  threadgroup float sb_tg[128];
  threadgroup float sa_tg[16];
  plain8_hmix_sg_impl<16>(codes, sa, w0, meta, output, normalized, p, tid_x, local_tid, sg, tg_parts, sb_tg, sa_tg);
}

// B1/DFlash2 Fused hyper.down split-reduce + silu + k256 quantize + hyper.up + hyper_connection_mix (rows <= 16):
// Eliminates all 81 separate plain8_split_reduce_l_q8 dispatches and h.low/codes DRAM round-trips (0-bit diff!).
// Grid {hidden/32, 1, 1} = 64 TGs, 4 SGs (128 threads): reduces partials directly into threadgroup codes_tg[BM*256].
template <uint BM>
inline void plain8_hmix_from_partials_sg_impl(device const float *partials, device int8_t *w0,
                                              device const float *meta, device bfloat *output,
                                              device const bfloat *normalized, constant Plain8GemmParams &p,
                                              uint tid_x, uint local_tid, ushort lane, ushort sg,
                                              threadgroup int8_t *codes_tg, threadgroup float *tg_parts,
                                              threadgroup float *sb_tg, threadgroup float *sa_tg) {
  const uint hidden = p.out_stride;
  const uint c0 = tid_x * 32u;
  if (c0 >= hidden) return;
  const uint live_m = p.rows;
  const uint pK = p.plane_input_size;
  const uint scale_stride = pK / 256u;
  const uint stream_width = 4u * hidden;
  const uint splits = p.splits;

  const uint s_init = local_tid >> 5u, lc_init = local_tid & 31u;
  sb_tg[local_tid] = meta[ulong(s_init * hidden + c0 + lc_init) * scale_stride];

  const ulong split_stride = ulong(live_m) * 256u;
  const uint cc0 = uint(lane) * 4u;
  const uint cc1 = (uint(lane) + 32u) * 4u;
  const float inv_s = 1.0f / float(p.extra);
  for (uint row = uint(sg); row < live_m; row += 4u) {
    const ulong row_base = ulong(row) * 256u;
    float4 sum0 = float4(0.0f);
    float4 sum1 = float4(0.0f);
    for (uint sp = 0u; sp < splits; ++sp) {
      const ulong sp_off = ulong(sp) * split_stride + row_base;
      sum0 += *reinterpret_cast<device const float4 *>(partials + sp_off + cc0);
      sum1 += *reinterpret_cast<device const float4 *>(partials + sp_off + cc1);
    }
    const bfloat4 bf0(bfloat(splash_silu(float(bfloat(sum0.x)) * inv_s)),
                      bfloat(splash_silu(float(bfloat(sum0.y)) * inv_s)),
                      bfloat(splash_silu(float(bfloat(sum0.z)) * inv_s)),
                      bfloat(splash_silu(float(bfloat(sum0.w)) * inv_s)));
    const bfloat4 bf1(bfloat(splash_silu(float(bfloat(sum1.x)) * inv_s)),
                      bfloat(splash_silu(float(bfloat(sum1.y)) * inv_s)),
                      bfloat(splash_silu(float(bfloat(sum1.z)) * inv_s)),
                      bfloat(splash_silu(float(bfloat(sum1.w)) * inv_s)));
    const float4 x0 = float4(bf0);
    const float4 x1 = float4(bf1);
    uint fin = (isfinite(x0.x) && isfinite(x0.y) && isfinite(x0.z) && isfinite(x0.w) &&
                isfinite(x1.x) && isfinite(x1.y) && isfinite(x1.z) && isfinite(x1.w)) ? 1u : 0u;
    float amax = max(max(max(fabs(x0.x), fabs(x0.y)), max(fabs(x0.z), fabs(x0.w))),
                     max(max(fabs(x1.x), fabs(x1.y)), max(fabs(x1.z), fabs(x1.w))));
    amax = simd_max(amax);
    fin = simd_and(fin);
    const float sc = fin ? (amax / 127.0f) : NAN;
    const float inv = (fin && amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (lane == 0u) sa_tg[row] = sc;
    const float4 q0 = clamp(rint(x0 * inv), float4(-127.0f), float4(127.0f));
    const float4 q1 = clamp(rint(x1 * inv), float4(-127.0f), float4(127.0f));
    *reinterpret_cast<threadgroup char4 *>(codes_tg + row_base + cc0) = char4(int(q0.x), int(q0.y), int(q0.z), int(q0.w));
    *reinterpret_cast<threadgroup char4 *>(codes_tg + row_base + cc1) = char4(int(q1.x), int(q1.y), int(q1.z), int(q1.w));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint s_off = uint(sg) * hidden + c0;
  tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline> mA(
      codes_tg, dextents<int, 2>{256, int(live_m)}, array<int, 2>{1, 256});
  auto mB = tensor(w0 + ulong(s_off) * pK, dextents<int, 2>{256, 32}, array<int, 2>{1, int(pK)});
  constexpr auto desc = matmul2d_descriptor(BM, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  auto acc = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
  op.run(mA, mB, acc);

  threadgroup float *my_part = tg_parts + uint(sg) * 256u;
  threadgroup const float *sbs = sb_tg + uint(sg) * 32u;
  for (uint r0 = 0u; r0 < BM; r0 += 8u) {
    if (r0 >= live_m) break;
    if (r0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort e = 0; e < acc.get_capacity(); ++e) {
      if (!acc.is_valid_element(e)) continue;
      const auto idx = acc.get_multidimensional_index(e);
      const uint lr = uint(idx[1]), lc = uint(idx[0]);
      if (lr >= r0 && lr < r0 + 8u && lr < live_m) {
        const float nrm = float(normalized[ulong(lr) * stream_width + s_off + lc]);
        const float g = float(bfloat(float(acc[e]) * sa_tg[lr] * sbs[lc]));
        my_part[(lr - r0) * 32u + lc] = nrm * splash_sigmoid(g);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint sub_m = min(live_m - r0, 8u);
    for (uint idx = local_tid; idx < sub_m * 32u; idx += 128u) {
      const uint lr = r0 + (idx >> 5u), lc = idx & 31u;
      const float sum = tg_parts[0 * 256u + idx] + tg_parts[1 * 256u + idx] + tg_parts[2 * 256u + idx] +
                        tg_parts[3 * 256u + idx];
      output[ulong(lr) * hidden + c0 + lc] = bfloat(sum * 0.25f);
    }
  }
}

kernel void plain8_hmix_from_partials_sg_m8(
    device const float *partials [[buffer(0)]], device int8_t *w0 [[buffer(1)]],
    device const float *meta [[buffer(2)]], device bfloat *output [[buffer(3)]],
    device const bfloat *normalized [[buffer(4)]], constant Plain8GemmParams &p [[buffer(5)]],
    uint tid_x [[threadgroup_position_in_grid]], uint local_tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup int8_t codes_tg[8 * 256];
  threadgroup float tg_parts[4 * 256];
  threadgroup float sb_tg[128];
  threadgroup float sa_tg[8];
  plain8_hmix_from_partials_sg_impl<8>(partials, w0, meta, output, normalized, p, tid_x, local_tid, lane, sg,
                                       codes_tg, tg_parts, sb_tg, sa_tg);
}

// B1/DFlash2 Per-Simdgroup K-Split FP32 LM Head (rows <= 16, K % 256 == 0, cols % 32 == 0): 8 SGs -> BMx32x256!
template <uint BM>
inline void plain8_gemm_sg_f32_impl(device int8_t *codes, device const float *sa, device int8_t *w0,
                                    device const float *meta, device float *output, constant Plain8GemmParams &p,
                                    uint tid_x, uint local_tid, ushort sg, threadgroup int *tg_parts,
                                    threadgroup float *sb_tg, threadgroup float *sa_tg) {
  const uint c0 = tid_x * 32u;
  if (c0 >= p.columns) return;
  const uint live_m = p.rows;
  const uint K = p.input_size;
  const uint pK = p.plane_input_size;
  const uint k_slice = K / 8u;
  const uint k0 = uint(sg) * k_slice;
  const uint scale_stride = pK / 256u;

  if (local_tid < 32u) sb_tg[local_tid] = meta[ulong(c0 + local_tid) * scale_stride];
  if (local_tid < live_m) sa_tg[local_tid] = sa[local_tid];

  threadgroup int *my_part = tg_parts + uint(sg) * 256u;
  auto emit_halves = [&](thread auto &acc) {
    for (uint r0 = 0u; r0 < BM; r0 += 8u) {
      if (r0 >= live_m) break;
      if (r0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
      for (ushort e = 0; e < acc.get_capacity(); ++e) {
        if (!acc.is_valid_element(e)) continue;
        const auto idx = acc.get_multidimensional_index(e);
        const uint lr = uint(idx[1]), lc = uint(idx[0]);
        if (lr >= r0 && lr < r0 + 8u && lr < live_m) my_part[(lr - r0) * 32u + lc] = acc[e];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint lr = r0 + (local_tid >> 5u);
      const uint lc = local_tid & 31u;
      if (lr < live_m) {
        int sum = 0;
#pragma unroll
        for (uint s = 0u; s < 8u; ++s) sum += tg_parts[s * 256u + local_tid];
        output[ulong(lr) * p.out_stride + p.out_offset + c0 + lc] = float(sum) * sa_tg[lr] * sb_tg[lc];
      }
    }
  };
  if (k_slice == 256u) {
    auto mA = tensor(codes + k0, dextents<int, 2>{256, int(live_m)}, array<int, 2>{1, int(K)});
    auto mB = tensor(w0 + ulong(c0) * pK + k0, dextents<int, 2>{256, 32}, array<int, 2>{1, int(pK)});
    constexpr auto desc = matmul2d_descriptor(BM, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    op.run(mA, mB, acc);
    emit_halves(acc);
  } else {
    auto mA = tensor(codes + k0, dextents<int, 2>{int(k_slice), int(live_m)}, array<int, 2>{1, int(K)});
    auto mB = tensor(w0 + ulong(c0) * pK + k0, dextents<int, 2>{int(k_slice), 32}, array<int, 2>{1, int(pK)});
    constexpr auto desc = matmul2d_descriptor(BM, 32, dynamic_length_v<int>, false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    op.run(mA, mB, acc);
    emit_halves(acc);
  }
}

kernel void plain8_gemm_sg_m8_f32(device int8_t *codes [[buffer(0)]], device const float *sa [[buffer(1)]],
                                  device int8_t *w0 [[buffer(2)]], device const float *meta [[buffer(3)]],
                                  device float *output [[buffer(4)]], constant Plain8GemmParams &p [[buffer(5)]],
                                  uint tid_x [[threadgroup_position_in_grid]],
                                  uint local_tid [[thread_index_in_threadgroup]],
                                  ushort sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup int tg_parts[8 * 256];
  threadgroup float sb_tg[32];
  threadgroup float sa_tg[8];
  plain8_gemm_sg_f32_impl<8>(codes, sa, w0, meta, output, p, tid_x, local_tid, sg, tg_parts, sb_tg, sa_tg);
}

kernel void plain8_gemm_sg_m16_f32(device int8_t *codes [[buffer(0)]], device const float *sa [[buffer(1)]],
                                   device int8_t *w0 [[buffer(2)]], device const float *meta [[buffer(3)]],
                                   device float *output [[buffer(4)]], constant Plain8GemmParams &p [[buffer(5)]],
                                   uint tid_x [[threadgroup_position_in_grid]],
                                   uint local_tid [[thread_index_in_threadgroup]],
                                   ushort sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup int tg_parts[8 * 256];
  threadgroup float sb_tg[32];
  threadgroup float sa_tg[16];
  plain8_gemm_sg_f32_impl<16>(codes, sa, w0, meta, output, p, tid_x, local_tid, sg, tg_parts, sb_tg, sa_tg);
}

// B1/DFlash2 Per-Simdgroup K-Split Fused Greedy Argmax LM Head (rows <= 16): 8 SGs + zero-atomic warp simd_max/min!
template <uint BM>
inline void plain8_gemm_sg_argmax_impl(device int8_t *codes, device const float *sa, device int8_t *w0,
                                       device const float *meta, device atomic_ulong *packed,
                                       constant Plain8GemmParams &p, uint tid_x, uint local_tid, ushort lane, ushort sg,
                                       threadgroup int *tg_parts, threadgroup float *sb_tg, threadgroup float *sa_tg) {
  const uint c0 = tid_x * 32u;
  if (c0 >= p.columns) return;
  const uint live_m = p.rows;
  const uint K = p.input_size;
  const uint pK = p.plane_input_size;
  const uint k_slice = K / 8u;
  const uint k0 = uint(sg) * k_slice;
  const uint scale_stride = pK / 256u;

  if (local_tid < 32u) sb_tg[local_tid] = meta[ulong(c0 + local_tid) * scale_stride];
  if (local_tid < live_m) sa_tg[local_tid] = sa[local_tid];

  threadgroup int *my_part = tg_parts + uint(sg) * 256u;
  const uint cols32 = p.columns / 32u;
  const uint shard = (tid_x * SPLASH_TARGET_SAMPLING_SHARDS) / cols32;
  auto emit_halves = [&](thread auto &acc) {
    for (uint r0 = 0u; r0 < BM; r0 += 8u) {
      if (r0 >= live_m) break;
      if (r0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
      for (ushort e = 0; e < acc.get_capacity(); ++e) {
        if (!acc.is_valid_element(e)) continue;
        const auto idx = acc.get_multidimensional_index(e);
        const uint lr = uint(idx[1]), lc = uint(idx[0]);
        if (lr >= r0 && lr < r0 + 8u && lr < live_m) my_part[(lr - r0) * 32u + lc] = acc[e];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint lr = r0 + uint(sg);
      if (lr < live_m) {
        const uint lc = uint(lane);
        const uint col = p.out_offset + c0 + lc;
        uint ord = 0u;
        if (col < p.out_stride) {
          int sum = 0;
#pragma unroll
          for (uint s = 0u; s < 8u; ++s) sum += tg_parts[s * 256u + local_tid];
          const float v = plain8_scale_logit(sum, sa_tg[lr], sb_tg[lc]);
          const uint u = as_type<uint>(v == 0.0f ? 0.0f : v);
          ord = isnan(v) ? 0u : ((u & 0x80000000u) ? ~u : (u | 0x80000000u));
        }
        const uint max_ord = simd_max(ord);
        const uint best_col = simd_min((ord == max_ord && max_ord != 0u) ? col : 0xFFFFFFFFu);
        if (lane == 0u && max_ord != 0u && best_col != 0xFFFFFFFFu) {
          const ulong slot = ulong(lr) * SPLASH_TARGET_SAMPLING_SHARDS + shard;
          const uint cur_ord =
              atomic_load_explicit(reinterpret_cast<device const atomic_uint *>(packed + slot) + 1, memory_order_relaxed);
          if (max_ord >= cur_ord) {
            const ulong key = (ulong(max_ord) << 32) | ulong(~best_col);
            atomic_max_explicit(packed + slot, key, memory_order_relaxed);
          }
        }
      }
    }
  };
  if (k_slice == 256u) {
    auto mA = tensor(codes + k0, dextents<int, 2>{256, int(live_m)}, array<int, 2>{1, int(K)});
    auto mB = tensor(w0 + ulong(c0) * pK + k0, dextents<int, 2>{256, 32}, array<int, 2>{1, int(pK)});
    constexpr auto desc = matmul2d_descriptor(BM, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    op.run(mA, mB, acc);
    emit_halves(acc);
  } else {
    auto mA = tensor(codes + k0, dextents<int, 2>{int(k_slice), int(live_m)}, array<int, 2>{1, int(K)});
    auto mB = tensor(w0 + ulong(c0) * pK + k0, dextents<int, 2>{int(k_slice), 32}, array<int, 2>{1, int(pK)});
    constexpr auto desc = matmul2d_descriptor(BM, 32, dynamic_length_v<int>, false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    op.run(mA, mB, acc);
    emit_halves(acc);
  }
}

kernel void plain8_gemm_sg_m8_argmax(device int8_t *codes [[buffer(0)]], device const float *sa [[buffer(1)]],
                                     device int8_t *w0 [[buffer(2)]], device const float *meta [[buffer(3)]],
                                     device atomic_ulong *packed [[buffer(4)]],
                                     constant Plain8GemmParams &p [[buffer(5)]],
                                     uint tid_x [[threadgroup_position_in_grid]],
                                     uint local_tid [[thread_index_in_threadgroup]],
                                     ushort lane [[thread_index_in_simdgroup]],
                                     ushort sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup int tg_parts[8 * 256];
  threadgroup float sb_tg[32];
  threadgroup float sa_tg[8];
  plain8_gemm_sg_argmax_impl<8>(codes, sa, w0, meta, packed, p, tid_x, local_tid, lane, sg, tg_parts, sb_tg, sa_tg);
}

kernel void plain8_gemm_sg_m16_argmax(device int8_t *codes [[buffer(0)]], device const float *sa [[buffer(1)]],
                                      device int8_t *w0 [[buffer(2)]], device const float *meta [[buffer(3)]],
                                      device atomic_ulong *packed [[buffer(4)]],
                                      constant Plain8GemmParams &p [[buffer(5)]],
                                      uint tid_x [[threadgroup_position_in_grid]],
                                      uint local_tid [[thread_index_in_threadgroup]],
                                      ushort lane [[thread_index_in_simdgroup]],
                                      ushort sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup int tg_parts[8 * 256];
  threadgroup float sb_tg[32];
  threadgroup float sa_tg[16];
  plain8_gemm_sg_argmax_impl<16>(codes, sa, w0, meta, packed, p, tid_x, local_tid, lane, sg, tg_parts, sb_tg, sa_tg);
}

// B1 MoE Narrow Gate+Up+SiLU Parallel Per-SG K-Split NAX (rows <= 8, K % 256 == 0):
// Grid {intermediate/32, live_tiles, 1} (~480 TGs), 8 SGs (256 threads): SG 0..3 run gate K-slices, SG 4..7 run up K-slices simultaneously!
kernel void plain8_moe_narrow_gate_up_sg_m8(
    device uchar *in_buf [[buffer(0)]], device const uint *grouped_routes [[buffer(1)]],
    device const MoeTileDescriptor *tiles [[buffer(2)]], device const uint *tile_count [[buffer(3)]],
    device uchar *gate_sw0 [[buffer(4)]], device uchar *gate_smeta [[buffer(5)]],
    device uchar *up_sw0 [[buffer(6)]], device uchar *up_smeta [[buffer(7)]],
    device bfloat *output [[buffer(8)]], device const uint *slots [[buffer(9)]],
    device const float *expert_scales [[buffer(10)]], constant Plain8MoeNarrowParams &np [[buffer(11)]],
    constant ulong *chunks [[buffer(12)]], uint2 group [[threadgroup_position_in_grid]],
    uint local_tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
  constant Plain8MoeParams &p = np.base;
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const uint c0 = group.x * 32u;
  if (c0 >= p.output_size || tile.rows == 0u) return;

  const uint K = p.input_size;
  const uint in_rows = np.in_rows;
  device int8_t *in_codes = reinterpret_cast<device int8_t *>(in_buf);
  device const float *in_scales = reinterpret_cast<device const float *>(in_buf + ulong(in_rows) * K);
  const Plain8MoeWeights gw = plain8_moe_weights(tile.expert, p, slots, chunks, 0u, gate_sw0, gate_smeta);
  const Plain8MoeWeights uw = plain8_moe_weights(tile.expert, p, slots, chunks, 1u, up_sw0, up_smeta);
  const float g_exp = moe_expert_scale(expert_scales, tile.expert, p.experts, 0u);
  const float u_exp = moe_expert_scale(expert_scales, tile.expert, p.experts, 1u);
  const uint scale_stride = K / 256u;

  threadgroup int tg_parts[8 * 256];
  threadgroup float gsb[32];
  threadgroup float usb[32];
  threadgroup float sa_tg[8];
  threadgroup uchar row_to_dst[8];
  if (local_tid < 32u) {
    gsb[local_tid] = gw.meta[ulong(c0 + local_tid) * scale_stride] * g_exp;
    usb[local_tid] = uw.meta[ulong(c0 + local_tid) * scale_stride] * u_exp;
  }
  if (local_tid < 8u) {
    row_to_dst[local_tid] = 0xFFu;
    if (local_tid < in_rows) sa_tg[local_tid] = in_scales[local_tid];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (local_tid < tile.rows) {
    const uint srow = grouped_routes[tile.first_row + local_tid] / np.routes_per_row;
    if (srow < 8u) row_to_dst[srow] = uchar(local_tid);
  }

  const bool is_up = (sg >= 4u);
  const uint k_slice = K / 4u;
  const uint k0 = uint(sg & 3u) * k_slice;
  device int8_t *w_ptr = is_up ? uw.w0 : gw.w0;

  threadgroup int *my_part = tg_parts + uint(sg) * 256u;
  if (k_slice == 512u) {
    auto mA = tensor(in_codes + k0, dextents<int, 2>{512, int(in_rows)}, array<int, 2>{1, int(K)});
    auto mB = tensor(w_ptr + ulong(c0) * K + k0, dextents<int, 2>{512, 32}, array<int, 2>{1, int(K)});
    constexpr auto desc = matmul2d_descriptor(8, 32, 512, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    auto acc = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    op.run(mA, mB, acc);
    for (ushort e = 0; e < acc.get_capacity(); ++e) {
      if (!acc.is_valid_element(e)) continue;
      const auto idx = acc.get_multidimensional_index(e);
      const uint lr = uint(idx[1]), lc = uint(idx[0]);
      if (lr < in_rows) my_part[lr * 32u + lc] = acc[e];
    }
  } else {
    auto mA = tensor(in_codes + k0, dextents<int, 2>{int(k_slice), int(in_rows)}, array<int, 2>{1, int(K)});
    auto mB = tensor(w_ptr + ulong(c0) * K + k0, dextents<int, 2>{int(k_slice), 32}, array<int, 2>{1, int(K)});
    constexpr auto desc = matmul2d_descriptor(8, 32, dynamic_length_v<int>, false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    auto acc = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    op.run(mA, mB, acc);
    for (ushort e = 0; e < acc.get_capacity(); ++e) {
      if (!acc.is_valid_element(e)) continue;
      const auto idx = acc.get_multidimensional_index(e);
      const uint lr = uint(idx[1]), lc = uint(idx[0]);
      if (lr < in_rows) my_part[lr * 32u + lc] = acc[e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint lr = local_tid >> 5u;
  const uint lc = local_tid & 31u;
  if (lr < in_rows) {
    const uchar dst = row_to_dst[lr];
    if (dst != 0xFFu) {
      const int g_sum = tg_parts[0 * 256u + local_tid] + tg_parts[1 * 256u + local_tid] +
                        tg_parts[2 * 256u + local_tid] + tg_parts[3 * 256u + local_tid];
      const int u_sum = tg_parts[4 * 256u + local_tid] + tg_parts[5 * 256u + local_tid] +
                        tg_parts[6 * 256u + local_tid] + tg_parts[7 * 256u + local_tid];
      const float sr = sa_tg[lr];
      const float gv = float(bfloat(float(g_sum) * sr * gsb[lc]));
      const float uv = float(bfloat(float(u_sum) * sr * usb[lc]));
      output[ulong(tile.first_row + dst) * p.output_size + c0 + lc] = bfloat(splash_silu(gv) * uv);
    }
  }
}

// DFlash2 C=1 MoE Narrow Gate+Up+SiLU Parallel Per-SG K-Split NAX (9 <= rows <= 16, K == 2048):
// Adaptive half-slice: ~80%+ of routed experts live wholly in rows [0..7] or [8..15] -> single 8x32x512 pass!
// Spanning experts (shared + hot routed) use 16x32x512 with 2-half 8 KiB TGEM reduction (3 TGs/core, zero spill!).
kernel void plain8_moe_narrow_gate_up_sg_m16(
    device uchar *in_buf [[buffer(0)]], device const uint *grouped_routes [[buffer(1)]],
    device const MoeTileDescriptor *tiles [[buffer(2)]], device const uint *tile_count [[buffer(3)]],
    device uchar *gate_sw0 [[buffer(4)]], device uchar *gate_smeta [[buffer(5)]],
    device uchar *up_sw0 [[buffer(6)]], device uchar *up_smeta [[buffer(7)]],
    device bfloat *output [[buffer(8)]], device const uint *slots [[buffer(9)]],
    device const float *expert_scales [[buffer(10)]], constant Plain8MoeNarrowParams &np [[buffer(11)]],
    constant ulong *chunks [[buffer(12)]], uint2 group [[threadgroup_position_in_grid]],
    uint local_tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
  constant Plain8MoeParams &p = np.base;
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const uint c0 = group.x * 32u;
  if (c0 >= p.output_size || tile.rows == 0u) return;

  const uint K = p.input_size;
  const uint in_rows = np.in_rows;
  device int8_t *in_codes = reinterpret_cast<device int8_t *>(in_buf);
  device const float *in_scales = reinterpret_cast<device const float *>(in_buf + ulong(in_rows) * K);
  const Plain8MoeWeights gw = plain8_moe_weights(tile.expert, p, slots, chunks, 0u, gate_sw0, gate_smeta);
  const Plain8MoeWeights uw = plain8_moe_weights(tile.expert, p, slots, chunks, 1u, up_sw0, up_smeta);
  const float g_exp = moe_expert_scale(expert_scales, tile.expert, p.experts, 0u);
  const float u_exp = moe_expert_scale(expert_scales, tile.expert, p.experts, 1u);
  const uint scale_stride = K / 256u;

  threadgroup int tg_parts[8 * 256];
  threadgroup float gsb[32];
  threadgroup float usb[32];
  threadgroup float sa_tg[16];
  threadgroup uchar row_to_dst[16];
  threadgroup uint row_span[2];
  if (local_tid < 32u) {
    gsb[local_tid] = gw.meta[ulong(c0 + local_tid) * scale_stride] * g_exp;
    usb[local_tid] = uw.meta[ulong(c0 + local_tid) * scale_stride] * u_exp;
  }
  if (local_tid < 16u) {
    row_to_dst[local_tid] = 0xFFu;
    if (local_tid < in_rows) sa_tg[local_tid] = in_scales[local_tid];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (local_tid < 32u) {
    uint my_sr = 16u;
    if (local_tid < tile.rows) {
      const uint srow = grouped_routes[tile.first_row + local_tid] / np.routes_per_row;
      if (srow < 16u) {
        row_to_dst[srow] = uchar(local_tid);
        my_sr = srow;
      }
    }
    const uint min_sr = simd_min(my_sr);
    const uint max_sr = simd_max(my_sr < 16u ? my_sr : 0u);
    if (local_tid == 0u) {
      row_span[0] = min_sr;
      row_span[1] = max_sr;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint min_sr = row_span[0];
  const uint max_sr = row_span[1];
  const bool is_up = (sg >= 4u);
  const uint k_slice = K / 4u;
  const uint k0 = uint(sg & 3u) * k_slice;
  device int8_t *w_ptr = is_up ? uw.w0 : gw.w0;
  threadgroup int *my_part = tg_parts + uint(sg) * 256u;

  if (max_sr < 8u || min_sr >= 8u) {
    const uint r_base = min_sr >= 8u ? 8u : 0u;
    const uint sub_m = min(in_rows - r_base, 8u);
    if (k_slice == 512u) {
      auto mA = tensor(in_codes + ulong(r_base) * K + k0, dextents<int, 2>{512, int(sub_m)}, array<int, 2>{1, int(K)});
      auto mB = tensor(w_ptr + ulong(c0) * K + k0, dextents<int, 2>{512, 32}, array<int, 2>{1, int(K)});
      constexpr auto desc = matmul2d_descriptor(8, 32, 512, false, true, false, matmul2d_descriptor::mode::multiply);
      matmul2d<desc, execution_simdgroup> op;
      auto acc = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
      op.run(mA, mB, acc);
      for (ushort e = 0; e < acc.get_capacity(); ++e) {
        if (!acc.is_valid_element(e)) continue;
        const auto idx = acc.get_multidimensional_index(e);
        const uint lr = uint(idx[1]), lc = uint(idx[0]);
        if (lr < sub_m) my_part[lr * 32u + lc] = acc[e];
      }
    } else {
      auto mA = tensor(in_codes + ulong(r_base) * K + k0, dextents<int, 2>{int(k_slice), int(sub_m)},
                       array<int, 2>{1, int(K)});
      auto mB = tensor(w_ptr + ulong(c0) * K + k0, dextents<int, 2>{int(k_slice), 32}, array<int, 2>{1, int(K)});
      constexpr auto desc = matmul2d_descriptor(8, 32, dynamic_length_v<int>, false, true, false,
                                                matmul2d_descriptor::mode::multiply);
      matmul2d<desc, execution_simdgroup> op;
      auto acc = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
      op.run(mA, mB, acc);
      for (ushort e = 0; e < acc.get_capacity(); ++e) {
        if (!acc.is_valid_element(e)) continue;
        const auto idx = acc.get_multidimensional_index(e);
        const uint lr = uint(idx[1]), lc = uint(idx[0]);
        if (lr < sub_m) my_part[lr * 32u + lc] = acc[e];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint lr_local = local_tid >> 5u;
    const uint lc = local_tid & 31u;
    if (lr_local < sub_m) {
      const uint lr = r_base + lr_local;
      const uchar dst = row_to_dst[lr];
      if (dst != 0xFFu) {
        const int g_sum = tg_parts[0 * 256u + local_tid] + tg_parts[1 * 256u + local_tid] +
                          tg_parts[2 * 256u + local_tid] + tg_parts[3 * 256u + local_tid];
        const int u_sum = tg_parts[4 * 256u + local_tid] + tg_parts[5 * 256u + local_tid] +
                          tg_parts[6 * 256u + local_tid] + tg_parts[7 * 256u + local_tid];
        const float sr = sa_tg[lr];
        const float gv = float(bfloat(float(g_sum) * sr * gsb[lc]));
        const float uv = float(bfloat(float(u_sum) * sr * usb[lc]));
        output[ulong(tile.first_row + dst) * p.output_size + c0 + lc] = bfloat(splash_silu(gv) * uv);
      }
    }
    return;
  }

  auto emit_halves = [&](thread auto &acc) {
    for (uint r0 = 0u; r0 < 16u; r0 += 8u) {
      if (r0 >= in_rows) break;
      if (r0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
      for (ushort e = 0; e < acc.get_capacity(); ++e) {
        if (!acc.is_valid_element(e)) continue;
        const auto idx = acc.get_multidimensional_index(e);
        const uint lr = uint(idx[1]), lc = uint(idx[0]);
        if (lr >= r0 && lr < r0 + 8u && lr < in_rows) my_part[(lr - r0) * 32u + lc] = acc[e];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint lr = r0 + (local_tid >> 5u);
      const uint lc = local_tid & 31u;
      if (lr < in_rows) {
        const uchar dst = row_to_dst[lr];
        if (dst != 0xFFu) {
          const int g_sum = tg_parts[0 * 256u + local_tid] + tg_parts[1 * 256u + local_tid] +
                            tg_parts[2 * 256u + local_tid] + tg_parts[3 * 256u + local_tid];
          const int u_sum = tg_parts[4 * 256u + local_tid] + tg_parts[5 * 256u + local_tid] +
                            tg_parts[6 * 256u + local_tid] + tg_parts[7 * 256u + local_tid];
          const float sr = sa_tg[lr];
          const float gv = float(bfloat(float(g_sum) * sr * gsb[lc]));
          const float uv = float(bfloat(float(u_sum) * sr * usb[lc]));
          output[ulong(tile.first_row + dst) * p.output_size + c0 + lc] = bfloat(splash_silu(gv) * uv);
        }
      }
    }
  };
  if (k_slice == 512u) {
    auto mA = tensor(in_codes + k0, dextents<int, 2>{512, int(in_rows)}, array<int, 2>{1, int(K)});
    auto mB = tensor(w_ptr + ulong(c0) * K + k0, dextents<int, 2>{512, 32}, array<int, 2>{1, int(K)});
    constexpr auto desc = matmul2d_descriptor(16, 32, 512, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    auto acc = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    op.run(mA, mB, acc);
    emit_halves(acc);
  } else {
    auto mA = tensor(in_codes + k0, dextents<int, 2>{int(k_slice), int(in_rows)}, array<int, 2>{1, int(K)});
    auto mB = tensor(w_ptr + ulong(c0) * K + k0, dextents<int, 2>{int(k_slice), 32}, array<int, 2>{1, int(K)});
    constexpr auto desc = matmul2d_descriptor(16, 32, dynamic_length_v<int>, false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    auto acc = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    op.run(mA, mB, acc);
    emit_halves(acc);
  }
}

// B1/DFlash2 MoE 4-Group Down Projection Parallel Per-Group NAX (tile.rows <= 16, K == 512 = 4 x 128):
// Grid {hidden/32, live_tiles, 1}, 4 SGs (128 threads): SG g computes group g in parallel -> ZERO group loop!
// Adaptive live_m <= 8 fast path handles ~99% of routed experts in 1 pass; shared/hot experts use 16x32x128 2-half!
kernel void plain8_moe_down_g4_sg_m8(
    device uchar *inter_buf [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
    device const uint *tile_count [[buffer(2)]], device uchar *down_sw0 [[buffer(3)]],
    device uchar *down_smeta [[buffer(4)]], device bfloat *output [[buffer(5)]],
    device const uint *slots [[buffer(6)]], device const float *expert_scales [[buffer(7)]],
    constant Plain8MoeParams &p [[buffer(8)]], constant ulong *chunks [[buffer(9)]],
    uint2 group [[threadgroup_position_in_grid]], uint local_tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const uint c0 = group.x * 32u;
  if (c0 >= p.output_size || tile.rows == 0u) return;

  const uint K = p.input_size;
  const uint live_m = tile.rows;
  device int8_t *codes = reinterpret_cast<device int8_t *>(inter_buf);
  device const float *sa = reinterpret_cast<device const float *>(inter_buf + ulong(p.routes) * K);
  const Plain8MoeWeights dw = plain8_moe_weights(tile.expert, p, slots, chunks, 2u, down_sw0, down_smeta);
  const float d_exp = moe_expert_scale(expert_scales, tile.expert, p.experts, 2u);
  const uint scale_stride = K / 256u;

  threadgroup float tg_parts[4 * 256];
  threadgroup float dsb[32];
  threadgroup float sa_tg[64];
  if (local_tid < 32u) dsb[local_tid] = dw.meta[ulong(c0 + local_tid) * scale_stride] * d_exp;
  if (local_tid < live_m * 4u) sa_tg[local_tid] = sa[ulong(tile.first_row) * 4u + local_tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint k0 = uint(sg) * 128u;
  auto mA = tensor(codes + ulong(tile.first_row) * K + k0, dextents<int, 2>{128, int(live_m)},
                   array<int, 2>{1, int(K)});
  auto mB = tensor(dw.w0 + ulong(c0) * K + k0, dextents<int, 2>{128, 32}, array<int, 2>{1, int(K)});
  threadgroup float *my_part = tg_parts + uint(sg) * 256u;

  if (live_m <= 8u) {
    constexpr auto desc = matmul2d_descriptor(8, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    auto acc = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    op.run(mA, mB, acc);
    for (ushort e = 0; e < acc.get_capacity(); ++e) {
      if (!acc.is_valid_element(e)) continue;
      const auto idx = acc.get_multidimensional_index(e);
      const uint lr = uint(idx[1]), lc = uint(idx[0]);
      if (lr < live_m) my_part[lr * 32u + lc] = float(acc[e]) * sa_tg[lr * 4u + uint(sg)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = local_tid; idx < live_m * 32u; idx += 128u) {
      const uint lr = idx >> 5u, lc = idx & 31u;
      const float sum = tg_parts[0 * 256u + idx] + tg_parts[1 * 256u + idx] + tg_parts[2 * 256u + idx] +
                        tg_parts[3 * 256u + idx];
      output[ulong(tile.first_row + lr) * p.output_size + c0 + lc] = bfloat(sum * dsb[lc]);
    }
    return;
  }

  constexpr auto desc = matmul2d_descriptor(16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  auto acc = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
  op.run(mA, mB, acc);
  for (uint r0 = 0u; r0 < 16u; r0 += 8u) {
    if (r0 >= live_m) break;
    if (r0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort e = 0; e < acc.get_capacity(); ++e) {
      if (!acc.is_valid_element(e)) continue;
      const auto idx = acc.get_multidimensional_index(e);
      const uint lr = uint(idx[1]), lc = uint(idx[0]);
      if (lr >= r0 && lr < r0 + 8u && lr < live_m)
        my_part[(lr - r0) * 32u + lc] = float(acc[e]) * sa_tg[lr * 4u + uint(sg)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint sub_m = min(live_m - r0, 8u);
    for (uint idx = local_tid; idx < sub_m * 32u; idx += 128u) {
      const uint lr = r0 + (idx >> 5u), lc = idx & 31u;
      const float sum = tg_parts[0 * 256u + idx] + tg_parts[1 * 256u + idx] + tg_parts[2 * 256u + idx] +
                        tg_parts[3 * 256u + idx];
      output[ulong(tile.first_row + lr) * p.output_size + c0 + lc] = bfloat(sum * dsb[lc]);
    }
  }
}

// ---- 9. Narrow-Mode (rows <= 16, B1 decode) Parallel Zero-Gather Gate+Up+SiLU ----
// Grid: {intermediate/64, live_tiles, 1} (indirect gateUpGrid -> ~240 TGs across all 80 GPU cores!), Threads: {128,1,1}.
// Reads packed inputCodes/inputScales directly in place, computes one 64-col tile of gate+up, writes bfloat SiLU(g)*u
// to routed destinations via O(1) row_to_dst lookup (zero 16 KiB TGEM!).
kernel void plain8_moe_narrow_gate_up_m16(
    device uchar *in_buf [[buffer(0)]], device const uint *grouped_routes [[buffer(1)]],
    device const MoeTileDescriptor *tiles [[buffer(2)]], device const uint *tile_count [[buffer(3)]],
    device uchar *gate_sw0 [[buffer(4)]], device uchar *gate_smeta [[buffer(5)]],
    device uchar *up_sw0 [[buffer(6)]], device uchar *up_smeta [[buffer(7)]],
    device bfloat *output [[buffer(8)]], device const uint *slots [[buffer(9)]],
    device const float *expert_scales [[buffer(10)]], constant Plain8MoeNarrowParams &np [[buffer(11)]],
    constant ulong *chunks [[buffer(12)]], uint2 group [[threadgroup_position_in_grid]],
    uint local_tid [[thread_index_in_threadgroup]]) {
  constant Plain8MoeParams &p = np.base;
  const uint in_rows = np.in_rows;
  const uint routes_per_row = np.routes_per_row;
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const uint c0 = group.x * 64u;
  if (c0 >= p.output_size || tile.rows == 0u) return;

  device int8_t *in_codes = reinterpret_cast<device int8_t *>(in_buf);
  device const float *in_scales = reinterpret_cast<device const float *>(in_buf + ulong(in_rows) * p.input_size);
  const Plain8MoeWeights gw = plain8_moe_weights(tile.expert, p, slots, chunks, 0u, gate_sw0, gate_smeta);
  const Plain8MoeWeights uw = plain8_moe_weights(tile.expert, p, slots, chunks, 1u, up_sw0, up_smeta);
  const float g_exp = moe_expert_scale(expert_scales, tile.expert, p.experts, 0u);
  const float u_exp = moe_expert_scale(expert_scales, tile.expert, p.experts, 1u);
  const uint scale_stride = p.input_size / 256u;

  threadgroup float gsb[64];
  threadgroup float usb[64];
  threadgroup float sa_tg[16];
  threadgroup uchar row_to_dst[16];
  if (local_tid < 64u) {
    gsb[local_tid] = gw.meta[ulong(c0 + local_tid) * scale_stride] * g_exp;
    usb[local_tid] = uw.meta[ulong(c0 + local_tid) * scale_stride] * u_exp;
  }
  if (local_tid < 16u) {
    row_to_dst[local_tid] = 0xFFu;
    if (local_tid < in_rows) sa_tg[local_tid] = in_scales[local_tid];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (local_tid < tile.rows) {
    const uint srow = grouped_routes[tile.first_row + local_tid] / routes_per_row;
    if (srow < 16u) row_to_dst[srow] = uchar(local_tid);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  auto mA = tensor(in_codes, dextents<int, 2>{int(p.input_size), int(in_rows)}, array<int, 2>{1, int(p.input_size)});
  auto mBg = tensor(gw.w0 + ulong(c0) * p.input_size, dextents<int, 2>{int(p.input_size), 64},
                    array<int, 2>{1, int(p.input_size)});
  auto mBu = tensor(uw.w0 + ulong(c0) * p.input_size, dextents<int, 2>{int(p.input_size), 64},
                    array<int, 2>{1, int(p.input_size)});
  constexpr auto desc = matmul2d_descriptor(16, 64, dynamic_length_v<int>, false, true, false,
                                            matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto acc_g = op.get_destination_cooperative_tensor<decltype(mA), decltype(mBg), int32_t>();
  auto acc_u = op.get_destination_cooperative_tensor<decltype(mA), decltype(mBu), int32_t>();
  op.run(mA, mBg, acc_g);
  op.run(mA, mBu, acc_u);

  for (ushort e = 0; e < acc_g.get_capacity(); ++e) {
    if (!acc_g.is_valid_element(e)) continue;
    const auto idx = acc_g.get_multidimensional_index(e);
    const uint lr = uint(idx[1]), lc = uint(idx[0]);
    if (lr < in_rows) {
      const uchar dst = row_to_dst[lr];
      if (dst != 0xFFu) {
        const float sr = sa_tg[lr];
        const float gv = float(bfloat(float(acc_g[e]) * sr * gsb[lc]));
        const float uv = float(bfloat(float(acc_u[e]) * sr * usb[lc]));
        output[ulong(tile.first_row + dst) * p.output_size + c0 + lc] = bfloat(splash_silu(gv) * uv);
      }
    }
  }
}

// ---- 10. Wave 20G: Mathematically Provable 0-Bit-Exact Q4-G64 Cauchy-Schwarz Shadow LM Head ----
// Pre-packs PLAIN8 lm_head [V, K] into tile16-blocked split-32 Q4-G64 (0.5625 B/weight = 1.77x less DRAM!)
// plus exact per-vocab-row L2 error norm err_norm[v] = ||W_plain8[v] - W_shadow[v]||_2 (+ IEEE-754 safety margin).
// At runtime (rows <= 32):
//   1. plain8_quantize_rows_shadow_stats: bit-identical PLAIN8 quantize + exact x_norm[r], x_sum64[r, g] + init.
//   2. plain8_shadow_q4_scan_m{8,16,32}: 4-SG (128T) Apple10 INT8 NAX scan over Q4-G64, emitting per-64-col
//      tile summary (best_sh, best_ub, second_ub, local indices).
//   3. plain8_shadow_select_and_verify: evaluates exact PLAIN8 on shadow argmax v0 (& ub argmax v_ub) to obtain
//      an error-free lower bound exact_lb, then filters tiles where best_ub >= exact_lb (1-row if second_ub < exact_lb,
//      full 64-row tile otherwise).
//   4. plain8_shadow_finalize_indirect: writes indirect grids (0 TGs in common case, exact PLAIN8 fallback on overflow).
//   5. plain8_shadow_rerank_exact: indirect exact PLAIN8 int32 dot product over only surviving candidates.

inline uint plain8_ordered_float(float v) {
  if (isnan(v)) return 0u;
  const uint u = as_type<uint>(v == 0.0f ? 0.0f : v);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

inline int plain8_exact_dot_128(device const int8_t *x_row, device const int8_t *w_row, uint K, uint tid, ushort lane,
                                ushort sg, threadgroup int *sg_sums) {
  int sum = 0;
  for (uint k = tid * 16u; k < K; k += 128u * 16u) {
    const uint4 xv = *reinterpret_cast<device const uint4 *>(x_row + k);
    const uint4 wv = *reinterpret_cast<device const uint4 *>(w_row + k);
    const char4 x0 = as_type<char4>(xv.x), w0c = as_type<char4>(wv.x);
    const char4 x1 = as_type<char4>(xv.y), w1c = as_type<char4>(wv.y);
    const char4 x2 = as_type<char4>(xv.z), w2c = as_type<char4>(wv.z);
    const char4 x3 = as_type<char4>(xv.w), w3c = as_type<char4>(wv.w);
    sum += int(x0.x) * int(w0c.x) + int(x0.y) * int(w0c.y) + int(x0.z) * int(w0c.z) + int(x0.w) * int(w0c.w) +
           int(x1.x) * int(w1c.x) + int(x1.y) * int(w1c.y) + int(x1.z) * int(w1c.z) + int(x1.w) * int(w1c.w) +
           int(x2.x) * int(w2c.x) + int(x2.y) * int(w2c.y) + int(x2.z) * int(w2c.z) + int(x2.w) * int(w2c.w) +
           int(x3.x) * int(w3c.x) + int(x3.y) * int(w3c.y) + int(x3.z) * int(w3c.z) + int(x3.w) * int(w3c.w);
  }
  sum = simd_sum(sum);
  if (lane == 0u) sg_sums[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return sg_sums[0] + sg_sums[1] + sg_sums[2] + sg_sums[3];
}

// Load-time packer: Grid {padded_output / 16, 1, 1}, Threads {128, 1, 1} (4 SGs, 4 rows/SG).
kernel void plain8_shadow_q4_pack(device const int8_t *w0 [[buffer(0)]], device const float *meta [[buffer(1)]],
                                  device uchar *q4_codes [[buffer(2)]], device half2 *q4_sb [[buffer(3)]],
                                  device float *err_norm [[buffer(4)]], constant Plain8ShadowPackParams &p [[buffer(5)]],
                                  uint tile16 [[threadgroup_position_in_grid]],
                                  ushort lane [[thread_index_in_simdgroup]],
                                  ushort sg [[simdgroup_index_in_threadgroup]]) {
  const uint ng64 = p.input_size / PLAIN8_SHADOW_GROUP;
  const uint scale_stride = p.plane_input_size / 256u;
  for (uint r = uint(sg); r < 16u; r += 4u) {
    const uint v = tile16 * 16u + r;
    if (v >= p.output_size) {
      for (uint g = 0u; g < ng64; ++g) {
        const ulong blk = ulong(tile16) * ng64 + g;
        q4_codes[blk * 512ul + ulong(r) * 32ul + lane] = 0u;
        if (lane == 0u) q4_sb[blk * 16ul + r] = half2(0.0h, 0.0h);
      }
      if (lane == 0u && v < p.padded_output) err_norm[v] = 0.0f;
      continue;
    }
    const float sb_v = meta[ulong(v) * scale_stride];
    device const int8_t *w_row = w0 + ulong(v) * p.plane_input_size;
    float e2 = 0.0f;
    float w2 = 0.0f;
    for (uint g = 0u; g < ng64; ++g) {
      const float a = float(w_row[g * 64u + lane]);
      const float b = float(w_row[g * 64u + lane + 32u]);
      const float wmin = simd_min(min(a, b));
      const float wmax = simd_max(max(a, b));
      const float s_raw = (wmax - wmin) * (1.0f / 15.0f);
      const float inv_s = (s_raw > 0.0f) ? (1.0f / s_raw) : 0.0f;
      const int q0 = clamp(int(rint((a - wmin) * inv_s)), 0, 15);
      const int q1 = clamp(int(rint((b - wmin) * inv_s)), 0, 15);
      const float err_sum = simd_sum((a - (float(q0) * s_raw + wmin)) + (b - (float(q1) * s_raw + wmin)));
      const float b_opt = wmin + err_sum * (1.0f / 64.0f);
      const half s_h = half(0.5f * s_raw);
      const half b_h = half(b_opt + 7.5f * s_raw);
      const ulong blk = ulong(tile16) * ng64 + g;
      q4_codes[blk * 512ul + ulong(r) * 32ul + lane] = uchar(q0 | (q1 << 4));
      if (lane == 0u) q4_sb[blk * 16ul + r] = half2(s_h, b_h);
      const float wh0 = fma(float(2 * q0 - 15), float(s_h), float(b_h));
      const float wh1 = fma(float(2 * q1 - 15), float(s_h), float(b_h));
      const float d0 = a - wh0;
      const float d1 = b - wh1;
      e2 += d0 * d0 + d1 * d1;
      w2 += a * a + b * b;
    }
    e2 = simd_sum(e2);
    w2 = simd_sum(w2);
    if (lane == 0u) {
      err_norm[v] =
          (isfinite(sb_v) && sb_v >= 0.0f) ? ((sqrt(e2) * 1.002f + 2e-4f * sqrt(w2) + 1e-3f) * sb_v) : INFINITY;
    }
  }
}

// Stage 0a: Fused PLAIN8 quantize + exact x_norm[r], x_sum64[r, g] + packed/control init (replaces quantize + init).
// Grid {rows, 1, 1}, Threads {128, 1, 1}.
kernel void plain8_quantize_rows_shadow_stats(
    device const bfloat *input [[buffer(0)]], device int8_t *out_codes [[buffer(1)]],
    device float *out_scales [[buffer(2)]], device uchar *scratch [[buffer(3)]],
    constant Plain8ShadowParams &p [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
  if (row >= p.rows) return;
  device ulong *packed = reinterpret_cast<device ulong *>(scratch);
  if (tid < p.shards) packed[ulong(row) * p.shards + tid] = 0ull;
  if (row == 0u && tid == 0u) {
    device Plain8ShadowControl *ctrl = reinterpret_cast<device Plain8ShadowControl *>(scratch + p.off_ctrl);
    ctrl->rerank_grid[0] = 0u;
    ctrl->rerank_grid[1] = 1u;
    ctrl->rerank_grid[2] = 1u;
    ctrl->fallback_grid[0] = 0u;
    ctrl->fallback_grid[1] = 1u;
    ctrl->fallback_grid[2] = 1u;
    ctrl->cand_count = 0u;
    ctrl->overflow_flag = 0u;
  }

  device float *x_norm = reinterpret_cast<device float *>(scratch + p.off_stats);
  device float *x_sum64 = x_norm + PLAIN8_SHADOW_MAX_ROWS;
  const uint K = p.input_size;
  const uint ng64 = K / PLAIN8_SHADOW_GROUP;
  const uint half_sg = uint(lane) >> 4u;
  const uint in16 = uint(lane) & 15u;
  const uint half_id = uint(sg) * 2u + half_sg;

  device const bfloat4 *in4 = reinterpret_cast<device const bfloat4 *>(input + ulong(row) * K);
  device char4 *out4 = reinterpret_cast<device char4 *>(out_codes + ulong(row) * K);
  threadgroup float sg_max[4];
  threadgroup uint sg_fin[4];
  threadgroup float sg_q2[4];

  if (K == 2048u) {
    float4 xs[4];
    float amax = 0.0f;
    uint fin = 1u;
#pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
      const uint g = i * 8u + half_id;
      const float4 x = float4(in4[g * 16u + in16]);
      xs[i] = x;
      if (!isfinite(x.x) || !isfinite(x.y) || !isfinite(x.z) || !isfinite(x.w)) fin = 0u;
      amax = max(amax, max(max(fabs(x.x), fabs(x.y)), max(fabs(x.z), fabs(x.w))));
    }
    amax = simd_max(amax);
    fin = simd_and(fin);
    if (lane == 0u) {
      sg_max[sg] = amax;
      sg_fin[sg] = fin;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float row_max = max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3]));
    const bool row_fin = (sg_fin[0] & sg_fin[1] & sg_fin[2] & sg_fin[3]) != 0u;
    const float scale = row_fin ? (row_max / 127.0f) : NAN;
    const float inv = (row_fin && row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
    if (tid == 0u) out_scales[row] = scale;

    float q2_sum = 0.0f;
#pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
      const uint g = i * 8u + half_id;
      const float4 q = clamp(rint(xs[i] * inv), float4(-127.0f), float4(127.0f));
      const int4 qi(int(q.x), int(q.y), int(q.z), int(q.w));
      out4[g * 16u + in16] = char4(qi.x, qi.y, qi.z, qi.w);
      q2_sum += float(qi.x * qi.x + qi.y * qi.y + qi.z * qi.z + qi.w * qi.w);
      int gsum = (qi.x + qi.y) + (qi.z + qi.w);
      gsum += simd_shuffle_xor(gsum, 1);
      gsum += simd_shuffle_xor(gsum, 2);
      gsum += simd_shuffle_xor(gsum, 4);
      gsum += simd_shuffle_xor(gsum, 8);
      if (in16 == 0u) x_sum64[ulong(row) * PLAIN8_SHADOW_MAX_GROUPS + g] = float(gsum);
    }
    q2_sum = simd_sum(q2_sum);
    if (lane == 0u) sg_q2[sg] = q2_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      const float tot = sg_q2[0] + sg_q2[1] + sg_q2[2] + sg_q2[3];
      x_norm[row] = (row_fin && scale > 0.0f && tot > 0.0f) ? (sqrt(tot) * scale) : NAN;
    }
    return;
  }

  float amax = 0.0f;
  uint fin = 1u;
  for (uint g = half_id; g < ng64; g += 8u) {
    const float4 x = float4(in4[g * 16u + in16]);
    if (!isfinite(x.x) || !isfinite(x.y) || !isfinite(x.z) || !isfinite(x.w)) fin = 0u;
    amax = max(amax, max(max(fabs(x.x), fabs(x.y)), max(fabs(x.z), fabs(x.w))));
  }
  amax = simd_max(amax);
  fin = simd_and(fin);
  if (lane == 0u) {
    sg_max[sg] = amax;
    sg_fin[sg] = fin;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float row_max = max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3]));
  const bool row_fin = (sg_fin[0] & sg_fin[1] & sg_fin[2] & sg_fin[3]) != 0u;
  const float scale = row_fin ? (row_max / 127.0f) : NAN;
  const float inv = (row_fin && row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
  if (tid == 0u) out_scales[row] = scale;

  float q2_sum = 0.0f;
  for (uint g = half_id; g < ng64; g += 8u) {
    const float4 q = clamp(rint(float4(in4[g * 16u + in16]) * inv), float4(-127.0f), float4(127.0f));
    const int4 qi(int(q.x), int(q.y), int(q.z), int(q.w));
    out4[g * 16u + in16] = char4(qi.x, qi.y, qi.z, qi.w);
    q2_sum += float(qi.x * qi.x + qi.y * qi.y + qi.z * qi.z + qi.w * qi.w);
    int gsum = (qi.x + qi.y) + (qi.z + qi.w);
    gsum += simd_shuffle_xor(gsum, 1);
    gsum += simd_shuffle_xor(gsum, 2);
    gsum += simd_shuffle_xor(gsum, 4);
    gsum += simd_shuffle_xor(gsum, 8);
    if (in16 == 0u) x_sum64[ulong(row) * PLAIN8_SHADOW_MAX_GROUPS + g] = float(gsum);
  }
  q2_sum = simd_sum(q2_sum);
  if (lane == 0u) sg_q2[sg] = q2_sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    const float tot = sg_q2[0] + sg_q2[1] + sg_q2[2] + sg_q2[3];
    x_norm[row] = (row_fin && scale > 0.0f && tot > 0.0f) ? (sqrt(tot) * scale) : NAN;
  }
}

// Stage 0b: Stats + init when PLAIN8 codes/scales are already prepared.
kernel void plain8_shadow_prep_from_q8(
    device const int8_t *codes [[buffer(0)]], device const float *scales [[buffer(1)]],
    device uchar *scratch [[buffer(2)]], constant Plain8ShadowParams &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
  if (row >= p.rows) return;
  device ulong *packed = reinterpret_cast<device ulong *>(scratch);
  if (tid < p.shards) packed[ulong(row) * p.shards + tid] = 0ull;
  if (row == 0u && tid == 0u) {
    device Plain8ShadowControl *ctrl = reinterpret_cast<device Plain8ShadowControl *>(scratch + p.off_ctrl);
    ctrl->rerank_grid[0] = 0u;
    ctrl->rerank_grid[1] = 1u;
    ctrl->rerank_grid[2] = 1u;
    ctrl->fallback_grid[0] = 0u;
    ctrl->fallback_grid[1] = 1u;
    ctrl->fallback_grid[2] = 1u;
    ctrl->cand_count = 0u;
    ctrl->overflow_flag = 0u;
  }
  device float *x_norm = reinterpret_cast<device float *>(scratch + p.off_stats);
  device float *x_sum64 = x_norm + PLAIN8_SHADOW_MAX_ROWS;
  const uint ng64 = p.input_size / PLAIN8_SHADOW_GROUP;
  const uint half_sg = uint(lane) >> 4u;
  const uint in16 = uint(lane) & 15u;
  const uint half_id = uint(sg) * 2u + half_sg;
  device const char4 *c4 = reinterpret_cast<device const char4 *>(codes + ulong(row) * p.input_size);
  threadgroup float sg_q2[4];
  float q2_sum = 0.0f;
  for (uint g = half_id; g < ng64; g += 8u) {
    const char4 q = c4[g * 16u + in16];
    const int4 qi(int(q.x), int(q.y), int(q.z), int(q.w));
    q2_sum += float(qi.x * qi.x + qi.y * qi.y + qi.z * qi.z + qi.w * qi.w);
    int gsum = (qi.x + qi.y) + (qi.z + qi.w);
    gsum += simd_shuffle_xor(gsum, 1);
    gsum += simd_shuffle_xor(gsum, 2);
    gsum += simd_shuffle_xor(gsum, 4);
    gsum += simd_shuffle_xor(gsum, 8);
    if (in16 == 0u) x_sum64[ulong(row) * PLAIN8_SHADOW_MAX_GROUPS + g] = float(gsum);
  }
  q2_sum = simd_sum(q2_sum);
  if (lane == 0u) sg_q2[sg] = q2_sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    const float sc = scales[row];
    const float tot = sg_q2[0] + sg_q2[1] + sg_q2[2] + sg_q2[3];
    x_norm[row] = (isfinite(sc) && sc > 0.0f && tot > 0.0f) ? (sqrt(tot) * sc) : NAN;
  }
}

// Stage 1: Lean 4-SG (128T) Apple10 INT8 NAX Q4-G64 Shadow Scan (1.77x less DRAM, 0 cross-SG barriers in K loop!).
// Grid {num_tiles, 1, 1}, Threads {128, 1, 1}. Each TG covers 64 vocab columns (4 SGs x 16 rows/SG).
template <uint BM>
inline void plain8_shadow_q4_scan_impl(
    device int8_t *codes, device const float *sa, device const uchar *q4_codes, device const half2 *q4_sb,
    device const float *meta, device const float *err_norm, device uchar *scratch, constant Plain8ShadowParams &p,
    uint tid_x, uint local_tid, ushort lane, ushort sg, threadgroup uint4 *tg_sram, threadgroup half2 *sb_sg_all,
    threadgroup float *meta_tg, threadgroup float *err_tg, threadgroup float *sa_tg, threadgroup float *xnorm_tg) {
  constexpr uint W_STRIDE = 80u;
  constexpr uint kTileM = (BM == 8u) ? 8u : 16u;
  const uint c0 = tid_x * PLAIN8_SHADOW_TILE_COLS;
  const uint V = p.output_size;
  if (c0 >= V) return;
  const uint live_m = p.rows;
  const uint K = p.input_size;
  const uint ng64 = K / PLAIN8_SHADOW_GROUP;
  const uint scale_stride = p.plane_input_size / 256u;

  device const float *x_norm = reinterpret_cast<device const float *>(scratch + p.off_stats);
  device const float *x_sum64 = x_norm + PLAIN8_SHADOW_MAX_ROWS;
  device Plain8ShadowTile *tile_out = reinterpret_cast<device Plain8ShadowTile *>(scratch + p.off_tiles);

  if (local_tid < 64u) {
    const uint v = c0 + local_tid;
    meta_tg[local_tid] = (v < V) ? meta[ulong(v) * scale_stride] : 0.0f;
    err_tg[local_tid] = (v < V) ? err_norm[v] : 0.0f;
  }
  if (local_tid < live_m) {
    sa_tg[local_tid] = sa[local_tid];
    xnorm_tg[local_tid] = x_norm[local_tid];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  threadgroup int8_t *w_sg = reinterpret_cast<threadgroup int8_t *>(tg_sram) + uint(sg) * (16u * W_STRIDE);
  threadgroup half2 *sb_sg = sb_sg_all + uint(sg) * 16u;
  const uint tile16 = tid_x * 4u + uint(sg);
  const uint row_in_sg = uint(lane) >> 1u;
  const uint half_k = uint(lane) & 1u;
  threadgroup int8_t *w_dst_lo = w_sg + row_in_sg * W_STRIDE + half_k * 16u;
  threadgroup int8_t *w_dst_hi = w_dst_lo + 32u;

  tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline> mB(
      w_sg, dextents<int, 2>{64, 16}, array<int, 2>{1, int(W_STRIDE)});
  constexpr auto desc =
      matmul2d_descriptor(kTileM, 16, 64, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;

  const uint rows0 = min(live_m, kTileM);
  const uint rows1 = (BM == 32u && live_m > 16u) ? (live_m - 16u) : 0u;
  auto mA_ref = tensor(codes, dextents<int, 2>{64, int(rows0)}, array<int, 2>{1, int(K)});
  auto ct_d = op.template get_destination_cooperative_tensor<decltype(mA_ref), decltype(mB), int32_t>();

  // Alias tg_sram (5,120 B) to sh_tg[16 * 64] (4,096 B) and reduce each row into 16B Plain8ShadowTile.
  threadgroup float *sh_tg = reinterpret_cast<threadgroup float *>(tg_sram);
  auto emit_half = [&](thread auto &acc_ref, uint r_base, uint sub_m) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort e = 0; e < acc_ref.get_capacity(); ++e) {
      if (!acc_ref.is_valid_element(e)) continue;
      const auto idx = acc_ref.get_multidimensional_index(e);
      const uint lr = uint(idx[1]), lc = uint(idx[0]);
      if (lr < sub_m) {
        const uint col64 = uint(sg) * 16u + lc;
        const uint v = c0 + col64;
        sh_tg[lr * 64u + col64] = (v < V) ? (acc_ref[e] * sa_tg[r_base + lr] * meta_tg[col64]) : -INFINITY;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint a = uint(lane);
    const uint b = uint(lane) + 32u;
    const bool va = (c0 + a) < V;
    const bool vb = (c0 + b) < V;
    const float ea = err_tg[a];
    const float eb = err_tg[b];
    for (uint lr = uint(sg); lr < sub_m; lr += 4u) {
      const float xn = xnorm_tg[r_base + lr];
      const float sh_a = sh_tg[lr * 64u + a];
      const float sh_b = sh_tg[lr * 64u + b];
      const bool bad_a = va && (!isfinite(sh_a) || !isfinite(ea));
      const bool bad_b = vb && (!isfinite(sh_b) || !isfinite(eb));
      const float ub_a = va ? (bad_a ? INFINITY : (sh_a + ea * xn)) : -INFINITY;
      const float ub_b = vb ? (bad_b ? INFINITY : (sh_b + eb * xn)) : -INFINITY;

      const float sh_m = (sh_a >= sh_b) ? sh_a : sh_b;
      const uint sh_i = (sh_a >= sh_b) ? a : b;
      const float best_sh = simd_max(sh_m);
      uint best_sh_local = simd_min((sh_m == best_sh) ? sh_i : 64u);
      if (best_sh_local >= 64u) best_sh_local = 0u;

      const float ub_m = (ub_a >= ub_b) ? ub_a : ub_b;
      const uint ub_i = (ub_a >= ub_b) ? a : b;
      const float best_ub = simd_max(ub_m);
      uint best_ub_local = simd_min((ub_m == best_ub) ? ub_i : 64u);
      if (best_ub_local >= 64u) best_ub_local = 0u;

      const float ub_a2 = (a == best_ub_local) ? -INFINITY : ub_a;
      const float ub_b2 = (b == best_ub_local) ? -INFINITY : ub_b;
      const float second_ub = simd_max(max(ub_a2, ub_b2));
      const bool any_bad = simd_any(bad_a || bad_b);

      if (lane == 0u) {
        Plain8ShadowTile out_t;
        out_t.best_sh = best_sh;
        out_t.best_ub = any_bad ? INFINITY : best_ub;
        out_t.second_ub = any_bad ? INFINITY : second_ub;
        out_t.packed = best_sh_local | (best_ub_local << 8u);
        tile_out[ulong(r_base + lr) * p.num_tiles + tid_x] = out_t;
      }
    }
  };

  if constexpr (BM <= 16u) {
    auto acc0 = op.template get_destination_cooperative_tensor<decltype(mA_ref), decltype(mB), float>();
    for (ushort e = 0; e < acc0.get_capacity(); ++e) acc0[e] = 0.0f;
    for (uint g = 0u; g < ng64; ++g) {
      const ulong blk = ulong(tile16) * ng64 + g;
      const uint4 raw =
          *reinterpret_cast<device const uint4 *>(q4_codes + blk * 512ul + ulong(row_in_sg) * 32ul + half_k * 16u);
      const uint4 lo = (((raw & 0x0F0F0F0Fu) << 1u) + 0x71717171u) ^ 0x80808080u;
      const uint4 hi = ((((raw >> 4u) & 0x0F0F0F0Fu) << 1u) + 0x71717171u) ^ 0x80808080u;
      *reinterpret_cast<threadgroup uint4 *>(w_dst_lo) = lo;
      *reinterpret_cast<threadgroup uint4 *>(w_dst_hi) = hi;
      if (half_k == 0u) sb_sg[row_in_sg] = q4_sb[blk * 16ul + row_in_sg];
      simdgroup_barrier(mem_flags::mem_threadgroup);

      auto mA0 = tensor(codes + g * 64u, dextents<int, 2>{64, int(rows0)}, array<int, 2>{1, int(K)});
      op.run(mA0, mB, ct_d);
      for (ushort e = 0; e < ct_d.get_capacity(); ++e) {
        if (!ct_d.is_valid_element(e)) continue;
        const auto idx = ct_d.get_multidimensional_index(e);
        const uint lr = uint(idx[1]), lc = uint(idx[0]);
        if (lr < rows0) {
          const half2 sb = sb_sg[lc];
          const float xsum = x_sum64[ulong(lr) * PLAIN8_SHADOW_MAX_GROUPS + g];
          acc0[e] = fma(float(ct_d[e]), float(sb.x), fma(xsum, float(sb.y), acc0[e]));
        }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    emit_half(acc0, 0u, rows0);
  } else {
    auto acc0 = op.template get_destination_cooperative_tensor<decltype(mA_ref), decltype(mB), float>();
    auto acc1 = op.template get_destination_cooperative_tensor<decltype(mA_ref), decltype(mB), float>();
    for (ushort e = 0; e < acc0.get_capacity(); ++e) {
      acc0[e] = 0.0f;
      acc1[e] = 0.0f;
    }
    for (uint g = 0u; g < ng64; ++g) {
      const ulong blk = ulong(tile16) * ng64 + g;
      const uint4 raw =
          *reinterpret_cast<device const uint4 *>(q4_codes + blk * 512ul + ulong(row_in_sg) * 32ul + half_k * 16u);
      const uint4 lo = (((raw & 0x0F0F0F0Fu) << 1u) + 0x71717171u) ^ 0x80808080u;
      const uint4 hi = ((((raw >> 4u) & 0x0F0F0F0Fu) << 1u) + 0x71717171u) ^ 0x80808080u;
      *reinterpret_cast<threadgroup uint4 *>(w_dst_lo) = lo;
      *reinterpret_cast<threadgroup uint4 *>(w_dst_hi) = hi;
      if (half_k == 0u) sb_sg[row_in_sg] = q4_sb[blk * 16ul + row_in_sg];
      simdgroup_barrier(mem_flags::mem_threadgroup);

      auto mA0 = tensor(codes + g * 64u, dextents<int, 2>{64, int(rows0)}, array<int, 2>{1, int(K)});
      op.run(mA0, mB, ct_d);
      for (ushort e = 0; e < ct_d.get_capacity(); ++e) {
        if (!ct_d.is_valid_element(e)) continue;
        const auto idx = ct_d.get_multidimensional_index(e);
        const uint lr = uint(idx[1]), lc = uint(idx[0]);
        if (lr < rows0) {
          const half2 sb = sb_sg[lc];
          const float xsum = x_sum64[ulong(lr) * PLAIN8_SHADOW_MAX_GROUPS + g];
          acc0[e] = fma(float(ct_d[e]), float(sb.x), fma(xsum, float(sb.y), acc0[e]));
        }
      }
      if (rows1 > 0u) {
        auto mA1 =
            tensor(codes + 16ul * K + g * 64u, dextents<int, 2>{64, int(rows1)}, array<int, 2>{1, int(K)});
        op.run(mA1, mB, ct_d);
        for (ushort e = 0; e < ct_d.get_capacity(); ++e) {
          if (!ct_d.is_valid_element(e)) continue;
          const auto idx = ct_d.get_multidimensional_index(e);
          const uint lr = uint(idx[1]), lc = uint(idx[0]);
          if (lr < rows1) {
            const half2 sb = sb_sg[lc];
            const float xsum = x_sum64[ulong(16u + lr) * PLAIN8_SHADOW_MAX_GROUPS + g];
            acc1[e] = fma(float(ct_d[e]), float(sb.x), fma(xsum, float(sb.y), acc1[e]));
          }
        }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    emit_half(acc0, 0u, rows0);
    if (rows1 > 0u) emit_half(acc1, 16u, rows1);
  }
}

#define PLAIN8_SHADOW_SCAN_ENTRY(BM)                                                                                    \
  kernel void plain8_shadow_q4_scan_m##BM(                                                                              \
      device int8_t *codes [[buffer(0)]], device const float *sa [[buffer(1)]],                                         \
      device const uchar *q4_codes [[buffer(2)]], device const half2 *q4_sb [[buffer(3)]],                              \
      device const float *meta [[buffer(4)]], device const float *err_norm [[buffer(5)]],                               \
      device uchar *scratch [[buffer(6)]], constant Plain8ShadowParams &p [[buffer(7)]],                                \
      uint tid_x [[threadgroup_position_in_grid]], uint local_tid [[thread_index_in_threadgroup]],                      \
      ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {                        \
    threadgroup uint4 tg_sram[4u * 16u * 5u];                                                                           \
    threadgroup half2 sb_sg_all[64u];                                                                                   \
    threadgroup float meta_tg[64u];                                                                                     \
    threadgroup float err_tg[64u];                                                                                      \
    threadgroup float sa_tg[BM];                                                                                        \
    threadgroup float xnorm_tg[BM];                                                                                     \
    plain8_shadow_q4_scan_impl<BM>(codes, sa, q4_codes, q4_sb, meta, err_norm, scratch, p, tid_x, local_tid, lane, sg,  \
                                   tg_sram, sb_sg_all, meta_tg, err_tg, sa_tg, xnorm_tg);                               \
  }
PLAIN8_SHADOW_SCAN_ENTRY(8)
PLAIN8_SHADOW_SCAN_ENTRY(16)
PLAIN8_SHADOW_SCAN_ENTRY(32)
#undef PLAIN8_SHADOW_SCAN_ENTRY

// Stage 2: Find shadow argmax v0 (& ub argmax v_ub), evaluate exact PLAIN8 for error-free lower bound exact_lb,
// and emit only surviving candidates (0 candidates in common case -> Stage 4 & 5 become 0-TG no-ops!).
// Grid {rows, 1, 1}, Threads {128, 1, 1}.
kernel void plain8_shadow_select_and_verify(
    device const int8_t *codes [[buffer(0)]], device const float *sa [[buffer(1)]],
    device const int8_t *w0 [[buffer(2)]], device const float *meta [[buffer(3)]],
    device uchar *scratch [[buffer(4)]], constant Plain8ShadowParams &p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
  if (row >= p.rows) return;
  device Plain8ShadowControl *ctrl = reinterpret_cast<device Plain8ShadowControl *>(scratch + p.off_ctrl);
  device atomic_uint *cand_count_a = reinterpret_cast<device atomic_uint *>(&ctrl->cand_count);
  device atomic_uint *overflow_a = reinterpret_cast<device atomic_uint *>(&ctrl->overflow_flag);
  device const float *x_norm = reinterpret_cast<device const float *>(scratch + p.off_stats);

  const float xn = x_norm[row];
  const float sav = sa[row];
  if (!isfinite(xn) || xn <= 0.0f || !isfinite(sav) || sav <= 0.0f) {
    if (tid == 0u) atomic_store_explicit(overflow_a, 1u, memory_order_relaxed);
    return;
  }

  device const Plain8ShadowTile *tiles =
      reinterpret_cast<device const Plain8ShadowTile *>(scratch + p.off_tiles) + ulong(row) * p.num_tiles;
  const uint num_tiles = p.num_tiles;
  const uint V = p.output_size;

  float my_sh = -INFINITY;
  uint my_sh_v = 0xFFFFFFFFu;
  float my_ub = -INFINITY;
  uint my_ub_v = 0xFFFFFFFFu;
  uint my_bad = 0u;
  for (uint t = tid; t < num_tiles; t += 128u) {
    const Plain8ShadowTile tile = tiles[t];
    if (!isfinite(tile.best_ub)) my_bad = 1u;
    const uint sh_v = t * 64u + (tile.packed & 0xFFu);
    const uint ub_v = t * 64u + ((tile.packed >> 8u) & 0xFFu);
    if (sh_v < V && (tile.best_sh > my_sh || (tile.best_sh == my_sh && sh_v < my_sh_v))) {
      my_sh = tile.best_sh;
      my_sh_v = sh_v;
    }
    if (ub_v < V && (tile.best_ub > my_ub || (tile.best_ub == my_ub && ub_v < my_ub_v))) {
      my_ub = tile.best_ub;
      my_ub_v = ub_v;
    }
  }

  threadgroup float tg_sh[4], tg_ub[4];
  threadgroup uint tg_sh_v[4], tg_ub_v[4], tg_bad[4];
  threadgroup int tg_sums[4];
  threadgroup uint tg_state[3]; // [0]=v0, [1]=vub, [2]=fail
  threadgroup float tg_exact_lb[1];

  const float sg_sh = simd_max(my_sh);
  const uint sg_sh_v = simd_min((my_sh == sg_sh) ? my_sh_v : 0xFFFFFFFFu);
  const float sg_ub = simd_max(my_ub);
  const uint sg_ub_v = simd_min((my_ub == sg_ub) ? my_ub_v : 0xFFFFFFFFu);
  const uint sg_bad = simd_or(my_bad);
  if (lane == 0u) {
    tg_sh[sg] = sg_sh;
    tg_sh_v[sg] = sg_sh_v;
    tg_ub[sg] = sg_ub;
    tg_ub_v[sg] = sg_ub_v;
    tg_bad[sg] = sg_bad;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    const uint any_bad = tg_bad[0] | tg_bad[1] | tg_bad[2] | tg_bad[3];
    float bsh = -INFINITY, bub = -INFINITY;
    uint v0 = 0xFFFFFFFFu, vub = 0xFFFFFFFFu;
    for (uint g = 0u; g < 4u; ++g) {
      if (tg_sh_v[g] < V && (tg_sh[g] > bsh || (tg_sh[g] == bsh && tg_sh_v[g] < v0))) {
        bsh = tg_sh[g];
        v0 = tg_sh_v[g];
      }
      if (tg_ub_v[g] < V && (tg_ub[g] > bub || (tg_ub[g] == bub && tg_ub_v[g] < vub))) {
        bub = tg_ub[g];
        vub = tg_ub_v[g];
      }
    }
    tg_state[0] = v0;
    tg_state[1] = vub;
    tg_state[2] = (any_bad != 0u || v0 >= V || vub >= V || !isfinite(bsh)) ? 1u : 0u;
    if (tg_state[2] != 0u) atomic_store_explicit(overflow_a, 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tg_state[2] != 0u) return;

  const uint v0 = tg_state[0];
  const uint vub = tg_state[1];
  const uint scale_stride = p.plane_input_size / 256u;
  device const int8_t *x_row = codes + ulong(row) * p.input_size;
  const int dot0 =
      plain8_exact_dot_128(x_row, w0 + ulong(v0) * p.plane_input_size, p.input_size, tid, lane, sg, tg_sums);
  const float exact0 = plain8_scale_logit(dot0, sav, meta[ulong(v0) * scale_stride]);
  float exact1 = exact0;
  if (vub != v0) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int dot1 =
        plain8_exact_dot_128(x_row, w0 + ulong(vub) * p.plane_input_size, p.input_size, tid, lane, sg, tg_sums);
    exact1 = plain8_scale_logit(dot1, sav, meta[ulong(vub) * scale_stride]);
  }
  if (tid == 0u) {
    if (!isfinite(exact0) || !isfinite(exact1)) {
      tg_state[2] = 1u;
      atomic_store_explicit(overflow_a, 1u, memory_order_relaxed);
    } else {
      const uint ord0 = plain8_ordered_float(exact0);
      const ulong key0 = (ulong(ord0) << 32) | ulong(~v0);
      ulong best_key = key0;
      if (vub != v0) {
        const uint ord1 = plain8_ordered_float(exact1);
        const ulong key1 = (ulong(ord1) << 32) | ulong(~vub);
        if (key1 > best_key) best_key = key1;
      }
      device ulong *packed = reinterpret_cast<device ulong *>(scratch);
      packed[ulong(row) * p.shards] = best_key;
      tg_exact_lb[0] = max(exact0, exact1);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tg_state[2] != 0u) return;

  const float exact_lb = tg_exact_lb[0];
  device uint2 *cands = reinterpret_cast<device uint2 *>(scratch + p.off_cands);
  for (uint t = tid; t < num_tiles; t += 128u) {
    const Plain8ShadowTile tile = tiles[t];
    if (tile.best_ub >= exact_lb) {
      if (tile.second_ub >= exact_lb) {
        const uint slot = atomic_fetch_add_explicit(cand_count_a, 1u, memory_order_relaxed);
        if (slot < PLAIN8_SHADOW_MAX_CANDS)
          cands[slot] = uint2((row << 1u) | 1u, t);
        else
          atomic_store_explicit(overflow_a, 1u, memory_order_relaxed);
      } else {
        const uint v = t * 64u + ((tile.packed >> 8u) & 0xFFu);
        if (v < V && v != v0 && v != vub) {
          const uint slot = atomic_fetch_add_explicit(cand_count_a, 1u, memory_order_relaxed);
          if (slot < PLAIN8_SHADOW_MAX_CANDS)
            cands[slot] = uint2(row << 1u, v);
          else
            atomic_store_explicit(overflow_a, 1u, memory_order_relaxed);
        }
      }
    }
  }
}

// Stage 3: Populate indirect grids (0-TG no-op when verified exact; full exact PLAIN8 fallback on overflow).
// Grid {1, 1, 1}, Threads {32, 1, 1}.
kernel void plain8_shadow_finalize_indirect(device uchar *scratch [[buffer(0)]],
                                            constant Plain8ShadowParams &p [[buffer(1)]],
                                            uint tid [[thread_index_in_threadgroup]]) {
  device Plain8ShadowControl *ctrl = reinterpret_cast<device Plain8ShadowControl *>(scratch + p.off_ctrl);
  const uint count = ctrl->cand_count;
  const bool overflow = (ctrl->overflow_flag != 0u) || (count > PLAIN8_SHADOW_MAX_CANDS);
  if (overflow) {
    device ulong *packed = reinterpret_cast<device ulong *>(scratch);
    const uint total = p.rows * p.shards;
    for (uint i = tid; i < total; i += 32u) packed[i] = 0ull;
    if (tid == 0u) {
      ctrl->rerank_grid[0] = 0u;
      ctrl->rerank_grid[1] = 1u;
      ctrl->rerank_grid[2] = 1u;
      ctrl->fallback_grid[0] = p.fallback_grid_x;
      ctrl->fallback_grid[1] = p.fallback_grid_y;
      ctrl->fallback_grid[2] = 1u;
    }
  } else if (tid == 0u) {
    ctrl->rerank_grid[0] = count;
    ctrl->rerank_grid[1] = 1u;
    ctrl->rerank_grid[2] = 1u;
    ctrl->fallback_grid[0] = 0u;
    ctrl->fallback_grid[1] = 1u;
    ctrl->fallback_grid[2] = 1u;
  }
}

// Stage 4: Indirect exact PLAIN8 int32 rerank of only surviving rows / 64-col tiles.
// Grid = IndirectGrid(ctrl->rerank_grid), Threads {128, 1, 1}.
kernel void plain8_shadow_rerank_exact(
    device const int8_t *codes [[buffer(0)]], device const float *sa [[buffer(1)]],
    device const int8_t *w0 [[buffer(2)]], device const float *meta [[buffer(3)]],
    device uchar *scratch [[buffer(4)]], constant Plain8ShadowParams &p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
  device const uint2 *cands = reinterpret_cast<device const uint2 *>(scratch + p.off_cands);
  const uint2 entry = cands[tg_id];
  const uint row = entry.x >> 1u;
  const bool is_tile = (entry.x & 1u) != 0u;
  const uint scale_stride = p.plane_input_size / 256u;
  const float sav = sa[row];
  device const int8_t *x_row = codes + ulong(row) * p.input_size;
  device atomic_ulong *packed = reinterpret_cast<device atomic_ulong *>(scratch);
  const ulong slot = ulong(row) * p.shards;

  if (!is_tile) {
    const uint v = entry.y;
    threadgroup int sg_sums[4];
    const int dot =
        plain8_exact_dot_128(x_row, w0 + ulong(v) * p.plane_input_size, p.input_size, tid, lane, sg, sg_sums);
    if (tid == 0u) {
      const float val = plain8_scale_logit(dot, sav, meta[ulong(v) * scale_stride]);
      const uint ord = plain8_ordered_float(val);
      if (ord != 0u) {
        const ulong key = (ulong(ord) << 32) | ulong(~v);
        atomic_max_explicit(packed + slot, key, memory_order_relaxed);
      }
    }
    return;
  }

  // Full 64-col tile exact rerank: 4 SGs each handle 16 vocab rows (32 lanes/row, zero TG barriers!).
  const uint v_base = entry.y * 64u;
  const uint V = p.output_size;
  ulong best_key = 0ull;
  for (uint j = uint(sg); j < 64u; j += 4u) {
    const uint v = v_base + j;
    if (v >= V) continue;
    device const int8_t *w_row = w0 + ulong(v) * p.plane_input_size;
    int sum = 0;
    for (uint k = uint(lane) * 16u; k < p.input_size; k += 32u * 16u) {
      const uint4 xv = *reinterpret_cast<device const uint4 *>(x_row + k);
      const uint4 wv = *reinterpret_cast<device const uint4 *>(w_row + k);
      const char4 x0 = as_type<char4>(xv.x), w0c = as_type<char4>(wv.x);
      const char4 x1 = as_type<char4>(xv.y), w1c = as_type<char4>(wv.y);
      const char4 x2 = as_type<char4>(xv.z), w2c = as_type<char4>(wv.z);
      const char4 x3 = as_type<char4>(xv.w), w3c = as_type<char4>(wv.w);
      sum += int(x0.x) * int(w0c.x) + int(x0.y) * int(w0c.y) + int(x0.z) * int(w0c.z) + int(x0.w) * int(w0c.w) +
             int(x1.x) * int(w1c.x) + int(x1.y) * int(w1c.y) + int(x1.z) * int(w1c.z) + int(x1.w) * int(w1c.w) +
             int(x2.x) * int(w2c.x) + int(x2.y) * int(w2c.y) + int(x2.z) * int(w2c.z) + int(x2.w) * int(w2c.w) +
             int(x3.x) * int(w3c.x) + int(x3.y) * int(w3c.y) + int(x3.z) * int(w3c.z) + int(x3.w) * int(w3c.w);
    }
    sum = simd_sum(sum);
    if (lane == 0u) {
      const float val = plain8_scale_logit(sum, sav, meta[ulong(v) * scale_stride]);
      const uint ord = plain8_ordered_float(val);
      if (ord != 0u) {
        const ulong key = (ulong(ord) << 32) | ulong(~v);
        if (key > best_key) best_key = key;
      }
    }
  }
  if (lane == 0u && best_key != 0ull) {
    atomic_max_explicit(packed + slot, best_key, memory_order_relaxed);
  }
}
