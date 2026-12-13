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

// ---- 3. Dense 1-Scale Full-K NAX GEMM (BM in {16, 32, 64, 128}, BN = 64, 4 SGs = 128 threads) ----
template <uint BM, GgufEpilogue Ep, bool Swizzled>
inline void plain8_gemm_impl(device int8_t *codes, device const float *sa, device int8_t *w0,
                             device const float *meta, device bfloat *output, device const bfloat *aux,
                             constant Plain8GemmParams &p, uint2 tid, uint local_tid,
                             threadgroup float *sb_tg, threadgroup float *sa_tg) {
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
    plain8_gemm_impl<BM, Ep, swiz>(codes, sa, w0, meta, output, aux, p, tid, local_tid, sb_tg, sa_tg);                  \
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

// ---- 3b. Dense 4-Quarter NAX GEMM (hyper.down 4x2048, out_proj/o_proj 4x1024; zero register spill!) ----
template <uint BM, uint SGs, GgufEpilogue Ep, bool Swizzled>
inline void plain8_gemm_s4_impl(device int8_t *codes, device const float *sa, device int8_t *w0,
                                device const float *meta, device bfloat *output, device const bfloat *aux,
                                constant Plain8GemmParams &p, uint2 tid, uint local_tid,
                                threadgroup float *sb_tg, threadgroup float *sa_tg) {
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
  auto mA0 = tensor(codes + ulong(r0) * p.input_size, dextents<int, 2>{int(k_q), int(live_m)},
                    array<int, 2>{1, int(p.input_size)});
  auto mB0 = tensor(w0 + ulong(c0) * p.plane_input_size, dextents<int, 2>{int(k_q), 64},
                    array<int, 2>{1, int(p.plane_input_size)});
  auto acc = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), int32_t>();
  auto sum = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(mB0), float>();
  for (ushort e = 0; e < sum.get_capacity(); ++e) sum[e] = 0.0f;

  for (uint q = 0u; q < 4u; ++q) {
    const uint k0 = q * k_q;
    auto mA = tensor(codes + ulong(r0) * p.input_size + k0, dextents<int, 2>{int(k_q), int(live_m)},
                     array<int, 2>{1, int(p.input_size)});
    auto mB = tensor(w0 + ulong(c0) * p.plane_input_size + k0, dextents<int, 2>{int(k_q), 64},
                     array<int, 2>{1, int(p.plane_input_size)});
    op.run(mA, mB, acc);
    for (ushort e = 0; e < acc.get_capacity(); ++e) {
      if (!acc.is_valid_element(e)) continue;
      const auto idx = acc.get_multidimensional_index(e);
      const uint lr = uint(idx[1]);
      if (lr < live_m) sum[e] += float(acc[e]) * sa_tg[lr * 4u + q];
    }
  }

  for (ushort e = 0; e < sum.get_capacity(); ++e) {
    if (!sum.is_valid_element(e)) continue;
    const auto idx = sum.get_multidimensional_index(e);
    const uint lr = uint(idx[1]), lc = uint(idx[0]);
    if (lr < live_m) {
      const ulong o = ulong(r0 + lr) * p.out_stride + p.out_offset + c0 + lc;
      output[o] = plain8_apply_epilogue<Ep>(sum[e] * sb_tg[lc], aux, o, p.extra);
    }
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
    plain8_gemm_s4_impl<BM, SGs, Ep, swiz>(codes, sa, w0, meta, output, aux, p, tid, local_tid, sb_tg, sa_tg);          \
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

// ---- 6. Fused Greedy Argmax LM Head (0-bit diff to FP32 argmax, zero logit DRAM write) ----
template <uint BM, bool Swizzled>
inline void plain8_argmax_impl(device int8_t *codes, device const float *sa, device int8_t *w0,
                               device const float *meta, device atomic_ulong *packed, constant Plain8GemmParams &p,
                               uint2 tid, uint local_tid, threadgroup float *sb_tg, threadgroup float *sa_tg,
                               threadgroup atomic_uint *tg_max_ord, threadgroup atomic_uint *tg_min_col) {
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
  for (uint i = local_tid; i < live_m; i += 128u) {
    sa_tg[i] = sa[r0 + i];
    atomic_store_explicit(&tg_max_ord[i], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_min_col[i], 0xFFFFFFFFu, memory_order_relaxed);
  }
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

  ulong hit_mask = 0ull;
  for (ushort e = 0; e < acc.get_capacity(); ++e) {
    if (!acc.is_valid_element(e)) continue;
    const auto idx = acc.get_multidimensional_index(e);
    const uint lr = uint(idx[1]), lc = uint(idx[0]);
    const uint col = p.out_offset + c0 + lc;
    if (lr < live_m && col < p.out_stride) {
      const float v = float(acc[e]) * sa_tg[lr] * sb_tg[lc];
      const uint u = as_type<uint>(v == 0.0f ? 0.0f : v);
      const uint ord = isnan(v) ? 0u : ((u & 0x80000000u) ? ~u : (u | 0x80000000u));
      if (ord != 0u) {
        const uint cur = atomic_load_explicit(&tg_max_ord[lr], memory_order_relaxed);
        if (ord >= cur) {
          if (ord > cur) atomic_fetch_max_explicit(&tg_max_ord[lr], ord, memory_order_relaxed);
          if (e < 64u) hit_mask |= (1ull << e);
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (acc.get_capacity() <= 64u) {
    while (hit_mask) {
      const ushort e = ushort(ctz(hit_mask));
      hit_mask &= hit_mask - 1ull;
      const auto idx = acc.get_multidimensional_index(e);
      const uint lr = uint(idx[1]), lc = uint(idx[0]);
      const uint col = p.out_offset + c0 + lc;
      const float v = float(acc[e]) * sa_tg[lr] * sb_tg[lc];
      const uint u = as_type<uint>(v == 0.0f ? 0.0f : v);
      const uint ord = isnan(v) ? 0u : ((u & 0x80000000u) ? ~u : (u | 0x80000000u));
      if (ord != 0u && ord == atomic_load_explicit(&tg_max_ord[lr], memory_order_relaxed)) {
        atomic_fetch_min_explicit(&tg_min_col[lr], col, memory_order_relaxed);
      }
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
        if (ord != 0u && ord == atomic_load_explicit(&tg_max_ord[lr], memory_order_relaxed)) {
          atomic_fetch_min_explicit(&tg_min_col[lr], col, memory_order_relaxed);
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint shard = (tile.x * SPLASH_TARGET_SAMPLING_SHARDS) / cols64;
  for (uint i = local_tid; i < live_m; i += 128u) {
    const uint ord = atomic_load_explicit(&tg_max_ord[i], memory_order_relaxed);
    const uint col = atomic_load_explicit(&tg_min_col[i], memory_order_relaxed);
    if (ord != 0u && col != 0xFFFFFFFFu) {
      const ulong key = (ulong(ord) << 32) | ulong(~col);
      const ulong slot = ulong(r0 + i) * SPLASH_TARGET_SAMPLING_SHARDS + shard;
      const uint cur_ord =
          atomic_load_explicit(reinterpret_cast<device const atomic_uint *>(packed + slot) + 1, memory_order_relaxed);
      if (ord >= cur_ord) atomic_max_explicit(packed + slot, key, memory_order_relaxed);
    }
  }
}

kernel void plain8_gemm_16x64_argmax(device int8_t *codes [[buffer(0)]], device const float *sa [[buffer(1)]],
                                     device int8_t *w0 [[buffer(2)]], device const float *meta [[buffer(3)]],
                                     device atomic_ulong *packed [[buffer(4)]], constant Plain8GemmParams &p [[buffer(5)]],
                                     uint2 tid [[threadgroup_position_in_grid]],
                                     uint local_tid [[thread_index_in_threadgroup]]) {
  threadgroup float sb_tg[64];
  threadgroup float sa_tg[16];
  threadgroup atomic_uint tg_max_ord[16];
  threadgroup atomic_uint tg_min_col[16];
  plain8_argmax_impl<16, false>(codes, sa, w0, meta, packed, p, tid, local_tid, sb_tg, sa_tg, tg_max_ord, tg_min_col);
}

kernel void plain8_gemm_128x64_argmax(device int8_t *codes [[buffer(0)]], device const float *sa [[buffer(1)]],
                                      device int8_t *w0 [[buffer(2)]], device const float *meta [[buffer(3)]],
                                      device atomic_ulong *packed [[buffer(4)]],
                                      constant Plain8GemmParams &p [[buffer(5)]],
                                      uint2 tid [[threadgroup_position_in_grid]],
                                      uint local_tid [[thread_index_in_threadgroup]]) {
  threadgroup float sb_tg[64];
  threadgroup float sa_tg[128];
  threadgroup atomic_uint tg_max_ord[128];
  threadgroup atomic_uint tg_min_col[128];
  plain8_argmax_impl<128, true>(codes, sa, w0, meta, packed, p, tid, local_tid, sb_tg, sa_tg, tg_max_ord, tg_min_col);
}

// ---- 7. Fused hyper.up + hyper_connection_mix (single barrier, compile-time K=256 fast path, 4-SG NAX) ----
template <uint BM, uint SGs, bool Swizzled>
inline void plain8_hmix_impl(device int8_t *codes, device const float *sa, device int8_t *w0,
                             device const float *meta, device bfloat *output, device const bfloat *normalized,
                             constant Plain8GemmParams &p, uint2 tid, uint local_tid,
                             threadgroup float *sa_tg, threadgroup float *sb_tg) {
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

  if (p.input_size == 256u) {
    auto mA = tensor(codes + ulong(r0) * 256u, dextents<int, 2>{256, int(live_m)}, array<int, 2>{1, 256});
    auto mB0 = tensor(w0, dextents<int, 2>{256, 64}, array<int, 2>{1, int(p.plane_input_size)});
    constexpr auto desc =
        matmul2d_descriptor(BM, 64, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<SGs>> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB0), int32_t>();
    auto mix = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB0), float>();
    for (ushort e = 0; e < mix.get_capacity(); ++e) mix[e] = 0.0f;

#pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
      const uint s_off = s * hidden + c0;
      auto mB = tensor(w0 + ulong(s_off) * p.plane_input_size, dextents<int, 2>{256, 64},
                       array<int, 2>{1, int(p.plane_input_size)});
      op.run(mA, mB, acc);
      threadgroup const float *sbs = sb_tg + s * 64u;
      for (ushort e = 0; e < acc.get_capacity(); ++e) {
        if (!acc.is_valid_element(e)) continue;
        const auto idx = acc.get_multidimensional_index(e);
        const uint lr = uint(idx[1]), lc = uint(idx[0]);
        if (lr < live_m) {
          const float nrm = float(normalized[ulong(r0 + lr) * stream_width + s_off + lc]);
          const float g = float(bfloat(float(acc[e]) * sa_tg[lr] * sbs[lc]));
          mix[e] += nrm * splash_sigmoid(g);
        }
      }
    }
    for (ushort e = 0; e < mix.get_capacity(); ++e) {
      if (!mix.is_valid_element(e)) continue;
      const auto idx = mix.get_multidimensional_index(e);
      const uint lr = uint(idx[1]), lc = uint(idx[0]);
      if (lr < live_m) output[ulong(r0 + lr) * hidden + c0 + lc] = bfloat(mix[e] * 0.25f);
    }
    return;
  }

  auto mA = tensor(codes + ulong(r0) * p.input_size, dextents<int, 2>{int(p.input_size), int(live_m)},
                   array<int, 2>{1, int(p.input_size)});
  auto mB0 = tensor(w0, dextents<int, 2>{int(p.input_size), 64}, array<int, 2>{1, int(p.plane_input_size)});
  constexpr auto desc = matmul2d_descriptor(BM, 64, dynamic_length_v<int>, false, true, false,
                                            matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<SGs>> op;
  auto acc = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB0), int32_t>();
  auto mix = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB0), float>();
  for (ushort e = 0; e < mix.get_capacity(); ++e) mix[e] = 0.0f;

  for (uint s = 0u; s < 4u; ++s) {
    const uint s_off = s * hidden + c0;
    auto mB = tensor(w0 + ulong(s_off) * p.plane_input_size, dextents<int, 2>{int(p.input_size), 64},
                     array<int, 2>{1, int(p.plane_input_size)});
    op.run(mA, mB, acc);
    threadgroup const float *sbs = sb_tg + s * 64u;
    for (ushort e = 0; e < acc.get_capacity(); ++e) {
      if (!acc.is_valid_element(e)) continue;
      const auto idx = acc.get_multidimensional_index(e);
      const uint lr = uint(idx[1]), lc = uint(idx[0]);
      if (lr < live_m) {
        const float nrm = float(normalized[ulong(r0 + lr) * stream_width + s_off + lc]);
        const float g = float(bfloat(float(acc[e]) * sa_tg[lr] * sbs[lc]));
        mix[e] += nrm * splash_sigmoid(g);
      }
    }
  }
  for (ushort e = 0; e < mix.get_capacity(); ++e) {
    if (!mix.is_valid_element(e)) continue;
    const auto idx = mix.get_multidimensional_index(e);
    const uint lr = uint(idx[1]), lc = uint(idx[0]);
    if (lr < live_m) output[ulong(r0 + lr) * hidden + c0 + lc] = bfloat(mix[e] * 0.25f);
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
    plain8_hmix_impl<BM, SGs, swiz>(codes, sa, w0, meta, output, normalized, p, tid, local_tid, sa_tg, sb_tg);          \
  }
PLAIN8_HMIX_ENTRY(16, 4, false)
PLAIN8_HMIX_ENTRY(32, 4, true)
PLAIN8_HMIX_ENTRY(64, 4, true)
#undef PLAIN8_HMIX_ENTRY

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

// Fused gate + up + SiLU -> bfloat expertIntermediate (m16/m32: 4 SGs, m64: 8 SGs = zero spill!).
template <uint BM, uint SGs>
inline void plain8_moe_gate_up_impl(device uchar *grouped_buf, device const MoeTileDescriptor *tiles,
                                    device const uint *tile_count, device uchar *gate_sw0, device uchar *gate_smeta,
                                    device uchar *up_sw0, device uchar *up_smeta, device bfloat *output,
                                    device const uint *slots, device const float *expert_scales,
                                    constant Plain8MoeParams &p, constant ulong *chunks, uint2 group, uint local_tid,
                                    threadgroup float *gsb, threadgroup float *usb, threadgroup float *sa_tg) {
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

  auto mA = tensor(codes + ulong(tile.first_row) * p.input_size, dextents<int, 2>{int(p.input_size), int(tile.rows)},
                   array<int, 2>{1, int(p.input_size)});
  auto mBg = tensor(gw.w0 + ulong(c0) * p.input_size, dextents<int, 2>{int(p.input_size), 64},
                    array<int, 2>{1, int(p.input_size)});
  auto mBu = tensor(uw.w0 + ulong(c0) * p.input_size, dextents<int, 2>{int(p.input_size), 64},
                    array<int, 2>{1, int(p.input_size)});
  constexpr auto desc = matmul2d_descriptor(BM, 64, dynamic_length_v<int>, false, true, false,
                                            matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<SGs>> op;
  auto acc_g = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mBg), int32_t>();
  auto acc_u = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mBu), int32_t>();
  op.run(mA, mBg, acc_g);
  op.run(mA, mBu, acc_u);

  for (ushort e = 0; e < acc_g.get_capacity(); ++e) {
    if (!acc_g.is_valid_element(e)) continue;
    const auto idx = acc_g.get_multidimensional_index(e);
    const uint lr = uint(idx[1]), lc = uint(idx[0]);
    if (lr < tile.rows) {
      const float sr = sa_tg[lr];
      const float gv = float(bfloat(float(acc_g[e]) * sr * gsb[lc]));
      const float uv = float(bfloat(float(acc_u[e]) * sr * usb[lc]));
      output[ulong(tile.first_row + lr) * p.output_size + c0 + lc] = bfloat(splash_silu(gv) * uv);
    }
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

// Full-K MoE Down projection (1-scale per route, 4 SGs -> 147-200 TOPS, zero loop overhead!).
template <uint BM, uint SGs>
inline void plain8_moe_down_impl(device uchar *inter_buf, device const MoeTileDescriptor *tiles,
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

  if (local_tid < 64u) dsb[local_tid] = dw.meta[ulong(c0 + local_tid) * scale_stride] * d_exp;
  if (local_tid < tile.rows) sa_tg[local_tid] = sa[tile.first_row + local_tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  auto mA = tensor(codes + ulong(tile.first_row) * p.input_size, dextents<int, 2>{int(p.input_size), int(tile.rows)},
                   array<int, 2>{1, int(p.input_size)});
  auto mB = tensor(dw.w0 + ulong(c0) * p.input_size, dextents<int, 2>{int(p.input_size), 64},
                   array<int, 2>{1, int(p.input_size)});
  constexpr auto desc = matmul2d_descriptor(BM, 64, dynamic_length_v<int>, false, true, false,
                                            matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<SGs>> op;
  auto acc = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
  op.run(mA, mB, acc);

  for (ushort e = 0; e < acc.get_capacity(); ++e) {
    if (!acc.is_valid_element(e)) continue;
    const auto idx = acc.get_multidimensional_index(e);
    const uint lr = uint(idx[1]), lc = uint(idx[0]);
    if (lr < tile.rows) {
      output[ulong(tile.first_row + lr) * p.output_size + c0 + lc] = bfloat(float(acc[e]) * sa_tg[lr] * dsb[lc]);
    }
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
    plain8_moe_gate_up_impl<BM, SGs>(grouped_buf, tiles, tile_count, gate_sw0, gate_smeta, up_sw0, up_smeta, output,    \
                                     slots, expert_scales, p, chunks, group, local_tid, gsb, usb, sa_tg);               \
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
    plain8_moe_down_impl<BM, SGs>(inter_buf, tiles, tile_count, down_sw0, down_smeta, output, slots, expert_scales, p,  \
                                  chunks, group, local_tid, dsb, sa_tg);                                                \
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

// ---- 8b. M=128 Single-Accumulator Prefill MoE Kernels (209 TOPS, 2x fewer weight loads at 8K prefill!) ----
// Separate gate + up (in-place SiLU(gate)*up) + down with 128x64 @ 4 SGs -> zero register spill!
template <uint Proj>
inline void plain8_moe_single_m128_impl(device uchar *in_buf, device const MoeTileDescriptor *tiles,
                                        device const uint *tile_count, device uchar *sw0, device uchar *smeta,
                                        device bfloat *output, device const uint *slots,
                                        device const float *expert_scales, constant Plain8MoeParams &p,
                                        constant ulong *chunks, uint2 group, uint local_tid,
                                        threadgroup float *sb_tg, threadgroup float *sa_tg) {
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const uint c0 = group.x * 64u;
  if (c0 >= p.output_size || tile.rows == 0u) return;

  device int8_t *codes = reinterpret_cast<device int8_t *>(in_buf);
  device const float *sa = reinterpret_cast<device const float *>(in_buf + ulong(p.routes) * p.input_size);
  const Plain8MoeWeights w = plain8_moe_weights(tile.expert, p, slots, chunks, Proj, sw0, smeta);
  const float e_scale = moe_expert_scale(expert_scales, tile.expert, p.experts, Proj);
  const uint scale_stride = p.input_size / 256u;

  if (local_tid < 64u) sb_tg[local_tid] = w.meta[ulong(c0 + local_tid) * scale_stride] * e_scale;
  if (local_tid < tile.rows) sa_tg[local_tid] = sa[tile.first_row + local_tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  auto mA = tensor(codes + ulong(tile.first_row) * p.input_size, dextents<int, 2>{int(p.input_size), int(tile.rows)},
                   array<int, 2>{1, int(p.input_size)});
  auto mB = tensor(w.w0 + ulong(c0) * p.input_size, dextents<int, 2>{int(p.input_size), 64},
                   array<int, 2>{1, int(p.input_size)});
  constexpr auto desc = matmul2d_descriptor(128, 64, dynamic_length_v<int>, false, true, false,
                                            matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto acc = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
  op.run(mA, mB, acc);

  for (ushort e = 0; e < acc.get_capacity(); ++e) {
    if (!acc.is_valid_element(e)) continue;
    const auto idx = acc.get_multidimensional_index(e);
    const uint lr = uint(idx[1]), lc = uint(idx[0]);
    if (lr < tile.rows) {
      const ulong o = ulong(tile.first_row + lr) * p.output_size + c0 + lc;
      const float v = float(acc[e]) * sa_tg[lr] * sb_tg[lc];
      if constexpr (Proj == 1u) {
        output[o] = bfloat(splash_silu(float(output[o])) * float(bfloat(v)));
      } else {
        output[o] = bfloat(v);
      }
    }
  }
}

kernel void plain8_moe_gate_m128(device uchar *grouped_buf [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
                                 device const uint *tile_count [[buffer(2)]], device uchar *gate_sw0 [[buffer(3)]],
                                 device uchar *gate_smeta [[buffer(4)]], device bfloat *output [[buffer(5)]],
                                 device const uint *slots [[buffer(6)]], device const float *expert_scales [[buffer(7)]],
                                 constant Plain8MoeParams &p [[buffer(8)]], constant ulong *chunks [[buffer(9)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint local_tid [[thread_index_in_threadgroup]]) {
  threadgroup float sb_tg[64];
  threadgroup float sa_tg[128];
  plain8_moe_single_m128_impl<0u>(grouped_buf, tiles, tile_count, gate_sw0, gate_smeta, output, slots, expert_scales,
                                  p, chunks, group, local_tid, sb_tg, sa_tg);
}

kernel void plain8_moe_up_m128(device uchar *grouped_buf [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
                               device const uint *tile_count [[buffer(2)]], device uchar *up_sw0 [[buffer(3)]],
                               device uchar *up_smeta [[buffer(4)]], device bfloat *output [[buffer(5)]],
                               device const uint *slots [[buffer(6)]], device const float *expert_scales [[buffer(7)]],
                               constant Plain8MoeParams &p [[buffer(8)]], constant ulong *chunks [[buffer(9)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint local_tid [[thread_index_in_threadgroup]]) {
  threadgroup float sb_tg[64];
  threadgroup float sa_tg[128];
  plain8_moe_single_m128_impl<1u>(grouped_buf, tiles, tile_count, up_sw0, up_smeta, output, slots, expert_scales, p,
                                  chunks, group, local_tid, sb_tg, sa_tg);
}

kernel void plain8_moe_down_m128(device uchar *inter_buf [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
                                 device const uint *tile_count [[buffer(2)]], device uchar *down_sw0 [[buffer(3)]],
                                 device uchar *down_smeta [[buffer(4)]], device bfloat *output [[buffer(5)]],
                                 device const uint *slots [[buffer(6)]], device const float *expert_scales [[buffer(7)]],
                                 constant Plain8MoeParams &p [[buffer(8)]], constant ulong *chunks [[buffer(9)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint local_tid [[thread_index_in_threadgroup]]) {
  threadgroup float sb_tg[64];
  threadgroup float sa_tg[128];
  plain8_moe_single_m128_impl<2u>(inter_buf, tiles, tile_count, down_sw0, down_smeta, output, slots, expert_scales, p,
                                  chunks, group, local_tid, sb_tg, sa_tg);
}

// ---- 8c. B1 Solo Decode (rows <= 8) Per-Simdgroup K-Split NAX (8x32 execution_simdgroup, exact int32!) ----
// Each simdgroup independently runs hardware Apple10 NAX matmul2d(8, 32, K_slice) on its own K slice (or stream/group),
// reducing across simdgroups in 4-8 KiB TGEM with ZERO DRAM partials / ZERO split_reduce!

template <GgufEpilogue Ep>
inline void plain8_gemm_sg_m8_impl(device int8_t *codes, device const float *sa, device int8_t *w0,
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
  if (k_slice == 256u) {
    auto mA = tensor(codes + k0, dextents<int, 2>{256, int(live_m)}, array<int, 2>{1, int(K)});
    auto mB = tensor(w0 + ulong(c0) * pK + k0, dextents<int, 2>{256, 32}, array<int, 2>{1, int(pK)});
    constexpr auto desc = matmul2d_descriptor(8, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    auto acc = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    op.run(mA, mB, acc);
    for (ushort e = 0; e < acc.get_capacity(); ++e) {
      if (!acc.is_valid_element(e)) continue;
      const auto idx = acc.get_multidimensional_index(e);
      const uint lr = uint(idx[1]), lc = uint(idx[0]);
      if (lr < live_m) my_part[lr * 32u + lc] = acc[e];
    }
  } else {
    auto mA = tensor(codes + k0, dextents<int, 2>{int(k_slice), int(live_m)}, array<int, 2>{1, int(K)});
    auto mB = tensor(w0 + ulong(c0) * pK + k0, dextents<int, 2>{int(k_slice), 32}, array<int, 2>{1, int(pK)});
    constexpr auto desc = matmul2d_descriptor(8, 32, dynamic_length_v<int>, false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    auto acc = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    op.run(mA, mB, acc);
    for (ushort e = 0; e < acc.get_capacity(); ++e) {
      if (!acc.is_valid_element(e)) continue;
      const auto idx = acc.get_multidimensional_index(e);
      const uint lr = uint(idx[1]), lc = uint(idx[0]);
      if (lr < live_m) my_part[lr * 32u + lc] = acc[e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint lr = local_tid >> 5u;
  const uint lc = local_tid & 31u;
  if (lr < live_m) {
    int sum = 0;
#pragma unroll
    for (uint s = 0u; s < 8u; ++s) sum += tg_parts[s * 256u + local_tid];
    const ulong o = ulong(lr) * p.out_stride + p.out_offset + c0 + lc;
    output[o] = plain8_apply_epilogue<Ep>(float(sum) * sa_tg[lr] * sb_tg[lc], aux, o, p.extra);
  }
}

#define PLAIN8_SG_M8_ENTRY(ep, Ep)                                                                                      \
  kernel void plain8_gemm_sg_m8_##ep(                                                                                   \
      device int8_t *codes [[buffer(0)]], device const float *sa [[buffer(1)]], device int8_t *w0 [[buffer(2)]],        \
      device const float *meta [[buffer(3)]], device bfloat *output [[buffer(4)]],                                      \
      device const bfloat *aux [[buffer(5)]], constant Plain8GemmParams &p [[buffer(6)]],                               \
      uint tid_x [[threadgroup_position_in_grid]], uint local_tid [[thread_index_in_threadgroup]],                      \
      ushort sg [[simdgroup_index_in_threadgroup]]) {                                                                   \
    threadgroup int tg_parts[8 * 256];                                                                                  \
    threadgroup float sb_tg[32];                                                                                        \
    threadgroup float sa_tg[8];                                                                                         \
    plain8_gemm_sg_m8_impl<Ep>(codes, sa, w0, meta, output, aux, p, tid_x, local_tid, sg, tg_parts, sb_tg, sa_tg);      \
  }
PLAIN8_SG_M8_ENTRY(a, EpNone)
PLAIN8_SG_M8_ENTRY(r, EpResidual)
PLAIN8_SG_M8_ENTRY(g, EpUpWithGate)
PLAIN8_SG_M8_ENTRY(l, EpHyperLow)
#undef PLAIN8_SG_M8_ENTRY

// 4-Quarter s4 Per-Simdgroup K-Split NAX (8 SGs = 2 SGs per quarter, ZERO 4-quarter loop, ZERO split_reduce!).
template <GgufEpilogue Ep>
inline void plain8_gemm_s4_sg_m8_impl(device int8_t *codes, device const float *sa, device int8_t *w0,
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
  if (k_slice == 256u) {
    auto mA = tensor(codes + k0, dextents<int, 2>{256, int(live_m)}, array<int, 2>{1, int(K)});
    auto mB = tensor(w0 + ulong(c0) * pK + k0, dextents<int, 2>{256, 32}, array<int, 2>{1, int(pK)});
    constexpr auto desc = matmul2d_descriptor(8, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    auto acc = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    op.run(mA, mB, acc);
    for (ushort e = 0; e < acc.get_capacity(); ++e) {
      if (!acc.is_valid_element(e)) continue;
      const auto idx = acc.get_multidimensional_index(e);
      const uint lr = uint(idx[1]), lc = uint(idx[0]);
      if (lr < live_m) my_part[lr * 32u + lc] = acc[e];
    }
  } else {
    auto mA = tensor(codes + k0, dextents<int, 2>{int(k_slice), int(live_m)}, array<int, 2>{1, int(K)});
    auto mB = tensor(w0 + ulong(c0) * pK + k0, dextents<int, 2>{int(k_slice), 32}, array<int, 2>{1, int(pK)});
    constexpr auto desc = matmul2d_descriptor(8, 32, dynamic_length_v<int>, false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    auto acc = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    op.run(mA, mB, acc);
    for (ushort e = 0; e < acc.get_capacity(); ++e) {
      if (!acc.is_valid_element(e)) continue;
      const auto idx = acc.get_multidimensional_index(e);
      const uint lr = uint(idx[1]), lc = uint(idx[0]);
      if (lr < live_m) my_part[lr * 32u + lc] = acc[e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint lr = local_tid >> 5u;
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

#define PLAIN8_S4_SG_M8_ENTRY(ep, Ep)                                                                                   \
  kernel void plain8_gemm_s4_sg_m8_##ep(                                                                                \
      device int8_t *codes [[buffer(0)]], device const float *sa [[buffer(1)]], device int8_t *w0 [[buffer(2)]],        \
      device const float *meta [[buffer(3)]], device bfloat *output [[buffer(4)]],                                      \
      device const bfloat *aux [[buffer(5)]], constant Plain8GemmParams &p [[buffer(6)]],                               \
      uint tid_x [[threadgroup_position_in_grid]], uint local_tid [[thread_index_in_threadgroup]],                      \
      ushort sg [[simdgroup_index_in_threadgroup]]) {                                                                   \
    threadgroup int tg_parts[8 * 256];                                                                                  \
    threadgroup float sb_tg[32];                                                                                        \
    threadgroup float sa_tg[32];                                                                                        \
    plain8_gemm_s4_sg_m8_impl<Ep>(codes, sa, w0, meta, output, aux, p, tid_x, local_tid, sg, tg_parts, sb_tg, sa_tg);   \
  }
PLAIN8_S4_SG_M8_ENTRY(a, EpNone)
PLAIN8_S4_SG_M8_ENTRY(r, EpResidual)
PLAIN8_S4_SG_M8_ENTRY(g, EpUpWithGate)
PLAIN8_S4_SG_M8_ENTRY(l, EpHyperLow)
#undef PLAIN8_S4_SG_M8_ENTRY

// Narrow-N K-Split Per-SG NAX for hyper.down (N=256/K=8192): Grid {columns/32, 1, splits=8}, Threads {128, 1, 1} (4 SGs).
// Each split = 1024 elements wholly inside one quarter q; 4 SGs each take 256 elements in parallel!
kernel void plain8_gemm_sg_m8_split(device int8_t *codes [[buffer(0)]], device const float *sa [[buffer(1)]],
                                    device int8_t *w0 [[buffer(2)]], device const float *meta [[buffer(3)]],
                                    device float *partials [[buffer(4)]], constant Plain8GemmParams &p [[buffer(5)]],
                                    uint3 tid [[threadgroup_position_in_grid]],
                                    uint local_tid [[thread_index_in_threadgroup]],
                                    ushort sg [[simdgroup_index_in_threadgroup]]) {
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

  threadgroup int tg_parts[4 * 256];
  threadgroup float sb_tg[32];
  threadgroup float sa_tg[8];
  if (local_tid < 32u) sb_tg[local_tid] = meta[ulong(c0 + local_tid) * scale_stride];
  if (local_tid < live_m) sa_tg[local_tid] = use_s4 ? sa[ulong(local_tid) * 4u + q] : sa[local_tid];

  threadgroup int *my_part = tg_parts + uint(sg) * 256u;
  if (k_slice == 256u) {
    auto mA = tensor(codes + k0, dextents<int, 2>{256, int(live_m)}, array<int, 2>{1, int(K)});
    auto mB = tensor(w0 + ulong(c0) * pK + k0, dextents<int, 2>{256, 32}, array<int, 2>{1, int(pK)});
    constexpr auto desc = matmul2d_descriptor(8, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    auto acc = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    op.run(mA, mB, acc);
    for (ushort e = 0; e < acc.get_capacity(); ++e) {
      if (!acc.is_valid_element(e)) continue;
      const auto idx = acc.get_multidimensional_index(e);
      const uint lr = uint(idx[1]), lc = uint(idx[0]);
      if (lr < live_m) my_part[lr * 32u + lc] = acc[e];
    }
  } else {
    auto mA = tensor(codes + k0, dextents<int, 2>{int(k_slice), int(live_m)}, array<int, 2>{1, int(K)});
    auto mB = tensor(w0 + ulong(c0) * pK + k0, dextents<int, 2>{int(k_slice), 32}, array<int, 2>{1, int(pK)});
    constexpr auto desc = matmul2d_descriptor(8, 32, dynamic_length_v<int>, false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    auto acc = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
    op.run(mA, mB, acc);
    for (ushort e = 0; e < acc.get_capacity(); ++e) {
      if (!acc.is_valid_element(e)) continue;
      const auto idx = acc.get_multidimensional_index(e);
      const uint lr = uint(idx[1]), lc = uint(idx[0]);
      if (lr < live_m) my_part[lr * 32u + lc] = acc[e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const ulong split_base = ulong(tid.z) * ulong(live_m) * p.out_stride;
  for (uint idx = local_tid; idx < live_m * 32u; idx += 128u) {
    const uint lr = idx >> 5u, lc = idx & 31u;
    const int sum = tg_parts[0 * 256u + idx] + tg_parts[1 * 256u + idx] + tg_parts[2 * 256u + idx] +
                    tg_parts[3 * 256u + idx];
    partials[split_base + ulong(lr) * p.out_stride + p.out_offset + c0 + lc] = float(sum) * sa_tg[lr] * sb_tg[lc];
  }
}

// B1 Fused hyper.up + hyper_connection_mix Per-Stream Parallel NAX (rows <= 8, K == 256):
// Grid {hidden/32, 1, 1} = 64 TGs, 4 SGs (128 threads): SG s computes stream s in parallel -> ZERO stream loop, 1 barrier!
kernel void plain8_hmix_sg_m8(device int8_t *codes [[buffer(0)]], device const float *sa [[buffer(1)]],
                              device int8_t *w0 [[buffer(2)]], device const float *meta [[buffer(3)]],
                              device bfloat *output [[buffer(4)]], device const bfloat *normalized [[buffer(5)]],
                              constant Plain8GemmParams &p [[buffer(6)]], uint tid_x [[threadgroup_position_in_grid]],
                              uint local_tid [[thread_index_in_threadgroup]],
                              ushort sg [[simdgroup_index_in_threadgroup]]) {
  const uint hidden = p.out_stride;
  const uint c0 = tid_x * 32u;
  if (c0 >= hidden) return;
  const uint live_m = p.rows;
  const uint pK = p.plane_input_size;
  const uint scale_stride = pK / 256u;
  const uint stream_width = 4u * hidden;

  threadgroup float tg_parts[4 * 256];
  threadgroup float sb_tg[128];
  threadgroup float sa_tg[8];
  const uint s_init = local_tid >> 5u, lc_init = local_tid & 31u;
  sb_tg[local_tid] = meta[ulong(s_init * hidden + c0 + lc_init) * scale_stride];
  if (local_tid < live_m) sa_tg[local_tid] = sa[local_tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint s_off = uint(sg) * hidden + c0;
  auto mA = tensor(codes, dextents<int, 2>{256, int(live_m)}, array<int, 2>{1, 256});
  auto mB = tensor(w0 + ulong(s_off) * pK, dextents<int, 2>{256, 32}, array<int, 2>{1, int(pK)});
  constexpr auto desc = matmul2d_descriptor(8, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  auto acc = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
  op.run(mA, mB, acc);

  threadgroup float *my_part = tg_parts + uint(sg) * 256u;
  threadgroup const float *sbs = sb_tg + uint(sg) * 32u;
  for (ushort e = 0; e < acc.get_capacity(); ++e) {
    if (!acc.is_valid_element(e)) continue;
    const auto idx = acc.get_multidimensional_index(e);
    const uint lr = uint(idx[1]), lc = uint(idx[0]);
    if (lr < live_m) {
      const float nrm = float(normalized[ulong(lr) * stream_width + s_off + lc]);
      const float g = float(bfloat(float(acc[e]) * sa_tg[lr] * sbs[lc]));
      my_part[lr * 32u + lc] = nrm * splash_sigmoid(g);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint idx = local_tid; idx < live_m * 32u; idx += 128u) {
    const uint lr = idx >> 5u, lc = idx & 31u;
    const float sum = tg_parts[0 * 256u + idx] + tg_parts[1 * 256u + idx] + tg_parts[2 * 256u + idx] +
                      tg_parts[3 * 256u + idx];
    output[ulong(lr) * hidden + c0 + lc] = bfloat(sum * 0.25f);
  }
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

// B1 MoE 4-Group Down Projection Parallel Per-Group NAX (rows <= 8, K == 512 = 4 x 128):
// Grid {hidden/32, live_tiles, 1} (~1920 TGs), 4 SGs (128 threads): SG g computes group g in parallel -> ZERO group loop!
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
  threadgroup float sa_tg[32];
  if (local_tid < 32u) dsb[local_tid] = dw.meta[ulong(c0 + local_tid) * scale_stride] * d_exp;
  if (local_tid < live_m * 4u) sa_tg[local_tid] = sa[ulong(tile.first_row) * 4u + local_tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint k0 = uint(sg) * 128u;
  auto mA = tensor(codes + ulong(tile.first_row) * K + k0, dextents<int, 2>{128, int(live_m)},
                   array<int, 2>{1, int(K)});
  auto mB = tensor(dw.w0 + ulong(c0) * K + k0, dextents<int, 2>{128, 32}, array<int, 2>{1, int(K)});
  constexpr auto desc = matmul2d_descriptor(8, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  auto acc = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();
  op.run(mA, mB, acc);

  threadgroup float *my_part = tg_parts + uint(sg) * 256u;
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
