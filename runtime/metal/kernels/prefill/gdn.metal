#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/KernelABI.h"
#include "metal/abi/VerifyTree.h"
#include "metal/kernels/common/gdn_primitives.h"
#include "metal/kernels/common/lane_bindings.h"
#include "metal/kernels/common/rms_inverse.h"
#include "metal/kernels/common/state_codec.h"
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

constant constexpr uint GdnScanBlock = 16;

// ============================================================================
// 3-Stage Parallel FLA Chunkwise WY-Transform Gated DeltaNet Prefill (C=64, D=128)
// - Stage 1 (4 SGs, 128 threads, grid (chunks, KeyHeads)):
//     Shared K@K^T, zero-log/zero-exp factored decay (exact LogG fallback),
//     lean 4x16/32/64 triangular inversion, 16-byte uint4 KV staging -> W, U.
// - Stage 2 (4 SGs, 128 threads, grid (ValueHeads*8, 1), 6.25 KiB TGEM):
//     Minimal-serial inter-chunk FP32 state recurrence (Rows=16): in-place
//     multiply_accumulate S_reg update (zero acc_s, -16 regs/thread!) and
//     software-pipelined U/TailD/Gamma prefetch across chunks.
// - Stage 3 (4 SGs, 128 threads, grid (chunks, KeyHeads), 16 KiB TGEM):
//     Chunk-parallel Q@K^T with zero-decay/zero-log/zero-exp factored M_h,
//     2x 32-row split cutting peak live regs 96->64 floats/thread, half-K
//     triangular M_h[0..31, 0..31] @ U_tilde (-25% M@U FLOPs & reads), and
//     fused warp RMSNorm + SiLU/Sigmoid gate directly into hidden.
// ============================================================================

template <uint KeyHeads, uint ValueHeads, uint HeadDim>
inline void gdn_fla_stage1_phase(
    device const bfloat *k, device const bfloat *v, device const float *decay, device const bfloat *beta,
    device half *W_out, device half *U_out, device float *Gamma_out, device float *TailD_out,
    constant GDNFlaParams &p, threadgroup half *KV_stage, threadgroup half *T_h, threadgroup float *D_raw,
    threadgroup float *B_raw, threadgroup float *Gamma, threadgroup float *TailD, threadgroup float *InvG,
    threadgroup float *LogG, threadgroup float *cross, uint2 gid, uint tid, uint lane, uint sg) {
  constexpr uint C = SPLASH_GDN_FLA_CHUNK; // 64
  constexpr uint D = HeadDim;              // 128
  constexpr uint HPK = ValueHeads / KeyHeads;
  constexpr uint Threads = 128;
  static_assert(C == 64 && D == 128, "FLA GDN requires C=64, D=128");
  (void)p;
  const uint c = gid.x, kh = gid.y;
  const uint start = c * C;
  threadgroup half *A_h = KV_stage;
  threadgroup half *Tmp_h = KV_stage + C * C;

  constexpr int kStride = int(KeyHeads * D);
  tensor<device bfloat, dextents<int, 2>, tensor_inline> tK_dev(
      const_cast<device bfloat *>(k + (ulong(start) * KeyHeads + kh) * D), dextents<int, 2>{int(D), int(C)},
      array<int, 2>{1, kStride});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> tKV(KV_stage, dextents<int, 2>{int(D), int(C)},
                                                                array<int, 2>{1, int(D)});
  constexpr auto desc_kk = matmul2d_descriptor(C, C, D, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc_kk, execution_simdgroups<4>> op_kk;
  auto acc_kk = op_kk.template get_destination_cooperative_tensor<decltype(tK_dev), decltype(tK_dev), float>();
  op_kk.run(tK_dev, tK_dev, acc_kk);

  tensor<threadgroup half, dextents<int, 2>, tensor_inline> tT(T_h, dextents<int, 2>{int(C), int(C)},
                                                               array<int, 2>{1, int(C)});
  constexpr auto desc_tw = matmul2d_descriptor(C, D, C, false, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc_tw, execution_simdgroups<4>> op_tw;

  for (uint sub = 0; sub < HPK; ++sub) {
    const uint vh = kh * HPK + sub;
    if (sub > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < C) {
      const ulong gi = ulong(start + tid) * ValueHeads + vh;
      D_raw[tid] = decay[gi];
      B_raw[tid] = float(beta[gi]);
    }
    threadgroup uint4 *T_u4 = reinterpret_cast<threadgroup uint4 *>(T_h);
#pragma unroll
    for (uint e = 0u; e < 4u; ++e) T_u4[e * Threads + tid] = uint4(0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel warp prefix/suffix product for Gamma, InvG, and TailD across all 4 SGs (skips log() on fast path).
    if (sg < 2u) {
      float x = D_raw[tid];
#pragma unroll
      for (uint d = 1u; d < 32u; d <<= 1u) {
        const float s = simd_shuffle_up(x, d);
        if (lane >= d) x *= s;
      }
      Gamma[tid] = x;
      InvG[tid] = 1.0f / x;
      if (tid == 31u) cross[0] = x;
    } else {
      const uint half_rev = (sg == 2u) ? (63u - lane) : (31u - lane);
      float x = (lane == 0u) ? 1.0f : D_raw[half_rev + 1u];
#pragma unroll
      for (uint d = 1u; d < 32u; d <<= 1u) {
        const float s = simd_shuffle_up(x, d);
        if (lane >= d) x *= s;
      }
      TailD[half_rev] = x;
      if (sg == 2u && lane == 31u) cross[1] = x * D_raw[32u];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float g_scale = cross[0];
    const float g_last = Gamma[63u] * g_scale;
    const bool use_factored = (g_last > 1e-30f);
    if (!use_factored) {
      if (sg < 2u) {
        const float lg = simd_prefix_inclusive_sum(log(max(D_raw[tid], 1e-30f)));
        LogG[tid] = lg;
        if (tid == 31u) cross[2] = lg;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Write final Gamma_out / TailD_out and cache beta * gamma into TailD[tid] (private to tid until barrier).
    // Raw Gamma[] and InvG[] remain untouched for the factored acc_kk -> A_h loop (0 extra barrier!).
    if (tid < C) {
      const float g_val = (tid >= 32u) ? (Gamma[tid] * g_scale) : Gamma[tid];
      const float td_val = (tid < 32u) ? (TailD[tid] * cross[1]) : TailD[tid];
      TailD[tid] = B_raw[tid] * g_val;
      const ulong g_base = (ulong(c) * ValueHeads + vh) * C;
      Gamma_out[g_base + tid] = g_val;
      TailD_out[g_base + tid] = td_val;
    }
    const float cross_lg = use_factored ? 0.0f : cross[2];
#pragma unroll
    for (ushort i = 0; i < acc_kk.get_capacity(); ++i) {
      if (!acc_kk.is_valid_element(i)) continue;
      const auto idx = acc_kk.get_multidimensional_index(i);
      const uint r = idx[1], col = idx[0];
      float val = 0.0f;
      if (col < r) {
        float dec;
        if (use_factored) {
          const float gr = (r >= 32u && col < 32u) ? (Gamma[r] * g_scale) : Gamma[r];
          dec = gr * InvG[col];
        } else {
          const float lg_r = (r >= 32u) ? (LogG[r] + cross_lg) : LogG[r];
          const float lg_c = (col >= 32u) ? (LogG[col] + cross_lg) : LogG[col];
          dec = fast::exp(lg_r - lg_c);
        }
        val = B_raw[r] * dec * acc_kk[i];
      }
      A_h[r * C + col] = half(val);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < C) {
      const uint blk = tid >> 4, col = tid & 15u, base = blk * 16u;
      float t16[16];
      t16[col] = 1.0f;
      T_h[(base + col) * C + (base + col)] = half(1.0h);
      for (uint i = col + 1u; i < 16u; ++i) {
        float s = 0.0f;
        const threadgroup half *arow = A_h + (base + i) * C + base;
        for (uint m = col; m < i; ++m) s = fma(-float(arow[m]), t16[m], s);
        t16[i] = s;
        T_h[(base + i) * C + (base + col)] = half(s);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < 2u) {
      const uint b = sg * 2u, r0 = (b + 1u) * 16u, c0 = b * 16u;
      tensor<threadgroup half, dextents<int, 2>, tensor_inline> tT11(T_h + r0 * C + r0, dextents<int, 2>{16, 16},
                                                                     array<int, 2>{1, int(C)});
      tensor<threadgroup half, dextents<int, 2>, tensor_inline> tA10(A_h + r0 * C + c0, dextents<int, 2>{16, 16},
                                                                     array<int, 2>{1, int(C)});
      tensor<threadgroup half, dextents<int, 2>, tensor_inline> tT00(T_h + c0 * C + c0, dextents<int, 2>{16, 16},
                                                                     array<int, 2>{1, int(C)});
      tensor<threadgroup half, dextents<int, 2>, tensor_inline> tTmp(Tmp_h + r0 * C + c0, dextents<int, 2>{16, 16},
                                                                     array<int, 2>{1, int(C)});
      constexpr auto d16 = matmul2d_descriptor(16, 16, 16, false, false, false, matmul2d_descriptor::mode::multiply);
      matmul2d<d16, execution_simdgroups<1>> op16;
      auto acc1 = op16.template get_destination_cooperative_tensor<decltype(tT11), decltype(tA10), float>();
      op16.run(tT11, tA10, acc1);
#pragma unroll
      for (ushort i = 0; i < acc1.get_capacity(); ++i) {
        if (!acc1.is_valid_element(i)) continue;
        auto idx = acc1.get_multidimensional_index(i);
        Tmp_h[(r0 + idx[1]) * C + (c0 + idx[0])] = half(-acc1[i]);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      auto acc2 = op16.template get_destination_cooperative_tensor<decltype(tTmp), decltype(tT00), float>();
      op16.run(tTmp, tT00, acc2);
#pragma unroll
      for (ushort i = 0; i < acc2.get_capacity(); ++i) {
        if (!acc2.is_valid_element(i)) continue;
        auto idx = acc2.get_multidimensional_index(i);
        T_h[(r0 + idx[1]) * C + (c0 + idx[0])] = half(acc2[i]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
      tensor<threadgroup half, dextents<int, 2>, tensor_inline> tTbb(T_h + 32u * C + 32u, dextents<int, 2>{32, 32},
                                                                     array<int, 2>{1, int(C)});
      tensor<threadgroup half, dextents<int, 2>, tensor_inline> tAbl(A_h + 32u * C, dextents<int, 2>{32, 32},
                                                                     array<int, 2>{1, int(C)});
      tensor<threadgroup half, dextents<int, 2>, tensor_inline> tTtt(T_h, dextents<int, 2>{32, 32},
                                                                     array<int, 2>{1, int(C)});
      tensor<threadgroup half, dextents<int, 2>, tensor_inline> tTmp(Tmp_h, dextents<int, 2>{32, 32},
                                                                     array<int, 2>{1, 32});
      constexpr auto d32 = matmul2d_descriptor(32, 32, 32, false, false, false, matmul2d_descriptor::mode::multiply);
      matmul2d<d32, execution_simdgroups<4>> op32;
      auto acc1 = op32.template get_destination_cooperative_tensor<decltype(tTbb), decltype(tAbl), float>();
      op32.run(tTbb, tAbl, acc1);
#pragma unroll
      for (ushort i = 0; i < acc1.get_capacity(); ++i) {
        if (!acc1.is_valid_element(i)) continue;
        auto idx = acc1.get_multidimensional_index(i);
        Tmp_h[idx[1] * 32u + idx[0]] = half(-acc1[i]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      auto acc2 = op32.template get_destination_cooperative_tensor<decltype(tTmp), decltype(tTtt), float>();
      op32.run(tTmp, tTtt, acc2);
#pragma unroll
      for (ushort i = 0; i < acc2.get_capacity(); ++i) {
        if (!acc2.is_valid_element(i)) continue;
        auto idx = acc2.get_multidimensional_index(i);
        T_h[(32u + idx[1]) * C + idx[0]] = half(acc2[i]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // W = T @ (beta * gamma * K) — 16-byte uint4 (8-element) coalesced staging using cached TailD[t] = beta * gamma.
#pragma unroll
    for (uint e = 0u; e < 8u; ++e) {
      const uint idx8 = e * Threads + tid;
      const uint t = idx8 >> 4u, d8 = (idx8 & 15u) * 8u;
      const float sc = TailD[t];
      const uint4 ku = *reinterpret_cast<device const uint4 *>(k + (ulong(start + t) * KeyHeads + kh) * D + d8);
      const half4 k0 = half4(float4(as_type<bfloat4>(ku.xy)) * sc);
      const half4 k1 = half4(float4(as_type<bfloat4>(ku.zw)) * sc);
      reinterpret_cast<threadgroup uint4 *>(KV_stage)[idx8] = uint4(as_type<uint2>(k0), as_type<uint2>(k1));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const ulong out_base = (ulong(c) * ValueHeads + vh) * C * D;
    tensor<device half, dextents<int, 2>, tensor_inline> tWout(W_out + out_base, dextents<int, 2>{int(D), int(C)},
                                                               array<int, 2>{1, int(D)});
    op_tw.run(tT, tKV, tWout);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // U = T @ (beta * V) — 16-byte uint4 (8-element) coalesced staging.
#pragma unroll
    for (uint e = 0u; e < 8u; ++e) {
      const uint idx8 = e * Threads + tid;
      const uint t = idx8 >> 4u, d8 = (idx8 & 15u) * 8u;
      const float sc = B_raw[t];
      const uint4 vu = *reinterpret_cast<device const uint4 *>(v + (ulong(start + t) * ValueHeads + vh) * D + d8);
      const half4 v0 = half4(float4(as_type<bfloat4>(vu.xy)) * sc);
      const half4 v1 = half4(float4(as_type<bfloat4>(vu.zw)) * sc);
      reinterpret_cast<threadgroup uint4 *>(KV_stage)[idx8] = uint4(as_type<uint2>(v0), as_type<uint2>(v1));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<device half, dextents<int, 2>, tensor_inline> tUout(U_out + out_base, dextents<int, 2>{int(D), int(C)},
                                                               array<int, 2>{1, int(D)});
    op_tw.run(tT, tKV, tUout);
  }
}

// Stage 2 (4 SGs, 128 threads, grid (ValueHeads*8, 1), 6.25 KiB TGEM -> 4+ TGs/core):
//   Strictly minimal sequential recurrence: in-place multiply_accumulate S_reg update (eliminates acc_s,
//   saving 16 FP32 regs/thread!) + software-pipelined U/TailD/Gamma prefetch across chunks.
template <uint KeyHeads, uint ValueHeads, uint HeadDim, class State>
inline void gdn_fla_stage2_phase(
    device const bfloat *k, device half *W, device half *U, device const float *Gamma_in, device const float *TailD_in,
    device const State *state_in, device State *state_out, device half *S_chunks, constant GDNFlaParams &p,
    threadgroup uint *scratch, uint group, uint tid) {
  constexpr uint C = SPLASH_GDN_FLA_CHUNK; // 64
  constexpr uint D = HeadDim;              // 128
  constexpr uint Rows = 16;
  constexpr uint Threads = 128;
  constexpr uint GroupsPerHead = D / Rows; // 8
  const uint vh = group / GroupsPerHead;
  const uint kh = vh / (ValueHeads / KeyHeads);
  const uint row_base = (group % GroupsPerHead) * Rows;
  const ulong state_base = (ulong(vh) * D + row_base) * D;

  threadgroup half *S_hi = reinterpret_cast<threadgroup half *>(scratch);            // 16 * 128 = 4 KiB
  threadgroup half *U_tg = S_hi + Rows * D;                                          // 64 * 16  = 2 KiB
  threadgroup float *tail_d = reinterpret_cast<threadgroup float *>(U_tg + C * Rows); // 64 * 4  = 256 B

  tensor<threadgroup half, dextents<int, 2>, tensor_inline> tShi(S_hi, dextents<int, 2>{int(D), int(Rows)},
                                                                 array<int, 2>{1, int(D)});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> tUtg(U_tg, dextents<int, 2>{int(Rows), int(C)},
                                                                 array<int, 2>{1, int(Rows)});

  constexpr auto desc_ws = matmul2d_descriptor(C, Rows, D, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto desc_su =
      matmul2d_descriptor(Rows, D, C, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_ws, execution_simdgroups<4>> op_ws;
  matmul2d<desc_su, execution_simdgroups<4>> op_su;

  constexpr int kStride = int(KeyHeads * D);
  tensor<device bfloat, dextents<int, 2>, tensor_inline> tK0(
      const_cast<device bfloat *>(k), dextents<int, 2>{int(D), int(C)}, array<int, 2>{1, kStride});
  auto S_reg = op_su.template get_destination_cooperative_tensor<decltype(tUtg), decltype(tK0), float>();

  if constexpr (is_same<State, float>::value) {
    tensor<device float, dextents<int, 2>, tensor_inline> tSin(
        const_cast<device float *>(state_in + state_base), dextents<int, 2>{int(D), int(Rows)},
        array<int, 2>{1, int(D)});
    S_reg.load(tSin);
  } else {
#pragma unroll
    for (ushort i = 0; i < S_reg.get_capacity(); ++i) {
      if (!S_reg.is_valid_element(i)) continue;
      const auto idx = S_reg.get_multidimensional_index(i);
      S_reg[i] = float(state_in[state_base + ulong(idx[1]) * D + idx[0]]);
    }
  }

  const uint t_vec = tid >> 1u;
  const uint r_vec = (tid & 1u) * 8u;
  uint4 u_cur = uint4(0u);
  float tail_cur = 0.0f;
  float g_end_cur = 1.0f;
  if (p.chunks > 0u) {
    const ulong chunk0 = ulong(vh) * C * D;
    const ulong g0 = ulong(vh) * C;
    u_cur = *reinterpret_cast<device const uint4 *>(U + chunk0 + ulong(t_vec) * D + row_base + r_vec);
    if (tid < C) tail_cur = TailD_in[g0 + tid];
    g_end_cur = Gamma_in[g0 + C - 1u];
  }

  for (uint c = 0u; c < p.chunks; ++c) {
    const uint start = c * C;
    const ulong chunk_base = (ulong(c) * ValueHeads + vh) * C * D;
    const ulong s_chunk_base = ((ulong(c) * ValueHeads + vh) * D + row_base) * D;

    // Pure register->TGEM staging (zero DRAM stall before Barrier 1!).
#pragma unroll
    for (ushort i = 0; i < S_reg.get_capacity(); ++i) {
      if (!S_reg.is_valid_element(i)) continue;
      const auto idx = S_reg.get_multidimensional_index(i);
      S_hi[idx[1] * D + idx[0]] = half(S_reg[i]);
    }
    if (tid < C) tail_d[tid] = tail_cur;
    reinterpret_cast<threadgroup uint4 *>(U_tg + t_vec * Rows + r_vec)[0] = u_cur;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tensor<device half, dextents<int, 2>, tensor_inline> tW(
        W + chunk_base, dextents<int, 2>{int(D), int(C)}, array<int, 2>{1, int(D)});
    auto acc_ws = op_ws.template get_destination_cooperative_tensor<decltype(tW), decltype(tShi), float>();
    op_ws.run(tW, tShi, acc_ws);
    // Coalesced 16-byte S_chunks writes + S_reg decay scale overlap with tail SGs finishing op_ws.
    for (uint idx = tid * 8u; idx < Rows * D; idx += Threads * 8u) {
      reinterpret_cast<device uint4 *>(S_chunks + s_chunk_base + idx)[0] =
          reinterpret_cast<threadgroup const uint4 *>(S_hi + idx)[0];
    }
    const float g_end = g_end_cur;
#pragma unroll
    for (ushort i = 0; i < S_reg.get_capacity(); ++i) {
      if (!S_reg.is_valid_element(i)) continue;
      S_reg[i] *= g_end;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (ushort i = 0; i < acc_ws.get_capacity(); ++i) {
      if (!acc_ws.is_valid_element(i)) continue;
      const auto idx = acc_ws.get_multidimensional_index(i);
      const uint t = idx[1], r = idx[0];
      const uint pos = t * Rows + r;
      const float ut = float(U_tg[pos]) - acc_ws[i];
      S_hi[pos] = half(ut);
      U_tg[pos] = half(ut * tail_d[t]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Prefetch next chunk's U, TailD, Gamma_end while writing U_tilde and running in-place op_su!
    if (c + 1u < p.chunks) {
      const ulong next_chunk = (ulong(c + 1u) * ValueHeads + vh) * C * D;
      const ulong next_g = (ulong(c + 1u) * ValueHeads + vh) * C;
      u_cur = *reinterpret_cast<device const uint4 *>(U + next_chunk + ulong(t_vec) * D + row_base + r_vec);
      if (tid < C) tail_cur = TailD_in[next_g + tid];
      g_end_cur = Gamma_in[next_g + C - 1u];
    }
    reinterpret_cast<device uint4 *>(U + chunk_base + ulong(t_vec) * D + row_base + r_vec)[0] =
        reinterpret_cast<threadgroup const uint4 *>(S_hi + t_vec * Rows + r_vec)[0];

    tensor<device bfloat, dextents<int, 2>, tensor_inline> tK(
        const_cast<device bfloat *>(k + (ulong(start) * KeyHeads + kh) * D), dextents<int, 2>{int(D), int(C)},
        array<int, 2>{1, kStride});
    op_su.run(tUtg, tK, S_reg);
    if (c + 1u < p.chunks) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if constexpr (is_same<State, float>::value) {
    tensor<device float, dextents<int, 2>, tensor_inline> tSout(
        state_out + state_base, dextents<int, 2>{int(D), int(Rows)}, array<int, 2>{1, int(D)});
    S_reg.store(tSout);
  } else {
#pragma unroll
    for (ushort i = 0; i < S_reg.get_capacity(); ++i) {
      if (!S_reg.is_valid_element(i)) continue;
      const auto idx = S_reg.get_multidimensional_index(i);
      state_out[state_base + ulong(idx[1]) * D + idx[0]] = bfloat(S_reg[i]);
    }
  }
}

// Stage 3 (4 SGs, 128 threads, grid (chunks, KeyHeads), EXACTLY 16 KiB TGEM -> 2 TGs/core):
//   - Zero-decay/zero-log/zero-exp factored M_h (exact LogG fallback when Gamma[63] <= 1e-30f).
//   - 2x 32-row split (M_row=32, N=128) keeps O_half in disjoint upper 8 KiB while cutting peak
//     live registers 96 -> 64 floats/thread AND cutting M@U_tilde FLOPs & reads by 25% via
//     triangular K=32 on rows 0..31!
template <uint KeyHeads, uint ValueHeads, uint HeadDim, uint ConvDim, uint PackedWidth, class W>
inline void gdn_fla_stage3_gated_phase(
    device const bfloat *q, device const bfloat *k, device half *U_tilde, device half *S_chunks,
    device const float *decay, device const float *Gamma_in, device const bfloat *packed, device const W *norm_weight,
    device bfloat *hidden, constant GDNFlaParams &p, threadgroup uint *scratch_u, uint2 gid, uint tid, uint lane,
    uint sg) {
  constexpr uint C = SPLASH_GDN_FLA_CHUNK; // 64
  constexpr uint HalfC = C / 2u;           // 32
  constexpr uint D = HeadDim;              // 128
  constexpr uint HPK = ValueHeads / KeyHeads;
  const uint c = gid.x, kh = gid.y;
  const uint start = c * C;
  const bool tiled = (p.flags & GDN_TILED_HEADS) != 0u;
  const bool sigmoid_gate = (p.flags & GDN_SIGMOID_GATE) != 0u;

  // 16 KiB scratch_u layout:
  //   [0..8191 B]:     M_h[64 * 64] (bfloat)
  //   [8192..16383 B]: Gamma[64] + InvG[64] during M_h build, then O_half[32 * 128] (bfloat) during output!
  threadgroup bfloat *M_h = reinterpret_cast<threadgroup bfloat *>(scratch_u);
  threadgroup bfloat *O_half = reinterpret_cast<threadgroup bfloat *>(scratch_u + 2048u);
  threadgroup float *Gamma = reinterpret_cast<threadgroup float *>(scratch_u + 2048u);
  threadgroup float *InvG = reinterpret_cast<threadgroup float *>(scratch_u + 2112u);

  constexpr int kStride = int(KeyHeads * D);
  const ulong qk_base = (ulong(start) * KeyHeads + kh) * D;
  tensor<device bfloat, dextents<int, 2>, tensor_inline> tQ_full(
      const_cast<device bfloat *>(q + qk_base), dextents<int, 2>{int(D), int(C)}, array<int, 2>{1, kStride});
  tensor<device bfloat, dextents<int, 2>, tensor_inline> tK_full(
      const_cast<device bfloat *>(k + qk_base), dextents<int, 2>{int(D), int(C)}, array<int, 2>{1, kStride});
  tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> tM0(
      M_h, dextents<int, 2>{int(HalfC), int(HalfC)}, array<int, 2>{1, int(C)});
  tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> tM1(
      M_h + HalfC * C, dextents<int, 2>{int(C), int(HalfC)}, array<int, 2>{1, int(C)});

  constexpr auto desc_qk = matmul2d_descriptor(C, C, D, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto desc_qs32 = matmul2d_descriptor(HalfC, D, D, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto desc_mu32 =
      matmul2d_descriptor(HalfC, D, HalfC, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto desc_mu64 =
      matmul2d_descriptor(HalfC, D, C, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
  matmul2d<desc_qs32, execution_simdgroups<4>> op_qs32;
  matmul2d<desc_mu32, execution_simdgroups<4>> op_mu32;
  matmul2d<desc_mu64, execution_simdgroups<4>> op_mu64;

  auto acc_qk = op_qk.template get_destination_cooperative_tensor<decltype(tQ_full), decltype(tK_full), float>();
  op_qk.run(tQ_full, tK_full, acc_qk);

  const uint d4 = lane * 4u;
  const float4 nw = float4(*reinterpret_cast<device const vec<W, 4> *>(norm_weight + d4));

  for (uint sub = 0; sub < HPK; ++sub) {
    const uint vh = kh * HPK + sub;
    const ulong chunk_base = (ulong(c) * ValueHeads + vh) * C * D;
    const ulong s_base = (ulong(c) * ValueHeads + vh) * D * D;
    const ulong g_base = (ulong(c) * ValueHeads + vh) * C;
    const uint out_head = gdn_output_head<KeyHeads, ValueHeads>(vh, tiled);

    if (sub > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < C) {
      const float g = Gamma_in[g_base + tid];
      Gamma[tid] = g;
      InvG[tid] = 1.0f / g;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool use_factored = (Gamma[C - 1u] > 1e-30f);
    if (!use_factored) {
      if (sg < 2u) {
        const float d0 = decay[(start + tid) * ValueHeads + vh];
        InvG[tid] = simd_prefix_inclusive_sum(log(max(d0, 1e-30f)));
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float cross_lg = use_factored ? 0.0f : InvG[31u];
#pragma unroll
    for (ushort i = 0; i < acc_qk.get_capacity(); ++i) {
      if (!acc_qk.is_valid_element(i)) continue;
      const auto idx = acc_qk.get_multidimensional_index(i);
      const uint r = idx[1], col = idx[0];
      float val = 0.0f;
      if (col <= r) {
        float dec;
        if (col == r) {
          dec = 1.0f;
        } else if (use_factored) {
          dec = Gamma[r] * InvG[col];
        } else {
          const float lg_r = (r >= 32u) ? (InvG[r] + cross_lg) : InvG[r];
          const float lg_c = (col >= 32u) ? (InvG[col] + cross_lg) : InvG[col];
          dec = fast::exp(lg_r - lg_c);
        }
        val = dec * acc_qk[i];
      }
      M_h[r * C + col] = bfloat(val);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tensor<device half, dextents<int, 2>, tensor_inline> tS(
        S_chunks + s_base, dextents<int, 2>{int(D), int(D)}, array<int, 2>{1, int(D)});

    auto emit_half = [&](uint row_off) {
      for (uint rt = sg; rt < HalfC; rt += 4u) {
        const uint token = start + row_off + rt;
        const float4 val = float4(*reinterpret_cast<threadgroup const bfloat4 *>(O_half + rt * D + d4));
        const float ss = simd_sum(val.x * val.x + val.y * val.y + val.z * val.z + val.w * val.w);
        const float inv = rsqrt(ss / float(D) + kRmsEpsilon);
        const bfloat4 norm_bf = bfloat4(val * inv * nw);
        const float4 z = float4(*reinterpret_cast<device const bfloat4 *>(
            packed + ulong(token) * PackedWidth + ConvDim + vh * D + d4));
        const float4 g = sigmoid_gate
                             ? float4(splash_sigmoid(z.x), splash_sigmoid(z.y), splash_sigmoid(z.z), splash_sigmoid(z.w))
                             : float4(splash_silu(z.x), splash_silu(z.y), splash_silu(z.z), splash_silu(z.w));
        const ulong hbase = (ulong(token) * ValueHeads + out_head) * D + d4;
        *reinterpret_cast<device bfloat4 *>(hidden + hbase) = bfloat4(float4(norm_bf) * g);
      }
    };

    // Half 0 (rows 0..31): triangular M_h[0..31, 0..31] @ U_tilde[0..31, 0..127] (half K = -50% FLOPs & U reads!).
    {
      tensor<device bfloat, dextents<int, 2>, tensor_inline> tQ0(
          const_cast<device bfloat *>(q + qk_base), dextents<int, 2>{int(D), int(HalfC)}, array<int, 2>{1, kStride});
      tensor<device half, dextents<int, 2>, tensor_inline> tU0(
          U_tilde + chunk_base, dextents<int, 2>{int(D), int(HalfC)}, array<int, 2>{1, int(D)});
      auto acc_o = op_qs32.template get_destination_cooperative_tensor<decltype(tQ0), decltype(tS), float>();
      op_qs32.run(tQ0, tS, acc_o);
      int prev_r = -1;
      float prev_g = 1.0f;
#pragma unroll
      for (ushort i = 0; i < acc_o.get_capacity(); ++i) {
        if (!acc_o.is_valid_element(i)) continue;
        const int r = acc_o.get_multidimensional_index(i)[1];
        if (r != prev_r) {
          prev_r = r;
          prev_g = Gamma_in[g_base + uint(r)];
        }
        acc_o[i] *= prev_g;
      }
      op_mu32.run(tM0, tU0, acc_o);
#pragma unroll
      for (ushort i = 0; i < acc_o.get_capacity(); ++i) {
        if (!acc_o.is_valid_element(i)) continue;
        const auto idx = acc_o.get_multidimensional_index(i);
        O_half[idx[1] * D + idx[0]] = bfloat(acc_o[i]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      emit_half(0u);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Half 1 (rows 32..63): full K=64 M_h[32..63, 0..63] @ U_tilde[0..63, 0..127].
    {
      tensor<device bfloat, dextents<int, 2>, tensor_inline> tQ1(
          const_cast<device bfloat *>(q + qk_base + ulong(HalfC) * kStride), dextents<int, 2>{int(D), int(HalfC)},
          array<int, 2>{1, kStride});
      tensor<device half, dextents<int, 2>, tensor_inline> tU1(
          U_tilde + chunk_base, dextents<int, 2>{int(D), int(C)}, array<int, 2>{1, int(D)});
      auto acc_o = op_qs32.template get_destination_cooperative_tensor<decltype(tQ1), decltype(tS), float>();
      op_qs32.run(tQ1, tS, acc_o);
      int prev_r = -1;
      float prev_g = 1.0f;
#pragma unroll
      for (ushort i = 0; i < acc_o.get_capacity(); ++i) {
        if (!acc_o.is_valid_element(i)) continue;
        const int r = acc_o.get_multidimensional_index(i)[1];
        if (r != prev_r) {
          prev_r = r;
          prev_g = Gamma_in[g_base + HalfC + uint(r)];
        }
        acc_o[i] *= prev_g;
      }
      op_mu64.run(tM1, tU1, acc_o);
#pragma unroll
      for (ushort i = 0; i < acc_o.get_capacity(); ++i) {
        if (!acc_o.is_valid_element(i)) continue;
        const auto idx = acc_o.get_multidimensional_index(i);
        O_half[idx[1] * D + idx[0]] = bfloat(acc_o[i]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      emit_half(HalfC);
    }
  }
}

// Zero-barrier, zero-TGEM tiled prefill RMSNorm + SiLU/Sigmoid gate for non-FLA / remainder tokens:
// Grid = ((tokens + 63) / 64, ValueHeads, 1), 128 threads (4 SGs x 16 tokens/SG, bfloat4 warp simd_sum).
template <uint KeyHeads, uint ValueHeads, uint HeadDim, uint ConvDim, uint PackedWidth, class W>
inline void gdn_gate_prefill_tiled_phase(
    device const bfloat *recurrent, device const bfloat *packed, device const W *norm_weight, device bfloat *hidden,
    constant GDNFlaParams &params, uint2 gid, uint lane, uint sg) {
  constexpr uint D = HeadDim;
  static_assert(D == 128u, "Tiled GDN gate requires HeadDim == 128");
  const uint vh = gid.y;
  const uint tok0 = gid.x * 64u + sg * 16u;
  if (tok0 >= params.tokens) return;
  const uint count = min(16u, params.tokens - tok0);
  const bool tiled = (params.flags & GDN_TILED_HEADS) != 0u;
  const bool sigmoid_gate = (params.flags & GDN_SIGMOID_GATE) != 0u;
  const uint out_head = gdn_output_head<KeyHeads, ValueHeads>(vh, tiled);
  const uint d4 = lane * 4u;
  const float4 nw = float4(*reinterpret_cast<device const vec<W, 4> *>(norm_weight + d4));
  for (uint r = 0u; r < count; ++r) {
    const uint tok = tok0 + r;
    const float4 val =
        float4(*reinterpret_cast<device const bfloat4 *>(recurrent + (ulong(tok) * ValueHeads + vh) * D + d4));
    const float ss = simd_sum(val.x * val.x + val.y * val.y + val.z * val.z + val.w * val.w);
    const float inv = rsqrt(ss / float(D) + kRmsEpsilon);
    const bfloat4 norm_bf = bfloat4(val * inv * nw);
    const float4 z = float4(*reinterpret_cast<device const bfloat4 *>(
        packed + ulong(tok) * PackedWidth + ConvDim + vh * D + d4));
    const float4 g = sigmoid_gate
                         ? float4(splash_sigmoid(z.x), splash_sigmoid(z.y), splash_sigmoid(z.z), splash_sigmoid(z.w))
                         : float4(splash_silu(z.x), splash_silu(z.y), splash_silu(z.z), splash_silu(z.w));
    *reinterpret_cast<device bfloat4 *>(hidden + (ulong(tok) * ValueHeads + out_head) * D + d4) =
        bfloat4(float4(norm_bf) * g);
  }
}

// One threadgroup carries SPLASH_GDN_SCAN_STATE_ROWS rows of a value head's
// 128 x 128 recurrent state through the whole chunk in fp32, token by token:
// S = d S; m = S k; S += k (v - m) beta; o = S q. State is the stored
// element: float, or bfloat, widened as it is loaded and rounded to nearest
// even as it is stored at the chunk's end. A lane owns sixteen key
// columns of one row, so eight lanes share a row and each key-dimension dot
// product costs three shuffle steps; a simdgroup covers four rows. Blocks of
// GdnScanBlock tokens of q and k (widened to fp32), v, decay and beta are
// staged in threadgroup memory while the following block is prefetched into
// registers, so the dependent per-token chain reads only threadgroup memory.
// The math is the decode recurrence; only the summation order of the dot
// products differs from its per-lane form.
template <uint ValueHeads, uint HeadDim, class State>
inline void gdn_scan_store_codes(thread const float4 (&state)[4], device char *codes,
                                 ulong state_base, uint lane) {
  float4 stored[4];
  uint amax = 0;
  for (uint c = 0; c < 4; ++c) {
    stored[c] = float4(vec<State, 4>(state[c]));
    amax = max(amax, max(max(state_codec_magnitude(stored[c].x), state_codec_magnitude(stored[c].y)),
                         max(state_codec_magnitude(stored[c].z), state_codec_magnitude(stored[c].w))));
  }
  amax = max(amax, simd_shuffle_xor(amax, 1));
  const bfloat scale = state_codec_scale(amax);
  const float wide = float(scale);
  device char4 *out = reinterpret_cast<device char4 *>(codes + state_base);
  for (uint c = 0; c < 4; ++c) {
    out[c] = char4(state_code(stored[c].x, wide), state_code(stored[c].y, wide),
                   state_code(stored[c].z, wide), state_code(stored[c].w, wide));
  }
  if ((lane & 1u) == 0u) {
    const ulong scales_off = state_codec_scales_offset(ValueHeads * HeadDim, HeadDim);
    reinterpret_cast<device bfloat *>(codes + scales_off)[state_base / 32u] = scale;
  }
}

template <uint KeyHeads, uint ValueHeads, uint HeadDim, class State>
inline void gdn_scan_prefill_phase(
    device const bfloat *q, device const bfloat *k, device const bfloat *v,
    device const float *decay, device const bfloat *beta,
    device const State *state_in, device State *state_out,
    device bfloat *output, uint tokens, threadgroup float *keys,
    threadgroup float *queries, threadgroup float *values,
    threadgroup float *gates, uint group, uint thread_index, uint lane,
    uint simd_group, uint capture_row = 0, bool cap_codes = false,
    device char *rec_cap = nullptr, bool write_end_codes = false,
    device char *end_codes = nullptr) {
  constexpr uint Columns = 16;
  constexpr uint LanesPerRow = HeadDim / Columns;
  constexpr uint Rows = SPLASH_GDN_SCAN_STATE_ROWS;
  constexpr uint Threads = SPLASH_GDN_SCAN_THREADS;
  constexpr uint Block = GdnScanBlock;
  constexpr uint HeadsPerKey = ValueHeads / KeyHeads;
  constexpr uint GroupsPerHead = HeadDim / Rows;
  static_assert(Rows == (Threads / 32) * (32 / LanesPerRow),
                "the simdgroups of a threadgroup cover its state rows");
  static_assert(Block * HeadDim == Threads * 16,
                "every thread stages sixteen keys and sixteen queries");
  static_assert(Block * Rows == 32 * 8,
                "the first simdgroup stages the value block");

  const uint value_head = group / GroupsPerHead;
  const uint key_head = value_head / HeadsPerKey;
  const uint row_base = (group % GroupsPerHead) * Rows;
  const uint row = simd_group * (32 / LanesPerRow) + lane / LanesPerRow;
  const uint column = (lane % LanesPerRow) * Columns;
  const ulong state_base =
      (ulong(value_head) * HeadDim + row_base + row) * HeadDim + column;

  float4 state[Columns / 4];
  for (uint c = 0; c < Columns / 4; ++c) {
    state[c] = float4(
        reinterpret_cast<device const vec<State, 4> *>(state_in + state_base)[c]);
  }

  bfloat4 key_fetch[2][2] = {}, query_fetch[2][2] = {}, value_fetch[2] = {};
  float decay_fetch = 0.0f, beta_fetch = 0.0f;
  // Registers for tokens at or past `tokens` keep their previous values and
  // are staged as they are: the compute loop stops at the chunk's token
  // count, so those slots are never read, and zeroing them would only add
  // instructions to the per-token chain.
  auto fetch = [&](uint start) {
    for (uint n = 0; n < 2; ++n) {
      const uint element = (n * Threads + thread_index) * 8;
      const uint token = start + element / HeadDim;
      if (token < tokens) {
        const ulong base =
            (ulong(token) * KeyHeads + key_head) * HeadDim + element % HeadDim;
        for (uint h = 0; h < 2; ++h) {
          key_fetch[n][h] = reinterpret_cast<device const bfloat4 *>(k + base)[h];
          query_fetch[n][h] =
              reinterpret_cast<device const bfloat4 *>(q + base)[h];
        }
      }
    }
    if (thread_index < 32) {
      const uint element = thread_index * 8;
      const uint token = start + element / Rows;
      if (token < tokens) {
        const ulong base = (ulong(token) * ValueHeads + value_head) * HeadDim +
                           row_base + element % Rows;
        for (uint h = 0; h < 2; ++h)
          value_fetch[h] = reinterpret_cast<device const bfloat4 *>(v + base)[h];
      }
    }
    if (thread_index < Block && start + thread_index < tokens) {
      const uint gate = (start + thread_index) * ValueHeads + value_head;
      decay_fetch = decay[gate];
      beta_fetch = float(beta[gate]);
    }
  };
  auto stage = [&]() {
    for (uint n = 0; n < 2; ++n) {
      const uint element = (n * Threads + thread_index) * 8;
      for (uint h = 0; h < 2; ++h) {
        reinterpret_cast<threadgroup float4 *>(keys + element)[h] =
            float4(key_fetch[n][h]);
        reinterpret_cast<threadgroup float4 *>(queries + element)[h] =
            float4(query_fetch[n][h]);
      }
    }
    if (thread_index < 32) {
      for (uint h = 0; h < 2; ++h) {
        reinterpret_cast<threadgroup float4 *>(values + thread_index * 8)[h] =
            float4(value_fetch[h]);
      }
    }
    if (thread_index < Block) {
      gates[thread_index] = decay_fetch;
      gates[Block + thread_index] = beta_fetch;
    }
  };

  fetch(0);
  stage();
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint start = 0; start < tokens; start += Block) {
    const bool more = start + Block < tokens;
    if (more)
      fetch(start + Block);
    const uint count = min(Block, tokens - start);
    for (uint t = 0; t < count; ++t) {
      const float d = gates[t], b = gates[Block + t];
      const threadgroup float4 *key = reinterpret_cast<const threadgroup float4 *>(
          keys + t * HeadDim + column);
      const threadgroup float4 *query =
          reinterpret_cast<const threadgroup float4 *>(queries + t * HeadDim +
                                                       column);
      float4 partial = 0.0f;
      for (uint c = 0; c < Columns / 4; ++c) {
        state[c] *= d;
        partial = fma(state[c], key[c], partial);
      }
      float memory = (partial.x + partial.y) + (partial.z + partial.w);
      for (uint s = 1; s < LanesPerRow; s <<= 1)
        memory += simd_shuffle_xor(memory, s);
      const float delta = (values[t * Rows + row] - memory) * b;
      partial = 0.0f;
      for (uint c = 0; c < Columns / 4; ++c) {
        state[c] = fma(key[c], delta, state[c]);
        partial = fma(state[c], query[c], partial);
      }
      float result = (partial.x + partial.y) + (partial.z + partial.w);
      for (uint s = 1; s < LanesPerRow; s <<= 1)
        result += simd_shuffle_xor(result, s);
      if (lane % LanesPerRow == 0) {
        output[(ulong(start + t) * ValueHeads + value_head) * HeadDim +
               row_base + row] = bfloat(result);
      }
      if (capture_row != 0 && start + t + 1 == capture_row) {
        for (uint c = 0; c < Columns / 4; ++c)
          state[c] = float4(vec<State, 4>(state[c]));
        if (cap_codes) {
          gdn_scan_store_codes<ValueHeads, HeadDim, State>(state, rec_cap, state_base, lane);
        } else {
          device State *cap_dst = reinterpret_cast<device State *>(rec_cap);
          for (uint c = 0; c < Columns / 4; ++c)
            reinterpret_cast<device vec<State, 4> *>(cap_dst + state_base)[c] = vec<State, 4>(state[c]);
        }
      }
    }
    if (more) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      stage();
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  for (uint c = 0; c < Columns / 4; ++c) {
    reinterpret_cast<device vec<State, 4> *>(state_out + state_base)[c] =
        vec<State, 4>(state[c]);
  }
  if (write_end_codes) {
    if (cap_codes) {
      gdn_scan_store_codes<ValueHeads, HeadDim, State>(state, end_codes, state_base, lane);
    } else {
      device State *end_dst = reinterpret_cast<device State *>(end_codes);
      for (uint c = 0; c < Columns / 4; ++c)
        reinterpret_cast<device vec<State, 4> *>(end_dst + state_base)[c] = vec<State, 4>(state[c]);
    }
  }
}

#define GDN_SCAN_PREFILL_KERNEL(Name, KeyHeads, ValueHeads, HeadDim, State)    \
  kernel void Name(                                                           \
      device const bfloat *q [[buffer(0)]],                                   \
      device const bfloat *k [[buffer(1)]],                                   \
      device const bfloat *v [[buffer(2)]],                                   \
      device const float *decay [[buffer(3)]],                                \
      device const bfloat *beta [[buffer(4)]],                                \
      device const State *state_in [[buffer(5)]],                             \
      device State *state_out [[buffer(6)]],                                  \
      device bfloat *output [[buffer(7)]],                                    \
      constant GDNPrefillParams &params [[buffer(8)]],                        \
      uint group [[threadgroup_position_in_grid]],                            \
      uint thread_index [[thread_index_in_threadgroup]],                      \
      uint lane [[thread_index_in_simdgroup]],                                \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                   \
    threadgroup float keys[GdnScanBlock * HeadDim];                           \
    threadgroup float queries[GdnScanBlock * HeadDim];                        \
    threadgroup float values[GdnScanBlock * SPLASH_GDN_SCAN_STATE_ROWS];    \
    threadgroup float gates[2 * GdnScanBlock];                                \
    gdn_scan_prefill_phase<KeyHeads, ValueHeads, HeadDim, State>(             \
        q, k, v, decay, beta, state_in, state_out, output, params.tokens,     \
        keys, queries, values, gates, group, thread_index, lane, simd_group); \
  }
// Each geometry's scan over an fp32 state and, as Name_bf16_state, a bf16 one.
#define GDN_SCAN_PREFILL_ENTRY(Name, KeyHeads, ValueHeads, HeadDim)            \
  GDN_SCAN_PREFILL_KERNEL(Name, KeyHeads, ValueHeads, HeadDim, float)          \
  GDN_SCAN_PREFILL_KERNEL(Name##_bf16_state, KeyHeads, ValueHeads, HeadDim,    \
                          bfloat)

GDN_SCAN_PREFILL_ENTRY(prefill_gdn_scan, 16, 48, 128)
GDN_SCAN_PREFILL_ENTRY(prefill_gdn_scan_vh32, 16, 32, 128)
GDN_SCAN_PREFILL_ENTRY(prefill_gdn_scan_vh64, 16, 64, 128)
#undef GDN_SCAN_PREFILL_ENTRY
#undef GDN_SCAN_PREFILL_KERNEL

// Batched multi-sequence GDN prefill scan: grid (ValueHeads*HeadDim/16, sequences, 1).
#define GDN_SCAN_PREFILL_BATCH_KERNEL(Name, KeyHeads, ValueHeads, HeadDim, State) \
  kernel void Name(                                                               \
      device const bfloat *q [[buffer(0)]],                                       \
      device const bfloat *k [[buffer(1)]],                                       \
      device const bfloat *v [[buffer(2)]],                                       \
      device const float *decay [[buffer(3)]],                                    \
      device const bfloat *beta [[buffer(4)]],                                    \
      device bfloat *output [[buffer(5)]],                                        \
      device const SplashLaneRows *layout [[buffer(6)]],                          \
      constant GDNPrefillBatchParams &params [[buffer(7)]],                       \
      constant uint64_t *lanes [[buffer(8)]],                                     \
      uint2 gid [[threadgroup_position_in_grid]],                                 \
      uint thread_index [[thread_index_in_threadgroup]],                          \
      uint lane [[thread_index_in_simdgroup]],                                    \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                       \
    if (gid.y >= params.sequences) return;                                        \
    const SplashLaneRows lr = layout[gid.y];                                      \
    if (!lr.rows) return;                                                         \
    threadgroup float keys[GdnScanBlock * HeadDim];                               \
    threadgroup float queries[GdnScanBlock * HeadDim];                            \
    threadgroup float values[GdnScanBlock * SPLASH_GDN_SCAN_STATE_ROWS];          \
    threadgroup float gates[2 * GdnScanBlock];                                    \
    const ulong key_off = ulong(lr.first) * KeyHeads * HeadDim;                   \
    const ulong val_off = ulong(lr.first) * ValueHeads * HeadDim;                 \
    const ulong gate_off = ulong(lr.first) * ValueHeads;                          \
    device const State *state_in = splash_lane_ptr<const State>(lanes, 0, gid.y); \
    device State *state_out = splash_lane_ptr<State>(lanes, 1, gid.y);            \
    device char *rec_cap = splash_lane_ptr<char>(lanes, 2, gid.y);                \
    device char *end_codes = splash_lane_ptr<char>(lanes, 3, gid.y);              \
    const uint cap_spec = params.capture_row[gid.y];                              \
    const uint cap_row = cap_spec & GDN_BATCH_CAPTURE_ROW_MASK;                   \
    const bool cap_codes = (params.flags & GDN_BATCH_CAP_CODES) != 0;             \
    const bool write_end = (cap_spec & GDN_BATCH_HAS_END_CODES) != 0;             \
    gdn_scan_prefill_phase<KeyHeads, ValueHeads, HeadDim, State>(                 \
        q + key_off, k + key_off, v + val_off, decay + gate_off, beta + gate_off, \
        state_in, state_out, output + val_off, lr.rows,                           \
        keys, queries, values, gates, gid.x, thread_index, lane, simd_group,      \
        cap_row, cap_codes, rec_cap, write_end, end_codes);                       \
  }
#define GDN_SCAN_PREFILL_BATCH_ENTRY(Name, KeyHeads, ValueHeads, HeadDim)         \
  GDN_SCAN_PREFILL_BATCH_KERNEL(Name, KeyHeads, ValueHeads, HeadDim, float)       \
  GDN_SCAN_PREFILL_BATCH_KERNEL(Name##_bf16_state, KeyHeads, ValueHeads, HeadDim, bfloat)
GDN_SCAN_PREFILL_BATCH_ENTRY(prefill_gdn_scan_batch, 16, 48, 128)
GDN_SCAN_PREFILL_BATCH_ENTRY(prefill_gdn_scan_batch_vh32, 16, 32, 128)
GDN_SCAN_PREFILL_BATCH_ENTRY(prefill_gdn_scan_batch_vh64, 16, 64, 128)
#undef GDN_SCAN_PREFILL_BATCH_ENTRY
#undef GDN_SCAN_PREFILL_BATCH_KERNEL

#define GDN_FLA_STAGE1_ENTRY(Name, KeyHeads, ValueHeads, HeadDim)              \
  kernel void Name(                                                            \
      device const bfloat *k [[buffer(0)]],                                    \
      device const bfloat *v [[buffer(1)]],                                    \
      device const float *decay [[buffer(2)]],                                 \
      device const bfloat *beta [[buffer(3)]],                                 \
      device half *W_out [[buffer(4)]],                                        \
      device half *U_out [[buffer(5)]],                                        \
      device float *Gamma_out [[buffer(6)]],                                   \
      device float *TailD_out [[buffer(7)]],                                   \
      constant GDNFlaParams &p [[buffer(8)]],                                  \
      uint2 gid [[threadgroup_position_in_grid]],                              \
      uint tid [[thread_index_in_threadgroup]],                                \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]]) {                            \
    threadgroup half KV_stage[SPLASH_GDN_FLA_CHUNK * HeadDim];                 \
    threadgroup half T_h[SPLASH_GDN_FLA_CHUNK * SPLASH_GDN_FLA_CHUNK];         \
    threadgroup float D_raw[SPLASH_GDN_FLA_CHUNK],                             \
        B_raw[SPLASH_GDN_FLA_CHUNK], Gamma[SPLASH_GDN_FLA_CHUNK],              \
        TailD[SPLASH_GDN_FLA_CHUNK], InvG[SPLASH_GDN_FLA_CHUNK],               \
        LogG[SPLASH_GDN_FLA_CHUNK], cross[3];                                  \
    gdn_fla_stage1_phase<KeyHeads, ValueHeads, HeadDim>(                       \
        k, v, decay, beta, W_out, U_out, Gamma_out, TailD_out, p, KV_stage,    \
        T_h, D_raw, B_raw, Gamma, TailD, InvG, LogG, cross, gid, tid, lane,    \
        sg);                                                                   \
  }
GDN_FLA_STAGE1_ENTRY(prefill_gdn_fla_stage1, 16, 48, 128)
GDN_FLA_STAGE1_ENTRY(prefill_gdn_fla_stage1_vh32, 16, 32, 128)
GDN_FLA_STAGE1_ENTRY(prefill_gdn_fla_stage1_vh64, 16, 64, 128)
#undef GDN_FLA_STAGE1_ENTRY

#define GDN_FLA_STAGE2_KERNEL(Name, KeyHeads, ValueHeads, HeadDim, State)      \
  kernel void Name(                                                            \
      device const bfloat *k [[buffer(0)]],                                    \
      device half *W [[buffer(1)]],                                            \
      device half *U [[buffer(2)]],                                            \
      device const float *Gamma_in [[buffer(3)]],                              \
      device const float *TailD_in [[buffer(4)]],                              \
      device const State *state_in [[buffer(5)]],                              \
      device State *state_out [[buffer(6)]],                                   \
      device half *S_chunks [[buffer(7)]],                                     \
      constant GDNFlaParams &p [[buffer(8)]],                                  \
      uint group [[threadgroup_position_in_grid]],                             \
      uint tid [[thread_index_in_threadgroup]]) {                              \
    threadgroup uint scratch[1600]; /* 6,400 B = 6.25 KiB -> 4+ TGs/core */    \
    gdn_fla_stage2_phase<KeyHeads, ValueHeads, HeadDim, State>(                \
        k, W, U, Gamma_in, TailD_in, state_in, state_out, S_chunks, p,         \
        scratch, group, tid);                                                  \
  }
#define GDN_FLA_STAGE2_ENTRY(Name, KeyHeads, ValueHeads, HeadDim)              \
  GDN_FLA_STAGE2_KERNEL(Name, KeyHeads, ValueHeads, HeadDim, float)            \
  GDN_FLA_STAGE2_KERNEL(Name##_bf16_state, KeyHeads, ValueHeads, HeadDim, bfloat)
GDN_FLA_STAGE2_ENTRY(prefill_gdn_fla_stage2, 16, 48, 128)
GDN_FLA_STAGE2_ENTRY(prefill_gdn_fla_stage2_vh32, 16, 32, 128)
GDN_FLA_STAGE2_ENTRY(prefill_gdn_fla_stage2_vh64, 16, 64, 128)
#undef GDN_FLA_STAGE2_ENTRY
#undef GDN_FLA_STAGE2_KERNEL

#define GDN_FLA_STAGE3_ENTRY(Name, KeyHeads, ValueHeads, HeadDim, ConvDim,     \
                             PackedWidth, W)                                   \
  kernel void Name(                                                            \
      device const bfloat *q [[buffer(0)]],                                    \
      device const bfloat *k [[buffer(1)]],                                    \
      device half *U_tilde [[buffer(2)]],                                      \
      device half *S_chunks [[buffer(3)]],                                     \
      device const float *decay [[buffer(4)]],                                 \
      device const float *Gamma_in [[buffer(5)]],                              \
      device const bfloat *packed [[buffer(6)]],                               \
      device const W *norm_weight [[buffer(7)]],                               \
      device bfloat *hidden [[buffer(8)]],                                     \
      constant GDNFlaParams &p [[buffer(9)]],                                  \
      uint2 gid [[threadgroup_position_in_grid]],                              \
      uint tid [[thread_index_in_threadgroup]],                                \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]]) {                            \
    threadgroup uint scratch_u[SPLASH_GDN_FLA_CHUNK * HeadDim / 2u];           \
    gdn_fla_stage3_gated_phase<KeyHeads, ValueHeads, HeadDim, ConvDim,         \
                               PackedWidth, W>(                                \
        q, k, U_tilde, S_chunks, decay, Gamma_in, packed, norm_weight, hidden, \
        p, scratch_u, gid, tid, lane, sg);                                     \
  }
GDN_FLA_STAGE3_ENTRY(prefill_gdn_fla_stage3, 16, 48, 128, 10240, 16640, bfloat)
GDN_FLA_STAGE3_ENTRY(prefill_gdn_fla_stage3_f32, 16, 48, 128, 10240, 16640, float)
GDN_FLA_STAGE3_ENTRY(prefill_gdn_fla_stage3_vh32, 16, 32, 128, 8192, 12544, bfloat)
GDN_FLA_STAGE3_ENTRY(prefill_gdn_fla_stage3_vh32_f32, 16, 32, 128, 8192, 12544, float)
GDN_FLA_STAGE3_ENTRY(prefill_gdn_fla_stage3_vh64, 16, 64, 128, 12288, 20736, bfloat)
GDN_FLA_STAGE3_ENTRY(prefill_gdn_fla_stage3_vh64_f32, 16, 64, 128, 12288, 20736, float)
GDN_FLA_STAGE3_ENTRY(prefill_gdn_fla_stage3_p16512_f32, 16, 48, 128, 10240, 16512, float)
#undef GDN_FLA_STAGE3_ENTRY

#define GDN_GATE_TILED_ENTRY(Name, KeyHeads, ValueHeads, HeadDim, ConvDim,     \
                             PackedWidth, W)                                   \
  kernel void Name(                                                            \
      device const bfloat *recurrent [[buffer(0)]],                            \
      device const bfloat *packed [[buffer(1)]],                               \
      device const W *norm_weight [[buffer(2)]],                               \
      device bfloat *hidden [[buffer(3)]],                                     \
      constant GDNFlaParams &params [[buffer(4)]],                             \
      uint2 gid [[threadgroup_position_in_grid]],                              \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]]) {                            \
    gdn_gate_prefill_tiled_phase<KeyHeads, ValueHeads, HeadDim, ConvDim,       \
                                 PackedWidth>(                                 \
        recurrent, packed, norm_weight, hidden, params, gid, lane, sg);        \
  }
GDN_GATE_TILED_ENTRY(prefill_gdn_gate_tiled, 16, 48, 128, 10240, 16640, bfloat)
GDN_GATE_TILED_ENTRY(prefill_gdn_gate_tiled_vh32, 16, 32, 128, 8192, 12544, bfloat)
GDN_GATE_TILED_ENTRY(prefill_gdn_gate_tiled_f32, 16, 48, 128, 10240, 16640, float)
GDN_GATE_TILED_ENTRY(prefill_gdn_gate_tiled_vh32_f32, 16, 32, 128, 8192, 12544, float)
GDN_GATE_TILED_ENTRY(prefill_gdn_gate_tiled_vh64, 16, 64, 128, 12288, 20736, bfloat)
GDN_GATE_TILED_ENTRY(prefill_gdn_gate_tiled_vh64_f32, 16, 64, 128, 12288, 20736, float)
GDN_GATE_TILED_ENTRY(prefill_gdn_gate_tiled_p16512_f32, 16, 48, 128, 10240, 16512, float)
#undef GDN_GATE_TILED_ENTRY

// Prepares one token of one key head: causal convolution, SiLU, q/k RMS
// normalization, value-head gates and (from the first token) convolution carry.
// Round q/k to bf16 before applying the 1/128 and 1/sqrt(128) scales.
template <uint KeyHeads, uint ValueHeads, uint HeadDim, uint ConvDim,
          uint PackedWidth>
inline void gdn_prepare_prefill_phase(
    device const bfloat *packed, device const bfloat *conv_weights,
    device const bfloat *conv_state_in, device bfloat *conv_state_out,
    device bfloat *q, device bfloat *k, device bfloat *v,
    device const float *a_scale, device const bfloat *dt_bias,
    device float *decay, device bfloat *beta,
    GDNPrefillParams params, threadgroup float *reductions,
    uint task, uint thread_index, uint lane, uint simd_group) {
  constexpr uint KeyWidth = KeyHeads * HeadDim;
  constexpr uint ValueWidth = ValueHeads * HeadDim;
  constexpr uint HeadsPerKey = ValueHeads / KeyHeads;
  constexpr uint BOffset = ConvDim + ValueWidth;
  constexpr uint AOffset = BOffset + ValueHeads;
  static_assert(HeadDim == 4 * 32, "one simdgroup per 32 head dimensions");
  const uint token = task / KeyHeads;
  const uint key_head = task % KeyHeads;
  const uint query_channel = key_head * HeadDim + thread_index;
  const uint key_channel = KeyWidth + query_channel;
  const uint value_channel =
      2 * KeyWidth + key_head * HeadsPerKey * HeadDim + thread_index;

  const GdnConvTaps taps = gdn_conv_taps(
      packed, PackedWidth, gdn_conv_history(conv_state_in, packed, ConvDim, PackedWidth, 0), token);
  const float query = float(gdn_conv_silu(taps, conv_weights, query_channel));
  const float key = float(gdn_conv_silu(taps, conv_weights, key_channel));
  const float query_sum = simd_sum(query * query);
  const float key_sum = simd_sum(key * key);
  if (lane == 0) {
    reductions[simd_group] = query_sum;
    reductions[4 + simd_group] = key_sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (thread_index == 0) {
    reductions[0] =
        rsqrt((reductions[0] + reductions[1] + reductions[2] + reductions[3]) /
                  HeadDim +
              kRmsEpsilon);
    reductions[4] =
        rsqrt((reductions[4] + reductions[5] + reductions[6] + reductions[7]) /
                  HeadDim +
              kRmsEpsilon);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const ulong key_row = ulong(token) * KeyWidth;
  q[key_row + query_channel] =
      bfloat(float(bfloat(query * reductions[0])) * 0.0078125f);
  k[key_row + query_channel] =
      bfloat(float(bfloat(key * reductions[4])) * 0.08838834765f);
  for (uint head = 0; head < HeadsPerKey; ++head) {
    const uint channel = value_channel + head * HeadDim;
    v[ulong(token) * ValueWidth + channel - 2 * KeyWidth] =
        gdn_conv_silu(taps, conv_weights, channel);
  }
  if (thread_index < HeadsPerKey) {
    const uint head = key_head * HeadsPerKey + thread_index;
    const uint gate = token * ValueHeads + head;
    const GdnGates gates = gdn_gates(packed + token * PackedWidth, dt_bias,
                                     a_scale, BOffset, AOffset, head);
    beta[gate] = gates.beta;
    decay[gate] = gates.decay;
  }
  if (token == 0) {
    const GdnConvHistory carry =
        gdn_conv_history(conv_state_in, packed, ConvDim, PackedWidth, params.tokens);
    for (uint row = 0; row < SPLASH_GDN_CONVOLUTION_TAPS - 1; ++row) {
      for (uint head = 0; head < HeadsPerKey + 2; ++head) {
        const uint channel = head == 0   ? query_channel
                             : head == 1 ? key_channel
                                         : value_channel + (head - 2) * HeadDim;
        conv_state_out[row * ConvDim + channel] = carry.at(row, channel);
      }
    }
  }
}

// Tiled 64-token/TG GDN prefill prepare: grid ((tokens + 63) / 64, KeyHeads, 1),
// 128 threads (4 SGs x 16 consecutive tokens, 32 lanes x 4 channels = 128 dims).
// Uses sliding-window register taps (t0..t3), 16x amortized conv_weights reads,
// and single-warp simd_sum RMSNorm with ZERO threadgroup memory and ZERO barriers.
template <uint KeyHeads, uint ValueHeads, uint HeadDim, uint ConvDim, uint PackedWidth>
inline void gdn_prepare_prefill_tiled_phase(
    device const bfloat *packed, device const bfloat *conv_weights, device const bfloat *conv_state_in,
    device bfloat *conv_state_out, device bfloat *q, device bfloat *k, device bfloat *v,
    device const float *a_scale, device const bfloat *dt_bias, device float *decay, device bfloat *beta,
    GDNPrefillParams params, uint2 gid, uint lane, uint sg) {
  constexpr uint KeyWidth = KeyHeads * HeadDim;
  constexpr uint ValueWidth = ValueHeads * HeadDim;
  constexpr uint HeadsPerKey = ValueHeads / KeyHeads;
  constexpr uint BOffset = ConvDim + ValueWidth;
  constexpr uint AOffset = BOffset + ValueHeads;
  constexpr uint TokensPerSg = 16;
  static_assert(HeadDim == 128, "tiled GDN prepare expects HeadDim=128");
  static_assert((ConvDim % 4u) == 0u && (PackedWidth % 4u) == 0u, "4-element aligned rows");

  const uint key_head = gid.y;
  const uint tok0 = gid.x * 64u + sg * TokensPerSg;
  const uint d4 = lane * 4u;
  const uint tokens = params.tokens;

  auto load_row4 = [&](int tok_signed, uint ch4) -> float4 {
    if (tok_signed < 0) {
      return float4(*reinterpret_cast<device const bfloat4 *>(
          conv_state_in + ulong(tok_signed + 3) * ConvDim + ch4));
    }
    return float4(*reinterpret_cast<device const bfloat4 *>(packed + ulong(tok_signed) * PackedWidth + ch4));
  };

  auto load_cw4 = [&](uint ch4, thread float4 &cw0, thread float4 &cw1, thread float4 &cw2, thread float4 &cw3) {
    const device bfloat *wp = conv_weights + ulong(ch4) * 4u;
    const uint4 u0 = *reinterpret_cast<device const uint4 *>(wp);
    const uint4 u1 = *reinterpret_cast<device const uint4 *>(wp + 8u);
    const float4 r0 = float4(as_type<bfloat4>(u0.xy));
    const float4 r1 = float4(as_type<bfloat4>(u0.zw));
    const float4 r2 = float4(as_type<bfloat4>(u1.xy));
    const float4 r3 = float4(as_type<bfloat4>(u1.zw));
    cw0 = float4(r0.x, r1.x, r2.x, r3.x);
    cw1 = float4(r0.y, r1.y, r2.y, r3.y);
    cw2 = float4(r0.z, r1.z, r2.z, r3.z);
    cw3 = float4(r0.w, r1.w, r2.w, r3.w);
  };

  auto conv_silu4 = [&](float4 t0, float4 t1, float4 t2, float4 t3, float4 cw0, float4 cw1, float4 cw2,
                        float4 cw3) -> float4 {
    float4 sum = ((t0 * cw0 + t1 * cw1) + t2 * cw2) + t3 * cw3;
    sum = float4(bfloat4(sum));
    return float4(bfloat4(float4(splash_silu(sum.x), splash_silu(sum.y), splash_silu(sum.z), splash_silu(sum.w))));
  };

  if (tok0 < tokens) {
    const uint count = min(TokensPerSg, tokens - tok0);

    // Query stream: conv + SiLU + warp RMSNorm + 1/128 scale.
    {
      const uint ch = key_head * HeadDim + d4;
      float4 cw0, cw1, cw2, cw3;
      load_cw4(ch, cw0, cw1, cw2, cw3);
      float4 t0 = load_row4(int(tok0) - 3, ch);
      float4 t1 = load_row4(int(tok0) - 2, ch);
      float4 t2 = load_row4(int(tok0) - 1, ch);
      for (uint r = 0u; r < count; ++r) {
        const uint tok = tok0 + r;
        const float4 t3 = load_row4(int(tok), ch);
        const float4 act = conv_silu4(t0, t1, t2, t3, cw0, cw1, cw2, cw3);
        const float ss = simd_sum(act.x * act.x + act.y * act.y + act.z * act.z + act.w * act.w);
        const float inv = rsqrt(ss / float(HeadDim) + kRmsEpsilon);
        *reinterpret_cast<device bfloat4 *>(q + ulong(tok) * KeyWidth + ch) =
            bfloat4(float4(bfloat4(act * inv)) * 0.0078125f);
        t0 = t1;
        t1 = t2;
        t2 = t3;
      }
    }

    // Key stream: conv + SiLU + warp RMSNorm + 1/sqrt(128) scale.
    {
      const uint q_ch = key_head * HeadDim + d4;
      const uint ch = KeyWidth + q_ch;
      float4 cw0, cw1, cw2, cw3;
      load_cw4(ch, cw0, cw1, cw2, cw3);
      float4 t0 = load_row4(int(tok0) - 3, ch);
      float4 t1 = load_row4(int(tok0) - 2, ch);
      float4 t2 = load_row4(int(tok0) - 1, ch);
      for (uint r = 0u; r < count; ++r) {
        const uint tok = tok0 + r;
        const float4 t3 = load_row4(int(tok), ch);
        const float4 act = conv_silu4(t0, t1, t2, t3, cw0, cw1, cw2, cw3);
        const float ss = simd_sum(act.x * act.x + act.y * act.y + act.z * act.z + act.w * act.w);
        const float inv = rsqrt(ss / float(HeadDim) + kRmsEpsilon);
        *reinterpret_cast<device bfloat4 *>(k + ulong(tok) * KeyWidth + q_ch) =
            bfloat4(float4(bfloat4(act * inv)) * 0.08838834765f);
        t0 = t1;
        t1 = t2;
        t2 = t3;
      }
    }

    // Value streams: conv + SiLU for each value head of this key head.
    for (uint head = 0u; head < HeadsPerKey; ++head) {
      const uint v_off = (key_head * HeadsPerKey + head) * HeadDim + d4;
      const uint ch = 2u * KeyWidth + v_off;
      float4 cw0, cw1, cw2, cw3;
      load_cw4(ch, cw0, cw1, cw2, cw3);
      float4 t0 = load_row4(int(tok0) - 3, ch);
      float4 t1 = load_row4(int(tok0) - 2, ch);
      float4 t2 = load_row4(int(tok0) - 1, ch);
      for (uint r = 0u; r < count; ++r) {
        const uint tok = tok0 + r;
        const float4 t3 = load_row4(int(tok), ch);
        const float4 act = conv_silu4(t0, t1, t2, t3, cw0, cw1, cw2, cw3);
        *reinterpret_cast<device bfloat4 *>(v + ulong(tok) * ValueWidth + v_off) = bfloat4(act);
        t0 = t1;
        t1 = t2;
        t2 = t3;
      }
    }

    // Gates (beta, decay) for all 16 tokens in this simdgroup.
    if (lane < count) {
      const uint tok = tok0 + lane;
      device const bfloat *packed_row = packed + ulong(tok) * PackedWidth;
      for (uint sub = 0u; sub < HeadsPerKey; ++sub) {
        const uint vh = key_head * HeadsPerKey + sub;
        const ulong gate = ulong(tok) * ValueHeads + vh;
        const GdnGates gates = gdn_gates(packed_row, dt_bias, a_scale, BOffset, AOffset, vh);
        beta[gate] = gates.beta;
        decay[gate] = gates.decay;
      }
    }
  }

  // Write carried convolution state (last 3 inputs) once from gid.x == 0, sg == 0.
  if (gid.x == 0u && sg == 0u) {
    const GdnConvHistory carry = gdn_conv_history(conv_state_in, packed, ConvDim, PackedWidth, tokens);
    const uint query_ch = key_head * HeadDim + d4;
    const uint key_ch = KeyWidth + query_ch;
    const uint val_base = 2u * KeyWidth + key_head * HeadsPerKey * HeadDim + d4;
    for (uint row = 0u; row < SPLASH_GDN_CONVOLUTION_TAPS - 1u; ++row) {
      device const bfloat *src_row = carry.row_of[row];
      device bfloat *dst_row = conv_state_out + ulong(row) * ConvDim;
      *reinterpret_cast<device bfloat4 *>(dst_row + query_ch) =
          *reinterpret_cast<device const bfloat4 *>(src_row + query_ch);
      *reinterpret_cast<device bfloat4 *>(dst_row + key_ch) =
          *reinterpret_cast<device const bfloat4 *>(src_row + key_ch);
      for (uint sub = 0u; sub < HeadsPerKey; ++sub) {
        const uint ch = val_base + sub * HeadDim;
        *reinterpret_cast<device bfloat4 *>(dst_row + ch) = *reinterpret_cast<device const bfloat4 *>(src_row + ch);
      }
    }
  }
}

#define GDN_PREPARE_PREFILL_ENTRY(Name, KeyHeads, ValueHeads, HeadDim,        \
                                  ConvDim, PackedWidth)                       \
  kernel void Name(                                                           \
      device const bfloat *packed [[buffer(0)]],                              \
      device const bfloat *conv_weights [[buffer(1)]],                        \
      device const bfloat *conv_state_in [[buffer(2)]],                       \
      device bfloat *conv_state_out [[buffer(3)]],                            \
      device bfloat *q [[buffer(4)]], device bfloat *k [[buffer(5)]],         \
      device bfloat *v [[buffer(6)]],                                         \
      device const float *a_scale [[buffer(7)]],                              \
      device const bfloat *dt_bias [[buffer(8)]],                             \
      device float *decay [[buffer(9)]], device bfloat *beta [[buffer(10)]],  \
      constant GDNPrefillParams &params [[buffer(11)]],                       \
      uint2 gid [[threadgroup_position_in_grid]],                             \
      uint lane [[thread_index_in_simdgroup]],                                \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                   \
    gdn_prepare_prefill_tiled_phase<KeyHeads, ValueHeads, HeadDim, ConvDim,   \
                                    PackedWidth>(                             \
        packed, conv_weights, conv_state_in, conv_state_out, q, k, v, a_scale,\
        dt_bias, decay, beta, params, gid, lane, simd_group);                 \
  }

GDN_PREPARE_PREFILL_ENTRY(prefill_gdn_prepare, 16, 48, 128, 10240, 16640)
GDN_PREPARE_PREFILL_ENTRY(prefill_gdn_prepare_vh32, 16, 32, 128, 8192, 12544)
GDN_PREPARE_PREFILL_ENTRY(prefill_gdn_prepare_vh64, 16, 64, 128, 12288, 20736)
// Qwen3.8-Flash-Next packs the 48-head rows to 16512 columns.
GDN_PREPARE_PREFILL_ENTRY(prefill_gdn_prepare_p16512, 16, 48, 128, 10240, 16512)
#undef GDN_PREPARE_PREFILL_ENTRY

// Batched multi-sequence GDN prefill prepare: grid (max_tokens * KeyHeads, sequences, 1).
#define GDN_PREPARE_PREFILL_BATCH_ENTRY(Name, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth) \
  kernel void Name(                                                                                \
      device const bfloat *packed [[buffer(0)]],                                                   \
      device const bfloat *conv_weights [[buffer(1)]],                                             \
      device bfloat *q [[buffer(2)]], device bfloat *k [[buffer(3)]],                              \
      device bfloat *v [[buffer(4)]],                                                              \
      device const float *a_scale [[buffer(5)]],                                                   \
      device const bfloat *dt_bias [[buffer(6)]],                                                  \
      device float *decay [[buffer(7)]], device bfloat *beta [[buffer(8)]],                        \
      device const SplashLaneRows *layout [[buffer(9)]],                                           \
      constant GDNPrefillBatchParams &params [[buffer(10)]],                                       \
      constant uint64_t *lanes [[buffer(11)]],                                                     \
      uint2 gid [[threadgroup_position_in_grid]],                                                  \
      uint thread_index [[thread_index_in_threadgroup]],                                           \
      uint lane [[thread_index_in_simdgroup]],                                                     \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                                        \
    if (gid.y >= params.sequences) return;                                                         \
    const SplashLaneRows lr = layout[gid.y];                                                       \
    if (gid.x >= lr.rows * KeyHeads) return;                                                       \
    threadgroup float reductions[8];                                                               \
    const ulong pack_off = ulong(lr.first) * PackedWidth;                                          \
    const ulong key_off = ulong(lr.first) * KeyHeads * HeadDim;                                    \
    const ulong val_off = ulong(lr.first) * ValueHeads * HeadDim;                                  \
    const ulong gate_off = ulong(lr.first) * ValueHeads;                                           \
    device const bfloat *conv_in = splash_lane_ptr<const bfloat>(lanes, 0, gid.y);                 \
    device bfloat *conv_out = splash_lane_ptr<bfloat>(lanes, 1, gid.y);                            \
    device bfloat *conv_cap = splash_lane_ptr<bfloat>(lanes, 2, gid.y);                            \
    const GDNPrefillParams seq_params{lr.rows};                                                    \
    gdn_prepare_prefill_phase<KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth>(                \
        packed + pack_off, conv_weights, conv_in, conv_out,                                        \
        q + key_off, k + key_off, v + val_off, a_scale, dt_bias,                                   \
        decay + gate_off, beta + gate_off, seq_params, reductions, gid.x, thread_index, lane,      \
        simd_group);                                                                               \
    const uint cap_spec = params.capture_row[gid.y];                                               \
    const uint cap_row = cap_spec & GDN_BATCH_CAPTURE_ROW_MASK;                                    \
    if (gid.x < KeyHeads && (cap_spec & GDN_BATCH_HAS_CONV_CAP) != 0 && cap_row > 0) {             \
      constexpr uint HeadsPerKey = ValueHeads / KeyHeads;                                          \
      const uint key_head = gid.x;                                                                 \
      const uint query_channel = key_head * HeadDim + thread_index;                                \
      const uint key_channel = KeyHeads * HeadDim + query_channel;                                 \
      const uint value_channel = 2 * KeyHeads * HeadDim + key_head * HeadsPerKey * HeadDim + thread_index; \
      const GdnConvHistory carry =                                                                 \
          gdn_conv_history(conv_in, packed + pack_off, ConvDim, PackedWidth, cap_row);             \
      for (uint row = 0; row < SPLASH_GDN_CONVOLUTION_TAPS - 1; ++row) {                           \
        for (uint head = 0; head < HeadsPerKey + 2; ++head) {                                      \
          const uint channel = head == 0   ? query_channel                                         \
                               : head == 1 ? key_channel                                           \
                                           : value_channel + (head - 2) * HeadDim;                 \
          conv_cap[row * ConvDim + channel] = carry.at(row, channel);                              \
        }                                                                                          \
      }                                                                                            \
    }                                                                                              \
  }
GDN_PREPARE_PREFILL_BATCH_ENTRY(prefill_gdn_prepare_batch, 16, 48, 128, 10240, 16640)
GDN_PREPARE_PREFILL_BATCH_ENTRY(prefill_gdn_prepare_batch_vh32, 16, 32, 128, 8192, 12544)
GDN_PREPARE_PREFILL_BATCH_ENTRY(prefill_gdn_prepare_batch_vh64, 16, 64, 128, 12288, 20736)
GDN_PREPARE_PREFILL_BATCH_ENTRY(prefill_gdn_prepare_batch_p16512, 16, 48, 128, 10240, 16512)
#undef GDN_PREPARE_PREFILL_BATCH_ENTRY

// W: the norm weights' stored type (float: a GGUF's F32 norms, _f32).
#define GDN_GATE_PREFILL_ENTRY(Name, KeyHeads, ValueHeads, HeadDim, ConvDim,  \
                               PackedWidth, W)                                \
  kernel void Name(                                                           \
      device const bfloat *recurrent [[buffer(0)]],                           \
      device const bfloat *packed [[buffer(1)]],                              \
      device const W *norm_weight [[buffer(2)]],                              \
      device bfloat *hidden [[buffer(3)]],                                    \
      constant GDNGatePrefillParams &params [[buffer(4)]],                    \
      uint task [[threadgroup_position_in_grid]],                             \
      uint thread_index [[thread_index_in_threadgroup]],                      \
      uint lane [[thread_index_in_simdgroup]],                                \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                   \
    threadgroup float reductions[4];                                          \
    gdn_gate_phase<KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth>(      \
        recurrent, packed, norm_weight, hidden, task,                         \
        (params.flags & GDN_TILED_HEADS) != 0, reductions, thread_index,      \
        lane, simd_group, (params.flags & GDN_SIGMOID_GATE) != 0);            \
  }

GDN_GATE_PREFILL_ENTRY(prefill_gdn_gate, 16, 48, 128, 10240, 16640, bfloat)
GDN_GATE_PREFILL_ENTRY(prefill_gdn_gate_vh32, 16, 32, 128, 8192, 12544, bfloat)
GDN_GATE_PREFILL_ENTRY(prefill_gdn_gate_f32, 16, 48, 128, 10240, 16640, float)
GDN_GATE_PREFILL_ENTRY(prefill_gdn_gate_vh32_f32, 16, 32, 128, 8192, 12544,
                       float)
GDN_GATE_PREFILL_ENTRY(prefill_gdn_gate_vh64, 16, 64, 128, 12288, 20736, bfloat)
GDN_GATE_PREFILL_ENTRY(prefill_gdn_gate_vh64_f32, 16, 64, 128, 12288, 20736,
                       float)
// Qwen3.8-Flash-Next's norms load as F32 from its GGUFs and its MLX images
// (model/SafetensorsImage.hpp float32Norms).
GDN_GATE_PREFILL_ENTRY(prefill_gdn_gate_p16512_f32, 16, 48, 128, 10240, 16512, float)
#undef GDN_GATE_PREFILL_ENTRY
