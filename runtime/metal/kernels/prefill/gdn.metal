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
// Chunkwise WY-Transform Gated DeltaNet Prefill (C=64, D=128)
// - Stage 1: Grid = (chunks, KeyHeads), 128 threads -> shared K@K^T & Q@K^T,
//            factored decay, parallel 4x4->8x8->16x16->32x32->64x64 triangular
//            inversion (I + A)^(-1), outputs W, U, A_qk, Gamma, TailD.
// - Parallel G=8 (chunks >= 32, inspired by TurboNAX Apache-2.0):
//   * Pass 2A: STACKED_BM8 (12.25 KiB SMEM, 60*ValueHeads TGs) -> exact FP32
//              segment boundary states H_b1 and affine operators (B_seg, M_seg).
//   * Pass 2B: Exact FP32 affine composition H = B_seg + H @ M_seg across G=8
//              segments (8 KiB SMEM, 8*ValueHeads TGs) -> H_bounds + state_out.
//   * Pass 2C: Fused state + output + RMSNorm + SiLU/Sigmoid gate directly into
//              hidden (16 KiB SMEM, 512 threads, 8*ValueHeads TGs) -> ZERO
//              S_chunks / U_tilde / recurrentRows DRAM traffic!
// - Serial Fused (1 <= chunks < 32): Same 16 KiB fused kernel with segments=1
//              (ValueHeads TGs) writing hidden + state_out directly.
// All FLA stages assume params.tokens == params.chunks * 64.
// ============================================================================

template <uint KeyHeads, uint ValueHeads, uint HeadDim>
inline void gdn_fla_stage1_phase(
    device const bfloat *q, device const bfloat *k, device const bfloat *v, device const float *decay,
    device const bfloat *beta, device half *W_out, device half *U_out, device bfloat *Aqk_out,
    device float *Gamma_out, device float *TailD_out, constant GDNFlaParams &p,
    threadgroup half *KV_stage, threadgroup half *T_h, threadgroup float *D_raw, threadgroup float *B_raw,
    threadgroup float *Gamma_all, threadgroup float *TailD, threadgroup float *LogG_all, threadgroup float *InvG,
    threadgroup float *cross, uint2 gid, uint tid, uint lane, uint sg) {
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
  threadgroup float *f_blk = reinterpret_cast<threadgroup float *>(Tmp_h); // 4 * 16 * 16 = 4 KiB <= 8 KiB

  // Compute K @ K^T and Q @ K^T directly from device bfloat (shared tK_dev).
  constexpr int kStride = int(KeyHeads * D);
  tensor<device bfloat, dextents<int, 2>, tensor_inline> tQ_dev(
      const_cast<device bfloat *>(q + (ulong(start) * KeyHeads + kh) * D), dextents<int, 2>{int(D), int(C)},
      array<int, 2>{1, kStride});
  tensor<device bfloat, dextents<int, 2>, tensor_inline> tK_dev(
      const_cast<device bfloat *>(k + (ulong(start) * KeyHeads + kh) * D), dextents<int, 2>{int(D), int(C)},
      array<int, 2>{1, kStride});
  constexpr auto desc_kk = matmul2d_descriptor(C, C, D, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc_kk, execution_simdgroups<4>> op_kk;
  auto acc_kk = op_kk.template get_destination_cooperative_tensor<decltype(tK_dev), decltype(tK_dev), float>();
  op_kk.run(tK_dev, tK_dev, acc_kk);

  // Pass 1: Compute Gamma, TailD, LogG for all HPK heads into TGEM + device, and emit causal A_qk,
  // then immediately release acc_qk registers before inversion and W/U matmuls.
  uint ok_mask = 0u;
  {
    auto acc_qk = op_kk.template get_destination_cooperative_tensor<decltype(tQ_dev), decltype(tK_dev), float>();
    op_kk.run(tQ_dev, tK_dev, acc_qk);
    for (uint sub = 0; sub < HPK; ++sub) {
      const uint vh = kh * HPK + sub;
      threadgroup float *Gamma = Gamma_all + sub * C;
      threadgroup float *LogG = LogG_all + sub * C;
      if (sub > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid < C) {
        D_raw[tid] = decay[(start + tid) * ValueHeads + vh];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (sg < 2u) {
        const float d0 = D_raw[tid];
        float x = d0;
#pragma unroll
        for (uint d = 1u; d < 32u; d <<= 1u) {
          const float s = simd_shuffle_up(x, d);
          if (lane >= d) x *= s;
        }
        Gamma[tid] = x;
        const float lg = simd_prefix_inclusive_sum(log(max(d0, 1e-30f)));
        LogG[tid] = lg;
        if (tid == 31u) {
          cross[0] = x;
          cross[2] = lg;
        }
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

      const float g_last = Gamma[63u] * cross[0];
      const bool use_factored = (g_last > 1e-30f);
      if (use_factored) ok_mask |= (1u << sub);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid < C) {
        const float g_val = (tid >= 32u) ? (Gamma[tid] * cross[0]) : Gamma[tid];
        const float td_val = (tid < 32u) ? (TailD[tid] * cross[1]) : TailD[tid];
        const float lg_val = (tid >= 32u) ? (LogG[tid] + cross[2]) : LogG[tid];
        Gamma[tid] = g_val;
        InvG[tid] = use_factored ? (1.0f / g_val) : 0.0f;
        LogG[tid] = lg_val;
        const ulong g_base = (ulong(c) * ValueHeads + vh) * C;
        Gamma_out[g_base + tid] = g_val;
        TailD_out[g_base + tid] = td_val;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const ulong aqk_base = (ulong(c) * ValueHeads + vh) * C * C;
#pragma unroll
      for (ushort i = 0; i < acc_qk.get_capacity(); ++i) {
        if (!acc_qk.is_valid_element(i)) continue;
        const auto idx = acc_qk.get_multidimensional_index(i);
        const uint r = idx[1], col = idx[0];
        float val = 0.0f;
        if (col <= r) {
          const float dec = (col == r) ? 1.0f
                            : (use_factored ? (Gamma[r] * InvG[col]) : fast::exp(LogG[r] - LogG[col]));
          val = dec * acc_qk[i];
        }
        Aqk_out[aqk_base + ulong(r) * C + col] = bfloat(val);
      }
    }
  }

  // Pass 2: Build W and U for each value head sharing K@K^T (acc_qk is now dead).
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> tKV(KV_stage, dextents<int, 2>{int(D), int(C)},
                                                                array<int, 2>{1, int(D)});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> tT(T_h, dextents<int, 2>{int(C), int(C)},
                                                               array<int, 2>{1, int(C)});
  constexpr auto desc_tw = matmul2d_descriptor(C, D, C, false, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc_tw, execution_simdgroups<4>> op_tw;

  for (uint sub = 0; sub < HPK; ++sub) {
    const uint vh = kh * HPK + sub;
    const bool use_factored = ((ok_mask >> sub) & 1u) != 0u;
    threadgroup float *Gamma = Gamma_all + sub * C;
    threadgroup float *LogG = LogG_all + sub * C;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < C) {
      B_raw[tid] = float(beta[(start + tid) * ValueHeads + vh]);
      InvG[tid] = use_factored ? (1.0f / Gamma[tid]) : 0.0f;
    }
    for (uint idx = tid * 4u; idx < C * C; idx += Threads * 4u)
      reinterpret_cast<threadgroup half4 *>(T_h + idx)[0] = half4(0.0h);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Populate A_h (strictly lower triangular) and FP32 diagonal 16x16 blocks f_blk[0..3].
#pragma unroll
    for (ushort i = 0; i < acc_kk.get_capacity(); ++i) {
      if (!acc_kk.is_valid_element(i)) continue;
      const auto idx = acc_kk.get_multidimensional_index(i);
      const uint r = idx[1], col = idx[0];
      float val = 0.0f;
      if (col < r) {
        const float dec = use_factored ? (Gamma[r] * InvG[col]) : fast::exp(LogG[r] - LogG[col]);
        val = B_raw[r] * dec * acc_kk[i];
      }
      A_h[r * C + col] = half(val);
      const uint blk_r = r >> 4, blk_c = col >> 4;
      if (blk_r == blk_c) {
        f_blk[blk_r * 256u + (r & 15u) * 16u + (col & 15u)] = val;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 1A: Simdgroup-register 4x4 -> 8x8 inversion across all 4 SGs (2 blocks/SG, 0 internal barriers).
    {
      const bool hi = (lane >= 16u);
      const uint l16 = lane & 15u;
      const uint r4 = l16 >> 2;
      const uint c4 = l16 & 3u;
      const uint hbase = hi ? 16u : 0u;
      threadgroup float *blk = f_blk + sg * 256u;
#pragma unroll
      for (uint sub8 = 0u; sub8 < 2u; ++sub8) {
        const uint b8 = sub8 * 8u;
        const uint base4 = b8 + (hi ? 4u : 0u);
        const float l_diag = (r4 > c4) ? blk[(base4 + r4) * 16u + (base4 + c4)] : 0.0f;
        const float l_off = (!hi) ? blk[(b8 + 4u + r4) * 16u + (b8 + c4)] : 0.0f;
        const float l10 = simd_shuffle(l_diag, hbase + 4u);
        const float l20 = simd_shuffle(l_diag, hbase + 8u);
        const float l21 = simd_shuffle(l_diag, hbase + 9u);
        const float l30 = simd_shuffle(l_diag, hbase + 12u);
        const float l31 = simd_shuffle(l_diag, hbase + 13u);
        const float l32 = simd_shuffle(l_diag, hbase + 14u);
        const float t10 = -l10;
        const float t21 = -l21;
        const float t32 = -l32;
        const float t20 = fma(l21, l10, -l20);
        const float t31 = fma(l32, l21, -l31);
        const float t30 = fma(-l32, t20, fma(-l31, t10, -l30));
        float t_self = (r4 == c4) ? 1.0f : 0.0f;
        if (r4 == 1u && c4 == 0u) t_self = t10;
        else if (r4 == 2u && c4 == 0u) t_self = t20;
        else if (r4 == 2u && c4 == 1u) t_self = t21;
        else if (r4 == 3u && c4 == 0u) t_self = t30;
        else if (r4 == 3u && c4 == 1u) t_self = t31;
        else if (r4 == 3u && c4 == 2u) t_self = t32;

        float s_val = 0.0f;
#pragma unroll
        for (uint kk = 0u; kk < 4u; ++kk) {
          const float tk = simd_shuffle(t_self, 16u + r4 * 4u + kk);
          const float lk = simd_shuffle(l_off, kk * 4u + c4);
          if (kk <= r4) s_val = fma(tk, lk, s_val);
        }
        float t_off = 0.0f;
#pragma unroll
        for (uint kk = 0u; kk < 4u; ++kk) {
          const float sk = simd_shuffle(s_val, r4 * 4u + kk);
          const float tk = simd_shuffle(t_self, kk * 4u + c4);
          if (kk >= c4) t_off = fma(sk, tk, t_off);
        }
        if (!hi) blk[(b8 + 4u + r4) * 16u + (b8 + c4)] = -t_off;
        if (r4 >= c4) blk[(base4 + r4) * 16u + (base4 + c4)] = t_self;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 1B: Merge 8x8 -> 16x16 per SG (32 lanes x 2 elements = 64 elems of bottom-left 8x8),
    // and store the 4 diagonal 16x16 blocks directly into T_h.
    {
      threadgroup float *blk = f_blk + sg * 256u;
#pragma unroll
      for (uint e = 0u; e < 2u; ++e) {
        const uint idx64 = lane + e * 32u;
        const uint r = idx64 >> 3, cc = idx64 & 7u;
        float s = 0.0f;
        for (uint kk = 0u; kk <= r; ++kk) s = fma(blk[(8u + r) * 16u + (8u + kk)], blk[(8u + kk) * 16u + cc], s);
        blk[r * 16u + (8u + cc)] = s;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
      for (uint e = 0u; e < 2u; ++e) {
        const uint idx64 = lane + e * 32u;
        const uint r = idx64 >> 3, cc = idx64 & 7u;
        float s = 0.0f;
        for (uint kk = cc; kk < 8u; ++kk) s = fma(blk[r * 16u + (8u + kk)], blk[kk * 16u + cc], s);
        blk[(8u + r) * 16u + cc] = -s;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint base = sg * 16u;
#pragma unroll
      for (uint e = 0u; e < 8u; ++e) {
        const uint idx256 = lane + e * 32u;
        const uint r = idx256 >> 4, cc = idx256 & 15u;
        if (r >= cc) T_h[(base + r) * C + (base + cc)] = half(blk[idx256]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 2: Merge 16x16 -> 32x32 off-diagonal blocks using 16x16x16 NAX on sg 0, 1.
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

    // Step 3: Merge 32x32 -> 64x64 off-diagonal block using 32x32x32 NAX across all 4 SGs.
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

    // W = T @ (beta * gamma * K)
    for (uint idx = tid * 4u; idx < C * D; idx += Threads * 4u) {
      const uint t = idx / D, d = idx % D;
      const float sc = B_raw[t] * Gamma[t];
      const float4 kv =
          float4(reinterpret_cast<device const bfloat4 *>(k + (ulong(start + t) * KeyHeads + kh) * D + d)[0]) * sc;
      reinterpret_cast<threadgroup half4 *>(KV_stage + idx)[0] = half4(kv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const ulong out_base = (ulong(c) * ValueHeads + vh) * C * D;
    tensor<device half, dextents<int, 2>, tensor_inline> tWout(W_out + out_base, dextents<int, 2>{int(D), int(C)},
                                                               array<int, 2>{1, int(D)});
    op_tw.run(tT, tKV, tWout);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // U = T @ (beta * V)
    for (uint idx = tid * 4u; idx < C * D; idx += Threads * 4u) {
      const uint t = idx / D, d = idx % D;
      const float sc = B_raw[t];
      const float4 vv =
          float4(reinterpret_cast<device const bfloat4 *>(v + (ulong(start + t) * ValueHeads + vh) * D + d)[0]) * sc;
      reinterpret_cast<threadgroup half4 *>(KV_stage + idx)[0] = half4(vv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<device half, dextents<int, 2>, tensor_inline> tUout(U_out + out_base, dextents<int, 2>{int(D), int(C)},
                                                               array<int, 2>{1, int(D)});
    op_tw.run(tT, tKV, tUout);
  }
}

// Pass 2A (G=8 segment-parallel, STACKED_BM8, 12.25 KiB SMEM, 128 threads):
//   seg = 0:      4 TGs/vh (32 rows each) scanning state_in -> H_b1 (FP32)
//   seg = 1..G-1: 8 TGs/vh stacking 16 rows of H_B (init 0) + 16 rows of H_M (init I)
//                 into [32, 128], sharing W, K, TailD, barriers -> B_seg, M_seg (FP32).
template <uint KeyHeads, uint ValueHeads, uint HeadDim, class State>
inline void gdn_fla_pass2a_phase(
    device const bfloat *k, device const half *W, device const half *U, device const float *Gamma_in,
    device const float *TailD_in, device const State *state_in, device float *H_b1, device float *B_seg,
    device float *M_seg, constant GDNFlaParams &p, threadgroup half *tg_h, threadgroup half *tg_buf,
    threadgroup float *tail_d, uint group, uint tid) {
  constexpr uint C = SPLASH_GDN_FLA_CHUNK; // 64
  constexpr uint D = HeadDim;              // 128
  constexpr uint G = SPLASH_GDN_FLA_SEGMENTS;
  constexpr uint P2aRows = 32;
  constexpr uint StackHalf = 16;
  constexpr uint S0Split = D / P2aRows;   // 4
  constexpr uint BmSplit = D / StackHalf; // 8
  constexpr uint S0Tgs = ValueHeads * S0Split;

  const bool is_s0 = (group < S0Tgs);
  uint seg = 0u, vh = 0u, dv0 = 0u;
  if (is_s0) {
    vh = group / S0Split;
    dv0 = (group % S0Split) * P2aRows;
  } else {
    const uint tail = group - S0Tgs;
    const uint per_seg = ValueHeads * BmSplit;
    seg = 1u + tail / per_seg;
    const uint rem = tail % per_seg;
    vh = rem / BmSplit;
    dv0 = (rem % BmSplit) * StackHalf;
  }
  const uint kh = vh / (ValueHeads / KeyHeads);
  const uint base_L = p.chunks / G;
  const uint rem_L = p.chunks % G;
  const uint start_c = seg * base_L + min(seg, rem_L);
  const uint end_c = start_c + base_L + (seg < rem_L ? 1u : 0u);

  tensor<threadgroup half, dextents<int, 2>, tensor_inline> tH_tg(
      tg_h, dextents<int, 2>{int(D), int(P2aRows)}, array<int, 2>{1, int(D)});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> tVNdec_tg(
      tg_buf, dextents<int, 2>{int(P2aRows), int(C)}, array<int, 2>{1, int(P2aRows)});
  constexpr int kStride = int(KeyHeads * D);
  tensor<device bfloat, dextents<int, 2>, tensor_inline> tK_dummy(
      const_cast<device bfloat *>(k), dextents<int, 2>{int(D), int(C)}, array<int, 2>{1, kStride});

  constexpr auto desc_upd =
      matmul2d_descriptor(P2aRows, D, C, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto desc_wh =
      matmul2d_descriptor(C, P2aRows, D, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc_upd, execution_simdgroups<4>> op_upd;
  matmul2d<desc_wh, execution_simdgroups<4>> op_wh;

  auto c_H = op_upd.template get_destination_cooperative_tensor<decltype(tVNdec_tg), decltype(tK_dummy), float>();
  const ulong st_base = (ulong(vh) * D + dv0) * D;
  if (is_s0) {
#pragma unroll
    for (ushort i = 0; i < c_H.get_capacity(); ++i) {
      if (!c_H.is_valid_element(i)) continue;
      const auto idx = c_H.get_multidimensional_index(i);
      c_H[i] = float(state_in[st_base + ulong(idx[1]) * D + idx[0]]);
    }
  } else {
#pragma unroll
    for (ushort i = 0; i < c_H.get_capacity(); ++i) {
      if (!c_H.is_valid_element(i)) continue;
      const auto idx = c_H.get_multidimensional_index(i);
      const uint r = idx[1], col = idx[0];
      c_H[i] = (r >= StackHalf && (dv0 + (r - StackHalf)) == col) ? 1.0f : 0.0f;
    }
  }

  for (uint c = start_c; c < end_c; ++c) {
    const uint start = c * C;
    const ulong chunk_base = (ulong(c) * ValueHeads + vh) * C * D;
    const ulong g_base = (ulong(c) * ValueHeads + vh) * C;
    const float decay_last = Gamma_in[g_base + C - 1u];
    if (tid < C) tail_d[tid] = TailD_in[g_base + tid];

    tensor<device bfloat, dextents<int, 2>, tensor_inline> tK(
        const_cast<device bfloat *>(k + (ulong(start) * KeyHeads + kh) * D), dextents<int, 2>{int(D), int(C)},
        array<int, 2>{1, kStride});

    // First chunk of seg >= 1: H_B = 0 => U_tilde_B = U; H_M = I => U_tilde_M = -W (skips W @ H^T).
    if (!is_s0 && c == start_c) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint ur = tid >> 1;          // 0..63
      const uint uc = (tid & 1u) * 8u;   // 0 or 8
      const float dec = tail_d[ur];
      {
        const uint4 uu = *reinterpret_cast<device const uint4 *>(U + chunk_base + ulong(ur) * D + dv0 + uc);
        const half4 u0 = half4(float4(as_type<half4>(uu.xy)) * dec);
        const half4 u1 = half4(float4(as_type<half4>(uu.zw)) * dec);
        *reinterpret_cast<threadgroup uint4 *>(tg_buf + ur * P2aRows + uc) =
            uint4(as_type<uint2>(u0), as_type<uint2>(u1));
      }
      {
        const uint4 wu = *reinterpret_cast<device const uint4 *>(W + chunk_base + ulong(ur) * D + dv0 + uc);
        const half4 w0 = half4(float4(as_type<half4>(wu.xy)) * (-dec));
        const half4 w1 = half4(float4(as_type<half4>(wu.zw)) * (-dec));
        *reinterpret_cast<threadgroup uint4 *>(tg_buf + ur * P2aRows + StackHalf + uc) =
            uint4(as_type<uint2>(w0), as_type<uint2>(w1));
      }
#pragma unroll
      for (ushort i = 0; i < c_H.get_capacity(); ++i) {
        if (!c_H.is_valid_element(i)) continue;
        c_H[i] *= decay_last;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      op_upd.run(tVNdec_tg, tK, c_H);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      continue;
    }

#pragma unroll
    for (ushort i = 0; i < c_H.get_capacity(); ++i) {
      if (!c_H.is_valid_element(i)) continue;
      const auto idx = c_H.get_multidimensional_index(i);
      tg_h[idx[1] * D + idx[0]] = half(c_H[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tensor<device half, dextents<int, 2>, tensor_inline> tW(
        const_cast<device half *>(W + chunk_base), dextents<int, 2>{int(D), int(C)}, array<int, 2>{1, int(D)});
    auto c_wh = op_wh.template get_destination_cooperative_tensor<decltype(tW), decltype(tH_tg), float>();
    op_wh.run(tW, tH_tg, c_wh);

#pragma unroll
    for (ushort i = 0; i < c_wh.get_capacity(); ++i) {
      if (!c_wh.is_valid_element(i)) continue;
      const auto idx = c_wh.get_multidimensional_index(i);
      const uint r = idx[1], col = idx[0];
      const float u_val = (is_s0 || col < StackHalf) ? float(U[chunk_base + ulong(r) * D + dv0 + col]) : 0.0f;
      tg_buf[r * P2aRows + col] = half((u_val - c_wh[i]) * tail_d[r]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (ushort i = 0; i < c_H.get_capacity(); ++i) {
      if (!c_H.is_valid_element(i)) continue;
      c_H[i] *= decay_last;
    }
    op_upd.run(tVNdec_tg, tK, c_H);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (is_s0) {
    tensor<device float, dextents<int, 2>, tensor_inline> outH(
        H_b1 + st_base, dextents<int, 2>{int(D), int(P2aRows)}, array<int, 2>{1, int(D)});
    c_H.store(outH);
  } else {
    const ulong seg_off = ((ulong(vh) * (G - 1u) + (seg - 1u)) * D + dv0) * D;
#pragma unroll
    for (ushort i = 0; i < c_H.get_capacity(); ++i) {
      if (!c_H.is_valid_element(i)) continue;
      const auto idx = c_H.get_multidimensional_index(i);
      const uint r = idx[1], col = idx[0];
      if (r < StackHalf) {
        B_seg[seg_off + ulong(r) * D + col] = c_H[i];
      } else {
        M_seg[seg_off + ulong(r - StackHalf) * D + col] = c_H[i];
      }
    }
  }
}

// Pass 2B (G=8 exact FP32 affine scan, 8 KiB SMEM, 8*ValueHeads TGs, 128 threads):
//   Starts from H_b1 and applies H = B_seg[g] + H @ M_seg[g] for g = 0..6,
//   storing H_bounds[0..5] (segment starts 2..7) and final state_out.
template <uint ValueHeads, uint HeadDim, class State>
inline void gdn_fla_pass2b_phase(
    device const float *H_b1, device const float *B_seg, device const float *M_seg, device float *H_bounds,
    device State *state_out, constant GDNFlaParams &p, threadgroup float *tg_h, uint group) {
  constexpr uint D = HeadDim; // 128
  constexpr uint G = SPLASH_GDN_FLA_SEGMENTS;
  constexpr uint DvRows = 16;
  constexpr uint DvSplit = D / DvRows; // 8
  (void)p;
  const uint vh = group / DvSplit;
  const uint dv0 = (group % DvSplit) * DvRows;
  const ulong dv_off = ulong(dv0) * D;
  const ulong st_base = ulong(vh) * D * D + dv_off;
  const ulong head_bm_base = ulong(vh) * (G - 1u) * D * D;
  const ulong head_hb_base = ulong(vh) * (G - 2u) * D * D;

  constexpr auto desc_hm =
      matmul2d_descriptor(DvRows, D, D, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_hm, execution_simdgroups<4>> op_hm;

  tensor<threadgroup float, dextents<int, 2>, tensor_inline> tH_tg(
      tg_h, dextents<int, 2>{int(D), int(DvRows)}, array<int, 2>{1, int(D)});
  tensor<device float, dextents<int, 2>, tensor_inline> tM_dummy(
      const_cast<device float *>(M_seg), dextents<int, 2>{int(D), int(D)}, array<int, 2>{1, int(D)});
  auto c_H = op_hm.template get_destination_cooperative_tensor<decltype(tH_tg), decltype(tM_dummy), float>();

  tensor<device float, dextents<int, 2>, tensor_inline> tHb1(
      const_cast<device float *>(H_b1 + st_base), dextents<int, 2>{int(D), int(DvRows)}, array<int, 2>{1, int(D)});
  c_H.load(tHb1);

  for (uint idx = 0u; idx < G - 1u; ++idx) {
    const ulong bm_off = head_bm_base + ulong(idx) * D * D;
#pragma unroll
    for (ushort i = 0; i < c_H.get_capacity(); ++i) {
      if (!c_H.is_valid_element(i)) continue;
      const auto c = c_H.get_multidimensional_index(i);
      tg_h[c[1] * D + c[0]] = c_H[i];
    }
    tensor<device float, dextents<int, 2>, tensor_inline> tB(
        const_cast<device float *>(B_seg + bm_off + dv_off), dextents<int, 2>{int(D), int(DvRows)},
        array<int, 2>{1, int(D)});
    c_H.load(tB);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tensor<device float, dextents<int, 2>, tensor_inline> tM(
        const_cast<device float *>(M_seg + bm_off), dextents<int, 2>{int(D), int(D)}, array<int, 2>{1, int(D)});
    op_hm.run(tH_tg, tM, c_H);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (idx < G - 2u) {
      tensor<device float, dextents<int, 2>, tensor_inline> tOutHB(
          H_bounds + head_hb_base + ulong(idx) * D * D + dv_off, dextents<int, 2>{int(D), int(DvRows)},
          array<int, 2>{1, int(D)});
      c_H.store(tOutHB);
    }
  }

  if constexpr (is_same<State, float>::value) {
    tensor<device float, dextents<int, 2>, tensor_inline> tSout(
        state_out + st_base, dextents<int, 2>{int(D), int(DvRows)}, array<int, 2>{1, int(D)});
    c_H.store(tSout);
  } else {
#pragma unroll
    for (ushort i = 0; i < c_H.get_capacity(); ++i) {
      if (!c_H.is_valid_element(i)) continue;
      const auto idx = c_H.get_multidimensional_index(i);
      state_out[st_base + ulong(idx[1]) * D + idx[0]] = bfloat(c_H[i]);
    }
  }
}

// Pass 2C (segments == 8) & Serial Fused Stage 2+3 (segments == 1):
//   EXACTLY 16 KiB SMEM (2x occupancy on Apple10), 16 SGs (512 threads),
//   full 128x128 FP32 c_H in cooperative registers (32 floats/thread),
//   K-split tH64 for W@H^T & Q@H^T, O = Gamma*(Q@H^T) + A_qk@U_tilde,
//   fused RMSNorm + SiLU/Sigmoid gate directly into hidden.
//   ZERO S_chunks, U_tilde, or recurrentRows DRAM traffic!
template <uint KeyHeads, uint ValueHeads, uint HeadDim, uint ConvDim, uint PackedWidth, class NormW, class State>
inline void gdn_fla_fused_out_phase(
    device const bfloat *q, device const bfloat *k, device const half *W, device const half *U,
    device const bfloat *Aqk, device const float *Gamma_in, device const float *TailD_in,
    device const bfloat *packed, device const NormW *norm_weight, device const State *state_in,
    device State *state_out, device const float *H_b1, device const float *H_bounds, device bfloat *hidden,
    constant GDNFlaParams &p, threadgroup half *buf, uint group, uint tid, uint lane, uint sg) {
  constexpr uint C = SPLASH_GDN_FLA_CHUNK; // 64
  constexpr uint D = HeadDim;              // 128
  constexpr uint Nsg = 16;
  constexpr uint TgThreads = Nsg * 32; // 512
  constexpr uint RowsPerSg = C / Nsg;  // 4
  static_assert(C == 64 && D == 128, "Fused FLA GDN requires C=64, D=128");

  const uint G = p.segments;
  const uint seg = group / ValueHeads;
  const uint vh = group % ValueHeads;
  const uint kh = vh / (ValueHeads / KeyHeads);
  const bool tiled = (p.flags & GDN_TILED_HEADS) != 0u;
  const bool sigmoid_gate = (p.flags & GDN_SIGMOID_GATE) != 0u;
  const uint out_head = gdn_output_head<KeyHeads, ValueHeads>(vh, tiled);

  const uint base_L = p.chunks / G;
  const uint rem_L = p.chunks % G;
  const uint start_c = seg * base_L + min(seg, rem_L);
  const uint end_c = start_c + base_L + (seg < rem_L ? 1u : 0u);

  constexpr auto desc_upd =
      matmul2d_descriptor(D, D, C, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto desc_wh_m =
      matmul2d_descriptor(C, D, 64, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto desc_wh_a =
      matmul2d_descriptor(C, D, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto desc_av =
      matmul2d_descriptor(C, D, C, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_upd, execution_simdgroups<Nsg>> op_upd;
  matmul2d<desc_wh_m, execution_simdgroups<Nsg>> op_wh_m;
  matmul2d<desc_wh_a, execution_simdgroups<Nsg>> op_wh_a;
  matmul2d<desc_av, execution_simdgroups<Nsg>> op_av;

  tensor<threadgroup half, dextents<int, 2>, tensor_inline> tH64(
      buf, dextents<int, 2>{64, int(D)}, array<int, 2>{1, 64});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> tVN_tg(
      buf, dextents<int, 2>{int(D), int(C)}, array<int, 2>{1, int(D)});
  threadgroup bfloat *O_bf = reinterpret_cast<threadgroup bfloat *>(buf);

  constexpr int kStride = int(KeyHeads * D);
  tensor<device bfloat, dextents<int, 2>, tensor_inline> tK_dummy(
      const_cast<device bfloat *>(k), dextents<int, 2>{int(D), int(C)}, array<int, 2>{1, kStride});
  auto c_H = op_upd.template get_destination_cooperative_tensor<decltype(tVN_tg), decltype(tK_dummy), float>();

  // Load initial segment state into FP32 cooperative registers.
  const ulong st_base = ulong(vh) * D * D;
  if (seg == 0u) {
    if constexpr (is_same<State, float>::value) {
      tensor<device float, dextents<int, 2>, tensor_inline> tSin(
          const_cast<device float *>(state_in + st_base), dextents<int, 2>{int(D), int(D)}, array<int, 2>{1, int(D)});
      c_H.load(tSin);
    } else {
#pragma unroll
      for (ushort i = 0; i < c_H.get_capacity(); ++i) {
        if (!c_H.is_valid_element(i)) continue;
        const auto idx = c_H.get_multidimensional_index(i);
        c_H[i] = float(state_in[st_base + ulong(idx[1]) * D + idx[0]]);
      }
    }
  } else if (seg == 1u) {
    tensor<device float, dextents<int, 2>, tensor_inline> tHb1(
        const_cast<device float *>(H_b1 + st_base), dextents<int, 2>{int(D), int(D)}, array<int, 2>{1, int(D)});
    c_H.load(tHb1);
  } else {
    const ulong hb_base = (ulong(vh) * (G - 2u) + (seg - 2u)) * D * D;
    tensor<device float, dextents<int, 2>, tensor_inline> tHb(
        const_cast<device float *>(H_bounds + hb_base), dextents<int, 2>{int(D), int(D)}, array<int, 2>{1, int(D)});
    c_H.load(tHb);
  }

  const uint d4 = lane * 4u;
  const float4 nw = float4(*reinterpret_cast<device const vec<NormW, 4> *>(norm_weight + d4));

  for (uint c = start_c; c < end_c; ++c) {
    const uint start = c * C;
    const ulong chunk_base = (ulong(c) * ValueHeads + vh) * C * D;
    const ulong aqk_base = (ulong(c) * ValueHeads + vh) * C * C;
    const ulong g_base = (ulong(c) * ValueHeads + vh) * C;
    const ulong qk_base = (ulong(start) * KeyHeads + kh) * D;
    const bool do_upd = (G == 1u) || (c + 1u < end_c);
    const float decay_last = do_upd ? Gamma_in[g_base + C - 1u] : 1.0f;

    tensor<device half, dextents<int, 2>, tensor_inline> tW0(
        const_cast<device half *>(W + chunk_base), dextents<int, 2>{64, int(C)}, array<int, 2>{1, int(D)});
    tensor<device half, dextents<int, 2>, tensor_inline> tW1(
        const_cast<device half *>(W + chunk_base + 64u), dextents<int, 2>{64, int(C)}, array<int, 2>{1, int(D)});
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tQ0(
        const_cast<device bfloat *>(q + qk_base), dextents<int, 2>{64, int(C)}, array<int, 2>{1, kStride});
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tQ1(
        const_cast<device bfloat *>(q + qk_base + 64u), dextents<int, 2>{64, int(C)}, array<int, 2>{1, kStride});
    tensor<device bfloat, dextents<int, 2>, tensor_inline> tA(
        const_cast<device bfloat *>(Aqk + aqk_base), dextents<int, 2>{int(C), int(C)}, array<int, 2>{1, int(C)});

    // K-half 0 of H -> buf[128, 64]
#pragma unroll
    for (ushort i = 0; i < c_H.get_capacity(); ++i) {
      if (!c_H.is_valid_element(i)) continue;
      const auto idx = c_H.get_multidimensional_index(i);
      if (idx[0] < 64) buf[idx[1] * 64 + idx[0]] = half(c_H[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto c_wh = op_wh_m.template get_destination_cooperative_tensor<decltype(tW0), decltype(tH64), float>();
    auto c_qh = op_wh_m.template get_destination_cooperative_tensor<decltype(tQ0), decltype(tH64), float>();
    op_wh_m.run(tW0, tH64, c_wh);
    op_wh_m.run(tQ0, tH64, c_qh);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // K-half 1 of H -> buf[128, 64]
#pragma unroll
    for (ushort i = 0; i < c_H.get_capacity(); ++i) {
      if (!c_H.is_valid_element(i)) continue;
      const auto idx = c_H.get_multidimensional_index(i);
      if (idx[0] >= 64) buf[idx[1] * 64 + (idx[0] - 64)] = half(c_H[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op_wh_a.run(tW1, tH64, c_wh);
    op_wh_a.run(tQ1, tH64, c_qh);

    int prev_r = -1;
    float prev_g = 1.0f;
#pragma unroll
    for (ushort i = 0; i < c_qh.get_capacity(); ++i) {
      if (!c_qh.is_valid_element(i)) continue;
      const int row = c_qh.get_multidimensional_index(i)[1];
      if (row != prev_r) {
        prev_r = row;
        prev_g = Gamma_in[g_base + uint(row)];
      }
      c_qh[i] *= prev_g;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (ushort i = 0; i < c_wh.get_capacity(); ++i) {
      if (!c_wh.is_valid_element(i)) continue;
      const auto idx = c_wh.get_multidimensional_index(i);
      const uint row = uint(idx[1]), col = uint(idx[0]);
      buf[row * D + col] = half(float(U[chunk_base + ulong(row) * D + col]) - c_wh[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // O = Gamma * (Q @ H^T) + A_qk @ U_tilde
    op_av.run(tA, tVN_tg, c_qh);

    if (do_upd) {
#pragma unroll
      for (ushort i = 0; i < c_H.get_capacity(); ++i) {
        if (!c_H.is_valid_element(i)) continue;
        c_H[i] *= decay_last;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      // Scale U_tilde in buf[64, 128] in-place by TailD[row].
#pragma unroll
      for (uint e = 0u; e < (1024u / TgThreads); ++e) {
        const uint v_idx = tid + e * TgThreads;
        const uint r = v_idx >> 4;
        const float dec = TailD_in[g_base + r];
        const uint4 vu = *reinterpret_cast<threadgroup const uint4 *>(buf + v_idx * 8u);
        const half4 v0 = half4(float4(as_type<half4>(vu.xy)) * dec);
        const half4 v1 = half4(float4(as_type<half4>(vu.zw)) * dec);
        *reinterpret_cast<threadgroup uint4 *>(buf + v_idx * 8u) = uint4(as_type<uint2>(v0), as_type<uint2>(v1));
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      tensor<device bfloat, dextents<int, 2>, tensor_inline> tK(
          const_cast<device bfloat *>(k + qk_base), dextents<int, 2>{int(D), int(C)}, array<int, 2>{1, kStride});
      op_upd.run(tVN_tg, tK, c_H);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage bfloat(O) in buf[64, 128] and run fused RMSNorm + SiLU/Sigmoid gate directly to hidden.
#pragma unroll
    for (ushort i = 0; i < c_qh.get_capacity(); ++i) {
      if (!c_qh.is_valid_element(i)) continue;
      const auto idx = c_qh.get_multidimensional_index(i);
      O_bf[uint(idx[1]) * D + uint(idx[0])] = bfloat(c_qh[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (uint rr = 0u; rr < RowsPerSg; ++rr) {
      const uint rt = sg * RowsPerSg + rr;
      const uint token = start + rt;
      const float4 val = float4(*reinterpret_cast<threadgroup const bfloat4 *>(O_bf + rt * D + d4));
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

    if (c + 1u < end_c) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (G == 1u) {
    if constexpr (is_same<State, float>::value) {
      tensor<device float, dextents<int, 2>, tensor_inline> tSout(
          state_out + st_base, dextents<int, 2>{int(D), int(D)}, array<int, 2>{1, int(D)});
      c_H.store(tSout);
    } else {
#pragma unroll
      for (ushort i = 0; i < c_H.get_capacity(); ++i) {
        if (!c_H.is_valid_element(i)) continue;
        const auto idx = c_H.get_multidimensional_index(i);
        state_out[st_base + ulong(idx[1]) * D + idx[0]] = bfloat(c_H[i]);
      }
    }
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
      device const bfloat *q [[buffer(0)]],                                    \
      device const bfloat *k [[buffer(1)]],                                    \
      device const bfloat *v [[buffer(2)]],                                    \
      device const float *decay [[buffer(3)]],                                 \
      device const bfloat *beta [[buffer(4)]],                                 \
      device half *W_out [[buffer(5)]],                                        \
      device half *U_out [[buffer(6)]],                                        \
      device bfloat *Aqk_out [[buffer(7)]],                                    \
      device float *Gamma_out [[buffer(8)]],                                   \
      device float *TailD_out [[buffer(9)]],                                   \
      constant GDNFlaParams &p [[buffer(10)]],                                 \
      uint2 gid [[threadgroup_position_in_grid]],                              \
      uint tid [[thread_index_in_threadgroup]],                                \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]]) {                            \
    threadgroup half KV_stage[SPLASH_GDN_FLA_CHUNK * HeadDim];                 \
    threadgroup half T_h[SPLASH_GDN_FLA_CHUNK * SPLASH_GDN_FLA_CHUNK];         \
    threadgroup float D_raw[SPLASH_GDN_FLA_CHUNK],                             \
        B_raw[SPLASH_GDN_FLA_CHUNK],                                           \
        Gamma_all[(ValueHeads / KeyHeads) * SPLASH_GDN_FLA_CHUNK],             \
        TailD[SPLASH_GDN_FLA_CHUNK],                                           \
        LogG_all[(ValueHeads / KeyHeads) * SPLASH_GDN_FLA_CHUNK],              \
        InvG[SPLASH_GDN_FLA_CHUNK], cross[3];                                  \
    gdn_fla_stage1_phase<KeyHeads, ValueHeads, HeadDim>(                       \
        q, k, v, decay, beta, W_out, U_out, Aqk_out, Gamma_out, TailD_out, p,  \
        KV_stage, T_h, D_raw, B_raw, Gamma_all, TailD, LogG_all, InvG, cross,  \
        gid, tid, lane, sg);                                                   \
  }
GDN_FLA_STAGE1_ENTRY(prefill_gdn_fla_stage1, 16, 48, 128)
GDN_FLA_STAGE1_ENTRY(prefill_gdn_fla_stage1_vh32, 16, 32, 128)
GDN_FLA_STAGE1_ENTRY(prefill_gdn_fla_stage1_vh64, 16, 64, 128)
#undef GDN_FLA_STAGE1_ENTRY

#define GDN_FLA_PASS2A_KERNEL(Name, KeyHeads, ValueHeads, HeadDim, State)      \
  kernel void Name(                                                            \
      device const bfloat *k [[buffer(0)]],                                    \
      device const half *W [[buffer(1)]],                                      \
      device const half *U [[buffer(2)]],                                      \
      device const float *Gamma_in [[buffer(3)]],                              \
      device const float *TailD_in [[buffer(4)]],                              \
      device const State *state_in [[buffer(5)]],                              \
      device float *H_b1 [[buffer(6)]],                                        \
      device float *B_seg [[buffer(7)]],                                       \
      device float *M_seg [[buffer(8)]],                                       \
      constant GDNFlaParams &p [[buffer(9)]],                                  \
      uint group [[threadgroup_position_in_grid]],                             \
      uint tid [[thread_index_in_threadgroup]]) {                              \
    threadgroup half tg_h[32 * HeadDim];                                       \
    threadgroup half tg_buf[SPLASH_GDN_FLA_CHUNK * 32];                        \
    threadgroup float tail_d[SPLASH_GDN_FLA_CHUNK];                            \
    gdn_fla_pass2a_phase<KeyHeads, ValueHeads, HeadDim, State>(                \
        k, W, U, Gamma_in, TailD_in, state_in, H_b1, B_seg, M_seg, p, tg_h,    \
        tg_buf, tail_d, group, tid);                                           \
  }
#define GDN_FLA_PASS2A_ENTRY(Name, KeyHeads, ValueHeads, HeadDim)              \
  GDN_FLA_PASS2A_KERNEL(Name, KeyHeads, ValueHeads, HeadDim, float)            \
  GDN_FLA_PASS2A_KERNEL(Name##_bf16_state, KeyHeads, ValueHeads, HeadDim, bfloat)
GDN_FLA_PASS2A_ENTRY(prefill_gdn_fla_pass2a, 16, 48, 128)
GDN_FLA_PASS2A_ENTRY(prefill_gdn_fla_pass2a_vh32, 16, 32, 128)
GDN_FLA_PASS2A_ENTRY(prefill_gdn_fla_pass2a_vh64, 16, 64, 128)
#undef GDN_FLA_PASS2A_ENTRY
#undef GDN_FLA_PASS2A_KERNEL

#define GDN_FLA_PASS2B_KERNEL(Name, ValueHeads, HeadDim, State)                \
  kernel void Name(                                                            \
      device const float *H_b1 [[buffer(0)]],                                  \
      device const float *B_seg [[buffer(1)]],                                 \
      device const float *M_seg [[buffer(2)]],                                 \
      device float *H_bounds [[buffer(3)]],                                    \
      device State *state_out [[buffer(4)]],                                   \
      constant GDNFlaParams &p [[buffer(5)]],                                  \
      uint group [[threadgroup_position_in_grid]]) {                           \
    threadgroup float tg_h[16 * HeadDim];                                      \
    gdn_fla_pass2b_phase<ValueHeads, HeadDim, State>(                          \
        H_b1, B_seg, M_seg, H_bounds, state_out, p, tg_h, group);              \
  }
#define GDN_FLA_PASS2B_ENTRY(Name, ValueHeads, HeadDim)                        \
  GDN_FLA_PASS2B_KERNEL(Name, ValueHeads, HeadDim, float)                      \
  GDN_FLA_PASS2B_KERNEL(Name##_bf16_state, ValueHeads, HeadDim, bfloat)
GDN_FLA_PASS2B_ENTRY(prefill_gdn_fla_pass2b, 48, 128)
GDN_FLA_PASS2B_ENTRY(prefill_gdn_fla_pass2b_vh32, 32, 128)
GDN_FLA_PASS2B_ENTRY(prefill_gdn_fla_pass2b_vh64, 64, 128)
#undef GDN_FLA_PASS2B_ENTRY
#undef GDN_FLA_PASS2B_KERNEL

#define GDN_FLA_FUSED_KERNEL(Name, KeyHeads, ValueHeads, HeadDim, ConvDim,     \
                             PackedWidth, NormW, State)                        \
  kernel void Name(                                                            \
      device const bfloat *q [[buffer(0)]],                                    \
      device const bfloat *k [[buffer(1)]],                                    \
      device const half *W [[buffer(2)]],                                      \
      device const half *U [[buffer(3)]],                                      \
      device const bfloat *Aqk [[buffer(4)]],                                  \
      device const float *Gamma_in [[buffer(5)]],                              \
      device const float *TailD_in [[buffer(6)]],                              \
      device const bfloat *packed [[buffer(7)]],                               \
      device const NormW *norm_weight [[buffer(8)]],                           \
      device const State *state_in [[buffer(9)]],                              \
      device State *state_out [[buffer(10)]],                                  \
      device const float *H_b1 [[buffer(11)]],                                 \
      device const float *H_bounds [[buffer(12)]],                             \
      device bfloat *hidden [[buffer(13)]],                                    \
      constant GDNFlaParams &p [[buffer(14)]],                                 \
      uint group [[threadgroup_position_in_grid]],                             \
      uint tid [[thread_index_in_threadgroup]],                                \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]]) {                            \
    threadgroup half buf[HeadDim * SPLASH_GDN_FLA_CHUNK];                      \
    gdn_fla_fused_out_phase<KeyHeads, ValueHeads, HeadDim, ConvDim,            \
                            PackedWidth, NormW, State>(                        \
        q, k, W, U, Aqk, Gamma_in, TailD_in, packed, norm_weight, state_in,    \
        state_out, H_b1, H_bounds, hidden, p, buf, group, tid, lane, sg);      \
  }
#define GDN_FLA_FUSED_ENTRY(Name, KeyHeads, ValueHeads, HeadDim, ConvDim,      \
                            PackedWidth, NormW)                                \
  GDN_FLA_FUSED_KERNEL(Name, KeyHeads, ValueHeads, HeadDim, ConvDim,           \
                       PackedWidth, NormW, float)                              \
  GDN_FLA_FUSED_KERNEL(Name##_bf16_state, KeyHeads, ValueHeads, HeadDim,       \
                       ConvDim, PackedWidth, NormW, bfloat)
GDN_FLA_FUSED_ENTRY(prefill_gdn_fla_fused, 16, 48, 128, 10240, 16640, bfloat)
GDN_FLA_FUSED_ENTRY(prefill_gdn_fla_fused_f32, 16, 48, 128, 10240, 16640, float)
GDN_FLA_FUSED_ENTRY(prefill_gdn_fla_fused_vh32, 16, 32, 128, 8192, 12544, bfloat)
GDN_FLA_FUSED_ENTRY(prefill_gdn_fla_fused_vh32_f32, 16, 32, 128, 8192, 12544, float)
GDN_FLA_FUSED_ENTRY(prefill_gdn_fla_fused_vh64, 16, 64, 128, 12288, 20736, bfloat)
GDN_FLA_FUSED_ENTRY(prefill_gdn_fla_fused_vh64_f32, 16, 64, 128, 12288, 20736, float)
GDN_FLA_FUSED_ENTRY(prefill_gdn_fla_fused_p16512_f32, 16, 48, 128, 10240, 16512, float)
#undef GDN_FLA_FUSED_ENTRY
#undef GDN_FLA_FUSED_KERNEL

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
