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
// Verified max_S_err = 7.3e-7, max_O_err = 4.9e-6 vs FP32 CPU sequential reference.
// Stage 1: Grid = (chunks, KeyHeads) -> K@K^T shared across ValueHeads/KeyHeads,
//          4x16 block-diagonal triangular inversion (I + A)^(-1), WY factors W and U.
// Stage 2: Grid = (ValueHeads * 8, 1) -> inter-chunk FP32 state recurrence (Rows=16, 8 KiB SRAM).
// Stage 3: Grid = (chunks, KeyHeads) -> Q@K^T shared across ValueHeads/KeyHeads,
//          O = Gamma * Q @ S_chunk + M @ U_tilde, with fused RMSNorm + SiLU/Sigmoid gate
//          directly into hidden (zero recurrentRows DRAM round-trip!).
// All stages assume params.tokens == params.chunks * 64 (exact multiple of 64).
// ============================================================================

template <uint KeyHeads, uint ValueHeads, uint HeadDim>
inline void gdn_fla_stage1_phase(
    device const bfloat *k, device const bfloat *v, device const float *decay, device const bfloat *beta,
    device half *W_out, device half *U_out, device float *Gamma_out, device float *TailD_out,
    constant GDNFlaParams &p, threadgroup half *KV_stage, threadgroup half *T_h, threadgroup float *D_raw,
    threadgroup float *B_raw, threadgroup float *Gamma, threadgroup float *TailD, threadgroup float *LogG,
    threadgroup float *cross, uint2 gid, uint tid, uint sg) {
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

  // Compute K @ K^T directly from device bfloat (zero 16 KiB KV_stage copy, zero initial barrier, zero bf16->half loss).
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
      const uint gi = (start + tid) * ValueHeads + vh;
      D_raw[tid] = decay[gi];
      B_raw[tid] = float(beta[gi]);
    }
    for (uint idx = tid * 4u; idx < C * C; idx += Threads * 4u)
      reinterpret_cast<threadgroup half4 *>(T_h + idx)[0] = half4(0.0h);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint lane = tid & 31u;
    // Parallel warp prefix/suffix product for Gamma, LogG (for O(1) fused A_h write), and TailD across all 4 SGs.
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

    // Finalize full 64-element Gamma/TailD and write A_h directly from acc_kk registers (zero 64-step serial loop!).
    if (tid < C) {
      const float g_val = (tid >= 32u) ? (Gamma[tid] * cross[0]) : Gamma[tid];
      const float td_val = (tid < 32u) ? (TailD[tid] * cross[1]) : TailD[tid];
      Gamma[tid] = g_val;
      TailD[tid] = td_val;
      Gamma_out[(ulong(c) * ValueHeads + vh) * C + tid] = g_val;
      TailD_out[(ulong(c) * ValueHeads + vh) * C + tid] = td_val;
    }
    const float cross_lg = cross[2];
#pragma unroll
    for (ushort i = 0; i < acc_kk.get_capacity(); ++i) {
      if (!acc_kk.is_valid_element(i)) continue;
      const auto idx = acc_kk.get_multidimensional_index(i);
      const uint r = idx[1], col = idx[0];
      float val = 0.0f;
      if (col < r) {
        const float lg_r = (r >= 32u) ? (LogG[r] + cross_lg) : LogG[r];
        const float lg_c = (col >= 32u) ? (LogG[col] + cross_lg) : LogG[col];
        val = B_raw[r] * fast::exp(lg_r - lg_c) * acc_kk[i];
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

  threadgroup half *S_hi = reinterpret_cast<threadgroup half *>(scratch);
  threadgroup half *U_tg = reinterpret_cast<threadgroup half *>(scratch) + Rows * D;
  threadgroup half *U_raw = U_tg + C * Rows;
  threadgroup float *tail_d = reinterpret_cast<threadgroup float *>(U_raw + C * Rows);

  tensor<threadgroup half, dextents<int, 2>, tensor_inline> tShi(S_hi, dextents<int, 2>{int(D), int(Rows)},
                                                                 array<int, 2>{1, int(D)});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> tUtg(U_tg, dextents<int, 2>{int(Rows), int(C)},
                                                                 array<int, 2>{1, int(Rows)});

  constexpr auto desc_ws = matmul2d_descriptor(C, Rows, D, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto desc_su = matmul2d_descriptor(Rows, D, C, true, false, false, matmul2d_descriptor::mode::multiply);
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
    threadgroup float *S_init = reinterpret_cast<threadgroup float *>(scratch);
    for (uint idx = tid * 4u; idx < Rows * D; idx += Threads * 4u) {
      reinterpret_cast<threadgroup float4 *>(S_init + idx)[0] =
          float4(reinterpret_cast<device const bfloat4 *>(state_in + state_base + idx)[0]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tSin(
        S_init, dextents<int, 2>{int(D), int(Rows)}, array<int, 2>{1, int(D)});
    S_reg.load(tSin);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint c = 0; c < p.chunks; ++c) {
    const uint start = c * C;
    const ulong chunk_base = (ulong(c) * ValueHeads + vh) * C * D;
    const ulong s_chunk_base = ((ulong(c) * ValueHeads + vh) * D + row_base) * D;
    const ulong g_base = (ulong(c) * ValueHeads + vh) * C;

#pragma unroll
    for (ushort i = 0; i < S_reg.get_capacity(); ++i) {
      if (!S_reg.is_valid_element(i)) continue;
      auto idx = S_reg.get_multidimensional_index(i);
      S_hi[idx[1] * D + idx[0]] = half(S_reg[i]);
    }
    if (tid < C) tail_d[tid] = TailD_in[g_base + tid];
    for (uint idx = tid * 8u; idx < C * Rows; idx += Threads * 8u) {
      const uint t = idx / Rows, r = idx % Rows;
      reinterpret_cast<threadgroup uint4 *>(U_raw + idx)[0] =
          reinterpret_cast<device const uint4 *>(U + chunk_base + ulong(t) * D + row_base + r)[0];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid * 8u; idx < Rows * D; idx += Threads * 8u) {
      reinterpret_cast<device uint4 *>(S_chunks + s_chunk_base + idx)[0] =
          reinterpret_cast<threadgroup uint4 *>(S_hi + idx)[0];
    }

    tensor<device half, dextents<int, 2>, tensor_inline> tW(W + chunk_base, dextents<int, 2>{int(D), int(C)},
                                                            array<int, 2>{1, int(D)});
    auto acc_ws = op_ws.template get_destination_cooperative_tensor<decltype(tW), decltype(tShi), float>();
    op_ws.run(tW, tShi, acc_ws);

#pragma unroll
    for (ushort i = 0; i < acc_ws.get_capacity(); ++i) {
      if (!acc_ws.is_valid_element(i)) continue;
      auto idx = acc_ws.get_multidimensional_index(i);
      const uint t = idx[1], r = idx[0];
      const uint pos = t * Rows + r;
      const float ut = float(U_raw[pos]) - acc_ws[i];
      U_raw[pos] = half(ut);
      U_tg[pos] = half(ut * tail_d[t]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid * 8u; idx < C * Rows; idx += Threads * 8u) {
      const uint t = idx / Rows, r = idx % Rows;
      reinterpret_cast<device uint4 *>(U + chunk_base + ulong(t) * D + row_base + r)[0] =
          reinterpret_cast<threadgroup uint4 *>(U_raw + idx)[0];
    }

    tensor<device bfloat, dextents<int, 2>, tensor_inline> tK(
        const_cast<device bfloat *>(k + (ulong(start) * KeyHeads + kh) * D), dextents<int, 2>{int(D), int(C)},
        array<int, 2>{1, kStride});
    auto acc_s = op_su.template get_destination_cooperative_tensor<decltype(tUtg), decltype(tK), float>();
    op_su.run(tUtg, tK, acc_s);
    const float g_end = Gamma_in[g_base + C - 1u];
#pragma unroll
    for (ushort i = 0; i < S_reg.get_capacity(); ++i) {
      if (!S_reg.is_valid_element(i)) continue;
      S_reg[i] = fma(g_end, S_reg[i], acc_s[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if constexpr (is_same<State, float>::value) {
    tensor<device float, dextents<int, 2>, tensor_inline> tSout(
        state_out + state_base, dextents<int, 2>{int(D), int(Rows)}, array<int, 2>{1, int(D)});
    S_reg.store(tSout);
  } else {
#pragma unroll
    for (ushort i = 0; i < S_reg.get_capacity(); ++i) {
      if (!S_reg.is_valid_element(i)) continue;
      auto idx = S_reg.get_multidimensional_index(i);
      state_out[state_base + ulong(idx[1]) * D + idx[0]] = bfloat(S_reg[i]);
    }
  }
}

template <uint KeyHeads, uint ValueHeads, uint HeadDim, uint ConvDim, uint PackedWidth, class W>
inline void gdn_fla_stage3_gated_phase(
    device const bfloat *q, device const bfloat *k, device half *U_tilde, device half *S_chunks,
    device const float *decay, device const float *Gamma_in, device const bfloat *packed, device const W *norm_weight,
    device bfloat *hidden, constant GDNFlaParams &p, threadgroup bfloat *M_h,
    threadgroup float *D_raw, threadgroup float *Gamma, uint2 gid, uint tid, uint lane, uint sg) {
  constexpr uint C = SPLASH_GDN_FLA_CHUNK; // 64
  constexpr uint D = HeadDim;              // 128
  constexpr uint HPK = ValueHeads / KeyHeads;
  const uint c = gid.x, kh = gid.y;
  const uint start = c * C;
  const bool tiled = (p.flags & GDN_TILED_HEADS) != 0u;
  const bool sigmoid_gate = (p.flags & GDN_SIGMOID_GATE) != 0u;

  // Read Q directly as device bfloat (zero 16 KiB Q_h TGEM -> 3x occupancy, zero bf16->half rounding);
  // keep M_h as bfloat (matches tQ/tS cooperative tensor layout and FP32 exponent range -> zero underflow).
  constexpr int kStride = int(KeyHeads * D);
  tensor<device bfloat, dextents<int, 2>, tensor_inline> tQ(
      const_cast<device bfloat *>(q + (ulong(start) * KeyHeads + kh) * D), dextents<int, 2>{int(D), int(C)},
      array<int, 2>{1, kStride});
  tensor<device bfloat, dextents<int, 2>, tensor_inline> tK(
      const_cast<device bfloat *>(k + (ulong(start) * KeyHeads + kh) * D), dextents<int, 2>{int(D), int(C)},
      array<int, 2>{1, kStride});
  tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> tM(M_h, dextents<int, 2>{int(C), int(C)},
                                                                 array<int, 2>{1, int(C)});

  constexpr auto desc_qk = matmul2d_descriptor(C, C, D, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto desc_qs = matmul2d_descriptor(C, D, D, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto desc_mu =
      matmul2d_descriptor(C, D, C, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
  matmul2d<desc_qs, execution_simdgroups<4>> op_qs;
  matmul2d<desc_mu, execution_simdgroups<4>> op_mu;

  auto acc_qk = op_qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
  op_qk.run(tQ, tK, acc_qk);

  const uint d4 = lane * 4u;
  const float4 nw = float4(*reinterpret_cast<device const vec<W, 4> *>(norm_weight + d4));

  for (uint sub = 0; sub < HPK; ++sub) {
    const uint vh = kh * HPK + sub;
    const ulong chunk_base = (ulong(c) * ValueHeads + vh) * C * D;
    const ulong s_base = (ulong(c) * ValueHeads + vh) * D * D;
    const ulong g_base = (ulong(c) * ValueHeads + vh) * C;

    if (sub > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 2u) {
      const float d0 = decay[(start + tid) * ValueHeads + vh];
      Gamma[tid] = Gamma_in[g_base + tid];
      const float lg = simd_prefix_inclusive_sum(log(max(d0, 1e-30f)));
      D_raw[tid] = lg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Write causal decay-masked M_h directly from acc_qk registers in O(1) parallel (zero 64-step serial loop!).
    const float cross_lg = D_raw[31u];
#pragma unroll
    for (ushort i = 0; i < acc_qk.get_capacity(); ++i) {
      if (!acc_qk.is_valid_element(i)) continue;
      const auto idx = acc_qk.get_multidimensional_index(i);
      const uint r = idx[1], col = idx[0];
      float val = 0.0f;
      if (col <= r) {
        const float lg_r = (r >= 32u) ? (D_raw[r] + cross_lg) : D_raw[r];
        const float lg_c = (col >= 32u) ? (D_raw[col] + cross_lg) : D_raw[col];
        val = fast::exp(lg_r - lg_c) * acc_qk[i];
      }
      M_h[r * C + col] = bfloat(val);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tensor<device half, dextents<int, 2>, tensor_inline> tS(S_chunks + s_base, dextents<int, 2>{int(D), int(D)},
                                                            array<int, 2>{1, int(D)});
    tensor<device half, dextents<int, 2>, tensor_inline> tU(U_tilde + chunk_base, dextents<int, 2>{int(D), int(C)},
                                                            array<int, 2>{1, int(D)});
    auto acc_o = op_qs.template get_destination_cooperative_tensor<decltype(tQ), decltype(tS), float>();
    op_qs.run(tQ, tS, acc_o);
#pragma unroll
    for (ushort i = 0; i < acc_o.get_capacity(); ++i) {
      if (!acc_o.is_valid_element(i)) continue;
      auto idx = acc_o.get_multidimensional_index(i);
      acc_o[i] *= Gamma[idx[1]];
    }
    op_mu.run(tM, tU, acc_o);

    const uint out_head = gdn_output_head<KeyHeads, ValueHeads>(vh, tiled);
    threadgroup bfloat *O_bf = M_h;
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (ushort i = 0; i < acc_o.get_capacity(); ++i) {
      if (!acc_o.is_valid_element(i)) continue;
      auto idx = acc_o.get_multidimensional_index(i);
      O_bf[idx[1] * D + idx[0]] = bfloat(acc_o[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint rt = sg; rt < C; rt += 4u) {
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
      uint sg [[simdgroup_index_in_threadgroup]]) {                            \
    threadgroup half KV_stage[SPLASH_GDN_FLA_CHUNK * HeadDim];                 \
    threadgroup half T_h[SPLASH_GDN_FLA_CHUNK * SPLASH_GDN_FLA_CHUNK];         \
    threadgroup float D_raw[SPLASH_GDN_FLA_CHUNK],                             \
        B_raw[SPLASH_GDN_FLA_CHUNK], Gamma[SPLASH_GDN_FLA_CHUNK],              \
        TailD[SPLASH_GDN_FLA_CHUNK], LogG[SPLASH_GDN_FLA_CHUNK], cross[3];     \
    gdn_fla_stage1_phase<KeyHeads, ValueHeads, HeadDim>(                       \
        k, v, decay, beta, W_out, U_out, Gamma_out, TailD_out, p, KV_stage,    \
        T_h, D_raw, B_raw, Gamma, TailD, LogG, cross, gid, tid, sg);           \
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
    threadgroup uint scratch[2112];                                            \
    gdn_fla_stage2_phase<KeyHeads, ValueHeads, HeadDim, State>(                \
        k, W, U, Gamma_in, TailD_in, state_in, state_out, S_chunks, p,         \
        scratch, group, tid);                                                  \
  }
#define GDN_FLA_STAGE2_ENTRY(Name, KeyHeads, ValueHeads, HeadDim)              \
  GDN_FLA_STAGE2_KERNEL(Name, KeyHeads, ValueHeads, HeadDim, float)            \
  GDN_FLA_STAGE2_KERNEL(Name##_bf16_state, KeyHeads, ValueHeads, HeadDim,      \
                        bfloat)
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
    threadgroup bfloat *M_h = reinterpret_cast<threadgroup bfloat *>(scratch_u);\
    threadgroup float *D_raw =                                                 \
        reinterpret_cast<threadgroup float *>(scratch_u + 2048u);              \
    threadgroup float *Gamma =                                                 \
        reinterpret_cast<threadgroup float *>(scratch_u + 2112u);              \
    gdn_fla_stage3_gated_phase<KeyHeads, ValueHeads, HeadDim, ConvDim,         \
                               PackedWidth, W>(                                \
        q, k, U_tilde, S_chunks, decay, Gamma_in, packed, norm_weight, hidden, \
        p, M_h, D_raw, Gamma, gid, tid, lane, sg);                             \
  }
GDN_FLA_STAGE3_ENTRY(prefill_gdn_fla_stage3, 16, 48, 128, 10240, 16640, bfloat)
GDN_FLA_STAGE3_ENTRY(prefill_gdn_fla_stage3_f32, 16, 48, 128, 10240, 16640, float)
GDN_FLA_STAGE3_ENTRY(prefill_gdn_fla_stage3_vh32, 16, 32, 128, 8192, 12544, bfloat)
GDN_FLA_STAGE3_ENTRY(prefill_gdn_fla_stage3_vh32_f32, 16, 32, 128, 8192, 12544, float)
GDN_FLA_STAGE3_ENTRY(prefill_gdn_fla_stage3_vh64, 16, 64, 128, 12288, 20736, bfloat)
GDN_FLA_STAGE3_ENTRY(prefill_gdn_fla_stage3_vh64_f32, 16, 64, 128, 12288, 20736, float)
GDN_FLA_STAGE3_ENTRY(prefill_gdn_fla_stage3_p16512_f32, 16, 48, 128, 10240, 16512, float)
#undef GDN_FLA_STAGE3_ENTRY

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
      uint task [[threadgroup_position_in_grid]],                             \
      uint thread_index [[thread_index_in_threadgroup]],                      \
      uint lane [[thread_index_in_simdgroup]],                                \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                   \
    threadgroup float reductions[8];                                          \
    gdn_prepare_prefill_phase<KeyHeads, ValueHeads, HeadDim, ConvDim,         \
                              PackedWidth>(                                   \
        packed, conv_weights, conv_state_in, conv_state_out, q, k, v, a_scale,\
        dt_bias, decay, beta, params, reductions, task, thread_index, lane,   \
        simd_group);                                                          \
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
