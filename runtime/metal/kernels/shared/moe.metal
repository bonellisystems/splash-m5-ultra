#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/lane_bindings.h"
#include "metal/kernels/common/moe_expert_slab.h"
#include "metal/kernels/common/short_convolution_row.h"
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

// Routes group rows by expert so each tile streams its weights once. Each row
// carries top_k routed experts plus the Shared slices of the shared expert
// (ids `experts` on, moe_shared_slice), weighted by the sigmoid of the
// block's scalar gate (SharedGate) or by 1.
//
// One row per threadgroup: thread e holds expert e's score, the threadgroup
// reduces the shared expert's F32 scalar gate with a fixed partial-sum order,
// and simdgroup 0 orders the experts, descending score then ascending id,
// which is the order the shape's routing and tie-break contract requires.
// Scores and routing weights are fp32: on real 35B router rows, top-8 sets
// chosen from bf16-rounded scores differ from the fp64 choice on 12-15% of
// rows (fp32: at most 0.0024%), and bf16 weights round a fifth of the
// combine's outputs away from bf16 of its exact sum. The router
// (ops::MoeRouter) then weights the top_k experts by the softmax of their
// scores, or by each one's sigmoid over the sum of theirs
// (SigmoidNormalized), summed in rank order. A biased selection
// (ops::MoeShape::selectionBias) of a sigmoid router without a shared expert
// ranks expert e by sigmoid(score) + bias[e] instead, and weights the top_k
// by their sigmoids, which its biases only ranked, times its routing's scale.
enum class MoeRouter : uint { Softmax, SigmoidNormalized };
// A selection's rows, top_k and weights' scale, of its parameters:
// MoeRouteParams, or a biased selection's MoeBiasedRouteParams.
inline uint moe_route_rows(constant MoeRouteParams &params) { return params.rows; }
inline uint moe_route_rows(constant MoeBiasedRouteParams &params) { return params.route.rows; }
inline uint moe_route_top_k(constant MoeRouteParams &params) { return params.top_k; }
inline uint moe_route_top_k(constant MoeBiasedRouteParams &params) { return params.route.top_k; }
inline float moe_route_scale(constant MoeRouteParams &) { return 1.0f; }
inline float moe_route_scale(constant MoeBiasedRouteParams &params) { return params.scale; }
// Row `group`'s selection of Slots expert slots, one per thread, biased with
// MoeBiasedRouteParams (Params). Each kernel runs it out of line, through
// moe_route_select or moe_route_select_biased.
template <uint Slots, MoeRouter Router, uint Shared, bool SharedGate, class Params>
__attribute__((always_inline)) inline void
moe_route_selection(device const float *scores, device const float *bias, device bfloat *input,
                    device const float *shared_gate, device uint *selected, device float *routing_weights,
                    constant Params &params, uint group, uint thread_index, uint simd_lane, uint simd_group,
                    threadgroup float *row_scores, threadgroup float *ordered, threadgroup float *scalar_partials) {
  constexpr bool Biased = is_same<Params, MoeBiasedRouteParams>::value;
  constexpr uint Simdgroups = Slots / 32;
  constexpr uint ExpertsPerLane = Slots / 32;
  const uint row = group;
  if (row >= moe_route_rows(params))
    return;
  // A biased selection's logits, whose sigmoids weigh its experts.
  device const float *row_logits = Biased ? scores + ulong(row) * Slots : nullptr;
  if constexpr (Biased)
    row_scores[thread_index] = thread_index < params.route.experts
                                   ? splash_sigmoid(row_logits[thread_index]) + bias[thread_index]
                                   : -numeric_limits<float>::infinity();
  else
    row_scores[thread_index] =
        thread_index < params.experts
            ? scores[ulong(row) * Slots + thread_index]
            : -numeric_limits<float>::infinity();

  if constexpr (SharedGate) {
    device bfloat *row_input = input + ulong(row) * params.input_size;
    float scalar = 0.0f;
    for (uint dimension = thread_index; dimension < params.input_size;
         dimension += Slots) {
      scalar += float(row_input[dimension]) *
                shared_gate[dimension];
    }
    scalar = simd_sum(scalar);
    if (simd_lane == 0)
      scalar_partials[simd_group] = scalar;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // The row's first route: the shared slices' threads route theirs first.
  ulong row_routes;
  if constexpr (Shared > 0) {
    row_routes = ulong(row) * (params.top_k + Shared);
    // Thread s routes shared slice s, the row's route top_k + s.
    if (thread_index < Shared) {
      const uint route = params.top_k + thread_index;
      float total = 0.0f;
      if constexpr (SharedGate)
        for (uint partial = 0; partial < Simdgroups; ++partial)
          total += scalar_partials[partial];
      selected[row_routes + route] = params.experts + thread_index;
      routing_weights[row_routes + route] = SharedGate ? splash_sigmoid(total) : 1.0f;
    }
  }
  if (simd_group != 0)
    return;
  if constexpr (Shared == 0)
    row_routes = ulong(row) * moe_route_top_k(params);
  // Lane l holds experts l, l + 32, ... Each rank takes the highest remaining
  // score and the lowest expert id among ties.
  float lane_scores[ExpertsPerLane];
  for (uint slot = 0; slot < ExpertsPerLane; ++slot)
    lane_scores[slot] = row_scores[simd_lane + 32 * slot];
  for (uint rank = 0; rank < moe_route_top_k(params); ++rank) {
    float best = -numeric_limits<float>::infinity();
    uint best_slot = 0;
    for (uint slot = 0; slot < ExpertsPerLane; ++slot) {
      if (lane_scores[slot] > best) {
        best = lane_scores[slot];
        best_slot = slot;
      }
    }
    const float row_best = simd_max(best);
    const uint candidate =
        best == row_best ? simd_lane + 32 * best_slot : 0xFFFFFFFFu;
    const uint winner = simd_min(candidate);
    if (candidate == winner)
      lane_scores[best_slot] = -numeric_limits<float>::infinity();
    if (simd_lane == 0) {
      // A biased selection's winner's sigmoid weighs it; its bias only ranked it.
      ordered[rank] = Biased ? splash_sigmoid(row_logits[winner]) : row_best;
      selected[row_routes + rank] = winner;
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (uint rank = simd_lane; rank < moe_route_top_k(params); rank += 32) {
    float denominator = 0.0f;
    if constexpr (Router == MoeRouter::Softmax) {
      for (uint other = 0; other < moe_route_top_k(params); ++other) {
        denominator +=
            fast::exp2((ordered[other] - ordered[0]) * 1.44269504089f);
      }
      routing_weights[row_routes + rank] =
          fast::exp2((ordered[rank] - ordered[0]) * 1.44269504089f) /
          denominator;
    } else {
      // A biased selection's ordered holds the sigmoids.
      for (uint other = 0; other < moe_route_top_k(params); ++other)
        denominator += Biased ? ordered[other] : splash_sigmoid(ordered[other]);
      routing_weights[row_routes + rank] = (Biased ? ordered[rank] : splash_sigmoid(ordered[rank])) /
                                           (denominator + 1e-20f) * moe_route_scale(params);
    }
  }
}
template <uint Slots, MoeRouter Router, uint Shared, bool SharedGate>
inline void moe_route_select(device const float *scores, device bfloat *input,
                             device const float *shared_gate, device uint *selected,
                             device float *routing_weights,
                             constant MoeRouteParams &params, uint group,
                             uint thread_index, uint simd_lane,
                             uint simd_group, threadgroup float *row_scores,
                             threadgroup float *ordered,
                             threadgroup float *scalar_partials) {
  moe_route_selection<Slots, Router, Shared, SharedGate>(scores, nullptr, input, shared_gate, selected,
                                                         routing_weights, params, group, thread_index, simd_lane,
                                                         simd_group, row_scores, ordered, scalar_partials);
}
template <uint Slots>
inline void moe_route_select_biased(device const float *scores, device const float *bias, device uint *selected,
                                    device float *routing_weights, constant MoeBiasedRouteParams &p, uint row,
                                    uint thread_index, uint simd_lane, uint simd_group,
                                    threadgroup float *row_scores, threadgroup float *ordered) {
  moe_route_selection<Slots, MoeRouter::SigmoidNormalized, 0, false>(scores, bias, nullptr, nullptr, selected,
                                                                     routing_weights, p, row, thread_index,
                                                                     simd_lane, simd_group, row_scores, ordered,
                                                                     nullptr);
}

// The router's fp32 scores (kernels/shared/gguf_float.metal) in rows of
// Slots expert slots and, with a gated shared expert, the F32 shared-expert
// scalar gate, each routing a compiled routing (ops::kCompiledMoeRoutings)
// under its select suffix: the softmax one on SPLASH_MOE_EXPERT_SLOTS slots
// or (_e512) SPLASH_MOE_WIDE_EXPERT_SLOTS, Qwen3.8-Flash-Next's 512 experts,
// and Flint's on SPLASH_MOE_EXPERT_SLOTS, its 256.
#define MOE_ROUTE_SELECT_BODY(Slots, Router, Shared, SharedGate, input, shared_gate) \
    threadgroup float row_scores[Slots];                                       \
    threadgroup float ordered[Slots];                                          \
    threadgroup float scalar_partials[Slots / 32];                             \
    moe_route_select<Slots, Router, Shared, SharedGate>(                       \
        scores, input, shared_gate, selected, routing_weights, params, group,  \
        thread_index, simd_lane, simd_group, row_scores, ordered,              \
        scalar_partials);
#define MOE_ROUTE_SELECT_ENTRY(Name, Slots, Router, Shared)                    \
  kernel void Name(                                                            \
      device const float *scores [[buffer(0)]],                                \
      device bfloat *input [[buffer(1)]],                                      \
      device const float *shared_gate [[buffer(2)]],                           \
      device uint *selected [[buffer(3)]],                                     \
      device float *routing_weights [[buffer(4)]],                             \
      constant MoeRouteParams &params [[buffer(5)]],                           \
      uint group [[threadgroup_position_in_grid]],                             \
      uint thread_index [[thread_index_in_threadgroup]],                       \
      uint simd_lane [[thread_index_in_simdgroup]],                            \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                    \
    MOE_ROUTE_SELECT_BODY(Slots, Router, Shared, true, input, shared_gate)     \
  }
// A shared expert without the gate, which reads neither the input nor a gate.
#define MOE_ROUTE_SELECT_UNGATED_ENTRY(Name, Slots, Router, Shared)            \
  kernel void Name(                                                            \
      device const float *scores [[buffer(0)]],                                \
      device uint *selected [[buffer(1)]],                                     \
      device float *routing_weights [[buffer(2)]],                             \
      constant MoeRouteParams &params [[buffer(3)]],                           \
      uint group [[threadgroup_position_in_grid]],                             \
      uint thread_index [[thread_index_in_threadgroup]],                       \
      uint simd_lane [[thread_index_in_simdgroup]],                            \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                    \
    MOE_ROUTE_SELECT_BODY(Slots, Router, Shared, false, nullptr, nullptr)      \
  }
MOE_ROUTE_SELECT_ENTRY(moe_route_select_f32, SPLASH_MOE_EXPERT_SLOTS, MoeRouter::Softmax, 1)
MOE_ROUTE_SELECT_ENTRY(moe_route_select_f32_e512, SPLASH_MOE_WIDE_EXPERT_SLOTS, MoeRouter::Softmax, 1)
MOE_ROUTE_SELECT_UNGATED_ENTRY(moe_route_select_f32_sigmoid_s2, SPLASH_MOE_EXPERT_SLOTS,
                               MoeRouter::SigmoidNormalized, 2)
#undef MOE_ROUTE_SELECT_UNGATED_ENTRY
#undef MOE_ROUTE_SELECT_ENTRY
#undef MOE_ROUTE_SELECT_BODY

// Fused BF16 decode router GEMV + shared-expert scalar gate + softmax + tie-broken top-K
// (+ optional 0-bit exact plain8_quantize_rows_packed into out_packed):
// Eliminates 40 router-logit DRAM round-trips + 40 moe_route_select_f32 + 40 plain8_quantize_rows_packed!
// RowsPerTg = 1 (rows <= 16): Grid {rows, 1, 1}, Threads {512, 1, 1} (16 SGs, 4 experts/iter, 6.1 KiB TGEM).
// RowsPerTg = 2 (17 <= rows <= 32): Grid {(rows + 1) / 2, 1, 1}, Threads {512, 1, 1} (halves weight reads,
// 12.2 KiB TGEM, SG 0 & SG 1 select top-K for both rows in parallel!).
template <uint RowsPerTg, bool EmitQ8>
inline void moe_router_fused_bf16_impl(
    device const bfloat *input, device const bfloat *router_weights,
    device const float *shared_gate, device uint *selected,
    device float *routing_weights, device uchar *out_packed,
    constant MoeRouteParams &params, uint group, uint thread_index,
    uint simd_lane, uint simd_group,
    threadgroup bfloat *x_tg, threadgroup float *row_scores,
    threadgroup float *ordered, threadgroup float *scalar_partials,
    threadgroup float *sg_max, threadgroup uint *sg_fin) {
#pragma clang fp reassociate(off)
  constexpr uint Slots = SPLASH_MOE_EXPERT_SLOTS;
  constexpr uint ExpertsPerLane = Slots / 32u;
  const uint K = params.input_size;
  const uint vec8 = K >> 3u;
  const uint row0 = group * RowsPerTg;
  if (row0 >= params.rows) return;
  const bool has_r1 = (RowsPerTg == 2u) && (row0 + 1u < params.rows);

  // Stage 1: Load input row(s) into x_tg, compute exact 256-thread shared_gate dot product,
  // and (if EmitQ8) accumulate per-row amax/fin in the same pass!
  const uint r_half = (RowsPerTg == 2u) ? (thread_index >> 8u) : 0u;
  const uint ltid = thread_index & 255u;
  const uint lsg = ltid >> 5u;
  const bool active_half = (RowsPerTg == 1u) ? (thread_index < 256u) : (r_half == 0u || has_r1);
  float4 qx0 = float4(0.0f), qx1 = float4(0.0f);
  if (active_half) {
    const uint row = row0 + r_half;
    device const bfloat *row_in = input + ulong(row) * K;
    threadgroup bfloat *xt = x_tg + r_half * 2048u;
    float amax = 0.0f;
    uint fin = 1u;
    if (ltid < vec8) {
      const uint4 xv = *reinterpret_cast<device const uint4 *>(row_in + ltid * 8u);
      *reinterpret_cast<threadgroup uint4 *>(xt + ltid * 8u) = xv;
      if constexpr (EmitQ8) {
        qx0 = float4(as_type<bfloat4>(xv.xy));
        qx1 = float4(as_type<bfloat4>(xv.zw));
        if (!isfinite(qx0.x) || !isfinite(qx0.y) || !isfinite(qx0.z) || !isfinite(qx0.w) ||
            !isfinite(qx1.x) || !isfinite(qx1.y) || !isfinite(qx1.z) || !isfinite(qx1.w)) {
          fin = 0u;
        }
        amax = max(max(max(fabs(qx0.x), fabs(qx0.y)), max(fabs(qx0.z), fabs(qx0.w))),
                   max(max(fabs(qx1.x), fabs(qx1.y)), max(fabs(qx1.z), fabs(qx1.w))));
      }
    }
    if constexpr (EmitQ8) {
      amax = simd_max(amax);
      fin = simd_and(fin);
      if (simd_lane == 0u) {
        sg_max[r_half * 8u + lsg] = amax;
        sg_fin[r_half * 8u + lsg] = fin;
      }
    }
    float scalar = 0.0f;
    for (uint d = ltid; d < K; d += 256u)
      scalar += float(row_in[d]) * shared_gate[d];
    scalar = simd_sum(scalar);
    if (simd_lane == 0u) scalar_partials[r_half * 8u + lsg] = scalar;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Stage 1b: Emit shared slice route and (if EmitQ8) exact plain8_quantize_rows_packed codes & scales.
  if (active_half) {
    const uint row = row0 + r_half;
    if (ltid == 0u) {
      float total = 0.0f;
      for (uint partial = 0u; partial < 8u; ++partial)
        total += scalar_partials[r_half * 8u + partial];
      const ulong row_routes = ulong(row) * (params.top_k + 1u);
      selected[row_routes + params.top_k] = params.experts;
      routing_weights[row_routes + params.top_k] = splash_sigmoid(total);
    }
    if constexpr (EmitQ8) {
      threadgroup const float *rm = sg_max + r_half * 8u;
      threadgroup const uint *rf = sg_fin + r_half * 8u;
      const float row_max = max(max(max(rm[0], rm[1]), max(rm[2], rm[3])),
                                max(max(rm[4], rm[5]), max(rm[6], rm[7])));
      const bool row_fin = (rf[0] & rf[1] & rf[2] & rf[3] & rf[4] & rf[5] & rf[6] & rf[7]) != 0u;
      const float scale = row_fin ? (row_max / 127.0f) : NAN;
      const float inv = (row_fin && row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
      device int8_t *out_codes = reinterpret_cast<device int8_t *>(out_packed);
      device float *out_scales = reinterpret_cast<device float *>(out_packed + ulong(params.rows) * K);
      if (ltid == 0u) out_scales[row] = scale;
      if (ltid < vec8) {
        const float4 q0 = clamp(rint(qx0 * inv), float4(-127.0f), float4(127.0f));
        const float4 q1 = clamp(rint(qx1 * inv), float4(-127.0f), float4(127.0f));
        device char4 *out4 = reinterpret_cast<device char4 *>(out_codes + ulong(row) * K + ltid * 8u);
        out4[0] = char4(int(q0.x), int(q0.y), int(q0.z), int(q0.w));
        out4[1] = char4(int(q1.x), int(q1.y), int(q1.z), int(q1.w));
      }
    }
  }

  // Stage 2: 16 SGs compute router BF16->FP32 dot products across all 256 experts (16 experts/SG).
  const uint e0 = simd_group * 16u;
  if constexpr (RowsPerTg == 1u) {
    for (uint eb = 0u; eb < 16u; eb += 4u) {
      const uint e = e0 + eb;
      float4 a0_0 = float4(0.0f), a0_1 = float4(0.0f);
      float4 a1_0 = float4(0.0f), a1_1 = float4(0.0f);
      float4 a2_0 = float4(0.0f), a2_1 = float4(0.0f);
      float4 a3_0 = float4(0.0f), a3_1 = float4(0.0f);
      const bool v0 = (e + 0u) < params.experts;
      const bool v1 = (e + 1u) < params.experts;
      const bool v2 = (e + 2u) < params.experts;
      const bool v3 = (e + 3u) < params.experts;
      device const bfloat *w0 = router_weights + ulong(v0 ? (e + 0u) : 0u) * K;
      device const bfloat *w1 = router_weights + ulong(v1 ? (e + 1u) : 0u) * K;
      device const bfloat *w2 = router_weights + ulong(v2 ? (e + 2u) : 0u) * K;
      device const bfloat *w3 = router_weights + ulong(v3 ? (e + 3u) : 0u) * K;
      for (uint k_step = 0u; k_step < K; k_step += 256u) {
        const uint k_off = k_step + simd_lane * 8u;
        if (k_off < K) {
          const uint4 xv = *reinterpret_cast<threadgroup const uint4 *>(x_tg + k_off);
          const float4 x0 = float4(as_type<bfloat4>(xv.xy));
          const float4 x1 = float4(as_type<bfloat4>(xv.zw));
          if (v0) {
            const uint4 wv = *reinterpret_cast<device const uint4 *>(w0 + k_off);
            a0_0 = fma(x0, float4(as_type<bfloat4>(wv.xy)), a0_0);
            a0_1 = fma(x1, float4(as_type<bfloat4>(wv.zw)), a0_1);
          }
          if (v1) {
            const uint4 wv = *reinterpret_cast<device const uint4 *>(w1 + k_off);
            a1_0 = fma(x0, float4(as_type<bfloat4>(wv.xy)), a1_0);
            a1_1 = fma(x1, float4(as_type<bfloat4>(wv.zw)), a1_1);
          }
          if (v2) {
            const uint4 wv = *reinterpret_cast<device const uint4 *>(w2 + k_off);
            a2_0 = fma(x0, float4(as_type<bfloat4>(wv.xy)), a2_0);
            a2_1 = fma(x1, float4(as_type<bfloat4>(wv.zw)), a2_1);
          }
          if (v3) {
            const uint4 wv = *reinterpret_cast<device const uint4 *>(w3 + k_off);
            a3_0 = fma(x0, float4(as_type<bfloat4>(wv.xy)), a3_0);
            a3_1 = fma(x1, float4(as_type<bfloat4>(wv.zw)), a3_1);
          }
        }
      }
      const auto reduce_pair = [](float4 p0, float4 p1) -> float {
        const float4 s = p0 + p1;
        return simd_sum((s.x + s.y) + (s.z + s.w));
      };
      const float s0 = reduce_pair(a0_0, a0_1);
      const float s1 = reduce_pair(a1_0, a1_1);
      const float s2 = reduce_pair(a2_0, a2_1);
      const float s3 = reduce_pair(a3_0, a3_1);
      if (simd_lane == 0u) {
        row_scores[e + 0u] = v0 ? s0 : -numeric_limits<float>::infinity();
        row_scores[e + 1u] = v1 ? s1 : -numeric_limits<float>::infinity();
        row_scores[e + 2u] = v2 ? s2 : -numeric_limits<float>::infinity();
        row_scores[e + 3u] = v3 ? s3 : -numeric_limits<float>::infinity();
      }
    }
  } else {
    for (uint eb = 0u; eb < 16u; eb += 2u) {
      const uint e = e0 + eb;
      float4 r0_e0_0 = float4(0.0f), r0_e0_1 = float4(0.0f);
      float4 r0_e1_0 = float4(0.0f), r0_e1_1 = float4(0.0f);
      float4 r1_e0_0 = float4(0.0f), r1_e0_1 = float4(0.0f);
      float4 r1_e1_0 = float4(0.0f), r1_e1_1 = float4(0.0f);
      const bool v0 = (e + 0u) < params.experts;
      const bool v1 = (e + 1u) < params.experts;
      device const bfloat *w0 = router_weights + ulong(v0 ? (e + 0u) : 0u) * K;
      device const bfloat *w1 = router_weights + ulong(v1 ? (e + 1u) : 0u) * K;
      for (uint k_step = 0u; k_step < K; k_step += 256u) {
        const uint k_off = k_step + simd_lane * 8u;
        if (k_off < K) {
          const uint4 x0v = *reinterpret_cast<threadgroup const uint4 *>(x_tg + k_off);
          const float4 x0_0 = float4(as_type<bfloat4>(x0v.xy));
          const float4 x0_1 = float4(as_type<bfloat4>(x0v.zw));
          float4 x1_0 = float4(0.0f), x1_1 = float4(0.0f);
          if (has_r1) {
            const uint4 x1v = *reinterpret_cast<threadgroup const uint4 *>(x_tg + 2048u + k_off);
            x1_0 = float4(as_type<bfloat4>(x1v.xy));
            x1_1 = float4(as_type<bfloat4>(x1v.zw));
          }
          if (v0) {
            const uint4 wv = *reinterpret_cast<device const uint4 *>(w0 + k_off);
            const float4 w0f = float4(as_type<bfloat4>(wv.xy));
            const float4 w1f = float4(as_type<bfloat4>(wv.zw));
            r0_e0_0 = fma(x0_0, w0f, r0_e0_0);
            r0_e0_1 = fma(x0_1, w1f, r0_e0_1);
            if (has_r1) {
              r1_e0_0 = fma(x1_0, w0f, r1_e0_0);
              r1_e0_1 = fma(x1_1, w1f, r1_e0_1);
            }
          }
          if (v1) {
            const uint4 wv = *reinterpret_cast<device const uint4 *>(w1 + k_off);
            const float4 w0f = float4(as_type<bfloat4>(wv.xy));
            const float4 w1f = float4(as_type<bfloat4>(wv.zw));
            r0_e1_0 = fma(x0_0, w0f, r0_e1_0);
            r0_e1_1 = fma(x0_1, w1f, r0_e1_1);
            if (has_r1) {
              r1_e1_0 = fma(x1_0, w0f, r1_e1_0);
              r1_e1_1 = fma(x1_1, w1f, r1_e1_1);
            }
          }
        }
      }
      const auto reduce_pair = [](float4 p0, float4 p1) -> float {
        const float4 s = p0 + p1;
        return simd_sum((s.x + s.y) + (s.z + s.w));
      };
      const float s0_0 = reduce_pair(r0_e0_0, r0_e0_1);
      const float s0_1 = reduce_pair(r0_e1_0, r0_e1_1);
      const float s1_0 = has_r1 ? reduce_pair(r1_e0_0, r1_e0_1) : 0.0f;
      const float s1_1 = has_r1 ? reduce_pair(r1_e1_0, r1_e1_1) : 0.0f;
      if (simd_lane == 0u) {
        row_scores[e + 0u] = v0 ? s0_0 : -numeric_limits<float>::infinity();
        row_scores[e + 1u] = v1 ? s0_1 : -numeric_limits<float>::infinity();
        if (has_r1) {
          row_scores[Slots + e + 0u] = v0 ? s1_0 : -numeric_limits<float>::infinity();
          row_scores[Slots + e + 1u] = v1 ? s1_1 : -numeric_limits<float>::infinity();
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Stage 3: Exact tie-broken top-K + softmax (SG 0 handles row0, SG 1 handles row1 in parallel!).
  if (simd_group >= RowsPerTg) return;
  const uint row = row0 + simd_group;
  if (row >= params.rows) return;
  threadgroup const float *scores_r = row_scores + simd_group * Slots;
  threadgroup float *ordered_r = ordered + simd_group * Slots;
  const ulong row_routes = ulong(row) * (params.top_k + 1u);

  float lane_scores[ExpertsPerLane];
  for (uint slot = 0u; slot < ExpertsPerLane; ++slot)
    lane_scores[slot] = scores_r[simd_lane + 32u * slot];
  for (uint rank = 0u; rank < params.top_k; ++rank) {
    float best = -numeric_limits<float>::infinity();
    uint best_slot = 0u;
    for (uint slot = 0u; slot < ExpertsPerLane; ++slot) {
      if (lane_scores[slot] > best) {
        best = lane_scores[slot];
        best_slot = slot;
      }
    }
    const float row_best = simd_max(best);
    const uint candidate = best == row_best ? simd_lane + 32u * best_slot : 0xFFFFFFFFu;
    const uint winner = simd_min(candidate);
    if (candidate == winner) lane_scores[best_slot] = -numeric_limits<float>::infinity();
    if (simd_lane == 0u) {
      ordered_r[rank] = row_best;
      selected[row_routes + rank] = winner;
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (uint rank = simd_lane; rank < params.top_k; rank += 32u) {
    float denominator = 0.0f;
    for (uint other = 0u; other < params.top_k; ++other)
      denominator += fast::exp2((ordered_r[other] - ordered_r[0]) * 1.44269504089f);
    routing_weights[row_routes + rank] =
        fast::exp2((ordered_r[rank] - ordered_r[0]) * 1.44269504089f) / denominator;
  }
}

#define MOE_ROUTER_FUSED_BF16_ENTRY(Name, RowsPerTg)                                                          \
  kernel void Name(device const bfloat *input [[buffer(0)]], device const bfloat *router_weights [[buffer(1)]],\
                   device const float *shared_gate [[buffer(2)]], device uint *selected [[buffer(3)]],        \
                   device float *routing_weights [[buffer(4)]], constant MoeRouteParams &params [[buffer(5)]],\
                   uint group [[threadgroup_position_in_grid]],                                               \
                   uint thread_index [[thread_index_in_threadgroup]],                                         \
                   uint simd_lane [[thread_index_in_simdgroup]],                                              \
                   uint simd_group [[simdgroup_index_in_threadgroup]]) {                                      \
    threadgroup bfloat x_tg[RowsPerTg * 2048];                                                                \
    threadgroup float row_scores[RowsPerTg * SPLASH_MOE_EXPERT_SLOTS];                                        \
    threadgroup float ordered[RowsPerTg * SPLASH_MOE_EXPERT_SLOTS];                                           \
    threadgroup float scalar_partials[RowsPerTg * 8];                                                         \
    moe_router_fused_bf16_impl<RowsPerTg, false>(input, router_weights, shared_gate, selected,                \
                                                 routing_weights, nullptr, params, group, thread_index,       \
                                                 simd_lane, simd_group, x_tg, row_scores, ordered,            \
                                                 scalar_partials, nullptr, nullptr);                          \
  }                                                                                                           \
  kernel void Name##_q8(device const bfloat *input [[buffer(0)]],                                             \
                        device const bfloat *router_weights [[buffer(1)]],                                    \
                        device const float *shared_gate [[buffer(2)]], device uint *selected [[buffer(3)]],   \
                        device float *routing_weights [[buffer(4)]], device uchar *out_packed [[buffer(5)]],  \
                        constant MoeRouteParams &params [[buffer(6)]],                                        \
                        uint group [[threadgroup_position_in_grid]],                                          \
                        uint thread_index [[thread_index_in_threadgroup]],                                    \
                        uint simd_lane [[thread_index_in_simdgroup]],                                         \
                        uint simd_group [[simdgroup_index_in_threadgroup]]) {                                 \
    threadgroup bfloat x_tg[RowsPerTg * 2048];                                                                \
    threadgroup float row_scores[RowsPerTg * SPLASH_MOE_EXPERT_SLOTS];                                        \
    threadgroup float ordered[RowsPerTg * SPLASH_MOE_EXPERT_SLOTS];                                           \
    threadgroup float scalar_partials[RowsPerTg * 8];                                                         \
    threadgroup float sg_max[RowsPerTg * 8];                                                                  \
    threadgroup uint sg_fin[RowsPerTg * 8];                                                                   \
    moe_router_fused_bf16_impl<RowsPerTg, true>(input, router_weights, shared_gate, selected,                 \
                                                routing_weights, out_packed, params, group, thread_index,     \
                                                simd_lane, simd_group, x_tg, row_scores, ordered,             \
                                                scalar_partials, sg_max, sg_fin);                             \
  }
MOE_ROUTER_FUSED_BF16_ENTRY(moe_router_fused_bf16_f32, 1)
MOE_ROUTER_FUSED_BF16_ENTRY(moe_router_fused_bf16_f32_r2, 2)
#undef MOE_ROUTER_FUSED_BF16_ENTRY

// The biased selection on SPLASH_MOE_EXPERT_SLOTS slots.
kernel void moe_route_select_f32_sigmoid_biased_s0(device const float *scores [[buffer(0)]],
                                                   device const float *bias [[buffer(1)]],
                                                   device uint *selected [[buffer(2)]],
                                                   device float *routing_weights [[buffer(3)]],
                                                   constant MoeBiasedRouteParams &p [[buffer(4)]],
                                                   uint group [[threadgroup_position_in_grid]],
                                                   uint thread_index [[thread_index_in_threadgroup]],
                                                   uint simd_lane [[thread_index_in_simdgroup]],
                                                   uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup float row_scores[SPLASH_MOE_EXPERT_SLOTS];
  threadgroup float ordered[SPLASH_MOE_EXPERT_SLOTS];
  moe_route_select_biased<SPLASH_MOE_EXPERT_SLOTS>(scores, bias, selected, routing_weights, p, group, thread_index,
                                                   simd_lane, simd_group, row_scores, ordered);
}

constant constexpr uint kMoeRowMaskWords = (SPLASH_PREFILL_TOKEN_BUDGET + 31u) / 32u;

// Builds a threadgroup bitmask of verified rows covered by lane_rows[0..lanes-1].
// Runs in O(lanes / Slots * rows_per_lane) instead of O(lanes) per route.
template <uint Slots>
inline void moe_build_row_valid(device const SplashLaneRows *lane_rows,
                                constant MoeGroupParams &params, uint thread_index,
                                threadgroup atomic_uint *row_valid) {
  for (uint w = thread_index; w < kMoeRowMaskWords; w += Slots)
    atomic_store_explicit(&row_valid[w], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint lane = thread_index; lane < params.lanes; lane += Slots) {
    const SplashLaneRows lr = lane_rows[lane];
    const uint end = min(lr.first + lr.rows, params.rows);
    for (uint r = lr.first; r < end; ++r)
      atomic_fetch_or_explicit(&row_valid[r >> 5], 1u << (r & 31u), memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline bool moe_row_is_valid(threadgroup const atomic_uint *row_valid, uint row) {
  return ((atomic_load_explicit(&row_valid[row >> 5], memory_order_relaxed) >> (row & 31u)) & 1u) != 0u;
}

template <uint Slots, uint Shared, bool Verified>
inline void moe_group_routes_phase(
    device const uint *selected, device MoeTileDescriptor *tiles, device MoeTileCount *tile_count,
    device uint *grouped_routes, device uint *route_rows, device const uint *slots, device uint *expert_slots,
    device const SplashLaneRows *lane_rows,
    constant MoeGroupParams &params, uint thread_index, uint simd_lane, uint simd_group,
    threadgroup atomic_uint *counts, threadgroup atomic_uint *cursors, threadgroup uint *first_rows,
    threadgroup uint4 *simd_totals, threadgroup atomic_uint *row_valid) {
  const uint routes_per_row = params.top_k + Shared;
  const uint routes = params.rows * routes_per_row;
  // A streamed grouping's slot, loaded before the counting: copied for the
  // passes beside the load, its absent bit parked in first_rows until the
  // counts are in.
  uint slot = 0;
  if (params.streamed && thread_index < params.experts) {
    slot = slots[thread_index];
    expert_slots[thread_index] = slot;
  }
  first_rows[thread_index] = slot & MOE_SLOT_ABSENT;
  atomic_store_explicit(&counts[thread_index], 0u, memory_order_relaxed);
  atomic_store_explicit(&cursors[thread_index], 0u, memory_order_relaxed);
  if constexpr (Verified)
    moe_build_row_valid<Slots>(lane_rows, params, thread_index, row_valid);
  else
    threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint route = thread_index; route < routes; route += Slots) {
    if (moe_shared_slice(route % routes_per_row, params.top_k) >= Shared) {
      if constexpr (Verified) {
        if (!moe_row_is_valid(row_valid, route / routes_per_row))
          continue;
      }
      atomic_fetch_add_explicit(&counts[selected[route]], 1u,
                                memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint count = atomic_load_explicit(&counts[thread_index], memory_order_relaxed);
  const uint expert_tiles = (count + params.tile_rows - 1) / params.tile_rows;
  const bool absent = first_rows[thread_index];
  // The tiles and rows of the experts before this one: the resident
  // experts' (x, z) and the absent ones' (y, w).
  const uint4 own = absent ? uint4(0, expert_tiles, 0, count) : uint4(expert_tiles, 0, count, 0);
  uint4 prefix = simd_prefix_exclusive_sum(own);
  if (simd_lane == 31)
    simd_totals[simd_group] = prefix + own;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint4 total = 0;
  for (uint group = 0; group < Slots / 32; ++group) {
    if (group < simd_group)
      prefix += simd_totals[group];
    total += simd_totals[group];
  }
  const uint shared_tiles =
      (params.rows + params.tile_rows - 1) / params.tile_rows;
  const uint resident = total.x + Shared * shared_tiles;
  // The shared slices' rows follow the resident experts', and the absent
  // experts' theirs.
  const uint shared_first_row = total.z;
  const uint tile_offset = absent ? resident + prefix.y : prefix.x;
  const uint first_row = absent ? shared_first_row + Shared * params.rows + prefix.w : prefix.z;
  first_rows[thread_index] = first_row;
  for (uint tile = 0; tile < expert_tiles; ++tile) {
    tiles[tile_offset + tile] = MoeTileDescriptor{
        thread_index, min(params.tile_rows, count - tile * params.tile_rows),
        first_row + tile * params.tile_rows};
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint route = thread_index; route < routes; route += Slots) {
    if (moe_shared_slice(route % routes_per_row, params.top_k) < Shared)
      continue;
    if constexpr (Verified) {
      if (!moe_row_is_valid(row_valid, route / routes_per_row)) {
        route_rows[route] = ~0u;
        continue;
      }
    }
    const uint expert = selected[route];
    const uint row = first_rows[expert] +
                     atomic_fetch_add_explicit(&cursors[expert], 1u, memory_order_relaxed);
    grouped_routes[row] = route;
    route_rows[route] = row;
  }

  // Slice s's tiles and grouped rows follow slice s - 1's.
  for (uint tile = thread_index; tile < shared_tiles; tile += Slots) {
    for (uint slice = 0; slice < Shared; ++slice)
      tiles[total.x + slice * shared_tiles + tile] = MoeTileDescriptor{
          params.experts + slice,
          min(params.tile_rows, params.rows - tile * params.tile_rows),
          shared_first_row + slice * params.rows + tile * params.tile_rows};
  }
  for (uint row = thread_index; row < params.rows; row += Slots) {
    for (uint slice = 0; slice < Shared; ++slice) {
      const uint route = row * routes_per_row + params.top_k + slice;
      const uint grouped = shared_first_row + slice * params.rows + row;
      grouped_routes[grouped] = route;
      route_rows[route] = grouped;
    }
  }
  if (thread_index == 0) {
    const uint live = resident + total.y;
    *tile_count = MoeTileCount{live, resident,
                               {params.gate_up_columns, live, 1}, {params.down_columns, live, 1},
                               {params.gate_up_columns, resident, 1}, {params.down_columns, resident, 1},
                               {params.gate_up_columns, total.y, 1},
                               {params.down_columns, total.y, 1}};
  }
}

#define MOE_GROUP_ROUTES_BODY(Slots, Shared, Verified, lane_rows)             \
    threadgroup atomic_uint counts[Slots];                                     \
    threadgroup atomic_uint cursors[Slots];                                    \
    threadgroup uint first_rows[Slots];                                        \
    threadgroup uint4 simd_totals[Slots / 32];                                 \
    threadgroup atomic_uint row_valid[Verified ? kMoeRowMaskWords : 1];        \
    moe_group_routes_phase<Slots, Shared, Verified>(                           \
        selected, tiles, tile_count, grouped_routes, route_rows, slots,        \
        expert_slots, lane_rows, params, thread_index, simd_lane, simd_group,  \
        counts, cursors, first_rows, simd_totals, row_valid);
#define MOE_GROUP_ROUTES_ENTRY(Name, Slots, Shared)                            \
  kernel void Name(                                                            \
      device const uint *selected [[buffer(0)]],                               \
      device MoeTileDescriptor *tiles [[buffer(1)]],                           \
      device MoeTileCount *tile_count [[buffer(2)]],                           \
      device uint *grouped_routes [[buffer(3)]],                               \
      device uint *route_rows [[buffer(4)]],                                   \
      device const uint *slots [[buffer(5)]],                                  \
      device uint *expert_slots [[buffer(6)]],                                 \
      constant MoeGroupParams &params [[buffer(7)]],                           \
      uint thread_index [[thread_index_in_threadgroup]],                       \
      uint simd_lane [[thread_index_in_simdgroup]],                            \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                    \
    MOE_GROUP_ROUTES_BODY(Slots, Shared, false, nullptr)                       \
  }
// A grouping of a decode step, which routes its lanes' rows alone
// (MoeGroupParams), as the draft selector laid them out.
#define MOE_GROUP_ROUTES_VERIFIED_ENTRY(Name, Slots, Shared)                   \
  kernel void Name(                                                            \
      device const uint *selected [[buffer(0)]],                               \
      device MoeTileDescriptor *tiles [[buffer(1)]],                           \
      device MoeTileCount *tile_count [[buffer(2)]],                           \
      device uint *grouped_routes [[buffer(3)]],                               \
      device uint *route_rows [[buffer(4)]],                                   \
      device const uint *slots [[buffer(5)]],                                  \
      device uint *expert_slots [[buffer(6)]],                                 \
      device const SplashLaneRows *lane_rows [[buffer(7)]],                    \
      constant MoeGroupParams &params [[buffer(8)]],                           \
      uint thread_index [[thread_index_in_threadgroup]],                       \
      uint simd_lane [[thread_index_in_simdgroup]],                            \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                    \
    MOE_GROUP_ROUTES_BODY(Slots, Shared, true, lane_rows)                      \
  }
// Each for the shared slices of a compiled routing, under its slices suffix
// (ops::kCompiledMoeRoutings), on the expert slots of its selection.
MOE_GROUP_ROUTES_ENTRY(moe_group_routes, SPLASH_MOE_EXPERT_SLOTS, 1)
MOE_GROUP_ROUTES_ENTRY(moe_group_routes_e512, SPLASH_MOE_WIDE_EXPERT_SLOTS, 1)
MOE_GROUP_ROUTES_VERIFIED_ENTRY(moe_group_routes_verified, SPLASH_MOE_EXPERT_SLOTS, 1)
MOE_GROUP_ROUTES_VERIFIED_ENTRY(moe_group_routes_verified_e512, SPLASH_MOE_WIDE_EXPERT_SLOTS, 1)
MOE_GROUP_ROUTES_ENTRY(moe_group_routes_s2, SPLASH_MOE_EXPERT_SLOTS, 2)
MOE_GROUP_ROUTES_VERIFIED_ENTRY(moe_group_routes_verified_s2, SPLASH_MOE_EXPERT_SLOTS, 2)
MOE_GROUP_ROUTES_ENTRY(moe_group_routes_s0, SPLASH_MOE_EXPERT_SLOTS, 0)
MOE_GROUP_ROUTES_VERIFIED_ENTRY(moe_group_routes_verified_s0, SPLASH_MOE_EXPERT_SLOTS, 0)
#undef MOE_GROUP_ROUTES_VERIFIED_ENTRY
#undef MOE_GROUP_ROUTES_ENTRY
#undef MOE_GROUP_ROUTES_BODY

// Multi-threadgroup (16-TG) parallel counting sort for unverified prefill batches
// (rows >= 256). Uses a (16 * Slots + 1)-uint scratch slice in grouped_input, which
// is dead between moe_route_select and moe_gather_rows:
//   Pass 1 (hist,    16 TGs): per-TG expert histogram over routed slots only.
//   Pass 2 (scan,     1 TG):  single-read/single-write register prefix sum + tiles + tile_count.
//   Pass 3 (scatter, 16 TGs): parallel scatter of routed & shared routes with TG-local cursors.
constant uint kMoeGroupParallelTGs = 16u;

template <uint Slots, uint Shared, bool Verified = false>
inline void moe_group_routes_hist_phase(
    device const uint *selected, device uint *partial_hist,
    device const SplashLaneRows *lane_rows,
    constant MoeGroupParams &params, uint tg, uint thread_index,
    threadgroup atomic_uint *counts, threadgroup atomic_uint *row_valid) {
  const uint routes_per_row = params.top_k + Shared;
  const uint chunk_rows = (params.rows + kMoeGroupParallelTGs - 1u) / kMoeGroupParallelTGs;
  const uint row_begin = min(tg * chunk_rows, params.rows);
  const uint row_end = min(row_begin + chunk_rows, params.rows);
  atomic_store_explicit(&counts[thread_index], 0u, memory_order_relaxed);
  if constexpr (Verified)
    moe_build_row_valid<Slots>(lane_rows, params, thread_index, row_valid);
  else
    threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint chunk_routed = (row_end - row_begin) * params.top_k;
  for (uint i = thread_index; i < chunk_routed; i += Slots) {
    const uint row = row_begin + i / params.top_k;
    if constexpr (Verified) {
      if (!moe_row_is_valid(row_valid, row))
        continue;
    }
    const uint route = row * routes_per_row + (i % params.top_k);
    atomic_fetch_add_explicit(&counts[selected[route]], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  partial_hist[tg * Slots + thread_index] =
      atomic_load_explicit(&counts[thread_index], memory_order_relaxed);
}

template <uint Slots, uint Shared>
inline void moe_group_routes_scan_phase(
    device uint *partial_hist, device MoeTileDescriptor *tiles,
    device MoeTileCount *tile_count, device const uint *slots,
    device uint *expert_slots, constant MoeGroupParams &params,
    uint thread_index, uint simd_lane, uint simd_group,
    threadgroup uint4 *simd_totals) {
  uint slot = 0;
  if (params.streamed && thread_index < params.experts) {
    slot = slots[thread_index];
    expert_slots[thread_index] = slot;
  }
  const bool absent = (slot & MOE_SLOT_ABSENT) != 0;
  uint off[kMoeGroupParallelTGs];
  uint count = 0;
#pragma unroll
  for (uint g = 0; g < kMoeGroupParallelTGs; ++g) {
    off[g] = count;
    count += partial_hist[g * Slots + thread_index];
  }
  const uint expert_tiles = (count + params.tile_rows - 1) / params.tile_rows;
  const uint4 own = absent ? uint4(0, expert_tiles, 0, count) : uint4(expert_tiles, 0, count, 0);
  uint4 prefix = simd_prefix_exclusive_sum(own);
  if (simd_lane == 31)
    simd_totals[simd_group] = prefix + own;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint4 total = 0;
  for (uint group = 0; group < Slots / 32; ++group) {
    if (group < simd_group)
      prefix += simd_totals[group];
    total += simd_totals[group];
  }
  const uint shared_tiles = (params.rows + params.tile_rows - 1) / params.tile_rows;
  const uint resident = total.x + Shared * shared_tiles;
  const uint shared_first_row = total.z;
  const uint tile_offset = absent ? resident + prefix.y : prefix.x;
  const uint first_row = absent ? shared_first_row + Shared * params.rows + prefix.w : prefix.z;
#pragma unroll
  for (uint g = 0; g < kMoeGroupParallelTGs; ++g)
    partial_hist[g * Slots + thread_index] = first_row + off[g];
  for (uint tile = 0; tile < expert_tiles; ++tile) {
    tiles[tile_offset + tile] = MoeTileDescriptor{
        thread_index, min(params.tile_rows, count - tile * params.tile_rows),
        first_row + tile * params.tile_rows};
  }
  for (uint tile = thread_index; tile < shared_tiles; tile += Slots) {
    for (uint slice = 0; slice < Shared; ++slice) {
      tiles[total.x + slice * shared_tiles + tile] = MoeTileDescriptor{
          params.experts + slice,
          min(params.tile_rows, params.rows - tile * params.tile_rows),
          shared_first_row + slice * params.rows + tile * params.tile_rows};
    }
  }
  if (thread_index == 0) {
    const uint live = resident + total.y;
    *tile_count = MoeTileCount{live, resident,
                               {params.gate_up_columns, live, 1}, {params.down_columns, live, 1},
                               {params.gate_up_columns, resident, 1}, {params.down_columns, resident, 1},
                               {params.gate_up_columns, total.y, 1},
                               {params.down_columns, total.y, 1}};
    partial_hist[kMoeGroupParallelTGs * Slots] = shared_first_row;
  }
}

template <uint Slots, uint Shared, bool Verified = false>
inline void moe_group_routes_scatter_phase(
    device const uint *selected, device const uint *partial_hist,
    device uint *grouped_routes, device uint *route_rows,
    device const SplashLaneRows *lane_rows,
    constant MoeGroupParams &params, uint tg, uint thread_index,
    threadgroup atomic_uint *cursors, threadgroup atomic_uint *row_valid) {
  const uint routes_per_row = params.top_k + Shared;
  const uint chunk_rows = (params.rows + kMoeGroupParallelTGs - 1u) / kMoeGroupParallelTGs;
  const uint row_begin = min(tg * chunk_rows, params.rows);
  const uint row_end = min(row_begin + chunk_rows, params.rows);
  atomic_store_explicit(&cursors[thread_index], partial_hist[tg * Slots + thread_index],
                        memory_order_relaxed);
  const uint shared_first_row = partial_hist[kMoeGroupParallelTGs * Slots];
  if constexpr (Verified)
    moe_build_row_valid<Slots>(lane_rows, params, thread_index, row_valid);
  else
    threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint chunk_routed = (row_end - row_begin) * params.top_k;
  for (uint i = thread_index; i < chunk_routed; i += Slots) {
    const uint row = row_begin + i / params.top_k;
    const uint route = row * routes_per_row + (i % params.top_k);
    if constexpr (Verified) {
      if (!moe_row_is_valid(row_valid, row)) {
        route_rows[route] = ~0u;
        continue;
      }
    }
    const uint expert = selected[route];
    const uint dst = atomic_fetch_add_explicit(&cursors[expert], 1u, memory_order_relaxed);
    grouped_routes[dst] = route;
    route_rows[route] = dst;
  }
  if constexpr (Shared > 0) {
    for (uint row = row_begin + thread_index; row < row_end; row += Slots) {
      for (uint slice = 0; slice < Shared; ++slice) {
        const uint route = row * routes_per_row + params.top_k + slice;
        const uint grouped = shared_first_row + slice * params.rows + row;
        grouped_routes[grouped] = route;
        route_rows[route] = grouped;
      }
    }
  }
}

#define MOE_GROUP_PARALLEL_ENTRIES(Suffix, Slots, Shared)                      \
  kernel void moe_group_routes_hist##Suffix(                                   \
      device const uint *selected [[buffer(0)]],                               \
      device uint *partial_hist [[buffer(1)]],                                 \
      constant MoeGroupParams &params [[buffer(2)]],                           \
      uint tg [[threadgroup_position_in_grid]],                                \
      uint thread_index [[thread_index_in_threadgroup]]) {                     \
    threadgroup atomic_uint counts[Slots];                                     \
    threadgroup atomic_uint row_valid[1];                                      \
    moe_group_routes_hist_phase<Slots, Shared, false>(                         \
        selected, partial_hist, nullptr, params, tg, thread_index, counts,     \
        row_valid);                                                            \
  }                                                                            \
  kernel void moe_group_routes_verified_hist##Suffix(                          \
      device const uint *selected [[buffer(0)]],                               \
      device uint *partial_hist [[buffer(1)]],                                 \
      device const SplashLaneRows *lane_rows [[buffer(2)]],                    \
      constant MoeGroupParams &params [[buffer(3)]],                           \
      uint tg [[threadgroup_position_in_grid]],                                \
      uint thread_index [[thread_index_in_threadgroup]]) {                     \
    threadgroup atomic_uint counts[Slots];                                     \
    threadgroup atomic_uint row_valid[kMoeRowMaskWords];                       \
    moe_group_routes_hist_phase<Slots, Shared, true>(                          \
        selected, partial_hist, lane_rows, params, tg, thread_index, counts,   \
        row_valid);                                                            \
  }                                                                            \
  kernel void moe_group_routes_scan##Suffix(                                   \
      device uint *partial_hist [[buffer(0)]],                                 \
      device MoeTileDescriptor *tiles [[buffer(1)]],                           \
      device MoeTileCount *tile_count [[buffer(2)]],                           \
      device const uint *slots [[buffer(3)]],                                  \
      device uint *expert_slots [[buffer(4)]],                                 \
      constant MoeGroupParams &params [[buffer(5)]],                           \
      uint thread_index [[thread_index_in_threadgroup]],                       \
      uint simd_lane [[thread_index_in_simdgroup]],                            \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                    \
    threadgroup uint4 simd_totals[Slots / 32];                                 \
    moe_group_routes_scan_phase<Slots, Shared>(                                \
        partial_hist, tiles, tile_count, slots, expert_slots, params,          \
        thread_index, simd_lane, simd_group, simd_totals);                     \
  }                                                                            \
  kernel void moe_group_routes_scatter##Suffix(                                \
      device const uint *selected [[buffer(0)]],                               \
      device const uint *partial_hist [[buffer(1)]],                           \
      device uint *grouped_routes [[buffer(2)]],                               \
      device uint *route_rows [[buffer(3)]],                                   \
      constant MoeGroupParams &params [[buffer(4)]],                           \
      uint tg [[threadgroup_position_in_grid]],                                \
      uint thread_index [[thread_index_in_threadgroup]]) {                     \
    threadgroup atomic_uint cursors[Slots];                                    \
    threadgroup atomic_uint row_valid[1];                                      \
    moe_group_routes_scatter_phase<Slots, Shared, false>(                      \
        selected, partial_hist, grouped_routes, route_rows, nullptr, params,   \
        tg, thread_index, cursors, row_valid);                                 \
  }                                                                            \
  kernel void moe_group_routes_verified_scatter##Suffix(                       \
      device const uint *selected [[buffer(0)]],                               \
      device const uint *partial_hist [[buffer(1)]],                           \
      device uint *grouped_routes [[buffer(2)]],                               \
      device uint *route_rows [[buffer(3)]],                                   \
      device const SplashLaneRows *lane_rows [[buffer(4)]],                    \
      constant MoeGroupParams &params [[buffer(5)]],                           \
      uint tg [[threadgroup_position_in_grid]],                                \
      uint thread_index [[thread_index_in_threadgroup]]) {                     \
    threadgroup atomic_uint cursors[Slots];                                    \
    threadgroup atomic_uint row_valid[kMoeRowMaskWords];                       \
    moe_group_routes_scatter_phase<Slots, Shared, true>(                       \
        selected, partial_hist, grouped_routes, route_rows, lane_rows, params, \
        tg, thread_index, cursors, row_valid);                                 \
  }

MOE_GROUP_PARALLEL_ENTRIES(, SPLASH_MOE_EXPERT_SLOTS, 1)
MOE_GROUP_PARALLEL_ENTRIES(_e512, SPLASH_MOE_WIDE_EXPERT_SLOTS, 1)
MOE_GROUP_PARALLEL_ENTRIES(_s2, SPLASH_MOE_EXPERT_SLOTS, 2)
MOE_GROUP_PARALLEL_ENTRIES(_s0, SPLASH_MOE_EXPERT_SLOTS, 0)
#undef MOE_GROUP_PARALLEL_ENTRIES

// Copies each grouped row's input so every expert tile is a dense matrix of
// its live rows. Threadgroup (tile, part) copies the part's 256 columns of
// the tile's rows, eight rows at once, each thread eight columns (16 bytes,
// rows of whole 256 columns starting 16-byte aligned) of one row.
kernel void moe_gather_rows(device const bfloat *input [[buffer(0)]],
                            device const uint *grouped_routes [[buffer(1)]],
                            device const MoeTileDescriptor *tiles [[buffer(2)]],
                            device const uint *tile_count [[buffer(3)]],
                            device bfloat *grouped_input [[buffer(4)]],
                            constant MoeGatherParams &params [[buffer(5)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint thread_index [[thread_index_in_threadgroup]]) {
  if (group.x >= *tile_count)
    return;
  const MoeTileDescriptor tile = tiles[group.x];
  const uint column = group.y * 256 + (thread_index % 32) * 8;
  for (uint row = tile.first_row + thread_index / 32; row < tile.first_row + tile.rows; row += 8) {
    const uint route = grouped_routes[row];
    *reinterpret_cast<device uint4 *>(grouped_input + ulong(row) * params.input_size + column) =
        *reinterpret_cast<device const uint4 *>(input + ulong(route / params.routes_per_row) * params.input_size +
                                                column);
  }
}

// Row `row`'s combined value at `dimension`: its residual plus each route's
// expert output times its routing weight, in route order, in fp32.
inline float moe_combine_value(device const bfloat *expert_output, device const uint *route_rows,
                               device const float *routing_weights, device const bfloat *residual,
                               constant MoeCombineParams &params, uint row, uint dimension) {
  float value = float(residual[ulong(row) * params.hidden_size + dimension]);
  ulong route = ulong(row) * params.routes_per_row;
  for (uint slot = 0; slot < params.routes_per_row; ++slot) {
    // A route a verified grouping left out (MoeGroupParams) adds nothing.
    const uint grouped = route_rows[route + slot];
    if (grouped == ~0u)
      continue;
    value += routing_weights[route + slot] *
             float(expert_output[ulong(grouped) * params.hidden_size +
                                 dimension]);
  }
  return value;
}

kernel void moe_combine(
    device const bfloat *expert_output [[buffer(0)]],
    device const uint *route_rows [[buffer(1)]],
    device const float *routing_weights [[buffer(2)]],
    device const bfloat *residual [[buffer(3)]],
    device bfloat *output [[buffer(4)]],
    constant MoeCombineParams &params [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]]) {
  uint row = group.x;
  uint dimension = group.y * 256 + thread_index;
  if (row >= params.rows || dimension >= params.hidden_size)
    return;
  output[ulong(row) * params.hidden_size + dimension] =
      bfloat(moe_combine_value(expert_output, route_rows, routing_weights, residual, params, row, dimension));
}

kernel void moe_combine_vec4(
    device const bfloat *expert_output [[buffer(0)]],
    device const uint *route_rows [[buffer(1)]],
    device const float *routing_weights [[buffer(2)]],
    device const bfloat *residual [[buffer(3)]],
    device bfloat *output [[buffer(4)]],
    constant MoeCombineParams &params [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]]) {
  const uint row = group.x;
  const uint dimension = (group.y * 256 + thread_index) * 4u;
  if (row >= params.rows || dimension >= params.hidden_size)
    return;
  float4 value = float4(*reinterpret_cast<device const bfloat4 *>(
      residual + ulong(row) * params.hidden_size + dimension));
  const ulong route = ulong(row) * params.routes_per_row;
  for (uint slot = 0; slot < params.routes_per_row; ++slot) {
    const uint grouped = route_rows[route + slot];
    if (grouped == ~0u)
      continue;
    const float w = routing_weights[route + slot];
    const float4 eo = float4(*reinterpret_cast<device const bfloat4 *>(
        expert_output + ulong(grouped) * params.hidden_size + dimension));
    value += w * eo;
  }
  *reinterpret_cast<device bfloat4 *>(output + ulong(row) * params.hidden_size + dimension) = bfloat4(value);
}

kernel void moe_combine_vec8(
    device const bfloat *expert_output [[buffer(0)]],
    device const uint *route_rows [[buffer(1)]],
    device const float *routing_weights [[buffer(2)]],
    device const bfloat *residual [[buffer(3)]],
    device bfloat *output [[buffer(4)]],
    constant MoeCombineParams &params [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]]) {
  const uint row = group.x;
  const uint dim0 = (group.y * 256u + thread_index) * 8u;
  if (row >= params.rows || dim0 >= params.hidden_size)
    return;
  threadgroup uint tg_grouped[32];
  threadgroup float tg_weights[32];
  const uint4 res_u = *reinterpret_cast<device const uint4 *>(residual + ulong(row) * params.hidden_size + dim0);
  float4 val_lo = float4(as_type<bfloat4>(res_u.xy));
  float4 val_hi = float4(as_type<bfloat4>(res_u.zw));
  const ulong route = ulong(row) * params.routes_per_row;
  for (uint base = 0u; base < params.routes_per_row; base += 32u) {
    const uint chunk = min(32u, params.routes_per_row - base);
    if (thread_index < chunk) {
      tg_grouped[thread_index] = route_rows[route + base + thread_index];
      tg_weights[thread_index] = routing_weights[route + base + thread_index];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0u; i < chunk; i += 4u) {
      const uint g0 = tg_grouped[i + 0u];
      const uint g1 = (i + 1u < chunk) ? tg_grouped[i + 1u] : ~0u;
      const uint g2 = (i + 2u < chunk) ? tg_grouped[i + 2u] : ~0u;
      const uint g3 = (i + 3u < chunk) ? tg_grouped[i + 3u] : ~0u;
      const uint4 eo0 = (g0 != ~0u)
                            ? *reinterpret_cast<device const uint4 *>(expert_output + ulong(g0) * params.hidden_size + dim0)
                            : uint4(0u);
      const uint4 eo1 = (g1 != ~0u)
                            ? *reinterpret_cast<device const uint4 *>(expert_output + ulong(g1) * params.hidden_size + dim0)
                            : uint4(0u);
      const uint4 eo2 = (g2 != ~0u)
                            ? *reinterpret_cast<device const uint4 *>(expert_output + ulong(g2) * params.hidden_size + dim0)
                            : uint4(0u);
      const uint4 eo3 = (g3 != ~0u)
                            ? *reinterpret_cast<device const uint4 *>(expert_output + ulong(g3) * params.hidden_size + dim0)
                            : uint4(0u);
      if (g0 != ~0u) {
        const float w = tg_weights[i + 0u];
        val_lo += w * float4(as_type<bfloat4>(eo0.xy));
        val_hi += w * float4(as_type<bfloat4>(eo0.zw));
      }
      if (g1 != ~0u) {
        const float w = tg_weights[i + 1u];
        val_lo += w * float4(as_type<bfloat4>(eo1.xy));
        val_hi += w * float4(as_type<bfloat4>(eo1.zw));
      }
      if (g2 != ~0u) {
        const float w = tg_weights[i + 2u];
        val_lo += w * float4(as_type<bfloat4>(eo2.xy));
        val_hi += w * float4(as_type<bfloat4>(eo2.zw));
      }
      if (g3 != ~0u) {
        const float w = tg_weights[i + 3u];
        val_lo += w * float4(as_type<bfloat4>(eo3.xy));
        val_hi += w * float4(as_type<bfloat4>(eo3.zw));
      }
    }
    if (base + 32u < params.routes_per_row)
      threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  *reinterpret_cast<device uint4 *>(output + ulong(row) * params.hidden_size + dim0) =
      uint4(as_type<uint2>(bfloat4(val_lo)), as_type<uint2>(bfloat4(val_hi)));
}

// Pure BF16 zero-stage direct-device NAX shared-expert gate/up + SiLU (used when routed experts run INT8
// and shared_expert weights are BF16/BF1664, e.g., R2 Hybrid BF16-dense + AF8G64-MoE).
// Reads `input` in-place (no gather), writes BF16 intermediate starting at `shared_first_row`.
// Keeps up results in NAX accumulator registers and writes output directly (8 KB TGEM -> 4 TGs/core occupancy).
// Grid: (intermediate / 64, ceil(rows / 64), shared_slices), 256 threads (8 SGs: 4 gate + 4 up).
kernel void moe_shared_bf16_gate_up_nax(
    device bfloat *input [[buffer(0)]],
    device const MoeTileDescriptor *tiles [[buffer(1)]],
    device const uint *tile_count [[buffer(2)]],
    device uchar *gw0 [[buffer(3)]],
    device uchar *uw0 [[buffer(4)]],
    device bfloat *output [[buffer(5)]],
    constant MoeInt8ExpertParams &p [[buffer(6)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup bfloat gate_tg[64u * GGUF_TILE_COLUMNS];
  const uint rows = p.floor_slots;
  const uint shared_slices = p.chunk_slots;
  const uint tile_rows = p.tiles;
  const uint tile_row0 = group.y * 64u;
  if (tile_row0 >= rows) return;
  const uint shared_tiles = (rows + tile_rows - 1u) / tile_rows;
  const uint shared_first_row = tiles[tile_count[1] - shared_slices * shared_tiles].first_row;
  const uint slice = group.z;
  const bool up = (simd_group & 1u) != 0u;
  const uint row_h = (simd_group >> 1u) & 1u;
  const uint col_h = simd_group >> 2u;
  const uint K = p.input_size, N = p.output_size, groups = K / 32u;
  const uint col_tile_stride = N / QUANT_TILE_ROWS;
  device uchar *w0_base = up ? uw0 : gw0;
  device bfloat *tw =
      reinterpret_cast<device bfloat *>(w0_base) +
      ((ulong(slice) * col_tile_stride + group.x) * groups * QUANT_TILE_ROWS + col_h * 32u) * 32u;
  device bfloat *out = output + ulong(shared_first_row + slice * rows + tile_row0) * N + group.x * GGUF_TILE_COLUMNS;
  if (rows >= 32u) {
    const uint sg_row0 = tile_row0 + row_h * 32u;
    const uint first_row = min(sg_row0, rows - 32u);
    auto mA = tensor(input + ulong(first_row) * K, dextents<int, 2>{int(K), 32}, array<int, 2>{1, int(K)});
    constexpr auto desc = matmul2d_descriptor(32, 32, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto a0 = mA.slice<32, 32>(0, 0);
    auto b0 = tensor(tw, extents<int, 32, 32>(), array<int, 2>{1, 32});
    auto acc = op.get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    if (sg_row0 < rows) {
      for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
      for (uint g = 0u; g < groups; ++g) {
        auto as = mA.slice<32, 32>(int(g * 32u), 0);
        auto bs = tensor(tw + ulong(g) * QUANT_TILE_ROWS * 32u, extents<int, 32, 32>(), array<int, 2>{1, 32});
        op.run(as, bs, acc);
      }
      if (!up) {
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
          if (!acc.is_valid_element(i)) continue;
          const auto idx = acc.get_multidimensional_index(i);
          const uint gr = first_row + uint(idx[1]);
          if (gr >= sg_row0 && gr < rows)
            gate_tg[(gr - tile_row0) * GGUF_TILE_COLUMNS + col_h * 32u + uint(idx[0])] = bfloat(acc[i]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (up && sg_row0 < rows) {
      for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto idx = acc.get_multidimensional_index(i);
        const uint gr = first_row + uint(idx[1]);
        if (gr >= sg_row0 && gr < rows) {
          const uint lc = col_h * 32u + uint(idx[0]);
          const bfloat gv = gate_tg[(gr - tile_row0) * GGUF_TILE_COLUMNS + lc];
          out[ulong(gr - tile_row0) * N + lc] = bfloat(float(bfloat(acc[i])) * splash_silu(float(gv)));
        }
      }
    }
  } else if (rows >= 16u) {
    const uint sg_row0 = row_h * 16u;
    const uint first_row = min(sg_row0, rows - 16u);
    auto mA = tensor(input + ulong(first_row) * K, dextents<int, 2>{int(K), 16}, array<int, 2>{1, int(K)});
    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto a0 = mA.slice<32, 16>(0, 0);
    auto b0 = tensor(tw, extents<int, 32, 32>(), array<int, 2>{1, 32});
    auto acc = op.get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    if (sg_row0 < rows) {
      for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
      for (uint g = 0u; g < groups; ++g) {
        auto as = mA.slice<32, 16>(int(g * 32u), 0);
        auto bs = tensor(tw + ulong(g) * QUANT_TILE_ROWS * 32u, extents<int, 32, 32>(), array<int, 2>{1, 32});
        op.run(as, bs, acc);
      }
      if (!up) {
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
          if (!acc.is_valid_element(i)) continue;
          const auto idx = acc.get_multidimensional_index(i);
          const uint gr = first_row + uint(idx[1]);
          if (gr >= sg_row0 && gr < rows) gate_tg[gr * GGUF_TILE_COLUMNS + col_h * 32u + uint(idx[0])] = bfloat(acc[i]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (up && sg_row0 < rows) {
      for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto idx = acc.get_multidimensional_index(i);
        const uint gr = first_row + uint(idx[1]);
        if (gr >= sg_row0 && gr < rows) {
          const uint lc = col_h * 32u + uint(idx[0]);
          const bfloat gv = gate_tg[gr * GGUF_TILE_COLUMNS + lc];
          out[ulong(gr) * N + lc] = bfloat(float(bfloat(acc[i])) * splash_silu(float(gv)));
        }
      }
    }
  } else {
    const uint tid = simd_group * 32u + simd_lane;
    tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> tA(gate_tg, dextents<int, 2>{32, 16},
                                                                   array<int, 2>{1, 32});
    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto a0 = tA.slice<32, 16>(0, 0);
    auto b0 = tensor(tw, extents<int, 32, 32>(), array<int, 2>{1, 32});
    auto acc = op.get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    for (uint g = 0u; g < groups; ++g) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint idx = tid; idx < 16u * 32u; idx += 256u) {
        const uint r = idx / 32u, k = idx % 32u;
        gate_tg[idx] = r < rows ? input[ulong(r) * K + g * 32u + k] : bfloat(0.0f);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (row_h == 0u) {
        auto bs = tensor(tw + ulong(g) * QUANT_TILE_ROWS * 32u, extents<int, 32, 32>(), array<int, 2>{1, 32});
        op.run(a0, bs, acc);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!up && row_h == 0u) {
      for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto idx = acc.get_multidimensional_index(i);
        const uint r = uint(idx[1]);
        if (r < rows) gate_tg[r * GGUF_TILE_COLUMNS + col_h * 32u + uint(idx[0])] = bfloat(acc[i]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (up && row_h == 0u) {
      for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto idx = acc.get_multidimensional_index(i);
        const uint r = uint(idx[1]);
        if (r < rows) {
          const uint lc = col_h * 32u + uint(idx[0]);
          const bfloat gv = gate_tg[r * GGUF_TILE_COLUMNS + lc];
          out[ulong(r) * N + lc] = bfloat(float(bfloat(acc[i])) * splash_silu(float(gv)));
        }
      }
    }
  }
}

// Pure BF16 zero-stage direct-device NAX shared-expert down pass.
// Grid: (hidden / 64, ceil(rows / 64), shared_slices), 128 threads (4 SGs: 2 row-halves x 2 col-halves).
kernel void moe_shared_bf16_down_nax(
    device bfloat *intermediate [[buffer(0)]],
    device const MoeTileDescriptor *tiles [[buffer(1)]],
    device const uint *tile_count [[buffer(2)]],
    device uchar *sw0 [[buffer(3)]],
    device bfloat *output [[buffer(4)]],
    constant MoeInt8ExpertParams &p [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup bfloat a_stage[16u * 32u];
  const uint rows = p.floor_slots;
  const uint shared_slices = p.chunk_slots;
  const uint tile_rows = p.tiles;
  const uint tile_row0 = group.y * 64u;
  if (tile_row0 >= rows) return;
  const uint shared_tiles = (rows + tile_rows - 1u) / tile_rows;
  const uint shared_first_row = tiles[tile_count[1] - shared_slices * shared_tiles].first_row;
  const uint slice = group.z;
  const uint K = p.input_size, N = p.output_size, groups = K / 32u;
  const uint row_h = simd_group >> 1u, col_h = simd_group & 1u;
  const uint col0 = group.x * GGUF_TILE_COLUMNS + col_h * 32u;
  const uint col_tile_stride = N / QUANT_TILE_ROWS;
  device bfloat *tw =
      reinterpret_cast<device bfloat *>(sw0) +
      ((ulong(slice) * col_tile_stride + group.x) * groups * QUANT_TILE_ROWS + col_h * 32u) * 32u;
  device bfloat *in_slice = intermediate + ulong(shared_first_row + slice * rows) * K;
  device bfloat *out_slice = output + ulong(shared_first_row + slice * rows) * N;
  if (rows >= 32u) {
    const uint sg_row0 = tile_row0 + row_h * 32u;
    if (sg_row0 >= rows) return;
    const uint first_row = min(sg_row0, rows - 32u);
    auto mA = tensor(in_slice + ulong(first_row) * K, dextents<int, 2>{int(K), 32}, array<int, 2>{1, int(K)});
    constexpr auto desc = matmul2d_descriptor(32, 32, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto a0 = mA.slice<32, 32>(0, 0);
    auto b0 = tensor(tw, extents<int, 32, 32>(), array<int, 2>{1, 32});
    auto acc = op.get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    for (uint g = 0u; g < groups; ++g) {
      auto as = mA.slice<32, 32>(int(g * 32u), 0);
      auto bs = tensor(tw + ulong(g) * QUANT_TILE_ROWS * 32u, extents<int, 32, 32>(), array<int, 2>{1, 32});
      op.run(as, bs, acc);
    }
    if (sg_row0 + 32u <= rows) {
      auto mC = tensor(out_slice + ulong(sg_row0) * N + col0, dextents<int, 2>{32, 32}, array<int, 2>{1, int(N)});
      auto c_bf = op.get_destination_cooperative_tensor<decltype(a0), decltype(b0), bfloat>();
      for (ushort i = 0; i < acc.get_capacity(); ++i) c_bf[i] = bfloat(acc[i]);
      c_bf.store(mC);
    } else {
      for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto idx = acc.get_multidimensional_index(i);
        const uint gr = first_row + uint(idx[1]);
        if (gr >= sg_row0 && gr < rows) out_slice[ulong(gr) * N + col0 + uint(idx[0])] = bfloat(acc[i]);
      }
    }
  } else if (rows >= 16u) {
    const uint sg_row0 = row_h * 16u;
    if (sg_row0 >= rows) return;
    const uint first_row = min(sg_row0, rows - 16u);
    auto mA = tensor(in_slice + ulong(first_row) * K, dextents<int, 2>{int(K), 16}, array<int, 2>{1, int(K)});
    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto a0 = mA.slice<32, 16>(0, 0);
    auto b0 = tensor(tw, extents<int, 32, 32>(), array<int, 2>{1, 32});
    auto acc = op.get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    for (uint g = 0u; g < groups; ++g) {
      auto as = mA.slice<32, 16>(int(g * 32u), 0);
      auto bs = tensor(tw + ulong(g) * QUANT_TILE_ROWS * 32u, extents<int, 32, 32>(), array<int, 2>{1, 32});
      op.run(as, bs, acc);
    }
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (!acc.is_valid_element(i)) continue;
      const auto idx = acc.get_multidimensional_index(i);
      const uint gr = first_row + uint(idx[1]);
      if (gr >= sg_row0 && gr < rows) out_slice[ulong(gr) * N + col0 + uint(idx[0])] = bfloat(acc[i]);
    }
  } else {
    const uint tid = simd_group * 32u + simd_lane;
    tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> tA(a_stage, dextents<int, 2>{32, 16},
                                                                   array<int, 2>{1, 32});
    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto a0 = tA.slice<32, 16>(0, 0);
    auto b0 = tensor(tw, extents<int, 32, 32>(), array<int, 2>{1, 32});
    auto acc = op.get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    for (uint g = 0u; g < groups; ++g) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint idx = tid; idx < 16u * 32u; idx += 128u) {
        const uint r = idx / 32u, k = idx % 32u;
        a_stage[idx] = r < rows ? in_slice[ulong(r) * K + g * 32u + k] : bfloat(0.0f);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (row_h == 0u) {
        auto bs = tensor(tw + ulong(g) * QUANT_TILE_ROWS * 32u, extents<int, 32, 32>(), array<int, 2>{1, 32});
        op.run(a0, bs, acc);
      }
    }
    if (row_h == 0u) {
      for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto idx = acc.get_multidimensional_index(i);
        const uint r = uint(idx[1]);
        if (r < rows) out_slice[ulong(r) * N + col0 + uint(idx[0])] = bfloat(acc[i]);
      }
    }
  }
}

// A verify step's combine and the short convolution of its rows
// (MoeCombineConvolutionParams, ops::MoeCombineConvolution), what moe_combine
// and then short_convolution's ROUNDED_SUM of its rows write, in one
// dispatch: threadgroup (channel group, lane) runs the lane's rows of
// MOE_COMBINE_CONVOLUTION_CHANNELS channels, thread (x, y) the lane's row y
// at the group's channel x. Each combines its row's channel as moe_combine
// does into the threadgroup's rows and the tape; then each convolves it along
// its row's path from those rows (and before the lane's anchor its state,
// state_in lane) onto the residual. No combined row reaches memory but the
// tape. A lane whose rows run past the step's writes nothing.
kernel void moe_combine_convolution(
    device const bfloat *expert_output [[buffer(0)]], device const uint *route_rows [[buffer(1)]],
    device const float *routing_weights [[buffer(2)]], device const bfloat *combine_residual [[buffer(3)]],
    device const float *taps [[buffer(4)]], device const float *residual [[buffer(5)]],
    device bfloat *output [[buffer(6)]], device const SplashLaneRows *layout [[buffer(7)]],
    device const SplashTreeRow *tree [[buffer(8)]], device bfloat *tape [[buffer(9)]],
    constant MoeCombineConvolutionParams &params [[buffer(10)]],
    constant ulong *lane_ptrs [[buffer(11)]], uint2 group [[threadgroup_position_in_grid]],
    uint2 position [[thread_position_in_threadgroup]]) {
  constexpr int kStateRows = int(SHORT_CONVOLUTION_STATE_ROWS);
  threadgroup bfloat combined[MOE_COMBINE_CONVOLUTION_ROWS][MOE_COMBINE_CONVOLUTION_CHANNELS];
  constant ShortConvolutionParams &p = params.convolution;
  const uint lane = group.y, row = position.y, c = group.x * MOE_COMBINE_CONVOLUTION_CHANNELS + position.x;
  if (lane >= min(p.sequences, SPLASH_MAXIMUM_BATCH_WIDTH)) return;
  const SplashLaneRows rows = layout[lane];
  if (ulong(rows.first) + rows.rows > p.rows) return;
  const bool live = row < rows.rows && c < p.channels;
  const uint packed = rows.first + row;
  const ulong column = p.state_column + c;
  if (live) {
    const bfloat value = bfloat(moe_combine_value(expert_output, route_rows, routing_weights, combine_residual,
                                                  params.combine, packed, c));
    combined[row][position.x] = value;
    tape[ulong(packed) * p.state_stride + column] = value;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!live) return;
  device const bfloat *state_in = splash_lane_ptr<const bfloat>(lane_ptrs, 0, lane);
  const auto at = [&](int t) -> bfloat {
    return t >= 0 ? combined[t][position.x] : state_in[ulong(kStateRows + t) * p.state_stride + column];
  };
  // The convolution's taps are static (p.heads 0): it reads no dynamic tap.
  short_convolution_output(at, taps, state_in, residual, output, p, c, packed, tree[packed].ancestors,
                           int(tree[packed].depth), combined[row][position.x]);
}
