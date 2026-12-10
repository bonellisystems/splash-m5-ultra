#include "metal/abi/HyperConnection.h"
#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/hyper_streams.h"
#include "metal/kernels/common/rms_inverse.h"

#include <metal_stdlib>

using namespace metal;

// A looped Qwen4's adapter (model/Qwen4Loop.hpp), on rows of the fp32 streams
// [streams][hidden]: the entry into a pass after the first and the mixers
// inside it, each scaling a projection's values to a reference stream's RMS,
// rms(x) = sqrt(mean(x^2) + eps) per stream. A threadgroup of kRowThreads
// threads per row, kernels for each width of HYPER_CONNECTION_NORM_WIDTHS.

// Fused multi-channel stream reduction: reduces N*kStreams scalars across the threadgroup.
// Set kBarrierAfter when scratch will be reused by a subsequent reduction in the same kernel.
template <uint N, bool kBarrierAfter = false>
inline void reduce_streams_multi(thread float (&values)[N][kStreams], threadgroup float *scratch, uint lane, uint sg) {
#pragma unroll
  for (uint c = 0; c < N; ++c)
#pragma unroll
    for (uint s = 0; s < kStreams; ++s) {
      const float sum = simd_sum(values[c][s]);
      if (lane == 0) scratch[(c * kSimdgroups + sg) * kStreams + s] = sum;
    }
  threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
  for (uint c = 0; c < N; ++c)
#pragma unroll
    for (uint s = 0; s < kStreams; ++s) {
      float total = 0.0f;
#pragma unroll
      for (uint g = 0; g < kSimdgroups; ++g) total += scratch[(c * kSimdgroups + g) * kStreams + s];
      values[c][s] = total;
    }
  if constexpr (kBarrierAfter) threadgroup_barrier(mem_flags::mem_threadgroup);
}

// streams = anchor + gs (n rms(anchor) / rms(n) - anchor)
//         + gm delta rms(anchor) / rms(delta), per stream,
// of streams the pass before's exit e, which it keeps in `exits`, and n its
// RMS norm times `norm`.
template <uint Hidden>
inline void loop_entry_row(device float *streams, device float *exits, device const float *anchor,
                           device const float *delta, device const float *norm, device const float *state_gate,
                           device const float *mix_gate, uint row, uint tid, uint lane, uint sg,
                           threadgroup float *scratch) {
  constexpr uint kValues = Hidden / kRowThreads;
  const ulong base = ulong(row) * kStreams * Hidden;
  float red[4][kStreams] = {};
  if constexpr (Hidden % (kRowThreads * 4) == 0) {
    constexpr uint kVecs = kValues / 4;
    float4 av[kStreams][kVecs], ev[kStreams][kVecs];
    for (uint s = 0; s < kStreams; ++s)
      for (uint v = 0; v < kVecs; ++v) {
        const uint c = s * Hidden + (tid + v * kRowThreads) * 4;
        const float4 a = *reinterpret_cast<device const float4 *>(anchor + base + c);
        const float4 e = *reinterpret_cast<device const float4 *>(streams + base + c);
        const float4 w = *reinterpret_cast<device const float4 *>(norm + c);
        const float4 d = *reinterpret_cast<device const float4 *>(delta + base + c);
        av[s][v] = a;
        ev[s][v] = e;
        *reinterpret_cast<device float4 *>(exits + base + c) = e;
        const float4 a2 = a * a, e2 = e * e, ew2 = e2 * (w * w), d2 = d * d;
        red[0][s] += (a2.x + a2.y) + (a2.z + a2.w);
        red[1][s] += (e2.x + e2.y) + (e2.z + e2.w);
        red[2][s] += (ew2.x + ew2.y) + (ew2.z + ew2.w);
        red[3][s] += (d2.x + d2.y) + (d2.z + d2.w);
      }
    reduce_streams_multi<4>(red, scratch, lane, sg);
    for (uint s = 0; s < kStreams; ++s) {
      const float rms_anchor = sqrt(red[0][s] / Hidden + kRmsEpsilon);
      const float inverse = rsqrt(red[1][s] / Hidden + kRmsEpsilon);
      const float state_scale = inverse * rms_anchor / sqrt(inverse * inverse * red[2][s] / Hidden + kRmsEpsilon);
      const float delta_scale = rms_anchor / sqrt(red[3][s] / Hidden + kRmsEpsilon);
      for (uint v = 0; v < kVecs; ++v) {
        const uint c = s * Hidden + (tid + v * kRowThreads) * 4;
        const float4 a = av[s][v], e = ev[s][v];
        const float4 w = *reinterpret_cast<device const float4 *>(norm + c);
        const float4 sgv = *reinterpret_cast<device const float4 *>(state_gate + c);
        const float4 mgv = *reinterpret_cast<device const float4 *>(mix_gate + c);
        const float4 d = *reinterpret_cast<device const float4 *>(delta + base + c);
        *reinterpret_cast<device float4 *>(streams + base + c) =
            a + sgv * (e * w * state_scale - a) + mgv * d * delta_scale;
      }
    }
    return;
  } else if constexpr (Hidden % (kRowThreads * 2) == 0) {
    constexpr uint kVecs = kValues / 2;
    float2 av[kStreams][kVecs], ev[kStreams][kVecs];
    for (uint s = 0; s < kStreams; ++s)
      for (uint v = 0; v < kVecs; ++v) {
        const uint c = s * Hidden + (tid + v * kRowThreads) * 2;
        const float2 a = *reinterpret_cast<device const float2 *>(anchor + base + c);
        const float2 e = *reinterpret_cast<device const float2 *>(streams + base + c);
        const float2 w = *reinterpret_cast<device const float2 *>(norm + c);
        const float2 d = *reinterpret_cast<device const float2 *>(delta + base + c);
        av[s][v] = a;
        ev[s][v] = e;
        *reinterpret_cast<device float2 *>(exits + base + c) = e;
        const float2 a2 = a * a, e2 = e * e, ew2 = e2 * (w * w), d2 = d * d;
        red[0][s] += a2.x + a2.y;
        red[1][s] += e2.x + e2.y;
        red[2][s] += ew2.x + ew2.y;
        red[3][s] += d2.x + d2.y;
      }
    reduce_streams_multi<4>(red, scratch, lane, sg);
    for (uint s = 0; s < kStreams; ++s) {
      const float rms_anchor = sqrt(red[0][s] / Hidden + kRmsEpsilon);
      const float inverse = rsqrt(red[1][s] / Hidden + kRmsEpsilon);
      const float state_scale = inverse * rms_anchor / sqrt(inverse * inverse * red[2][s] / Hidden + kRmsEpsilon);
      const float delta_scale = rms_anchor / sqrt(red[3][s] / Hidden + kRmsEpsilon);
      for (uint v = 0; v < kVecs; ++v) {
        const uint c = s * Hidden + (tid + v * kRowThreads) * 2;
        const float2 a = av[s][v], e = ev[s][v];
        const float2 w = *reinterpret_cast<device const float2 *>(norm + c);
        const float2 sgv = *reinterpret_cast<device const float2 *>(state_gate + c);
        const float2 mgv = *reinterpret_cast<device const float2 *>(mix_gate + c);
        const float2 d = *reinterpret_cast<device const float2 *>(delta + base + c);
        *reinterpret_cast<device float2 *>(streams + base + c) =
            a + sgv * (e * w * state_scale - a) + mgv * d * delta_scale;
      }
    }
    return;
  }
  for (uint s = 0; s < kStreams; ++s)
    for (uint i = 0; i < kValues; ++i) {
      const uint c = s * Hidden + tid + i * kRowThreads;
      const float a = anchor[base + c], e = streams[base + c], w = norm[c], d = delta[base + c];
      red[0][s] += a * a;
      red[1][s] += e * e;
      red[2][s] += e * e * w * w;
      red[3][s] += d * d;
    }
  reduce_streams_multi<4>(red, scratch, lane, sg);
  for (uint s = 0; s < kStreams; ++s) {
    const float rms_anchor = sqrt(red[0][s] / Hidden + kRmsEpsilon);
    const float inverse = rsqrt(red[1][s] / Hidden + kRmsEpsilon);
    // n = e w inverse, whose RMS is inverse sqrt(mean(e^2 w^2)).
    const float state_scale = inverse * rms_anchor / sqrt(inverse * inverse * red[2][s] / Hidden + kRmsEpsilon);
    const float delta_scale = rms_anchor / sqrt(red[3][s] / Hidden + kRmsEpsilon);
    for (uint i = 0; i < kValues; ++i) {
      const uint c = s * Hidden + tid + i * kRowThreads;
      const float a = anchor[base + c], e = streams[base + c];
      exits[base + c] = e;
      streams[base + c] =
          a + state_gate[c] * (e * norm[c] * state_scale - a) + mix_gate[c] * delta[base + c] * delta_scale;
    }
  }
}

// streams = kappa streams + gamma delta rms(streams) / rms(delta), per stream.
template <uint Hidden>
inline void loop_mixer_row(device float *streams, device const float *delta, device const float *kappa,
                           device const float *gamma, uint row, uint tid, uint lane, uint sg,
                           threadgroup float *scratch) {
  constexpr uint kValues = Hidden / kRowThreads;
  const ulong base = ulong(row) * kStreams * Hidden;
  float red[2][kStreams] = {};
  if constexpr (Hidden % (kRowThreads * 4) == 0) {
    constexpr uint kVecs = kValues / 4;
    float4 xv[kStreams][kVecs], dv[kStreams][kVecs];
    for (uint s = 0; s < kStreams; ++s)
      for (uint v = 0; v < kVecs; ++v) {
        const uint c = s * Hidden + (tid + v * kRowThreads) * 4;
        const float4 x = *reinterpret_cast<device const float4 *>(streams + base + c);
        const float4 d = *reinterpret_cast<device const float4 *>(delta + base + c);
        xv[s][v] = x;
        dv[s][v] = d;
        const float4 x2 = x * x, d2 = d * d;
        red[0][s] += (x2.x + x2.y) + (x2.z + x2.w);
        red[1][s] += (d2.x + d2.y) + (d2.z + d2.w);
      }
    reduce_streams_multi<2>(red, scratch, lane, sg);
    for (uint s = 0; s < kStreams; ++s) {
      const float scale = sqrt(red[0][s] / Hidden + kRmsEpsilon) / sqrt(red[1][s] / Hidden + kRmsEpsilon);
      for (uint v = 0; v < kVecs; ++v) {
        const uint c = s * Hidden + (tid + v * kRowThreads) * 4;
        const float4 kv = *reinterpret_cast<device const float4 *>(kappa + c);
        const float4 gv = *reinterpret_cast<device const float4 *>(gamma + c);
        *reinterpret_cast<device float4 *>(streams + base + c) = kv * xv[s][v] + gv * dv[s][v] * scale;
      }
    }
    return;
  } else if constexpr (Hidden % (kRowThreads * 2) == 0) {
    constexpr uint kVecs = kValues / 2;
    float2 xv[kStreams][kVecs], dv[kStreams][kVecs];
    for (uint s = 0; s < kStreams; ++s)
      for (uint v = 0; v < kVecs; ++v) {
        const uint c = s * Hidden + (tid + v * kRowThreads) * 2;
        const float2 x = *reinterpret_cast<device const float2 *>(streams + base + c);
        const float2 d = *reinterpret_cast<device const float2 *>(delta + base + c);
        xv[s][v] = x;
        dv[s][v] = d;
        const float2 x2 = x * x, d2 = d * d;
        red[0][s] += x2.x + x2.y;
        red[1][s] += d2.x + d2.y;
      }
    reduce_streams_multi<2>(red, scratch, lane, sg);
    for (uint s = 0; s < kStreams; ++s) {
      const float scale = sqrt(red[0][s] / Hidden + kRmsEpsilon) / sqrt(red[1][s] / Hidden + kRmsEpsilon);
      for (uint v = 0; v < kVecs; ++v) {
        const uint c = s * Hidden + (tid + v * kRowThreads) * 2;
        const float2 kv = *reinterpret_cast<device const float2 *>(kappa + c);
        const float2 gv = *reinterpret_cast<device const float2 *>(gamma + c);
        *reinterpret_cast<device float2 *>(streams + base + c) = kv * xv[s][v] + gv * dv[s][v] * scale;
      }
    }
    return;
  }
  for (uint s = 0; s < kStreams; ++s)
    for (uint i = 0; i < kValues; ++i) {
      const uint c = s * Hidden + tid + i * kRowThreads;
      const float x = streams[base + c], d = delta[base + c];
      red[0][s] += x * x;
      red[1][s] += d * d;
    }
  reduce_streams_multi<2>(red, scratch, lane, sg);
  for (uint s = 0; s < kStreams; ++s) {
    const float scale = sqrt(red[0][s] / Hidden + kRmsEpsilon) / sqrt(red[1][s] / Hidden + kRmsEpsilon);
    for (uint i = 0; i < kValues; ++i) {
      const uint c = s * Hidden + tid + i * kRowThreads;
      streams[base + c] = kappa[c] * streams[base + c] + gamma[c] * delta[base + c] * scale;
    }
  }
}

// streams = rms_match((1 + omega) * streams - omega * (ref * rms(streams) / rms(ref))), per stream.
template <uint Hidden>
inline void loop_contrastive_row(device float *streams, device const float *ref, float omega, bool rms_match, uint row,
                                 uint tid, uint lane, uint sg, threadgroup float *scratch) {
  constexpr uint kValues = Hidden / kRowThreads;
  const ulong base = ulong(row) * kStreams * Hidden;
  float red[2][kStreams] = {};
  if constexpr (Hidden % (kRowThreads * 4) == 0) {
    constexpr uint kVecs = kValues / 4;
    float4 xv[kStreams][kVecs], rv[kStreams][kVecs];
    for (uint s = 0; s < kStreams; ++s)
      for (uint v = 0; v < kVecs; ++v) {
        const uint c = s * Hidden + (tid + v * kRowThreads) * 4;
        const float4 x = *reinterpret_cast<device const float4 *>(streams + base + c);
        const float4 r = *reinterpret_cast<device const float4 *>(ref + base + c);
        xv[s][v] = x;
        rv[s][v] = r;
        const float4 x2 = x * x, r2 = r * r;
        red[0][s] += (x2.x + x2.y) + (x2.z + x2.w);
        red[1][s] += (r2.x + r2.y) + (r2.z + r2.w);
      }
    reduce_streams_multi<2, true>(red, scratch, lane, sg);
    float rms_final[kStreams];
    float cd_sq[kStreams] = {};
    const float alpha = 1.0f + omega;
    for (uint s = 0; s < kStreams; ++s) {
      rms_final[s] = sqrt(red[0][s] / Hidden + kRmsEpsilon);
      const float ref_scale = rms_final[s] / sqrt(red[1][s] / Hidden + kRmsEpsilon);
      for (uint v = 0; v < kVecs; ++v) {
        const float4 x_cd = alpha * xv[s][v] - omega * (rv[s][v] * ref_scale);
        if (rms_match) {
          xv[s][v] = x_cd;
          const float4 c2 = x_cd * x_cd;
          cd_sq[s] += (c2.x + c2.y) + (c2.z + c2.w);
        } else {
          const uint c = s * Hidden + (tid + v * kRowThreads) * 4;
          *reinterpret_cast<device float4 *>(streams + base + c) = x_cd;
        }
      }
    }
    if (!rms_match) return;
    reduce_streams(cd_sq, kStreams, scratch, lane, sg);
    for (uint s = 0; s < kStreams; ++s) {
      const float out_scale = rms_final[s] / sqrt(cd_sq[s] / Hidden + kRmsEpsilon);
      for (uint v = 0; v < kVecs; ++v) {
        const uint c = s * Hidden + (tid + v * kRowThreads) * 4;
        *reinterpret_cast<device float4 *>(streams + base + c) = xv[s][v] * out_scale;
      }
    }
    return;
  } else if constexpr (Hidden % (kRowThreads * 2) == 0) {
    constexpr uint kVecs = kValues / 2;
    float2 xv[kStreams][kVecs], rv[kStreams][kVecs];
    for (uint s = 0; s < kStreams; ++s)
      for (uint v = 0; v < kVecs; ++v) {
        const uint c = s * Hidden + (tid + v * kRowThreads) * 2;
        const float2 x = *reinterpret_cast<device const float2 *>(streams + base + c);
        const float2 r = *reinterpret_cast<device const float2 *>(ref + base + c);
        xv[s][v] = x;
        rv[s][v] = r;
        const float2 x2 = x * x, r2 = r * r;
        red[0][s] += x2.x + x2.y;
        red[1][s] += r2.x + r2.y;
      }
    reduce_streams_multi<2, true>(red, scratch, lane, sg);
    float rms_final[kStreams];
    float cd_sq[kStreams] = {};
    const float alpha = 1.0f + omega;
    for (uint s = 0; s < kStreams; ++s) {
      rms_final[s] = sqrt(red[0][s] / Hidden + kRmsEpsilon);
      const float ref_scale = rms_final[s] / sqrt(red[1][s] / Hidden + kRmsEpsilon);
      for (uint v = 0; v < kVecs; ++v) {
        const float2 x_cd = alpha * xv[s][v] - omega * (rv[s][v] * ref_scale);
        if (rms_match) {
          xv[s][v] = x_cd;
          const float2 c2 = x_cd * x_cd;
          cd_sq[s] += c2.x + c2.y;
        } else {
          const uint c = s * Hidden + (tid + v * kRowThreads) * 2;
          *reinterpret_cast<device float2 *>(streams + base + c) = x_cd;
        }
      }
    }
    if (!rms_match) return;
    reduce_streams(cd_sq, kStreams, scratch, lane, sg);
    for (uint s = 0; s < kStreams; ++s) {
      const float out_scale = rms_final[s] / sqrt(cd_sq[s] / Hidden + kRmsEpsilon);
      for (uint v = 0; v < kVecs; ++v) {
        const uint c = s * Hidden + (tid + v * kRowThreads) * 2;
        *reinterpret_cast<device float2 *>(streams + base + c) = xv[s][v] * out_scale;
      }
    }
    return;
  }
  for (uint s = 0; s < kStreams; ++s)
    for (uint i = 0; i < kValues; ++i) {
      const uint c = s * Hidden + tid + i * kRowThreads;
      const float x = streams[base + c], r = ref[base + c];
      red[0][s] += x * x;
      red[1][s] += r * r;
    }
  reduce_streams_multi<2, true>(red, scratch, lane, sg);
  float rms_final[kStreams];
  float cd_sq[kStreams] = {};
  float cd_vals[kStreams][kValues];
  const float alpha = 1.0f + omega;
  for (uint s = 0; s < kStreams; ++s) {
    rms_final[s] = sqrt(red[0][s] / Hidden + kRmsEpsilon);
    const float ref_scale = rms_final[s] / sqrt(red[1][s] / Hidden + kRmsEpsilon);
    for (uint i = 0; i < kValues; ++i) {
      const uint c = s * Hidden + tid + i * kRowThreads;
      const float x_cd = alpha * streams[base + c] - omega * (ref[base + c] * ref_scale);
      if (rms_match) {
        cd_vals[s][i] = x_cd;
        cd_sq[s] += x_cd * x_cd;
      } else {
        streams[base + c] = x_cd;
      }
    }
  }
  if (!rms_match) return;
  reduce_streams(cd_sq, kStreams, scratch, lane, sg);
  for (uint s = 0; s < kStreams; ++s) {
    const float out_scale = rms_final[s] / sqrt(cd_sq[s] / Hidden + kRmsEpsilon);
    for (uint i = 0; i < kValues; ++i) {
      const uint c = s * Hidden + tid + i * kRowThreads;
      streams[base + c] = cd_vals[s][i] * out_scale;
    }
  }
}

#define LOOP_ADAPTER_KERNELS(hidden)                                                                            \
  kernel void loop_adapter_entry_##hidden(                                                                       \
      device float *streams [[buffer(0)]], device float *exits [[buffer(1)]],                                    \
      device const float *anchor [[buffer(2)]], device const float *delta [[buffer(3)]],                         \
      device const float *norm [[buffer(4)]], device const float *state_gate [[buffer(5)]],                      \
      device const float *mix_gate [[buffer(6)]], constant HyperConnectionParams &p [[buffer(7)]],               \
      uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],                       \
      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {                     \
    threadgroup float scratch[4 * kSimdgroups * kStreams];                                                       \
    if (row >= p.rows) return;                                                                                   \
    loop_entry_row<hidden>(streams, exits, anchor, delta, norm, state_gate, mix_gate, row, tid, lane, sg,        \
                           scratch);                                                                             \
  }                                                                                                              \
  kernel void loop_adapter_mixer_##hidden(                                                                       \
      device float *streams [[buffer(0)]], device const float *delta [[buffer(1)]],                              \
      device const float *kappa [[buffer(2)]], device const float *gamma [[buffer(3)]],                          \
      constant HyperConnectionParams &p [[buffer(4)]], uint row [[threadgroup_position_in_grid]],                \
      uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],                         \
      uint sg [[simdgroup_index_in_threadgroup]]) {                                                              \
    threadgroup float scratch[2 * kSimdgroups * kStreams];                                                       \
    if (row >= p.rows) return;                                                                                   \
    loop_mixer_row<hidden>(streams, delta, kappa, gamma, row, tid, lane, sg, scratch);                           \
  }                                                                                                              \
  kernel void loop_adapter_cd_##hidden(                                                                          \
      device float *streams [[buffer(0)]], device const float *ref [[buffer(1)]],                                \
      constant HyperLoopContrastiveParams &p [[buffer(2)]], uint row [[threadgroup_position_in_grid]],           \
      uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],                         \
      uint sg [[simdgroup_index_in_threadgroup]]) {                                                              \
    threadgroup float scratch[2 * kSimdgroups * kStreams];                                                       \
    if (row >= p.hyper.rows) return;                                                                             \
    loop_contrastive_row<hidden>(streams, ref, p.omega, p.rms_match != 0, row, tid, lane, sg, scratch);          \
  }

HYPER_CONNECTION_NORM_WIDTHS(LOOP_ADAPTER_KERNELS)

#undef LOOP_ADAPTER_KERNELS
