#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/draft_context_kv.h"
#include "metal/kernels/common/draft_context_window.h"
#include "metal/kernels/common/lane_bindings.h"

// A grid of (row, KV head) tasks of a draft of KVHeads KV heads.
template <uint KVHeads>
inline void prefill_draft_context_kv_body(
    device const bfloat *context_kv, device const bfloat *k_norm,
    device const float *rope_cos, device const float *rope_sin,
    device bfloat *keys, device bfloat *values,
    DraftContextParams params, uint task, uint thread_index,
    uint lane, uint simd_group, threadgroup float *reductions,
    threadgroup bfloat *normalized) {
  constexpr uint RowWidth = 2 * KVHeads * SPLASH_DRAFT_HEAD_DIMENSION;
  const uint row = task / KVHeads;
  if (row >= params.tokens)
    return;
  draft_context_kv_phase<KVHeads>(
      context_kv + ulong(row) * RowWidth, k_norm,
      rope_cos + ulong(row) * SPLASH_DRAFT_ROPE_PAIRS,
      rope_sin + ulong(row) * SPLASH_DRAFT_ROPE_PAIRS, keys, values,
      params.start_position + row, task % KVHeads, thread_index, lane,
      simd_group, reductions, normalized);
}

#define SPLASH_PREFILL_DRAFT_CONTEXT_KV(NAME, KV_HEADS)                        \
  kernel void NAME(device const bfloat *context_kv [[buffer(0)]],              \
                   device const bfloat *k_norm [[buffer(1)]],                  \
                   device const float *rope_cos [[buffer(2)]],                 \
                   device const float *rope_sin [[buffer(3)]],                 \
                   device bfloat *keys [[buffer(4)]],                          \
                   device bfloat *values [[buffer(5)]],                        \
                   constant DraftContextParams &params [[buffer(6)]],          \
                   uint task [[threadgroup_position_in_grid]],                 \
                   uint thread_index [[thread_index_in_threadgroup]],          \
                   uint lane [[thread_index_in_simdgroup]],                    \
                   uint simd_group [[simdgroup_index_in_threadgroup]]) {       \
    threadgroup float reductions[8];                                           \
    threadgroup bfloat normalized[SPLASH_DRAFT_HEAD_DIMENSION];                \
    prefill_draft_context_kv_body<KV_HEADS>(                                   \
        context_kv, k_norm, rope_cos, rope_sin, keys, values, params, task,    \
        thread_index, lane, simd_group, reductions, normalized);               \
  }

#define SPLASH_PREFILL_DRAFT_CONTEXT_KV_BATCH(NAME, KV_HEADS)                  \
  kernel void NAME(device const bfloat *context_kv [[buffer(0)]],              \
                   device const bfloat *k_norm [[buffer(1)]],                  \
                   device const float *rope_cos [[buffer(2)]],                 \
                   device const float *rope_sin [[buffer(3)]],                 \
                   constant DraftContextPrefillBatchParams &params [[buffer(4)]], \
                   constant uint64_t *lanes [[buffer(5)]],                     \
                   uint2 gid [[threadgroup_position_in_grid]],                 \
                   uint thread_index [[thread_index_in_threadgroup]],          \
                   uint lane [[thread_index_in_simdgroup]],                    \
                   uint simd_group [[simdgroup_index_in_threadgroup]]) {       \
    if (gid.y >= params.spans)                                                 \
      return;                                                                  \
    constexpr uint RowWidth = 2 * KV_HEADS * SPLASH_DRAFT_HEAD_DIMENSION;      \
    const uint compact_row = params.compact_row[gid.y];                        \
    const uint rows = params.rows[gid.y];                                      \
    if (gid.x >= rows * KV_HEADS)                                              \
      return;                                                                  \
    threadgroup float reductions[8];                                           \
    threadgroup bfloat normalized[SPLASH_DRAFT_HEAD_DIMENSION];                \
    device bfloat *keys = splash_lane_ptr<bfloat>(lanes, 0, gid.y);            \
    device bfloat *values = splash_lane_ptr<bfloat>(lanes, 1, gid.y);          \
    const DraftContextParams seq_params{rows, params.start_position[gid.y]};   \
    prefill_draft_context_kv_body<KV_HEADS>(                                   \
        context_kv + ulong(compact_row) * RowWidth, k_norm,                    \
        rope_cos + ulong(compact_row) * SPLASH_DRAFT_ROPE_PAIRS,               \
        rope_sin + ulong(compact_row) * SPLASH_DRAFT_ROPE_PAIRS, keys, values, \
        seq_params, gid.x, thread_index, lane, simd_group, reductions,         \
        normalized);                                                           \
  }

#define SPLASH_PREFILL_DRAFT_CONTEXT_KV_PAIR(q, kv, suffix, kv_suffix)        \
  SPLASH_PREFILL_DRAFT_CONTEXT_KV(prefill_draft_context_kv##kv_suffix, kv)     \
  SPLASH_PREFILL_DRAFT_CONTEXT_KV_BATCH(prefill_draft_context_kv_batch##kv_suffix, kv)
SPLASH_DRAFT_HEAD_PAIRS(SPLASH_PREFILL_DRAFT_CONTEXT_KV_PAIR)
#undef SPLASH_PREFILL_DRAFT_CONTEXT_KV_PAIR
#undef SPLASH_PREFILL_DRAFT_CONTEXT_KV_BATCH

kernel void
prefill_draft_context_store(device const bfloat *context [[buffer(0)]],
                            device uchar *window [[buffer(1)]],
                            constant DraftContextWindowParams &params
                            [[buffer(2)]],
                            uint threadgroup_index
                            [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint simd_group
                            [[simdgroup_index_in_threadgroup]]) {
  DraftContextGroup at;
  if (draft_context_group(params, threadgroup_index, simd_group, at))
    draft_context_store(context, window, params, at, lane);
}

kernel void
prefill_draft_context_store_batch(device const bfloat *context [[buffer(0)]],
                                  constant DraftContextPrefillBatchParams &params [[buffer(1)]],
                                  constant uint64_t *lanes [[buffer(2)]],
                                  uint2 gid [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint simd_group [[simdgroup_index_in_threadgroup]]) {
  if (gid.y >= params.spans)
    return;
  const uint compact_row = params.compact_row[gid.y];
  const DraftContextWindowParams wp{params.rows[gid.y], params.start_position[gid.y], params.width};
  DraftContextGroup at;
  if (draft_context_group(wp, gid.x, simd_group, at)) {
    device uchar *window = splash_lane_ptr<uchar>(lanes, 0, gid.y);
    draft_context_store(context + ulong(compact_row) * params.width, window, wp, at, lane);
  }
}

kernel void
prefill_draft_context_load(device const uchar *window [[buffer(0)]],
                           device bfloat *context [[buffer(1)]],
                           constant DraftContextWindowParams &params
                           [[buffer(2)]],
                           uint threadgroup_index
                           [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint simd_group
                           [[simdgroup_index_in_threadgroup]]) {
  DraftContextGroup at;
  if (!draft_context_group(params, threadgroup_index, simd_group, at))
    return;
  device const half2 *groups = reinterpret_cast<device const half2 *>(
      window + draft_context_codes_bytes(params.width));
  const half2 group = groups[ulong(at.slot) * at.groups + at.group];
  const uchar byte = window[ulong(at.slot) * (params.width / 2) +
                            at.group * (SPLASH_DRAFT_CONTEXT_GROUP / 2) + lane];
  const float scale = float(group.x), minimum = float(group.y);
  device bfloat *values = context + ulong(at.row) * params.width +
                          at.group * SPLASH_DRAFT_CONTEXT_GROUP + 2 * lane;
  values[0] = bfloat(fma(float(byte & 15), scale, minimum));
  values[1] = bfloat(fma(float(byte >> 4), scale, minimum));
}
