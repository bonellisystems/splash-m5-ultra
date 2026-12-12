#pragma once

#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/paged_attention_tile.h"

// Sparse paged attention: a tile of RowsPerTile query rows of one KV head
// attends only to the blocks of SPLASH_ATTENTION_BLOCK_TOKENS tokens its block
// list names, each entry a block and the tile's rows that attend it
// (metal/abi/PagedAttention.h), or, without a list, to every block of its
// history. Its KV layout keeps values token-major like keys
// (kv::Layout::valuesTokenMajor), so each block's keys and values are a
// contiguous run of its page. A step gathers SplashSparseStep::Blocks blocks'
// keys into threadgroup memory, a tile of Tokens tokens, and runs the same
// MPP QK as the page loop on it; the softmax masks each row's tokens in
// blocks it does not attend and past its causal end; the step's values then
// take the keys' place for PV. Splits share the list out in equal runs of
// whole partition units.

// The list entry of a step's slot past the list's end.
constant uint SplashSparseNoEntry = 0xffffffffu;
// Splits take runs of whole units of this many blocks, a multiple of every
// format's step, so that the split and reduce kernels of either format share
// one partition.
constant uint SplashSparsePartitionBlocks = 8;
// A split takes at least this many entries of a long list: it writes
// partials of every fused row of the tile, which the reduce reads back, and
// fewer blocks per split would move more partials than KV. A short list
// (one below the QSA budget, or a lane's without one) spreads over at least
// SplashSparseMinimumSplits splits of a partition unit each instead, as the
// page loop's history does, so that a single lane's few threadgroups do not
// leave the GPU idle.
constant uint SplashSparseSplitBlocks = SPLASH_SPARSE_SPLIT_BLOCKS;
constant uint SplashSparseMinimumSplits = SPLASH_SPARSE_MINIMUM_SPLITS;
constant uint SplashSparseBlockTokens = SPLASH_ATTENTION_BLOCK_TOKENS;

template <typename CacheElement, uint M = 96, bool Int8Queries = false> struct SplashSparseStep {
  // 64 tokens (16 blocks) for INT8 Q+K+V with aliased stage/scores (25.5 KiB TGEM),
  // 32 tokens (8 blocks) for INT8 non-Q8Q and BF16 M<=64, 16 tokens for BF16 M=96.
  static constexpr constant uint Blocks =
      (Int8Queries && is_same<CacheElement, int8_t>::value && M == 64u) ? 16u
      : (is_same<CacheElement, int8_t>::value || M <= 64u) ? 8u
      : 4u;
  static constexpr constant uint Tokens = Blocks * SplashSparseBlockTokens;
};

static_assert(SplashSparsePartitionBlocks % SplashSparseStep<int8_t, 96>::Blocks == 0 &&
                  SplashSparsePartitionBlocks % SplashSparseStep<bfloat, 96>::Blocks == 0 &&
                  SplashSparsePartitionBlocks % SplashSparseStep<bfloat, 64>::Blocks == 0,
              "a partition unit is whole steps of either format");
static_assert(SplashKvPageTokens % SplashSparseBlockTokens == 0,
              "a page holds whole blocks");

// The entries one split takes of a list of `count`, of at most `splits`
// splits: an equal share in whole partition units, of at least
// SplashSparseSplitBlocks entries, over at least SplashSparseMinimumSplits
// splits where the list has as many units. It depends on the list alone, so
// a lane's partition is its own whatever lanes run with it. Every split past
// the written ones takes none.
inline uint splash_sparse_split_entries(uint count, uint splits) {
  const uint units = (count + SplashSparsePartitionBlocks - 1) / SplashSparsePartitionBlocks;
  const uint used = clamp(max((count + SplashSparseSplitBlocks - 1) / SplashSparseSplitBlocks,
                              min(SplashSparseMinimumSplits, units)),
                          1u, splits);
  const uint share = (count + used - 1) / used;
  return (share + SplashSparsePartitionBlocks - 1) / SplashSparsePartitionBlocks *
         SplashSparsePartitionBlocks;
}

inline uint splash_sparse_written_splits(uint count, uint splits) {
  const uint per_split = splash_sparse_split_entries(count, splits);
  return per_split ? (count + per_split - 1) / per_split : 0;
}

// The blocks a tile's rows see without a list: every block up to the last
// row's token.
inline uint splash_sparse_history_blocks(uint first_position, uint active_rows) {
  return (first_position + active_rows + SplashSparseBlockTokens - 1) /
         SplashSparseBlockTokens;
}

// The scratch of a sparse tile: the step's list entries and their pages, its
// staged keys or values [token][dimension] and, for INT8, their scales, and
// the page loop's scores, probabilities and row statistics. A Located tile
// keeps its blocks' places apart (splash_sparse_attention_tile), so that the
// other tiles' scratch is no larger.
template <typename CacheElement, uint M, uint HeadDim, bool Int8Queries = false> struct SplashSparseScratch {
  static constexpr constant uint Blocks = SplashSparseStep<CacheElement, M, Int8Queries>::Blocks;
  static constexpr constant uint Tokens = SplashSparseStep<CacheElement, M, Int8Queries>::Tokens;
  static constexpr constant uint ScaleSlots = is_same<CacheElement, int8_t>::value ? Tokens : 1u;
  uint entries[Blocks];
  SplashKvPage pages[Blocks];
  // For Int8Queries (N=64), stage (16 KiB) aliases scores (16 KiB) since their lifetimes never overlap.
  alignas(16) CacheElement stage[Int8Queries ? 16u : Tokens * HeadDim];
  alignas(16) float key_scales[ScaleSlots];
  alignas(16) float value_scales[ScaleSlots];
  alignas(16) float scores[M * Tokens];
  alignas(16) bfloat probabilities[M * Tokens];
  float row_max[M];
  float row_sum[M];
  float previous_scale[M];
  float query_scales[Int8Queries ? M : 1u];
  atomic_uint rescale;
  uint contiguous;
  uint interior;
};

// The place in its page of the block of a step's slot: the block's own, or
// for a Located tile the one its location names.
template <bool Located>
inline uint splash_sparse_place(threadgroup const uint *entries, threadgroup const uint *places, uint slot) {
  if constexpr (Located)
    return places[slot];
  else
    return (entries[slot] >> SPLASH_ATTENTION_BLOCK_ROW_BITS) % (SplashKvPageTokens / SplashSparseBlockTokens);
}

// Copies one tensor's rows of the step's tokens (keys or values, both
// token-major) into the stage, 16 bytes a thread at a time; tokens of a slot
// past the list's end are zero, so that their products are too.
template <uint KVHeads, uint HeadDim, typename CacheElement, uint Tokens, bool Located, bool Quantized = false>
inline void splash_sparse_gather(
    threadgroup CacheElement *stage, threadgroup const uint *entries,
    threadgroup const SplashKvPage *pages, threadgroup const uint *places,
    const SplashKvAddressing<KVHeads, HeadDim, CacheElement> addressing, bool values,
    threadgroup float *key_scales, threadgroup float *value_scales,
    uint thread_index) {
  (void)key_scales;
  (void)value_scales;
  constexpr uint D = HeadDim;
  constexpr uint RowChunks = D * sizeof(CacheElement) / 16;
  constexpr uint Blocks = Tokens / SplashSparseBlockTokens;
  if constexpr (Blocks == 16u && (SplashSparseBlockTokens * RowChunks) % 16u == 0u) {
    // One 16-lane half-warp owns one block slot (4 consecutive tokens = 1024B for INT8 D=256).
    const uint slot = thread_index >> 4u;
    const uint in16 = thread_index & 15u;
    const uint entry = entries[slot];
    const bool valid = entry != SplashSparseNoEntry;
    device const uint4 *src = nullptr;
    SplashKvPageTensors<CacheElement> tensors{};
    uint page_token = 0u;
    if (valid) {
      page_token = splash_sparse_place<Located>(entries, places, slot) * SplashSparseBlockTokens;
      tensors = addressing.page(pages[slot]);
      src = reinterpret_cast<device const uint4 *>(
          (values ? tensors.values : tensors.keys) + ulong(page_token) * D);
    }
    if constexpr (Quantized) {
      if (!values && in16 < SplashSparseBlockTokens) {
        key_scales[slot * SplashSparseBlockTokens + in16] = valid ? tensors.key_scales[page_token + in16] : 0.0f;
        value_scales[slot * SplashSparseBlockTokens + in16] = valid ? tensors.value_scales[page_token + in16] : 0.0f;
      }
    }
    threadgroup uint4 *dst =
        reinterpret_cast<threadgroup uint4 *>(stage + slot * SplashSparseBlockTokens * D);
    constexpr uint Iters = (SplashSparseBlockTokens * RowChunks) / 16u;
#pragma unroll
    for (uint i = 0; i < Iters; ++i)
      dst[i * 16u + in16] = valid ? src[i * 16u + in16] : uint4(0);
    return;
  }
  if constexpr (Blocks == 8u && (SplashSparseBlockTokens * RowChunks) % 32u == 0u) {
    // One 32-lane simdgroup owns one block slot (4 consecutive tokens): single
    // page lookup per simdgroup, uniform branch, and coalesced 512B streams.
    const uint slot = thread_index >> 5u;
    const uint lane = thread_index & 31u;
    const uint entry = entries[slot];
    const bool valid = entry != SplashSparseNoEntry;
    device const uint4 *src = nullptr;
    SplashKvPageTensors<CacheElement> tensors{};
    uint page_token = 0u;
    if (valid) {
      page_token = splash_sparse_place<Located>(entries, places, slot) * SplashSparseBlockTokens;
      tensors = addressing.page(pages[slot]);
      src = reinterpret_cast<device const uint4 *>(
          (values ? tensors.values : tensors.keys) + ulong(page_token) * D);
    }
    if constexpr (Quantized) {
      if (!values && lane < SplashSparseBlockTokens) {
        key_scales[slot * SplashSparseBlockTokens + lane] = valid ? tensors.key_scales[page_token + lane] : 0.0f;
        value_scales[slot * SplashSparseBlockTokens + lane] = valid ? tensors.value_scales[page_token + lane] : 0.0f;
      }
    }
    threadgroup uint4 *dst =
        reinterpret_cast<threadgroup uint4 *>(stage + slot * SplashSparseBlockTokens * D);
    constexpr uint Iters = (SplashSparseBlockTokens * RowChunks) / 32u;
#pragma unroll
    for (uint i = 0; i < Iters; ++i)
      dst[i * 32u + lane] = valid ? src[i * 32u + lane] : uint4(0);
    return;
  }
  for (uint chunk = thread_index; chunk < Tokens * RowChunks; chunk += 256) {
    const uint token = chunk / RowChunks;
    const uint slot = token / SplashSparseBlockTokens;
    uint4 data = 0;
    if (entries[slot] != SplashSparseNoEntry) {
      const uint page_token = splash_sparse_place<Located>(entries, places, slot) * SplashSparseBlockTokens +
                              token % SplashSparseBlockTokens;
      const SplashKvPageTensors<CacheElement> tensors = addressing.page(pages[slot]);
      device const CacheElement *row =
          (values ? tensors.values : tensors.keys) + ulong(page_token) * D;
      data = reinterpret_cast<device const uint4 *>(row)[chunk % RowChunks];
    }
    reinterpret_cast<threadgroup uint4 *>(stage + token * D)[chunk % RowChunks] = data;
  }
}

// One softmax lane of a step: eight consecutive tokens (two blocks) of one
// fused row, whose key-scaled scores become value-scaled bf16 probabilities
// as in splash_attention_page_softmax. A token counts when the row's
// bit of its block's entry is set and it is not past the row's causal end,
// nor, for a tree's row (SplashAttentionTree), a row of its block off its
// path or, through a list, one its row mask (`attended`, the indexer's of
// the tile's rows) leaves out; rows past the tile's active ones mirror the
// last active row.
template <uint QueryHeadsPerKVHead, uint Tokens, uint HeadDim, bool Quantized, typename Score = float,
          bool PerRowScale = false>
inline void splash_sparse_softmax_lane(
    threadgroup const Score *scores, float score_scale, threadgroup const float *query_scales,
    threadgroup bfloat *probabilities,
    threadgroup float *row_max, threadgroup float *row_sum,
    threadgroup float *previous_scale, threadgroup atomic_uint *rescale,
    threadgroup const float *key_scales, threadgroup const float *value_scales,
    threadgroup const uint *entries, uint first_position, uint active_rows,
    SplashAttentionTree tree, device const uint *attended, uint lane_index) {
  (void)query_scales;
  constexpr uint TokensPerLane = 8;
  constexpr uint LanesPerRow = Tokens / TokensPerLane;
  static_assert(TokensPerLane == 2 * SplashSparseBlockTokens, "a lane's tokens are two blocks");
  static_assert(LanesPerRow == 2 || LanesPerRow == 4 || LanesPerRow == 8,
                "a row's lanes shuffle as a pair, quad, or octet");
  const uint fused_row = lane_index / LanesPerRow;
  const uint column = lane_index % LanesPerRow * TokensPerLane;
  // Pre-multiply score_scale by log2(e) to use native 1-cycle fast::exp2.
  const float row_scale = PerRowScale ? query_scales[fused_row] : score_scale;
  const float log2_scale = row_scale * 1.4426950408889634f;
  const uint row = min(fused_row / QueryHeadsPerKVHead, active_rows - 1);
  const uint causal_end = first_position + row + 1;
  // Of a tree's block, the row's path, through a list only its rows in
  // blocks the row attends: every other token sees all of it.
  const uint anchor = tree.rows ? tree.anchor : causal_end;
  const uint ancestors = tree.rows ? tree.rows[row].ancestors & (attended ? attended[row] : ~0u) : 0u;
  uint allowed = 0;
#pragma unroll
  for (uint slot = 0; slot < 2; ++slot) {
    const uint entry = entries[column / SplashSparseBlockTokens + slot];
    if (entry == SplashSparseNoEntry || !((entry >> row) & 1u))
      continue;
    const uint first = (entry >> SPLASH_ATTENTION_BLOCK_ROW_BITS) * SplashSparseBlockTokens;
    if (!tree.rows) {
      const uint bm = (first + SplashSparseBlockTokens <= causal_end)
                          ? ((1u << SplashSparseBlockTokens) - 1u)
                          : (first < causal_end ? ((1u << (causal_end - first)) - 1u) : 0u);
      allowed |= bm << (slot * SplashSparseBlockTokens);
    } else {
#pragma unroll
      for (uint t = 0; t < SplashSparseBlockTokens; ++t)
        if (first + t < causal_end &&
            (first + t < anchor || ((ancestors >> min(first + t - anchor, 31u)) & 1u)))
          allowed |= 1u << (slot * SplashSparseBlockTokens + t);
    }
  }
  threadgroup const vec<Score, 4> *scores4 =
      reinterpret_cast<threadgroup const vec<Score, 4> *>(scores + fused_row * Tokens + column);
  float4 low = float4(scores4[0]), high = float4(scores4[1]);
  if constexpr (Quantized) {
    threadgroup const float4 *ks4 = reinterpret_cast<threadgroup const float4 *>(key_scales + column);
    low *= ks4[0];
    high *= ks4[1];
  }
  low *= log2_scale;
  high *= log2_scale;
  float score[TokensPerLane] = {
      (allowed & 1u) ? low.x : -INFINITY,   (allowed & 2u) ? low.y : -INFINITY,
      (allowed & 4u) ? low.z : -INFINITY,   (allowed & 8u) ? low.w : -INFINITY,
      (allowed & 16u) ? high.x : -INFINITY, (allowed & 32u) ? high.y : -INFINITY,
      (allowed & 64u) ? high.z : -INFINITY, (allowed & 128u) ? high.w : -INFINITY,
  };
  float local_max = -INFINITY;
#pragma unroll
  for (uint j = 0; j < TokensPerLane; ++j)
    local_max = max(local_max, score[j]);
  local_max = max(local_max, simd_shuffle_xor(local_max, 1));
  if constexpr (LanesPerRow >= 4)
    local_max = max(local_max, simd_shuffle_xor(local_max, 2));
  if constexpr (LanesPerRow == 8)
    local_max = max(local_max, simd_shuffle_xor(local_max, 4));
  const float previous_max = row_max[fused_row];
  const float next_max = max(previous_max, local_max);
  float probability[TokensPerLane];
  float local_sum = 0.0f;
#pragma unroll
  for (uint j = 0; j < TokensPerLane; ++j) {
    probability[j] = (allowed >> j) & 1u ? fast::exp2(score[j] - next_max) : 0.0f;
    local_sum += probability[j];
  }
  local_sum += simd_shuffle_xor(local_sum, 1);
  if constexpr (LanesPerRow >= 4)
    local_sum += simd_shuffle_xor(local_sum, 2);
  if constexpr (LanesPerRow == 8)
    local_sum += simd_shuffle_xor(local_sum, 4);
  if (column == 0) {
    const float scale = next_max == -INFINITY || next_max == previous_max
                            ? 1.0f
                            : fast::exp2(previous_max - next_max);
    previous_scale[fused_row] = scale;
    row_sum[fused_row] = row_sum[fused_row] * scale + local_sum;
    row_max[fused_row] = next_max;
    if (scale != 1.0f)
      atomic_store_explicit(rescale, 1u, memory_order_relaxed);
  }
  float4 low_w(probability[0], probability[1], probability[2], probability[3]);
  float4 high_w(probability[4], probability[5], probability[6], probability[7]);
  if constexpr (Quantized) {
    threadgroup const float4 *vs4 = reinterpret_cast<threadgroup const float4 *>(value_scales + column);
    const float4 vlo = vs4[0], vhi = vs4[1];
    low_w = float4((allowed & 1u) ? probability[0] * vlo.x : 0.0f,
                   (allowed & 2u) ? probability[1] * vlo.y : 0.0f,
                   (allowed & 4u) ? probability[2] * vlo.z : 0.0f,
                   (allowed & 8u) ? probability[3] * vlo.w : 0.0f);
    high_w = float4((allowed & 16u) ? probability[4] * vhi.x : 0.0f,
                    (allowed & 32u) ? probability[5] * vhi.y : 0.0f,
                    (allowed & 64u) ? probability[6] * vhi.z : 0.0f,
                    (allowed & 128u) ? probability[7] * vhi.w : 0.0f);
  }
  threadgroup bfloat4 *probs4 =
      reinterpret_cast<threadgroup bfloat4 *>(probabilities + fused_row * Tokens + column);
  probs4[0] = bfloat4(low_w);
  probs4[1] = bfloat4(high_w);
}

// Fast unmasked softmax lane for interior tiles (all rows attend every token in
// the step and every token is strictly before first_position with no tree mask).
// Preserves exact sequential FP32 sum order of splash_sparse_softmax_lane (bit-identical).
template <uint Tokens, bool Quantized, typename Score = float, bool PerRowScale = false>
inline void splash_sparse_softmax_lane_interior(
    threadgroup const Score *scores, float score_scale, threadgroup const float *query_scales,
    threadgroup bfloat *probabilities,
    threadgroup float *row_max, threadgroup float *row_sum,
    threadgroup float *previous_scale, threadgroup atomic_uint *rescale,
    threadgroup const float *key_scales, threadgroup const float *value_scales,
    uint lane_index) {
  (void)query_scales;
  constexpr uint TokensPerLane = 8;
  constexpr uint LanesPerRow = Tokens / TokensPerLane;
  static_assert(LanesPerRow == 2 || LanesPerRow == 4 || LanesPerRow == 8,
                "a row's lanes shuffle as a pair, quad, or octet");
  const uint fused_row = lane_index / LanesPerRow;
  const uint column = lane_index % LanesPerRow * TokensPerLane;
  threadgroup const vec<Score, 4> *scores4 =
      reinterpret_cast<threadgroup const vec<Score, 4> *>(scores + fused_row * Tokens + column);
  float4 low = float4(scores4[0]), high = float4(scores4[1]);
  if constexpr (Quantized) {
    threadgroup const float4 *ks4 = reinterpret_cast<threadgroup const float4 *>(key_scales + column);
    low *= ks4[0];
    high *= ks4[1];
  }
  const float row_scale = PerRowScale ? query_scales[fused_row] : score_scale;
  const float log2_scale = row_scale * 1.4426950408889634f;
  low *= log2_scale;
  high *= log2_scale;
  float4 m = max(low, high);
  float local_max = max(max(m.x, m.y), max(m.z, m.w));
  local_max = max(local_max, simd_shuffle_xor(local_max, 1));
  if constexpr (LanesPerRow >= 4)
    local_max = max(local_max, simd_shuffle_xor(local_max, 2));
  if constexpr (LanesPerRow == 8)
    local_max = max(local_max, simd_shuffle_xor(local_max, 4));
  const float previous_max = row_max[fused_row];
  const float next_max = max(previous_max, local_max);
  float4 plo = fast::exp2(low - next_max);
  float4 phi = fast::exp2(high - next_max);
  float local_sum = 0.0f;
  local_sum += plo.x; local_sum += plo.y; local_sum += plo.z; local_sum += plo.w;
  local_sum += phi.x; local_sum += phi.y; local_sum += phi.z; local_sum += phi.w;
  local_sum += simd_shuffle_xor(local_sum, 1);
  if constexpr (LanesPerRow >= 4)
    local_sum += simd_shuffle_xor(local_sum, 2);
  if constexpr (LanesPerRow == 8)
    local_sum += simd_shuffle_xor(local_sum, 4);
  if (column == 0) {
    const float scale = next_max == -INFINITY || next_max == previous_max
                            ? 1.0f
                            : fast::exp2(previous_max - next_max);
    previous_scale[fused_row] = scale;
    row_sum[fused_row] = row_sum[fused_row] * scale + local_sum;
    row_max[fused_row] = next_max;
    if (scale != 1.0f)
      atomic_store_explicit(rescale, 1u, memory_order_relaxed);
  }
  if constexpr (Quantized) {
    threadgroup const float4 *vs4 = reinterpret_cast<threadgroup const float4 *>(value_scales + column);
    plo *= vs4[0];
    phi *= vs4[1];
  }
  threadgroup bfloat4 *probs4 =
      reinterpret_cast<threadgroup bfloat4 *>(probabilities + fused_row * Tokens + column);
  probs4[0] = bfloat4(plo);
  probs4[1] = bfloat4(phi);
}

// One tile over its split's run of its block list (`list`, `count` entries),
// or with a null list over its history's blocks, writing the split's partials
// and statistics as the page loop does. The tile's rows are at first_position
// on, a tree's (`tree`) each masked to its path's rows of its block and,
// through a list, to those of them its row mask holds (`attended`, a word
// per row of the tile, null without a list); queries are its fused rows
// [row][query head][dimension] of one KV head.
// A Located tile reads an entry's block where the list's `locations`
// (metal/abi/PagedAttention.h) name, a place in a page of location_pages,
// unless the location is SPLASH_ATTENTION_PAGED, and keeps each step block's
// place in its page in `places`, threadgroup memory for a step's blocks;
// another tile takes no locations or places. An entry past the tile's
// history counts as none, so no list makes the tile read past its page table.
// Five barriers a step order the step's entries, pages and places before the
// gather; the staged keys and scales before QK; the scores before the
// softmax, and QK's reads of the keys before the values replace them; the
// probabilities and values before PV; and PV's reads before the next step's
// entries and stage.
template <uint KVHeads, uint QueryHeadsPerKVHead, uint RowsPerTile, uint HeadDim,
          typename CacheElement, bool Located = false, bool Int8Queries = false>
inline void splash_sparse_attention_tile(
    device bfloat *tile_queries, device const SplashKvPage *page_table,
    SplashKvLayer kv, uint kv_head, uint first_position, uint active_rows,
    device const uint *list, uint count, device const uint *locations,
    device const SplashKvPage *location_pages, threadgroup uint *places, uint splits,
    uint split, device float *partials, device float *statistics, ulong slot,
    threadgroup SplashSparseScratch<CacheElement, RowsPerTile * QueryHeadsPerKVHead, HeadDim, Int8Queries> &scratch,
    SplashAttentionTree tree, device const uint *attended, uint thread_index) {
  constexpr ushort M = RowsPerTile * QueryHeadsPerKVHead;
  constexpr ushort N = SplashSparseStep<CacheElement, M, Int8Queries>::Tokens;
  constexpr uint Blocks = SplashSparseStep<CacheElement, M, Int8Queries>::Blocks;
  constexpr ushort D = HeadDim;
  constexpr bool Quantized = is_same<CacheElement, int8_t>::value;
  constexpr uint AllRows = (1u << RowsPerTile) - 1u;
  const uint active_mask = (1u << active_rows) - 1u;
  constexpr uint PageBlocks = SplashKvPageTokens / SplashSparseBlockTokens;
  constexpr bool DirectCapable = (Blocks == PageBlocks);
  static_assert(RowsPerTile <= SPLASH_ATTENTION_BLOCK_ROW_BITS, "an entry has a bit per row");
  static_assert(!Int8Queries || (Quantized && M == 64 && (N == 32 || N == 64)),
                "INT8 sparse queries require int8 KV with M=64, N=32 or 64");
  static_assert(!Int8Queries || sizeof(scratch.scores) >= sizeof(CacheElement) * N * D,
                "scores buffer must fit staged K/V");
  const uint per_split = splash_sparse_split_entries(count, splits);
  const uint begin = split * per_split;
  if (begin >= count)
    return;
  const uint end = min(count, begin + per_split);
  const uint history = splash_sparse_history_blocks(first_position, active_rows);

  using QueryElement = conditional_t<Int8Queries, int8_t, bfloat>;
  using Score = conditional_t<Int8Queries, int, float>;
  device QueryElement *queries;
  float score_scale = splash_attention_scale<HeadDim>();
  if constexpr (Int8Queries) {
    queries = reinterpret_cast<device int8_t *>(partials + slot * M * D);
    const float qscale = splash_attention_query_codes<M, HeadDim>(tile_queries, queries, thread_index);
    if ((thread_index & 3u) == 0u && (thread_index >> 2u) < M)
      scratch.query_scales[thread_index >> 2u] = score_scale * qscale;
  } else {
    queries = tile_queries;
  }
  if (thread_index < M) {
    scratch.row_max[thread_index] = -INFINITY;
    scratch.row_sum[thread_index] = 0.0f;
  }
  if constexpr (Int8Queries)
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

  threadgroup Score *score_tile = reinterpret_cast<threadgroup Score *>(scratch.scores);
  threadgroup CacheElement *stage_ptr =
      Int8Queries ? reinterpret_cast<threadgroup CacheElement *>(scratch.scores) : scratch.stage;
  auto qt = tensor(queries, dextents<int, 2>{D, M}, array<int, 2>{1, D});
  auto st = tensor(score_tile, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  auto pt = tensor(scratch.probabilities, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  // The stage holds the step's keys, then its values, both [token][dimension].
  tensor<threadgroup CacheElement, dextents<int, 2>, tensor_inline> kv_stage(
      stage_ptr, dextents<int, 2>{D, N}, array<int, 2>{1, D});
  auto q0 = qt.template slice<D, M>(0, 0);
  auto p0 = pt.template slice<N, M>(0, 0);
  auto stage0 = kv_stage.template slice<D, N>(0, 0);
  const SplashKvAddressing<KVHeads, HeadDim, CacheElement> addressing(kv, kv_head);
  constexpr auto qk_descriptor =
      matmul2d_descriptor(M, N, D, false, true, false,
                          matmul2d_descriptor::mode::multiply);
  constexpr auto pv_descriptor =
      matmul2d_descriptor(M, D, N, false, false, true,
                          matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_descriptor, execution_simdgroups<8>> qk;
  matmul2d<pv_descriptor, execution_simdgroups<8>> pv;
  auto running = pv.template get_destination_cooperative_tensor<
      decltype(p0), decltype(stage0), float>();
  const bool running_full =
      uint(running.get_capacity()) * (8u * 32u) == uint(M) * D;
#pragma unroll
  for (ushort index = 0; index < running.get_capacity(); ++index) {
    if (running_full || running.is_valid_element(index))
      running[index] = 0.0f;
  }

  for (uint step = begin; step < end; step += Blocks) {
    if (thread_index < 32u) {
      bool slot_ok = true;
      bool slot_interior = !tree.rows;
      SplashKvPage page_val = SplashKvPage(0);
      if (thread_index < Blocks) {
        const uint index = step + thread_index;
        uint entry = SplashSparseNoEntry;
        if (index < end)
          entry = list ? list[index] : index << SPLASH_ATTENTION_BLOCK_ROW_BITS | AllRows;
        if ((entry >> SPLASH_ATTENTION_BLOCK_ROW_BITS) >= history)
          entry = SplashSparseNoEntry;
        const uint block = entry >> SPLASH_ATTENTION_BLOCK_ROW_BITS;
        scratch.entries[thread_index] = entry;
        uint place = 0u;
        if constexpr (Located) {
          const uint location = entry == SplashSparseNoEntry ? SPLASH_ATTENTION_PAGED : locations[index];
          const bool paged = location == SPLASH_ATTENTION_PAGED;
          page_val = entry == SplashSparseNoEntry ? SplashKvPage(0)
                     : paged                      ? page_table[block / PageBlocks]
                                                  : location_pages[location >> SPLASH_ATTENTION_LOCATION_BLOCK_BITS];
          place = (paged ? block : location) % PageBlocks;
          places[thread_index] = place;
        } else {
          page_val = entry == SplashSparseNoEntry ? SplashKvPage(0) : page_table[block / PageBlocks];
          place = block % PageBlocks;
        }
        scratch.pages[thread_index] = page_val;
        slot_ok = (entry != SplashSparseNoEntry) && (place == thread_index);
        slot_interior = slot_interior &&
                        (entry != SplashSparseNoEntry) &&
                        ((entry & active_mask) == active_mask) &&
                        ((block + 1u) * SplashSparseBlockTokens <= first_position);
      }
      const bool all_interior = simd_all(slot_interior);
      if constexpr (DirectCapable) {
        const uint lo = uint(page_val), hi = uint(page_val >> 32u);
        const uint p0_lo = simd_broadcast(lo, 0u), p0_hi = simd_broadcast(hi, 0u);
        if (thread_index < Blocks)
          slot_ok = slot_ok && (lo == p0_lo) && (hi == p0_hi);
        const bool all_ok = simd_all(slot_ok);
        if (thread_index == 0u) {
          scratch.contiguous = all_ok ? 1u : 0u;
          scratch.interior = all_interior ? 1u : 0u;
        }
      } else {
        if (thread_index == 0u)
          scratch.interior = all_interior ? 1u : 0u;
      }
    }
    if (thread_index == 0)
      atomic_store_explicit(&scratch.rescale, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if constexpr (DirectCapable) {
      if (scratch.contiguous != 0u) {
        // All Blocks=8 slots form one contiguous 32-token KV page: consume
        // device K and V directly (for both BF16 and INT8 KV) with zero TGEM
        // gather copies and 1 fewer barrier.
        const SplashKvPageTensors<CacheElement> tensors = addressing.page(scratch.pages[0]);
        if constexpr (Quantized) {
          if (thread_index < N) {
            scratch.key_scales[thread_index] = tensors.key_scales[thread_index];
            scratch.value_scales[thread_index] = tensors.value_scales[thread_index];
          }
        }
        auto kt = tensor(tensors.keys, extents<int, D, N>(), array<int, 2>{1, D});
        auto step_scores = qk.template get_destination_cooperative_tensor<
            decltype(q0), decltype(kt), Score>();
        qk.run(q0, kt, step_scores);
        step_scores.store(st.template slice<N, M>(0, 0));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (scratch.interior != 0u) {
          for (uint lane = thread_index; lane < M * N / 8; lane += 256)
            splash_sparse_softmax_lane_interior<N, Quantized, Score, Int8Queries>(
                score_tile, score_scale, scratch.query_scales, scratch.probabilities, scratch.row_max, scratch.row_sum,
                scratch.previous_scale, &scratch.rescale, scratch.key_scales, scratch.value_scales, lane);
        } else {
          for (uint lane = thread_index; lane < M * N / 8; lane += 256)
            splash_sparse_softmax_lane<QueryHeadsPerKVHead, N, HeadDim, Quantized, Score, Int8Queries>(
                score_tile, score_scale, scratch.query_scales, scratch.probabilities, scratch.row_max, scratch.row_sum,
                scratch.previous_scale, &scratch.rescale, scratch.key_scales,
                scratch.value_scales, scratch.entries, first_position, active_rows, tree, attended, lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (atomic_load_explicit(&scratch.rescale, memory_order_relaxed)) {
#pragma unroll
          for (ushort index = 0; index < running.get_capacity(); ++index) {
            if (!running_full && !running.is_valid_element(index))
              continue;
            auto coordinates = running.get_multidimensional_index(index);
            running[index] *= scratch.previous_scale[coordinates[1]];
          }
        }
        auto vt = tensor(tensors.values, extents<int, D, N>(), array<int, 2>{1, D});
        pv.run(p0, vt, running);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        continue;
      }
    }

    splash_sparse_gather<KVHeads, HeadDim, CacheElement, N, Located, Quantized>(
        stage_ptr, scratch.entries, scratch.pages, places, addressing, false,
        scratch.key_scales, scratch.value_scales, thread_index);
    if constexpr (Quantized && !(Blocks == 16u && (SplashSparseBlockTokens * (HeadDim * sizeof(CacheElement) / 16)) % 16u == 0u) &&
                  !(Blocks == 8u && (SplashSparseBlockTokens * (HeadDim * sizeof(CacheElement) / 16)) % 32u == 0u)) {
      if (thread_index < N) {
        const uint slot_index = thread_index / SplashSparseBlockTokens;
        const uint entry = scratch.entries[slot_index];
        float key_scale = 0.0f, value_scale = 0.0f;
        if (entry != SplashSparseNoEntry) {
          const SplashKvPageTensors<CacheElement> tensors = addressing.page(scratch.pages[slot_index]);
          const uint page_token =
              splash_sparse_place<Located>(scratch.entries, places, slot_index) * SplashSparseBlockTokens +
              thread_index % SplashSparseBlockTokens;
          key_scale = tensors.key_scales[page_token];
          value_scale = tensors.value_scales[page_token];
        }
        scratch.key_scales[thread_index] = key_scale;
        scratch.value_scales[thread_index] = value_scale;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto step_scores = qk.template get_destination_cooperative_tensor<
        decltype(q0), decltype(stage0), Score>();
    qk.run(q0, stage0, step_scores);
    if constexpr (Int8Queries)
      threadgroup_barrier(mem_flags::mem_threadgroup);
    step_scores.store(st.template slice<N, M>(0, 0));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if constexpr (!Int8Queries) {
      // The values replace the keys in the stage while the softmax reads only
      // the scores and scales.
      splash_sparse_gather<KVHeads, HeadDim, CacheElement, N, Located, Quantized>(
          stage_ptr, scratch.entries, scratch.pages, places, addressing, true,
          scratch.key_scales, scratch.value_scales, thread_index);
    }
    if (scratch.interior != 0u) {
      for (uint lane = thread_index; lane < M * N / 8; lane += 256)
        splash_sparse_softmax_lane_interior<N, Quantized, Score, Int8Queries>(
            score_tile, score_scale, scratch.query_scales, scratch.probabilities, scratch.row_max, scratch.row_sum,
            scratch.previous_scale, &scratch.rescale, scratch.key_scales, scratch.value_scales, lane);
    } else {
      for (uint lane = thread_index; lane < M * N / 8; lane += 256)
        splash_sparse_softmax_lane<QueryHeadsPerKVHead, N, HeadDim, Quantized, Score, Int8Queries>(
            score_tile, score_scale, scratch.query_scales, scratch.probabilities, scratch.row_max, scratch.row_sum,
            scratch.previous_scale, &scratch.rescale, scratch.key_scales,
            scratch.value_scales, scratch.entries, first_position, active_rows, tree, attended, lane);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if constexpr (Int8Queries) {
      splash_sparse_gather<KVHeads, HeadDim, CacheElement, N, Located, Quantized>(
          stage_ptr, scratch.entries, scratch.pages, places, addressing, true,
          scratch.key_scales, scratch.value_scales, thread_index);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (atomic_load_explicit(&scratch.rescale, memory_order_relaxed)) {
#pragma unroll
      for (ushort index = 0; index < running.get_capacity(); ++index) {
        if (!running_full && !running.is_valid_element(index))
          continue;
        auto coordinates = running.get_multidimensional_index(index);
        running[index] *= scratch.previous_scale[coordinates[1]];
      }
    }
    pv.run(p0, stage0, running);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  auto target = tensor(partials + slot * M * D, dextents<int, 2>{D, M},
                       array<int, 2>{1, D});
  running.store(target.slice<D, M>(0, 0));
  if (thread_index < M) {
    // Convert log2-scaled row_max back to natural-log units for splash_attention_combine_splits.
    const float m_log2 = scratch.row_max[thread_index];
    statistics[(slot * M + thread_index) * 2] = (m_log2 == -INFINITY) ? -INFINITY : (m_log2 * 0.6931471805599453f);
    statistics[(slot * M + thread_index) * 2 + 1] = scratch.row_sum[thread_index];
  }
}
