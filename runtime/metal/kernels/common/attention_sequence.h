#pragma once

#include "metal/abi/PagedAttention.h"
#include "metal/kernels/common/kv_paging.h"
#include <metal_stdlib>

using namespace metal;

// A dispatch's sequences (SplashAttentionParams) are in tile order: the one
// that holds the dispatch's tile `tile` is the last whose first tile is at
// most it. Fast path for 1-tile-per-sequence decode (1 load); binary search
// (<= 9 steps up to 384 lanes) for multi-tile prefill/verify.
inline uint splash_attention_sequence_of_tile(constant SplashAttentionParams &params, uint tile) {
  const uint n = min(params.sequences, uint(SPLASH_MAXIMUM_BATCH_WIDTH));
  if (n <= 1) return 0;
  if (tile < n && params.sequence[tile].first_tile == tile &&
      (tile + 1 >= n || params.sequence[tile + 1].first_tile > tile))
    return tile;
  uint lo = 0, hi = n;
  while (lo + 1 < hi) {
    const uint mid = (lo + hi) >> 1;
    if (tile >= params.sequence[mid].first_tile) lo = mid;
    else hi = mid;
  }
  return lo;
}

// Whether a sequence's row bound, staging and pages, and the layer the
// dispatch's pages hold, are within the kernels' bounds, as the host checks
// them (ops::PagedAttention): the store's contract, and with its split count
// the page loop's.
inline bool splash_attention_rows_valid(constant SplashAttentionParams &params, constant SplashAttentionSequence &s) {
  return s.row_bound > 0 && s.row_bound <= SPLASH_PREFILL_TOKEN_BUDGET && s.chunk_stride >= s.row_bound &&
         s.chunk_stride <= SPLASH_PREFILL_TOKEN_BUDGET && s.chunk_stride % SPLASH_TARGET_KV_BLOCK_TOKENS == 0 &&
         ulong(s.committed_tokens) + s.row_bound <= ulong(SPLASH_MAXIMUM_PHYSICAL_KV_TOKENS) &&
         s.page_table_entries >= (s.committed_tokens + s.row_bound + SplashKvPageTokens - 1) / SplashKvPageTokens &&
         params.kv.extent_pages > 0;
}

// Dispatch sequence s's rows of the command (ops::AttentionRows): its first
// packed row and its rows, from its layout entry's row layout_row on. An
// entry past the sequence's row bound or the command's rows holds none.
struct SplashAttentionRows {
  uint first;
  uint rows;
};

inline SplashAttentionRows splash_attention_rows(device const SplashLaneRows *layout,
                                                 constant SplashAttentionParams &params, uint s) {
  const SplashLaneRows entry = layout[params.first_sequence + s];
  constant SplashAttentionSequence &sequence = params.sequence[s];
  const uint rows = entry.rows - min(entry.rows, sequence.layout_row);
  if (rows > sequence.row_bound || ulong(entry.first) + entry.rows > params.rows)
    return {0, 0};
  return {entry.first + sequence.layout_row, rows};
}

// Where a reduce writes row `row` of dispatch sequence s (counted from its
// rows' first, SplashAttentionRows): its packed row, the output row it
// writes, its packed row or, with last_rows (SplashAttentionParams), its
// sequence's place among the command's for the sequence's last row alone,
// and whether it writes: a row the sequence holds, and with last_rows its
// last.
struct SplashAttentionOutput {
  ulong packed;
  ulong output;
  bool writes;
};

inline SplashAttentionOutput splash_attention_output(constant SplashAttentionParams &params, uint s,
                                                     SplashAttentionRows rows, uint row) {
  const ulong packed = ulong(rows.first) + row;
  return {packed, params.last_rows ? ulong(params.first_sequence) + s : packed,
          row < rows.rows && (!params.last_rows || row + 1 == rows.rows)};
}
