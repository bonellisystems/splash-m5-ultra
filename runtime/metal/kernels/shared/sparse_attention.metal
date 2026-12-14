#include "metal/kernels/common/attention_gate.h"
#include "metal/kernels/common/lane_bindings.h"
#include "metal/kernels/common/sparse_attention_tile.h"

// Sparse attention (metal/abi/PagedAttention.h): the block lists a tile's rows'
// block masks make, and the split and reduce entries that attend through
// them, for the GQA groups of twelve and eight over two KV heads on a KV
// layout that keeps values token-major (Qwen3.8-Flash-Next's and
// Qwen4-35B-A3B's).

// Threadgroup per tile, group.x the tile and group.y the sequence
// (SplashAttentionBlockListParams), whose rows are its entry of the
// command's layout (`layout`): only the blocks of the tile's history are
// listed (the tail bit of a row whose token completes its block names the
// next block), and every thread takes a contiguous run of their words, so the
// entries keep block order. A list keeps to its stride whatever the masks
// hold; a tile of the sequence's bound past its rows, or of a layout entry
// past its bound or the command's rows, lists nothing.
constant constexpr uint kBlockListThreads = SPLASH_ATTENTION_BLOCK_LIST_THREADS;

// The bits of mask word `w` that name one of the first `blocks` blocks.
inline uint splash_history_word_bits(uint blocks, uint w) {
  const uint remaining = blocks - w * 32;
  return remaining >= 32 ? ~0u : (1u << remaining) - 1u;
}

kernel void attention_block_lists(device const uint *mask [[buffer(0)]],
                                  device uint *lists [[buffer(1)]],
                                  device uint *counts [[buffer(2)]],
                                  device const SplashLaneRows *layout [[buffer(3)]],
                                  constant SplashAttentionBlockListParams &p [[buffer(4)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup uint simd_counts[kBlockListThreads / 32];
  if (group.y >= min(p.sequences, uint(SPLASH_MAXIMUM_BATCH_WIDTH)))
    return;
  const SplashAttentionBlockListSequence s = p.sequence[group.y];
  const SplashLaneRows entry = layout[s.sequence];
  const uint sequence_rows =
      entry.rows <= s.row_bound && ulong(entry.first) + entry.rows <= p.rows ? entry.rows : 0;
  const uint tile = group.x, first_row = tile * p.tile_rows;
  if (first_row >= sequence_rows) {
    // A tile of its bound past its rows (a decode lane of fewer rows than
    // the step's lane cap) has an empty list, which the spilled K/V's
    // resolve reads with the others (model::KvBlockCache::addResolve).
    if (tid == 0 && first_row < s.row_bound)
      counts[s.list + tile] = 0;
    return;
  }
  const uint rows = min(p.tile_rows, sequence_rows - first_row);
  const uint blocks = splash_sparse_history_blocks(s.first_position + first_row, rows);
  const uint words = min((blocks + 31) / 32, p.mask_words);
  const uint per = (words + kBlockListThreads - 1) / kBlockListThreads;
  const uint w0 = min(tid * per, words), w1 = min(w0 + per, words);
  device const uint *bits = mask + (ulong(entry.first) + first_row) * p.mask_words;
  // A tile's rows, unrolled over an entry's row bits, so that each row's word
  // stays in a register; a short last tile's missing rows read as zero.
  constexpr uint RowBits = SPLASH_ATTENTION_BLOCK_ROW_BITS;
  uint attended = 0;
  for (uint w = w0; w < w1; ++w) {
    uint any = 0;
#pragma unroll
    for (uint r = 0; r < RowBits; ++r)
      any |= r < rows ? bits[ulong(r) * p.mask_words + w] : 0u;
    attended += popcount(any & splash_history_word_bits(blocks, w));
  }
  const uint inclusive = simd_prefix_inclusive_sum(attended);
  if (lane == 31)
    simd_counts[sg] = inclusive;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint before = inclusive - attended;
  for (uint g = 0; g < sg; ++g)
    before += simd_counts[g];
  device uint *list = lists + ulong(s.list + tile) * p.stride;
  for (uint w = w0; w < w1; ++w) {
    uint row_bits[RowBits];
    uint any = 0;
#pragma unroll
    for (uint r = 0; r < RowBits; ++r) {
      row_bits[r] = r < rows ? bits[ulong(r) * p.mask_words + w] : 0u;
      any |= row_bits[r];
    }
    any &= splash_history_word_bits(blocks, w);
    while (any) {
      const uint b = ctz(any);
      any &= any - 1;
      uint entry = (w * 32 + b) << SPLASH_ATTENTION_BLOCK_ROW_BITS;
#pragma unroll
      for (uint r = 0; r < RowBits; ++r)
        entry |= (row_bits[r] >> b & 1u) << r;
      if (before < p.stride)
        list[before] = entry;
      ++before;
    }
  }
  if (tid == kBlockListThreads - 1)
    counts[s.list + tile] = min(before, p.stride);
}

// The entries of list `index` of the bound lists, at most its stride, or
// without a stride (no lists bound) the blocks of the tile's history.
inline uint splash_sparse_list_count(device const uint *counts, uint stride, uint index,
                                     uint first_position, uint active_rows) {
  return stride ? min(counts[index], stride) : splash_sparse_history_blocks(first_position, active_rows);
}

// A tile's list, null without a stride, the locations of its entries where
// the split binds them (an array of the lists' shape: a list's locations sit
// where the list does), and its entries' count.
struct SplashSparseList {
  device const uint *entries;
  device const uint *locations;
  uint count;
};

inline SplashSparseList splash_sparse_list(device const uint *lists, device const uint *counts,
                                           uint stride, uint index, uint first_position,
                                           uint active_rows, device const uint *locations = nullptr) {
  const ulong offset = ulong(index) * stride;
  return {stride ? lists + offset : nullptr, locations ? locations + offset : nullptr,
          splash_sparse_list_count(counts, stride, index, first_position, active_rows)};
}

// Split: group.x is the KV head and split, KV head first (x = split * Heads
// + head), and group.y the dispatch's tile, whose sequence's tile t attends
// through list block_list + t; the reduce takes the KV head in group.x and
// the tile in group.z. A sparse sequence's list fills only the first of the
// dispatch's splits: an M5 Max spread this one-dimensional order better than
// a two-dimensional one (x the KV head, y the split), which ran up to 1.7x
// slower on most grids of more than 32 splits. The located split reads each
// entry's block where the list's locations name. Every split binds the
// step's tree rows after the page tables and the command's layout after
// them, as the dense split does, and after the lists' counts the row masks of
// a tree's rows that attend through them (ops::AttentionBlocks::rowMasks, a
// word per row of the command at the tree rows' places); the reduce binds the
// layout after its output.
#define SPARSE_SPLIT_BODY(Heads, Group, HeadDim, CacheElement, Located,       \
                          Int8Q, Locations, LocationPages, Places)             \
    constexpr uint Rows = SPLASH_ATTENTION_TILE_ROWS;                          \
    threadgroup SplashSparseScratch<CacheElement, Rows * Group, HeadDim, Int8Q> \
        scratch;                                                               \
    if (group.y >= params.tiles)                                               \
      return;                                                                  \
    const uint tile_gy = is_same<CacheElement, int8_t>::value                  \
                             ? group.y                                         \
                             : (params.tiles - 1u) - group.y;                  \
    const uint s = splash_attention_sequence_of_tile(params, tile_gy);         \
    constant SplashAttentionSequence &sequence = params.sequence[s];           \
    const SplashAttentionRows rows = splash_attention_rows(layout, params, s); \
    const uint kv_head = group.x % Heads, split = group.x / Heads;             \
    const uint tile_index = tile_gy - sequence.first_tile;                     \
    const SplashAttentionTile tile =                                           \
        splash_attention_tile<Heads, Group, HeadDim>(params, sequence, rows,   \
                                                     kv_head, tile_index);     \
    if (!tile.active || split >= tile.splits)                                  \
      return;                                                                  \
    const SplashSparseList list = splash_sparse_list(                          \
        lists, counts, sequence.block_stride, sequence.block_list + tile_index, \
        tile.first_position, tile.active_rows, Locations);                     \
    splash_sparse_attention_tile<Heads, Group, Rows, HeadDim, CacheElement,    \
                                 Located, Int8Q>(                              \
        queries + tile.offset,                                                 \
        splash_lane_ptr<const SplashKvPage>(lane_ptrs, 0, s),                  \
        params.kv, kv_head, tile.first_position, tile.active_rows,             \
        list.entries, list.count, list.locations, LocationPages, Places,       \
        tile.splits, split, partials, statistics, tile.first_slot + split,     \
        scratch, splash_attention_tree(params, sequence, rows, tree,           \
                                       tile.first_position),                   \
        params.trees && list.entries                                           \
            ? row_masks + rows.first +                                         \
                  (tile.first_position - sequence.committed_tokens)            \
            : nullptr,                                                         \
        thread_index);

#define SPARSE_SPLIT_Q(Name, Heads, Group, HeadDim, CacheElement, Int8Q)       \
  kernel void Name(                                                            \
      device bfloat *queries [[buffer(0)]],                                    \
      device float *partials [[buffer(1)]],                                    \
      device float *statistics [[buffer(2)]],                                  \
      device const SplashTreeRow *tree [[buffer(3)]],                          \
      device const SplashLaneRows *layout [[buffer(4)]],                       \
      device const uint *lists [[buffer(5)]],                                  \
      device const uint *counts [[buffer(6)]],                                 \
      device const uint *row_masks [[buffer(7)]],                              \
      constant SplashAttentionParams &params [[buffer(8)]],                    \
      constant ulong *lane_ptrs [[buffer(9)]],                                 \
      uint3 group [[threadgroup_position_in_grid]],                            \
      uint thread_index [[thread_index_in_threadgroup]]) {                     \
    SPARSE_SPLIT_BODY(Heads, Group, HeadDim, CacheElement, false, Int8Q,       \
                      nullptr, nullptr, nullptr)                               \
  }
#define SPARSE_SPLIT(Name, Heads, Group, HeadDim, CacheElement)                \
  SPARSE_SPLIT_Q(Name, Heads, Group, HeadDim, CacheElement, false)

// The located split binds the lists' locations and their pages after the
// row masks. The places of a step's blocks take threadgroup memory of their
// own.
#define SPARSE_LOCATED_SPLIT(Name, Heads, Group, HeadDim, CacheElement)        \
  kernel void Name(                                                            \
      device bfloat *queries [[buffer(0)]],                                    \
      device float *partials [[buffer(1)]],                                    \
      device float *statistics [[buffer(2)]],                                  \
      device const SplashTreeRow *tree [[buffer(3)]],                          \
      device const SplashLaneRows *layout [[buffer(4)]],                       \
      device const uint *lists [[buffer(5)]],                                  \
      device const uint *counts [[buffer(6)]],                                 \
      device const uint *row_masks [[buffer(7)]],                              \
      device const uint *locations [[buffer(8)]],                              \
      device const SplashKvPage *location_pages [[buffer(9)]],                 \
      constant SplashAttentionParams &params [[buffer(10)]],                   \
      constant ulong *lane_ptrs [[buffer(11)]],                                \
      uint3 group [[threadgroup_position_in_grid]],                            \
      uint thread_index [[thread_index_in_threadgroup]]) {                     \
    if (group.z != 0u) return;                                                 \
    threadgroup uint places[SplashSparseStep<CacheElement, SPLASH_ATTENTION_TILE_ROWS * Group>::Blocks];           \
    SPARSE_SPLIT_BODY(Heads, Group, HeadDim, CacheElement, true, false,        \
                      locations, location_pages, places)                       \
  }
SPARSE_SPLIT(attention_q8_sparse_kv2_g12_vt, 2, 12, 256, int8_t)
SPARSE_SPLIT(attention_bf16_sparse_kv2_g12_vt, 2, 12, 256, bfloat)
SPARSE_LOCATED_SPLIT(attention_q8_sparse_located_kv2_g12_vt, 2, 12, 256, int8_t)
SPARSE_LOCATED_SPLIT(attention_bf16_sparse_located_kv2_g12_vt, 2, 12, 256, bfloat)
// Qwen4-35B-A3B's group of eight over the same two KV heads (_kv2_g8_vt).
// Non-aliased 4-row (M=32, N=64, 8-SG) INT8-query sparse attention split for Qwen4-35B-A3B (G=8, D=256).
// Splits each 8-row tile into 2 4-row halves (group.z in {0, 1}), filtering the union block list on the fly
// via 32-lane simd_ballot: cuts union list bloat ~35-45% at 64K-1M, halves `running` registers (32 vs 64 ->
// zero spill), eliminates stage/scores aliasing (29.2 KiB TGEM), cuts barriers from 7 to 5/step, and overlaps
// V-gather 100% with single-pass vectorized softmax!
struct SplashSparseQ8Q32Scratch {
  uint entries[16];
  SplashKvPage pages[16];
  alignas(16) int8_t stage[64 * 256];
  alignas(16) int scores[32 * 64];
  alignas(16) bfloat probabilities[32 * 64];
  alignas(16) float key_scales[64];
  alignas(16) float value_scales[64];
  float row_max[32];
  float row_sum[32];
  float previous_scale[32];
  float query_scales[32];
  atomic_uint rescale;
  uint interior;
  uint step_count;
};

template <bool Fused>
inline void attention_q8q_sparse_m32_impl(
    device bfloat *queries,
    device float *partials,
    device float *statistics,
    device const SplashTreeRow *tree,
    device const SplashLaneRows *layout,
    device const uint *lists,
    device const uint *counts,
    device const uint *row_masks,
    device const bfloat *packed_qkv,
    device bfloat *hidden,
    constant SplashAttentionParams &params,
    constant ulong *lane_ptrs,
    threadgroup SplashSparseQ8Q32Scratch &scratch,
    uint3 group,
    uint thread_index) {
  constexpr uint Heads = 2u;
  constexpr uint Group = 8u;
  constexpr uint QHeads = Heads * Group;            // 16
  constexpr uint Rows = SPLASH_ATTENTION_TILE_ROWS; // 8
  constexpr uint SubRows = 4u;
  constexpr ushort M = SubRows * Group;             // 32
  constexpr ushort N = 64u;
  constexpr uint Blocks = 16u;
  constexpr ushort D = 256u;
  constexpr uint AllRows = (1u << Rows) - 1u;
  constexpr uint PageBlocks = SplashKvPageTokens / SplashSparseBlockTokens;
  constexpr uint Width = QHeads * D;
  constexpr uint PackedStride = QHeads * 2u * D + 2u * Heads * D;
  (void)packed_qkv;
  (void)hidden;

  if (group.y >= params.tiles) return;
  const uint part = group.z;
  if (part >= 2u) return;

  const uint tile_gy = group.y;
  const uint s = splash_attention_sequence_of_tile(params, tile_gy);
  constant SplashAttentionSequence &sequence = params.sequence[s];
  const SplashAttentionRows rows = splash_attention_rows(layout, params, s);
  const uint kv_head = group.x % Heads, split = group.x / Heads;
  const uint tile_index = tile_gy - sequence.first_tile;
  const SplashAttentionTile tile =
      splash_attention_tile<Heads, Group, D>(params, sequence, rows, kv_head, tile_index);
  if (!tile.active || split >= tile.splits) return;
  const uint row_off = part * SubRows;
  if (row_off >= tile.active_rows) return;

  const uint sub_active = min(SubRows, tile.active_rows - row_off);
  const uint sub_first_pos = tile.first_position + row_off;
  const uint sub_active_mask = (1u << sub_active) - 1u;
  const uint part_mask = 0x0Fu << row_off;

  const SplashSparseList list = splash_sparse_list(
      lists, counts, sequence.block_stride, sequence.block_list + tile_index,
      tile.first_position, tile.active_rows, nullptr);
  const uint per_split = splash_sparse_split_entries(list.count, tile.splits);
  const uint begin = split * per_split;
  if constexpr (!Fused) {
    if (begin >= list.count) return;
  }
  const uint end = min(list.count, begin + per_split);
  const uint history = splash_sparse_history_blocks(sub_first_pos, sub_active);

  const ulong slot = tile.first_slot + split;
  device bfloat *part_tile_queries = queries + tile.offset + ulong(part) * M * D;
  device float *part_partials = partials + (slot * (Rows * Group) + ulong(part) * M) * D;
  device float *part_stats = statistics + (slot * (Rows * Group) + ulong(part) * M) * 2u;
  device const SplashKvPage *page_table = splash_lane_ptr<const SplashKvPage>(lane_ptrs, 0, s);

  SplashAttentionTree sub_tree = splash_attention_tree(params, sequence, rows, tree, tile.first_position);
  if (sub_tree.rows) sub_tree.rows += row_off;
  device const uint *sub_attended =
      params.trees && list.entries
          ? row_masks + rows.first + (tile.first_position - sequence.committed_tokens) + row_off
          : nullptr;

  // Quantize this 4-row half's queries (32 x 256 = 8 KiB int8) into its own disjoint partials slice.
  device int8_t *q_codes = reinterpret_cast<device int8_t *>(part_partials);
  const float score_scale = splash_attention_scale<D>();
  const float qscale = splash_attention_query_codes<M, D>(part_tile_queries, q_codes, thread_index);
  if ((thread_index & 3u) == 0u && (thread_index >> 2u) < M)
    scratch.query_scales[thread_index >> 2u] = score_scale * qscale;
  if (thread_index < M) {
    scratch.row_max[thread_index] = -INFINITY;
    scratch.row_sum[thread_index] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

  auto qt = tensor(q_codes, dextents<int, 2>{D, M}, array<int, 2>{1, D});
  auto st = tensor(scratch.scores, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  auto pt = tensor(scratch.probabilities, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline> kv_stage(
      scratch.stage, dextents<int, 2>{D, N}, array<int, 2>{1, D});
  auto q0 = qt.template slice<D, M>(0, 0);
  auto p0 = pt.template slice<N, M>(0, 0);
  auto stage0 = kv_stage.template slice<D, N>(0, 0);
  const SplashKvAddressing<Heads, D, int8_t> addressing(params.kv, kv_head);

  constexpr auto qk_descriptor =
      matmul2d_descriptor(M, N, D, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto pv_descriptor =
      matmul2d_descriptor(M, D, N, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_descriptor, execution_simdgroups<8>> qk;
  matmul2d<pv_descriptor, execution_simdgroups<8>> pv;
  auto running = pv.template get_destination_cooperative_tensor<decltype(p0), decltype(stage0), float>();
  const bool running_full = uint(running.get_capacity()) * (8u * 32u) == uint(M) * D;
#pragma unroll
  for (ushort index = 0; index < running.get_capacity(); ++index) {
    if (running_full || running.is_valid_element(index)) running[index] = 0.0f;
  }

  uint cursor = begin;
  while (true) {
    if (thread_index < 32u) {
      uint filled = 0u;
      bool all_int = !sub_tree.rows;
      while (filled < Blocks && cursor < end) {
        const uint idx = cursor + thread_index;
        uint raw = SplashSparseNoEntry;
        bool match = false;
        if (idx < end) {
          raw = list.entries ? list.entries[idx] : ((idx << SPLASH_ATTENTION_BLOCK_ROW_BITS) | AllRows);
          if ((raw >> SPLASH_ATTENTION_BLOCK_ROW_BITS) < history && (raw & part_mask) != 0u) match = true;
        }
        const uint ballot = uint(static_cast<simd_vote::vote_t>(simd_ballot(match)));
        const uint total_m = popcount(ballot);
        const uint need = Blocks - filled;
        if (total_m <= need) {
          if (match) {
            const uint dst = filled + popcount(ballot & ((1u << thread_index) - 1u));
            const uint block = raw >> SPLASH_ATTENTION_BLOCK_ROW_BITS;
            const uint sub_rows = (raw >> row_off) & 0x0Fu;
            scratch.entries[dst] = (block << SPLASH_ATTENTION_BLOCK_ROW_BITS) | sub_rows;
            scratch.pages[dst] = page_table[block / PageBlocks];
            if ((sub_rows & sub_active_mask) != sub_active_mask ||
                (block + 1u) * SplashSparseBlockTokens > sub_first_pos)
              all_int = false;
          }
          filled += total_m;
          cursor = min(cursor + 32u, end);
        } else {
          const uint rank = popcount(ballot & ((1u << thread_index) - 1u));
          if (match && rank < need) {
            const uint dst = filled + rank;
            const uint block = raw >> SPLASH_ATTENTION_BLOCK_ROW_BITS;
            const uint sub_rows = (raw >> row_off) & 0x0Fu;
            scratch.entries[dst] = (block << SPLASH_ATTENTION_BLOCK_ROW_BITS) | sub_rows;
            scratch.pages[dst] = page_table[block / PageBlocks];
            if ((sub_rows & sub_active_mask) != sub_active_mask ||
                (block + 1u) * SplashSparseBlockTokens > sub_first_pos)
              all_int = false;
          }
          const uint last_lane = simd_max((match && rank == need - 1u) ? thread_index : 0u);
          cursor += last_lane + 1u;
          filled = Blocks;
        }
      }
      if (thread_index >= filled && thread_index < Blocks) {
        scratch.entries[thread_index] = SplashSparseNoEntry;
        scratch.pages[thread_index] = SplashKvPage(0);
        all_int = false;
      }
      const bool interior_all = simd_all(all_int) && (filled == Blocks);
      if (thread_index == 0u) {
        scratch.interior = interior_all ? 1u : 0u;
        scratch.step_count = filled;
        atomic_store_explicit(&scratch.rescale, 0u, memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (scratch.step_count == 0u) break;

    splash_sparse_gather<Heads, D, int8_t, N, false, true>(
        scratch.stage, scratch.entries, scratch.pages, nullptr, addressing, false,
        scratch.key_scales, scratch.value_scales, thread_index);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto step_scores = qk.template get_destination_cooperative_tensor<decltype(q0), decltype(stage0), int>();
    qk.run(q0, stage0, step_scores);
    step_scores.store(st.template slice<N, M>(0, 0));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Non-aliased stage/scores: V-gather overlaps 100% with single-lane-per-thread softmax!
    splash_sparse_gather<Heads, D, int8_t, N, false, true>(
        scratch.stage, scratch.entries, scratch.pages, nullptr, addressing, true,
        scratch.key_scales, scratch.value_scales, thread_index);
    if (scratch.interior != 0u) {
      splash_sparse_softmax_lane_interior<N, true, int, true>(
          scratch.scores, score_scale, scratch.query_scales, scratch.probabilities, scratch.row_max, scratch.row_sum,
          scratch.previous_scale, &scratch.rescale, scratch.key_scales, scratch.value_scales, thread_index);
    } else {
      splash_sparse_softmax_lane<Group, N, D, true, int, true>(
          scratch.scores, score_scale, scratch.query_scales, scratch.probabilities, scratch.row_max, scratch.row_sum,
          scratch.previous_scale, &scratch.rescale, scratch.key_scales, scratch.value_scales,
          scratch.entries, sub_first_pos, sub_active, sub_tree, sub_attended, thread_index);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (atomic_load_explicit(&scratch.rescale, memory_order_relaxed)) {
#pragma unroll
      for (ushort index = 0; index < running.get_capacity(); ++index) {
        if (!running_full && !running.is_valid_element(index)) continue;
        auto coordinates = running.get_multidimensional_index(index);
        running[index] *= scratch.previous_scale[coordinates[1]];
      }
    }
    pv.run(p0, stage0, running);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if constexpr (Fused) {
    // Fused single-split epilogue: normalize + sigmoid gate directly into hidden (0 partials DRAM write, 0 reduce!).
    threadgroup bfloat *out_bf = reinterpret_cast<threadgroup bfloat *>(scratch.stage);
#pragma unroll
    for (ushort index = 0; index < running.get_capacity(); ++index) {
      if (!running_full && !running.is_valid_element(index)) continue;
      const auto c = running.get_multidimensional_index(index);
      const uint lr = uint(c[1]), dim = uint(c[0]);
      const float denom = scratch.row_sum[lr];
      out_bf[lr * D + dim] = bfloat(denom > 0.0f ? running[index] / denom : 0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint base_row = tile.first_position - sequence.committed_tokens + row_off;
    for (uint r = 0u; r < sub_active; ++r) {
      const SplashAttentionOutput place = splash_attention_output(params, s, rows, base_row + r);
      if (!place.writes) continue;
      const ulong p_row = place.packed * PackedStride;
      const ulong h_row = place.output * Width;
#pragma unroll
      for (uint h = 0u; h < Group; ++h) {
        const uint qh = kv_head * Group + h;
        const float gate = float(packed_qkv[p_row + qh * 2u * D + D + thread_index]);
        const bfloat val = out_bf[(r * Group + h) * D + thread_index];
        hidden[h_row + qh * D + thread_index] = bfloat(float(val) * splash_sigmoid(gate));
      }
    }
  } else {
    auto target = tensor(part_partials, dextents<int, 2>{D, M}, array<int, 2>{1, D});
    running.store(target.slice<D, M>(0, 0));
    if (thread_index < M) {
      const float m_log2 = scratch.row_max[thread_index];
      part_stats[thread_index * 2u] = (m_log2 == -INFINITY) ? -INFINITY : (m_log2 * 0.6931471805599453f);
      part_stats[thread_index * 2u + 1u] = scratch.row_sum[thread_index];
    }
  }
}

kernel void attention_q8q_sparse_m32_kv2_g8_vt(
    device bfloat *queries [[buffer(0)]],
    device float *partials [[buffer(1)]],
    device float *statistics [[buffer(2)]],
    device const SplashTreeRow *tree [[buffer(3)]],
    device const SplashLaneRows *layout [[buffer(4)]],
    device const uint *lists [[buffer(5)]],
    device const uint *counts [[buffer(6)]],
    device const uint *row_masks [[buffer(7)]],
    constant SplashAttentionParams &params [[buffer(8)]],
    constant ulong *lane_ptrs [[buffer(9)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]]) {
  threadgroup SplashSparseQ8Q32Scratch scratch;
  attention_q8q_sparse_m32_impl<false>(queries, partials, statistics, tree, layout, lists, counts, row_masks,
                                       nullptr, nullptr, params, lane_ptrs, scratch, group, thread_index);
}

kernel void attention_q8q_sparse_m32_fused_kv2_g8_vt(
    device bfloat *queries [[buffer(0)]],
    device float *partials [[buffer(1)]],
    device float *statistics [[buffer(2)]],
    device const SplashTreeRow *tree [[buffer(3)]],
    device const SplashLaneRows *layout [[buffer(4)]],
    device const uint *lists [[buffer(5)]],
    device const uint *counts [[buffer(6)]],
    device const uint *row_masks [[buffer(7)]],
    device const bfloat *packed_qkv [[buffer(8)]],
    device bfloat *hidden [[buffer(9)]],
    constant SplashAttentionParams &params [[buffer(10)]],
    constant ulong *lane_ptrs [[buffer(11)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]]) {
  threadgroup SplashSparseQ8Q32Scratch scratch;
  attention_q8q_sparse_m32_impl<true>(queries, partials, statistics, tree, layout, lists, counts, row_masks,
                                      packed_qkv, hidden, params, lane_ptrs, scratch, group, thread_index);
}

// Single-split zero-spill 4-row (M=32, N=32, 8-SG) BF16-query INT8-KV sparse attention for high-batch decode (B>=80,
// laneCap<=4): DirectCapable zero-copy 32-token page reads, 2x less QK/PV compute than M=64, single-pass 16 KiB union
// out_bf epilogue (0 running register spill, 0 partials DRAM write, 0 reduce dispatch!).
struct SplashSparseQ8M32Scratch {
  uint entries[8];
  SplashKvPage pages[8];
  union {
    struct {
      alignas(16) int8_t stage[32 * 256];       // 8 KiB
      alignas(16) float scores[32 * 32];        // 4 KiB
      alignas(16) bfloat probabilities[32 * 32];// 2 KiB
    } loop;
    alignas(16) bfloat out_bf[32 * 256];        // 16 KiB (used only after loop finishes)
  } mem;
  alignas(16) float key_scales[32];
  alignas(16) float value_scales[32];
  float row_max[32];
  float row_sum[32];
  float previous_scale[32];
  atomic_uint rescale;
  uint contiguous;
  uint interior;
};

kernel void attention_q8_sparse_m32_fused_kv2_g8_vt(
    device bfloat *queries [[buffer(0)]],
    device float *partials [[buffer(1)]],
    device float *statistics [[buffer(2)]],
    device const SplashTreeRow *tree [[buffer(3)]],
    device const SplashLaneRows *layout [[buffer(4)]],
    device const uint *lists [[buffer(5)]],
    device const uint *counts [[buffer(6)]],
    device const uint *row_masks [[buffer(7)]],
    device const bfloat *packed_qkv [[buffer(8)]],
    device bfloat *hidden [[buffer(9)]],
    constant SplashAttentionParams &params [[buffer(10)]],
    constant ulong *lane_ptrs [[buffer(11)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]]) {
  (void)partials;
  (void)statistics;
  constexpr uint Heads = 2u;
  constexpr uint Group = 8u;
  constexpr uint QHeads = Heads * Group;
  constexpr uint Rows = 4u;
  constexpr ushort M = Rows * Group; // 32
  constexpr ushort N = 32u;
  constexpr uint Blocks = 8u;
  constexpr ushort D = 256u;
  constexpr uint AllRows = (1u << Rows) - 1u;
  constexpr uint PageBlocks = SplashKvPageTokens / SplashSparseBlockTokens;
  constexpr uint Width = QHeads * D;
  constexpr uint PackedStride = QHeads * 2u * D + 2u * Heads * D;

  threadgroup SplashSparseQ8M32Scratch scratch;
  if (group.y >= params.tiles) return;
  const uint tile_gy = group.y;
  const uint s = splash_attention_sequence_of_tile(params, tile_gy);
  constant SplashAttentionSequence &sequence = params.sequence[s];
  const SplashAttentionRows rows = splash_attention_rows(layout, params, s);
  const uint kv_head = group.x % Heads, split = group.x / Heads;
  const uint tile_index = tile_gy - sequence.first_tile;
  const SplashAttentionTile tile =
      splash_attention_tile<Heads, Group, D>(params, sequence, rows, kv_head, tile_index);
  if (!tile.active || split >= tile.splits) return;
  const uint active_rows = min(Rows, tile.active_rows);
  const uint active_mask = (1u << active_rows) - 1u;

  const SplashSparseList list = splash_sparse_list(
      lists, counts, sequence.block_stride, sequence.block_list + tile_index,
      tile.first_position, tile.active_rows, nullptr);
  const uint history = splash_sparse_history_blocks(tile.first_position, active_rows);
  const float score_scale = splash_attention_scale<D>();

  if (thread_index < M) {
    scratch.row_max[thread_index] = -INFINITY;
    scratch.row_sum[thread_index] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device const SplashKvPage *page_table = splash_lane_ptr<const SplashKvPage>(lane_ptrs, 0, s);
  SplashAttentionTree sub_tree = splash_attention_tree(params, sequence, rows, tree, tile.first_position);
  device const uint *sub_attended =
      params.trees && list.entries
          ? row_masks + rows.first + (tile.first_position - sequence.committed_tokens)
          : nullptr;

  auto qt = tensor(queries + tile.offset, dextents<int, 2>{D, M}, array<int, 2>{1, D});
  auto st = tensor(scratch.mem.loop.scores, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  auto pt = tensor(scratch.mem.loop.probabilities, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline> kv_stage(
      scratch.mem.loop.stage, dextents<int, 2>{D, N}, array<int, 2>{1, D});
  auto q0 = qt.template slice<D, M>(0, 0);
  auto p0 = pt.template slice<N, M>(0, 0);
  auto stage0 = kv_stage.template slice<D, N>(0, 0);
  const SplashKvAddressing<Heads, D, int8_t> addressing(params.kv, kv_head);

  constexpr auto qk_descriptor =
      matmul2d_descriptor(M, N, D, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto pv_descriptor =
      matmul2d_descriptor(M, D, N, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_descriptor, execution_simdgroups<8>> qk;
  matmul2d<pv_descriptor, execution_simdgroups<8>> pv;
  auto running = pv.template get_destination_cooperative_tensor<decltype(p0), decltype(stage0), float>();
  const bool running_full = uint(running.get_capacity()) * (8u * 32u) == uint(M) * D;
#pragma unroll
  for (ushort index = 0; index < running.get_capacity(); ++index) {
    if (running_full || running.is_valid_element(index)) running[index] = 0.0f;
  }

  for (uint step = 0u; step < list.count; step += Blocks) {
    if (thread_index < 32u) {
      bool slot_ok = true;
      bool slot_interior = !sub_tree.rows;
      SplashKvPage page_val = SplashKvPage(0);
      if (thread_index < Blocks) {
        const uint index = step + thread_index;
        uint entry = SplashSparseNoEntry;
        if (index < list.count)
          entry = list.entries ? list.entries[index] : ((index << SPLASH_ATTENTION_BLOCK_ROW_BITS) | AllRows);
        if ((entry >> SPLASH_ATTENTION_BLOCK_ROW_BITS) >= history) entry = SplashSparseNoEntry;
        const uint block = entry >> SPLASH_ATTENTION_BLOCK_ROW_BITS;
        scratch.entries[thread_index] = entry;
        page_val = entry == SplashSparseNoEntry ? SplashKvPage(0) : page_table[block / PageBlocks];
        const uint place = block % PageBlocks;
        scratch.pages[thread_index] = page_val;
        slot_ok = (entry != SplashSparseNoEntry) && (place == thread_index);
        slot_interior = slot_interior && (entry != SplashSparseNoEntry) &&
                        ((entry & active_mask) == active_mask) &&
                        ((block + 1u) * SplashSparseBlockTokens <= tile.first_position);
      }
      const bool all_interior = simd_all(slot_interior);
      const uint lo = uint(page_val), hi = uint(page_val >> 32u);
      const uint p0_lo = simd_broadcast(lo, 0u), p0_hi = simd_broadcast(hi, 0u);
      if (thread_index < Blocks) slot_ok = slot_ok && (lo == p0_lo) && (hi == p0_hi);
      const bool all_ok = simd_all(slot_ok);
      if (thread_index == 0u) {
        scratch.contiguous = all_ok ? 1u : 0u;
        scratch.interior = all_interior ? 1u : 0u;
      }
    }
    if (thread_index == 0u) atomic_store_explicit(&scratch.rescale, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (scratch.contiguous != 0u) {
      const SplashKvPageTensors<int8_t> tensors = addressing.page(scratch.pages[0]);
      if (thread_index < N) {
        scratch.key_scales[thread_index] = tensors.key_scales[thread_index];
        scratch.value_scales[thread_index] = tensors.value_scales[thread_index];
      }
      auto kt = tensor(tensors.keys, extents<int, D, N>(), array<int, 2>{1, D});
      auto step_scores = qk.template get_destination_cooperative_tensor<decltype(q0), decltype(kt), float>();
      qk.run(q0, kt, step_scores);
      step_scores.store(st.template slice<N, M>(0, 0));
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (thread_index < M * N / 8u) {
        if (scratch.interior != 0u) {
          splash_sparse_softmax_lane_interior<N, true, float, false>(
              scratch.mem.loop.scores, score_scale, nullptr, scratch.mem.loop.probabilities, scratch.row_max,
              scratch.row_sum, scratch.previous_scale, &scratch.rescale, scratch.key_scales, scratch.value_scales,
              thread_index);
        } else {
          splash_sparse_softmax_lane<Group, N, D, true, float, false>(
              scratch.mem.loop.scores, score_scale, nullptr, scratch.mem.loop.probabilities, scratch.row_max,
              scratch.row_sum, scratch.previous_scale, &scratch.rescale, scratch.key_scales, scratch.value_scales,
              scratch.entries, tile.first_position, active_rows, sub_tree, sub_attended, thread_index);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (atomic_load_explicit(&scratch.rescale, memory_order_relaxed)) {
#pragma unroll
        for (ushort index = 0; index < running.get_capacity(); ++index) {
          if (!running_full && !running.is_valid_element(index)) continue;
          auto c = running.get_multidimensional_index(index);
          running[index] *= scratch.previous_scale[c[1]];
        }
      }
      auto vt = tensor(tensors.values, extents<int, D, N>(), array<int, 2>{1, D});
      pv.run(p0, vt, running);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      continue;
    }

    splash_sparse_gather<Heads, D, int8_t, N, false, true>(
        scratch.mem.loop.stage, scratch.entries, scratch.pages, nullptr, addressing, false,
        scratch.key_scales, scratch.value_scales, thread_index);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto step_scores = qk.template get_destination_cooperative_tensor<decltype(q0), decltype(stage0), float>();
    qk.run(q0, stage0, step_scores);
    step_scores.store(st.template slice<N, M>(0, 0));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    splash_sparse_gather<Heads, D, int8_t, N, false, true>(
        scratch.mem.loop.stage, scratch.entries, scratch.pages, nullptr, addressing, true,
        scratch.key_scales, scratch.value_scales, thread_index);
    if (thread_index < M * N / 8u) {
      if (scratch.interior != 0u) {
        splash_sparse_softmax_lane_interior<N, true, float, false>(
            scratch.mem.loop.scores, score_scale, nullptr, scratch.mem.loop.probabilities, scratch.row_max,
            scratch.row_sum, scratch.previous_scale, &scratch.rescale, scratch.key_scales, scratch.value_scales,
            thread_index);
      } else {
        splash_sparse_softmax_lane<Group, N, D, true, float, false>(
            scratch.mem.loop.scores, score_scale, nullptr, scratch.mem.loop.probabilities, scratch.row_max,
            scratch.row_sum, scratch.previous_scale, &scratch.rescale, scratch.key_scales, scratch.value_scales,
            scratch.entries, tile.first_position, active_rows, sub_tree, sub_attended, thread_index);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (atomic_load_explicit(&scratch.rescale, memory_order_relaxed)) {
#pragma unroll
      for (ushort index = 0; index < running.get_capacity(); ++index) {
        if (!running_full && !running.is_valid_element(index)) continue;
        auto c = running.get_multidimensional_index(index);
        running[index] *= scratch.previous_scale[c[1]];
      }
    }
    pv.run(p0, stage0, running);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Single-pass zero-spill fused epilogue directly into hidden (all 32 rows fit in union out_bf[32*256]).
#pragma unroll
  for (ushort index = 0; index < running.get_capacity(); ++index) {
    if (!running_full && !running.is_valid_element(index)) continue;
    const auto c = running.get_multidimensional_index(index);
    const uint lr = uint(c[1]), dim = uint(c[0]);
    const float denom = scratch.row_sum[lr];
    scratch.mem.out_bf[lr * D + dim] = bfloat(denom > 0.0f ? running[index] / denom : 0.0f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint base_row = tile.first_position - sequence.committed_tokens;
  for (uint r = 0u; r < active_rows; ++r) {
    const SplashAttentionOutput place = splash_attention_output(params, s, rows, base_row + r);
    if (!place.writes) continue;
    const ulong p_row = place.packed * PackedStride;
    const ulong h_row = place.output * Width;
#pragma unroll
    for (uint h = 0u; h < Group; ++h) {
      const uint qh = kv_head * Group + h;
      const float gate = float(packed_qkv[p_row + qh * 2u * D + D + thread_index]);
      const bfloat val = scratch.mem.out_bf[(r * Group + h) * D + thread_index];
      hidden[h_row + qh * D + thread_index] = bfloat(float(val) * splash_sigmoid(gate));
    }
  }
}

SPARSE_SPLIT(attention_q8_sparse_kv2_g8_vt, 2, 8, 256, int8_t)
SPARSE_SPLIT_Q(attention_q8q_sparse_kv2_g8_vt, 2, 8, 256, int8_t, true)
SPARSE_SPLIT(attention_bf16_sparse_kv2_g8_vt, 2, 8, 256, bfloat)
SPARSE_LOCATED_SPLIT(attention_q8_sparse_located_kv2_g8_vt, 2, 8, 256, int8_t)
SPARSE_LOCATED_SPLIT(attention_bf16_sparse_located_kv2_g8_vt, 2, 8, 256, bfloat)
#undef SPARSE_LOCATED_SPLIT
#undef SPARSE_SPLIT
#undef SPARSE_SPLIT_Q
#undef SPARSE_SPLIT_BODY

// Combines the splits that took entries of the tile's list, and writes the
// row as the out-projection's input (splash_attention_output_row, gated by
// its query head's gate in its packed row), with Table into its Table16
// input too. Bindings: the partials and statistics, the packed rows, the
// out-projection's input rows, its table and the table's sums (other buffers
// of the dispatch without a table), the command's layout, the lists' counts,
// then the parameters.
#define SPARSE_REDUCE_KERNEL(Name, Heads, Group, HeadDim, Table)                 \
  kernel void Name(                                                            \
      device const float *partials [[buffer(0)]],                              \
      device const float *statistics [[buffer(1)]],                            \
      device const bfloat *packed_qkv [[buffer(2)]],                           \
      device bfloat *hidden [[buffer(3)]],                                     \
      device bfloat *table [[buffer(4)]],                                      \
      device float *sums [[buffer(5)]],                                        \
      device const SplashLaneRows *layout [[buffer(6)]],                       \
      device const uint *counts [[buffer(7)]],                                 \
      constant SplashAttentionParams &params [[buffer(8)]],                    \
      uint3 group [[threadgroup_position_in_grid]],                            \
      uint thread_index [[thread_index_in_threadgroup]]) {                     \
    constexpr uint Rows = SPLASH_ATTENTION_TILE_ROWS;                          \
    threadgroup float weights[SplashAttentionMaximumSplits];                   \
    threadgroup float group_values[HeadDim / 32];                              \
    threadgroup bfloat pairs[HeadDim];                                         \
    const uint s = splash_attention_sequence_of_tile(params, group.z);         \
    constant SplashAttentionSequence &sequence = params.sequence[s];           \
    const uint fused_row = group.y, tile_index = group.z - sequence.first_tile; \
    const SplashAttentionRows rows = splash_attention_rows(layout, params, s); \
    const SplashAttentionTile tile = splash_attention_tile<Heads, Group,       \
        HeadDim>(params, sequence, rows, group.x, tile_index);                 \
    if (!tile.active || fused_row >= tile.active_rows * Group || thread_index >= HeadDim) \
      return;                                                                  \
    const SplashAttentionOutput place = splash_attention_output(               \
        params, s, rows,                                                       \
        tile.first_position - sequence.committed_tokens + fused_row / Group);  \
    if (!place.writes)                                                         \
      return;                                                                  \
    const uint count = splash_sparse_list_count(                               \
        counts, sequence.block_stride, sequence.block_list + tile_index,       \
        tile.first_position, tile.active_rows);                                \
    const bfloat value = splash_attention_combine_splits<Group, Rows, HeadDim>( \
        partials, statistics, tile.active_rows,                                \
        splash_sparse_written_splits(count, tile.splits), tile.first_slot,     \
        fused_row, thread_index, weights, group_values);                       \
    splash_attention_output_row<Heads * Group, Heads, HeadDim, true, Table>(   \
        value, packed_qkv, hidden, table, sums, place.packed, place.output,    \
        group.x * Group + fused_row % Group, thread_index, place.writes,       \
        pairs);                                                                \
  }
#define SPARSE_REDUCE(Name, Heads, Group, HeadDim)                             \
  SPARSE_REDUCE_KERNEL(Name, Heads, Group, HeadDim, false)                     \
  SPARSE_REDUCE_KERNEL(Name##_table16, Heads, Group, HeadDim, true)
SPARSE_REDUCE(attention_sparse_reduce_kv2_g12_vt, 2, 12, 256)
SPARSE_REDUCE(attention_sparse_reduce_kv2_g8_vt, 2, 8, 256)
#undef SPARSE_REDUCE
#undef SPARSE_REDUCE_KERNEL

// Fused Sparse Attention Reduce + Gate + 4-Quarter Plain8 INT8 Quantization (Heads=2, Group=8, HeadDim=256, K=4096):
// Grid {4 quarters, SPLASH_ATTENTION_TILE_ROWS (8), dispatch.tiles}, Threads {256, 1, 1} (8 SGs = HeadDim 256).
// Quarter q owns 4 consecutive query heads (1024 elements): kv_head = q >> 1, half_g = q & 1.
// Writes bit-identical hidden + 0-bit exact plain8_quantize_rows_s4 codes & scales! Deletes 10 quantize launches!
kernel void attention_sparse_reduce_kv2_g8_vt_s4(
    device const float *partials [[buffer(0)]],
    device const float *statistics [[buffer(1)]],
    device const bfloat *packed_qkv [[buffer(2)]],
    device bfloat *hidden [[buffer(3)]],
    device int8_t *out_codes [[buffer(4)]],
    device float *out_scales [[buffer(5)]],
    device const SplashLaneRows *layout [[buffer(6)]],
    device const uint *counts [[buffer(7)]],
    constant SplashAttentionParams &params [[buffer(8)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint Heads = 2u;
  constexpr uint Group = 8u;
  constexpr uint HeadDim = 256u;
  constexpr uint QHeads = Heads * Group;
  constexpr uint Width = QHeads * HeadDim;
  constexpr uint PackedStride = QHeads * 2u * HeadDim + 2u * Heads * HeadDim;
  constexpr uint Rows = SPLASH_ATTENTION_TILE_ROWS;
  threadgroup float weights[SplashAttentionMaximumSplits];
  threadgroup float group_values[HeadDim / 32u];
  threadgroup float sg_max[8];
  threadgroup uint sg_fin[8];

  const uint q = group.x;
  const uint kv_head = q >> 1u;
  const uint half_g = q & 1u;
  const uint tile_row = group.y;
  const uint s = splash_attention_sequence_of_tile(params, group.z);
  constant SplashAttentionSequence &sequence = params.sequence[s];
  const uint tile_index = group.z - sequence.first_tile;
  const SplashAttentionRows rows = splash_attention_rows(layout, params, s);
  const SplashAttentionTile tile =
      splash_attention_tile<Heads, Group, HeadDim>(params, sequence, rows, kv_head, tile_index);
  if (!tile.active || tile_row >= tile.active_rows || thread_index >= HeadDim)
    return;
  const SplashAttentionOutput place =
      splash_attention_output(params, s, rows, tile.first_position - sequence.committed_tokens + tile_row);
  if (!place.writes)
    return;
  const uint count = splash_sparse_list_count(
      counts, sequence.block_stride, sequence.block_list + tile_index, tile.first_position, tile.active_rows);
  const uint written = splash_sparse_written_splits(count, tile.splits);

  float vals[4];
  float amax = 0.0f;
  uint fin = 1u;
  for (uint h = 0u; h < 4u; ++h) {
    if (h > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint g_in_kv = half_g * 4u + h;
    const uint fused_row = tile_row * Group + g_in_kv;
    const uint query_head = kv_head * Group + g_in_kv;
    const bfloat value = splash_attention_combine_splits<Group, Rows, HeadDim>(
        partials, statistics, tile.active_rows, written, tile.first_slot, fused_row, thread_index, weights,
        group_values);
    const float gate =
        float(packed_qkv[place.packed * PackedStride + query_head * 2u * HeadDim + HeadDim + thread_index]);
    const bfloat elem = bfloat(float(value) * splash_sigmoid(gate));
    hidden[place.output * Width + query_head * HeadDim + thread_index] = elem;
    const float xf = float(elem);
    vals[h] = xf;
    if (!isfinite(xf)) fin = 0u;
    amax = max(amax, fabs(xf));
  }
  amax = simd_max(amax);
  fin = simd_and(fin);
  if (lane == 0u) {
    sg_max[sg] = amax;
    sg_fin[sg] = fin;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float q_max = max(max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3])),
                          max(max(sg_max[4], sg_max[5]), max(sg_max[6], sg_max[7])));
  const uint q_fin = sg_fin[0] & sg_fin[1] & sg_fin[2] & sg_fin[3] &
                     sg_fin[4] & sg_fin[5] & sg_fin[6] & sg_fin[7];
  const float scale = q_fin ? (q_max / 127.0f) : NAN;
  const float inv = (q_fin && q_max > 0.0f) ? (127.0f / q_max) : 0.0f;
  if (thread_index == 0u) out_scales[place.output * 4u + q] = scale;
#pragma unroll
  for (uint h = 0u; h < 4u; ++h) {
    const uint query_head = kv_head * Group + half_g * 4u + h;
    const float qv = clamp(rint(vals[h] * inv), -127.0f, 127.0f);
    out_codes[place.output * Width + query_head * HeadDim + thread_index] = int8_t(int(qv));
  }
}
