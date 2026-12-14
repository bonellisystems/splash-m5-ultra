#include "metal/abi/BlockIndexer.h"
#include "metal/abi/KernelABI.h"
#include "metal/abi/VerifyTree.h"
#include "metal/kernels/common/kv_extent.h"
#include "metal/kernels/common/lane_bindings.h"
#include "metal/kernels/common/rms_inverse.h"
#include "metal/kernels/common/target_rope.h"
#include "metal/kernels/common/verify_tree.h"

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>

using namespace metal;
using namespace mpp::tensor_ops;

// A block indexer (Qwen3.8-Flash-Next's QSA, for one). Past top_blocks
// complete blocks of BLOCK_INDEXER_BLOCK tokens, a query row attends to the
// top_blocks complete blocks its indexer scores highest and to the tokens
// after its last complete block, which are none when its own token completes
// its block. A block's score is sum over the indexer's heads of
// relu(q_h . k_b) / sqrt(dimension), accumulated in fp32: q_h the row's
// normalized, rotated query heads, k_b the block's pooled key, the
// normalized mean of its tokens' raw keys rotated to its first token's
// position, both stored bf16 as the model computes them. The kernels write
// each row's bitmap of the blocks it attends to (ops/BlockIndexer.cpp), which
// the sparse attention lists its tiles' blocks from
// (ops::PagedAttention::addBlockLists). A verify block's row (the _tree
// kernels, metal/abi/BlockIndexer.h) is at its anchor's position plus its
// depth, and the blocks its path completes are its path's own: it scores
// each from the block key of its path's row that completes it, in the same
// product as a block of the index, so that it scores what the path's rows run
// one at a time would.

constant constexpr uint kDimension = BLOCK_INDEXER_DIMENSION;
constant constexpr uint kHeads = BLOCK_INDEXER_HEADS;
constant constexpr uint kBlock = BLOCK_INDEXER_BLOCK;
constant constexpr uint kPending = BLOCK_INDEXER_PENDING;
constant constexpr uint kPairs = SPLASH_TARGET_ROPE_PAIRS; // rotated pairs (i, i + kPairs)
constant constexpr uint kPageTokens = SPLASH_TARGET_KV_BLOCK_TOKENS;
constant constexpr uint kPageBlocks = kPageTokens / kBlock;

// Lane `lane` of a dispatch of `lanes`, none past a batch.
inline bool indexer_lane(uint lane, uint lanes) {
  return lane < min(lanes, SPLASH_MAXIMUM_BATCH_WIDTH);
}

// The pooled key of block `block` of a lane's index, its index table's entry
// of the block's page, for the layer whose index is `offset` bytes into each
// entry's plane.
inline device bfloat *indexer_block_key(device const SplashKvPage *index_table, uint offset, uint block) {
  const SplashKvPage entry = index_table[block / kPageBlocks];
  const uint index = splash_kv_page_index(entry);
  return reinterpret_cast<device bfloat *>(splash_kv_extent(entry, index) + offset) +
         (ulong(index) * kPageBlocks + block % kPageBlocks) * kDimension;
}

// The inverse RMS of the threadgroup's kDimension values, one per thread.
inline float indexer_rms_scale(float value, threadgroup float *scratch, uint lane, uint sg) {
  const float sum = simd_sum(value * value);
  if (lane == 0) scratch[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint g = 0; g < kDimension / 32; ++g) total += scratch[g];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return rsqrt(total / kDimension + kRmsEpsilon);
}

// Rotates the first 2 kPairs dimensions as the attention does (pairs i,
// i + kPairs by the table's frequency i) and writes the head as bf16.
template <class Table>
inline void indexer_rotate_store(float value, threadgroup float *rotated, Table cosine,
                                 Table sine, device bfloat *out, uint tid) {
  rotated[tid] = value;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float result = value;
  if (tid < kPairs) result = value * cosine[tid] - rotated[tid + kPairs] * sine[tid];
  else if (tid < 2 * kPairs) result = value * cosine[tid - kPairs] + rotated[tid - kPairs] * sine[tid - kPairs];
  out[tid] = bfloat(result);
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Threadgroup (row, head, sequence) of 128 threads, of the sequence's rows
// its entry of the command's layout holds: query heads are normalized,
// rotated by the row's RoPE table and written as bf16 [rows][heads][dim];
// the key head (head == heads) is written raw, bf16, to the row's keys. A
// row past its sequence's rows, or a sequence whose rows run past the
// command's, writes nothing.
kernel void block_indexer_project(device const float *query [[buffer(0)]],
                                  device const float *key [[buffer(1)]],
                                  device const float *query_norm [[buffer(2)]],
                                  device const float *rope_cos [[buffer(3)]],
                                  device const float *rope_sin [[buffer(4)]],
                                  device bfloat *queries [[buffer(5)]],
                                  device bfloat *keys [[buffer(6)]],
                                  device const SplashLaneRows *layout [[buffer(7)]],
                                  constant BlockIndexerProjectParams &p [[buffer(8)]],
                                  uint3 group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch[kDimension / 32];
  threadgroup float rotated[kDimension];
  const uint head = group.y;
  if (!indexer_lane(group.z, p.sequences)) return;
  const SplashLaneRows rows = layout[group.z];
  if (group.x >= rows.rows || ulong(rows.first) + rows.rows > p.rows) return;
  const ulong row = ulong(rows.first) + group.x;
  if (head == kHeads) {
    keys[row * kDimension + tid] = bfloat(key[row * kDimension + tid]);
    return;
  }
  const float value = query[(row * kHeads + head) * kDimension + tid];
  const float scale = indexer_rms_scale(value, scratch, lane, sg);
  indexer_rotate_store(value * scale * query_norm[tid], rotated, rope_cos + row * kPairs, rope_sin + row * kPairs,
                       queries + (row * kHeads + head) * kDimension, tid);
}

// A block's pooled key from the sum of its tokens' raw keys, a thread per
// dimension: their mean, normalized and rotated to the block's first token's
// position (its record) by the target's RoPE scaled by rope_scale, into
// `out` as bf16.
inline void indexer_pool_store(float sum, BlockIndexerBlock block, device const float *key_norm,
                               device const float *inverse_frequencies, float rope_scale, device bfloat *out,
                               threadgroup float *scratch, threadgroup float *rotated, threadgroup float *cosine,
                               threadgroup float *sine, uint tid, uint lane, uint sg) {
  // The block's row of the target's RoPE table, scaled as the queries' are.
  if (tid < kPairs) {
    const float2 rope =
        target_rope_pair(uint3(block.rope[0], block.rope[1], block.rope[2]), inverse_frequencies, tid, rope_scale);
    cosine[tid] = rope.x;
    sine[tid] = rope.y;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float mean = sum / kBlock;
  const float scale = indexer_rms_scale(mean, scratch, lane, sg);
  indexer_rotate_store(mean * scale * key_norm[tid], rotated, cosine, sine, out, tid);
}

// Threadgroup per block of a prompt sequence of 128 threads: the mean of the
// block's four tokens' raw keys, normalized and rotated to its first token's
// position, into the sequence's index. A token from the sequence's first row
// on is a row's; one before it is in the sequence's pending keys, whose open
// block this is.
kernel void block_indexer_pool(device const BlockIndexerBlock *blocks [[buffer(0)]],
                               device const bfloat *keys [[buffer(1)]],
                               device const bfloat *pending [[buffer(2)]],
                               device const float *key_norm [[buffer(3)]],
                               device const float *inverse_frequencies [[buffer(4)]],
                               device const SplashKvPage *index_table [[buffer(5)]],
                               constant BlockIndexerSequenceParams &p [[buffer(6)]],
                               uint index [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch[kDimension / 32];
  threadgroup float rotated[kDimension];
  threadgroup float cosine[kPairs], sine[kPairs];
  if (index >= p.blocks) return;
  const BlockIndexerBlock block = blocks[index];
  const uint first = p.first_position;
  float sum = 0.0f;
  for (uint t = 0; t < kBlock; ++t) {
    const uint position = block.position + t;
    sum += float(position >= first ? keys[ulong(position - first) * kDimension + tid] : pending[t * kDimension + tid]);
  }
  indexer_pool_store(sum, block, key_norm, inverse_frequencies, p.rope_scale,
                     indexer_block_key(index_table, p.index_offset, block.position / kBlock), scratch, rotated,
                     cosine, sine, tid, lane, sg);
}

// Threadgroup (row, lane) of 128 threads over a verify step's lanes' rows on
// the device: a row whose position, its lane's anchor plus its depth, ends a
// block pools the block from its path, its own raw key and its parents' back
// to the anchor and, for the block's tokens before the anchor, the lane's
// pending keys, in the order of the tokens as block_indexer_pool sums them;
// into its block key, rotated by the lane's record of the block (from the
// anchor's block on). Every other row pools nothing.
kernel void block_indexer_pool_tree(device const BlockIndexerBlock *blocks [[buffer(0)]],
                                    device const bfloat *keys [[buffer(1)]],
                                    device const SplashTreeRow *tree [[buffer(2)]],
                                    device const SplashLaneRows *lane_rows [[buffer(3)]],
                                    device const float *key_norm [[buffer(4)]],
                                    device const float *inverse_frequencies [[buffer(5)]],
                                    device bfloat *block_keys [[buffer(6)]],
                                    constant BlockIndexerTreeParams &p [[buffer(7)]],
                                    constant ulong *lane_ptrs [[buffer(8)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch[kDimension / 32];
  threadgroup float rotated[kDimension];
  threadgroup float cosine[kPairs], sine[kPairs];
  const uint batch = group.y;
  if (!indexer_lane(batch, p.lanes)) return;
  const SplashLaneRows rows = lane_rows[batch];
  if (group.x >= rows.rows) return;
  const uint anchor = p.first_position[batch], last = anchor + tree[rows.first + group.x].depth;
  const uint index = last / kBlock - anchor / kBlock;
  if (last % kBlock != kBlock - 1 || index >= p.counts[batch]) return;
  const BlockIndexerBlock block = blocks[ulong(batch) * p.lane_records + index];
  // The rows of the block's tokens from the anchor on: the row at its last,
  // each parent one token before its child.
  uint path[kBlock] = {};
  uint at = group.x;
  for (uint t = kBlock; t-- > 0 && block.position + t >= anchor;) {
    path[t] = at;
    if (block.position + t > anchor) at = tree[rows.first + at].parent;
  }
  device const bfloat *pending = splash_lane_ptr<const bfloat>(lane_ptrs, 0, batch);
  float sum = 0.0f;
  for (uint t = 0; t < kBlock; ++t)
    sum += float(block.position + t >= anchor ? keys[(ulong(rows.first) + path[t]) * kDimension + tid]
                                              : pending[t * kDimension + tid]);
  indexer_pool_store(sum, block, key_norm, inverse_frequencies, p.rope_scale,
                     block_keys + (ulong(rows.first) + group.x) * kDimension, scratch, rotated, cosine, sine, tid,
                     lane, sg);
}

// One layer's pending keys of a lane after its tokens before `end` (a thread
// per dimension): those of the block they leave open, from
// end / kBlock * kBlock on, and zero from `end` on. Slot s of the block holds
// the step's key row rows[s] from position `first` on, or before `first`
// the lane's pending keys before the step.
inline void indexer_store_pending(device const bfloat *keys, thread const uint (&rows)[kPending],
                                  device const bfloat *pending_in, device bfloat *pending_out, uint first,
                                  uint end, uint tid) {
  const uint open = end / kBlock * kBlock;
  for (uint slot = 0; slot < kPending; ++slot) {
    const uint position = open + slot;
    bfloat value = bfloat(0.0f);
    if (position < end)
      value = position >= first ? keys[ulong(rows[slot]) * kDimension + tid] : pending_in[slot * kDimension + tid];
    pending_out[slot * kDimension + tid] = value;
  }
}

// One threadgroup of kDimension threads: a sequence's pending keys of one
// layer after its first `retained` rows from first_position, a count the
// host knows, its rows' keys in their order.
kernel void block_indexer_pending(device const bfloat *keys [[buffer(0)]],
                                  device const bfloat *pending_in [[buffer(1)]],
                                  device bfloat *pending_out [[buffer(2)]],
                                  constant BlockIndexerPendingParams &p [[buffer(3)]],
                                  uint tid [[thread_index_in_threadgroup]]) {
  const uint end = p.first_position + p.retained, open = end / kBlock * kBlock;
  uint rows[kPending] = {};
  for (uint slot = 0; slot < kPending; ++slot)
    if (open + slot >= p.first_position) rows[slot] = open + slot - p.first_position;
  indexer_store_pending(keys, rows, pending_in, pending_out, p.first_position, end, tid);
}

// Threadgroup (layer, lane) of kDimension threads, once a verify accepted a
// path of each lane's rows (a row mask, metal/abi/VerifyTree.h, of the lane's
// rows on the device): each block a row of the path completes goes into the
// layer's index, its pooled key that row's block key (block_indexer_pool_tree),
// and the lane's pending keys of the layer become those of the block the path
// leaves open, its rows' raw keys there by depth. A lane's pending keys of
// every layer follow each other. A fold (p.fold_rows) takes the path's first
// p.fold_rows rows alone and writes their pending keys alone, those the
// commit writes where the lane retained exactly those rows: the index is the
// lane's commit's. A path of fewer leaves its pending_out as it was.
kernel void block_indexer_commit(device const bfloat *keys [[buffer(0)]],
                                 device const bfloat *block_keys [[buffer(1)]],
                                 device const uint *paths [[buffer(2)]],
                                 device const SplashLaneRows *lane_rows [[buffer(3)]],
                                 constant BlockIndexerCommitParams &p [[buffer(4)]],
                                 constant ulong *lane_ptrs [[buffer(5)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
  const uint layer = group.x, batch = group.y;
  if (!indexer_lane(batch, p.lanes)) return;
  const uint path = paths[batch], anchor = p.first_position[batch], retained = popcount(path);
  const uint taken = p.fold_rows ? p.fold_rows : retained;
  if (taken > retained) return;
  const uint end = anchor + taken;
  const ulong first = ulong(layer) * p.layer_rows + lane_rows[batch].first;
  // The path's rows by depth, the anchor's first.
  if (!p.fold_rows) {
    device const SplashKvPage *index_table = splash_lane_ptr<const SplashKvPage>(lane_ptrs, 2, batch);
    uint depth = 0;
    for (uint rest = path; rest; rest &= rest - 1, ++depth)
      if ((anchor + depth) % kBlock == kBlock - 1)
        indexer_block_key(index_table, layer * p.index_layer_bytes, (anchor + depth) / kBlock)[tid] =
            block_keys[(first + ctz(rest)) * kDimension + tid];
  }
  // The rows of the path's tokens in the block it leaves open, by depth.
  const uint open = end / kBlock * kBlock;
  uint rows[kPending] = {};
  for (uint position = max(open, anchor); position < end; ++position)
    rows[position - open] = splash_path_row(path, position - anchor);
  const ulong pending = ulong(layer) * kPending * kDimension;
  indexer_store_pending(keys + first * kDimension, rows,
                        splash_lane_ptr<const bfloat>(lane_ptrs, 0, batch) + pending,
                        splash_lane_ptr<bfloat>(lane_ptrs, 1, batch) + pending,
                        anchor, end, tid);
}

// The score kernels' tiles: kScoreRows rows of a lane by kScoreBlocks blocks,
// a threadgroup of kScoreThreads threads each. The tile's query heads and its
// blocks' pooled keys are gathered into threadgroup memory, every head's dot
// product of the tile is one MPP product, and a row's score of a block sums
// its heads' relu over sqrt(dimension).
constant constexpr uint kScoreRows = BLOCK_INDEXER_SCORE_ROWS;
constant constexpr uint kScoreBlocks = BLOCK_INDEXER_SCORE_BLOCKS;
constant constexpr uint kScoreThreads = BLOCK_INDEXER_SCORE_THREADS;
// 16-byte chunks of a head's (or a key's) row.
constant constexpr uint kScoreChunks = kDimension * sizeof(bfloat) / sizeof(uint4);

// The scratch of a score tile.
struct IndexerScoreTile {
  alignas(16) bfloat q[kScoreRows * kHeads * kDimension];
  alignas(16) bfloat k[kScoreBlocks * kDimension];
  float products[kScoreRows * kHeads * kScoreBlocks];
};

// The tile's query heads: `rows` rows from `queries` (the first's heads),
// zero past them.
inline void indexer_load_queries(threadgroup IndexerScoreTile &tile, device const bfloat *queries, uint rows,
                                 uint tid) {
  device const uint4 *source = reinterpret_cast<device const uint4 *>(queries);
  for (uint chunk = tid; chunk < kScoreRows * kHeads * kScoreChunks; chunk += kScoreThreads)
    reinterpret_cast<threadgroup uint4 *>(tile.q)[chunk] =
        chunk / (kHeads * kScoreChunks) < rows ? source[chunk] : uint4(0);
}

// Every head's dot product of the tile's rows and keys, once both are loaded:
// products[(row * kHeads + head) * kScoreBlocks + key].
inline void indexer_tile_products(threadgroup IndexerScoreTile &tile) {
  constexpr ushort M = kScoreRows * kHeads, N = kScoreBlocks, D = kDimension;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  auto qt = tensor(tile.q, dextents<int, 2>{D, M}, array<int, 2>{1, D});
  auto kt = tensor(tile.k, dextents<int, 2>{D, N}, array<int, 2>{1, D});
  auto pt = tensor(tile.products, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  auto q0 = qt.template slice<D, M>(0, 0);
  auto k0 = kt.template slice<D, N>(0, 0);
  constexpr auto descriptor =
      matmul2d_descriptor(M, N, D, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<descriptor, execution_simdgroups<kScoreThreads / 32>> product;
  auto dots = product.template get_destination_cooperative_tensor<decltype(q0), decltype(k0), float>();
  product.run(q0, k0, dots);
  dots.store(pt.template slice<N, M>(0, 0));
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// The tile's row `row`'s score of its key `key`.
inline float indexer_tile_score(threadgroup const IndexerScoreTile &tile, uint row, uint key) {
  float score = 0.0f;
  for (uint h = 0; h < kHeads; ++h) score += max(tile.products[(row * kHeads + h) * kScoreBlocks + key], 0.0f);
  return score / sqrt(float(kDimension));
}

// Key `key` of the tile, blocks of the index from block0: zero past `blocks`.
inline void indexer_load_index(threadgroup IndexerScoreTile &tile, device const SplashKvPage *index_table,
                               uint offset, uint block0, uint blocks, uint tid) {
  for (uint chunk = tid; chunk < kScoreBlocks * kScoreChunks; chunk += kScoreThreads) {
    const uint block = block0 + chunk / kScoreChunks;
    uint4 data = 0;
    if (block < blocks)
      data = reinterpret_cast<device const uint4 *>(indexer_block_key(index_table, offset, block))[chunk % kScoreChunks];
    reinterpret_cast<threadgroup uint4 *>(tile.k)[chunk] = data;
  }
}

struct IndexerWideScoreTile {
  alignas(16) bfloat k_tg[64u * kDimension];
};
static_assert(sizeof(IndexerWideScoreTile) == 16384u, "Wide score tile must be 16 KiB for 2x occupancy");

// Wide 128-row x 64-block FP32 prefill score kernel (8 SGs = 256 threads, 16 KiB TGEM -> 2 TGs/core):
//   - Each SG owns one entire 8-block KV page (1 page-table lookup per SG, coalesced 512 B loads, 1 barrier total!).
//   - Two passes of 64 rows x 64 blocks: 4 per-head 64x64x128 BF16 NAX matmuls (full 2x 16x16 tiles/SG)
//     accumulating sum_h relu(q_h . k_b) directly in cooperative registers (ZERO tile.red TGEM, ZERO pass barriers!).
//   - Fast-path cooperative store on full 64x64 tiles, bounds-checked scatter on partial row/block edges.
kernel void block_indexer_score_wide(device const bfloat *queries [[buffer(0)]],
                                     device const SplashKvPage *index_table [[buffer(1)]],
                                     device float *scores [[buffer(2)]],
                                     constant BlockIndexerSequenceParams &p [[buffer(3)]],
                                     uint2 group [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]]) {
  (void)tid;
  constexpr uint kWideRows = 128u;
  constexpr uint kPassRows = 64u;
  constexpr uint kWideN = 64u;
  constexpr uint kPageChunks = kPageBlocks * kScoreChunks; // 8 * 16 = 128 uint4s per KV page
  static_assert(kWideN == 8u * kPageBlocks && kPageChunks == 128u, "8 SGs load 8 full KV pages (64 blocks)");

  threadgroup IndexerWideScoreTile tile;
  const uint row0 = group.y * kWideRows;
  const uint block0 = group.x * kWideN;
  if (row0 >= p.rows) return;
  const uint last = min(p.rows, row0 + kWideRows);
  const uint complete = (p.first_position + p.row_offset + last) / kBlock;
  if (block0 >= complete || complete <= p.top_blocks) return;

  // Each SG loads 1 full KV page (8 pooled block keys = 2 KiB = 128 uint4s = 4 coalesced uint4s/lane).
  const uint page_blk0 = block0 + sg * kPageBlocks;
  device const uint4 *page_src = nullptr;
  if (page_blk0 < complete) {
    const SplashKvPage entry = index_table[page_blk0 / kPageBlocks];
    const uint p_idx = splash_kv_page_index(entry);
    page_src = reinterpret_cast<device const uint4 *>(
        reinterpret_cast<device const bfloat *>(splash_kv_extent(entry, p_idx) + p.index_offset) +
        ulong(p_idx) * kPageBlocks * kDimension);
  }
  threadgroup uint4 *k_dst = reinterpret_cast<threadgroup uint4 *>(tile.k_tg) + sg * kPageChunks;
#pragma unroll
  for (uint c = 0u; c < 4u; ++c) {
    const uint chunk = c * 32u + lane;
    const uint blk_in_page = chunk >> 4u; // 16 uint4s per 128-bfloat block key
    k_dst[chunk] = (page_blk0 + blk_in_page < complete) ? page_src[chunk] : uint4(0);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> tK(
      tile.k_tg, dextents<int, 2>{int(kDimension), int(kWideN)}, array<int, 2>{1, int(kDimension)});
  constexpr auto desc =
      matmul2d_descriptor(kPassRows, kWideN, kDimension, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<8>> op;
  const float inv_sqrt_d = 1.0f / sqrt(float(kDimension));
  constexpr int kQRowStride = int(kHeads * kDimension);

  for (uint pass = 0u; pass < kWideRows / kPassRows; ++pass) {
    const uint r0 = row0 + pass * kPassRows;
    if (r0 >= p.rows) break;
    const uint safe_r0 = min(r0, p.rows - kPassRows);
    const ulong q_base = (ulong(p.row_offset) + safe_r0) * kHeads * kDimension;

    tensor<device bfloat, dextents<int, 2>, tensor_inline> tQ0(
        const_cast<device bfloat *>(queries + q_base), dextents<int, 2>{int(kDimension), int(kPassRows)},
        array<int, 2>{1, kQRowStride});
    auto acc = op.template get_destination_cooperative_tensor<decltype(tQ0), decltype(tK), float>();
    auto dots = op.template get_destination_cooperative_tensor<decltype(tQ0), decltype(tK), float>();
    const bool full_acc = uint(acc.get_capacity()) * 256u == kPassRows * kWideN;

    op.run(tQ0, tK, dots);
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (!full_acc && !acc.is_valid_element(i)) continue;
      acc[i] = max(dots[i], 0.0f);
    }
#pragma unroll
    for (uint h = 1u; h < kHeads; ++h) {
      tensor<device bfloat, dextents<int, 2>, tensor_inline> tQh(
          const_cast<device bfloat *>(queries + q_base + h * kDimension),
          dextents<int, 2>{int(kDimension), int(kPassRows)}, array<int, 2>{1, kQRowStride});
      op.run(tQh, tK, dots);
#pragma unroll
      for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!full_acc && !acc.is_valid_element(i)) continue;
        acc[i] += max(dots[i], 0.0f);
      }
    }
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (!full_acc && !acc.is_valid_element(i)) continue;
      acc[i] *= inv_sqrt_d;
    }

    if (r0 + kPassRows <= p.rows && block0 + kWideN <= complete) {
      tensor<device float, dextents<int, 2>, tensor_inline> tOut(
          scores + ulong(r0) * p.score_stride + block0, dextents<int, 2>{int(kWideN), int(kPassRows)},
          array<int, 2>{1, int(p.score_stride)});
      acc.store(tOut);
    } else {
#pragma unroll
      for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!full_acc && !acc.is_valid_element(i)) continue;
        const auto c = acc.get_multidimensional_index(i);
        const uint row_out = safe_r0 + uint(c[1]);
        const uint col_out = block0 + uint(c[0]);
        if (row_out >= r0 && row_out < p.rows && col_out < complete)
          scores[ulong(row_out) * p.score_stride + col_out] = acc[i];
      }
    }
  }
}

// Threadgroup per tile of kScoreRows rows of a prompt sequence's batch by
// kScoreBlocks blocks: each row's scores of the tile's complete blocks, in
// the score scratch's rows from the batch's first; a tile past the batch's
// rows has none.
kernel void block_indexer_score(device const bfloat *queries [[buffer(0)]],
                                device const SplashKvPage *index_table [[buffer(1)]],
                                device float *scores [[buffer(2)]],
                                constant BlockIndexerSequenceParams &p [[buffer(3)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
  threadgroup IndexerScoreTile tile;
  const uint row0 = group.y * kScoreRows, block0 = group.x * kScoreBlocks;
  if (row0 >= p.rows) return;
  const uint last = min(p.rows, row0 + kScoreRows);
  // Rows attend sparsely past top_blocks complete blocks; complete blocks
  // grow with the row.
  const uint complete = (p.first_position + p.row_offset + last) / kBlock;
  if (block0 >= complete || complete <= p.top_blocks) return;
  indexer_load_queries(tile, queries + (ulong(p.row_offset) + row0) * kHeads * kDimension, last - row0, tid);
  indexer_load_index(tile, index_table, p.index_offset, block0, complete, tid);
  indexer_tile_products(tile);
  for (uint index = tid; index < kScoreRows * kScoreBlocks; index += kScoreThreads) {
    const uint r = index / kScoreBlocks, b = index % kScoreBlocks;
    if (row0 + r >= p.rows || block0 + b >= complete) continue;
    scores[ulong(row0 + r) * p.score_stride + block0 + b] = indexer_tile_score(tile, r, b);
  }
}

// Threadgroup per tile of kScoreRows rows of a verify lane's rows on the
// device by kScoreBlocks blocks; a row's scores sit at its row of the step.
// The grid's last tile of a row of tiles takes the lane's rows' block keys
// as its keys (zero for a row that completes no block) and scores, for each
// of its rows, every block the row's path completes from the key of the
// path's row at the block's last token; the tiles before it score the blocks
// complete before the lane's anchor from the index. A tile none of whose
// rows can attend sparsely (its last row's position bounds theirs) scores
// nothing.
static_assert(SPLASH_TARGET_VERIFY_ROWS <= kScoreBlocks, "the last tile holds a key for each of a lane's rows");
kernel void block_indexer_score_tree(device const bfloat *queries [[buffer(0)]],
                                     device const bfloat *block_keys [[buffer(1)]],
                                     device const SplashTreeRow *tree [[buffer(2)]],
                                     device const SplashLaneRows *lane_rows [[buffer(3)]],
                                     device float *scores [[buffer(4)]],
                                     constant BlockIndexerTreeParams &p [[buffer(5)]],
                                     constant ulong *lane_ptrs [[buffer(6)]],
                                     uint3 group [[threadgroup_position_in_grid]],
                                     uint3 groups [[threadgroups_per_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
  threadgroup IndexerScoreTile tile;
  const uint row0 = group.y * kScoreRows, batch = group.z;
  if (!indexer_lane(batch, p.lanes)) return;
  const SplashLaneRows lane = lane_rows[batch];
  if (row0 >= lane.rows) return;
  const uint rows = min(kScoreRows, lane.rows - row0), anchor = p.first_position[batch];
  const uint history = anchor / kBlock, block0 = group.x * kScoreBlocks;
  const bool own = group.x + 1 == groups.x;
  if ((anchor + row0 + rows) / kBlock <= p.top_blocks || (!own && block0 >= history)) return;
  const uint first = lane.first + row0;
  indexer_load_queries(tile, queries + ulong(first) * kHeads * kDimension, rows, tid);
  if (own) {
    for (uint chunk = tid; chunk < kScoreBlocks * kScoreChunks; chunk += kScoreThreads) {
      const uint row = chunk / kScoreChunks;
      uint4 data = 0;
      if (row < lane.rows && (anchor + tree[lane.first + row].depth) % kBlock == kBlock - 1)
        data = reinterpret_cast<device const uint4 *>(block_keys +
                                                      (ulong(lane.first) + row) * kDimension)[chunk % kScoreChunks];
      reinterpret_cast<threadgroup uint4 *>(tile.k)[chunk] = data;
    }
  } else {
    indexer_load_index(tile, splash_lane_ptr<const SplashKvPage>(lane_ptrs, 0, batch),
                       p.index_offset, block0, history, tid);
  }
  indexer_tile_products(tile);
  if (own) {
    // A row's path, its rows by depth from the anchor's.
    if (tid < rows) {
      uint depth = 0;
      for (uint rest = tree[first + tid].ancestors; rest; rest &= rest - 1, ++depth)
        if ((anchor + depth) % kBlock == kBlock - 1)
          scores[ulong(first + tid) * p.score_stride + (anchor + depth) / kBlock] =
              indexer_tile_score(tile, tid, ctz(rest));
    }
    return;
  }
  for (uint index = tid; index < kScoreRows * kScoreBlocks; index += kScoreThreads) {
    const uint r = index / kScoreBlocks, b = index % kScoreBlocks;
    if (r >= rows || block0 + b >= history) continue;
    scores[ulong(first + r) * p.score_stride + block0 + b] = indexer_tile_score(tile, r, b);
  }
}

// A row's bitmap of attended blocks, a threadgroup per row. A row with at
// most top_blocks complete blocks attends causally to all of them; past
// that, to the top_blocks highest-scoring complete blocks (ties broken
// towards the earlier block). In both cases it also attends to the block
// after its complete ones (the tail), which holds its tokens past them, if
// any. The top blocks come from a radix select of the top_blocks-th highest
// score over its bits below the sign (a score is never negative),
// kSelectBits a pass from the highest: every thread sums a run of the pass's
// histogram from its top, and the runs' prefix sums find the bin of the
// threshold. The first pass reads the row; its threshold bin's scores, a few
// hundred of a long row, then go to threadgroup memory, where the later
// passes run, unless more than kCandidates fall in it, when they read the
// row again. Once a pass's bin holds just the scores still wanted, all of
// them are taken and the select ends. Each simdgroup then writes a run of the
// bitmap's words from ballots of 32 consecutive scores: those above the
// threshold are taken, and of those equal to it the earliest still wanted. A row
// writes the words the tiles that hold it list from (attention_block_lists:
// up to their last row's tail, at most BLOCK_INDEXER_TILE_SLACK blocks past
// its own).
constant constexpr uint kSelectBits = 11;
constant constexpr uint kSelectThreads = BLOCK_INDEXER_SELECT_THREADS;
// 14.1 KiB scratch (8 KiB histogram + 6 KiB candidates) -> 2 TGs/core occupancy (2x vs 24 KiB)!
constant constexpr uint kCandidates = 1536;
// Strictly monotonic fine bin mapping over [2^-7, 2^8) = [0.0078125, 256.0): 15 exponent bands x 128 bins
// (7 full mantissa bits = 16x finer than top-11 bits!), eliminating 1M candidate overflow with 0-bit FP32 diff!
constant constexpr uint kFineLo = 0x3C000000u;
constant constexpr uint kFineHi = 0x43800000u;
constant constexpr uint kFineMidBins = (kFineHi - kFineLo) >> 16u; // 1920
constant constexpr uint kFineTotalBins = kFineMidBins + 2u;        // 1922 <= 2048

inline uint indexer_fine_bin(uint v) {
  if (v < kFineLo) return 0u;
  if (v >= kFineHi) return kFineMidBins + 1u;
  return 1u + ((v - kFineLo) >> 16u);
}

// The scratch of a select.
struct IndexerSelectScratch {
  atomic_uint histogram[1u << kSelectBits];
  uint candidates[kCandidates];
  atomic_uint candidate_count;
  uint simd_counts[kSelectThreads / 32];
  uint threshold[3];
};

// A pass's threshold over its histogram of `bins` bins: the bin of the
// `wanted`-th highest value and how many of it are wanted, in threshold[0]
// and [1], and in threshold[2] whether that is all of it.
inline void indexer_threshold(threadgroup IndexerSelectScratch &x, uint bins, uint wanted, uint tid, uint lane,
                              uint sg) {
  constexpr uint kRun = (1u << kSelectBits) / kSelectThreads;
  static_assert((1u << kSelectBits) % kSelectThreads == 0, "the threads share the bins out evenly");
  // Thread t sums the t-th run of bins below the top.
  uint run[kRun];
  uint local = 0;
  for (uint j = 0; j < kRun; ++j) {
    const uint below = tid * kRun + j;
    run[j] = below < bins ? atomic_load_explicit(&x.histogram[bins - 1 - below], memory_order_relaxed) : 0u;
    local += run[j];
  }
  const uint inclusive = simd_prefix_inclusive_sum(local);
  if (lane == 31) x.simd_counts[sg] = inclusive;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint above = inclusive - local;
  for (uint g = 0; g < sg; ++g) above += x.simd_counts[g];
  if (above < wanted && above + local >= wanted)
    for (uint j = 0; j < kRun; ++j) {
      if (above + run[j] >= wanted) {
        x.threshold[0] = bins - 1 - (tid * kRun + j);
        x.threshold[1] = wanted - above;
        x.threshold[2] = run[j] == wanted - above;
        break;
      }
      above += run[j];
    }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Words [0, words) of the bitmap of a row with `complete` complete blocks,
// whose scores `s` holds.
// Two-scan radix select (2 DRAM reads of `s` in the 99.9% case):
//   Scan 1: Run-length batched fine histogram over [2^-7, 2^8) (1920 bins = bits 30..16), slashing atomic contention.
//   Scan 2: Fused provisional bitmap emit (`above` + tail bit) + warp-aggregated `(val, idx)` TGEM gather
//           into aliased `candidates[1536]` (`kPairCandidates = 768` pairs -> preserves 14.1 KiB / 2x occupancy!).
//   Finish: 100% in-TGEM bits 15..5 + bits 4..0 + exact deterministic `~idx` radix tie-break (smaller block index
//           always wins ties) + `atomic_fetch_or` for the selected threshold-bin candidates!
//   Fallback: Exact multi-pass path when threshold falls outside [2^-7, 2^8) or `bin_cnt > 768`.
inline void indexer_select_row(device const float *s, uint complete, uint words, device uint *bits, uint top_blocks,
                               threadgroup IndexerSelectScratch &x, uint tid, uint lane, uint sg) {
  constexpr uint kBins = 1u << kSelectBits;
  constexpr uint kSimdgroups = kSelectThreads / 32u;
  constexpr uint kPairCandidates = kCandidates / 2u; // 768 (val, idx) pairs inside existing 6 KiB candidates[]
  if (complete <= top_blocks) {
    // Blocks 0..complete, the tail included; later bits stay clear.
    for (uint w = tid; w < words; w += kSelectThreads) {
      const uint first = w * 32;
      const uint end = complete + 1;
      bits[w] = first >= end ? 0u : (end - first >= 32 ? ~0u : (1u << (end - first)) - 1u);
    }
    return;
  }
  uint prefix = 0, prefix_mask = 0, wanted = top_blocks;
  bool gathered = false, all = false;
  int start_high = 30;

  // Scan 1: Run-length batched fine monotonic histogram (resolves bits 30..16 in 1 DRAM scan).
  for (uint i = tid; i < kFineTotalBins; i += kSelectThreads)
    atomic_store_explicit(&x.histogram[i], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint complete4 = complete & ~3u;
  uint run_bin = 0xFFFFFFFFu;
  uint run_cnt = 0u;
  auto push_bin = [&](uint bin) {
    if (bin == run_bin) {
      ++run_cnt;
    } else {
      if (run_cnt != 0u) atomic_fetch_add_explicit(&x.histogram[run_bin], run_cnt, memory_order_relaxed);
      run_bin = bin;
      run_cnt = 1u;
    }
  };
  for (uint b4 = tid * 4u; b4 < complete4; b4 += kSelectThreads * 4u) {
    const uint4 v4 = *reinterpret_cast<device const uint4 *>(s + b4);
    push_bin(indexer_fine_bin(v4.x));
    push_bin(indexer_fine_bin(v4.y));
    push_bin(indexer_fine_bin(v4.z));
    push_bin(indexer_fine_bin(v4.w));
  }
  if (complete4 + tid < complete) {
    push_bin(indexer_fine_bin(as_type<uint>(s[complete4 + tid])));
  }
  if (run_cnt != 0u) atomic_fetch_add_explicit(&x.histogram[run_bin], run_cnt, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  indexer_threshold(x, kFineTotalBins, wanted, tid, lane, sg);
  const uint fine_bin = x.threshold[0];
  if (fine_bin >= 1u && fine_bin <= kFineMidBins) {
    prefix = kFineLo + ((fine_bin - 1u) << 16u);
    prefix_mask = 0xFFFF0000u;
    wanted = x.threshold[1];
    all = x.threshold[2] != 0u;
    start_high = 15;
    const uint bin_cnt = atomic_load_explicit(&x.histogram[fine_bin], memory_order_relaxed);
    const uint per = (words + kSimdgroups - 1u) / kSimdgroups;
    const uint w0 = min(sg * per, words), w1 = min(w0 + per, words);

    if (all) {
      // Exact fine-bin boundary: single Scan 2 writes final bitmap directly (2 DRAM scans total).
      for (uint w = w0; w < w1; ++w) {
        const uint b = w * 32u + lane;
        const bool take = (b < complete) && ((as_type<uint>(s[b]) & 0xFFFF0000u) >= prefix);
        uint word = uint(static_cast<simd_vote::vote_t>(simd_ballot(take)));
        if (w == complete / 32u) word |= 1u << (complete % 32u);
        if (lane == 0u) bits[w] = word;
      }
      return;
    }

    if (bin_cnt <= kPairCandidates) {
      // 2-Scan Fast Path: Scan 2 writes provisional `above` + tail bits AND gathers `(val, idx)` into TGEM!
      if (tid == 0u) atomic_store_explicit(&x.candidate_count, 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (uint w = w0; w < w1; ++w) {
        const uint b = w * 32u + lane;
        const bool valid = b < complete;
        const uint v = valid ? as_type<uint>(s[b]) : 0u;
        const uint v_hi = v & 0xFFFF0000u;
        const bool above = valid && (v_hi > prefix);
        const bool in_bin = valid && (v_hi == prefix);
        uint word = uint(static_cast<simd_vote::vote_t>(simd_ballot(above)));
        if (w == complete / 32u) word |= 1u << (complete % 32u);
        if (lane == 0u) bits[w] = word;
        const uint bm = uint(static_cast<simd_vote::vote_t>(simd_ballot(in_bin)));
        if (bm != 0u) {
          uint base = 0u;
          if (lane == 0u) base = atomic_fetch_add_explicit(&x.candidate_count, popcount(bm), memory_order_relaxed);
          base = simd_broadcast(base, 0u);
          if (in_bin) {
            const uint pos = base + popcount(bm & ((1u << lane) - 1u));
            x.candidates[pos] = v;
            x.candidates[kPairCandidates + pos] = b;
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint cand_cnt = atomic_load_explicit(&x.candidate_count, memory_order_relaxed);

      // In-TGEM Pass A (bits 15..5) over cand_cnt <= 768 elements (0 DRAM reads!).
      for (uint i = tid; i < kBins; i += kSelectThreads)
        atomic_store_explicit(&x.histogram[i], 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint i = tid; i < cand_cnt; i += kSelectThreads)
        atomic_fetch_add_explicit(&x.histogram[(x.candidates[i] >> 5u) & (kBins - 1u)], 1u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      indexer_threshold(x, kBins, wanted, tid, lane, sg);
      prefix |= x.threshold[0] << 5u;
      prefix_mask |= (kBins - 1u) << 5u;
      wanted = x.threshold[1];
      all = x.threshold[2] != 0u;

      // In-TGEM Pass B (bits 4..0) if still split within a 5-bit bucket.
      if (!all) {
        if (tid < 32u) atomic_store_explicit(&x.histogram[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < cand_cnt; i += kSelectThreads) {
          const uint v = x.candidates[i];
          if ((v & prefix_mask) == prefix)
            atomic_fetch_add_explicit(&x.histogram[v & 31u], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        indexer_threshold(x, 32u, wanted, tid, lane, sg);
        prefix |= x.threshold[0];
        prefix_mask |= 31u;
        wanted = x.threshold[1];
        all = x.threshold[2] != 0u;
      }

      // In-TGEM deterministic tie-break on exact FP32 score ties: smaller block index wins (`~idx` highest).
      uint inv_prefix = 0u, inv_mask = 0u;
      if (!all) {
        uint idx_wanted = wanted;
        bool idx_all = false;
        for (int high = 31; high >= 0 && !idx_all; high -= int(kSelectBits)) {
          const uint width = min(kSelectBits, uint(high) + 1u);
          const uint shift = uint(high) + 1u - width;
          const uint bins = 1u << width;
          for (uint i = tid; i < bins; i += kSelectThreads)
            atomic_store_explicit(&x.histogram[i], 0u, memory_order_relaxed);
          threadgroup_barrier(mem_flags::mem_threadgroup);
          for (uint i = tid; i < cand_cnt; i += kSelectThreads) {
            if (x.candidates[i] == prefix) {
              const uint inv_idx = ~x.candidates[kPairCandidates + i];
              if ((inv_idx & inv_mask) == inv_prefix)
                atomic_fetch_add_explicit(&x.histogram[(inv_idx >> shift) & (bins - 1u)], 1u, memory_order_relaxed);
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          indexer_threshold(x, bins, idx_wanted, tid, lane, sg);
          inv_prefix |= x.threshold[0] << shift;
          inv_mask |= (bins - 1u) << shift;
          idx_wanted = x.threshold[1];
          idx_all = x.threshold[2] != 0u;
        }
      }

      // Ensure provisional `bits[w]` writes from Scan 2 are visible before atomic OR updates.
      threadgroup_barrier(mem_flags::mem_device);
      device atomic_uint *atomic_bits = reinterpret_cast<device atomic_uint *>(bits);
      for (uint i = tid; i < cand_cnt; i += kSelectThreads) {
        const uint v = x.candidates[i] & prefix_mask;
        bool take = (v > prefix);
        if (!take && v == prefix) {
          if (all) {
            take = true;
          } else {
            const uint inv_idx = ~x.candidates[kPairCandidates + i];
            take = (inv_idx & inv_mask) >= inv_prefix;
          }
        }
        if (take) {
          const uint b = x.candidates[kPairCandidates + i];
          atomic_fetch_or_explicit(&atomic_bits[b >> 5u], 1u << (b & 31u), memory_order_relaxed);
        }
      }
      return;
    }

    // Fallback when bin_cnt > 768: histogram bits 15..5 (+ gather up to kCandidates if <= 1536).
    {
      const bool do_gather = bin_cnt <= kCandidates;
      for (uint i = tid; i < kBins; i += kSelectThreads)
        atomic_store_explicit(&x.histogram[i], 0u, memory_order_relaxed);
      if (tid == 0u) atomic_store_explicit(&x.candidate_count, 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint b4 = tid * 4u; b4 < complete4; b4 += kSelectThreads * 4u) {
        const uint4 v4 = *reinterpret_cast<device const uint4 *>(s + b4);
        if ((v4.x & prefix_mask) == prefix) {
          atomic_fetch_add_explicit(&x.histogram[(v4.x >> 5u) & (kBins - 1u)], 1u, memory_order_relaxed);
          if (do_gather) x.candidates[atomic_fetch_add_explicit(&x.candidate_count, 1u, memory_order_relaxed)] = v4.x;
        }
        if ((v4.y & prefix_mask) == prefix) {
          atomic_fetch_add_explicit(&x.histogram[(v4.y >> 5u) & (kBins - 1u)], 1u, memory_order_relaxed);
          if (do_gather) x.candidates[atomic_fetch_add_explicit(&x.candidate_count, 1u, memory_order_relaxed)] = v4.y;
        }
        if ((v4.z & prefix_mask) == prefix) {
          atomic_fetch_add_explicit(&x.histogram[(v4.z >> 5u) & (kBins - 1u)], 1u, memory_order_relaxed);
          if (do_gather) x.candidates[atomic_fetch_add_explicit(&x.candidate_count, 1u, memory_order_relaxed)] = v4.z;
        }
        if ((v4.w & prefix_mask) == prefix) {
          atomic_fetch_add_explicit(&x.histogram[(v4.w >> 5u) & (kBins - 1u)], 1u, memory_order_relaxed);
          if (do_gather) x.candidates[atomic_fetch_add_explicit(&x.candidate_count, 1u, memory_order_relaxed)] = v4.w;
        }
      }
      if (complete4 + tid < complete) {
        const uint v = as_type<uint>(s[complete4 + tid]);
        if ((v & prefix_mask) == prefix) {
          atomic_fetch_add_explicit(&x.histogram[(v >> 5u) & (kBins - 1u)], 1u, memory_order_relaxed);
          if (do_gather) x.candidates[atomic_fetch_add_explicit(&x.candidate_count, 1u, memory_order_relaxed)] = v;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      indexer_threshold(x, kBins, wanted, tid, lane, sg);
      prefix |= x.threshold[0] << 5u;
      prefix_mask |= (kBins - 1u) << 5u;
      wanted = x.threshold[1];
      all = x.threshold[2] != 0u;
      gathered = do_gather;
      start_high = 4;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  for (int high = start_high; high >= 0 && !all; high -= int(kSelectBits)) {
    const uint width = min(kSelectBits, uint(high) + 1), shift = uint(high) + 1 - width;
    const uint bins = 1u << width;
    for (uint i = tid; i < bins; i += kSelectThreads) atomic_store_explicit(&x.histogram[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (gathered) {
      const uint count = atomic_load_explicit(&x.candidate_count, memory_order_relaxed);
      for (uint i = tid; i < count; i += kSelectThreads) {
        const uint v = x.candidates[i];
        if ((v & prefix_mask) == prefix)
          atomic_fetch_add_explicit(&x.histogram[(v >> shift) & (bins - 1)], 1u, memory_order_relaxed);
      }
    } else {
      for (uint b4 = tid * 4u; b4 < complete4; b4 += kSelectThreads * 4u) {
        const uint4 v4 = *reinterpret_cast<device const uint4 *>(s + b4);
        if ((v4.x & prefix_mask) == prefix)
          atomic_fetch_add_explicit(&x.histogram[(v4.x >> shift) & (bins - 1)], 1u, memory_order_relaxed);
        if ((v4.y & prefix_mask) == prefix)
          atomic_fetch_add_explicit(&x.histogram[(v4.y >> shift) & (bins - 1)], 1u, memory_order_relaxed);
        if ((v4.z & prefix_mask) == prefix)
          atomic_fetch_add_explicit(&x.histogram[(v4.z >> shift) & (bins - 1)], 1u, memory_order_relaxed);
        if ((v4.w & prefix_mask) == prefix)
          atomic_fetch_add_explicit(&x.histogram[(v4.w >> shift) & (bins - 1)], 1u, memory_order_relaxed);
      }
      if (complete4 + tid < complete) {
        const uint v = as_type<uint>(s[complete4 + tid]);
        if ((v & prefix_mask) == prefix)
          atomic_fetch_add_explicit(&x.histogram[(v >> shift) & (bins - 1)], 1u, memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    indexer_threshold(x, bins, wanted, tid, lane, sg);
    prefix |= x.threshold[0] << shift;
    prefix_mask |= (bins - 1) << shift;
    wanted = x.threshold[1];
    all = x.threshold[2] != 0u;
    if (high == 30 && !all &&
        atomic_load_explicit(&x.histogram[x.threshold[0]], memory_order_relaxed) <= kCandidates) {
      if (tid == 0) atomic_store_explicit(&x.candidate_count, 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint b4 = tid * 4u; b4 < complete4; b4 += kSelectThreads * 4u) {
        const uint4 v4 = *reinterpret_cast<device const uint4 *>(s + b4);
        if ((v4.x & prefix_mask) == prefix)
          x.candidates[atomic_fetch_add_explicit(&x.candidate_count, 1u, memory_order_relaxed)] = v4.x;
        if ((v4.y & prefix_mask) == prefix)
          x.candidates[atomic_fetch_add_explicit(&x.candidate_count, 1u, memory_order_relaxed)] = v4.y;
        if ((v4.z & prefix_mask) == prefix)
          x.candidates[atomic_fetch_add_explicit(&x.candidate_count, 1u, memory_order_relaxed)] = v4.z;
        if ((v4.w & prefix_mask) == prefix)
          x.candidates[atomic_fetch_add_explicit(&x.candidate_count, 1u, memory_order_relaxed)] = v4.w;
      }
      if (complete4 + tid < complete) {
        const uint v = as_type<uint>(s[complete4 + tid]);
        if ((v & prefix_mask) == prefix)
          x.candidates[atomic_fetch_add_explicit(&x.candidate_count, 1u, memory_order_relaxed)] = v;
      }
      gathered = true;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  // Each simdgroup writes a run of whole words, a ballot of 32 consecutive
  // scores each. Unless every score equal to the threshold is taken, a pass
  // first counts each run's, so that the earliest are.
  const uint per = (words + kSimdgroups - 1) / kSimdgroups;
  const uint w0 = min(sg * per, words), w1 = min(w0 + per, words);
  uint before = 0;
  if (!all) {
    uint equal = 0;
    for (uint w = w0; w < w1; ++w) {
      const uint b = w * 32 + lane;
      equal += b < complete && (as_type<uint>(s[b]) & prefix_mask) == prefix ? 1u : 0u;
    }
    equal = simd_sum(equal);
    if (lane == 0) x.simd_counts[sg] = equal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint g = 0; g < sg; ++g) before += x.simd_counts[g];
  }
  for (uint w = w0; w < w1; ++w) {
    const uint b = w * 32 + lane;
    const uint v = b < complete ? as_type<uint>(s[b]) & prefix_mask : 0u;
    const bool equal = b < complete && v == prefix;
    const uint equals = uint(static_cast<simd_vote::vote_t>(simd_ballot(equal)));
    const bool take =
        (b < complete && v > prefix) || (equal && (all || before + popcount(equals & ((1u << lane) - 1u)) < wanted));
    uint word = uint(static_cast<simd_vote::vote_t>(simd_ballot(take)));
    if (w == complete / 32) word |= 1u << (complete % 32);
    if (lane == 0) bits[w] = word;
    before += popcount(equals);
  }
}

// A threadgroup per row of a prompt sequence's batch.
kernel void block_indexer_select(device const float *scores [[buffer(0)]],
                                 device uint *mask [[buffer(1)]],
                                 constant BlockIndexerSequenceParams &p [[buffer(2)]],
                                 uint row [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup IndexerSelectScratch scratch;
  if (row >= p.rows) return;
  const uint complete = (p.first_position + p.row_offset + row + 1) / kBlock;
  indexer_select_row(scores + ulong(row) * p.score_stride, complete,
                     min(p.mask_words, (complete + BLOCK_INDEXER_TILE_SLACK) / 32 + 1),
                     mask + (ulong(p.row_offset) + row) * p.mask_words, p.top_blocks, scratch, tid, lane, sg);
}

// The same for a verify lane's rows on the device, a row at its anchor's
// position plus its depth. Its K/V sit at the slots of the lane's rows from
// the anchor's (metal/abi/VerifyTree.h), so its bitmap names the blocks of
// slots it reads: below the anchor's block the blocks it attends, and from
// that block on the blocks of the slots of its path's rows in blocks it
// attends, which it writes as its row mask (a bit per row of its lane), and,
// as a chain's do, the words the tiles that hold it list from, by its slot.
// The anchor's block holds the slots of the lane's first rows, at positions
// in it whatever their depths, so its bit is the block's, as below it.
kernel void block_indexer_select_tree(device const float *scores [[buffer(0)]],
                                      device const SplashTreeRow *tree [[buffer(1)]],
                                      device const SplashLaneRows *lane_rows [[buffer(2)]],
                                      device uint *mask [[buffer(3)]],
                                      device uint *row_masks [[buffer(4)]],
                                      constant BlockIndexerTreeParams &p [[buffer(5)]],
                                      uint2 group [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup IndexerSelectScratch scratch;
  const uint batch = group.y;
  if (!indexer_lane(batch, p.lanes)) return;
  const SplashLaneRows rows = lane_rows[batch];
  if (group.x >= rows.rows) return;
  const uint row = rows.first + group.x, anchor = p.first_position[batch], slot = anchor + group.x;
  const SplashTreeRow place = tree[row];
  const uint words = min(p.mask_words, ((slot + 1) / kBlock + BLOCK_INDEXER_TILE_SLACK) / 32 + 1);
  device uint *bits = mask + ulong(row) * p.mask_words;
  indexer_select_row(scores + ulong(row) * p.score_stride, (anchor + place.depth + 1) / kBlock, words, bits,
                     p.top_blocks, scratch, tid, lane, sg);
  threadgroup_barrier(mem_flags::mem_device);
  if (tid) return;
  uint attended = 0, depth = 0;
  for (uint rest = place.ancestors; rest; rest &= rest - 1, ++depth) {
    const uint block = (anchor + depth) / kBlock;
    if ((bits[block / 32] >> (block % 32)) & 1u) attended |= 1u << ctz(rest);
  }
  row_masks[row] = attended;
  const uint first = anchor / kBlock;
  for (uint w = first / 32; w < min(words, (slot + 1) / kBlock / 32 + 1); ++w)
    bits[w] &= w == first / 32 ? (1u << (first % 32)) - 1u : 0u;
  for (uint rest = attended; rest; rest &= rest - 1) {
    const uint block = (anchor + ctz(rest)) / kBlock;
    bits[block / 32] |= 1u << (block % 32);
  }
}
