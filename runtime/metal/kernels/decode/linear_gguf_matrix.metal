// Decode projections of 3 to 64 rows (ops::LinearTile::GgufMatrix): the column tile's grid, a threadgroup of
// GGUF_COLUMN_SPLITS simdgroups along K over GGUF_COLUMN_COLUMNS columns of one K partition (grid.y), whose
// simdgroups run matmul2d on 16-row fragments with the weights decoded into registers (kernels/common/
// gguf_matrix_tile.h), in the format its tensor holds at run time (fused_formats, kernels/common/gguf_segments.h).
// The staged tile stages each 32-input step in threadgroup memory behind a barrier; the matrix tile streams the planes
// as the column tile does and keeps every simdgroup's chain to its share of K.
//
// After K, each fi's sums meet in threadgroup memory and fold in simdgroup order, so a value depends on its K
// partitions alone, not on the other columns or rows. Unsplit, the threadgroup stores it as the tiles do (kernels/
// common/gguf_tile.h): bf16, or fp32 (the plain epilogue's logits), plus the residual, bf16(v) * silu(gate) (_g, the
// up pass of a gate/up pair), or a hyper-connection mix's low step of v (_l); split, it stores its fp32 partials
// [split][row][destination column] and the last partition to arrive adds them in partition order
// (kernels/common/split_reduce.h).
#pragma clang fp reassociate(off)
#include "metal/abi/Gguf.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/gguf_matrix_tile.h"
#include "metal/kernels/common/gguf_segments.h"
#include "metal/kernels/common/gguf_tile.h"
#include "metal/kernels/common/split_reduce.h"

namespace gguf_matrix {

// A tensor's planes, bound in slots (w0, w1, meta).
struct Planes {
  device uchar *w0, *w1, *meta;
};

// A threadgroup's memory: the codebook formats' pair table, each simdgroup's sums of one fragment, and the split's
// arrival. (Folding them in two rounds through half of it, the upper simdgroups' sums added into the lower ones'
// first, took 6% more time over Inkling-2-Mini's k, o and k|v at 3 to 16 rows on a 12-core M6.)
template <ushort FragRows = kMatrixFragmentRows> struct Shared {
  half2 table[kQuantPairTableEntries];
  float parts[GGUF_COLUMN_SPLITS][FragRows][GGUF_COLUMN_COLUMNS];
  uint arrival;
};

template <GgufEpilogue Ep, ushort Fragments, class Out, ushort FragRows = kMatrixFragmentRows>
inline void project(device const bfloat *input, Planes planes, device const bfloat *aux, device Out *output,
                    device coherent(device) float *partials, device atomic_uint *counters, const GgufColumnParams p,
                    uint tile, uint split, uint rows_group, uint sg, uint lane, threadgroup Shared<FragRows> &shared) {
  constexpr uint kOutputs = uint(FragRows) * GGUF_COLUMN_COLUMNS / GGUF_COLUMN_THREADS;
  const uint tid = sg * 32 + lane, K = p.input_size, groups = K / 32;
  // The row group's rows: [row0, row0 + live) of the plan's, Fragments fragments' worth each.
  constexpr uint kGroupRows = uint(Fragments) * FragRows;
  const uint row0 = rows_group * kGroupRows, live = min(p.rows - row0, kGroupRows);
  // The partition's groups, simdgroup s taking every GGUF_COLUMN_SPLITS-th from its s-th: the threadgroup's
  // simdgroups read adjacent groups at once, one stream of the planes a threadgroup rather than one a simdgroup.
  const uint begin = split * groups / p.splits, end = (split + 1) * groups / p.splits;
  const uint column0 = tile * GGUF_COLUMN_COLUMNS, destination0 = p.out_offset + column0;
  const auto at = [&](uint row, uint column) { return ulong(row) * p.out_stride + destination0 + column; };
  const auto partial = [&](uint s, uint row, uint column) {
    return (ulong(s) * p.rows + row) * p.out_stride + destination0 + column;
  };
  float own[Fragments][kOutputs];
  fused_formats()(p.format, [&](auto f) {
    typedef decltype(f) F;
    quant_pair_table<F>(shared.table, tid, GGUF_COLUMN_THREADS);
    matrix_sums<F, Fragments, FragRows>(
        input + ulong(row0) * K, K, planes.w0, planes.w1, planes.meta, column0, begin + sg, end, GGUF_COLUMN_SPLITS,
        shared.table, ushort(lane), [&](ushort fi, auto elements) __attribute__((always_inline)) {
          // The fragment's live rows, which alone meet: a plan's rows past them are padding.
          const uint first = uint(fi) * FragRows,
                     rows = live > first ? min(live - first, uint(FragRows)) : 0;
          threadgroup_barrier(mem_flags::mem_threadgroup);
          elements([&](uint row, uint column, float v) __attribute__((always_inline)) {
            if (row < rows) shared.parts[sg][row][column] = v;
          });
          threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
          for (uint o = 0; o < kOutputs; ++o) {
            const uint index = tid + o * GGUF_COLUMN_THREADS, row = index / GGUF_COLUMN_COLUMNS,
                       column = index % GGUF_COLUMN_COLUMNS, r = row0 + first + row;
            if (row >= rows) continue;
            float total = 0.0f;
            for (uint s = 0; s < GGUF_COLUMN_SPLITS; ++s) total += shared.parts[s][row][column];
            own[fi][o] = total;
            if (p.splits > 1) partials[partial(split, r, column)] = total;
            else output[at(r, column)] = gguf_epilogue<Ep, Out>(total, aux, at(r, column));
          }
        });
  });
  if (p.splits == 1) return;
  // One counter per 32 destination columns of each row group.
  device atomic_uint *counter =
      counters + rows_group * (p.out_stride / GGUF_COLUMN_COLUMNS) + destination0 / GGUF_COLUMN_COLUMNS;
  if (!split_arrive_last(counter, p.splits, tid, &shared.arrival)) return;
#pragma unroll
  for (ushort fi = 0; fi < Fragments; ++fi)
#pragma unroll
    for (uint o = 0; o < kOutputs; ++o) {
      const uint index = tid + o * GGUF_COLUMN_THREADS, row = index / GGUF_COLUMN_COLUMNS,
                 column = index % GGUF_COLUMN_COLUMNS, r = row0 + fi * FragRows + row;
      if (r >= row0 + live) continue;
      const float total =
          split_sum(own[fi][o], split, p.splits, [&](uint s) { return partials[partial(s, r, column)]; });
      output[at(r, column)] = gguf_epilogue<Ep, Out>(total, aux, at(r, column));
    }
  split_release(counter, tid);
}

// Fused hyper.up (rank -> 4 * hidden) + hyper_connection_mix in decode: eliminates the 81 hyper_connection_mix
// dispatches and the [rows, 4 * hidden] gate tensor DRAM round-trip, keeping input [rows, rank] hot in L1 across
// all 4 streams. Grid: (row groups, 1, hidden / 32), 256 threads.
template <ushort Fragments, ushort FragRows = kMatrixFragmentRows>
inline void project_hmix(device const bfloat *input, Planes planes, device const bfloat *normalized,
                         device bfloat *output, const GgufColumnParams p, uint tile, uint rows_group, uint sg,
                         uint lane, threadgroup Shared<FragRows> &shared) {
  constexpr uint kOutputs = uint(FragRows) * GGUF_COLUMN_COLUMNS / GGUF_COLUMN_THREADS;
  const uint tid = sg * 32u + lane, K = p.input_size, groups = K / 32u, hidden = p.out_stride;
  constexpr uint kGroupRows = uint(Fragments) * FragRows;
  const uint row0 = rows_group * kGroupRows, live = min(p.rows - row0, kGroupRows);
  const uint col0 = tile * GGUF_COLUMN_COLUMNS;
  float mix_sum[Fragments][kOutputs];
#pragma unroll
  for (ushort fi = 0; fi < Fragments; ++fi)
#pragma unroll
    for (uint o = 0; o < kOutputs; ++o) mix_sum[fi][o] = 0.0f;
  fused_formats()(p.format, [&](auto f) {
    typedef decltype(f) F;
    quant_pair_table<F>(shared.table, tid, GGUF_COLUMN_THREADS);
    for (uint stream = 0u; stream < 4u; ++stream) {
      const uint column0 = stream * hidden + col0;
      matrix_sums<F, Fragments, FragRows>(
          input + ulong(row0) * K, K, planes.w0, planes.w1, planes.meta, column0, sg, groups, GGUF_COLUMN_SPLITS,
          shared.table, ushort(lane), [&](ushort fi, auto elements) __attribute__((always_inline)) {
            const uint first = uint(fi) * FragRows,
                       rows = live > first ? min(live - first, uint(FragRows)) : 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            elements([&](uint row, uint column, float v) __attribute__((always_inline)) {
              if (row < rows) shared.parts[sg][row][column] = v;
            });
            threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
            for (uint o = 0; o < kOutputs; ++o) {
              const uint index = tid + o * GGUF_COLUMN_THREADS, row = index / GGUF_COLUMN_COLUMNS,
                         column = index % GGUF_COLUMN_COLUMNS, r = row0 + first + row;
              if (row >= rows) continue;
              float total = 0.0f;
              for (uint s = 0; s < GGUF_COLUMN_SPLITS; ++s) total += shared.parts[s][row][column];
              const ulong norm_at = ulong(r) * (4u * hidden) + ulong(stream) * hidden + col0 + column;
              mix_sum[fi][o] += float(normalized[norm_at]) * splash_sigmoid(float(bfloat(total)));
            }
          });
    }
  });
#pragma unroll
  for (ushort fi = 0; fi < Fragments; ++fi) {
    const uint first = uint(fi) * FragRows,
               rows = live > first ? min(live - first, uint(FragRows)) : 0u;
#pragma unroll
    for (uint o = 0; o < kOutputs; ++o) {
      const uint index = tid + o * GGUF_COLUMN_THREADS, row = index / GGUF_COLUMN_COLUMNS,
                 column = index % GGUF_COLUMN_COLUMNS, r = row0 + first + row;
      if (row >= rows) continue;
      output[ulong(r) * hidden + col0 + column] = bfloat(mix_sum[fi][o] * 0.25f);
    }
  }
}

// Weight-shared wide decode tile for large-N vocabulary heads (65..512 rows, 32 columns per threadgroup):
// 8 simdgroups along M x 1 along N, cooperatively staging 32 cols x 64 K once per 64-K step into an 8 KiB
// double-buffered threadgroup stage (direct bfloat for FmtBF16/FmtBF1664, half for quantized formats).
// Keeps accumulator register pressure low (16 floats/thread for m128, 32 for m256) while reading lm_head weights
// from DRAM once for up to 256 rows.
struct WideShared {
  half2 table[kQuantPairTableEntries];
  half stage[2 * GGUF_COLUMN_COLUMNS * GGUF_PREFILL_STEP];
};

template <class WType, class F, GgufEpilogue Ep, ushort RowsPerSG, ushort NumSGs, class Out>
inline void wide_run(device const bfloat *input, Planes planes, device const bfloat *aux, device Out *output,
                     const GgufColumnParams p, uint tile, uint rows_group, uint sg, uint lane,
                     threadgroup WideShared &shared) {
  static_assert(RowsPerSG == 16 || RowsPerSG == 32, "wide_run supports 16 or 32 rows per simdgroup");
  static_assert(NumSGs == 4 || NumSGs == 8, "wide_run supports 4 or 8 simdgroups");
  const uint tid = sg * 32u + lane, K = p.input_size;
  constexpr uint kTileRows = uint(NumSGs) * RowsPerSG;
  constexpr uint kStageElems = GGUF_COLUMN_COLUMNS * GGUF_PREFILL_STEP;
  constexpr bool kDirectBf16 = is_same<WType, bfloat>::value;
  const uint row0 = rows_group * kTileRows;
  const uint live = p.rows > row0 ? min(p.rows - row0, kTileRows) : 0u;
  const uint sg_row0 = sg * RowsPerSG;
  const uint column0 = tile * GGUF_COLUMN_COLUMNS, destination0 = p.out_offset + column0;

  if constexpr (kDirectBf16) {
    // Zero-stage direct-device bfloat x bfloat NAX on linear plane0 [N/64][G][64][32]:
    // eliminates TGEM staging, K-loop barriers, and meta reads for BF16/BF1664 vocabulary heads.
    if (sg_row0 >= live) return;
    const uint groups = K / 32u;
    const uint plane_tile = column0 / QUANT_TILE_ROWS, col_half = column0 % QUANT_TILE_ROWS;
    device bfloat *tw = reinterpret_cast<device bfloat *>(planes.w0) +
                        (ulong(plane_tile) * groups * QUANT_TILE_ROWS + col_half) * 32u;
    device bfloat *rows_base = const_cast<device bfloat *>(input + ulong(row0) * K);
    const array<int, 2> a_strides{1, int(K)};
    const auto a_step32 = [&](uint k_off, ushort fi) __attribute__((always_inline)) {
      return tensor(rows_base + ulong(sg_row0 + uint(fi) * kMatrixFragmentRows) * K + k_off,
                    extents<int, 32, kMatrixFragmentRows>(), a_strides);
    };
    constexpr auto desc32 = matmul2d_descriptor(kMatrixFragmentRows, GGUF_COLUMN_COLUMNS, 32, false, true,
                                                false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc32, execution_simdgroup> op32;
    auto a0 = a_step32(0u, 0);
    auto b0 = tensor(tw, extents<int, 32, GGUF_COLUMN_COLUMNS>(), array<int, 2>{1, 32});
    auto s0 = op32.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    auto s1 = op32.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
#pragma unroll
    for (ushort e = 0; e < s0.get_capacity(); ++e) s0[e] = 0.0f;
    if constexpr (RowsPerSG == 32) {
#pragma unroll
      for (ushort e = 0; e < s1.get_capacity(); ++e) s1[e] = 0.0f;
    }
    const bool run1 = (RowsPerSG == 32) && (sg_row0 + kMatrixFragmentRows < live);
    const auto run_group = [&](uint g) __attribute__((always_inline)) {
      auto b = tensor(tw + ulong(g) * QUANT_TILE_ROWS * 32u, extents<int, 32, GGUF_COLUMN_COLUMNS>(),
                      array<int, 2>{1, 32});
      auto as0 = a_step32(g * 32u, 0);
      op32.run(as0, b, s0);
      if constexpr (RowsPerSG == 32) {
        if (run1) {
          auto as1 = a_step32(g * 32u, 1);
          op32.run(as1, b, s1);
        }
      }
    };
    uint g = 0u;
    for (; g + 1u < groups; g += 2u) {
      run_group(g);
      run_group(g + 1u);
    }
    if (g < groups) run_group(g);
    const auto store_bf = [&](ushort fi, thread auto &sums) __attribute__((always_inline)) {
      const uint base_r = sg_row0 + uint(fi) * kMatrixFragmentRows;
      if (base_r >= live) return;
#pragma unroll
      for (ushort i = 0; i < sums.get_capacity(); ++i) {
        if (!sums.is_valid_element(i)) continue;
        const auto idx = sums.get_multidimensional_index(i);
        const uint local_r = base_r + uint(idx[1]);
        if (local_r < live) {
          const ulong o = ulong(row0 + local_r) * p.out_stride + destination0 + uint(idx[0]);
          output[o] = gguf_epilogue<Ep, Out>(float(sums[i]), aux, o);
        }
      }
    };
    store_bf(0, s0);
    if constexpr (RowsPerSG == 32) {
      if (run1) store_bf(1, s1);
    }
    return;
  }

  threadgroup WType *stage_ptr = reinterpret_cast<threadgroup WType *>(shared.stage);
  constexpr auto desc = matmul2d_descriptor(kMatrixFragmentRows, GGUF_COLUMN_COLUMNS, GGUF_PREFILL_STEP, false, true,
                                            false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  device bfloat *rows_base = const_cast<device bfloat *>(input + ulong(row0) * K);
  const array<int, 2> a_strides{1, int(K)};
  const auto a_step = [&](uint k_off, ushort fi) __attribute__((always_inline)) {
    return tensor(rows_base + ulong(sg_row0 + uint(fi) * kMatrixFragmentRows) * K + k_off,
                  extents<int, GGUF_PREFILL_STEP, kMatrixFragmentRows>(), a_strides);
  };
  tensor<threadgroup WType, dextents<int, 2>, tensor_inline> bt0(
      stage_ptr, dextents<int, 2>{GGUF_PREFILL_STEP, GGUF_COLUMN_COLUMNS}, array<int, 2>{1, GGUF_PREFILL_STEP});
  tensor<threadgroup WType, dextents<int, 2>, tensor_inline> bt1(
      stage_ptr + kStageElems, dextents<int, 2>{GGUF_PREFILL_STEP, GGUF_COLUMN_COLUMNS},
      array<int, 2>{1, GGUF_PREFILL_STEP});
  auto b0 = bt0.template slice<GGUF_PREFILL_STEP, GGUF_COLUMN_COLUMNS>(0, 0);
  auto b1 = bt1.template slice<GGUF_PREFILL_STEP, GGUF_COLUMN_COLUMNS>(0, 0);
  auto a0 = a_step(0, 0);
  auto s0 = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
  auto s1 = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
#pragma unroll
  for (ushort e = 0; e < s0.get_capacity(); ++e) s0[e] = 0.0f;
  if constexpr (RowsPerSG == 32) {
#pragma unroll
    for (ushort e = 0; e < s1.get_capacity(); ++e) s1[e] = 0.0f;
  }

  const uint col = tid & 31u, chunk = (tid >> 5u) & 3u;
  const uint groups = K / 32u, steps = K / GGUF_PREFILL_STEP, units = groups / F::MetaGroups;
  const uint plane_tile = column0 / QUANT_TILE_ROWS, plane_row = (column0 % QUANT_TILE_ROWS) + col;
  device uchar *c0 = planes.w0 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P0;
  device uchar *c1 = planes.w1 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P1;
  device uchar *cm = planes.meta + (ulong(plane_tile) * units * QUANT_TILE_ROWS + plane_row) * F::MetaBytes;
  const bool run0 = sg_row0 < live;
  const bool run1 = (RowsPerSG == 32) && (sg_row0 + kMatrixFragmentRows < live);
  const auto stage_chunk = [&](threadgroup WType *dst, uint g, typename F::Chunk q, typename F::Meta m)
                               __attribute__((always_inline)) {
    if constexpr (kDirectBf16) {
      const float scale = float(m);
      if (scale == 1.0f) {
        *((threadgroup uint2 *)(dst + 4u * chunk)) = q.xy;
        *((threadgroup uint2 *)(dst + 16u + 4u * chunk)) = q.zw;
      } else {
        *((threadgroup bfloat4 *)(dst + 4u * chunk)) = bfloat4(float4(as_type<bfloat4>(q.xy)) * scale);
        *((threadgroup bfloat4 *)(dst + 16u + 4u * chunk)) = bfloat4(float4(as_type<bfloat4>(q.zw)) * scale);
      }
    } else {
      QuantCoef k;
      if constexpr (F::ScaleInChunk) k = F::coef(m, q);
      else k = F::coef(m, ushort(g % F::MetaGroups));
      half4 lo, hi;
      dequant_chunk<F>(q, k, shared.table, lo, hi);
      *((threadgroup half4 *)(dst + 4u * chunk)) = lo;
      *((threadgroup half4 *)(dst + 16u + 4u * chunk)) = hi;
    }
  };
  if constexpr (NumSGs == 4) {
    typename F::Chunk q0{}, q1{};
    typename F::Meta m0{}, m1{};
    if (steps > 0u) {
      q0 = F::loadChunk(c0, c1, chunk);
      m0 = F::loadMeta(cm);
      q1 = F::loadChunk(c0 + ulong(QUANT_TILE_ROWS) * F::P0, c1 + ulong(QUANT_TILE_ROWS) * F::P1, chunk);
      if constexpr (F::MetaGroups > 1u) m1 = m0;
      else m1 = F::loadMeta(cm + ulong(QUANT_TILE_ROWS) * F::MetaBytes);
    }
    for (uint st = 0u; st < steps; ++st) {
      const uint buf = st & 1u;
      threadgroup WType *dst_base = stage_ptr + buf * kStageElems + col * GGUF_PREFILL_STEP;
      const uint g0 = st * 2u, g1 = g0 + 1u;
      stage_chunk(dst_base, g0, q0, m0);
      stage_chunk(dst_base + 32u, g1, q1, m1);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (st + 1u < steps) {
        const uint ng0 = (st + 1u) * 2u, ng1 = ng0 + 1u;
        q0 = F::loadChunk(c0 + ulong(ng0) * QUANT_TILE_ROWS * F::P0, c1 + ulong(ng0) * QUANT_TILE_ROWS * F::P1, chunk);
        if (ng0 / F::MetaGroups != g1 / F::MetaGroups)
          m0 = F::loadMeta(cm + ulong(ng0 / F::MetaGroups) * QUANT_TILE_ROWS * F::MetaBytes);
        else
          m0 = m1;
        q1 = F::loadChunk(c0 + ulong(ng1) * QUANT_TILE_ROWS * F::P0, c1 + ulong(ng1) * QUANT_TILE_ROWS * F::P1, chunk);
        if constexpr (F::MetaGroups > 1u) m1 = m0;
        else m1 = F::loadMeta(cm + ulong(ng1) * QUANT_TILE_ROWS * F::MetaBytes);
      }
      if (run0) {
        auto a_slice = a_step(st * GGUF_PREFILL_STEP, 0);
        if (buf) op.run(a_slice, b1, s0);
        else op.run(a_slice, b0, s0);
      }
    }
  } else {
    const uint gi = tid >> 7u;
    typename F::Chunk q{};
    typename F::Meta m{};
    if (steps > 0u) {
      const uint g0 = gi;
      q = F::loadChunk(c0 + ulong(g0) * QUANT_TILE_ROWS * F::P0, c1 + ulong(g0) * QUANT_TILE_ROWS * F::P1, chunk);
      m = F::loadMeta(cm + ulong(g0 / F::MetaGroups) * QUANT_TILE_ROWS * F::MetaBytes);
    }
    for (uint st = 0u; st < steps; ++st) {
      const uint g = st * 2u + gi;
      const uint buf = st & 1u;
      threadgroup WType *dst = stage_ptr + buf * kStageElems + col * GGUF_PREFILL_STEP + gi * 32u;
      stage_chunk(dst, g, q, m);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (st + 1u < steps) {
        const uint ng = (st + 1u) * 2u + gi;
        q = F::loadChunk(c0 + ulong(ng) * QUANT_TILE_ROWS * F::P0, c1 + ulong(ng) * QUANT_TILE_ROWS * F::P1, chunk);
        if (ng / F::MetaGroups != g / F::MetaGroups)
          m = F::loadMeta(cm + ulong(ng / F::MetaGroups) * QUANT_TILE_ROWS * F::MetaBytes);
      }
      if (run0) {
        auto a_slice = a_step(st * GGUF_PREFILL_STEP, 0);
        if (buf) op.run(a_slice, b1, s0);
        else op.run(a_slice, b0, s0);
      }
      if constexpr (RowsPerSG == 32) {
        if (run1) {
          auto a_slice = a_step(st * GGUF_PREFILL_STEP, 1);
          if (buf) op.run(a_slice, b1, s1);
          else op.run(a_slice, b0, s1);
        }
      }
    }
  }

  const auto store_frag = [&](ushort fi, thread auto &sums) __attribute__((always_inline)) {
    const uint base_r = sg_row0 + uint(fi) * kMatrixFragmentRows;
    if (base_r >= live) return;
#pragma unroll
    for (ushort i = 0; i < sums.get_capacity(); ++i) {
      if (!sums.is_valid_element(i)) continue;
      const auto idx = sums.get_multidimensional_index(i);
      const uint local_r = base_r + uint(idx[1]);
      if (local_r < live) {
        const ulong o = ulong(row0 + local_r) * p.out_stride + destination0 + uint(idx[0]);
        output[o] = gguf_epilogue<Ep, Out>(float(sums[i]), aux, o);
      }
    }
  };
  if (run0) store_frag(0, s0);
  if constexpr (RowsPerSG == 32) {
    if (run1) store_frag(1, s1);
  }
}

template <GgufEpilogue Ep, ushort RowsPerSG, ushort NumSGs, class Out>
inline void project_wide(device const bfloat *input, Planes planes, device const bfloat *aux, device Out *output,
                         const GgufColumnParams p, uint tile, uint rows_group, uint sg, uint lane,
                         threadgroup WideShared &shared) {
  const uint tid = sg * 32u + lane;
  fused_formats()(p.format, [&](auto f) {
    typedef decltype(f) F;
    quant_pair_table<F>(shared.table, tid, uint(NumSGs) * 32u);
    if constexpr (is_same<F, FmtBF16>::value || is_same<F, FmtBF1664>::value) {
      wide_run<bfloat, F, Ep, RowsPerSG, NumSGs, Out>(input, planes, aux, output, p, tile, rows_group, sg, lane,
                                                      shared);
    } else {
      wide_run<half, F, Ep, RowsPerSG, NumSGs, Out>(input, planes, aux, output, p, tile, rows_group, sg, lane, shared);
    }
  });
}

} // namespace gguf_matrix

// Grid (the tensor's columns / GGUF_COLUMN_COLUMNS, K partitions, row groups), GGUF_COLUMN_THREADS threads; a row
// group holds up to 16 F rows (F fragments: _m16, _m32, _m48, _m64), and the input buffer holds as many a row group
// (ops::matrixRowGroups: a decode step of 65 to 128 rows runs two). Bindings: input, the
// tensor's planes (w0, w1, meta), output; then the residual (_r) or the gate scratch (_g), none for _a and _l; then the
// split partials and counters (any buffer when unsplit) and GgufColumnParams.
#define GGUF_MATRIX_ARGS                                                                                       \
  device const bfloat *input [[buffer(0)]], device uchar *w0 [[buffer(1)]], device uchar *w1 [[buffer(2)]],   \
      device uchar *meta [[buffer(3)]]
#define GGUF_MATRIX_SPLIT_ARGS(i)                                                                              \
  device coherent(device) float *partials [[buffer(i)]], device atomic_uint *counters [[buffer(i + 1)]]
#define GGUF_MATRIX_THREAD_ARGS                                                                                \
  uint3 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],                    \
      uint lane [[thread_index_in_simdgroup]]
#define GGUF_MATRIX_PLAIN(Name, Ep, Out, F, FR)                                                                \
  kernel void Name(GGUF_MATRIX_ARGS, device Out *output [[buffer(4)]], GGUF_MATRIX_SPLIT_ARGS(5),              \
                   constant GgufColumnParams &p [[buffer(7)]], GGUF_MATRIX_THREAD_ARGS) {                      \
    threadgroup gguf_matrix::Shared<FR> shared;                                                                \
    gguf_matrix::project<Ep, F, Out, FR>(input, {w0, w1, meta}, input, output, partials, counters, p, group.z, \
                                         group.y, group.x, sg, lane, shared);                                  \
  }
#define GGUF_MATRIX_AUX(Name, Ep, F, FR)                                                                       \
  kernel void Name(GGUF_MATRIX_ARGS, device bfloat *output [[buffer(4)]], device const bfloat *aux [[buffer(5)]], \
                   GGUF_MATRIX_SPLIT_ARGS(6), constant GgufColumnParams &p [[buffer(8)]], GGUF_MATRIX_THREAD_ARGS) { \
    threadgroup gguf_matrix::Shared<FR> shared;                                                                \
    gguf_matrix::project<Ep, F, bfloat, FR>(input, {w0, w1, meta}, aux, output, partials, counters, p, group.z,\
                                            group.y, group.x, sg, lane, shared);                               \
  }
// A fused projection's segments in one dispatch (kernels/common/gguf_segments.h), as gguf_column_fused runs them:
// the threadgroup's columns pick their segment, whose planes and format they decode as the segment's own dispatch
// does. Grid (row groups, K partitions, the segments' columns / GGUF_COLUMN_COLUMNS). Bindings: input, the segments'
// planes, output, the split partials and counters; then GgufColumnFusedParams.
#define GGUF_MATRIX_FUSED(Name, F, FR)                                                                         \
  kernel void Name(device const bfloat *input [[buffer(0)]], GGUF_SEGMENTS, device bfloat *output [[buffer(10)]], \
                   GGUF_MATRIX_SPLIT_ARGS(11), constant GgufColumnFusedParams &p [[buffer(13)]],               \
                   GGUF_MATRIX_THREAD_ARGS) {                                                                  \
    threadgroup gguf_matrix::Shared<FR> shared;                                                                \
    GGUF_SEGMENT_OF(group.z, p.cols, GGUF_COLUMN_COLUMNS);                                                     \
    const GgufColumnParams segment{p.rows, p.input_size, p.out_stride, p.offset[s], p.fmt[s], p.splits};      \
    gguf_matrix::project<EpNone, F, bfloat, FR>(input, {w0, w1, meta}, input, output, partials, counters,      \
                                                segment, local, group.y, group.x, sg, lane, shared);           \
  }
#define GGUF_MATRIX_HMIX(Name, F, FR)                                                                          \
  kernel void Name(GGUF_MATRIX_ARGS, device bfloat *output [[buffer(4)]],                                      \
                   device const bfloat *normalized [[buffer(5)]], constant GgufColumnParams &p [[buffer(6)]],  \
                   GGUF_MATRIX_THREAD_ARGS) {                                                                  \
    threadgroup gguf_matrix::Shared<FR> shared;                                                                \
    gguf_matrix::project_hmix<F, FR>(input, {w0, w1, meta}, normalized, output, p, group.z, group.x, sg, lane, \
                                     shared);                                                                  \
  }
#define GGUF_MATRIX_ROWS_FR(F, R, FR)                                                                          \
  GGUF_MATRIX_PLAIN(gguf_matrix_a_m##R, EpNone, bfloat, F, FR)                                                 \
  GGUF_MATRIX_PLAIN(gguf_matrix_a_f32_m##R, EpNone, float, F, FR)                                              \
  GGUF_MATRIX_PLAIN(gguf_matrix_l_m##R, EpHyperLow, bfloat, F, FR)                                             \
  GGUF_MATRIX_AUX(gguf_matrix_r_m##R, EpResidual, F, FR)                                                       \
  GGUF_MATRIX_AUX(gguf_matrix_g_m##R, EpUpWithGate, F, FR)                                                     \
  GGUF_MATRIX_HMIX(gguf_matrix_hmix_m##R, F, FR)                                                               \
  GGUF_MATRIX_FUSED(gguf_matrix_fused_m##R, F, FR)
GGUF_MATRIX_ROWS_FR(1, 8, 8)
GGUF_MATRIX_ROWS_FR(1, 16, 16)
GGUF_MATRIX_ROWS_FR(2, 32, 16)
GGUF_MATRIX_ROWS_FR(3, 48, 16)
GGUF_MATRIX_ROWS_FR(4, 64, 16)
#define GGUF_WIDE_HEAD(Name, RowsPerSG, NumSGs)                                                                \
  kernel void Name(GGUF_MATRIX_ARGS, device float *output [[buffer(4)]], GGUF_MATRIX_SPLIT_ARGS(5),            \
                   constant GgufColumnParams &p [[buffer(7)]], GGUF_MATRIX_THREAD_ARGS) {                      \
    (void)partials; (void)counters;                                                                            \
    threadgroup gguf_matrix::WideShared shared;                                                                \
    gguf_matrix::project_wide<EpNone, RowsPerSG, NumSGs, float>(input, {w0, w1, meta}, input, output, p,       \
                                                                group.z, group.x, sg, lane, shared);           \
  }
GGUF_WIDE_HEAD(gguf_wide_a_f32_m64, 16, 4)
GGUF_WIDE_HEAD(gguf_wide_a_f32_m128, 16, 8)
GGUF_WIDE_HEAD(gguf_wide_a_f32_m256, 32, 8)
#undef GGUF_WIDE_HEAD
#undef GGUF_MATRIX_ROWS_FR
#undef GGUF_MATRIX_HMIX
#undef GGUF_MATRIX_FUSED
#undef GGUF_MATRIX_AUX
#undef GGUF_MATRIX_PLAIN
#undef GGUF_MATRIX_THREAD_ARGS
#undef GGUF_MATRIX_SPLIT_ARGS
#undef GGUF_MATRIX_ARGS
#undef GGUF_SEGMENT_OF
#undef GGUF_SEGMENT_PLANE
#undef GGUF_SEGMENT_INDEX
#undef GGUF_SEGMENTS
#undef GGUF_SEGMENT
