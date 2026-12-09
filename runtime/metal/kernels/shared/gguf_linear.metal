// GGUF quantized GEMMs (K-quants, i-quants, Q8_0) for Apple9 and Apple10.
// Decode weights with FP32 group coefficients, then round once to the half tile,
// matching llama.cpp Metal dequantize.h / mul_mm.metal (MIT notice in THIRD_PARTY_NOTICES). Keep activations BF16.
// Weight planes and meta in the MDGG0001 layout (metal/abi/QuantFormat.h), decoded by kernels/common/quant_formats.h.
// Activations bf16 [rows][K]; weights staged as fp16 in threadgroup memory; fp32 accumulation; bf16 output (fp32 from
// the _a_f32 instances, the logits). Rotated PQ2_0 decode also runs in int8 activations (gguf_decode_int8_*, below):
// int8 codes, int32 accumulation per 128-input block.
// Keep the source order of float operations, which Metal's default fast math lets the compiler reassociate. Set
// before the includes, so it also holds for the shared format and reduction code compiled here.
#pragma clang fp reassociate(off)
#include "metal/abi/DenseLinear.h"
#include "metal/kernels/common/dense_epilogue.h"
#include "metal/kernels/common/gguf_segments.h"
#include "metal/kernels/common/gguf_staged_tile.h"
#include "metal/kernels/common/split_reduce.h"

// A tile's sums over every K partition, handed to store(row, column, sum). One partition stores its own; more publish
// fp32 partials [split][Rows][destination column] (kernels/common/split_reduce.h) and the last arriving partition adds
// them in split order. `column0` is the simdgroup's first destination column, `counter` its threadgroup's (one per 64
// destination columns: the segments of a projection never share one).
template <ushort Rows, class Acc, class Store>
inline void gguf_store_sums(thread Acc &acc, uint splits, uint split, device coherent(device) float *partials,
                            device atomic_uint *counter, uint stride, uint column0, uint thread_index,
                            threadgroup uint *arrival, Store store) {
  if (splits == 1) { gguf_elements(acc, store); return; }
  const auto at = [&](uint s, uint row, uint column) { return (ulong(s) * Rows + row) * stride + column0 + column; };
  gguf_elements(acc, [&](uint row, uint column, float v) { partials[at(split, row, column)] = v; });
  if (!split_arrive_last(counter, splits, thread_index, arrival)) return;
  gguf_elements(acc, [&](uint row, uint column, float v) {
    store(row, column, split_sum(v, split, splits, [&](uint s) { return partials[at(s, row, column)]; }));
  });
  split_release(counter, thread_index);
}
// A gate/up pair's sums over every K partition, stored as bf16(up) * silu(bf16(gate)). One partition stores its own;
// more publish fp32 partials [split][Rows][2 * stride], the gate's columns then the up's at stride on, and the last
// arriving partition adds each in split order. `counter` is the simdgroup's (one per 32 destination columns).
template <ushort Rows, class Acc>
inline void gguf_store_gate_up(thread Acc &gate, thread Acc &up, uint splits, uint split,
                               device coherent(device) float *partials, device atomic_uint *counter, uint stride,
                               uint column0, uint lane, threadgroup uint *arrival, device bfloat *output) {
  const auto value = [](float g, float u) { return bfloat(float(bfloat(u)) * splash_silu(float(bfloat(g)))); };
  const auto out = [&](uint row, uint column) { return ulong(row) * stride + column0 + column; };
  if (splits == 1) {
#pragma unroll
    for (ushort i = 0; i < gate.get_capacity(); ++i) {
      if (!gate.is_valid_element(i)) continue;
      const auto index = gate.get_multidimensional_index(i);
      output[out(index[1], index[0])] = value(gate[i], up[i]);
    }
    return;
  }
  const auto at = [&](uint s, uint row, uint column) {
    return (ulong(s) * Rows + row) * (2 * stride) + column0 + column;
  };
#pragma unroll
  for (ushort i = 0; i < gate.get_capacity(); ++i) {
    if (!gate.is_valid_element(i)) continue;
    const auto index = gate.get_multidimensional_index(i);
    partials[at(split, index[1], index[0])] = gate[i];
    partials[at(split, index[1], index[0]) + stride] = up[i];
  }
  if (!split_arrive_last(counter, splits, lane, arrival)) return;
#pragma unroll
  for (ushort i = 0; i < gate.get_capacity(); ++i) {
    if (!gate.is_valid_element(i)) continue;
    const auto index = gate.get_multidimensional_index(i);
    const uint row = index[1], column = index[0];
    const float g = split_sum(float(gate[i]), split, splits, [&](uint s) { return partials[at(s, row, column)]; });
    const float u = split_sum(float(up[i]), split, splits,
                              [&](uint s) { return partials[at(s, row, column) + stride]; });
    output[out(row, column)] = value(g, u);
  }
  split_release(counter, lane);
}

// ---------------- prefill tiles: a shared B stage (TileN x KS, all threads dequantize), each simdgroup owns RowsPerSG
// rows. `rows` counts the chunk's rows from the tile's first: simdgroups past them (the last tile of a chunk that is
// not a multiple of the tile) skip their matmuls and stores, so a chunk costs its rows rounded up to RowsPerSG rather
// than to the tile (a 33-row chunk: 1.7x faster than a 128-row tile). Full tiles run this loop too; a branch-free copy
// for them is no faster.
// gguf_prefill_sums hands store(row, column, sum) each sum of the simdgroups' rows, padding rows past `rows` in a
// simdgroup that owns some among them, the row from the tile's first and the column from output_origin's tile's
// first of the segment; gguf_prefill_tile stores them into bf16 rows through the GGUF epilogue.
template <class F, ushort RowsPerSG, ushort Simdgroups, ushort TileN, ushort KS, class Store>
inline void gguf_prefill_sums_range(device bfloat *input, device uchar *w0, device uchar *w1, device uchar *meta,
                                    uint input_size, uint output_origin, uint rows, threadgroup half *stage,
                                    threadgroup half2 *tl, uint simd_lane, uint simd_group,
                                    uint step_begin, uint step_end, Store store) {
  const bool owns_rows = simd_group * RowsPerSG < rows;   // uniform per simdgroup
  device bfloat *rows_input = input + ulong(simd_group) * RowsPerSG * input_size;
  auto acc = staged_accumulator<RowsPerSG, TileN, KS>(rows_input, input_size, stage);
  gguf_zero(acc);
  gguf_staged_steps<F, RowsPerSG, TileN, KS, Simdgroups * 32>(rows_input, w0, w1, meta, input_size, output_origin, stage, tl,
                                                              simd_group * 32 + simd_lane, step_begin, step_end, step_begin,
                                                              owns_rows, acc);
  if (!owns_rows) return;
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    auto index = acc.get_multidimensional_index(i);
    store(simd_group * RowsPerSG + index[1], output_origin + index[0], acc[i]);
  }
}

template <class F, ushort RowsPerSG, ushort Simdgroups, ushort TileN, ushort KS, class Store>
inline void gguf_prefill_sums(device bfloat *input, device uchar *w0, device uchar *w1, device uchar *meta,
                              uint input_size, uint output_origin, uint rows, threadgroup half *stage,
                              threadgroup half2 *tl, uint simd_lane, uint simd_group, Store store) {
  gguf_prefill_sums_range<F, RowsPerSG, Simdgroups, TileN, KS>(
      input, w0, w1, meta, input_size, output_origin, rows, stage, tl, simd_lane, simd_group, 0, input_size / KS, store);
}
template <class F, ushort RowsPerSG, ushort Simdgroups, ushort TileN, ushort KS, GgufEpilogue Ep = EpNone>
inline void gguf_prefill_tile(device bfloat *input, device uchar *w0, device uchar *w1, device uchar *meta, device bfloat *output,
                    uint input_size, uint output_origin, uint rows, threadgroup half *stage, threadgroup half2 *tl,
                    uint simd_lane, uint simd_group, uint out_stride, uint out_offset, device bfloat *aux = nullptr) {
  gguf_prefill_sums<F, RowsPerSG, Simdgroups, TileN, KS>(input, w0, w1, meta, input_size, output_origin, rows, stage, tl,
                                                         simd_lane, simd_group, [&](uint row, uint column, float v) {
    const ulong o = ulong(row) * out_stride + out_offset + column;
    output[o] = gguf_epilogue<Ep>(v, aux, o);
  });
}

// The two stages of a prefill tile.
constant constexpr uint kPrefillStages = 2 * GGUF_TILE_COLUMNS * GGUF_PREFILL_STEP;

// ---------------- decode dispatches over (64-column tiles, K partitions): two simdgroups of 32 columns per
// threadgroup, every row of the plan in its tile, `splits` partitions of K (grid.y; kernels/common/split_reduce.h).
// MPP computes 16-row fragments, so a tile holds 8, 16, 32, 48 or 64 rows, the fewest that hold the plan's (these
// kernels and the fused ones): 24 rows run the 32-row tile, 33 to 48 the 48-row tile, 49 to 64 the 64-row tile, and a
// plan of at most 8 may run the 16-row tile (LinearPlan::storageRows); the padding rows are computed and discarded.
// Rows are independent, so every active row is the bits of any other tile height (gguf-projection checks it); the
// 32-row tile at 24 rows costs what it costs at 32, 3-15% less than a 16-row plus an 8-row matmul per stage.
// Gate/up runs as a gate pass (a) into the gate scratch and an up pass (g) whose epilogue applies silu(gate) to the bf16
// up value, as the Apple9 register kernels do. The destination's type Out is bf16, or fp32 for the plain epilogue's
// logits (a_f32, ops::Projection::destination). Each column tile walks its partition from the step staged_first_step
// gives it (kernels/common/gguf_staged_tile.h): in lockstep, or spread when p.spread is set.
template <class F, ushort Rows, GgufEpilogue Ep, class Out>
inline void gguf_decode_tile(device bfloat *input, device uchar *w0, device uchar *w1, device uchar *meta, device Out *output,
                             device coherent(device) float *partials, device atomic_uint *counters, device bfloat *aux,
                             constant GgufDecodeParams &p, uint2 group, uint simd_lane, uint simd_group,
                             threadgroup half *stage, threadgroup half2 *tl, threadgroup uint *arrival) {
  const uint per = p.input_size / GGUF_STAGED_STEP / p.splits, sb = group.y * per, se = sb + per,
             origin = group.x * GGUF_TILE_COLUMNS + simd_group * GGUF_STAGED_COLUMNS, column0 = p.out_offset + origin;
  threadgroup half *my = stage + simd_group * kStagedSimdgroupStage;
  auto acc = staged_accumulator<Rows, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(input, p.input_size, my);
  gguf_zero(acc);
  staged_accumulate<F, Rows, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(input, w0, w1, meta, p.input_size, origin, my, tl, simd_lane, sb, se,
                                          staged_first_step(group.x, sb, se, p.spread), acc);
  gguf_store_sums<Rows>(acc, p.splits, group.y, partials, counters + p.out_offset / GGUF_TILE_COLUMNS + group.x, p.out_stride, column0,
                        simd_group * 32 + simd_lane, arrival, [&](uint row, uint column, float v) {
    const ulong o = ulong(row) * p.out_stride + column0 + column;
    output[o] = gguf_epilogue<Ep, Out>(v, aux, o);
  });
}
// The staged decode kernels: grid (column tiles, K partitions, row groups), two simdgroups. A plan of more rows than
// a tile holds runs two row groups of the tile of half its rows in one dispatch (ops::stagedRowGroups): row group z
// computes rows [z Rows, (z + 1) Rows) with its own split partials (after the groups before it, splits x Rows rows
// each) and counters (one per 64 destination columns each), so a row is the bits of its row on any other tile
// height. On a 12-core M6, the 27B's [16640 x 5120] af4g64 projection took 0.80 ms at 65-96 rows on two groups of
// 48 rows and 1.12 at 97-128 on two of 64, against 1.07 and 1.32 on the 128-row prefill tile and 0.90-0.96 and
// 1.04-1.19 as two dispatches of the decode tiles (64 rows and the rest), in one run. The groups of a
// column tile in one threadgroup, whose simdgroups then wait on each other, were no faster.
template <class F, ushort Rows, GgufEpilogue Ep, class Out>
kernel void gguf_decode(device bfloat *input [[buffer(0)]], device uchar *w0 [[buffer(1)]], device uchar *w1 [[buffer(2)]],
                        device uchar *meta [[buffer(3)]], device Out *output [[buffer(4)]],
                        device coherent(device) float *partials [[buffer(5)]], device atomic_uint *counters [[buffer(6)]],
                        device bfloat *aux [[buffer(7)]], constant GgufDecodeParams &p [[buffer(8)]],
                        uint3 group [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
                        uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half2 tl[F::Kind == QuantCodebook ? kQuantPairTableEntries : 1];
  quant_pair_table<F>(tl, simd_group * 32 + simd_lane, GGUF_STAGED_THREADS);
  threadgroup half stage[kStagedStages];
  threadgroup uint arrival;
  // Row group z's rows, outputs, partials and counters, taken past the first group alone. With the offsets computed
  // in every dispatch, shader validation rejected loads inside an IQ4_NL plane on the 16- and 32-row tiles of a
  // 16-core M5 Pro, and the rejected codes read as zero (a two-pass gate/up of 32 rows in 16 partitions differed
  // from its lanes' own projections in 600 of 600 runs, and in none with the offsets taken so).
  if (group.z != 0) {
    const ulong rows = ulong(group.z) * Rows;
    input += rows * p.input_size;
    output += rows * p.out_stride;
    partials += rows * p.splits * p.out_stride;
    counters += group.z * (p.out_stride / GGUF_TILE_COLUMNS);
    aux += rows * p.out_stride;
  }
  gguf_decode_tile<F, Rows, Ep>(input, w0, w1, meta, output, partials, counters, aux, p, group.xy, simd_lane, simd_group,
                                stage, tl, &arrival);
}
template <class Out>
using GgufDecodeKernel = void(device bfloat *, device uchar *, device uchar *, device uchar *, device Out *,
                              device coherent(device) float *, device atomic_uint *, device bfloat *,
                              constant GgufDecodeParams &, uint3, uint, uint);
#define GGUF_DECODE(F, f, R, ep, Ep, Out) \
  template [[host_name("gguf_decode_" #f "_m" #R "_" #ep)]] kernel GgufDecodeKernel<Out> gguf_decode<F, R, Ep, Out>;
#define GGUF_DECODE_ROWS(F, f, ep, Ep, Out)                                                                     \
  GGUF_DECODE(F, f, 8, ep, Ep, Out) GGUF_DECODE(F, f, 16, ep, Ep, Out) GGUF_DECODE(F, f, 32, ep, Ep, Out)       \
  GGUF_DECODE(F, f, 48, ep, Ep, Out) GGUF_DECODE(F, f, 64, ep, Ep, Out)
#define GGUF_DECODE_FORMAT(F, f)                                                                                  \
  GGUF_DECODE_ROWS(F, f, a, EpNone, bfloat) GGUF_DECODE_ROWS(F, f, a_f32, EpNone, float)                          \
  GGUF_DECODE_ROWS(F, f, r, EpResidual, bfloat) GGUF_DECODE_ROWS(F, f, g, EpUpWithGate, bfloat)
QUANT_FORMATS(GGUF_DECODE_FORMAT)
#undef GGUF_DECODE_FORMAT
#undef GGUF_DECODE_ROWS
#undef GGUF_DECODE

// Gate/up in one dispatch, where gate and up share their format (ops::Linear, LinearConfig::oneGateUpPass): grid
// (32-column tiles, K partitions), threadgroups of one simdgroup that stages the gate's and the up's same 32 columns
// (gguf_staged_pair_steps), so the per-step latency of a tile's chain serves both tensors. Its simdgroup holds both
// tensors' sums of every row, so the pair holds up to 32 rows (kMaximumPairRows); 64 run two passes. Each walks from the step its
// 64-column tile walks from in the two passes, so at the same K split gate and up are the bits of the gate pass's and
// of the up pass's sums, and the output is bf16(up) * silu(bf16(gate)) as the up pass writes it (gguf_store_gate_up).
template <class F, ushort Rows>
kernel void gguf_decode_gate_up(device bfloat *input [[buffer(0)]], device uchar *gw0 [[buffer(1)]],
                                device uchar *gw1 [[buffer(2)]], device uchar *gmeta [[buffer(3)]],
                                device uchar *uw0 [[buffer(4)]], device uchar *uw1 [[buffer(5)]],
                                device uchar *umeta [[buffer(6)]], device bfloat *output [[buffer(7)]],
                                device coherent(device) float *partials [[buffer(8)]],
                                device atomic_uint *counters [[buffer(9)]], constant GgufDecodeParams &p [[buffer(10)]],
                                uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half2 tl[F::Kind == QuantCodebook ? kQuantPairTableEntries : 1];
  quant_pair_table<F>(tl, lane, GGUF_GATE_UP_THREADS);
  threadgroup half stage[2 * GGUF_STAGED_COLUMNS * GGUF_STAGED_STEP];
  threadgroup uint arrival;
  const uint per = p.input_size / GGUF_STAGED_STEP / p.splits, sb = group.y * per, se = sb + per,
             origin = group.x * GGUF_STAGED_COLUMNS, column0 = p.out_offset + origin;
  auto gate = staged_accumulator<Rows, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(input, p.input_size, stage);
  auto up = staged_accumulator<Rows, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(input, p.input_size, stage);
  gguf_zero(gate);
  gguf_zero(up);
  gguf_staged_pair_steps<F, Rows>(input, gw0, gw1, gmeta, uw0, uw1, umeta, p.input_size, origin, stage, tl, lane, sb,
                                  se, staged_first_step(group.x / 2, sb, se, p.spread), gate, up);
  gguf_store_gate_up<Rows>(gate, up, p.splits, group.y, partials,
                           counters + p.out_offset / GGUF_STAGED_COLUMNS + group.x, p.out_stride, column0, lane,
                           &arrival, output);
}
using GgufDecodeGateUpKernel = void(device bfloat *, device uchar *, device uchar *, device uchar *, device uchar *,
                                    device uchar *, device uchar *, device bfloat *, device coherent(device) float *,
                                    device atomic_uint *, constant GgufDecodeParams &, uint2, uint);
#define GGUF_DECODE_GATE_UP(F, f, R) \
  template [[host_name("gguf_decode_" #f "_m" #R "_gate_up")]] kernel GgufDecodeGateUpKernel gguf_decode_gate_up<F, R>;
#define GGUF_DECODE_GATE_UP_FORMAT(F, f) GGUF_DECODE_GATE_UP(F, f, 8) GGUF_DECODE_GATE_UP(F, f, 16) GGUF_DECODE_GATE_UP(F, f, 32)
QUANT_FORMATS(GGUF_DECODE_GATE_UP_FORMAT)
#undef GGUF_DECODE_GATE_UP_FORMAT
#undef GGUF_DECODE_GATE_UP

// Fused projections (kernels/common/gguf_segments.h) on the staged tile: the threadgroup's column tile picks its
// segment, and the segment's format picks the decode; every segment takes the same K splits, and its tiles walk as its
// projection alone would, from the step staged_first_step gives the tile's index within the segment. The fused and
// prefill kernels stay plain kernels: as template instantiations (weak_odr) the compiler infers fewer parameter
// attributes and inlines differently.
// A fused pipeline decodes its dispatch's segment formats alone (fused_formats, kernels/common/gguf_segments.h): the
// GPU compiler builds a staged loop for each format a pipeline decodes, and a cold 16-row fused pipeline took 18 s to
// build with all 44 on the 16-core M5 Pro, 0.5 s with three.
#define GGUF_DECODE_FUSED(R)                                                                                       \
  kernel void gguf_decode_fused_m##R(device bfloat *input [[buffer(0)]], GGUF_SEGMENTS,                          \
                                     device bfloat *output [[buffer(10)]],                                        \
                                     device coherent(device) float *partials [[buffer(11)]],                      \
                                     device atomic_uint *counters [[buffer(12)]],                                 \
                                     constant GgufDecodeFusedParams &p [[buffer(13)]],                            \
                                     uint2 group [[threadgroup_position_in_grid]],                                \
                                     uint simd_lane [[thread_index_in_simdgroup]],                                \
                                     uint simd_group [[simdgroup_index_in_threadgroup]]) {                        \
    threadgroup half stage[kStagedStages]; threadgroup half2 tl[kQuantPairTableEntries]; threadgroup uint arrival; \
    GGUF_SEGMENT_OF(group.x, p.cols, GGUF_TILE_COLUMNS);                                                           \
    const uint per = p.input_size / GGUF_STAGED_STEP / p.splits;                                                  \
    const uint sb = group.y * per, se = sb + per;                                                                 \
    const uint origin = local * GGUF_TILE_COLUMNS + simd_group * GGUF_STAGED_COLUMNS, column0 = p.offset[s] + origin; \
    threadgroup half *my = stage + simd_group * kStagedSimdgroupStage;                                            \
    auto acc = staged_accumulator<R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(input, p.input_size, my);                                         \
    gguf_zero(acc);                                                                                               \
    staged_accumulate_any<R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(p.fmt[s], input, w0, w1, meta, p.input_size, origin, my, tl, \
                                            simd_group * 32 + simd_lane, simd_lane, sb, se,                       \
                                            staged_first_step(local, sb, se, p.spread), acc, fused_formats());    \
    gguf_store_sums<R>(acc, p.splits, group.y, partials, counters + p.offset[s] / GGUF_TILE_COLUMNS + local,       \
                       p.out_stride, column0, simd_group * 32 + simd_lane, &arrival,                              \
                       [&](uint row, uint column, float v) { output[ulong(row) * p.out_stride + column0 + column] = bfloat(v); }); \
  }
GGUF_DECODE_FUSED(8) GGUF_DECODE_FUSED(16) GGUF_DECODE_FUSED(32) GGUF_DECODE_FUSED(48) GGUF_DECODE_FUSED(64)
#undef GGUF_DECODE_FUSED

// The prefill kernels: grid (GGUF_PREFILL_ROWS-row tiles of the chunk, column tiles), four simdgroups; the residual
// and gate kernels run one tensor and read aux at buffer 5.
#define GGUF_PREFILL_BUFFERS                                                                                       \
  device bfloat *input [[buffer(0)]], device uchar *w0 [[buffer(1)]], device uchar *w1 [[buffer(2)]],             \
      device uchar *meta [[buffer(3)]], device bfloat *output [[buffer(4)]]
#define GGUF_PREFILL_THREAD                                                                                        \
  uint2 group [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],                      \
      uint simd_group [[simdgroup_index_in_threadgroup]]
#define GGUF_PREFILL_TABLES(F)                                                                                     \
  threadgroup half2 tl[F::Kind == QuantCodebook ? kQuantPairTableEntries : 1];                                     \
  quant_pair_table<F>(tl, simd_group * 32 + simd_lane, GGUF_PREFILL_THREADS);                                      \
  threadgroup half stage[kPrefillStages]
// The plain kernel takes up to three segments of its format (GgufPrefillSegmentsParams), so the segments of a fused
// projection that share a format run as one dispatch, grid.y over their column tiles in segment order.
#define GGUF_PREFILL(F, f)                                                                                         \
  kernel void gguf_prefill_##f##_a(device bfloat *input [[buffer(0)]], GGUF_SEGMENTS,                            \
                                   device bfloat *output [[buffer(10)]],                                          \
                                   constant GgufPrefillSegmentsParams &p [[buffer(11)]], GGUF_PREFILL_THREAD) {    \
    GGUF_PREFILL_TABLES(F);                                                                                        \
    GGUF_SEGMENT_OF(group.y, p.cols, GGUF_TILE_COLUMNS);                                                           \
    const uint first = group.x * GGUF_PREFILL_ROWS, rows = p.rows > first ? p.rows - first : 0;                    \
    gguf_prefill_tile<F, GGUF_PREFILL_SIMDGROUP_ROWS, GGUF_PREFILL_SIMDGROUPS, GGUF_TILE_COLUMNS, GGUF_PREFILL_STEP>(input + ulong(first) * p.input_size, w0, w1, meta,                        \
                                         output + ulong(first) * p.out_stride, p.input_size,                       \
                                         local * GGUF_TILE_COLUMNS, rows, stage, tl, simd_lane, simd_group,        \
                                         p.out_stride, p.offset[s]);                                               \
  }
#define GGUF_PREFILL_EPILOGUE(F, f, ep, Ep)                                                                        \
  kernel void gguf_prefill_##f##_##ep(GGUF_PREFILL_BUFFERS, device bfloat *aux [[buffer(5)]],                    \
                                      constant GgufPrefillParams &p [[buffer(6)]], GGUF_PREFILL_THREAD) {          \
    GGUF_PREFILL_TABLES(F);                                                                                        \
    const uint first = group.x * GGUF_PREFILL_ROWS, rows = p.rows > first ? p.rows - first : 0;                    \
    gguf_prefill_tile<F, GGUF_PREFILL_SIMDGROUP_ROWS, GGUF_PREFILL_SIMDGROUPS, GGUF_TILE_COLUMNS, GGUF_PREFILL_STEP, Ep>(input + ulong(first) * p.input_size, w0, w1, meta,                    \
                                             output + ulong(first) * p.out_stride, p.input_size,                   \
                                             group.y * GGUF_TILE_COLUMNS, rows, stage, tl, simd_lane, simd_group,  \
                                             p.out_stride, p.out_offset, aux + ulong(first) * p.out_stride);       \
  }
#define GGUF_PREFILL_SPLIT(F, f)                                                                                   \
  kernel void gguf_prefill_##f##_a_split(                                                                          \
      device bfloat *input [[buffer(0)]], GGUF_SEGMENTS,                                                           \
      device float *partials [[buffer(10)]],                                                                       \
      constant GgufPrefillSplitParams &p [[buffer(11)]],                                                           \
      uint3 group [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],                  \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                                                        \
    GGUF_PREFILL_TABLES(F);                                                                                        \
    GGUF_SEGMENT_OF(group.y, p.seg.cols, GGUF_TILE_COLUMNS);                                                       \
    const uint first = group.x * GGUF_PREFILL_ROWS, rows = p.seg.rows > first ? p.seg.rows - first : 0;            \
    const uint per = p.seg.input_size / GGUF_PREFILL_STEP / p.splits;                                              \
    const uint sb = group.z * per, se = sb + per;                                                                  \
    const ulong split_base = ulong(group.z) * p.storage_rows * p.seg.out_stride;                                   \
    const uint stride = p.seg.out_stride, out_offset = p.seg.offset[s];                                            \
    gguf_prefill_sums_range<F, GGUF_PREFILL_SIMDGROUP_ROWS, GGUF_PREFILL_SIMDGROUPS, GGUF_TILE_COLUMNS,            \
                            GGUF_PREFILL_STEP>(                                                                    \
        input + ulong(first) * p.seg.input_size, w0, w1, meta, p.seg.input_size, local * GGUF_TILE_COLUMNS, rows,  \
        stage, tl, simd_lane, simd_group, sb, se, [&](uint row, uint column, float v) {                            \
          partials[split_base + ulong(first + row) * stride + out_offset + column] = v;                            \
        });                                                                                                        \
  }
kernel void gguf_prefill_split_reduce(device const float *partials [[buffer(0)]],
                                      device bfloat *output [[buffer(1)]],
                                      constant GgufPrefillSplitReduceParams &p [[buffer(2)]],
                                      uint2 gid [[thread_position_in_grid]]) {
  const uint col = gid.x * 4u;
  const uint row = gid.y;
  if (row >= p.rows || col >= p.columns) return;
  const ulong row_base = ulong(row) * p.out_stride + p.out_offset + col;
  const ulong split_stride = ulong(p.storage_rows) * p.out_stride;
  float4 sum = float4(0.0f);
  for (uint sp = 0; sp < p.splits; ++sp)
    sum += *((device const float4 *)(partials + ulong(sp) * split_stride + row_base));
  *((device bfloat4 *)(output + row_base)) = bfloat4(sum);
}
#define GGUF_PREFILL_FORMAT(F, f) \
  GGUF_PREFILL(F, f) GGUF_PREFILL_SPLIT(F, f) GGUF_PREFILL_EPILOGUE(F, f, r, EpResidual) GGUF_PREFILL_EPILOGUE(F, f, g, EpUpWithGate)
QUANT_FORMATS(GGUF_PREFILL_FORMAT)
#undef GGUF_PREFILL_FORMAT
#undef GGUF_PREFILL_SPLIT

// Zero-stage direct-device bfloat x bfloat NAX fused hyper.up + hyper_connection_mix for BF16/BF1664:
// 128x64 tile (8 SGs = 4 row-quarters x 2 col-halves, each SG 32x32x32), ZERO TGEM, ZERO barriers.
#define GGUF_PREFILL_BF16_HMIX(F, f)                                                                               \
  kernel void gguf_prefill_##f##_hmix(GGUF_PREFILL_BUFFERS, device const bfloat *aux [[buffer(5)]],                \
                                      constant GgufPrefillParams &p [[buffer(6)]], GGUF_PREFILL_THREAD) {          \
    (void)w1; (void)meta; (void)simd_lane;                                                                         \
    const uint first = group.x * 128u, rows = p.rows > first ? p.rows - first : 0u;                                \
    const uint row_q = simd_group >> 1u, col_h = simd_group & 1u;                                                  \
    if (row_q * 32u >= rows) return;                                                                               \
    const uint row0 = first + row_q * 32u;                                                                         \
    const uint hidden = p.out_stride, stream_width = 4u * hidden;                                                  \
    const uint d_origin = group.y * GGUF_TILE_COLUMNS;                                                             \
    const uint groups = p.input_size / 32u;                                                                        \
    auto mA = tensor(input + ulong(row0) * p.input_size, dextents<int, 2>{int(p.input_size), 32},                  \
                     array<int, 2>{1, int(p.input_size)});                                                         \
    constexpr auto desc = matmul2d_descriptor(32, 32, 32, false, true, false,                                      \
                                              matmul2d_descriptor::mode::multiply_accumulate);                     \
    matmul2d<desc, execution_simdgroup> op;                                                                        \
    auto a0 = mA.slice<32, 32>(0, 0);                                                                              \
    device bfloat *w_base = reinterpret_cast<device bfloat *>(w0);                                                 \
    auto b0 = tensor(w_base, extents<int, 32, 32>(), array<int, 2>{1, 32});                                        \
    auto acc = op.get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();                         \
    float mix_sum[32];                                                                                             \
    for (ushort i = 0; i < 32u; ++i) mix_sum[i] = 0.0f;                                                            \
    for (uint s = 0u; s < 4u; ++s) {                                                                               \
      for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;                                               \
      const uint s_off = s * hidden;                                                                               \
      const uint pt = (s_off + d_origin) / QUANT_TILE_ROWS;                                                        \
      device bfloat *tw = w_base + (ulong(pt) * groups * QUANT_TILE_ROWS + col_h * 32u) * 32u;                     \
      for (uint g = 0u; g < groups; ++g) {                                                                         \
        auto as = mA.slice<32, 32>(int(g * 32u), 0);                                                               \
        auto bs = tensor(tw + ulong(g) * QUANT_TILE_ROWS * 32u, extents<int, 32, 32>(), array<int, 2>{1, 32});     \
        op.run(as, bs, acc);                                                                                       \
      }                                                                                                            \
      for (ushort i = 0; i < acc.get_capacity(); ++i) {                                                            \
        if (!acc.is_valid_element(i)) continue;                                                                    \
        const auto idx = acc.get_multidimensional_index(i);                                                        \
        const uint m = row0 + uint(idx[1]);                                                                        \
        if (m < p.rows) {                                                                                          \
          const uint c = d_origin + col_h * 32u + uint(idx[0]);                                                    \
          const float nrm = float(aux[ulong(m) * stream_width + s_off + c]);                                       \
          const float v = mix_sum[i] + nrm * splash_sigmoid(float(bfloat(acc[i])));                                \
          if (s == 3u) output[ulong(m) * hidden + c] = bfloat(v * 0.25f);                                          \
          else mix_sum[i] = v;                                                                                     \
        }                                                                                                          \
      }                                                                                                            \
    }                                                                                                              \
  }
GGUF_PREFILL_BF16_HMIX(FmtBF16, bf16)
GGUF_PREFILL_BF16_HMIX(FmtBF1664, bf1664)
#undef GGUF_PREFILL_BF16_HMIX

// Fused hyper.up (rank -> 4 * hidden) + hyper_connection_mix (RowsPerSG=16, 4 SGs = 64 rows/TG) for MXFP8 prefill.
#define GGUF_PREFILL_HMIX(F, f)                                                                                    \
  kernel void gguf_prefill_##f##_hmix(GGUF_PREFILL_BUFFERS, device const bfloat *aux [[buffer(5)]],                \
                                      constant GgufPrefillParams &p [[buffer(6)]], GGUF_PREFILL_THREAD) {          \
    GGUF_PREFILL_TABLES(F);                                                                                        \
    constexpr ushort kRowsSG = 16;                                                                                 \
    constexpr ushort kTileRows = kRowsSG * GGUF_PREFILL_SIMDGROUPS;                                                \
    const uint first = group.x * kTileRows, rows = p.rows > first ? p.rows - first : 0;                            \
    const uint hidden = p.out_stride, stream_width = 4u * hidden;                                                  \
    const uint d_origin = group.y * GGUF_TILE_COLUMNS;                                                             \
    const uint steps = p.input_size / GGUF_PREFILL_STEP;                                                           \
    float mix_sum[32];                                                                                             \
    for (uint i = 0; i < 32u; ++i) mix_sum[i] = 0.0f;                                                              \
    for (uint s = 0; s < 4u; ++s) {                                                                                \
      uint k = 0;                                                                                                  \
      const uint s_off = s * hidden;                                                                               \
      gguf_prefill_sums_range<F, kRowsSG, GGUF_PREFILL_SIMDGROUPS, GGUF_TILE_COLUMNS, GGUF_PREFILL_STEP>(          \
          input + ulong(first) * p.input_size, w0, w1, meta, p.input_size, s_off + d_origin, rows, stage, tl,      \
          simd_lane, simd_group, 0u, steps, [&](uint row, uint col_s, float v) __attribute__((always_inline)) {    \
            const uint m = first + row;                                                                            \
            if (m < p.rows) {                                                                                      \
              const float nrm = float(aux[ulong(m) * stream_width + col_s]);                                       \
              const float acc = mix_sum[k] + nrm * splash_sigmoid(float(bfloat(v)));                               \
              if (s == 3u) {                                                                                       \
                output[ulong(m) * hidden + (col_s - s_off)] = bfloat(acc * 0.25f);                                 \
              } else {                                                                                             \
                mix_sum[k] = acc;                                                                                  \
              }                                                                                                    \
            }                                                                                                      \
            ++k;                                                                                                   \
          });                                                                                                      \
      if (s < 3u) threadgroup_barrier(mem_flags::mem_threadgroup);                                                 \
    }                                                                                                              \
  }
GGUF_PREFILL_HMIX(FmtMXFP8, mxfp8)
#undef GGUF_PREFILL_HMIX

// Zero-stage direct-device bfloat x bfloat NAX plain prefill kernels for BF16/BF1664 on Apple10 Ultra:
// plane0 stores [N/64][G][64][32] raw bfloat in linear element order with g = 1, so NAX consumes
// weights directly from device memory with zero threadgroup staging and zero K-loop barriers.
// - m128_zs: 4 SGs cooperative matmul2d(128, 64, 32) (~124.7 TFLOPS on wide projections like qkv|z).
// - m64_zs:  4 SGs independent 2x2 matmul2d(32, 32, 32) (~115 TFLOPS on out, ~98 TFLOPS on hyper.low, zero split-K).
#define GGUF_PREFILL_BF16_ZS(f)                                                                                    \
  kernel void gguf_prefill_m128_zs_##f##_a(device bfloat *input [[buffer(0)]], GGUF_SEGMENTS,                      \
                                           device bfloat *output [[buffer(10)]],                                   \
                                           constant GgufPrefillSegmentsParams &p [[buffer(11)]],                   \
                                           GGUF_PREFILL_THREAD) {                                                  \
    (void)simd_lane; (void)simd_group;                                                                             \
    GGUF_SEGMENT_OF(group.y, p.cols, GGUF_TILE_COLUMNS);                                                           \
    (void)w1; (void)meta;                                                                                          \
    const uint first = group.x * 128u, rows = p.rows > first ? p.rows - first : 0u;                                \
    if (rows == 0u) return;                                                                                        \
    const uint groups = p.input_size / 32u;                                                                        \
    auto mA = tensor(input + ulong(first) * p.input_size, dextents<int, 2>{int(p.input_size), 128},                \
                     array<int, 2>{1, int(p.input_size)});                                                         \
    device bfloat *tw = reinterpret_cast<device bfloat *>(w0) + ulong(local) * groups * QUANT_TILE_ROWS * 32u;     \
    constexpr auto desc = matmul2d_descriptor(128, 64, 32, false, true, false,                                     \
                                              matmul2d_descriptor::mode::multiply_accumulate);                     \
    matmul2d<desc, execution_simdgroups<4>> op;                                                                    \
    auto a0 = mA.slice<32, 128>(0, 0);                                                                             \
    auto b0 = tensor(tw, extents<int, 32, 64>(), array<int, 2>{1, 32});                                            \
    auto acc = op.get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();                         \
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;                                                 \
    for (uint g = 0u; g < groups; ++g) {                                                                           \
      auto as = mA.slice<32, 128>(int(g * 32u), 0);                                                                \
      auto bs = tensor(tw + ulong(g) * QUANT_TILE_ROWS * 32u, extents<int, 32, 64>(), array<int, 2>{1, 32});       \
      op.run(as, bs, acc);                                                                                         \
    }                                                                                                              \
    const uint col0 = p.offset[s] + local * GGUF_TILE_COLUMNS;                                                     \
    if (rows >= 128u) {                                                                                            \
      auto mC = tensor(output + ulong(first) * p.out_stride + col0, dextents<int, 2>{64, 128},                     \
                       array<int, 2>{1, int(p.out_stride)});                                                       \
      auto c_bf = op.get_destination_cooperative_tensor<decltype(a0), decltype(b0), bfloat>();                     \
      for (ushort i = 0; i < acc.get_capacity(); ++i) c_bf[i] = bfloat(acc[i]);                                    \
      c_bf.store(mC);                                                                                              \
    } else {                                                                                                       \
      for (ushort i = 0; i < acc.get_capacity(); ++i) {                                                            \
        if (!acc.is_valid_element(i)) continue;                                                                    \
        const auto idx = acc.get_multidimensional_index(i);                                                        \
        const uint r = uint(idx[1]);                                                                               \
        if (r < rows) output[ulong(first + r) * p.out_stride + col0 + uint(idx[0])] = bfloat(acc[i]);              \
      }                                                                                                            \
    }                                                                                                              \
  }                                                                                                                \
  kernel void gguf_prefill_m64_zs_##f##_a(device bfloat *input [[buffer(0)]], GGUF_SEGMENTS,                       \
                                          device bfloat *output [[buffer(10)]],                                    \
                                          constant GgufPrefillSegmentsParams &p [[buffer(11)]],                    \
                                          GGUF_PREFILL_THREAD) {                                                   \
    (void)simd_lane;                                                                                               \
    GGUF_SEGMENT_OF(group.y, p.cols, GGUF_TILE_COLUMNS);                                                           \
    (void)w1; (void)meta;                                                                                          \
    const uint first = group.x * 64u, rows = p.rows > first ? p.rows - first : 0u;                                 \
    const uint row_h = simd_group >> 1u, col_h = simd_group & 1u;                                                  \
    if (row_h * 32u >= rows) return;                                                                               \
    const uint row0 = first + row_h * 32u;                                                                         \
    const uint sg_rows = rows - row_h * 32u;                                                                       \
    const uint groups = p.input_size / 32u;                                                                        \
    auto mA = tensor(input + ulong(row0) * p.input_size, dextents<int, 2>{int(p.input_size), 32},                  \
                     array<int, 2>{1, int(p.input_size)});                                                         \
    device bfloat *tw = reinterpret_cast<device bfloat *>(w0) +                                                    \
                        (ulong(local) * groups * QUANT_TILE_ROWS + col_h * 32u) * 32u;                             \
    constexpr auto desc = matmul2d_descriptor(32, 32, 32, false, true, false,                                      \
                                              matmul2d_descriptor::mode::multiply_accumulate);                     \
    matmul2d<desc, execution_simdgroup> op;                                                                        \
    auto a0 = mA.slice<32, 32>(0, 0);                                                                              \
    auto b0 = tensor(tw, extents<int, 32, 32>(), array<int, 2>{1, 32});                                            \
    auto acc = op.get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();                         \
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;                                                 \
    for (uint g = 0u; g < groups; ++g) {                                                                           \
      auto as = mA.slice<32, 32>(int(g * 32u), 0);                                                                 \
      auto bs = tensor(tw + ulong(g) * QUANT_TILE_ROWS * 32u, extents<int, 32, 32>(), array<int, 2>{1, 32});       \
      op.run(as, bs, acc);                                                                                         \
    }                                                                                                              \
    const uint col0 = p.offset[s] + local * GGUF_TILE_COLUMNS + col_h * 32u;                                       \
    if (sg_rows >= 32u) {                                                                                          \
      auto mC = tensor(output + ulong(row0) * p.out_stride + col0, dextents<int, 2>{32, 32},                       \
                       array<int, 2>{1, int(p.out_stride)});                                                       \
      auto c_bf = op.get_destination_cooperative_tensor<decltype(a0), decltype(b0), bfloat>();                     \
      for (ushort i = 0; i < acc.get_capacity(); ++i) c_bf[i] = bfloat(acc[i]);                                    \
      c_bf.store(mC);                                                                                              \
    } else {                                                                                                       \
      for (ushort i = 0; i < acc.get_capacity(); ++i) {                                                            \
        if (!acc.is_valid_element(i)) continue;                                                                    \
        const auto idx = acc.get_multidimensional_index(i);                                                        \
        const uint r = uint(idx[1]);                                                                               \
        if (r < sg_rows) output[ulong(row0 + r) * p.out_stride + col0 + uint(idx[0])] = bfloat(acc[i]);            \
      }                                                                                                            \
    }                                                                                                              \
  }
GGUF_PREFILL_BF16_ZS(bf16)
GGUF_PREFILL_BF16_ZS(bf1664)
#undef GGUF_PREFILL_BF16_ZS

// 8-simdgroup 256x64 plain prefill tile (2x weight reuse, 2x staging threads, same 16 KiB stage)
// for wide BF16 / MXFP8 projections on M5 Ultra.
#define GGUF_PREFILL_M256(F, f)                                                                                    \
  kernel void gguf_prefill_m256_##f##_a(device bfloat *input [[buffer(0)]], GGUF_SEGMENTS,                         \
                                        device bfloat *output [[buffer(10)]],                                      \
                                        constant GgufPrefillSegmentsParams &p [[buffer(11)]],                      \
                                        GGUF_PREFILL_THREAD) {                                                     \
    threadgroup half2 tl[F::Kind == QuantCodebook ? kQuantPairTableEntries : 1];                                   \
    quant_pair_table<F>(tl, simd_group * 32u + simd_lane, 256u);                                                   \
    threadgroup half stage[kPrefillStages];                                                                        \
    GGUF_SEGMENT_OF(group.y, p.cols, GGUF_TILE_COLUMNS);                                                           \
    const uint first = group.x * 256u, rows = p.rows > first ? p.rows - first : 0;                                 \
    gguf_prefill_tile<F, GGUF_PREFILL_SIMDGROUP_ROWS, 8u, GGUF_TILE_COLUMNS, GGUF_PREFILL_STEP>(                   \
        input + ulong(first) * p.input_size, w0, w1, meta, output + ulong(first) * p.out_stride, p.input_size,     \
        local * GGUF_TILE_COLUMNS, rows, stage, tl, simd_lane, simd_group, p.out_stride, p.offset[s]);             \
  }
GGUF_PREFILL_M256(FmtMXFP8, mxfp8)
#undef GGUF_PREFILL_M256

// The dense instances (ops::DenseLinear), of a vision image's quantized format, Q8_0: each sum through the dense
// epilogue (kernels/common/dense_epilogue.h) with the output's bias, and LayerScale for the scaled residual (buffer
// 6, bias for the rest, which read none), into bf16 rows or the fp32 residual rows of p.output_size columns, for
// rows p.first_row <= r < p.rows. The plain instances store every row of each simdgroup that owns one, so their
// rows end on a simdgroup's 32; the _bounded ones store the rows below p.rows alone, testing each: run over all
// the rows of a Q8_0 [3072 x 1024] projection of 2048 rows, they took 721 us against 550 (20-core M5 Pro), so
// ops::DenseLinear runs them on the rows past the last whole 32 alone.
#define GGUF_PREFILL_DENSE(F, f, ep, Epilogue, Output, bounded, Bounded)                                           \
  kernel void gguf_prefill_##f##_dense##ep##bounded(                                                              \
      device bfloat *input [[buffer(0)]], device uchar *w0 [[buffer(1)]], device uchar *w1 [[buffer(2)]],         \
      device uchar *meta [[buffer(3)]], device Output *output [[buffer(4)]],                                      \
      device const bfloat *bias [[buffer(5)]], device const bfloat *scale [[buffer(6)]],                          \
      constant DenseQuantizedParams &p [[buffer(7)]], GGUF_PREFILL_THREAD) {                                       \
    GGUF_PREFILL_TABLES(F);                                                                                        \
    const uint first = p.first_row + group.x * GGUF_PREFILL_ROWS, rows = p.rows > first ? p.rows - first : 0;      \
    device Output *out = output + ulong(first) * p.output_size;                                                    \
    gguf_prefill_sums<F, GGUF_PREFILL_SIMDGROUP_ROWS, GGUF_PREFILL_SIMDGROUPS, GGUF_TILE_COLUMNS, GGUF_PREFILL_STEP>( \
        input + ulong(first) * p.input_size, w0, w1, meta, p.input_size, group.y * GGUF_TILE_COLUMNS, rows, stage,  \
        tl, simd_lane, simd_group, [&](uint row, uint column, float v) {                                           \
          if (!Bounded || row < rows)                                                                              \
            dense_epilogue_store<Epilogue>(v, bias, scale, out + ulong(row) * p.output_size + column, column);     \
        });                                                                                                        \
  }
#define GGUF_PREFILL_DENSE_EPILOGUE(F, f, ep, Epilogue, Output)                                                    \
  GGUF_PREFILL_DENSE(F, f, ep, Epilogue, Output, , false) GGUF_PREFILL_DENSE(F, f, ep, Epilogue, Output, _bounded, true)
#define GGUF_PREFILL_DENSE_FORMAT(F, f)                                                                            \
  GGUF_PREFILL_DENSE_EPILOGUE(F, f, , DenseNone, bfloat)                                                           \
  GGUF_PREFILL_DENSE_EPILOGUE(F, f, _gelu_tanh, DenseGeluTanh, bfloat)                                             \
  GGUF_PREFILL_DENSE_EPILOGUE(F, f, _gelu_erf, DenseGeluErf, bfloat)                                               \
  GGUF_PREFILL_DENSE_EPILOGUE(F, f, _residual, DenseResidual, float)                                               \
  GGUF_PREFILL_DENSE_EPILOGUE(F, f, _scaled_residual, DenseScaledResidual, float)
GGUF_PREFILL_DENSE_FORMAT(FmtQ80, q80)
#undef GGUF_PREFILL_DENSE_FORMAT
#undef GGUF_PREFILL_DENSE_EPILOGUE
#undef GGUF_PREFILL_DENSE

// The residual kernels over a view of the leading inputs of wider weight rows, for the Neural Engine FFN split's down
// projection, one per format. Each runs the tile of its residual kernel on the planes advanced past the groups and
// meta units the view leaves unread in the rows of the plane tiles before its column tile, which the tile then
// addresses as rows of input_size inputs.
#define GGUF_PREFILL_LEADING_INPUTS(F, f)                                                                          \
  kernel void gguf_prefill_##f##_r_leading_inputs(GGUF_PREFILL_BUFFERS, device bfloat *aux [[buffer(5)]],          \
                                                  constant GgufPrefillLeadingParams &leading [[buffer(6)]],        \
                                                  GGUF_PREFILL_THREAD) {                                           \
    GGUF_PREFILL_TABLES(F);                                                                                        \
    constant GgufPrefillParams &p = leading.prefill;                                                               \
    const uint first = group.x * GGUF_PREFILL_ROWS, rows = p.rows > first ? p.rows - first : 0;                    \
    const ulong before = ulong(group.y * GGUF_TILE_COLUMNS / QUANT_TILE_ROWS) * QUANT_TILE_ROWS;                   \
    const uint groups = p.input_size / 32, plane_groups = leading.plane_input_size / 32;                           \
    const ulong unread = before * (plane_groups - groups),                                                         \
                unread_units = before * (plane_groups / F::MetaGroups - groups / F::MetaGroups);                   \
    gguf_prefill_tile<F, GGUF_PREFILL_SIMDGROUP_ROWS, GGUF_PREFILL_SIMDGROUPS, GGUF_TILE_COLUMNS, GGUF_PREFILL_STEP, \
                      EpResidual>(input + ulong(first) * p.input_size, w0 + unread * F::P0, w1 + unread * F::P1,   \
                                  meta + unread_units * F::MetaBytes, output + ulong(first) * p.out_stride,        \
                                  p.input_size, group.y * GGUF_TILE_COLUMNS, rows, stage, tl, simd_lane,           \
                                  simd_group, p.out_stride, p.out_offset, aux + ulong(first) * p.out_stride);      \
  }
QUANT_FORMATS(GGUF_PREFILL_LEADING_INPUTS)
#undef GGUF_PREFILL_LEADING_INPUTS
#undef GGUF_PREFILL_EPILOGUE
#undef GGUF_PREFILL
#undef GGUF_PREFILL_TABLES
#undef GGUF_PREFILL_THREAD
#undef GGUF_PREFILL_BUFFERS

// ---------------- int8-activation decode of rotated projections (ops::Linear, LinearConfig::decodeInt8) in a format
// whose codes are int8 exactly (quant_decode_int8_format: PQ2_0). gguf_rotate_int8 writes the rotated input as int8
// rows with one scale s per row and rotation block (metal/abi/Gguf.h). The tiles are the staged decode tiles on int8
// stages: their columns (StagedColumn), walks (gguf_staged_tile_walk, gguf_staged_walk), K splits, split reductions
// (gguf_store_sums, gguf_store_gate_up), pass modes, epilogues, parameters and bindings; per step each lane stages its
// column's 32 two-bit codes q as int8 q - 1 in {-1, 0, 1, 2} in the order of the int8 rows
// (gguf_decode_int8_position), and one int8 matmul2d accumulates in int32 over a block's steps (|acc| <= 2 * 128 * 127
// for PQ2_0's 128 inputs, exact); the block's last step folds it into the fp32 sums as acc * d * s, so a tile walks
// from its block's first step. The tiles hold 16 or 32 rows (a plan of at most 8 on the 16-row tile), the 8-row int8
// matmul taking longer than the 16-row one. At 64 rows a simdgroup's int32 and fp32 sums of every row spill: Bonsai's
// GDN input took 1.12 ms on such a tile against 0.60 on the bf16 64-row tile and 0.21 on the int8 32-row tile (M6).

// Stages `step` of `column` as int8: its 32 codes q as q - 1 ((q + 0x7F) ^ 0x80 a byte: bytes 0x7F..0x82 before the
// xor, no carries) at the lane's 32 bytes of `stage`, and at a block's last step the block's d at d[lane], before the
// walk's load moves the column's meta to the next block.
template <class F>
inline void gguf_int8_stage(thread const StagedColumn<F> &column, uint step, threadgroup char *stage,
                            threadgroup float *d, uint lane) {
  static_assert(F::Kind == QuantLinear && F::Zero == 1 && F::P0 == 8 && F::P1 == 0,
                "the int8 stage takes two-bit codes of value d (q - 1)");
  threadgroup uint *dst = (threadgroup uint *)(stage + lane * GGUF_STAGED_STEP);
#pragma unroll
  for (ushort e = 0; e < 4; ++e) {
    dst[e] = (((column.packed.a.x >> (2 * e)) & 0x03030303u) + 0x7F7F7F7Fu) ^ 0x80808080u;
    dst[4 + e] = (((column.packed.a.y >> (2 * e)) & 0x03030303u) + 0x7F7F7F7Fu) ^ 0x80808080u;
  }
  if (step % F::MetaGroups == F::MetaGroups - 1) d[lane] = F::coef(column.hdr, 0).s.x;
}
// The step an int8 tile starts at: its staged_first_step, back to the first step of its block, so that each block's
// steps run in order and fold once.
template <class F> inline uint gguf_int8_first_step(uint tile, uint step_begin, uint step_end, uint spread) {
  return step_begin + (staged_first_step(tile, step_begin, step_end, spread) - step_begin) / F::MetaGroups * F::MetaGroups;
}
// A block's int32 sums into the fp32 sums, sums += acc * d[column] * s[row][block], acc reset. The two cooperative
// tensors are destinations of one matmul2d, element i the same (row, column) in both.
template <class Acc, class Sums>
inline void gguf_int8_fold(thread Acc &acc, thread Sums &sums, threadgroup const float *d, device const float *s,
                           uint blocks, uint block) {
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) {
      const auto index = acc.get_multidimensional_index(i);
      sums[i] = fma(float(acc[i]), d[index[0]] * s[uint(index[1]) * blocks + block], float(sums[i]));
    }
    acc[i] = 0;
  }
}
// The int8 rows of a Rows-row tile (input [Rows][K] int8, then their scales) and a stage of 32 columns, as matmul2d
// operands.
template <ushort Rows> inline auto gguf_int8_rows(device char *input, uint input_size) {
  return tensor<device int8_t, dextents<int, 2>, tensor_inline>((device int8_t *)input, dextents<int, 2>{int(input_size), Rows},
                                                               array<int, 2>{1, int(input_size)});
}
inline auto gguf_int8_operand(threadgroup char *stage) {
  return tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline>(
             (threadgroup int8_t *)stage, dextents<int, 2>{GGUF_STAGED_STEP, GGUF_STAGED_COLUMNS}, array<int, 2>{1, GGUF_STAGED_STEP})
      .template slice<GGUF_STAGED_STEP, GGUF_STAGED_COLUMNS>(0, 0);
}
template <ushort Rows>
using GgufInt8Matmul = matmul2d<matmul2d_descriptor(Rows, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP, false, true, false,
                                                    matmul2d_descriptor::mode::multiply_accumulate),
                                execution_simdgroups<1>>;
// The destination of a Rows-row int8 tile, of int (a block's sums) or float (the folded sums), not initialized, as
// staged_accumulator's.
template <ushort Rows, class T> inline auto gguf_int8_destination(device char *input, uint input_size, threadgroup char *stage) {
  GgufInt8Matmul<Rows> op;
  auto a0 = gguf_int8_rows<Rows>(input, input_size).template slice<GGUF_STAGED_STEP, Rows>(0, 0);
  auto b0 = gguf_int8_operand(stage);
  return op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), T>();
}

// The int8 decode tile loop of one simdgroup without the store, as staged_accumulate's: its GGUF_STAGED_COLUMNS
// columns from `origin` over steps [step_begin, step_end) of K from block-aligned step_first, folded into `sums`;
// `stages` holds two stages, d a block's scale of each column.
template <class F, ushort Rows, class Sums>
inline void gguf_int8_accumulate(device char *input, device uchar *w0, device uchar *w1, device uchar *meta,
                                 uint input_size, uint origin, threadgroup char *stages, threadgroup float *d,
                                 uint lane, uint step_begin, uint step_end, uint step_first, thread Sums &sums) {
  constexpr ushort Stage = GGUF_STAGED_COLUMNS * GGUF_STAGED_STEP;
  auto rows = gguf_int8_rows<Rows>(input, input_size);
  GgufInt8Matmul<Rows> op;
  auto b0 = gguf_int8_operand(stages), b1 = gguf_int8_operand(stages + Stage);
  auto acc = gguf_int8_destination<Rows, int>(input, input_size, stages);
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0;
  device const float *scales = (device const float *)(input + ulong(Rows) * input_size);
  StagedColumn<F> column;
  column.begin(w0, w1, meta, input_size, origin, lane, step_first, step_begin < step_end);
  const auto run_step = [&](uint step, uint next, bool more, uint buffer) __attribute__((always_inline)) {
    gguf_int8_stage(column, step, stages + buffer * Stage, d, lane);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (more) column.load(step, next);
    auto a = rows.template slice<GGUF_STAGED_STEP, Rows>(step * GGUF_STAGED_STEP, 0);
    if (buffer) op.run(a, b1, acc); else op.run(a, b0, acc);
    if (step % F::MetaGroups == F::MetaGroups - 1)
      gguf_int8_fold(acc, sums, d, scales, input_size / GGUF_ROTATION_BLOCK, step * GGUF_STAGED_STEP / GGUF_ROTATION_BLOCK);
  };
  gguf_staged_tile_walk(step_begin, step_end, step_first, run_step);
}
// The int8 decode kernels, as gguf_decode's: grid (column tiles, K partitions, row groups), two simdgroups. Their
// stores take the parameters they need by value: gguf_store_sums is not inlined into them, and under shader validation
// a load through the constant parameters' address that its closure held read as 0 in 1 run of 30 (a fused plan's
// p.out_stride).
template <class F, ushort Rows, GgufEpilogue Ep, class Out>
kernel void gguf_decode_int8(device char *input [[buffer(0)]], device uchar *w0 [[buffer(1)]], device uchar *w1 [[buffer(2)]],
                             device uchar *meta [[buffer(3)]], device Out *output [[buffer(4)]],
                             device coherent(device) float *partials [[buffer(5)]], device atomic_uint *counters [[buffer(6)]],
                             device bfloat *aux [[buffer(7)]], constant GgufDecodeParams &p [[buffer(8)]],
                             uint3 group [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
                             uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup char stages[GGUF_TILE_COLUMNS / GGUF_STAGED_COLUMNS][2 * GGUF_STAGED_COLUMNS * GGUF_STAGED_STEP];
  threadgroup float d[GGUF_TILE_COLUMNS / GGUF_STAGED_COLUMNS][GGUF_STAGED_COLUMNS];
  threadgroup uint arrival;
  // Row group z (gguf_decode): its int8 rows and scales (gguf_rotate_int8), outputs, partials and counters.
  const ulong group_rows = ulong(group.z) * Rows;
  input += group.z * gguf_rotation_int8_bytes(p.input_size, Rows);
  output += group_rows * p.out_stride;
  aux += group_rows * p.out_stride;
  partials += group_rows * p.splits * p.out_stride;
  counters += group.z * (p.out_stride / GGUF_TILE_COLUMNS);
  const uint per = p.input_size / GGUF_STAGED_STEP / p.splits, sb = group.y * per, se = sb + per,
             origin = group.x * GGUF_TILE_COLUMNS + simd_group * GGUF_STAGED_COLUMNS, column0 = p.out_offset + origin;
  auto sums = gguf_int8_destination<Rows, float>(input, p.input_size, stages[simd_group]);
  gguf_zero(sums);
  gguf_int8_accumulate<F, Rows>(input, w0, w1, meta, p.input_size, origin, stages[simd_group], d[simd_group], simd_lane,
                                sb, se, gguf_int8_first_step<F>(group.x, sb, se, p.spread), sums);
  const uint stride = p.out_stride;
  gguf_store_sums<Rows>(sums, p.splits, group.y, partials, counters + p.out_offset / GGUF_TILE_COLUMNS + group.x,
                        stride, column0, simd_group * 32 + simd_lane, &arrival, [=](uint row, uint column, float v) {
    const ulong o = ulong(row) * stride + column0 + column;
    output[o] = gguf_epilogue<Ep, Out>(v, aux, o);
  });
}
// The int8 fused tile's row groups (ops::int8RowGroups), function constant 3, which the host sets on every dispatch: a
// pipeline of one group takes no group offsets (on a 20-core M5 Pro they took the tile 6.50 ms of a Ternary-Bonsai
// 16-row cycle against 1.7.0's 6.11).
constant uint kInt8RowGroups [[function_constant(3)]];
// A fused projection's segments in one dispatch, as gguf_decode_fused_m<rows> runs them, each of the kernel's format:
// the threadgroup's tile picks its segment, whose tiles walk as its projection alone would.
template <class F, ushort Rows>
kernel void gguf_decode_int8_fused(device char *input [[buffer(0)]], GGUF_SEGMENTS, device bfloat *output [[buffer(10)]],
                                   device coherent(device) float *partials [[buffer(11)]],
                                   device atomic_uint *counters [[buffer(12)]],
                                   constant GgufDecodeFusedParams &p [[buffer(13)]],
                                   uint3 group [[threadgroup_position_in_grid]],
                                   uint simd_lane [[thread_index_in_simdgroup]],
                                   uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup char stages[GGUF_TILE_COLUMNS / GGUF_STAGED_COLUMNS][2 * GGUF_STAGED_COLUMNS * GGUF_STAGED_STEP];
  threadgroup float d[GGUF_TILE_COLUMNS / GGUF_STAGED_COLUMNS][GGUF_STAGED_COLUMNS];
  threadgroup uint arrival;
  // Row group z, as gguf_decode_int8's, in a pipeline of several.
  if (kInt8RowGroups > 1) {
    const ulong group_rows = ulong(group.z) * Rows;
    input += group.z * gguf_rotation_int8_bytes(p.input_size, Rows);
    output += group_rows * p.out_stride;
    partials += group_rows * p.splits * p.out_stride;
    counters += group.z * (p.out_stride / GGUF_TILE_COLUMNS);
  }
  GGUF_SEGMENT_OF(group.x, p.cols, GGUF_TILE_COLUMNS);
  const uint per = p.input_size / GGUF_STAGED_STEP / p.splits, sb = group.y * per, se = sb + per,
             origin = local * GGUF_TILE_COLUMNS + simd_group * GGUF_STAGED_COLUMNS, column0 = p.offset[s] + origin;
  auto sums = gguf_int8_destination<Rows, float>(input, p.input_size, stages[simd_group]);
  gguf_zero(sums);
  gguf_int8_accumulate<F, Rows>(input, w0, w1, meta, p.input_size, origin, stages[simd_group], d[simd_group], simd_lane,
                                sb, se, gguf_int8_first_step<F>(local, sb, se, p.spread), sums);
  const uint stride = p.out_stride;
  gguf_store_sums<Rows>(sums, p.splits, group.y, partials, counters + p.offset[s] / GGUF_TILE_COLUMNS + local,
                        stride, column0, simd_group * 32 + simd_lane, &arrival,
                        [=](uint row, uint column, float v) { output[ulong(row) * stride + column0 + column] = bfloat(v); });
}
// A gate/up pair in one pass, as gguf_decode_gate_up runs the bf16 pair: grid (32-column tiles, K partitions), one
// simdgroup staging both tensors' same 32 columns on stages of their own, two each; the output is
// bf16(up) * silu(bf16(gate)).
template <class F, ushort Rows>
kernel void gguf_decode_int8_gate_up(device char *input [[buffer(0)]], device uchar *gw0 [[buffer(1)]],
                                     device uchar *gw1 [[buffer(2)]], device uchar *gmeta [[buffer(3)]],
                                     device uchar *uw0 [[buffer(4)]], device uchar *uw1 [[buffer(5)]],
                                     device uchar *umeta [[buffer(6)]], device bfloat *output [[buffer(7)]],
                                     device coherent(device) float *partials [[buffer(8)]],
                                     device atomic_uint *counters [[buffer(9)]], constant GgufDecodeParams &p [[buffer(10)]],
                                     uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr ushort Stage = GGUF_STAGED_COLUMNS * GGUF_STAGED_STEP;
  threadgroup char stages[2][2 * Stage];   // [gate, up][stage]
  threadgroup float d[2][GGUF_STAGED_COLUMNS];
  threadgroup uint arrival;
  const uint per = p.input_size / GGUF_STAGED_STEP / p.splits, sb = group.y * per, se = sb + per,
             origin = group.x * GGUF_STAGED_COLUMNS, column0 = p.out_offset + origin;
  const uint first = gguf_int8_first_step<F>(group.x / 2, sb, se, p.spread);
  auto rows = gguf_int8_rows<Rows>(input, p.input_size);
  GgufInt8Matmul<Rows> op;
  auto g0 = gguf_int8_operand(stages[0]), g1 = gguf_int8_operand(stages[0] + Stage);
  auto u0 = gguf_int8_operand(stages[1]), u1 = gguf_int8_operand(stages[1] + Stage);
  auto gate = gguf_int8_destination<Rows, int>(input, p.input_size, stages[0]);
  auto up = gguf_int8_destination<Rows, int>(input, p.input_size, stages[0]);
  auto gateSums = gguf_int8_destination<Rows, float>(input, p.input_size, stages[0]);
  auto upSums = gguf_int8_destination<Rows, float>(input, p.input_size, stages[0]);
  gguf_zero(gateSums);
  gguf_zero(upSums);
#pragma unroll
  for (ushort i = 0; i < gate.get_capacity(); ++i) {
    gate[i] = 0;
    up[i] = 0;
  }
  device const float *scales = (device const float *)(input + ulong(Rows) * p.input_size);
  StagedColumn<F> g, u;
  g.begin(gw0, gw1, gmeta, p.input_size, origin, lane, first, sb < se);
  u.begin(uw0, uw1, umeta, p.input_size, origin, lane, first, sb < se);
  const auto run_step = [&](uint step, uint next, bool more, uint buffer) __attribute__((always_inline)) {
    gguf_int8_stage(g, step, stages[0] + buffer * Stage, d[0], lane);
    gguf_int8_stage(u, step, stages[1] + buffer * Stage, d[1], lane);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (more) {
      g.load(step, next);
      u.load(step, next);
    }
    auto a = rows.template slice<GGUF_STAGED_STEP, Rows>(step * GGUF_STAGED_STEP, 0);
    if (buffer) {
      op.run(a, g1, gate);
      op.run(a, u1, up);
    } else {
      op.run(a, g0, gate);
      op.run(a, u0, up);
    }
    if (step % F::MetaGroups == F::MetaGroups - 1) {
      const uint blocks = p.input_size / GGUF_ROTATION_BLOCK, block = step * GGUF_STAGED_STEP / GGUF_ROTATION_BLOCK;
      gguf_int8_fold(gate, gateSums, d[0], scales, blocks, block);
      gguf_int8_fold(up, upSums, d[1], scales, blocks, block);
    }
  };
  gguf_staged_walk(sb, se, first, run_step);
  gguf_store_gate_up<Rows>(gateSums, upSums, p.splits, group.y, partials,
                           counters + p.out_offset / GGUF_STAGED_COLUMNS + group.x, p.out_stride, column0, lane,
                           &arrival, output);
}
template <class Out>
using GgufDecodeInt8Kernel = void(device char *, device uchar *, device uchar *, device uchar *, device Out *,
                                  device coherent(device) float *, device atomic_uint *, device bfloat *,
                                  constant GgufDecodeParams &, uint3, uint, uint);
using GgufDecodeInt8GateUpKernel = void(device char *, device uchar *, device uchar *, device uchar *, device uchar *,
                                        device uchar *, device uchar *, device bfloat *, device coherent(device) float *,
                                        device atomic_uint *, constant GgufDecodeParams &, uint2, uint);
using GgufDecodeInt8FusedKernel = void(device char *, device uchar *, device uchar *, device uchar *, device uchar *,
                                       device uchar *, device uchar *, device uchar *, device uchar *, device uchar *,
                                       device bfloat *, device coherent(device) float *, device atomic_uint *,
                                       constant GgufDecodeFusedParams &, uint3, uint, uint);
#define GGUF_DECODE_INT8(F, f, R, ep, Ep, Out)                                                                     \
  template [[host_name("gguf_decode_int8_" #f "_m" #R "_" #ep)]] kernel GgufDecodeInt8Kernel<Out>                  \
      gguf_decode_int8<F, R, Ep, Out>;
#define GGUF_DECODE_INT8_ROWS(F, f, R)                                                                             \
  GGUF_DECODE_INT8(F, f, R, a, EpNone, bfloat) GGUF_DECODE_INT8(F, f, R, r, EpResidual, bfloat)                    \
  GGUF_DECODE_INT8(F, f, R, g, EpUpWithGate, bfloat) GGUF_DECODE_INT8(F, f, R, a_f32, EpNone, float)               \
  template [[host_name("gguf_decode_int8_" #f "_m" #R "_gate_up")]] kernel GgufDecodeInt8GateUpKernel              \
      gguf_decode_int8_gate_up<F, R>;                                                                              \
  template [[host_name("gguf_decode_int8_" #f "_fused_m" #R)]] kernel GgufDecodeInt8FusedKernel                    \
      gguf_decode_int8_fused<F, R>;
// The formats the int8 tiles take (quant_decode_int8_format).
#define GGUF_DECODE_INT8_FORMAT(F, f) GGUF_DECODE_INT8_ROWS(F, f, 16) GGUF_DECODE_INT8_ROWS(F, f, 32)
GGUF_DECODE_INT8_FORMAT(FmtPQ20, pq20)
#undef GGUF_DECODE_INT8_FORMAT
#undef GGUF_DECODE_INT8_ROWS
#undef GGUF_DECODE_INT8
#undef GGUF_SEGMENT_OF
#undef GGUF_SEGMENT_PLANE
#undef GGUF_SEGMENT_INDEX
#undef GGUF_SEGMENTS
#undef GGUF_SEGMENT
