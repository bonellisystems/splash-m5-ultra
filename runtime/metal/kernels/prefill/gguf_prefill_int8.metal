// Int8-activation prefill GEMMs for the formats the tile decodes (QUANT_PREFILL_INT8_FORMATS): MLX affine 4-, 5- and
// 8-bit weights in groups of 64 (af4g64, af5g64, af8g64) and Q8_0 (ops::LinearTile::GgufPrefillInt8). Each 64-input
// group g of a chunk row is quantized to int8 codes qa with its own scale sa_g, and with w = s * q + z per affine
// weight group:
//
//   y[m][n] = sum_g ( (sa_g[m] s_g[n]) sum_{k in g} qa[m][k] q[n][k]  +  z_g[n] (sa_g[m] sum_{k in g} qa[m][k]) )
//
// where 8-bit codes q, unsigned, enter the int8 matmul as q - 128 with z + 128 s in z's place;
// and with w = d * q per Q8_0 32-group h of g (its codes int8 already):
//
//   y[m][n] = sum_g sa_g[m] sum_{h < 2} d_{g,h}[n] sum_{k in h} qa[m][k] q[n][k]
//
// The weights' codes feed int8 16x32x16 matmul2d fragments straight from the planes; each group's int32 sums (each
// Q8_0 32-group's) fold into fp32 once. The weights are exact; only the activations round, per row and group.
//
// The fragment schedule and the activations' slot order are adapted from oMLX's oQ A8 kernel (Apache-2.0 notice in
// THIRD_PARTY_NOTICES): in fragment step t (0-3) of a group, lane column x (coord.x / 4) supplies inputs
// 16x + 4t .. 16x + 4t + 3, 32-group x >> 1, chunk 2 (x & 1) + (t >> 1) of the planes (each weight column's 16 codes
// of the lane are one uint2 of its 4-bit plane), nibbles (word >> 4 (t & 1)) & 0x0f0f0f0f: chunk slots {0, 4, 1, 5}
// or {2, 6, 3, 7} (metal/abi/QuantFormat.h). The quantizer writes each 32-group in that order. Q8_0's tile reads the
// same codes in another schedule, so that a fused projection of both quantizes its rows once: steps 2h and 2h + 1
// take 32-group h alone, lane column x the inputs at 32h + 8x + 4 (t & 1) .. +3, chunk x of the 32-group's plane
// record (one uint2 of its bytes, chunk slots {0, 4, 1, 5} from it in the even step, {2, 6, 3, 7} in the odd one).
// af8g64 keeps its codes in Q8_0's planes and takes Q8_0's schedule, its group's four steps summed before its fold.
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/Gguf.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/gguf_prefill_int8_tile.h"
#include "metal/kernels/common/gguf_tile.h"
#include "metal/kernels/common/int8_activations.h"

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
using namespace metal;

// grid (groups / GGUF_PREFILL_INT8_QUANTIZE_SIMDGROUPS, rows): simdgroup s of threadgroup (b, row) quantizes group
// b * GGUF_PREFILL_INT8_QUANTIZE_SIMDGROUPS + s of the row by the int8-activation rule
// (kernels/common/int8_activations.h), lane l its inputs l and 32 + l, and stores the group's scale and the scale
// times its codes' sum.
kernel void gguf_prefill_int8_quantize(device const bfloat *input [[buffer(0)]], device char *codes [[buffer(1)]],
                                       device float2 *scales [[buffer(2)]],
                                       constant GgufPrefillInt8QuantizeParams &p [[buffer(3)]],
                                       uint2 tid [[threadgroup_position_in_grid]],
                                       ushort lane [[thread_index_in_simdgroup]],
                                       ushort simd_group [[simdgroup_index_in_threadgroup]]) {
  // Dual-group bfloat4 path: each simdgroup quantizes 2 consecutive 64-input groups in parallel
  // (16 lanes x bfloat4 per group) and stores 128 contiguous code bytes across all 32 lanes.
  const uint groups = p.input_size / GGUF_PREFILL_INT8_GROUP;
  const uint g_pair = (tid.x * GGUF_PREFILL_INT8_QUANTIZE_SIMDGROUPS + simd_group) * 2u;
  const uint row = tid.y;
  if (g_pair >= groups || row >= p.rows) return;
  threadgroup uchar qbuf[GGUF_PREFILL_INT8_QUANTIZE_SIMDGROUPS][128];
  const uint half_sg = lane >> 4u, in16 = lane & 15u;
  const uint g = g_pair + half_sg;
  const bool has_g = g < groups;
  const ulong row_at = ulong(row) * p.input_size;
  const bfloat4 bf = has_g ? *reinterpret_cast<device const bfloat4 *>(input + row_at + g * GGUF_PREFILL_INT8_GROUP +
                                                                       in16 * 4u)
                           : bfloat4(bfloat(0.0f));
  const float4 x = float4(bf);
  float mx = max(max(fabs(x.x), fabs(x.y)), max(fabs(x.z), fabs(x.w)));
  mx = max(mx, simd_shuffle_xor(mx, 1));
  mx = max(mx, simd_shuffle_xor(mx, 2));
  mx = max(mx, simd_shuffle_xor(mx, 4));
  mx = max(mx, simd_shuffle_xor(mx, 8));
  const Int8Block block = int8_activation_block(mx);
  const int q0 = int8_activation_code(x.x, block.inverse);
  const int q1 = int8_activation_code(x.y, block.inverse);
  const int q2 = int8_activation_code(x.z, block.inverse);
  const int q3 = int8_activation_code(x.w, block.inverse);
  const uint half32 = (in16 >> 3u) * 32u, in32 = (in16 & 7u) * 4u;
  threadgroup uchar *qb = qbuf[simd_group] + half_sg * 64u;
  qb[half32 + prefill_int8_position(quant_slot(in32 + 0u))] = uchar(char(q0));
  qb[half32 + prefill_int8_position(quant_slot(in32 + 1u))] = uchar(char(q1));
  qb[half32 + prefill_int8_position(quant_slot(in32 + 2u))] = uchar(char(q2));
  qb[half32 + prefill_int8_position(quant_slot(in32 + 3u))] = uchar(char(q3));
  simdgroup_barrier(mem_flags::mem_threadgroup);
  if (g_pair + 1u < groups || lane < 16u) {
    reinterpret_cast<device uint *>(codes + row_at + g_pair * GGUF_PREFILL_INT8_GROUP)[lane] =
        reinterpret_cast<threadgroup const uint *>(qbuf[simd_group])[lane];
  }
  int sum = q0 + q1 + q2 + q3;
  sum += simd_shuffle_xor(sum, 1);
  sum += simd_shuffle_xor(sum, 2);
  sum += simd_shuffle_xor(sum, 4);
  sum += simd_shuffle_xor(sum, 8);
  uint fin = (!int8_activation_not_finite(bf.x) && !int8_activation_not_finite(bf.y) &&
              !int8_activation_not_finite(bf.z) && !int8_activation_not_finite(bf.w))
                 ? 1u
                 : 0u;
  fin &= simd_shuffle_xor(fin, 1);
  fin &= simd_shuffle_xor(fin, 2);
  fin &= simd_shuffle_xor(fin, 4);
  fin &= simd_shuffle_xor(fin, 8);
  if (in16 == 0u && has_g) {
    ((device uint2 *)scales)[ulong(g) * p.storage_rows + row] =
        uint2(int8_activation_bits(block.scale, fin != 0u),
              int8_activation_bits(block.scale * float(sum), fin != 0u));
  }
}

// The (column tile, row tile) of tile index `at` of grid.x column tiles by grid.y row tiles:
// GGUF_PREFILL_INT8_WALK row tiles take each column tile in turn before the next column tile, the last block of row
// tiles its remainder.
inline uint2 prefill_int8_walk(uint at, uint2 grid) {
  constexpr uint S = GGUF_PREFILL_INT8_WALK;
  const uint block = at / (S * grid.x), height = min(S, grid.y - block * S), i = at - block * S * grid.x;
  return uint2(i / height, block * S + i % height);
}

// grid (GGUF_PREFILL_INT8_WALK, its tiles / GGUF_PREFILL_INT8_WALK rounded up), GGUF_PREFILL_INT8_THREADS threads:
// threadgroup (x, y) takes tile index y GGUF_PREFILL_INT8_WALK + x of the segment's column tiles by the chunk's row
// tiles of GGUF_PREFILL_INT8_ROWS (prefill_int8_walk), and those past the tiles none. A run of 16 threadgroups along
// x is so one column tile's row tiles of a block, whatever the column count; a grid of (column tiles, row tiles)
// kept them together only where the column tiles were a multiple of 16 (M6: 260 column tiles took 29% longer than
// 256 at 2048 rows). aux (buffer 6) is the residual or the gate, the output for the plain epilogue, which reads none.
#define GGUF_PREFILL_INT8_KERNEL(F, f, ep, Ep)                                                                         \
  kernel void gguf_prefill_int8_##f##_##ep(                                                                            \
      device const char *codes [[buffer(0)]], device const float2 *scales [[buffer(1)]],                               \
      device const uchar *w0 [[buffer(2)]], device const uchar *w1 [[buffer(3)]],                                      \
      device const uchar *meta [[buffer(4)]], device bfloat *output [[buffer(5)]],                                     \
      device const bfloat *aux [[buffer(6)]], constant GgufPrefillInt8Params &p [[buffer(7)]],                         \
      uint2 tid [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],                           \
      ushort simd_group [[simdgroup_index_in_threadgroup]]) {                                                          \
    const uint rows = (p.rows + GGUF_PREFILL_INT8_ROWS - 1) / GGUF_PREFILL_INT8_ROWS,                                  \
               at = tid.y * GGUF_PREFILL_INT8_WALK + tid.x;                                                            \
    if (at >= p.column_tiles * rows) return;                                                                           \
    prefill_int8_tile<F, Ep>(codes, scales, w0, w1, meta, output, aux,                                                 \
                             {p.input_size, p.rows, p.storage_rows, p.out_stride, p.out_offset, p.plane_input_size},    \
                             prefill_int8_walk(at, uint2(p.column_tiles, rows)), lane, simd_group);                    \
  }
#define GGUF_PREFILL_INT8_FORMAT(F, f)                                                                                 \
  GGUF_PREFILL_INT8_KERNEL(F, f, a, EpNone) GGUF_PREFILL_INT8_KERNEL(F, f, r, EpResidual)                              \
  GGUF_PREFILL_INT8_KERNEL(F, f, g, EpUpWithGate)
QUANT_PREFILL_INT8_FORMATS(GGUF_PREFILL_INT8_FORMAT)
#undef GGUF_PREFILL_INT8_FORMAT
#undef GGUF_PREFILL_INT8_KERNEL

// 4-simdgroup (2 row-halves x 2 col-halves = 64 rows x 64 cols) zero-SRAM zero-barrier int8 prefill tile:
// shares weight cache lines in L1 across both 32-row halves on the same core!
#define GGUF_PREFILL_INT8_M64_KERNEL(F, f, ep, Ep)                                                                      \
  kernel void gguf_prefill_int8_m64_##f##_##ep(                                                                         \
      device const char *codes [[buffer(0)]], device const float2 *scales [[buffer(1)]],                                \
      device const uchar *w0 [[buffer(2)]], device const uchar *w1 [[buffer(3)]],                                       \
      device const uchar *meta [[buffer(4)]], device bfloat *output [[buffer(5)]],                                      \
      device const bfloat *aux [[buffer(6)]], constant GgufPrefillInt8Params &p [[buffer(7)]],                          \
      uint2 tid [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],                            \
      ushort simd_group [[simdgroup_index_in_threadgroup]]) {                                                           \
    const uint rows64 = (p.rows + 63u) / 64u;                                                                           \
    const uint at = tid.y * GGUF_PREFILL_INT8_WALK + tid.x;                                                             \
    if (at >= p.column_tiles * rows64) return;                                                                          \
    const uint2 tile = prefill_int8_walk(at, uint2(p.column_tiles, rows64));                                            \
    const uint row_h = simd_group >> 1, col_h = simd_group & 1;                                                         \
    const uint row_base = tile.y * 64u + row_h * 32u;                                                                   \
    if (row_base >= p.rows) return;                                                                                     \
    prefill_int8_tile_sg<F, true>(                                                                                      \
        codes, scales, w0, w1, meta,                                                                                    \
        {p.input_size, p.rows, p.storage_rows, p.out_stride, p.out_offset, p.plane_input_size}, int(row_base),          \
        int(tile.x * GGUF_TILE_COLUMNS + col_h * kInt8FragN), lane, 1.0f,                                               \
        [&](int, int, int m, int n, float4 v4) __attribute__((always_inline)) {                                         \
          const ulong o = ulong(m) * p.out_stride + p.out_offset + uint(n);                                             \
          *reinterpret_cast<device bfloat4 *>(output + o) = gguf_epilogue4<Ep>(v4, aux, o);                             \
        });                                                                                                             \
  }
#define GGUF_PREFILL_INT8_M64_FORMAT(F, f)                                                                              \
  GGUF_PREFILL_INT8_M64_KERNEL(F, f, a, EpNone) GGUF_PREFILL_INT8_M64_KERNEL(F, f, r, EpResidual)                       \
  GGUF_PREFILL_INT8_M64_KERNEL(F, f, g, EpUpWithGate)
QUANT_PREFILL_INT8_FORMATS(GGUF_PREFILL_INT8_M64_FORMAT)
#undef GGUF_PREFILL_INT8_M64_FORMAT
#undef GGUF_PREFILL_INT8_M64_KERNEL

// 8-simdgroup (4 row-quarters x 2 col-halves = 128 rows x 64 cols) zero-SRAM zero-barrier int8 prefill tile:
// shares weight cache lines in L1 across all 4 32-row quarters on the same core (just like moe_expert_int8_m128).
#define GGUF_PREFILL_INT8_M128_KERNEL(F, f, ep, Ep)                                                                     \
  kernel void gguf_prefill_int8_m128_##f##_##ep(                                                                        \
      device const char *codes [[buffer(0)]], device const float2 *scales [[buffer(1)]],                                \
      device const uchar *w0 [[buffer(2)]], device const uchar *w1 [[buffer(3)]],                                       \
      device const uchar *meta [[buffer(4)]], device bfloat *output [[buffer(5)]],                                      \
      device const bfloat *aux [[buffer(6)]], constant GgufPrefillInt8Params &p [[buffer(7)]],                          \
      uint2 tid [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],                            \
      ushort simd_group [[simdgroup_index_in_threadgroup]]) {                                                           \
    const uint rows128 = (p.rows + 127u) / 128u;                                                                        \
    const uint at = tid.y * GGUF_PREFILL_INT8_WALK + tid.x;                                                             \
    if (at >= p.column_tiles * rows128) return;                                                                         \
    const uint2 tile = prefill_int8_walk(at, uint2(p.column_tiles, rows128));                                           \
    const uint row_q = simd_group >> 1, col_h = simd_group & 1;                                                         \
    const uint row_base = tile.y * 128u + row_q * 32u;                                                                  \
    if (row_base >= p.rows) return;                                                                                     \
    prefill_int8_tile_sg<F, true>(                                                                                      \
        codes, scales, w0, w1, meta,                                                                                    \
        {p.input_size, p.rows, p.storage_rows, p.out_stride, p.out_offset, p.plane_input_size}, int(row_base),          \
        int(tile.x * GGUF_TILE_COLUMNS + col_h * kInt8FragN), lane, 1.0f,                                               \
        [&](int, int, int m, int n, float4 v4) __attribute__((always_inline)) {                                         \
          const ulong o = ulong(m) * p.out_stride + p.out_offset + uint(n);                                             \
          *reinterpret_cast<device bfloat4 *>(output + o) = gguf_epilogue4<Ep>(v4, aux, o);                             \
        });                                                                                                             \
  }
#define GGUF_PREFILL_INT8_M128_FORMAT(F, f)                                                                             \
  GGUF_PREFILL_INT8_M128_KERNEL(F, f, a, EpNone) GGUF_PREFILL_INT8_M128_KERNEL(F, f, r, EpResidual)                     \
  GGUF_PREFILL_INT8_M128_KERNEL(F, f, g, EpUpWithGate)
QUANT_PREFILL_INT8_FORMATS(GGUF_PREFILL_INT8_M128_FORMAT)
#undef GGUF_PREFILL_INT8_M128_FORMAT
#undef GGUF_PREFILL_INT8_M128_KERNEL

// FP32 plain output variants for single-pass high-batch vocabulary heads (rows > 512 in decode/draft).
#define GGUF_PREFILL_INT8_F32_KERNEL(F, f, suffix, TileRows)                                                            \
  kernel void gguf_prefill_int8_##suffix##f##_a_f32(                                                                    \
      device const char *codes [[buffer(0)]], device const float2 *scales [[buffer(1)]],                                \
      device const uchar *w0 [[buffer(2)]], device const uchar *w1 [[buffer(3)]],                                       \
      device const uchar *meta [[buffer(4)]], device float *output [[buffer(5)]],                                       \
      device const bfloat *aux [[buffer(6)]], constant GgufPrefillInt8Params &p [[buffer(7)]],                          \
      uint2 tid [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],                            \
      ushort simd_group [[simdgroup_index_in_threadgroup]]) {                                                           \
    (void)aux;                                                                                                          \
    const uint row_tiles = (p.rows + (TileRows - 1u)) / TileRows;                                                       \
    const uint at = tid.y * GGUF_PREFILL_INT8_WALK + tid.x;                                                             \
    if (at >= p.column_tiles * row_tiles) return;                                                                       \
    const uint2 tile = prefill_int8_walk(at, uint2(p.column_tiles, row_tiles));                                         \
    const uint row_q = simd_group >> 1, col_h = simd_group & 1;                                                         \
    const uint row_base = tile.y * TileRows + row_q * 32u;                                                              \
    if (row_base >= p.rows) return;                                                                                     \
    prefill_int8_tile_sg<F, true>(                                                                                      \
        codes, scales, w0, w1, meta,                                                                                    \
        {p.input_size, p.rows, p.storage_rows, p.out_stride, p.out_offset, p.plane_input_size}, int(row_base),          \
        int(tile.x * GGUF_TILE_COLUMNS + col_h * kInt8FragN), lane, 1.0f,                                               \
        [&](int, int, int m, int n, float4 v4) __attribute__((always_inline)) {                                         \
          const ulong o = ulong(m) * p.out_stride + p.out_offset + uint(n);                                             \
          *reinterpret_cast<device float4 *>(output + o) = v4;                                                          \
        });                                                                                                             \
  }
#define GGUF_PREFILL_INT8_F32_FORMAT(F, f)                                                                              \
  GGUF_PREFILL_INT8_F32_KERNEL(F, f, , 32u)                                                                             \
  GGUF_PREFILL_INT8_F32_KERNEL(F, f, m64_, 64u)                                                                         \
  GGUF_PREFILL_INT8_F32_KERNEL(F, f, m128_, 128u)
QUANT_PREFILL_INT8_FORMATS(GGUF_PREFILL_INT8_F32_FORMAT)
#undef GGUF_PREFILL_INT8_F32_FORMAT
#undef GGUF_PREFILL_INT8_F32_KERNEL

// Fused hyper.up (rank -> 4 * hidden) + hyper_connection_mix: eliminates the [rows, 4 * hidden] gate tensor DRAM
// write/read (10.87 GB across 81 mixes at 4K rows) and all 81 hyper_connection_mix dispatches.
// M64 (4 SGs) and M128 (8 SGs = 4x L1 weight sharing) variants.
#define GGUF_PREFILL_INT8_HMIX_KERNEL(F, f, tag, TileRows)                                                              \
  kernel void gguf_prefill_int8_##tag##_##f##_hmix(                                                                     \
      device const char *codes [[buffer(0)]], device const float2 *scales [[buffer(1)]],                                \
      device const uchar *w0 [[buffer(2)]], device const uchar *w1 [[buffer(3)]],                                       \
      device const uchar *meta [[buffer(4)]], device bfloat *output [[buffer(5)]],                                      \
      device const bfloat *aux [[buffer(6)]], constant GgufPrefillInt8Params &p [[buffer(7)]],                          \
      uint2 tid [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],                            \
      ushort simd_group [[simdgroup_index_in_threadgroup]]) {                                                           \
    const uint row_tiles = (p.rows + (TileRows - 1u)) / TileRows;                                                       \
    const uint at = tid.y * GGUF_PREFILL_INT8_WALK + tid.x;                                                             \
    if (at >= p.column_tiles * row_tiles) return;                                                                       \
    const uint2 tile = prefill_int8_walk(at, uint2(p.column_tiles, row_tiles));                                         \
    const uint row_q = simd_group >> 1, col_h = simd_group & 1;                                                         \
    const uint row_base = tile.y * TileRows + row_q * 32u;                                                              \
    if (row_base >= p.rows) return;                                                                                     \
    const uint hidden = p.out_stride;                                                                                   \
    const uint stream_width = 4u * hidden;                                                                              \
    const uint d_base = tile.x * GGUF_TILE_COLUMNS + col_h * kInt8FragN;                                                \
    const PrefillInt8Shape shape{p.input_size, p.rows, p.storage_rows, hidden, 0u, p.plane_input_size};                 \
    float4 mix_sum[kInt8RowFrags][4];                                                                                   \
    _Pragma("unroll")                                                                                                   \
    for (int i = 0; i < kInt8RowFrags; ++i)                                                                             \
      _Pragma("unroll")                                                                                                 \
      for (int q = 0; q < 4; ++q) mix_sum[i][q] = float4(0.0f);                                                         \
    for (uint s = 0; s < 4u; ++s) {                                                                                     \
      const uint s_off = s * hidden;                                                                                    \
      prefill_int8_tile_sg<F, true>(                                                                                    \
          codes, scales, w0, w1, meta, shape, int(row_base), int(s_off + d_base), lane, 1.0f,                           \
          [&](int i, int q, int m, int n_s, float4 v4) __attribute__((always_inline)) {                                 \
            const float4 nrm = float4(*reinterpret_cast<device const bfloat4 *>(aux + ulong(m) * stream_width + n_s));  \
            const float4 g = float4(bfloat4(v4));                                                                       \
            const float4 sig = float4(splash_sigmoid(g.x), splash_sigmoid(g.y), splash_sigmoid(g.z), splash_sigmoid(g.w)); \
            const float4 acc = mix_sum[i][q] + nrm * sig;                                                               \
            if (s == 3u) {                                                                                              \
              *reinterpret_cast<device bfloat4 *>(output + ulong(m) * hidden + (uint(n_s) - s_off)) =                   \
                  bfloat4(acc * 0.25f);                                                                                 \
            } else {                                                                                                    \
              mix_sum[i][q] = acc;                                                                                      \
            }                                                                                                           \
          });                                                                                                           \
    }                                                                                                                   \
  }
#define GGUF_PREFILL_INT8_HMIX_FORMATS(F, f)                                                                            \
  GGUF_PREFILL_INT8_HMIX_KERNEL(F, f, m64, 64u)                                                                         \
  GGUF_PREFILL_INT8_HMIX_KERNEL(F, f, m128, 128u)
QUANT_PREFILL_INT8_FORMATS(GGUF_PREFILL_INT8_HMIX_FORMATS)
#undef GGUF_PREFILL_INT8_HMIX_FORMATS
#undef GGUF_PREFILL_INT8_HMIX_KERNEL

// Fused hyper.up + hyper_connection_mix + inline int8 activation quantization:
// each 64-column tile is exactly one GGUF_PREFILL_INT8_GROUP, eliminating all 80+ post-hmix
// gguf_prefill_int8_quantize dispatches across prefill and decode with 0-bit diff.
#define GGUF_PREFILL_INT8_HMIX_Q8_KERNEL(F, f, tag, TileRows)                                                           \
  kernel void gguf_prefill_int8_##tag##_##f##_hmix_q8(                                                                  \
      device const char *codes [[buffer(0)]], device const float2 *scales [[buffer(1)]],                                \
      device const uchar *w0 [[buffer(2)]], device const uchar *w1 [[buffer(3)]],                                       \
      device const uchar *meta [[buffer(4)]], device bfloat *output [[buffer(5)]],                                      \
      device const bfloat *aux [[buffer(6)]], device char *out_codes [[buffer(7)]],                                     \
      device float2 *out_scales [[buffer(8)]], constant GgufPrefillInt8Params &p [[buffer(9)]],                         \
      uint2 tid [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],                            \
      ushort simd_group [[simdgroup_index_in_threadgroup]]) {                                                           \
    threadgroup bfloat hmix_tg[TileRows * GGUF_TILE_COLUMNS];                                                           \
    const uint row_tiles = (p.rows + (TileRows - 1u)) / TileRows;                                                       \
    const uint at = tid.y * GGUF_PREFILL_INT8_WALK + tid.x;                                                             \
    if (at >= p.column_tiles * row_tiles) return;                                                                       \
    const uint2 tile = prefill_int8_walk(at, uint2(p.column_tiles, row_tiles));                                         \
    const uint tile_row0 = tile.y * TileRows;                                                                           \
    const uint tile_col0 = tile.x * GGUF_TILE_COLUMNS;                                                                  \
    const uint row_q = simd_group >> 1, col_h = simd_group & 1;                                                         \
    const uint row_base = tile_row0 + row_q * 32u;                                                                      \
    const uint hidden = p.out_stride;                                                                                   \
    const uint stream_width = 4u * hidden;                                                                              \
    const uint d_base = tile_col0 + col_h * kInt8FragN;                                                                 \
    if (row_base < p.rows) {                                                                                            \
      const PrefillInt8Shape shape{p.input_size, p.rows, p.storage_rows, hidden, 0u, p.plane_input_size};               \
      float4 mix_sum[kInt8RowFrags][4];                                                                                 \
      _Pragma("unroll")                                                                                                 \
      for (int i = 0; i < kInt8RowFrags; ++i)                                                                           \
        _Pragma("unroll")                                                                                               \
        for (int q = 0; q < 4; ++q) mix_sum[i][q] = float4(0.0f);                                                       \
      for (uint s = 0; s < 4u; ++s) {                                                                                   \
        const uint s_off = s * hidden;                                                                                  \
        prefill_int8_tile_sg<F, true>(                                                                                  \
            codes, scales, w0, w1, meta, shape, int(row_base), int(s_off + d_base), lane, 1.0f,                         \
            [&](int i, int q, int m, int n_s, float4 v4) __attribute__((always_inline)) {                               \
              const float4 nrm = float4(*reinterpret_cast<device const bfloat4 *>(aux + ulong(m) * stream_width + n_s));\
              const float4 g = float4(bfloat4(v4));                                                                     \
              const float4 sig =                                                                                        \
                  float4(splash_sigmoid(g.x), splash_sigmoid(g.y), splash_sigmoid(g.z), splash_sigmoid(g.w));           \
              const float4 acc = mix_sum[i][q] + nrm * sig;                                                             \
              if (s == 3u) {                                                                                            \
                const bfloat4 out4 = bfloat4(acc * 0.25f);                                                              \
                const uint col_out = uint(n_s) - s_off;                                                                 \
                *reinterpret_cast<device bfloat4 *>(output + ulong(m) * hidden + col_out) = out4;                       \
                *reinterpret_cast<threadgroup bfloat4 *>(hmix_tg + uint(m - int(tile_row0)) * GGUF_TILE_COLUMNS +       \
                                                         (col_out - tile_col0)) = out4;                                 \
              } else {                                                                                                  \
                mix_sum[i][q] = acc;                                                                                    \
              }                                                                                                         \
            });                                                                                                         \
      }                                                                                                                 \
    }                                                                                                                   \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                                                    \
    const uint live_rows = min(p.rows - tile_row0, TileRows);                                                           \
    constexpr uint kSGs = TileRows / 16u;                                                                               \
    for (uint r = simd_group; r < live_rows; r += kSGs) {                                                               \
      const threadgroup bfloat *row_bf = hmix_tg + r * GGUF_TILE_COLUMNS;                                               \
      const bfloat b0 = row_bf[lane], b1 = row_bf[32u + lane];                                                          \
      const float x0 = float(b0), x1 = float(b1);                                                                       \
      const Int8Block blk = int8_activation_block(simd_max(max(fabs(x0), fabs(x1))));                                   \
      const int q0 = int8_activation_code(x0, blk.inverse), q1 = int8_activation_code(x1, blk.inverse);                 \
      const uint gr = tile_row0 + r;                                                                                    \
      const ulong at = ulong(gr) * hidden + tile_col0;                                                                  \
      prefill_int8_store_group_split32(out_codes + at, q0, q1, lane);                                                   \
      const int sum = simd_sum(q0 + q1);                                                                                \
      const bool finite = simd_all(!int8_activation_not_finite(b0) && !int8_activation_not_finite(b1));                  \
      if (lane == 0u) {                                                                                                 \
        ((device uint2 *)out_scales)[ulong(tile.x) * p.storage_rows + gr] =                                             \
            uint2(int8_activation_bits(blk.scale, finite), int8_activation_bits(blk.scale * float(sum), finite));       \
      }                                                                                                                 \
    }                                                                                                                   \
  }
#define GGUF_PREFILL_INT8_HMIX_Q8_FORMATS(F, f)                                                                         \
  GGUF_PREFILL_INT8_HMIX_Q8_KERNEL(F, f, m64, 64u)                                                                      \
  GGUF_PREFILL_INT8_HMIX_Q8_KERNEL(F, f, m128, 128u)
QUANT_PREFILL_INT8_FORMATS(GGUF_PREFILL_INT8_HMIX_Q8_FORMATS)
#undef GGUF_PREFILL_INT8_HMIX_Q8_FORMATS
#undef GGUF_PREFILL_INT8_HMIX_Q8_KERNEL

// Fused Target Greedy Argmax LM head: reduces 64 columns per tile in-register via two simd_shuffle_xors
// and updates SPLASH_TARGET_SAMPLING_SHARDS lock-free ordered-float atomic_ulong slots (0-bit diff to FP32 argmax),
// eliminating multi-GB FP32 logit DRAM writes and decode_sample_argmax_sharded reads.
kernel void gguf_prefill_int8_argmax_init(device ulong *packed [[buffer(0)]], constant uint &count [[buffer(1)]],
                                          uint tid [[thread_position_in_grid]]) {
  if (tid < count) packed[tid] = 0ull;
}

kernel void gguf_prefill_int8_argmax_unpack(device const ulong *packed [[buffer(0)]],
                                            device float *values [[buffer(1)]], device uint *indices [[buffer(2)]],
                                            constant uint &count [[buffer(3)]], uint tid [[thread_position_in_grid]]) {
  if (tid >= count) return;
  const ulong key = packed[tid];
  if (key == 0ull) {
    values[tid] = -INFINITY;
    indices[tid] = 0xFFFFFFFFu;
    return;
  }
  const uint ord = uint(key >> 32);
  const uint u = (ord & 0x80000000u) ? (ord & 0x7FFFFFFFu) : ~ord;
  values[tid] = as_type<float>(u);
  indices[tid] = ~uint(key & 0xFFFFFFFFull);
}

#define GGUF_PREFILL_INT8_ARGMAX_KERNEL(F, f)                                                                           \
  kernel void gguf_prefill_int8_m128_##f##_argmax(                                                                      \
      device const char *codes [[buffer(0)]], device const float2 *scales [[buffer(1)]],                                \
      device const uchar *w0 [[buffer(2)]], device const uchar *w1 [[buffer(3)]],                                       \
      device const uchar *meta [[buffer(4)]], device atomic_ulong *packed [[buffer(5)]],                                \
      constant GgufPrefillInt8Params &p [[buffer(6)]], uint2 tid [[threadgroup_position_in_grid]],                      \
      ushort lane [[thread_index_in_simdgroup]], ushort simd_group [[simdgroup_index_in_threadgroup]]) {                \
    const uint rows128 = (p.rows + 127u) / 128u;                                                                        \
    const uint at = tid.y * GGUF_PREFILL_INT8_WALK + tid.x;                                                             \
    if (at >= p.column_tiles * rows128) return;                                                                         \
    const uint2 tile = prefill_int8_walk(at, uint2(p.column_tiles, rows128));                                           \
    const uint row_q = simd_group >> 1, col_h = simd_group & 1;                                                         \
    const uint row_base = tile.y * 128u + row_q * 32u;                                                                  \
    if (row_base >= p.rows) return;                                                                                     \
    float best_v[kInt8RowFrags][2];                                                                                     \
    uint best_id[kInt8RowFrags][2];                                                                                     \
    _Pragma("unroll")                                                                                                   \
    for (int i = 0; i < kInt8RowFrags; ++i) {                                                                           \
      best_v[i][0] = -INFINITY; best_v[i][1] = -INFINITY;                                                               \
      best_id[i][0] = 0xFFFFFFFFu; best_id[i][1] = 0xFFFFFFFFu;                                                         \
    }                                                                                                                   \
    prefill_int8_tile_sg<F, true>(                                                                                      \
        codes, scales, w0, w1, meta,                                                                                    \
        {p.input_size, p.rows, p.storage_rows, p.out_stride, p.out_offset, p.plane_input_size}, int(row_base),          \
        int(tile.x * GGUF_TILE_COLUMNS + col_h * kInt8FragN), lane, 1.0f,                                               \
        [&](int i, int q, int, int n, float4 v4) __attribute__((always_inline)) {                                       \
          const int r = q & 1;                                                                                          \
          const uint c0 = p.out_offset + uint(n);                                                                       \
          float bv = best_v[i][r];                                                                                      \
          uint bid = best_id[i][r];                                                                                     \
          if (c0 + 0u < p.out_stride && (v4.x > bv || (v4.x == bv && (c0 + 0u) < bid))) { bv = v4.x; bid = c0 + 0u; }   \
          if (c0 + 1u < p.out_stride && (v4.y > bv || (v4.y == bv && (c0 + 1u) < bid))) { bv = v4.y; bid = c0 + 1u; }   \
          if (c0 + 2u < p.out_stride && (v4.z > bv || (v4.z == bv && (c0 + 2u) < bid))) { bv = v4.z; bid = c0 + 2u; }   \
          if (c0 + 3u < p.out_stride && (v4.w > bv || (v4.w == bv && (c0 + 3u) < bid))) { bv = v4.w; bid = c0 + 3u; }   \
          best_v[i][r] = bv;                                                                                            \
          best_id[i][r] = bid;                                                                                          \
        });                                                                                                             \
    const short2 coord = prefill_int8_coord(lane);                                                                      \
    const uint shard = (tile.x * SPLASH_TARGET_SAMPLING_SHARDS) / p.column_tiles;                                       \
    _Pragma("unroll")                                                                                                   \
    for (int i = 0; i < kInt8RowFrags; ++i) {                                                                           \
      _Pragma("unroll")                                                                                                 \
      for (int r = 0; r < 2; ++r) {                                                                                     \
        const uint m = row_base + uint(coord.y) + uint(i * kInt8FragM + r * 8);                                         \
        if (m >= p.rows) continue;                                                                                      \
        float bv = best_v[i][r];                                                                                        \
        uint bid = best_id[i][r];                                                                                       \
        {                                                                                                               \
          const float ov = simd_shuffle_xor(bv, 1);                                                                     \
          const uint oid = simd_shuffle_xor(bid, 1);                                                                    \
          if (ov > bv || (ov == bv && oid < bid)) { bv = ov; bid = oid; }                                               \
        }                                                                                                               \
        {                                                                                                               \
          const float ov = simd_shuffle_xor(bv, 8);                                                                     \
          const uint oid = simd_shuffle_xor(bid, 8);                                                                    \
          if (ov > bv || (ov == bv && oid < bid)) { bv = ov; bid = oid; }                                               \
        }                                                                                                               \
        if ((lane & 9u) == 0u && bid != 0xFFFFFFFFu) {                                                                  \
          const uint u = as_type<uint>(bv == 0.0f ? 0.0f : bv);                                                         \
          const uint ord = isnan(bv) ? 0u : ((u & 0x80000000u) ? ~u : (u | 0x80000000u));                               \
          const ulong key = (ulong(ord) << 32) | ulong(~bid);                                                           \
          const ulong slot = ulong(m) * SPLASH_TARGET_SAMPLING_SHARDS + shard;                                          \
          const uint cur_ord =                                                                                          \
              atomic_load_explicit(reinterpret_cast<device const atomic_uint *>(packed + slot) + 1,                     \
                                   memory_order_relaxed);                                                               \
          if (ord >= cur_ord) {                                                                                         \
            atomic_max_explicit(packed + slot, key, memory_order_relaxed);                                              \
          }                                                                                                             \
        }                                                                                                               \
      }                                                                                                                 \
    }                                                                                                                   \
  }
QUANT_PREFILL_INT8_FORMATS(GGUF_PREFILL_INT8_ARGMAX_KERNEL)
#undef GGUF_PREFILL_INT8_ARGMAX_KERNEL
