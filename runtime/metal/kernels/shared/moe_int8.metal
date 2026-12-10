// The MoE experts' prefill passes on int8 activations (ops/MoE.cpp): the dense prefill's int8 tile
// (kernels/common/gguf_prefill_int8_tile.h) over the grouping's tiles (kernels/shared/moe.metal), each tile's expert
// reached as the staged passes reach it (moe_gguf_segment), in af4g64 or af5g64 (quant_moe_int8_format).
#include "metal/abi/MoE.h"
#include "metal/kernels/common/gguf_prefill_int8_tile.h"
#include "metal/kernels/common/int8_activations.h"
#include "metal/kernels/common/moe_expert_slab.h"

#include <metal_stdlib>
using namespace metal;

// Copies each grouped row's codes and scales from its chunk row's, so every expert tile is a dense matrix of its
// live rows. Threadgroup (tile, part) copies the part's 256 codes of the tile's rows, sixteen rows at once, each
// thread sixteen codes of one row, and its four 64-input groups' scales.
kernel void moe_gather_int8(device const char *codes [[buffer(0)]], device const float2 *scales [[buffer(1)]],
                            device const uint *grouped_routes [[buffer(2)]],
                            device const MoeTileDescriptor *tiles [[buffer(3)]],
                            device const uint *tile_count [[buffer(4)]], device char *grouped_codes [[buffer(5)]],
                            device float2 *grouped_scales [[buffer(6)]],
                            constant MoeGatherInt8Params &p [[buffer(7)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint thread_index [[thread_index_in_threadgroup]]) {
  if (group.x >= *tile_count) return;
  const MoeTileDescriptor tile = tiles[group.x];
  const uint lane = thread_index % 16, column = group.y * 256 + lane * 16;
  for (uint row = tile.first_row + thread_index / 16; row < tile.first_row + tile.rows; row += 16) {
    const uint source = grouped_routes[row] / p.routes_per_row;
    *reinterpret_cast<device uint4 *>(grouped_codes + ulong(row) * p.input_size + column) =
        *reinterpret_cast<device const uint4 *>(codes + ulong(source) * p.input_size + column);
    if (lane < 4) {
      const uint g = group.y * 4 + lane;
      grouped_scales[ulong(g) * p.routes + row] = scales[ulong(g) * p.rows + source];
    }
  }
}

kernel void moe_gather_int8_512(device const char *codes [[buffer(0)]], device const float2 *scales [[buffer(1)]],
                                device const uint *grouped_routes [[buffer(2)]],
                                device const MoeTileDescriptor *tiles [[buffer(3)]],
                                device const uint *tile_count [[buffer(4)]], device char *grouped_codes [[buffer(5)]],
                                device float2 *grouped_scales [[buffer(6)]],
                                constant MoeGatherInt8Params &p [[buffer(7)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint thread_index [[thread_index_in_threadgroup]]) {
  if (group.x >= *tile_count) return;
  const MoeTileDescriptor tile = tiles[group.x];
  const uint lane = thread_index & 31u, column = group.y * 512u + lane * 16u;
  for (uint row = tile.first_row + (thread_index >> 5u); row < tile.first_row + tile.rows; row += 8u) {
    const uint source = grouped_routes[row] / p.routes_per_row;
    *reinterpret_cast<device uint4 *>(grouped_codes + ulong(row) * p.input_size + column) =
        *reinterpret_cast<device const uint4 *>(codes + ulong(source) * p.input_size + column);
    if (lane < 8u) {
      const uint g = group.y * 8u + lane;
      grouped_scales[ulong(g) * p.routes + row] = scales[ulong(g) * p.rows + source];
    }
  }
}

// Segment helper for moe_expert_int8*:
// - Shared == 0: routed-only (shared tiles with tile.expert >= p.experts return early).
// - Shared == 1 or 2: routed + Shared shared slices.
// - Shared == 3: shared-only (routed tiles with tile.expert < p.experts return early).
template <uint Shared>
inline MoeGgufSegment moe_int8_segment(uint expert, uint experts, uint input_size, uint output_size,
                                       uint routed_format, uint shared_format, device const uint *slots,
                                       constant ulong *chunks, uint floor_slots, uint chunk_slots, uint projection,
                                       device uchar *shared_w0, device uchar *shared_w1, device uchar *shared_meta) {
  if constexpr (Shared == 3u) {
    constant QuantFormat &f = kQuantFormats[shared_format];
    return moe_gguf_planes(f, shared_format, shared_w0, shared_w1, shared_meta,
                           ulong(expert - experts) * output_size, input_size / 32u);
  }
  return moe_gguf_segment<Shared>(expert, experts, input_size, output_size, routed_format, shared_format, slots,
                                  chunks, floor_slots, chunk_slots, projection, shared_w0, shared_w1, shared_meta);
}

// An expert pass of the grouping's tiles: threadgroup (x, y) computes column tile x of tile moe_first_tile + y with
// its expert's weights, the tile's rows (at most GGUF_PREFILL_INT8_ROWS, the grouping's tile_rows) as the dense tile's
// one row tile, its sums times its expert's scale of the projection (moe_expert_scale). The up pass (EpUpWithGate)
// multiplies by the gate the gate pass wrote to `output`, each element in place: the thread that writes an element
// has read its gate there.
template <uint F, GgufEpilogue Ep, uint Shared, uint Projection>
kernel void moe_expert_int8(device const char *codes [[buffer(0)]], device const float2 *scales [[buffer(1)]],
                            device const MoeTileDescriptor *tiles [[buffer(2)]],
                            device const uint *tile_count [[buffer(3)]], device uchar *sw0 [[buffer(4)]],
                            device uchar *sw1 [[buffer(5)]], device uchar *smeta [[buffer(6)]],
                            device bfloat *output [[buffer(7)]], device const uint *slots [[buffer(8)]],
                            device const float *expert_scales [[buffer(9)]],
                            constant MoeInt8ExpertParams &p [[buffer(10)]], constant ulong *chunks [[buffer(11)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            ushort lane [[thread_index_in_simdgroup]],
                            ushort simd_group [[simdgroup_index_in_threadgroup]]) {
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  if constexpr (Shared == 0u) {
    if (tile.expert >= p.experts) return;
  } else if constexpr (Shared == 3u) {
    if (tile.expert < p.experts) return;
  }
  const MoeGgufSegment s =
      moe_int8_segment<Shared>(tile.expert, p.experts, p.input_size, p.output_size, p.routed_format, p.shared_format,
                               slots, chunks, p.floor_slots, p.chunk_slots, Projection, sw0, sw1, smeta);
  const ulong out = ulong(tile.first_row) * p.output_size;
  prefill_int8_tile<F, Ep>(codes + ulong(tile.first_row) * p.input_size, scales + tile.first_row, s.w0, s.w1,
                           s.meta, output + out, output + out,
                           {p.input_size, tile.rows, p.routes, p.output_size, 0, p.input_size},
                           uint2(group.x, 0), lane, simd_group,
                           moe_expert_scale(expert_scales, tile.expert, p.experts, Projection));
}

// M128 int8 expert pass (gate, up, down): 8 simdgroups = 4 row-quarters (32 rows each) x 2 column-halves (32 cols each).
// Zero threadgroup memory, zero barriers, 4x L1 weight reuse across all 4 row-quarters on the same core!
template <uint F, GgufEpilogue Ep, uint Shared, uint Projection>
kernel void moe_expert_int8_m128(
    device const char *codes [[buffer(0)]], device const float2 *scales [[buffer(1)]],
    device const MoeTileDescriptor *tiles [[buffer(2)]], device const uint *tile_count [[buffer(3)]],
    device uchar *sw0 [[buffer(4)]], device uchar *sw1 [[buffer(5)]], device uchar *smeta [[buffer(6)]],
    device bfloat *output [[buffer(7)]], device const uint *slots [[buffer(8)]],
    device const float *expert_scales [[buffer(9)]], constant MoeInt8ExpertParams &p [[buffer(10)]],
    constant ulong *chunks [[buffer(11)]], uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort simd_group [[simdgroup_index_in_threadgroup]]) {
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  if constexpr (Shared == 0u) {
    if (tile.expert >= p.experts) return;
  } else if constexpr (Shared == 3u) {
    if (tile.expert < p.experts) return;
  }
  const uint row_q = simd_group >> 1;
  const uint col_h = simd_group & 1;
  const uint row_base = row_q * 32u;
  if (row_base >= tile.rows) return;
  const MoeGgufSegment s =
      moe_int8_segment<Shared>(tile.expert, p.experts, p.input_size, p.output_size, p.routed_format, p.shared_format,
                               slots, chunks, p.floor_slots, p.chunk_slots, Projection, sw0, sw1, smeta);
  const ulong out_base = ulong(tile.first_row) * p.output_size;
  const float sc = moe_expert_scale(expert_scales, tile.expert, p.experts, Projection);
  const PrefillInt8Shape shape{p.input_size, tile.rows, p.routes, p.output_size, 0, p.input_size};
  prefill_int8_tile_sg<F, true>(codes + ulong(tile.first_row) * p.input_size, scales + tile.first_row, s.w0, s.w1,
                                s.meta, shape, int(row_base), int(group.x * GGUF_TILE_COLUMNS + col_h * kInt8FragN),
                                lane, sc, [&](int, int, int m, int n, float4 v4) __attribute__((always_inline)) {
                                  const ulong o = out_base + ulong(m) * p.output_size + uint(n);
                                  *reinterpret_cast<device bfloat4 *>(output + o) = gguf_epilogue4<Ep>(v4, output, o);
                                });
}

// Adaptive half64 M128 down pass (4 SGs = 128 threads, 64x64 per active half64):
// splits 128-row buckets into two 64-row sub-tiles via group.x (col_tile = group.x >> 1, half64 = group.x & 1),
// immediately returning for tail tiles with <= 64 rows (matching gate_up_q8).
template <uint F, uint Shared>
kernel void moe_expert_int8_m128_h64_down(
    device const char *codes [[buffer(0)]], device const float2 *scales [[buffer(1)]],
    device const MoeTileDescriptor *tiles [[buffer(2)]], device const uint *tile_count [[buffer(3)]],
    device uchar *sw0 [[buffer(4)]], device uchar *sw1 [[buffer(5)]], device uchar *smeta [[buffer(6)]],
    device bfloat *output [[buffer(7)]], device const uint *slots [[buffer(8)]],
    device const float *expert_scales [[buffer(9)]], constant MoeInt8ExpertParams &p [[buffer(10)]],
    constant ulong *chunks [[buffer(11)]], uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort simd_group [[simdgroup_index_in_threadgroup]]) {
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  if constexpr (Shared == 0u) {
    if (tile.expert >= p.experts) return;
  } else if constexpr (Shared == 3u) {
    if (tile.expert < p.experts) return;
  }
  const uint col_tile = group.x >> 1u;
  const uint tile_row0 = (group.x & 1u) * 64u;
  if (tile_row0 >= tile.rows) return;
  const uint live64 = min(tile.rows - tile_row0, 64u);
  const uint row_h = simd_group >> 1u, col_h = simd_group & 1u;
  const uint row_base = row_h * 32u;
  if (row_base >= live64) return;
  const MoeGgufSegment s =
      moe_int8_segment<Shared>(tile.expert, p.experts, p.input_size, p.output_size, p.routed_format, p.shared_format,
                               slots, chunks, p.floor_slots, p.chunk_slots, 2u, sw0, sw1, smeta);
  const ulong out_base = ulong(tile.first_row + tile_row0) * p.output_size;
  const float sc = moe_expert_scale(expert_scales, tile.expert, p.experts, 2u);
  const PrefillInt8Shape shape{p.input_size, live64, p.routes, p.output_size, 0, p.input_size};
  prefill_int8_tile_sg<F, true>(
      codes + ulong(tile.first_row + tile_row0) * p.input_size, scales + (tile.first_row + tile_row0), s.w0, s.w1,
      s.meta, shape, int(row_base), int(col_tile * GGUF_TILE_COLUMNS + col_h * kInt8FragN), lane, sc,
      [&](int, int, int m, int n, float4 v4) __attribute__((always_inline)) {
        const ulong o = out_base + ulong(m) * p.output_size + uint(n);
        *reinterpret_cast<device bfloat4 *>(output + o) = bfloat4(v4);
      });
}

// M64 int8 expert pass (4 SGs = 2 row-halves x 2 col-halves).
template <uint F, GgufEpilogue Ep, uint Shared, uint Projection>
kernel void moe_expert_int8_m64(
    device const char *codes [[buffer(0)]], device const float2 *scales [[buffer(1)]],
    device const MoeTileDescriptor *tiles [[buffer(2)]], device const uint *tile_count [[buffer(3)]],
    device uchar *sw0 [[buffer(4)]], device uchar *sw1 [[buffer(5)]], device uchar *smeta [[buffer(6)]],
    device bfloat *output [[buffer(7)]], device const uint *slots [[buffer(8)]],
    device const float *expert_scales [[buffer(9)]], constant MoeInt8ExpertParams &p [[buffer(10)]],
    constant ulong *chunks [[buffer(11)]], uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort simd_group [[simdgroup_index_in_threadgroup]]) {
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  if constexpr (Shared == 0u) {
    if (tile.expert >= p.experts) return;
  } else if constexpr (Shared == 3u) {
    if (tile.expert < p.experts) return;
  }
  const uint row_h = simd_group >> 1, col_h = simd_group & 1;
  const uint row_base = row_h * 32u;
  if (row_base >= tile.rows) return;
  const MoeGgufSegment s =
      moe_int8_segment<Shared>(tile.expert, p.experts, p.input_size, p.output_size, p.routed_format, p.shared_format,
                               slots, chunks, p.floor_slots, p.chunk_slots, Projection, sw0, sw1, smeta);
  const ulong out_base = ulong(tile.first_row) * p.output_size;
  const float sc = moe_expert_scale(expert_scales, tile.expert, p.experts, Projection);
  const PrefillInt8Shape shape{p.input_size, tile.rows, p.routes, p.output_size, 0, p.input_size};
  prefill_int8_tile_sg<F, true>(codes + ulong(tile.first_row) * p.input_size, scales + tile.first_row, s.w0, s.w1, s.meta,
                                shape, int(row_base), int(group.x * GGUF_TILE_COLUMNS + col_h * kInt8FragN), lane, sc,
                                [&](int, int, int m, int n, float4 v4) __attribute__((always_inline)) {
                                  const ulong o = out_base + ulong(m) * p.output_size + uint(n);
                                  *reinterpret_cast<device bfloat4 *>(output + o) = gguf_epilogue4<Ep>(v4, output, o);
                                });
}

// Fused parallel 4-gate + 4-up + SiLU + inline int8 quantization (8 SGs = 256 threads, 8 KiB TGEM):
// Gate SGs (even) and up SGs (odd) share the same 64 input rows simultaneously in L1; up keeps its 8 bfloat4
// outputs in registers across the barrier to eliminate a second 8 KiB up buffer (4 TGs/core TGEM footprint).
// For TileRows == 128, group.x splits each 128-row expert tile into two 64-row sub-tiles (col_tile = group.x >> 1,
// half64 = group.x & 1), immediately returning for experts with <= 64 rows while keeping M128 descriptors for down.
template <uint F, uint Shared, uint TileRows, uint SGs>
kernel void moe_expert_int8_gate_up_q8(
    device const char *codes [[buffer(0)]], device const float2 *scales [[buffer(1)]],
    device const MoeTileDescriptor *tiles [[buffer(2)]], device const uint *tile_count [[buffer(3)]],
    device uchar *gsw0 [[buffer(4)]], device uchar *gsw1 [[buffer(5)]], device uchar *gsmeta [[buffer(6)]],
    device uchar *usw0 [[buffer(7)]], device uchar *usw1 [[buffer(8)]], device uchar *usmeta [[buffer(9)]],
    device char *out_codes [[buffer(10)]], device float2 *out_scales [[buffer(11)]],
    device const uint *slots [[buffer(12)]], device const float *expert_scales [[buffer(13)]],
    constant MoeInt8ExpertParams &p [[buffer(14)]], constant ulong *chunks [[buffer(15)]],
    uint2 group [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
    ushort simd_group [[simdgroup_index_in_threadgroup]]) {
  static_assert(SGs == 8u, "parallel gate_up_q8 uses 8 simdgroups (4 gate + 4 up)");
  threadgroup bfloat act_tg[64u * GGUF_TILE_COLUMNS];
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  if constexpr (Shared == 0u) {
    if (tile.expert >= p.experts) return;
  } else if constexpr (Shared == 3u) {
    if (tile.expert < p.experts) return;
  }
  const uint col_tile = (TileRows == 128u) ? (group.x >> 1u) : group.x;
  const uint tile_row0 = (TileRows == 128u) ? ((group.x & 1u) * 64u) : 0u;
  if (tile_row0 >= tile.rows) return;
  const uint live64 = min(tile.rows - tile_row0, 64u);
  const uint up = simd_group & 1u;
  const uint row_h = (simd_group >> 1u) & 1u;
  const uint col_h = simd_group >> 2u;
  const uint row_base = row_h * 32u;
  const uint col_tile_base = col_tile * GGUF_TILE_COLUMNS;
  bfloat4 up_reg[kInt8RowFrags][4];
  if (row_base < live64) {
    const MoeGgufSegment seg =
        up ? moe_int8_segment<Shared>(tile.expert, p.experts, p.input_size, p.output_size, p.routed_format,
                                      p.shared_format, slots, chunks, p.floor_slots, p.chunk_slots, 1, usw0, usw1,
                                      usmeta)
           : moe_int8_segment<Shared>(tile.expert, p.experts, p.input_size, p.output_size, p.routed_format,
                                      p.shared_format, slots, chunks, p.floor_slots, p.chunk_slots, 0, gsw0, gsw1,
                                      gsmeta);
    const float sc = moe_expert_scale(expert_scales, tile.expert, p.experts, up ? 1 : 0);
    const PrefillInt8Shape shape{p.input_size, live64, p.routes, p.output_size, 0, p.input_size};
    device const char *tile_codes = codes + ulong(tile.first_row + tile_row0) * p.input_size;
    device const float2 *tile_scales = scales + (tile.first_row + tile_row0);
    const int col_sg = int(col_tile_base + col_h * kInt8FragN);
    prefill_int8_tile_sg<F, true>(tile_codes, tile_scales, seg.w0, seg.w1, seg.meta, shape, int(row_base), col_sg, lane,
                                  sc, [&](int i, int q, int m, int n, float4 v4) __attribute__((always_inline)) {
                                    if (!up) {
                                      const uint cn = uint(n) - col_tile_base;
                                      *reinterpret_cast<threadgroup bfloat4 *>(act_tg + uint(m) * GGUF_TILE_COLUMNS +
                                                                               cn) = bfloat4(v4);
                                    } else {
                                      up_reg[i][q] = bfloat4(v4);
                                    }
                                  });
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (up && row_base < live64) {
    const short2 coord = prefill_int8_coord(lane);
#pragma unroll
    for (int i = 0; i < kInt8RowFrags; ++i)
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const uint m = row_base + uint(coord.y) + uint(i * kInt8FragM) + uint((q & 1) * 8);
        if (m >= live64) continue;
        const uint cn = col_h * uint(kInt8FragN) + uint(coord.x) + uint(16 * (q >> 1));
        threadgroup bfloat4 *gp = reinterpret_cast<threadgroup bfloat4 *>(act_tg + m * GGUF_TILE_COLUMNS + cn);
        const float4 g4 = float4(*gp);
        const float4 u4 = float4(up_reg[i][q]);
        *gp = bfloat4(float4(u4.x * splash_silu(g4.x), u4.y * splash_silu(g4.y), u4.z * splash_silu(g4.z),
                             u4.w * splash_silu(g4.w)));
      }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = simd_group; r < live64; r += SGs) {
    const threadgroup bfloat *row_bf = act_tg + r * GGUF_TILE_COLUMNS;
    const bfloat b0 = row_bf[lane], b1 = row_bf[32u + lane];
    const float x0 = float(b0), x1 = float(b1);
    const Int8Block blk = int8_activation_block(simd_max(max(fabs(x0), fabs(x1))));
    const int q0 = int8_activation_code(x0, blk.inverse), q1 = int8_activation_code(x1, blk.inverse);
    const uint gr = tile.first_row + tile_row0 + r;
    const ulong at = ulong(gr) * p.output_size + col_tile_base;
    prefill_int8_store_group_split32(out_codes + at, q0, q1, lane);
    const int sum = simd_sum(q0 + q1);
    const bool finite = simd_all(!int8_activation_not_finite(b0) && !int8_activation_not_finite(b1));
    if (lane == 0u) {
      ((device uint2 *)out_scales)[ulong(col_tile) * p.routes + gr] =
          uint2(int8_activation_bits(blk.scale, finite), int8_activation_bits(blk.scale * float(sum), finite));
    }
  }
}

using MoeExpertInt8Kernel = void(device const char *, device const float2 *, device const MoeTileDescriptor *,
                                 device const uint *, device uchar *, device uchar *, device uchar *, device bfloat *,
                                 device const uint *, device const float *, constant MoeInt8ExpertParams &,
                                 constant ulong *, uint2, ushort, ushort);
using MoeExpertInt8GateUpQ8Kernel = void(device const char *, device const float2 *, device const MoeTileDescriptor *,
                                         device const uint *, device uchar *, device uchar *, device uchar *,
                                         device uchar *, device uchar *, device uchar *, device char *,
                                         device float2 *, device const uint *, device const float *,
                                         constant MoeInt8ExpertParams &, constant ulong *, uint2, ushort, ushort);
// moe_expert_int8_<format>_<pass><slices suffix>: the gate (plain), up (times the gate's SiLU) and down passes,
// plus M64 and M128 multi-row-block variants and fused gate_up_q8.
#define MOE_EXPERT_INT8(F, f, Shared, suffix)                                                                         \
  template [[host_name("moe_expert_int8_" #f "_gate" suffix)]] kernel MoeExpertInt8Kernel                            \
      moe_expert_int8<F, EpNone, Shared, 0>;                                                                         \
  template [[host_name("moe_expert_int8_" #f "_up" suffix)]] kernel MoeExpertInt8Kernel                              \
      moe_expert_int8<F, EpUpWithGate, Shared, 1>;                                                                   \
  template [[host_name("moe_expert_int8_" #f "_down" suffix)]] kernel MoeExpertInt8Kernel                            \
      moe_expert_int8<F, EpNone, Shared, 2>;                                                                         \
  template [[host_name("moe_expert_int8_m64_" #f "_gate" suffix)]] kernel MoeExpertInt8Kernel                        \
      moe_expert_int8_m64<F, EpNone, Shared, 0>;                                                                     \
  template [[host_name("moe_expert_int8_m64_" #f "_up" suffix)]] kernel MoeExpertInt8Kernel                          \
      moe_expert_int8_m64<F, EpUpWithGate, Shared, 1>;                                                               \
  template [[host_name("moe_expert_int8_m64_" #f "_down" suffix)]] kernel MoeExpertInt8Kernel                        \
      moe_expert_int8_m64<F, EpNone, Shared, 2>;                                                                     \
  template [[host_name("moe_expert_int8_m64_" #f "_gate_up_q8" suffix)]] kernel MoeExpertInt8GateUpQ8Kernel          \
      moe_expert_int8_gate_up_q8<F, Shared, 64, 8>;                                                                  \
  template [[host_name("moe_expert_int8_m128_" #f "_gate" suffix)]] kernel MoeExpertInt8Kernel                       \
      moe_expert_int8_m128<F, EpNone, Shared, 0>;                                                                    \
  template [[host_name("moe_expert_int8_m128_" #f "_up" suffix)]] kernel MoeExpertInt8Kernel                         \
      moe_expert_int8_m128<F, EpUpWithGate, Shared, 1>;                                                              \
  template [[host_name("moe_expert_int8_m128_" #f "_down" suffix)]] kernel MoeExpertInt8Kernel                       \
      moe_expert_int8_m128<F, EpNone, Shared, 2>;                                                                    \
  template [[host_name("moe_expert_int8_m128_h64_" #f "_down" suffix)]] kernel MoeExpertInt8Kernel                   \
      moe_expert_int8_m128_h64_down<F, Shared>;                                                                      \
  template [[host_name("moe_expert_int8_m128_" #f "_gate_up_q8" suffix)]] kernel MoeExpertInt8GateUpQ8Kernel         \
      moe_expert_int8_gate_up_q8<F, Shared, 128, 8>;
MOE_EXPERT_INT8(GGUF_FMT_AF4G64, af4g64, 0, "_s0")
MOE_EXPERT_INT8(GGUF_FMT_AF5G64, af5g64, 0, "_s0")
MOE_EXPERT_INT8(GGUF_FMT_AF8G64, af8g64, 0, "_s0")
MOE_EXPERT_INT8(GGUF_FMT_Q80, q80, 0, "_s0")
MOE_EXPERT_INT8(GGUF_FMT_AF4G64, af4g64, 1, "")
MOE_EXPERT_INT8(GGUF_FMT_AF5G64, af5g64, 1, "")
MOE_EXPERT_INT8(GGUF_FMT_AF8G64, af8g64, 1, "")
MOE_EXPERT_INT8(GGUF_FMT_Q80, q80, 1, "")
MOE_EXPERT_INT8(GGUF_FMT_AF4G64, af4g64, 2, "_s2")
MOE_EXPERT_INT8(GGUF_FMT_AF5G64, af5g64, 2, "_s2")
MOE_EXPERT_INT8(GGUF_FMT_AF8G64, af8g64, 2, "_s2")
MOE_EXPERT_INT8(GGUF_FMT_Q80, q80, 2, "_s2")
MOE_EXPERT_INT8(GGUF_FMT_AF4G64, af4g64, 3, "_shared")
MOE_EXPERT_INT8(GGUF_FMT_AF5G64, af5g64, 3, "_shared")
MOE_EXPERT_INT8(GGUF_FMT_AF8G64, af8g64, 3, "_shared")
MOE_EXPERT_INT8(GGUF_FMT_Q80, q80, 3, "_shared")
#undef MOE_EXPERT_INT8
