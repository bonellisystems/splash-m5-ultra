#include "metal/abi/KernelABI.h"

// One thread per copied value (ops::RowCopy).
kernel void copy_rows_bf16(device const bfloat *source [[buffer(0)]],
                           device bfloat *destination [[buffer(1)]],
                           constant RowCopyParams &p [[buffer(2)]],
                           uint index [[thread_position_in_grid]]) {
  if (index >= p.rows * p.width)
    return;
  const uint row = index / p.width, column = index % p.width;
  destination[ulong(p.destination_row + row) * p.destination_stride +
              p.destination_column + column] =
      source[ulong(p.source_row + row) * p.source_stride + p.source_column +
             column];
}

// Packs proposal rows [1 .. p.source_row] of each of `p.rows` lanes from
// [lanes * p.destination_stride, p.width] into [lanes * p.source_row, p.width].
// Uses vectorized bfloat4 copies (width % 4 == 0).
kernel void copy_draft_proposal_rows(device const bfloat *source [[buffer(0)]],
                                     device bfloat *destination [[buffer(1)]],
                                     constant RowCopyParams &p [[buffer(2)]],
                                     uint index [[thread_position_in_grid]]) {
  const uint vec_width = p.width / 4u;
  const uint total_rows = p.rows * p.source_row;
  if (index >= total_rows * vec_width)
    return;
  const uint dst_row = index / vec_width;
  const uint col4 = index % vec_width;
  const uint lane = dst_row / p.source_row;
  const uint pos = dst_row % p.source_row;
  const uint src_row = lane * p.destination_stride + pos + 1u;
  reinterpret_cast<device bfloat4 *>(destination)[ulong(dst_row) * vec_width + col4] =
      reinterpret_cast<device const bfloat4 *>(source)[ulong(src_row) * vec_width + col4];
}

// Packs prefix rows [0 .. p.source_row - 1] of each of `p.rows` lanes from
// [lanes * p.destination_stride, p.width] into [lanes * p.source_row, p.width].
kernel void copy_draft_prefix_rows(device const bfloat *source [[buffer(0)]],
                                   device bfloat *destination [[buffer(1)]],
                                   constant RowCopyParams &p [[buffer(2)]],
                                   uint index [[thread_position_in_grid]]) {
  const uint vec_width = p.width / 4u;
  const uint total_rows = p.rows * p.source_row;
  if (index >= total_rows * vec_width)
    return;
  const uint dst_row = index / vec_width;
  const uint col4 = index % vec_width;
  const uint lane = dst_row / p.source_row;
  const uint pos = dst_row % p.source_row;
  const uint src_row = lane * p.destination_stride + pos;
  reinterpret_cast<device bfloat4 *>(destination)[ulong(dst_row) * vec_width + col4] =
      reinterpret_cast<device const bfloat4 *>(source)[ulong(src_row) * vec_width + col4];
}
