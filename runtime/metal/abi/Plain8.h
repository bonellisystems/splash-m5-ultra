#pragma once

// ABI contract for native full-K per-channel symmetric INT8 (GGUF_FMT_PLAIN8)
// kernels (runtime/metal/kernels/shared/plain8.metal).
// Weights live in contiguous row-major [N][K] int8_t in plane0 with [N] float
// per-row scales in meta, allowing Apple10 NAX matmul2d(..., dynamic_length_v<int>)
// to consume weights directly from device memory at 190-213 TOPS.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

struct Plain8QuantParams {
  uint32_t input_size;  // K (multiple of 32)
  uint32_t rows;        // M
};
static_assert(sizeof(Plain8QuantParams) == 8, "Plain8QuantParams is 8 bytes");

struct Plain8GemmParams {
  uint32_t input_size;        // K (multiple of 256)
  uint32_t rows;              // M
  uint32_t out_stride;        // output row stride (columns)
  uint32_t out_offset;        // column offset of this segment in output
  uint32_t plane_input_size;  // K stride in weight plane0 (usually == input_size)
  uint32_t columns;           // N (multiple of 64)
  uint32_t splits;            // K splits (1 = unsplit)
  uint32_t extra;             // streams (for hmix/hyperlow) or shards (for argmax)
};
static_assert(sizeof(Plain8GemmParams) == 32, "Plain8GemmParams is 32 bytes");

struct Plain8SplitReduceParams {
  uint32_t rows;
  uint32_t out_stride;
  uint32_t out_offset;
  uint32_t columns;
  uint32_t splits;
  uint32_t streams;
  uint32_t scale_stride;
  uint32_t _pad;
};
static_assert(sizeof(Plain8SplitReduceParams) == 32, "Plain8SplitReduceParams is 32 bytes");

struct Plain8MoeGatherParams {
  uint32_t input_size;      // K (multiple of 16)
  uint32_t routes_per_row;  // topK + sharedSlices
  uint32_t rows;            // chunk rows
  uint32_t routes;          // total routes = rows * routes_per_row
};
static_assert(sizeof(Plain8MoeGatherParams) == 16, "Plain8MoeGatherParams is 16 bytes");

struct Plain8MoeParams {
  uint32_t input_size;     // K
  uint32_t output_size;    // N
  uint32_t experts;        // routed experts count
  uint32_t floor_slots;
  uint32_t chunk_slots;
  uint32_t tiles;          // MOE_TILES_ALL
  uint32_t routes;         // total routes
  uint32_t shared_slices;  // 0, 1, or 2
};
static_assert(sizeof(Plain8MoeParams) == 32, "Plain8MoeParams is 32 bytes");

struct Plain8MoeNarrowParams {
  struct Plain8MoeParams base;
  uint32_t in_rows;
  uint32_t routes_per_row;
};
static_assert(sizeof(Plain8MoeNarrowParams) == 40, "Plain8MoeNarrowParams is 40 bytes");
