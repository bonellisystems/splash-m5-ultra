#pragma once

// Parameter layouts shared by host dispatch code and Metal kernels.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#include "metal/abi/ExecutionGeometry.h"

// The taps of the GDN short convolution: a channel's input at a token and at
// the SPLASH_GDN_CONVOLUTION_TAPS - 1 tokens before it, which a state cell
// carries as that many rows of every channel.
#define SPLASH_GDN_CONVOLUTION_TAPS 4u

// The packed width, the value heads and the packed row stride of the GDN
// kernels are constants of their compiled variant and the grids give the
// tasks; the state cells' strides and a decode step's tape offsets come from
// the host.

// The prefill prepare and scan kernels.
struct GDNPrefillParams {
  uint32_t tokens;
};

static_assert(sizeof(GDNPrefillParams) == 4,
              "GDN prefill parameters are 4 bytes on both sides");

// Batched multi-sequence prefill prepare and scan kernels.
// capture_row[s]: bits 0..29 = capture token count (0 = none);
// bit 30 (GDN_BATCH_HAS_CONV_CAP) = write conv capture at capture_row;
// bit 31 (GDN_BATCH_HAS_END_CODES) = write quantized end codes after last token.
// flags bit 0 (GDN_BATCH_CAP_CODES) = rec capture uses int8 state_codec format.
#define GDN_BATCH_CAP_CODES 1u
#define GDN_BATCH_HAS_CONV_CAP (1u << 30)
#define GDN_BATCH_HAS_END_CODES (1u << 31)
#define GDN_BATCH_CAPTURE_ROW_MASK 0x3fffffffu

struct GDNPrefillBatchParams {
  uint32_t sequences;
  uint32_t max_tokens;
  uint32_t flags;
  uint32_t padding;
  uint32_t capture_row[SPLASH_MAXIMUM_BATCH_WIDTH];
};

static_assert(sizeof(GDNPrefillBatchParams) == 16 + 4 * SPLASH_MAXIMUM_BATCH_WIDTH,
              "GDN batched prefill parameters are the same size on both sides");

// flags: GDN_TILED_HEADS selects the value-head order of the GDN output, the
// out_proj input columns: without it a key head's value heads stay adjacent
// (head h at h); with it, the tiled order of GGUFs puts head h at
// (h % heads per key) * key heads + h / heads per key. GDN_SIGMOID_GATE gates
// the normalized output by sigmoid(z) (the Qwen4 architecture) instead of
// silu(z).
#define GDN_TILED_HEADS 1u
#define GDN_SIGMOID_GATE 2u
struct GDNGatePrefillParams {
  uint32_t flags;
};

static_assert(sizeof(GDNGatePrefillParams) == 4,
              "GDN prefill gate parameters are 4 bytes on both sides");

// Chunkwise WY-transform GDN prefill (C=64 tokens per chunk, D=128), with
// exact G=8 segment-parallel scan for chunks >= 32 and fused state+out+gate.
#define SPLASH_GDN_FLA_CHUNK 64u
#define SPLASH_GDN_FLA_SEGMENTS 8u
#define SPLASH_GDN_FLA_PAR_MIN_CHUNKS 32u

struct GDNFlaParams {
  uint32_t tokens;
  uint32_t chunks;
  uint32_t flags;    // Same bits as GDNGatePrefillParams (GDN_TILED_HEADS, GDN_SIGMOID_GATE).
  uint32_t segments; // 1 (serial fused) or SPLASH_GDN_FLA_SEGMENTS (G=8 segment-parallel).
};

static_assert(sizeof(GDNFlaParams) == 16,
              "GDN FLA prefill parameters are 16 bytes on both sides");

inline constexpr uint64_t gdn_fla_align256(uint64_t n) { return (n + 255u) & ~uint64_t(255u); }
inline constexpr uint64_t gdn_fla_wu_bytes(uint32_t value_heads, uint32_t head_dim, uint32_t chunks) {
  return gdn_fla_align256(uint64_t(chunks) * value_heads * SPLASH_GDN_FLA_CHUNK * head_dim * 2u);
}
inline constexpr uint64_t gdn_fla_aqk_bytes(uint32_t value_heads, uint32_t chunks) {
  return gdn_fla_align256(uint64_t(chunks) * value_heads * SPLASH_GDN_FLA_CHUNK * SPLASH_GDN_FLA_CHUNK * 2u);
}
inline constexpr uint64_t gdn_fla_gamma_bytes(uint32_t value_heads, uint32_t chunks) {
  return gdn_fla_align256(uint64_t(chunks) * value_heads * SPLASH_GDN_FLA_CHUNK * 4u);
}
inline constexpr uint64_t gdn_fla_seg_matrix_bytes(uint32_t value_heads, uint32_t head_dim, uint32_t count) {
  return gdn_fla_align256(uint64_t(count) * value_heads * head_dim * head_dim * 4u);
}
inline constexpr uint64_t gdn_fla_seg_scratch_bytes(uint32_t value_heads, uint32_t head_dim, uint32_t chunks) {
  if (chunks < SPLASH_GDN_FLA_PAR_MIN_CHUNKS) return 0;
  // FP32 segment boundary state buffers: H_b1 (1), B_seg (G-1), M_seg (G-1), H_bounds (G-2).
  return gdn_fla_seg_matrix_bytes(value_heads, head_dim, 1u) +
         2u * gdn_fla_seg_matrix_bytes(value_heads, head_dim, SPLASH_GDN_FLA_SEGMENTS - 1u) +
         gdn_fla_seg_matrix_bytes(value_heads, head_dim, SPLASH_GDN_FLA_SEGMENTS - 2u);
}
inline constexpr uint64_t gdn_fla_scratch_bytes(uint32_t value_heads, uint32_t head_dim, uint32_t max_tokens) {
  const uint32_t chunks = max_tokens / SPLASH_GDN_FLA_CHUNK;
  if (!chunks) return 0;
  return 2u * gdn_fla_wu_bytes(value_heads, head_dim, chunks) +
         gdn_fla_aqk_bytes(value_heads, chunks) +
         2u * gdn_fla_gamma_bytes(value_heads, chunks) +
         gdn_fla_seg_scratch_bytes(value_heads, head_dim, chunks);
}

// A decode step leaves its rows on the lane's tape: one layer's holds room
// for SPLASH_TARGET_VERIFY_ROWS rows and, each field for every row of the
// lane's block in turn, the rows' convolution inputs ([conv_dim] bf16), their
// k then v rows ([key_width + value_width] bf16), decay ([value_heads] fp32)
// and beta ([value_heads] bf16). The lane's next step folds the path of rows
// it accepted into the state before its own (GDN::addDecode).
inline constexpr uint64_t gdn_tape_kv_offset(uint32_t conv_dim) {
  return uint64_t(SPLASH_TARGET_VERIFY_ROWS) * conv_dim * 2;
}
inline constexpr uint64_t gdn_tape_decay_offset(uint32_t conv_dim,
                                                uint32_t kv_width) {
  return gdn_tape_kv_offset(conv_dim) +
         uint64_t(SPLASH_TARGET_VERIFY_ROWS) * kv_width * 2;
}
inline constexpr uint64_t gdn_tape_beta_offset(uint32_t conv_dim,
                                               uint32_t kv_width,
                                               uint32_t value_heads) {
  return gdn_tape_decay_offset(conv_dim, kv_width) +
         uint64_t(SPLASH_TARGET_VERIFY_ROWS) * value_heads * 4;
}
// One layer's tape, a multiple of 16 bytes.
inline constexpr uint64_t gdn_tape_layer_bytes(uint32_t conv_dim,
                                               uint32_t kv_width,
                                               uint32_t value_heads) {
  return (gdn_tape_beta_offset(conv_dim, kv_width, value_heads) +
          uint64_t(SPLASH_TARGET_VERIFY_ROWS) * value_heads * 2 + 15) /
         16 * 16;
}

struct GDNDecodeBatchParams {
  uint32_t flags; // As in GDNGatePrefillParams.
  uint32_t layer;
  uint64_t conv_layer_bytes;
  uint64_t recurrent_layer_bytes;
  uint64_t convolution_state_bytes;
  // Per lane, byte offsets in the tape buffer of this layer's tape of the
  // lane's previous step (the pending rows) and of this step, and the path
  // of rows of the previous step the lane accepted and its state does not
  // hold yet: a row mask (metal/abi/VerifyTree.h), none after a prefill.
  uint64_t pending_tape[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint64_t step_tape[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint32_t pending_path[SPLASH_MAXIMUM_BATCH_WIDTH];
};

static_assert(sizeof(GDNDecodeBatchParams) == 32 + 20 * SPLASH_MAXIMUM_BATCH_WIDTH,
              "GDN decode parameters are the same size on both sides");

// A fold of the first `rows` rows of a lane's accepted path of its step alone
// (GDN::addFold): the state cells' strides, as in GDNDecodeBatchParams; the
// cached cell's recurrent layers' (codes_layer_bytes apart from its
// convolution_state_bytes, as ops::StateCodec stores them); and the byte
// offset in the tape buffer of the step's first layer's tape, which the next
// layers' follow gdn_tape_layer_bytes apart.
struct GDNFoldParams {
  uint64_t conv_layer_bytes;
  uint64_t recurrent_layer_bytes;
  uint64_t convolution_state_bytes;
  uint64_t codes_layer_bytes;
  uint64_t step_tape;
  uint32_t rows;
  uint32_t padding;
};

static_assert(sizeof(GDNFoldParams) == 48,
              "GDN fold parameters are 48 bytes on both sides");
