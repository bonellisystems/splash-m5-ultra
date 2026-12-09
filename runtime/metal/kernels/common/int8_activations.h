#pragma once
#include <metal_stdlib>
using namespace metal;

// The int8-activation quantizers' rule, shared by gguf_rotate_int8 (a row's rotation block),
// gguf_prefill_int8_quantize (a row's 64-input group) and the attention tiles' INT8 queries (a fused row), each of
// which reduces its block's largest magnitude m itself:
// - an input x codes as q = clamp(rint(x * (127 / m)), -127, 127), ties to even, and stands for q * s, s = m / 127;
//   both quotients are correctly rounded (precise::divide, where fast math's divide is within 2.5 ulp), so a host
//   reference computes the same codes and scales bit for bit;
// - a block whose m is 2^-100 or less, zero among them, codes as zeros with scale 0: its products, 2^-100 times the
//   weights at most, vanish beside those of any input of normal size, and 127 / m stays finite (it overflows below
//   2^-121);
// - a block holding an infinity or a NaN, whose codes alone would round to finite values, takes a NaN scale, made
//   from its bits so that fast math cannot fold it, and its row goes on in NaN as it would in bf16: a projection's
//   outputs are not finite; an attention row's scores and softmax statistics are NaN, which the reduce writes as a
//   row of zeros.
struct Int8Block {
  float scale;    // s
  float inverse;  // 127 / m
};
inline Int8Block int8_activation_block(float largest) {
  const bool coded = largest > 0x1p-100f;
  return {coded ? precise::divide(largest, 127.0f) : 0.0f, coded ? precise::divide(127.0f, largest) : 0.0f};
}
// The code of input x, or of four, in a block of inverse `inverse`.
inline int int8_activation_code(float x, float inverse) { return int(clamp(rint(x * inverse), -127.0f, 127.0f)); }
inline int4 int8_activation_code(float4 x, float inverse) { return int4(clamp(rint(x * inverse), -127.0f, 127.0f)); }
// A block's value, its scale or a product of it, as stored: its bits, or a NaN's where the block is not finite.
inline uint int8_activation_bits(float value, bool finite) { return finite ? as_type<uint>(value) : 0x7fc00000u; }
// A bf16 input is found non-finite by its exponent bits: fast math may fold isfinite() to true.
inline bool int8_activation_not_finite(bfloat value) { return (as_type<ushort>(value) & 0x7f80) == 0x7f80; }
inline bool int8_activation_not_finite(bfloat4 value) {
  return any((as_type<ushort4>(value) & ushort(0x7f80)) == ushort(0x7f80));
}
// The schedule position, within its 32-group, of the input at slot s of the planes.
inline uint prefill_int8_position(uint slot) {
  const uint c = slot >> 3, u = slot & 7;
  return 16 * (c >> 1) + 4 * (2 * (c & 1) + ((u >> 1) & 1)) + (((u & 1) << 1) | (u >> 2));
}

// Coalesced 64-byte int8 code store via register simd_shuffle (zero threadgroup memory, zero barrier).
// Input layout: lane l holds codes for elements (l, 32 + l).
// Since prefill_int8_position(quant_slot(e)) == ((e << 1) | (e >> 4)) & 31, word w (0..7) packs
// elements (2w, 16 + 2w, 2w + 1, 16 + 2w + 1) for each 32-element half.
inline void prefill_int8_store_group_split32(device char *codes_at, int q0, int q1, ushort lane) {
  const ushort pq = ushort(uchar(char(q0))) | (ushort(uchar(char(q1))) << 8);
  const uint w = lane & 7u;
  const uint sh = lane & 8u;
  const uint b0 = (uint(simd_shuffle(pq, 2u * w)) >> sh) & 0xFFu;
  const uint b1 = (uint(simd_shuffle(pq, 16u + 2u * w)) >> sh) & 0xFFu;
  const uint b2 = (uint(simd_shuffle(pq, 2u * w + 1u)) >> sh) & 0xFFu;
  const uint b3 = (uint(simd_shuffle(pq, 16u + 2u * w + 1u)) >> sh) & 0xFFu;
  if (lane < 16u)
    reinterpret_cast<device uint *>(codes_at)[lane] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

// Coalesced 64-byte int8 code store via 2 register simd_shuffles (zero threadgroup memory, zero barrier).
// Input layout: lane l holds codes for contiguous pair (2*l, 2*l + 1).
inline void prefill_int8_store_group_pairs(device char *codes_at, int q0, int q1, ushort lane) {
  const ushort pq = ushort(uchar(char(q0))) | (ushort(uchar(char(q1))) << 8);
  const uint base_l = (lane & 8u) << 1;
  const uint w = lane & 7u;
  const uint p_lo = uint(simd_shuffle(pq, base_l + w));
  const uint p_hi = uint(simd_shuffle(pq, base_l + 8u + w));
  if (lane < 16u)
    reinterpret_cast<device uint *>(codes_at)[lane] =
        (p_lo & 0xFFu) | ((p_hi & 0xFFu) << 8) | ((p_lo & 0xFF00u) << 8) | ((p_hi & 0xFF00u) << 16);
}
