#pragma once
#include "metal/abi/HyperConnection.h"
#include "metal/kernels/common/activation.h"

// What both GGUF GEMM families (kernels/shared/gguf_linear.metal and
// kernels/decode/linear_gguf_sgmatrix.metal) do to a finished fp32 sum.
enum GgufEpilogue : ushort { EpNone, EpResidual, EpUpWithGate, EpHyperLow };

// The output of sum v at element `at`: v, v plus the residual aux[at], the bf16-rounded up value v times silu of the
// gate aux[at], or silu of the bf16-rounded v over the streams, a hyper-connection mix's low step as
// hyper_connection_low computes it from the bf16 row, as the destination's type Out: bf16, or fp32 (the plain
// epilogue's logits).
template <GgufEpilogue Ep, class Out = bfloat> inline Out gguf_epilogue(float v, device const bfloat *aux, ulong at) {
  if constexpr (Ep == EpResidual) v += float(aux[at]);
  if constexpr (Ep == EpUpWithGate) v = float(bfloat(v)) * splash_silu(float(aux[at]));
  if constexpr (Ep == EpHyperLow) v = splash_silu(float(bfloat(v)) / float(HYPER_CONNECTION_MAXIMUM_STREAMS));
  return Out(v);
}

template <GgufEpilogue Ep> inline bfloat4 gguf_epilogue4(float4 v, device const bfloat *aux, ulong at) {
  if constexpr (Ep == EpResidual) {
    v += float4(*reinterpret_cast<device const bfloat4 *>(aux + at));
  } else if constexpr (Ep == EpUpWithGate) {
    const float4 g = float4(*reinterpret_cast<device const bfloat4 *>(aux + at));
    const float4 u = float4(bfloat4(v));
    v = float4(u.x * splash_silu(g.x), u.y * splash_silu(g.y), u.z * splash_silu(g.z), u.w * splash_silu(g.w));
  } else if constexpr (Ep == EpHyperLow) {
    const float4 u = float4(bfloat4(v)) / float(HYPER_CONNECTION_MAXIMUM_STREAMS);
    v = float4(splash_silu(u.x), splash_silu(u.y), splash_silu(u.z), splash_silu(u.w));
  }
  return bfloat4(v);
}
