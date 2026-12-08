#pragma once

#include "metal/abi/ExecutionGeometry.h"

// A batched kernel reads per-lane tensor GPU addresses from an address table
// (CommandGraph::addresses, ops::laneTable), packed in groups of
// SPLASH_MAXIMUM_BATCH_WIDTH entries (group g, lane l at g * W + l).
template <typename T>
inline device T *splash_lane_ptr(constant ulong *lane_ptrs, uint group, uint lane) {
  return reinterpret_cast<device T *>(lane_ptrs[group * SPLASH_MAXIMUM_BATCH_WIDTH + lane]);
}
