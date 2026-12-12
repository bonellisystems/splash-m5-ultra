#pragma once

#include "metal/abi/ExecutionGeometry.h"
#include "metal/CommandGraph.hpp"

#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

namespace splash::ops {

namespace detail {

inline void packLaneGroup(std::vector<metal::MetalBuffer> &table,
                          std::span<const metal::MetalBuffer> lanes) {
  constexpr size_t width = SPLASH_MAXIMUM_BATCH_WIDTH;
  if (lanes.empty() || lanes.size() > width || !lanes[0])
    throw std::invalid_argument("lane bindings must name 1 to every lane");
  const size_t base = table.size();
  table.resize(base + width);
  for (size_t lane = 0; lane < width; ++lane)
    table[base + lane] = lane < lanes.size() && lanes[lane] ? lanes[lane] : lanes[0];
}

} // namespace detail

// Packs 1, 2 or 3 per-lane buffer groups into a GPU address table for
// CommandGraph::addresses (kernels/common/lane_bindings.h, splash_lane_ptr).
inline std::shared_ptr<const std::vector<metal::MetalBuffer>>
laneTable(std::span<const metal::MetalBuffer> first) {
  auto table = std::make_shared<std::vector<metal::MetalBuffer>>();
  table->reserve(SPLASH_MAXIMUM_BATCH_WIDTH);
  detail::packLaneGroup(*table, first);
  return table;
}

inline std::shared_ptr<const std::vector<metal::MetalBuffer>>
laneTable(std::span<const metal::MetalBuffer> first,
          std::span<const metal::MetalBuffer> second) {
  auto table = std::make_shared<std::vector<metal::MetalBuffer>>();
  table->reserve(2 * SPLASH_MAXIMUM_BATCH_WIDTH);
  detail::packLaneGroup(*table, first);
  detail::packLaneGroup(*table, second);
  return table;
}

inline std::shared_ptr<const std::vector<metal::MetalBuffer>>
laneTable(std::span<const metal::MetalBuffer> first,
          std::span<const metal::MetalBuffer> second,
          std::span<const metal::MetalBuffer> third) {
  auto table = std::make_shared<std::vector<metal::MetalBuffer>>();
  table->reserve(3 * SPLASH_MAXIMUM_BATCH_WIDTH);
  detail::packLaneGroup(*table, first);
  detail::packLaneGroup(*table, second);
  detail::packLaneGroup(*table, third);
  return table;
}

inline std::shared_ptr<const std::vector<metal::MetalBuffer>>
laneTable(std::span<const metal::MetalBuffer> first,
          std::span<const metal::MetalBuffer> second,
          std::span<const metal::MetalBuffer> third,
          std::span<const metal::MetalBuffer> fourth) {
  auto table = std::make_shared<std::vector<metal::MetalBuffer>>();
  table->reserve(4 * SPLASH_MAXIMUM_BATCH_WIDTH);
  detail::packLaneGroup(*table, first);
  detail::packLaneGroup(*table, second);
  detail::packLaneGroup(*table, third);
  detail::packLaneGroup(*table, fourth);
  return table;
}

} // namespace splash::ops
