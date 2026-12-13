#include "ops/RowCopy.hpp"

#include "metal/abi/RowCopy.h"
#include "ops/BufferExtent.hpp"

#include <stdexcept>
#include <utility>

namespace splash::ops {
namespace {

constexpr uint32_t kThreads = metal::CommandGraph::kDefaultThreads;

// The bytes from a buffer's start to the end of `rows` rows of `width`
// values of `region`, which the copy reads or writes.
uint64_t regionBytes(RowRegion region, uint32_t rows, uint32_t width) {
  return rowBytes(uint64_t{region.row} + rows, region.stride, uint64_t{region.column} + width, 2);
}

} // namespace

void RowCopy::add(metal::CommandGraph &graph, metal::MetalBuffer source,
                  RowRegion from, metal::MetalBuffer destination, RowRegion to,
                  uint32_t rows, uint32_t width) {
  if (!rows || !width || from.column + uint64_t{width} > from.stride ||
      to.column + uint64_t{width} > to.stride)
    throw std::invalid_argument("invalid row copy");
  requireBytes(source, regionBytes(from, rows, width), "row copy source");
  requireBytes(destination, regionBytes(to, rows, width), "row copy destination");
  const RowCopyParams params{rows,        width,     from.row,
                             from.stride, from.column, to.row,
                             to.stride,   to.column};
  // One thread per value.
  graph.add("copy_rows_bf16", {std::move(source), std::move(destination)},
            params, {(uint64_t{rows} * width + kThreads - 1) / kThreads, 1, 1},
            {kThreads, 1, 1});
}

void RowCopy::addDraftProposals(metal::CommandGraph &graph, metal::MetalBuffer source,
                                metal::MetalBuffer destination, uint32_t lanes,
                                uint32_t activePositions, uint32_t queryRows, uint32_t width) {
  if (!lanes || !activePositions || activePositions >= queryRows || !width || width % 4u != 0u)
    throw std::invalid_argument("invalid draft proposal row pack");
  requireBytes(source, uint64_t{lanes} * queryRows * width * 2u, "draft proposal pack source");
  requireBytes(destination, uint64_t{lanes} * activePositions * width * 2u, "draft proposal pack destination");
  const RowCopyParams params{lanes, width, activePositions, width, 0u, 0u, queryRows, 0u};
  const uint64_t totalVecs = uint64_t{lanes} * activePositions * (width / 4u);
  graph.add("copy_draft_proposal_rows", {std::move(source), std::move(destination)},
            params, {(totalVecs + kThreads - 1) / kThreads, 1, 1}, {kThreads, 1, 1});
}

void RowCopy::addDraftPrefix(metal::CommandGraph &graph, metal::MetalBuffer source,
                             metal::MetalBuffer destination, uint32_t lanes,
                             uint32_t keepRows, uint32_t queryRows, uint32_t width) {
  if (!lanes || !keepRows || keepRows > queryRows || !width || width % 4u != 0u)
    throw std::invalid_argument("invalid draft prefix row pack");
  requireBytes(source, uint64_t{lanes} * queryRows * width * 2u, "draft prefix pack source");
  requireBytes(destination, uint64_t{lanes} * keepRows * width * 2u, "draft prefix pack destination");
  const RowCopyParams params{lanes, width, keepRows, width, 0u, 0u, queryRows, 0u};
  const uint64_t totalVecs = uint64_t{lanes} * keepRows * (width / 4u);
  graph.add("copy_draft_prefix_rows", {std::move(source), std::move(destination)},
            params, {(totalVecs + kThreads - 1) / kThreads, 1, 1}, {kThreads, 1, 1});
}

} // namespace splash::ops
