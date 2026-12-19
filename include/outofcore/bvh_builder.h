/**
 * @file bvh_builder.h
 * @brief SAH BVH over the atoms that also defines the blocks of the out-of-core pipeline.
 *
 * The octree path cuts blocks out of the Morton order, so a block can straddle several
 * octants and its box can be as big as the molecule. Here the blocks come out of the
 * hierarchy instead: a top-down binned SAH splits the atoms, every split is snapped to a
 * multiple of atomsPerBlock, and the recursion goes down to a single block. So
 *   - every block but the last one is full (constant size: fixed GAS slots later),
 *   - block b holds the atoms at positions [b * atomsPerBlock, ...) of the order, and
 *     block ids follow the tree order, so neighbours in space are neighbours on disk,
 *   - the block index buffer of the hierarchy is the identity.
 */

#ifndef OOC_BVH_BUILDER_H
#define OOC_BVH_BUILDER_H

#include <cstdint>
#include <vector>
#include <glm/glm.hpp>
#include "outofcore/outofcore_types.h"

namespace ooc {

/** Result of the atom-level build: the order of the atoms and the shape of the binary tree. */
struct BvhOrder {
    /** Original atom index at every position; block b is [b * atomsPerBlock, (b + 1) * atomsPerBlock). */
    std::vector<uint32_t> atoms;
    /**
     * Binary tree in pre-order, 2 * numBlocks - 1 entries: the number of blocks of the left
     * child (0 for a leaf = one block). The left child of node o is o + 1, the right child is
     * o + 2 * split[o]; the blocks of a node are contiguous.
     */
    std::vector<uint32_t> split;
};

/**
 * Top-down binned SAH (64 bins, all axes) over the atoms, cost counted in whole blocks.
 * Uses 4 B per atom for the order plus 4 B per atom of scratch while it runs, and all cores.
 */
BvhOrder buildBvhOrder(const glm::vec4* atoms, uint32_t numAtoms, int atomsPerBlock);

/**
 * Collapses the binary tree into 8-wide nodes in the OocOctreeNode format: the children of a
 * node are contiguous from childBaseIndex and childMask has its low n bits set. A subtree of
 * at most blocksPerLeaf blocks becomes a leaf. Opens the child with the largest area first.
 *
 * @param blocks  Metadata of the blocks (tight boxes), indexed by block id = tree order.
 * @param[out] indexBuffer The identity: leaves reference contiguous block ranges.
 */
std::vector<OocOctreeNode> buildBvhHierarchy(
    const OocBlockMetadata* blocks,
    uint32_t numBlocks,
    const std::vector<uint32_t>& split,
    int blocksPerLeaf,
    std::vector<uint32_t>& indexBuffer);

} // namespace ooc

#endif // OOC_BVH_BUILDER_H
