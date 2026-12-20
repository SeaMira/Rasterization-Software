/**
 * @file preprocessor.h
 * @brief One-shot preprocessing: atom order (Morton or BVH) + block file + hierarchy.
 *
 * For static scenes this runs once before the render loop begins.
 */

#ifndef OOC_PREPROCESSOR_H
#define OOC_PREPROCESSOR_H

#include <string>
#include <vector>
#include <glm/glm.hpp>
#include "outofcore/outofcore_types.h"

namespace ooc {

/** Timing and size snapshot for the one-shot preprocess (CPU + block file on disk). */
struct PreprocessMetrics {
    /** AABB, then the order of the atoms: Morton codes + sort (octree) or the SAH BVH over the atoms (bvh). */
    double   msMortonPipeline = 0.0;
    /** Partition into blocks, per-block AABB, write `block_data.bin`. */
    double   msBlocksAndFile  = 0.0;
    /** The hierarchy over the blocks: `buildReducedOctree`, or the 8-wide collapse of the BVH. */
    double   msOctreeBuild    = 0.0;
    /** RAM of `blocks`, `octreeNodes`, `blockIndexBuffer` in `PreprocessResult` (after preprocess). */
    size_t   hostStructuresBytes = 0;
    /** Size of `block_data.bin` on disk (after successful write). */
    size_t   blockFileBytes   = 0;
    int      blockCount       = 0;
    int      octreeNodeCount  = 0;
};

struct PreprocessResult {
    std::string                  blockFilePath;
    std::vector<OocBlockMetadata> blocks;
    std::vector<OocOctreeNode>    octreeNodes;
    std::vector<uint32_t>        blockIndexBuffer;  ///< For leaves, blockRangeStart/End index here (the identity with the BVH)
    int                          treeDepth = 0;     ///< Depth of the deepest leaf (root = 0): the traversal needs treeDepth + 1 levels
    std::vector<glm::vec4>       lodAtoms;          ///< LOD atom buffer (referenced by octreeNodes[i].lodOffset)
    std::vector<uint32_t>        palette;           ///< 256 colors the blocks refer to; empty without colors
    std::vector<uint32_t>        lodInfo;           ///< One info word per LOD atom (OOC_INFO_PROXY_BIT | RGB)
    glm::vec3                    sceneMin;
    glm::vec3                    sceneMax;
    PreprocessMetrics            metrics;
};

/**
 * Run the full preprocessing pipeline:
 *   1. Compute scene AABB.
 *   2. Order the atoms: Morton sort (octree) or SAH BVH that also defines the blocks (bvh).
 *   3. Cut into blocks, compute per-block AABB, write the binary block file to disk.
 *   4. Build the hierarchy over the blocks (octree, or the 8-wide collapse of the BVH).
 *   5. LOD proxies of the interior nodes.
 *
 * @param atoms       Raw atom positions (xyz + radius in w).
 * @param numAtoms    Total atom count.
 * @param outputDir   Directory where the block file is written.
 * @param verbose     If true, prints step-by-step octree construction to stdout.
 * @param colors      Optional color of each atom (0xAABBGGRR, original order). The
 *                    block file stores the entry of each atom in result.palette, and
 *                    the LOD proxies take the mean color of their block.
 * @return PreprocessResult with all metadata needed at runtime.
 */
PreprocessResult preprocess(const glm::vec4* atoms,
                            uint32_t numAtoms,
                            const std::string& outputDir,
                            const OocConfig& config,
                            bool verbose = false,
                            const uint32_t* colors = nullptr);

} // namespace ooc

#endif // OOC_PREPROCESSOR_H
