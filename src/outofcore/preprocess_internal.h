/**
 * @file preprocess_internal.h
 * @brief What preprocess() and preprocessInParts() share: the block writer and the LOD proxies.
 */

#ifndef OOC_PREPROCESS_INTERNAL_H
#define OOC_PREPROCESS_INTERNAL_H

#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

#include "outofcore/preprocessor.h"

namespace ooc::detail {

/** The atoms of one call to BlockWriter::append(), in any order. */
struct AtomView {
    const glm::vec4* atoms = nullptr;
    const uint32_t*  ids = nullptr;      ///< Index in the scene; null: the position in @p atoms
    const uint8_t*   colors = nullptr;   ///< Color table entries; null: no colors
    const uint32_t*  palette = nullptr;  ///< 256 colors, used when @p colors is set
};

/** Writes a block file front to back, from several appends. Blocks are gathered by all threads. */
class BlockWriter {
public:
    ~BlockWriter();
    /** @param compact  Blocks in the form of block_codec.h, except those that do not fit in it. */
    bool open(const std::string& path, int atomsPerBlock, bool compact);

    /**
     * Cuts @p count atoms into blocks; block b of this call holds the positions [b * atomsPerBlock, ...).
     *
     * @param order        Position -> index in the view.
     * @param sortInBlock  Orders the atoms inside every exact block along a Morton curve.
     * @param blocks, blockRgb  The metadata and the mean color of the new blocks are added at the end.
     */
    bool append(const AtomView& view, const std::function<uint32_t(size_t)>& order, uint32_t count, bool sortInBlock,
                std::vector<OocBlockMetadata>& blocks, std::vector<uint32_t>& blockRgb);

    /** Completes the header and closes the file. */
    bool close(const glm::vec3& sceneMin, const glm::vec3& sceneMax);
    uint64_t bytes() const { return m_offset; }

private:
    FILE*    m_file = nullptr;
    uint32_t m_atomsPerBlock = 0;
    uint32_t m_numBlocks = 0;
    uint64_t m_offset = 0;
    bool     m_compact = false;
};

/**
 * Stands for part of the scene: a position, the screen area it has to cover (as the area of a
 * disc, pi r^2) and the mean color of its block.
 */
struct Proxy { glm::vec3 pos; float area; uint32_t info; };

/** Drops proxies down to the most a node may have, evenly along the list; the rest grow to keep the area. */
void subsampleProxies(std::vector<Proxy>& proxies);

/** Stores the proxies of a node at the end of the LOD buffer. */
void storeProxies(OocOctreeNode& node, const std::vector<Proxy>& proxies,
                  std::vector<glm::vec4>& lodAtoms, std::vector<uint32_t>& lodInfo);

/**
 * Fills the LOD buffer of @p result from its blocks, bottom-up: leaves build one proxy per block,
 * interior nodes merge those of their children and keep them (the traversal draws them instead of
 * descending). Never reads atoms.
 * @return the proxies of the root, also when it is a leaf.
 */
std::vector<Proxy> buildProxies(PreprocessResult& result, const std::vector<uint32_t>& blockRgb);

/** Depth of the deepest leaf (the root is 0). Children always come after their parent. */
int hierarchyDepth(const std::vector<OocOctreeNode>& nodes);

/** Fills the counts and sizes of result.metrics. */
void measure(PreprocessResult& result);

} // namespace ooc::detail

#endif // OOC_PREPROCESS_INTERNAL_H
