/**
 * @file pool_codec.h
 * @brief Writes blocks in the form of the compact pool (outofcore.compact_pool); see ooc_packed_atom.cuh.
 */

#ifndef OOC_POOL_CODEC_H
#define OOC_POOL_CODEC_H

#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>
#include <glm/glm.hpp>

#include "outofcore/ooc_packed_atom.cuh"
#include "outofcore/outofcore_types.h"

namespace ooc {

/**
 * The different pairs of radius and color seen so far. The I/O threads add to it while the render thread copies
 * the new ones to the GPU: an entry never changes once count() includes it.
 */
class AtomKinds {
public:
    /** Empties it. @p storage has room for OOC_MOST_ATOM_KINDS. */
    void reset(OocAtomKind* storage);
    /**
     * Place of the pair, added if it is new. With the table full, the one with the same color and the nearest
     * radius.
     */
    uint32_t find(float radius, uint8_t color);
    uint32_t count() const;

private:
    mutable std::mutex m_mutex;
    std::unordered_map<uint64_t, uint32_t> m_places;
    OocAtomKind* m_kinds = nullptr;
    uint32_t     m_count = 0;
    bool         m_warned = false;
};

/** Where an I/O thread leaves the blocks for the compact pool, one per chunk of the ring. */
struct PackedRing {
    unsigned long long* words = nullptr;
    OocPackedBlock*     blocks = nullptr;
    AtomKinds*          kinds = nullptr;
};

/**
 * @param atoms  With the positions rounded to kPositionStep, as decodeBlock() gives them.
 * @param words  Room for @p count.
 */
void packBlock(const glm::vec4* atoms, const uint8_t* colors, uint32_t count, AtomKinds& kinds, OocPackedBlock& block,
               unsigned long long* words);

/** Every block is in the compact form in the disk: its positions are rounded and its coordinates fit. */
bool canPackPool(const std::vector<OocBlockMetadata>& blocks);

} // namespace ooc

#endif // OOC_POOL_CODEC_H
