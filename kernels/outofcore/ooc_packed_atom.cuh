/**
 * @file ooc_packed_atom.cuh
 * @brief An atom of the block pool in 8 bytes, and how the kernels read it.
 *
 * The compact form of the disk (block_codec.h) stores the step from each atom to the next, so an atom can only be
 * read after all the ones before it. The resolve needs any atom at any moment. Here each one is its distance to the
 * lowest corner of its block, with the same number of bits for all the atoms of the block: reading one is a shift and a mask.
 *
 * The positions are those of the disk, bit by bit, unless the block is so long that they do not fit in 64 bits; then
 * their step is 2, 4... times kPositionStep (OocPackedBlock, shift).
 *
 * Callable from host and device, so that it can be unit tested on the CPU.
 */

#ifndef OOC_PACKED_ATOM_CUH
#define OOC_PACKED_ATOM_CUH

#include <glm/glm.hpp>

#include "common/raycast.cuh"
#include "outofcore/block_codec.h"

/** What the atoms of a block share. */
struct OocPackedBlock {
    int          x, y, z;  ///< Lowest corner, in steps of kPositionStep
    unsigned int bits;     ///< Of x, y and z in the word (5 each), shift (5) and first kind (12)
};

/** A different pair of radius and color of the scene; the word of an atom ends with its place among them. */
struct OocAtomKind {
    float        radius;
    unsigned int color;  ///< Entry of the color table
};

/** The first kind of a block has 12 bits. */
constexpr unsigned int OOC_MOST_ATOM_KINDS = 1u << 12;

namespace ooc {

RC_HD unsigned int packedKind(const OocPackedBlock& block, unsigned long long word)
{
    const unsigned int used = (block.bits & 31u) + ((block.bits >> 5) & 31u) + ((block.bits >> 10) & 31u);
    return (block.bits >> 20) + (unsigned int)(word >> used);
}

RC_HD glm::vec3 packedPosition(const OocPackedBlock& block, unsigned long long word)
{
    const unsigned int bx = block.bits & 31u, by = (block.bits >> 5) & 31u, bz = (block.bits >> 10) & 31u;
    const unsigned int shift = (block.bits >> 15) & 31u;
    const unsigned int x = (unsigned int)word & ((1u << bx) - 1u);
    const unsigned int y = (unsigned int)(word >> bx) & ((1u << by) - 1u);
    const unsigned int z = (unsigned int)(word >> (bx + by)) & ((1u << bz) - 1u);
    return glm::vec3((float)(int)((unsigned int)block.x + (x << shift)) * kPositionStep,
                     (float)(int)((unsigned int)block.y + (y << shift)) * kPositionStep,
                     (float)(int)((unsigned int)block.z + (z << shift)) * kPositionStep);
}

}  // namespace ooc

#endif  // OOC_PACKED_ATOM_CUH
