/**
 * @file block_codec.h
 * @brief The compact form of a block in the block file (outofcore.compact_blocks).
 *
 * A block of 512 atoms of a molecule takes less than one 4 KB page of the disk, instead of 10.5 KB. The atoms
 * are stored in the order of their index in the scene: neighbours of a chain are close in space, so
 * the step from one to the next is short.
 *
 *   uint16 count, uint16 kinds
 *   float  radius[kinds], uint8 color[kinds]     every different pair of the block
 *   int32  x, y, z                               first atom, in steps of kPositionStep
 *   uint32 id
 *   bits:  kind of the first atom, and for every 32 atoms the bits of dx, dy, dz and did (6 bits each),
 *          then dx, dy, dz (zigzag), did and the kind of each one
 *
 * Positions are rounded to kPositionStep (at most 0.00012 off; PDB files have three decimals). Everything else is exact.
 */

#ifndef OOC_BLOCK_CODEC_H
#define OOC_BLOCK_CODEC_H

#include <cstddef>
#include <cstdint>
#include <glm/glm.hpp>

namespace ooc {

/** A power of two: rounded positions far from the origin are exactly the float they were. */
constexpr float kPositionStep = 1.0f / 4096.0f;
/** decodeBlock() may read this far past the end of the block. */
constexpr std::size_t kDecodePadding = 8;

/**
 * Rounds the positions, if the block can be stored in the compact form: no more than 65535 atoms, 256 pairs of
 * radius and color, coordinates that fit and radii much larger than the step. If it cannot, nothing changes.
 */
bool roundForCodec(glm::vec4* atoms, const uint8_t* colors, uint32_t count);

/**
 * @param atoms  Rounded, in ascending order of @p ids.
 * @return bytes written in @p out, or 0 if they would be more than @p room.
 */
std::size_t encodeBlock(const glm::vec4* atoms, const uint32_t* ids, const uint8_t* colors, uint32_t count,
                        unsigned char* out, std::size_t room);

/**
 * @param in  @p bytes of a block, with kDecodePadding readable bytes after them.
 * @param ids, colors  May be null.
 * @return false if the data is not a block of @p count atoms.
 */
bool decodeBlock(const unsigned char* in, std::size_t bytes, uint32_t count, glm::vec4* atoms, uint32_t* ids, uint8_t* colors);

} // namespace ooc

#endif // OOC_BLOCK_CODEC_H
