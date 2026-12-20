/**
 * @file preprocess_parts.h
 * @brief Preprocessing of scenes that do not fit in RAM.
 */

#ifndef OOC_PREPROCESS_PARTS_H
#define OOC_PREPROCESS_PARTS_H

#include <cstdint>
#include <string>

#include "outofcore/atom_source.h"
#include "outofcore/preprocessor.h"

namespace ooc {

/** Two parts are in RAM at once, the one being prepared and the next one: about 50 B per atom. */
constexpr uint64_t OOC_DEFAULT_ATOMS_PER_PART = 32ull << 20;

/**
 * The same kind of result as preprocess() with the BVH, reading the atoms by ranges:
 *   1. the box of the scene, and how many atoms fall in every cell of a 128^3 grid,
 *   2. a SAH split of that grid into parts of at most @p atomsPerPart atoms,
 *   3. every atom goes to the temporary file of its part,
 *   4. every part is prepared as a scene of its own, and its blocks added to the block file,
 *   5. the trees of the parts hang from a small tree made from the splits of step 2.
 *
 * It needs free disk for the atoms twice (21 B each). The ids have 32 bits: 2^32 - 2 atoms at most.
 *
 * The result is kept in @p outputDir and used again while neither the scene nor the settings
 * change; @p reuse = false always builds it.
 *
 * @throws std::runtime_error if the scene is too large, the disk is full or a file fails.
 */
PreprocessResult preprocessInParts(const AtomSource& source, const std::string& outputDir, const OocConfig& config,
                                   uint64_t atomsPerPart = OOC_DEFAULT_ATOMS_PER_PART, bool reuse = true);

} // namespace ooc

#endif // OOC_PREPROCESS_PARTS_H
