/**
 * @file color_table.h
 * @brief The colors of a scene as one byte per atom and a table of 256.
 *
 * Colors come from the element of the atom, so a scene has a few dozen at most. The byte travels
 * inside the block (block_file_io.h): the GPU only holds the ones of the resident blocks, and
 * not one color per atom of the scene.
 */

#ifndef OOC_COLOR_TABLE_H
#define OOC_COLOR_TABLE_H

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ooc {

struct ColorTable {
    std::vector<uint32_t> palette;  ///< 256 entries, 0xAABBGGRR; empty: the scene has no colors
    std::vector<uint8_t>  index;    ///< One per atom
    bool exact = true;              ///< False if there were more than 256 colors and they were rounded

    bool empty() const { return palette.empty(); }
};

/** Alpha is dropped. With more than 256 different colors each one is rounded to 3-3-2 bits. */
ColorTable makeColorTable(const uint32_t* colors, std::size_t count);

} // namespace ooc

#endif // OOC_COLOR_TABLE_H
