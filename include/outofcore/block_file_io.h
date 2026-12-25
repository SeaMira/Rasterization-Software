/**
 * @file block_file_io.h
 * @brief Read/write routines for the binary block file format.
 *
 * The block file stores atoms partitioned into spatially-sorted blocks
 * so that the runtime can seek and load individual blocks on demand.
 *
 * Layout (OOC_BLOCK_FILE_VERSION):
 *   [OocBlockFileHeader]
 *   [Block 0: aabbMin, aabbMax, atomCount, atoms..., originalIndices..., colors...]
 *   [Block 1: ...]
 *   ...
 * or, for the blocks whose metadata say fewer bytes than that takes, the compact form of block_codec.h.
 * There may be empty space between the compact ones, so that each touches as few pages of the disk as it can.
 *
 * The atoms of a block are in Morton order, or in that of their index if it is compact; originalIndices[i] is the position
 * of atom i in the scene that was preprocessed, so colors and picking ids can be
 * recovered after the reordering.
 */

#ifndef OOC_BLOCK_FILE_IO_H
#define OOC_BLOCK_FILE_IO_H

#include <cstdio>
#include <string>
#include <vector>
#include <glm/glm.hpp>
#include "outofcore/outofcore_types.h"

namespace ooc {

/**
 * Write sorted atoms to a block file, in the exact form, and populate block metadata.
 *
 * @param originalIndices  Original index of each atom, or nullptr for the identity.
 * @param colors           Entry of the color table of each atom, or nullptr for 0.
 */
bool writeBlockFile(const std::string& path,
                    const glm::vec4* atoms,
                    uint32_t numAtoms,
                    glm::vec3 sceneMin,
                    glm::vec3 sceneMax,
                    int atomsPerBlock,
                    std::vector<OocBlockMetadata>& blocks,
                    const uint32_t* originalIndices = nullptr,
                    const uint8_t* colors = nullptr);

/**
 * Read a single block's atom data from a previously written file.
 * (Legacy — opens/closes file per call. Prefer BlockFileReader.)
 *
 * @param outOriginalIndices  If not null, receives the original index of each atom.
 */
bool readBlock(const std::string& path,
               const OocBlockMetadata& meta,
               std::vector<glm::vec4>& outAtoms,
               std::vector<uint32_t>* outOriginalIndices = nullptr);

// ─────────────────────────────────────────────────────────
// Phase 5: Persistent file reader — keeps file handle open
// across all block reads within a session, eliminating
// fopen/fclose overhead (~256 calls/frame → 0).
// ─────────────────────────────────────────────────────────

class BlockFileReader {
public:
    BlockFileReader() = default;
    ~BlockFileReader();

    BlockFileReader(const BlockFileReader&) = delete;
    BlockFileReader& operator=(const BlockFileReader&) = delete;

    /** Opens the file; false if it cannot be read or is not of OOC_BLOCK_FILE_VERSION. */
    bool open(const std::string& path);
    void close();
    bool isOpen() const { return m_file != nullptr; }

    /**
     * Read a block into caller-owned buffers, with a single read of the file.
     * Not thread-safe: every thread needs its own reader.
     * @param meta      Block metadata (file offset, atom count).
     * @param outBuffer Pre-allocated buffer (must hold at least meta.atomCount vec4s).
     * @param outOriginalIndices Pre-allocated buffer for meta.atomCount original
     *                  indices, or nullptr to skip them.
     * @param outColors Pre-allocated buffer for meta.atomCount entries of the color
     *                  table, or nullptr to skip them.
     * @return Atom count actually read, or 0 on failure.
     */
    uint32_t readBlockDirect(const OocBlockMetadata& meta, glm::vec4* outBuffer,
                             uint32_t* outOriginalIndices = nullptr, uint8_t* outColors = nullptr);

    /**
     * Brings @p count blocks that follow each other in the file with a single read of it; unpack() gives them.
     * @param metas  Their metadata, in the order of the file.
     */
    bool readTogether(const OocBlockMetadata* metas, uint32_t count);

    /** A block of the last readTogether(); the arguments and the result are those of readBlockDirect(). */
    uint32_t unpack(const OocBlockMetadata& meta, glm::vec4* outBuffer, uint32_t* outOriginalIndices, uint8_t* outColors) const;

private:
    FILE* m_file = nullptr;
    std::vector<unsigned char> m_scratch;  ///< The last read as it is in the file
    uint64_t m_scratchOffset = 0;          ///< Where it starts in the file
};

} // namespace ooc

#endif // OOC_BLOCK_FILE_IO_H
