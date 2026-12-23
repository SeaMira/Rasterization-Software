/**
 * @file block_file_io.cpp
 * @brief Binary block file read/write implementation.
 */

#ifdef _MSC_VER
#define _CRT_SECURE_NO_WARNINGS
#endif

#include "outofcore/block_file_io.h"
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <iostream>

namespace ooc {

bool writeBlockFile(const std::string& path,
                    const glm::vec4* atoms,
                    uint32_t numAtoms,
                    glm::vec3 sceneMin,
                    glm::vec3 sceneMax,
                    int atomsPerBlock,
                    std::vector<OocBlockMetadata>& blocks,
                    const uint32_t* originalIndices,
                    const uint8_t* colors)
{
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) {
        std::cerr << "[OOC] Failed to open block file for writing: " << path << std::endl;
        return false;
    }

    uint32_t apb = static_cast<uint32_t>(atomsPerBlock);
    uint32_t numBlocks = (numAtoms + apb - 1) / apb;
    blocks.resize(numBlocks);

    OocBlockFileHeader header{};
    header.magic        = OOC_BLOCK_FILE_MAGIC;
    header.numBlocks    = numBlocks;
    header.atomsPerBlock = apb;
    header.sceneMin     = sceneMin;
    header.sceneMax     = sceneMax;
    header.version      = OOC_BLOCK_FILE_VERSION;
    fwrite(&header, sizeof(header), 1, f);

    uint64_t offset = sizeof(header);
    std::vector<uint32_t> ids(apb);
    const std::vector<uint8_t> noColors(colors ? 0 : apb, uint8_t(0));

    for (uint32_t b = 0; b < numBlocks; b++) {
        uint32_t start = b * apb;
        uint32_t count = std::min(apb, numAtoms - start);

        glm::vec3 bboxMin(1e18f);
        glm::vec3 bboxMax(-1e18f);
        glm::vec3 centerSum(0.0f);

        for (uint32_t i = start; i < start + count; i++) {
            glm::vec3 p(atoms[i]);
            float r = atoms[i].w;
            bboxMin = glm::min(bboxMin, p - glm::vec3(r));
            bboxMax = glm::max(bboxMax, p + glm::vec3(r));
            centerSum += p;
        }

        blocks[b].aabbMin    = bboxMin;
        blocks[b].aabbMax    = bboxMax;
        blocks[b].center     = centerSum / static_cast<float>(count);
        blocks[b].atomCount  = count;
        blocks[b].fileOffset = offset;
        blocks[b].blockId    = b;

        fwrite(&bboxMin,  sizeof(glm::vec3), 1, f);
        fwrite(&bboxMax,  sizeof(glm::vec3), 1, f);
        fwrite(&count,    sizeof(uint32_t),  1, f);
        fwrite(atoms + start, sizeof(glm::vec4), count, f);
        for (uint32_t i = 0; i < count; i++)
            ids[i] = originalIndices ? originalIndices[start + i] : start + i;
        fwrite(ids.data(), sizeof(uint32_t), count, f);
        fwrite(colors ? colors + start : noColors.data(), 1, count, f);

        offset += oocBlockFileBytes(count);
    }

    fclose(f);
    std::cout << "[OOC] Wrote " << numBlocks << " blocks to " << path << std::endl;
    return true;
}

bool readBlock(const std::string& path,
               const OocBlockMetadata& meta,
               std::vector<glm::vec4>& outAtoms,
               std::vector<uint32_t>* outOriginalIndices)
{
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;

#ifdef _MSC_VER
    _fseeki64(f, static_cast<__int64>(meta.fileOffset), SEEK_SET);
#else
    fseeko(f, static_cast<off_t>(meta.fileOffset), SEEK_SET);
#endif

    glm::vec3 aabbMin, aabbMax;
    uint32_t count = 0;
    bool ok = fread(&aabbMin, sizeof(glm::vec3), 1, f) == 1 &&
              fread(&aabbMax, sizeof(glm::vec3), 1, f) == 1 &&
              fread(&count,   sizeof(uint32_t),  1, f) == 1 &&
              count == meta.atomCount;

    if (ok) {
        outAtoms.resize(count);
        ok = fread(outAtoms.data(), sizeof(glm::vec4), count, f) == count;
    }
    if (ok && outOriginalIndices) {
        outOriginalIndices->resize(count);
        ok = fread(outOriginalIndices->data(), sizeof(uint32_t), count, f) == count;
    }
    if (!ok) {
        outAtoms.clear();
        if (outOriginalIndices) outOriginalIndices->clear();
    }

    fclose(f);
    return ok;
}

// ─────────────────── Phase 5: Persistent BlockFileReader ───────────────────

BlockFileReader::~BlockFileReader() { close(); }

bool BlockFileReader::open(const std::string& path) {
    close();
    m_file = fopen(path.c_str(), "rb");
    if (!m_file) {
        std::cerr << "[OOC] BlockFileReader: failed to open " << path << std::endl;
        return false;
    }
    setvbuf(m_file, nullptr, _IONBF, 0);  // the reads are whole blocks, at random places

    OocBlockFileHeader header{};
    if (fread(&header, sizeof(header), 1, m_file) != 1 || header.magic != OOC_BLOCK_FILE_MAGIC) {
        std::cerr << "[OOC] BlockFileReader: " << path << " is not a block file" << std::endl;
        close();
        return false;
    }
    if (header.version != OOC_BLOCK_FILE_VERSION) {
        std::cerr << "[OOC] BlockFileReader: " << path << " has layout version " << header.version
                  << ", expected " << OOC_BLOCK_FILE_VERSION << "; it must be rebuilt" << std::endl;
        close();
        return false;
    }
    return true;
}

void BlockFileReader::close() {
    if (m_file) { fclose(m_file); m_file = nullptr; }
}

uint32_t BlockFileReader::readBlockDirect(const OocBlockMetadata& meta,
                                           glm::vec4* outBuffer,
                                           uint32_t* outOriginalIndices,
                                           uint8_t* outColors)
{
    if (!m_file) return 0;

#ifdef _MSC_VER
    _fseeki64(m_file, static_cast<__int64>(meta.fileOffset), SEEK_SET);
#else
    fseeko(m_file, static_cast<off_t>(meta.fileOffset), SEEK_SET);
#endif

    m_scratch.resize(static_cast<size_t>(oocBlockFileBytes(meta.atomCount)));
    if (fread(m_scratch.data(), 1, m_scratch.size(), m_file) != m_scratch.size()) return 0;

    const unsigned char* from = m_scratch.data() + 2 * sizeof(glm::vec3);  // the box is in the metadata
    uint32_t count;
    std::memcpy(&count, from, sizeof(count));
    if (count != meta.atomCount) return 0;
    from += sizeof(count);
    std::memcpy(outBuffer, from, count * sizeof(glm::vec4));
    from += count * sizeof(glm::vec4);
    if (outOriginalIndices) std::memcpy(outOriginalIndices, from, count * sizeof(uint32_t));
    from += count * sizeof(uint32_t);
    if (outColors) std::memcpy(outColors, from, count);
    return count;
}

} // namespace ooc
