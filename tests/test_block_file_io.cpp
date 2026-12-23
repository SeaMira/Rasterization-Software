#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <vector>
#include <glm/glm.hpp>

#include "doctest/doctest.h"
#include "outofcore/block_file_io.h"
#include "synthetic_atoms.h"
#include "temp_dir.h"

namespace {

struct Written {
    TempDir dir;
    std::string path = dir.file("blocks.bin");
    std::vector<glm::vec4> atoms;
    std::vector<uint32_t> originalIndices;  // Reversed: atom i of the file was atom count-1-i.
    std::vector<uint8_t> colors;
    std::vector<OocBlockMetadata> blocks;

    Written(uint32_t count, int atomsPerBlock) : atoms(makeAtoms(count)), originalIndices(count), colors(count) {
        for (uint32_t i = 0; i < count; ++i) colors[i] = static_cast<uint8_t>(i * 7);
        for (uint32_t i = 0; i < count; ++i) originalIndices[i] = count - 1 - i;
        REQUIRE(ooc::writeBlockFile(path, atoms.data(), count, glm::vec3(-100), glm::vec3(100),
                                    atomsPerBlock, blocks, originalIndices.data(), colors.data()));
    }
};

} // namespace

TEST_CASE("writeBlockFile then readBlock returns the atoms in order") {
    Written w(250, 100);
    REQUIRE(w.blocks.size() == 3);
    CHECK(w.blocks[2].atomCount == 50);

    size_t next = 0;
    for (const auto& block : w.blocks) {
        std::vector<glm::vec4> out;
        std::vector<uint32_t> ids;
        REQUIRE(ooc::readBlock(w.path, block, out, &ids));
        REQUIRE(out.size() == block.atomCount);
        REQUIRE(ids.size() == block.atomCount);
        for (size_t i = 0; i < out.size(); ++i, ++next) {
            CHECK(out[i] == w.atoms[next]);
            CHECK(ids[i] == w.originalIndices[next]);
        }
    }
    CHECK(next == w.atoms.size());
}

TEST_CASE("without original indices the file stores the identity") {
    TempDir dir;
    const auto atoms = makeAtoms(30);
    std::vector<OocBlockMetadata> blocks;
    REQUIRE(ooc::writeBlockFile(dir.file("blocks.bin"), atoms.data(), 30, glm::vec3(-100), glm::vec3(100),
                                16, blocks));
    std::vector<glm::vec4> out;
    std::vector<uint32_t> ids;
    REQUIRE(ooc::readBlock(dir.file("blocks.bin"), blocks[1], out, &ids));
    REQUIRE(ids.size() == 14);
    for (uint32_t i = 0; i < ids.size(); ++i) CHECK(ids[i] == 16 + i);
}

TEST_CASE("BlockFileReader reads blocks in any order") {
    Written w(250, 100);
    ooc::BlockFileReader reader;
    REQUIRE(reader.open(w.path));
    CHECK(reader.isOpen());

    for (int b : {2, 0, 1, 2}) {
        std::vector<glm::vec4> out(w.blocks[b].atomCount);
        std::vector<uint32_t> ids(w.blocks[b].atomCount);
        REQUIRE(reader.readBlockDirect(w.blocks[b], out.data(), ids.data()) == w.blocks[b].atomCount);
        CHECK(std::equal(out.begin(), out.end(), w.atoms.begin() + b * 100));
        CHECK(std::equal(ids.begin(), ids.end(), w.originalIndices.begin() + b * 100));
    }
    // The indices and the colors are optional.
    std::vector<glm::vec4> out(w.blocks[0].atomCount);
    std::vector<uint8_t> colors(w.blocks[1].atomCount);
    REQUIRE(reader.readBlockDirect(w.blocks[1], out.data(), nullptr, colors.data()) == w.blocks[1].atomCount);
    CHECK(std::equal(colors.begin(), colors.end(), w.colors.begin() + 100));
    CHECK(reader.readBlockDirect(w.blocks[0], out.data()) == w.blocks[0].atomCount);
    reader.close();
    CHECK_FALSE(reader.isOpen());
}

TEST_CASE("block file header and block metadata describe the data") {
    Written w(250, 100);
    std::ifstream in(w.path, std::ios::binary);
    OocBlockFileHeader header{};
    in.read(reinterpret_cast<char*>(&header), sizeof(header));
    CHECK(header.magic == OOC_BLOCK_FILE_MAGIC);
    CHECK(header.version == OOC_BLOCK_FILE_VERSION);
    CHECK(header.numBlocks == 3);
    CHECK(header.atomsPerBlock == 100);
    CHECK(header.sceneMin == glm::vec3(-100));
    CHECK(header.sceneMax == glm::vec3(100));
    CHECK(w.blocks[0].fileOffset == sizeof(header));
    // Each block: aabb (2 vec3), count, atoms, original indices, color table entries.
    const uint64_t blockBytes = 2 * sizeof(glm::vec3) + sizeof(uint32_t) + 100 * (sizeof(glm::vec4) + sizeof(uint32_t) + 1);
    CHECK(oocBlockFileBytes(100) == blockBytes);
    CHECK(w.blocks[1].fileOffset == sizeof(header) + blockBytes);

    for (size_t b = 0; b < w.blocks.size(); ++b) {
        const auto& block = w.blocks[b];
        glm::vec3 sum(0.0f);
        for (uint32_t i = 0; i < block.atomCount; ++i) {
            const glm::vec4& a = w.atoms[b * 100 + i];
            sum += glm::vec3(a);
            CHECK(glm::all(glm::lessThanEqual(block.aabbMin, glm::vec3(a) - a.w)));
            CHECK(glm::all(glm::greaterThanEqual(block.aabbMax, glm::vec3(a) + a.w)));
        }
        CHECK(glm::length(block.center - sum / float(block.atomCount)) < 1e-3f);
    }
}

TEST_CASE("missing files are reported as failures") {
    TempDir dir;
    OocBlockMetadata meta{};
    std::vector<glm::vec4> out;
    CHECK_FALSE(ooc::readBlock(dir.file("nope.bin"), meta, out));

    ooc::BlockFileReader reader;
    CHECK_FALSE(reader.open(dir.file("nope.bin")));
    CHECK_FALSE(reader.isOpen());
    glm::vec4 buffer;
    CHECK(reader.readBlockDirect(meta, &buffer) == 0);

    std::vector<OocBlockMetadata> blocks;
    const glm::vec4 atom(0, 0, 0, 1);
    CHECK_FALSE(ooc::writeBlockFile(dir.file("no_such_dir/blocks.bin"), &atom, 1,
                                    glm::vec3(0), glm::vec3(1), 4, blocks));
}

TEST_CASE("BlockFileReader rejects a truncated block") {
    Written w(100, 100);
    std::filesystem::resize_file(w.path, std::filesystem::file_size(w.path) - 116);
    ooc::BlockFileReader reader;
    REQUIRE(reader.open(w.path));
    std::vector<glm::vec4> out(w.blocks[0].atomCount);
    std::vector<uint32_t> ids(w.blocks[0].atomCount);
    CHECK(reader.readBlockDirect(w.blocks[0], out.data(), ids.data()) == 0);
}

TEST_CASE("BlockFileReader refuses files of another layout version") {
    Written w(100, 100);
    {
        // Version 1 files had no original indices: rewrite the version field in place.
        std::fstream f(w.path, std::ios::in | std::ios::out | std::ios::binary);
        OocBlockFileHeader header{};
        f.read(reinterpret_cast<char*>(&header), sizeof(header));
        header.version = OOC_BLOCK_FILE_VERSION - 1;
        f.seekp(0);
        f.write(reinterpret_cast<const char*>(&header), sizeof(header));
    }
    ooc::BlockFileReader reader;
    CHECK_FALSE(reader.open(w.path));
    CHECK_FALSE(reader.isOpen());
}

TEST_CASE("BlockFileReader refuses a file that is not a block file") {
    TempDir dir;
    {
        std::ofstream f(dir.file("junk.bin"), std::ios::binary);
        const std::vector<char> junk(256, 'x');
        f.write(junk.data(), junk.size());
    }
    ooc::BlockFileReader reader;
    CHECK_FALSE(reader.open(dir.file("junk.bin")));
}

TEST_CASE("readBlock rejects a truncated block") {
    Written w(100, 100);
    std::filesystem::resize_file(w.path, std::filesystem::file_size(w.path) - 116);
    std::vector<glm::vec4> out;
    std::vector<uint32_t> ids;
    CHECK_FALSE(ooc::readBlock(w.path, w.blocks[0], out, &ids));
    CHECK(ids.empty());
}
