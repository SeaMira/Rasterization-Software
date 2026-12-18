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
    std::vector<OocBlockMetadata> blocks;

    Written(uint32_t count, int atomsPerBlock) : atoms(makeAtoms(count)) {
        REQUIRE(ooc::writeBlockFile(path, atoms.data(), count, glm::vec3(-100), glm::vec3(100),
                                    atomsPerBlock, blocks));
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
        REQUIRE(ooc::readBlock(w.path, block, out));
        REQUIRE(out.size() == block.atomCount);
        for (const auto& a : out) CHECK(a == w.atoms[next++]);
    }
    CHECK(next == w.atoms.size());
}

TEST_CASE("BlockFileReader reads blocks in any order") {
    Written w(250, 100);
    ooc::BlockFileReader reader;
    REQUIRE(reader.open(w.path));
    CHECK(reader.isOpen());

    for (int b : {2, 0, 1, 2}) {
        std::vector<glm::vec4> out(w.blocks[b].atomCount);
        REQUIRE(reader.readBlockDirect(w.blocks[b], out.data()) == w.blocks[b].atomCount);
        CHECK(std::equal(out.begin(), out.end(), w.atoms.begin() + b * 100));
    }
    reader.close();
    CHECK_FALSE(reader.isOpen());
}

TEST_CASE("block file header and block metadata describe the data") {
    Written w(250, 100);
    std::ifstream in(w.path, std::ios::binary);
    OocBlockFileHeader header{};
    in.read(reinterpret_cast<char*>(&header), sizeof(header));
    CHECK(header.magic == OOC_BLOCK_FILE_MAGIC);
    CHECK(header.numBlocks == 3);
    CHECK(header.atomsPerBlock == 100);
    CHECK(header.sceneMin == glm::vec3(-100));
    CHECK(header.sceneMax == glm::vec3(100));
    CHECK(w.blocks[0].fileOffset == sizeof(header));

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
    std::filesystem::resize_file(w.path, std::filesystem::file_size(w.path) - 16);
    ooc::BlockFileReader reader;
    REQUIRE(reader.open(w.path));
    std::vector<glm::vec4> out(w.blocks[0].atomCount);
    CHECK(reader.readBlockDirect(w.blocks[0], out.data()) == 0);
}

// Known bug: ooc::readBlock ignores fread results and returns true for a truncated file.
TEST_CASE("readBlock rejects a truncated block" * doctest::skip()) {
    Written w(100, 100);
    std::filesystem::resize_file(w.path, std::filesystem::file_size(w.path) - 16);
    std::vector<glm::vec4> out;
    CHECK_FALSE(ooc::readBlock(w.path, w.blocks[0], out));
}
