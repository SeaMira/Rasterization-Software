#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <random>
#include <thread>
#include <vector>
#include <glm/glm.hpp>

#include "doctest/doctest.h"
#include "outofcore/async_block_loader.h"
#include "outofcore/pool_codec.h"
#include "synthetic_atoms.h"
#include "temp_dir.h"

namespace {

constexpr int      kAtomsPerBlock = 32;
constexpr uint32_t kAtoms = 10000;
constexpr uint32_t kChunks = 24;

struct Loading {
    TempDir dir;
    std::vector<glm::vec4> atoms = makeAtoms(kAtoms);
    std::vector<uint8_t> colors = std::vector<uint8_t>(kAtoms);
    std::vector<OocBlockMetadata> blocks;
    std::vector<glm::vec4> ring = std::vector<glm::vec4>(kChunks * kAtomsPerBlock);
    std::vector<uint32_t> ids = std::vector<uint32_t>(kChunks * kAtomsPerBlock);
    std::vector<uint8_t> ringColors = std::vector<uint8_t>(kChunks * kAtomsPerBlock);
    ooc::AsyncBlockLoader loader;

    Loading() {
        for (uint32_t i = 0; i < kAtoms; ++i) colors[i] = static_cast<uint8_t>(i * 7);
        REQUIRE(ooc::writeBlockFile(path(), atoms.data(), kAtoms, glm::vec3(-100), glm::vec3(100), kAtomsPerBlock,
                                    blocks, nullptr, colors.data()));
    }
    std::string path() { return dir.file("blocks.bin"); }
    bool start(int threads) {
        return loader.start(path(), blocks, ring.data(), ids.data(), ringColors.data(), kChunks, kAtomsPerBlock, threads);
    }
    bool holds(const ooc::LoadedBlock& b) const {
        const size_t from = size_t(b.chunk) * kAtomsPerBlock, first = size_t(b.blockId) * kAtomsPerBlock;
        for (uint32_t i = 0; i < b.atomCount; ++i)
            if (ring[from + i] != atoms[first + i] || ids[from + i] != first + i || ringColors[from + i] != colors[first + i])
                return false;
        return b.atomCount == blocks[b.blockId].atomCount;
    }
};

} // namespace

TEST_CASE("every block arrives once, whole and in the order of the ring") {
    for (const int threads : {1, 2, 8, 32}) for (const int together : {1, 3, 8, 32}) {  // 32: more than chunks
        CAPTURE(threads);
        CAPTURE(together);
        Loading l;
        l.loader.setReadTogether(together);
        REQUIRE(l.start(threads));
        std::vector<int> seen(l.blocks.size(), 0);
        std::vector<uint32_t> missing;
        std::vector<ooc::LoadedBlock> batch;
        uint32_t next = 0;
        size_t taken = 0;
        std::mt19937 rng(5);
        const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(20);
        while (taken < l.blocks.size() && std::chrono::steady_clock::now() < limit) {
            // As the renderer: the whole list again every frame.
            missing.clear();
            for (uint32_t b = 0; b < seen.size(); ++b) if (!seen[b]) missing.push_back(b);
            std::reverse(missing.begin(), missing.end());
            if (threads == 2) std::shuffle(missing.begin(), missing.end(), rng);
            l.loader.request(missing.data(), missing.size());
            l.loader.takeCompleted(batch, 10);
            CHECK(batch.size() <= 10);
            for (const ooc::LoadedBlock& b : batch) {
                CHECK(b.chunk == next);
                next = (next + 1) % kChunks;
                CHECK(l.holds(b));
                seen[b.blockId]++;
            }
            taken += batch.size();
            l.loader.release(batch);
        }
        l.loader.stop();
        CHECK(std::all_of(seen.begin(), seen.end(), [](int n) { return n == 1; }));
    }
}

TEST_CASE("a block that cannot be read is reported and does not stop the others") {
    Loading l;
    l.blocks[3].atomCount = 7;  // the file says 32
    REQUIRE(l.start(4));
    std::vector<uint32_t> wanted{1, 2, 3, 4, 5};
    l.loader.request(wanted.data(), wanted.size());
    std::vector<ooc::LoadedBlock> all, batch;
    const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    while (all.size() < 5 && std::chrono::steady_clock::now() < limit) {
        l.loader.takeCompleted(batch, 5);
        all.insert(all.end(), batch.begin(), batch.end());
    }
    REQUIRE(all.size() == 5);
    for (const ooc::LoadedBlock& b : all) CHECK((b.blockId == 3 ? b.atomCount == 0 : l.holds(b)));
}

TEST_CASE("it can be stopped with a full ring and started again") {
    Loading l;
    std::vector<uint32_t> wanted(l.blocks.size());
    for (uint32_t i = 0; i < wanted.size(); ++i) wanted[i] = i;
    for (int run = 0; run < 5; ++run) {
        REQUIRE(l.start(8));
        l.loader.request(wanted.data(), wanted.size());
        if (run % 2) std::this_thread::sleep_for(std::chrono::milliseconds(20));
        l.loader.stop();
    }
    CHECK_FALSE(l.loader.start(l.dir.file("none.bin"), l.blocks, l.ring.data(), l.ids.data(), l.ringColors.data(),
                               kChunks, kAtomsPerBlock, 4));
}

TEST_CASE("for the compact pool the blocks arrive packed") {
    Loading l;
    // As a molecule: few different atoms, so that everything fits without rounding.
    for (uint32_t i = 0; i < kAtoms; i++) {
        for (int c = 0; c < 3; c++) l.atoms[i][c] = std::round(l.atoms[i][c] / ooc::kPositionStep) * ooc::kPositionStep;
        l.atoms[i].w = 1.0f + 0.1f * static_cast<float>(i % 5);
        l.colors[i] = static_cast<uint8_t>(i % 5 * 40);
    }
    REQUIRE(ooc::writeBlockFile(l.path(), l.atoms.data(), kAtoms, glm::vec3(-100), glm::vec3(100), kAtomsPerBlock, l.blocks,
                                nullptr, l.colors.data()));
    std::vector<OocAtomKind> storage(OOC_MOST_ATOM_KINDS);
    std::vector<unsigned long long> words(kChunks * kAtomsPerBlock);
    std::vector<OocPackedBlock> packed(kChunks);
    ooc::AtomKinds kinds;
    kinds.reset(storage.data());
    const ooc::PackedRing ring{words.data(), packed.data(), &kinds};
    REQUIRE(l.loader.start(l.path(), l.blocks, nullptr, l.ids.data(), nullptr, kChunks, kAtomsPerBlock, 8, &ring));

    uint32_t next = 0;
    std::vector<ooc::LoadedBlock> batch;
    const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    while (next < l.blocks.size() && std::chrono::steady_clock::now() < limit) {
        std::vector<uint32_t> wanted;
        for (uint32_t b = next; b < std::min<size_t>(l.blocks.size(), next + 10); b++) wanted.push_back(b);
        l.loader.request(wanted.data(), wanted.size());
        while (batch.empty() && std::chrono::steady_clock::now() < limit) l.loader.takeCompleted(batch, 1);
        for (const ooc::LoadedBlock& b : batch) {
            const size_t from = size_t(b.chunk) * kAtomsPerBlock, first = size_t(b.blockId) * kAtomsPerBlock;
            REQUIRE(b.atomCount == l.blocks[b.blockId].atomCount);
            for (uint32_t i = 0; i < b.atomCount; i++) {
                const OocAtomKind kind = storage[ooc::packedKind(packed[b.chunk], words[from + i])];
                CHECK(ooc::packedPosition(packed[b.chunk], words[from + i]) == glm::vec3(l.atoms[first + i]));
                CHECK(kind.radius == l.atoms[first + i].w);
                CHECK(kind.color == l.colors[first + i]);
                CHECK(l.ids[from + i] == first + i);
            }
            next++;
        }
        l.loader.release(batch);
        batch.clear();
    }
    CHECK(next == l.blocks.size());
}
