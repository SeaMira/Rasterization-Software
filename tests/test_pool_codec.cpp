// The atoms of the compact pool: 8 bytes each, read in any order, equal to the ones of the disk.
#include <cmath>
#include <random>
#include <thread>
#include <vector>

#include "doctest/doctest.h"
#include "outofcore/pool_codec.h"

namespace {

struct Pool {
    std::vector<OocAtomKind> storage = std::vector<OocAtomKind>(OOC_MOST_ATOM_KINDS);
    ooc::AtomKinds kinds;
    Pool() { kinds.reset(storage.data()); }

    /** Largest error of a coordinate; radius and color must be the same. */
    float worst(const std::vector<glm::vec4>& atoms, const std::vector<uint8_t>& colors, OocPackedBlock& block)
    {
        std::vector<unsigned long long> words(atoms.size());
        ooc::packBlock(atoms.data(), colors.data(), static_cast<uint32_t>(atoms.size()), kinds, block, words.data());
        float worst = 0.0f;
        for (size_t i = atoms.size(); i-- > 0;) {  // any order
            const glm::vec3 p = ooc::packedPosition(block, words[i]);
            for (int c = 0; c < 3; c++) worst = std::max(worst, std::fabs(p[c] - atoms[i][c]));
            const uint32_t k = ooc::packedKind(block, words[i]);
            REQUIRE(k < kinds.count());
            REQUIRE(storage[k].radius == atoms[i].w);
            REQUIRE(storage[k].color == colors[i]);
        }
        return worst;
    }
};

/** @p kinds different radii in a box of that size around @p center, rounded as in the disk. */
void fill(std::vector<glm::vec4>& atoms, std::vector<uint8_t>& colors, glm::vec3 center, glm::vec3 size, int kinds, int count = 512)
{
    std::mt19937 rng(static_cast<unsigned>(size.x * 7 + kinds));
    std::uniform_real_distribution<float> unit(-0.5f, 0.5f);
    atoms.clear();
    colors.clear();
    for (int i = 0; i < count; i++) {
        const glm::vec3 p = center + size * glm::vec3(unit(rng), unit(rng), unit(rng));
        const int k = static_cast<int>(rng() % kinds);
        atoms.push_back(glm::vec4(p, 1.0f + 0.01f * static_cast<float>(k)));
        colors.push_back(static_cast<uint8_t>(k * 3));
    }
    for (glm::vec4& a : atoms)
        for (int c = 0; c < 3; c++) a[c] = static_cast<float>(std::lround(a[c] / ooc::kPositionStep)) * ooc::kPositionStep;
}

}  // namespace

TEST_CASE("compact pool: blocks of the size of a molecule are exact") {
    Pool pool;
    std::vector<glm::vec4> atoms;
    std::vector<uint8_t> colors;
    for (const glm::vec3 center : {glm::vec3(0.0f), glm::vec3(-3000.0f, 20.0f, 9000.0f), glm::vec3(250000.0f, -250000.0f, 1.0f)})
        for (const glm::vec3 size : {glm::vec3(20.0f), glm::vec3(60.0f, 10.0f, 25.0f), glm::vec3(1e-3f), glm::vec3(300.0f, 4.0f, 0.0f)})
            for (const int kinds : {1, 5, 16}) {
                fill(atoms, colors, center, size, kinds);
                OocPackedBlock block;
                CHECK(pool.worst(atoms, colors, block) == 0.0f);
                CHECK(((block.bits >> 15) & 31u) == 0u);
            }
}

TEST_CASE("compact pool: a block that is too long loses as little as it can") {
    Pool pool;
    std::vector<glm::vec4> atoms;
    std::vector<uint8_t> colors;
    for (const float size : {600.0f, 3000.0f, 200000.0f, 500000.0f}) {
        fill(atoms, colors, glm::vec3(0.0f), glm::vec3(size), 20);
        OocPackedBlock block;
        const float worst = pool.worst(atoms, colors, block);
        const unsigned int shift = (block.bits >> 15) & 31u;
        CHECK(shift > 0);
        // Half a step, and what a float cannot say that far away.
        CHECK(worst <= 0.5f * ooc::kPositionStep * static_cast<float>(1u << shift) + size * 6e-8f);
        CHECK(worst <= size / 200000.0f);
    }
}

TEST_CASE("compact pool: one atom, and all of them in the same place") {
    Pool pool;
    OocPackedBlock block;
    CHECK(pool.worst({glm::vec4(-1.5f, 2.25f, 0.0f, 1.7f)}, {9}, block) == 0.0f);
    CHECK(pool.worst(std::vector<glm::vec4>(512, glm::vec4(7.0f, 7.0f, -7.0f, 1.0f)), std::vector<uint8_t>(512, 0), block) == 0.0f);
}

TEST_CASE("compact pool: the threads share the table of kinds") {
    Pool pool;
    std::vector<std::thread> threads;
    std::vector<uint32_t> found[8];
    for (int t = 0; t < 8; t++)
        threads.emplace_back([&, t] {
            for (int i = 0; i < 1000; i++)
                found[t].push_back(pool.kinds.find(1.0f + 0.001f * static_cast<float>(i % 300), static_cast<uint8_t>(i % 3)));
        });
    for (std::thread& t : threads) t.join();
    CHECK(pool.kinds.count() == 300);  // i % 3 follows from i % 300
    for (int t = 1; t < 8; t++) CHECK(found[t] == found[0]);
}

TEST_CASE("compact pool: with the table full the nearest radius of the same color is used") {
    Pool pool;
    for (uint32_t i = 0; i < OOC_MOST_ATOM_KINDS; i++)
        CHECK(pool.kinds.find(1.0f + 0.001f * static_cast<float>(i / 2), static_cast<uint8_t>(i % 2)) == i);
    const uint32_t k = pool.kinds.find(1.50042f, 1);
    CHECK(pool.kinds.count() == OOC_MOST_ATOM_KINDS);
    CHECK(pool.storage[k].color == 1);
    CHECK(pool.storage[k].radius == doctest::Approx(1.5f).epsilon(1e-4));
}

TEST_CASE("compact pool: only for scenes whose blocks are all compact in the disk") {
    std::vector<OocBlockMetadata> blocks(3);
    for (OocBlockMetadata& b : blocks) {
        b.atomCount = 512;
        b.fileBytes = 4000;
    }
    CHECK(ooc::canPackPool(blocks));
    blocks[1].fileBytes = static_cast<uint32_t>(oocBlockFileBytes(512));
    CHECK_FALSE(ooc::canPackPool(blocks));
}
