#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>
#include <glm/glm.hpp>

#include "doctest/doctest.h"
#include "outofcore/block_codec.h"
#include "outofcore/outofcore_types.h"

namespace {

struct Block {
    std::vector<glm::vec4> atoms;
    std::vector<uint32_t> ids;
    std::vector<uint8_t> colors;
    uint32_t count() const { return static_cast<uint32_t>(atoms.size()); }
};

/** A chain that wanders near @p center, with the radii and colors of four elements. */
Block chain(uint32_t count, glm::vec3 center, uint32_t firstId = 1000, uint32_t idStep = 3) {
    std::mt19937 rng(7);
    const float radii[4] = {1.7f, 1.55f, 1.52f, 1.8f};
    Block b;
    uint32_t id = firstId;
    for (uint32_t i = 0; i < count; i++) {
        const auto jump = [&] { return (static_cast<float>(rng() % 10000u) / 10000.0f - 0.5f) * 3.0f; };
        center += glm::vec3(jump(), jump(), jump());
        const uint32_t kind = rng() % 4u;
        b.atoms.push_back(glm::vec4(center, radii[kind]));
        b.colors.push_back(static_cast<uint8_t>(kind * 9));
        b.ids.push_back(id);
        id += 1 + rng() % idStep;
    }
    return b;
}

/** Bytes of the block after a round trip that is checked. */
size_t roundTrip(const Block& b) {
    Block r = b;
    REQUIRE(ooc::roundForCodec(r.atoms.data(), r.colors.data(), r.count()));
    std::vector<unsigned char> bytes(static_cast<size_t>(oocBlockFileBytes(b.count())) + 64);
    const size_t size = ooc::encodeBlock(r.atoms.data(), r.ids.data(), r.colors.data(), r.count(), bytes.data(), bytes.size());
    REQUIRE(size > 0);
    CHECK(ooc::encodeBlock(r.atoms.data(), r.ids.data(), r.colors.data(), r.count(), bytes.data(), size) == size);
    std::vector<unsigned char> shorter(size);
    CHECK(ooc::encodeBlock(r.atoms.data(), r.ids.data(), r.colors.data(), r.count(), shorter.data(), size - 1) == 0);

    bytes.resize(size);
    bytes.resize(size + ooc::kDecodePadding, 0xFF);  // what follows in the file must not matter
    Block out{std::vector<glm::vec4>(b.count()), std::vector<uint32_t>(b.count()), std::vector<uint8_t>(b.count())};
    REQUIRE(ooc::decodeBlock(bytes.data(), size, b.count(), out.atoms.data(), out.ids.data(), out.colors.data()));
    CHECK(out.atoms == r.atoms);  // what was rounded comes back exactly
    CHECK(out.ids == b.ids);
    CHECK(out.colors == b.colors);
    CHECK(ooc::decodeBlock(bytes.data(), size, b.count(), out.atoms.data(), nullptr, nullptr));
    CHECK_FALSE(ooc::decodeBlock(bytes.data(), size, b.count() + 1, out.atoms.data(), nullptr, nullptr));
    for (uint32_t i = 0; i < b.count(); i++) {
        CHECK(out.atoms[i].w == b.atoms[i].w);
        for (int c = 0; c < 3; c++) {
            const float ulp = std::nextafter(std::abs(b.atoms[i][c]), 1e9f) - std::abs(b.atoms[i][c]);
            CHECK(std::abs(out.atoms[i][c] - b.atoms[i][c]) <= std::max(ooc::kPositionStep / 2, ulp / 2));
        }
    }
    return size;
}

} // namespace

TEST_CASE("a block comes back with its ids, colors and radii, and its positions within half a step") {
    for (const uint32_t count : {1u, 2u, 32u, 33u, 34u, 100u, 512u, 4096u}) {
        CAPTURE(count);
        roundTrip(chain(count, glm::vec3(0.0f)));
        roundTrip(chain(count, glm::vec3(-3000.0f, 200.0f, 5000.0f), 4000000000u));
    }
}

TEST_CASE("a block of a molecule fits in one page of the disk") {
    CHECK(roundTrip(chain(512, glm::vec3(1500.0f, -800.0f, 40.0f))) <= OOC_PAGE_BYTES);
}

TEST_CASE("extreme steps between atoms and between ids") {
    Block b;
    for (uint32_t i = 0; i < 70; i++) {
        const float far = 262143.0f * ((i & 1) ? 1.0f : -1.0f);
        b.atoms.push_back(glm::vec4(far, -far, far, 1.0f));
        b.ids.push_back(i < 69 ? i : 0xFFFFFFFEu);
        b.colors.push_back(static_cast<uint8_t>(i));
    }
    roundTrip(b);
    std::fill(b.atoms.begin(), b.atoms.end(), glm::vec4(1.0f));  // no step at all
    std::fill(b.ids.begin(), b.ids.end(), 5u);
    std::fill(b.colors.begin(), b.colors.end(), uint8_t(3));
    CHECK(roundTrip(b) < 60);
}

TEST_CASE("positions far from the origin, or on the grid, do not change") {
    Block b = chain(200, glm::vec3(3000.0f, -2500.0f, 4000.0f));
    const auto before = b.atoms;
    REQUIRE(ooc::roundForCodec(b.atoms.data(), b.colors.data(), b.count()));
    CHECK(b.atoms == before);
}

TEST_CASE("blocks that do not fit in the form are refused and left as they were") {
    const auto refused = [](const Block& b) {
        Block r = b;
        const bool taken = ooc::roundForCodec(r.atoms.data(), r.colors.data(), r.count());
        return !taken && std::equal(r.atoms.begin(), r.atoms.end(), b.atoms.begin(), [](const glm::vec4& x, const glm::vec4& y) {
            return x == y || std::isnan(y.x);
        });
    };
    Block b = chain(300, glm::vec3(0.0f));
    b.atoms[299].x = 300000.0f;
    CHECK(refused(b));
    b.atoms[299].x = std::numeric_limits<float>::quiet_NaN();
    CHECK(refused(b));
    b = chain(300, glm::vec3(0.0f));
    b.atoms[10].w = 0.1f;  // half a step would be visible
    CHECK(refused(b));
    for (uint32_t i = 0; i < 300; i++) b.atoms[i].w = 1.0f + 0.001f * static_cast<float>(i);
    CHECK(refused(b));
    CHECK_FALSE(ooc::roundForCodec(b.atoms.data(), b.colors.data(), 0));
}

TEST_CASE("damaged data never reads or writes outside") {
    Block b = chain(512, glm::vec3(100.0f));
    REQUIRE(ooc::roundForCodec(b.atoms.data(), b.colors.data(), b.count()));
    std::vector<unsigned char> good(static_cast<size_t>(oocBlockFileBytes(512)));
    const size_t size = ooc::encodeBlock(b.atoms.data(), b.ids.data(), b.colors.data(), 512, good.data(), good.size());
    good.resize(size + ooc::kDecodePadding);
    std::vector<glm::vec4> atoms(512);
    std::vector<uint32_t> ids(512);
    std::vector<uint8_t> colors(512);
    CHECK_FALSE(ooc::decodeBlock(good.data(), size - 1, 512, atoms.data(), ids.data(), colors.data()));
    CHECK_FALSE(ooc::decodeBlock(good.data(), 3, 512, atoms.data(), ids.data(), colors.data()));
    std::mt19937 rng(3);
    for (int k = 0; k < 2000; k++) {
        auto bad = good;
        for (int j = 0; j < 8; j++) bad[rng() % size] = static_cast<unsigned char>(rng());
        ooc::decodeBlock(bad.data(), size, 512, atoms.data(), ids.data(), colors.data());
    }
}
