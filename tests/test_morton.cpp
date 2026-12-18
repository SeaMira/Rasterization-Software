#include <cstdint>
#include <random>

#include "doctest/doctest.h"
#include "outofcore/morton.h"

namespace {

// Reference decoder (the module only encodes): gathers every third bit.
uint32_t compactBits(uint32_t code, int shift) {
    uint32_t v = 0;
    for (int bit = 0; bit < 10; ++bit)
        v |= ((code >> (3 * bit + shift)) & 1u) << bit;
    return v;
}

void checkRoundTrip(uint32_t x, uint32_t y, uint32_t z) {
    const uint32_t code = encodeMorton3D_30(x, y, z);
    CHECK(compactBits(code, 2) == x);
    CHECK(compactBits(code, 1) == y);
    CHECK(compactBits(code, 0) == z);
}

} // namespace

TEST_CASE("expandBits10 spreads each bit to every third position") {
    CHECK(expandBits10(0u) == 0u);
    CHECK(expandBits10(1u) == 1u);
    CHECK(expandBits10(2u) == 8u);
    CHECK(expandBits10(1023u) == 0x09249249u);
}

TEST_CASE("encodeMorton3D_30 round trips through a bit-gathering decoder") {
    checkRoundTrip(0, 0, 0);
    checkRoundTrip(1023, 1023, 1023);
    checkRoundTrip(1023, 0, 0);
    checkRoundTrip(0, 1023, 0);
    checkRoundTrip(0, 0, 1023);
    std::mt19937 rng(7);
    for (int i = 0; i < 2000; ++i)
        checkRoundTrip(rng() % 1024, rng() % 1024, rng() % 1024);
}

TEST_CASE("Morton code uses x as the most significant axis, then y, then z") {
    CHECK(encodeMorton3D_30(1, 0, 0) == 4u);
    CHECK(encodeMorton3D_30(0, 1, 0) == 2u);
    CHECK(encodeMorton3D_30(0, 0, 1) == 1u);
    CHECK(encodeMorton3D_30(1023, 1023, 1023) == (1u << 30) - 1u);
}

TEST_CASE("Morton code is monotonic in each coordinate") {
    for (uint32_t i = 1; i < 1024; ++i) {
        CHECK(encodeMorton3D_30(i, 5, 9) > encodeMorton3D_30(i - 1, 5, 9));
        CHECK(encodeMorton3D_30(5, i, 9) > encodeMorton3D_30(5, i - 1, 9));
        CHECK(encodeMorton3D_30(5, 9, i) > encodeMorton3D_30(5, 9, i - 1));
    }
}

TEST_CASE("Morton order visits one octant completely before the next") {
    CHECK(encodeMorton3D_30(511, 511, 511) < encodeMorton3D_30(0, 0, 512));
    CHECK(encodeMorton3D_30(511, 511, 1023) < encodeMorton3D_30(0, 512, 0));
    CHECK(encodeMorton3D_30(511, 1023, 1023) < encodeMorton3D_30(512, 0, 0));
}

TEST_CASE("mortonFromNormalized quantises [0,1] to 10 bits and clamps outside") {
    CHECK(mortonFromNormalized(0.0f, 0.0f, 0.0f) == 0u);
    CHECK(mortonFromNormalized(1.0f, 1.0f, 1.0f) == encodeMorton3D_30(1023, 1023, 1023));
    CHECK(mortonFromNormalized(0.5f, 0.25f, 0.0f) == encodeMorton3D_30(511, 255, 0));
    CHECK(mortonFromNormalized(-3.0f, -0.001f, -1e9f) == 0u);
    CHECK(mortonFromNormalized(2.0f, 1.001f, 1e9f) == encodeMorton3D_30(1023, 1023, 1023));
}
