#include <vector>

#include "doctest/doctest.h"
#include "algorithms/occlusion_cull.h"

namespace {

// 4x4 buffer filled with `depth`. getDepth uses a bottom-left origin.
DepthBuffer makeBuffer(float depth) {
    DepthBuffer buffer;
    buffer.m_width = 4;
    buffer.m_height = 4;
    buffer.m_maxDepth = 1.0f;
    buffer.data.assign(16, depth);
    return buffer;
}

void setDepth(DepthBuffer& b, int x, int y, float depth) {
    b.data[(b.m_height - y - 1) * b.m_width + x] = depth;
}

} // namespace

TEST_CASE("getDepth addresses from the bottom-left and returns max depth outside") {
    DepthBuffer buffer = makeBuffer(0.5f);
    setDepth(buffer, 1, 0, 0.25f);
    CHECK(buffer.getDepth(1, 0) == 0.25f);
    CHECK(buffer.data[13] == 0.25f);
    CHECK(buffer.getDepth(-1, 0) == 1.0f);
    CHECK(buffer.getDepth(0, 4) == 1.0f);
}

TEST_CASE("each Hi-Z level keeps the farthest depth of its 2x2 texels") {
    DepthBuffer buffer = makeBuffer(0.2f);
    setDepth(buffer, 3, 3, 0.9f);
    const HierarchicalZBuffer pyramid = generateHiZPyramid(buffer, 2);
    REQUIRE(pyramid.size() == 3);
    CHECK(pyramid[1].m_width == 2);
    CHECK(pyramid[1].getDepth(1, 1) == 0.9f);
    CHECK(pyramid[1].getDepth(0, 0) == 0.2f);
    CHECK(pyramid[2].m_width == 1);
    CHECK(pyramid[2].getDepth(0, 0) == 0.9f);
}

TEST_CASE("a pixel is occluded only when it is behind the stored depth") {
    const HierarchicalZBuffer pyramid = generateHiZPyramid(makeBuffer(0.5f), 2);
    CHECK(isPixelOccluded(0.6f, pyramid, 2, 2));
    CHECK_FALSE(isPixelOccluded(0.4f, pyramid, 2, 2));
    CHECK(isPixelLastLevelOccluded(0.6f, pyramid, 2, 2));
    CHECK_FALSE(isPixelLastLevelOccluded(0.4f, pyramid, 2, 2));
}

TEST_CASE("a billboard is visible when any sample is in front") {
    const HierarchicalZBuffer pyramid = generateHiZPyramid(makeBuffer(0.5f), 2);
    std::vector<PixelZ> hidden{PixelZ(0, 0, 0.8f), PixelZ(3, 3, 0.9f)};
    std::vector<PixelZ> partly{PixelZ(0, 0, 0.8f), PixelZ(3, 3, 0.1f)};
    CHECK_FALSE(isBillboardVisible(hidden, pyramid));
    CHECK(isBillboardVisible(partly, pyramid));
}
