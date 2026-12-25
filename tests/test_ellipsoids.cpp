// The ellipsoids that stand for groups of atoms: their 16 bytes, their screen extent, their ray test and
// how they are fitted to the blocks and nodes of a prepared scene.
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <random>
#include <vector>

#include "doctest/doctest.h"
#include "outofcore/ellipsoids.h"
#include "outofcore/preprocessor.h"

namespace {

constexpr float kPi = 3.14159265f;

const OocEllipsoidFrame kFrame{glm::vec3(-500.0f), 1000.0f / 2097151.0f, 1000.0f / 50000.0f};

ooc::Ellipsoid randomEllipsoid(std::mt19937& rng, float spread)
{
    std::uniform_real_distribution<float> unit(-1.0f, 1.0f), size(0.0f, 1.0f);
    glm::vec3 a(unit(rng), unit(rng), unit(rng)), b(unit(rng), unit(rng), unit(rng));
    a = glm::normalize(a);
    b = glm::normalize(b - glm::dot(a, b) * a);
    ooc::Ellipsoid e;
    e.center = spread * glm::vec3(unit(rng), unit(rng), unit(rng));
    e.axis[0] = a * (1.0f + 20.0f * size(rng));
    e.axis[1] = b * (1.0f + 20.0f * size(rng));
    e.axis[2] = glm::cross(a, b) * (1.0f + 20.0f * size(rng));
    return e;
}

glm::vec3 onSurface(const ooc::Ellipsoid& e, float u, float v)
{
    const glm::vec3 s(std::cos(u) * std::sin(v), std::sin(u) * std::sin(v), std::cos(v));
    return e.center + s.x * e.axis[0] + s.y * e.axis[1] + s.z * e.axis[2];
}

/** A long thin helix and a compact ball of atoms, prepared as a scene. */
ooc::PreprocessResult prepared(const std::string& folder, std::vector<glm::vec4>& atoms, OocHierarchy hierarchy, uint32_t count)
{
    std::mt19937 rng(7);
    std::normal_distribution<float> ball(0.0f, 25.0f);
    for (uint32_t i = 0; i < count; i++) {
        if (i % 4 == 0) {
            const float t = static_cast<float>(i) * 0.01f;
            atoms.push_back(glm::vec4(200.0f + 0.4f * t, 5.0f * std::cos(t), 5.0f * std::sin(t), 1.7f));
        } else {
            atoms.push_back(glm::vec4(ball(rng), ball(rng), ball(rng), 1.5f));
        }
    }
    OocConfig config;
    config.atomsPerBlock = 64;
    config.hierarchy = hierarchy;
    return ooc::preprocess(atoms.data(), count, folder, config);
}

}  // namespace

TEST_CASE("ellipsoid: 16 bytes keep the center, the axes and the color")
{
    std::mt19937 rng(1);
    for (int i = 0; i < 2000; i++) {
        const ooc::Ellipsoid e = randomEllipsoid(rng, 480.0f);
        const glm::vec3 color(0.25f, 0.5f, 0.75f);
        const OocEllipsoid packed = ooc::encodeEllipsoid(kFrame, e, color);
        const ooc::Ellipsoid back = ooc::decodeEllipsoid(kFrame, packed, 0.0f);
        REQUIRE(glm::length(back.center - e.center) < 0.001f);
        REQUIRE(glm::length(ooc::ellipsoidColor(packed) - color) < 0.03f);
        for (int k = 0; k < 3; k++) {
            const float before = glm::length(e.axis[k]), after = glm::length(back.axis[k]);
            REQUIRE(after == doctest::Approx(before).epsilon(0.05));
            // The direction, whatever its sign: under a degree.
            REQUIRE(std::fabs(glm::dot(e.axis[k], back.axis[k])) / (before * after) > 0.9998f);
        }
        REQUIRE(std::fabs(glm::dot(back.axis[0], back.axis[1])) < 1e-3f * glm::length(back.axis[0]) * glm::length(back.axis[1]));
    }
}

TEST_CASE("ellipsoid: thin axes are widened")
{
    ooc::Ellipsoid e;
    e.center = glm::vec3(0.0f);
    e.axis[0] = glm::vec3(1, 0, 0);
    e.axis[1] = glm::vec3(0, 8, 0);
    e.axis[2] = glm::vec3(0, 0, 2);
    const ooc::Ellipsoid wide = ooc::decodeEllipsoid(kFrame, ooc::encodeEllipsoid(kFrame, e, glm::vec3(1.0f)), 4.0f);
    CHECK(glm::length(wide.axis[0]) == doctest::Approx(4.0f));
    CHECK(glm::length(wide.axis[1]) == doctest::Approx(8.0f).epsilon(0.05));
    CHECK(glm::length(wide.axis[2]) == doctest::Approx(4.0f));
}

TEST_CASE("ellipsoid: with equal axes the ray test is that of the sphere, near and far")
{
    for (const float distance : {10.0f, 300.0f, 20000.0f}) {
        const float radius = 2.0f;
        const glm::vec3 center = distance * glm::normalize(glm::vec3(0.2f, -0.4f, -1.0f));
        ooc::Ellipsoid e;
        e.center = center;
        e.axis[0] = radius * glm::normalize(glm::vec3(1, 2, 0));
        e.axis[1] = radius * glm::normalize(glm::vec3(-2, 1, 0));
        e.axis[2] = radius * glm::vec3(0, 0, 1);
        for (int i = 0; i < 400; i++) {
            const float angle = 0.1f * static_cast<float>(i), away = 0.0055f * static_cast<float>(i);  // up to 1.1 radii
            const glm::vec3 side = glm::normalize(glm::cross(center, glm::vec3(0, 1, 0)));
            const glm::vec3 other = glm::normalize(glm::cross(center, side));
            const glm::vec3 rd = glm::normalize(center + away * (std::cos(angle) * side + std::sin(angle) * other));
            if (std::fabs(away - radius) < 0.02f) continue;  // the very edge is a matter of rounding
            const rc::Hit s = rc::intersectSphere(glm::vec3(0), rd, center, radius);
            const rc::Hit h = ooc::intersectEllipsoid(glm::vec3(0), rd, e);
            REQUIRE(h.valid == s.valid);
            if (!s.valid) continue;
            REQUIRE(h.t == doctest::Approx(s.t).epsilon(1e-4));
            REQUIRE(glm::dot(glm::normalize(h.normal), glm::normalize(s.normal)) > 0.995f);
        }
    }
}

TEST_CASE("ellipsoid: a hit is on the surface and faces the ray")
{
    std::mt19937 rng(2);
    std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
    int hits = 0;
    for (int i = 0; i < 4000; i++) {
        const ooc::Ellipsoid e = randomEllipsoid(rng, 10.0f);
        const glm::vec3 eye(0, 0, 200);
        const glm::vec3 rd = glm::normalize(e.center + 12.0f * glm::vec3(unit(rng), unit(rng), unit(rng)) - eye);
        const rc::Hit h = ooc::intersectEllipsoid(eye, rd, e);
        if (!h.valid) continue;
        hits++;
        const glm::vec3 p = eye + h.t * rd - e.center;
        float sum = 0.0f;
        for (const glm::vec3& a : e.axis) {
            const float c = glm::dot(p, a) / glm::dot(a, a);
            sum += c * c;
        }
        REQUIRE(sum == doctest::Approx(1.0f).epsilon(0.01));
        REQUIRE(glm::dot(h.normal, rd) < 0.0f);
        REQUIRE(h.t >= glm::dot(e.center - eye, rd) - ooc::ellipsoidReach(e, rd) - 1e-2f);
    }
    CHECK(hits > 1000);
}

TEST_CASE("ellipsoid: the screen extent holds it all and touches it")
{
    std::mt19937 rng(3);
    const glm::mat3 toCamera(1.0f);  // looks down -z
    for (int i = 0; i < 500; i++) {
        ooc::Ellipsoid e = randomEllipsoid(rng, 40.0f);
        e.center.z -= 100.0f;
        float sx0, sx1, sy0, sy1;
        REQUIRE(ooc::ellipsoidSlopes(toCamera, glm::vec3(0.0f), e, sx0, sx1, sy0, sy1));
        float x0 = 1e9f, x1 = -1e9f, y0 = 1e9f, y1 = -1e9f;
        for (int u = 0; u < 180; u++)
            for (int v = 0; v <= 90; v++) {
                const glm::vec3 p = onSurface(e, static_cast<float>(u) * kPi / 90.0f, static_cast<float>(v) * kPi / 90.0f);
                x0 = std::min(x0, p.x / -p.z);
                x1 = std::max(x1, p.x / -p.z);
                y0 = std::min(y0, p.y / -p.z);
                y1 = std::max(y1, p.y / -p.z);
            }
        REQUIRE(sx0 <= x0 + 1e-4f);
        REQUIRE(sx1 >= x1 - 1e-4f);
        REQUIRE(sy0 <= y0 + 1e-4f);
        REQUIRE(sy1 >= y1 - 1e-4f);
        const float slack = 0.01f * std::max(x1 - x0, y1 - y0) + 1e-4f;
        REQUIRE(sx0 >= x0 - slack);
        REQUIRE(sx1 <= x1 + slack);
        REQUIRE(sy0 >= y0 - slack);
        REQUIRE(sy1 <= y1 + slack);
    }
}

TEST_CASE("ellipsoid: behind the camera there is nothing, across its plane everything")
{
    ooc::Ellipsoid e;
    e.axis[0] = glm::vec3(3, 0, 0);
    e.axis[1] = glm::vec3(0, 3, 0);
    e.axis[2] = glm::vec3(0, 0, 5);
    float a, b, c, d;
    e.center = glm::vec3(0, 0, 6);
    CHECK_FALSE(ooc::ellipsoidSlopes(glm::mat3(1.0f), glm::vec3(0.0f), e, a, b, c, d));
    for (const float z : {4.0f, 0.0f, -4.0f}) {
        e.center = glm::vec3(10, 0, z);
        CHECK(ooc::ellipsoidSlopes(glm::mat3(1.0f), glm::vec3(0.0f), e, a, b, c, d));
        CHECK(a < -1e10f);
        CHECK(b > 1e10f);
    }
}

TEST_CASE("ellipsoids of a scene: every block and node has its own, near its box")
{
    for (const OocHierarchy hierarchy : {OocHierarchy::BVH, OocHierarchy::OCTREE}) {
        std::vector<glm::vec4> atoms;
        const std::string folder = hierarchy == OocHierarchy::BVH ? "ooc_ellipsoids_bvh" : "ooc_ellipsoids_octree";
        const ooc::PreprocessResult scene = prepared(folder, atoms, hierarchy, 40000);
        ooc::EllipsoidLods lods;
        REQUIRE(ooc::buildEllipsoids(scene, 8, lods));
        REQUIRE(lods.perBlock == 8);
        REQUIRE(lods.nodes.size() == scene.octreeNodes.size());
        REQUIRE(lods.shapes.size() >= scene.blocks.size() * 8);

        for (size_t b = 0; b < scene.blocks.size(); b++) {
            glm::vec3 mean(0.0f);
            for (int i = 0; i < 8; i++) {
                const glm::vec3 c = ooc::ellipsoidCenter(lods.frame, lods.shapes[b * 8 + i]);
                REQUIRE(glm::all(glm::greaterThanEqual(c, scene.blocks[b].aabbMin - 0.01f)));
                REQUIRE(glm::all(glm::lessThanEqual(c, scene.blocks[b].aabbMax + 0.01f)));
                mean += c / 8.0f;
            }
            if (scene.blocks[b].atomCount == 64)  // eight groups of eight: their mean is that of the block
                REQUIRE(glm::length(mean - scene.blocks[b].center) < 0.02f);
        }

        int ownLists = 0;
        for (size_t n = 0; n < scene.octreeNodes.size(); n++) {
            const OocOctreeNode& node = scene.octreeNodes[n];
            const auto& list = lods.nodes[n];
            if (node.childBaseIndex < 0) {
                REQUIRE(list.count == 0);
                continue;
            }
            REQUIRE(list.count > 0);
            REQUIRE(list.count <= static_cast<uint32_t>(8 * ooc::kEllipsoidBlocksPerNode));
            REQUIRE(list.offset >= 0);
            REQUIRE(static_cast<size_t>(list.offset) + list.count <= lods.shapes.size());
            ownLists += static_cast<size_t>(list.offset) >= scene.blocks.size() * 8;
            for (uint32_t i = 0; i < list.count; i++) {
                const ooc::Ellipsoid e = ooc::decodeEllipsoid(lods.frame, lods.shapes[list.offset + i], 0.0f);
                for (int c = 0; c < 3; c++) {
                    glm::vec3 d(0.0f);
                    d[c] = 1.0f;
                    const float reach = ooc::ellipsoidReach(e, d);
                    REQUIRE(e.center[c] - reach >= node.aabbMin[c] - list.outside - 0.01f);
                    REQUIRE(e.center[c] + reach <= node.aabbMax[c] + list.outside + 0.01f);
                }
            }
        }
        CHECK(ownLists > 0);  // 625 blocks: the root at least
        std::filesystem::remove_all(folder);
    }
}

TEST_CASE("ellipsoids of a scene: a thin arm stays thin")
{
    // The atoms of the helix: 5 around the x axis and a radius of 1.7. The sphere of a block of it is much wider.
    std::vector<glm::vec4> atoms;
    const ooc::PreprocessResult scene = prepared("ooc_ellipsoids_arm", atoms, OocHierarchy::BVH, 40000);
    ooc::EllipsoidLods lods;
    REQUIRE(ooc::buildEllipsoids(scene, 8, lods));
    int arm = 0;
    for (size_t b = 0; b < scene.blocks.size(); b++) {
        if (scene.blocks[b].aabbMin.x < 190.0f) continue;
        arm++;
        for (int i = 0; i < 8; i++) {
            const ooc::Ellipsoid e = ooc::decodeEllipsoid(lods.frame, lods.shapes[b * 8 + i], 0.0f);
            CHECK(std::fabs(e.center.y) + ooc::ellipsoidReach(e, glm::vec3(0, 1, 0)) < 12.0f);
            CHECK(std::fabs(e.center.z) + ooc::ellipsoidReach(e, glm::vec3(0, 0, 1)) < 12.0f);
        }
    }
    CHECK(arm > 50);
    std::filesystem::remove_all("ooc_ellipsoids_arm");
}

TEST_CASE("ellipsoids of a scene: kept in a file, and made again when they are not of this scene")
{
    std::vector<glm::vec4> atoms;
    ooc::PreprocessResult scene = prepared("ooc_ellipsoids_file", atoms, OocHierarchy::BVH, 20000);
    const std::string path = "ooc_ellipsoids_file/ellipsoids.bin";
    ooc::EllipsoidLods first, again, other;
    REQUIRE(ooc::prepareEllipsoids(scene, 4, path, first));
    REQUIRE(std::filesystem::exists(path));
    const auto written = std::filesystem::last_write_time(path);
    REQUIRE(ooc::prepareEllipsoids(scene, 4, path, again));
    CHECK(std::filesystem::last_write_time(path) == written);
    REQUIRE(again.shapes.size() == first.shapes.size());
    bool same = true;
    for (size_t i = 0; i < first.shapes.size(); i++)
        for (int k = 0; k < 4; k++) same &= first.shapes[i].w[k] == again.shapes[i].w[k];
    CHECK(same);
    CHECK(again.nodes[0].count == first.nodes[0].count);
    REQUIRE(ooc::prepareEllipsoids(scene, 8, path, other));  // another number per block
    CHECK(other.perBlock == 8);

    scene.blockFilePath = "ooc_ellipsoids_file/nothing.bin";
    CHECK_FALSE(ooc::prepareEllipsoids(scene, 8, "", other));
    CHECK(ooc::validEllipsoidsPerBlock(0) == 1);
    CHECK(ooc::validEllipsoidsPerBlock(7) == 4);
    CHECK(ooc::validEllipsoidsPerBlock(100) == 8);
    std::filesystem::remove_all("ooc_ellipsoids_file");
}

TEST_CASE("ellipsoids of a scene: blocks with fewer atoms than ellipsoids")
{
    const std::vector<glm::vec4> atoms{{0, 0, 0, 1}, {5, 0, 0, 1}, {0, 5, 0, 1}};
    OocConfig config;
    const ooc::PreprocessResult scene = ooc::preprocess(atoms.data(), 3, "ooc_ellipsoids_few", config);
    ooc::EllipsoidLods lods;
    REQUIRE(ooc::buildEllipsoids(scene, 8, lods));
    REQUIRE(lods.shapes.size() == 8);
    for (const OocEllipsoid& s : lods.shapes) {
        const glm::vec3 c = ooc::ellipsoidCenter(lods.frame, s);
        float nearest = 1e9f;
        for (const glm::vec4& a : atoms) nearest = std::min(nearest, glm::length(glm::vec3(a) - c));
        CHECK(nearest < 0.01f);
    }
    std::filesystem::remove_all("ooc_ellipsoids_few");
}
