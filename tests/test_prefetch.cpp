#include <algorithm>
#include <cstdint>
#include <set>
#include <vector>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include "doctest/doctest.h"
#include "outofcore/prefetch.h"
#include "outofcore/preprocessor.h"
#include "synthetic_atoms.h"
#include "temp_dir.h"

namespace {

/** Corners of the box inside the six half spaces of the frustum: any of them means visible. */
bool cornerInView(const OocBlockMetadata& b, const glm::mat4& viewProj)
{
    for (int i = 0; i < 8; i++) {
        const glm::vec4 c = viewProj * glm::vec4((i & 1) ? b.aabbMax.x : b.aabbMin.x, (i & 2) ? b.aabbMax.y : b.aabbMin.y,
                                                 (i & 4) ? b.aabbMax.z : b.aabbMin.z, 1.0f);
        if (c.w > 0.0f && std::abs(c.x) <= c.w && std::abs(c.y) <= c.w) return true;
    }
    return false;
}

} // namespace

TEST_CASE("extrapolate follows the motion of the camera")
{
    ooc::CameraPose a, b;
    b.position = glm::vec3(1.0f, 0.0f, 0.0f);
    const ooc::CameraPose still = ooc::extrapolate(a, a, 10.0f);
    CHECK(still.position == a.position);
    CHECK(still.front == a.front);
    CHECK(ooc::extrapolate(a, b, 3.0f).position.x == doctest::Approx(4.0f));
    // Turning around completely must not give a null direction.
    b.front = -a.front;
    CHECK(glm::length(ooc::extrapolate(a, b, 1.0f).front) == doctest::Approx(1.0f));
}

TEST_CASE("blocksInView finds every block with a corner in view, once")
{
    TempDir dir;
    std::vector<glm::vec4> atoms;
    for (int i = 0; i < 20 * 20 * 20; i++)
        atoms.emplace_back(2.0f * (i % 20), 2.0f * ((i / 20) % 20), 2.0f * (i / 400), 0.5f);
    OocConfig config;
    config.atomsPerBlock = 32;
    const ooc::PreprocessResult r = ooc::preprocess(atoms.data(), static_cast<uint32_t>(atoms.size()), dir.path.string(), config);

    const glm::mat4 proj = glm::perspective(glm::radians(45.0f), 1.0f, 0.1f, 1000.0f);
    ooc::CameraPose pose;
    for (const glm::vec3 eye : {glm::vec3(19.0f, 19.0f, 80.0f), glm::vec3(19.0f, 19.0f, 19.0f), glm::vec3(-5.0f, 3.0f, 30.0f)}) {
        pose.position = eye;
        const glm::mat4 viewProj = proj * ooc::viewMatrix(pose);
        std::vector<uint32_t> found;
        ooc::blocksInView(r.octreeNodes, r.blockIndexBuffer, viewProj, 0.0f, found);
        const std::set<uint32_t> unique(found.begin(), found.end());
        CHECK(unique.size() == found.size());
        for (uint32_t id = 0; id < r.blocks.size(); id++)
            if (cornerInView(r.blocks[id], viewProj)) CHECK(unique.count(id) == 1);
    }

    // Behind the camera: nothing. Very far away: the proxies stand for everything.
    std::vector<uint32_t> none;
    pose.position = glm::vec3(19.0f, 19.0f, -100.0f);
    ooc::blocksInView(r.octreeNodes, r.blockIndexBuffer, proj * ooc::viewMatrix(pose), 0.0f, none);
    CHECK(none.empty());
    pose.position = glm::vec3(19.0f, 19.0f, 900.0f);
    ooc::blocksInView(r.octreeNodes, r.blockIndexBuffer, proj * ooc::viewMatrix(pose), 0.005f, none);
    CHECK(none.empty());
}
