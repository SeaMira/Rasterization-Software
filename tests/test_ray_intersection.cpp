// Host (sequential CPU) ray intersection math. Ray directions are unit length.
// TODO: run these same cases against the __host__ __device__ helpers in
// kernels/common/raycast.cuh once that header is merged.
#include <cmath>
#include <random>
#include <glm/glm.hpp>

#include "doctest/doctest.h"
#include "glm_approx.h"
#include "utils/sequential/aux_functions_sphere.h"

// Defined in aux_functions_cylinder.cpp but not declared in any header.
// Returns (t, unnormalised outward normal), or all -1 on a miss.
glm::vec4 iCylinder(glm::vec3 ro, glm::vec3 rd, glm::vec3 pa, glm::vec3 pb, float ra);

namespace {

const glm::vec3 kZ(0, 0, 1);

// Axis along +Y from y = -1 to y = 1, radius 0.5.
glm::vec4 hitUnitCylinder(glm::vec3 ro, glm::vec3 rd) {
    return iCylinder(ro, rd, {0, -1, 0}, {0, 1, 0}, 0.5f);
}

} // namespace

TEST_CASE("sphere: a head-on ray hits the near surface") {
    CHECK(iSphere({0, 0, -5}, kZ, {0, 0, 0}, 1.0f) == doctest::Approx(4.0f));
    CHECK(iSphere({2, 3, -5}, kZ, {2, 3, 5}, 2.0f) == doctest::Approx(8.0f));
}

TEST_CASE("sphere: misses return -1") {
    CHECK(iSphere({0, 1.01f, -5}, kZ, {0, 0, 0}, 1.0f) == -1.0f);
    CHECK(iSphere({5, 5, 0}, kZ, {0, 0, 0}, 1.0f) == -1.0f);
}

TEST_CASE("sphere: a tangent ray touches at one point") {
    CHECK(iSphere({0, 1, -5}, kZ, {0, 0, 0}, 1.0f) == doctest::Approx(5.0f));
}

TEST_CASE("sphere: origin inside or past the sphere gives a negative distance") {
    // Only the near root is returned, so callers testing t > 0 treat both as misses.
    CHECK(iSphere({0, 0, 0}, kZ, {0, 0, 0}, 1.0f) == doctest::Approx(-1.0f));
    CHECK(iSphere({0, 0, 0.5f}, kZ, {0, 0, 0}, 1.0f) == doctest::Approx(-1.5f));
    CHECK(iSphere({0, 0, 5}, kZ, {0, 0, 0}, 1.0f) == doctest::Approx(-6.0f));
}

TEST_CASE("sphere: random rays agree with the closest-approach construction") {
    std::mt19937 rng(99);
    auto uniform = [&rng](float lo, float hi) {
        return lo + (hi - lo) * (static_cast<float>(rng() % 100000u) / 100000.0f);
    };
    int hits = 0;
    for (int i = 0; i < 2000; ++i) {
        const glm::vec3 ro(uniform(-1, 1), uniform(-1, 1), -10.0f);
        const glm::vec3 centre(uniform(-2, 2), uniform(-2, 2), uniform(-2, 2));
        const float radius = uniform(0.2f, 2.0f);
        const glm::vec3 rd = glm::normalize(
            glm::vec3(uniform(-0.3f, 0.3f), uniform(-0.3f, 0.3f), 1.0f));

        const float along = glm::dot(centre - ro, rd);
        const float distance = glm::length(ro + along * rd - centre);
        if (std::abs(distance - radius) < 1e-2f) continue; // grazing: rounding decides

        const float t = iSphere(ro, rd, centre, radius);
        if (distance > radius) {
            CHECK(t == -1.0f);
        } else {
            ++hits;
            const float expected = along - std::sqrt(radius * radius - distance * distance);
            CHECK(t == doctest::Approx(expected).epsilon(1e-3));
            CHECK(glm::length(ro + t * rd - centre) == doctest::Approx(radius).epsilon(1e-3));
        }
    }
    CHECK(hits > 100);
}

TEST_CASE("cylinder: a ray hits the near side of the body") {
    const glm::vec4 hit = hitUnitCylinder({0, 0.25f, -5}, kZ);
    CHECK(hit.x == doctest::Approx(4.5f));
    CHECK_VEC3(glm::vec3(hit.y, hit.z, hit.w), glm::vec3(0, 0, -0.5f));
}

TEST_CASE("cylinder: an oblique ray hits where the analytic circle says") {
    // In the XZ plane the body is the circle x^2 + z^2 = 0.25.
    const glm::vec3 ro(-3, 0, -3);
    const glm::vec3 rd = glm::normalize(glm::vec3(1, 0.1f, 1));
    const glm::vec4 hit = hitUnitCylinder(ro, rd);
    const glm::vec3 p = ro + hit.x * rd;
    CHECK(hit.x > 0.0f);
    CHECK(std::hypot(p.x, p.z) == doctest::Approx(0.5f));
    CHECK_VEC3(glm::vec3(hit.y, hit.z, hit.w), glm::vec3(p.x, 0, p.z));
}

TEST_CASE("cylinder: misses beside and beyond the ends") {
    CHECK(hitUnitCylinder({0.6f, 0, -5}, kZ).x == -1.0f);
    CHECK(hitUnitCylinder({0, 1.5f, -5}, kZ).x == -1.0f);
    CHECK(hitUnitCylinder({0, -1.5f, -5}, kZ).x == -1.0f);
}

TEST_CASE("cylinder: a tangent ray touches the body") {
    const glm::vec4 hit = hitUnitCylinder({0.5f, 0, -5}, kZ);
    CHECK(hit.x == doctest::Approx(5.0f));
    CHECK_VEC3(glm::vec3(hit.y, hit.z, hit.w), glm::vec3(0.5f, 0, 0));
}

TEST_CASE("cylinder: the body is open, so rays along the axis miss") {
    // Cap intersection is commented out in both the CPU and GPU versions.
    CHECK_FALSE(hitUnitCylinder({0, -5, 0}, {0, 1, 0}).x > 0.0f);
    CHECK_FALSE(hitUnitCylinder({0.25f, -5, 0}, {0, 1, 0}).x > 0.0f);
    CHECK_FALSE(hitUnitCylinder({2, -5, 0}, {0, 1, 0}).x > 0.0f);
}

TEST_CASE("cylinder: origin inside or past the body is not a forward hit") {
    CHECK(hitUnitCylinder({0, 0, 0}, kZ).x == doctest::Approx(-0.5f));
    CHECK(hitUnitCylinder({0, 0, 5}, kZ).x == doctest::Approx(-5.5f));
}
