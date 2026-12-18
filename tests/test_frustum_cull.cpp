#include <cmath>
#include <glm/glm.hpp>

#include "doctest/doctest.h"
#include "algorithms/frustum_cull.h"
#include "ux/camera.h"

// Camera at the origin looking down +Z, 90 degree vertical FOV, square viewport:
// the frustum is |x| <= z, |y| <= z, 0.1 <= z <= 1000.
namespace {

Camera makeCamera(int width = 512, int height = 512) {
    Camera camera(width, height);
    camera.fov = 90.0f;
    return camera;
}

bool sphereVisible(const Frustum& f, float x, float y, float z, float r) {
    glm::vec4 sphere(x, y, z, r);
    return f.isSphereInside(sphere);
}

} // namespace

TEST_CASE("spheres clearly inside the frustum are visible") {
    Camera camera = makeCamera();
    const Frustum f(camera);
    CHECK(sphereVisible(f, 0, 0, 10, 1));
    CHECK(sphereVisible(f, 5, -5, 10, 0.5f));
    CHECK(sphereVisible(f, 0, 0, 999, 0.5f));
    CHECK(sphereVisible(f, 0, 0, 0.5f, 0.1f));
}

TEST_CASE("spheres clearly outside any plane are culled") {
    Camera camera = makeCamera();
    const Frustum f(camera);
    CHECK_FALSE(sphereVisible(f, 0, 0, -10, 1));    // behind (near)
    CHECK_FALSE(sphereVisible(f, 0, 0, 1010, 1));   // beyond far
    CHECK_FALSE(sphereVisible(f, 20, 0, 10, 1));    // +X side
    CHECK_FALSE(sphereVisible(f, -20, 0, 10, 1));   // -X side
    CHECK_FALSE(sphereVisible(f, 0, 20, 10, 1));    // top
    CHECK_FALSE(sphereVisible(f, 0, -20, 10, 1));   // bottom
}

TEST_CASE("spheres crossing a plane are visible") {
    Camera camera = makeCamera();
    const Frustum f(camera);
    CHECK(sphereVisible(f, 0, 0, -0.5f, 1));
    CHECK(sphereVisible(f, 0, 0, 1000.5f, 1));
    // Distance from (x, 0, 10) to the side plane |x| = z is (x - 10) / sqrt(2).
    const float inside = 10.0f + 0.9f * std::sqrt(2.0f);
    CHECK(sphereVisible(f, inside, 0, 10, 1));
    CHECK(sphereVisible(f, -inside, 0, 10, 1));
    CHECK(sphereVisible(f, 0, inside, 10, 1));
    CHECK(sphereVisible(f, 0, -inside, 10, 1));
    const float outside = 10.0f + 1.1f * std::sqrt(2.0f);
    CHECK_FALSE(sphereVisible(f, outside, 0, 10, 1));
    CHECK_FALSE(sphereVisible(f, 0, outside, 10, 1));
}

TEST_CASE("the viewport aspect ratio widens the horizontal planes only") {
    Camera camera = makeCamera(1024, 512);
    const Frustum f(camera);
    CHECK(sphereVisible(f, 18, 0, 10, 0.5f));
    CHECK_FALSE(sphereVisible(f, 0, 18, 10, 0.5f));
}

TEST_CASE("the frustum follows the camera position and orientation") {
    Camera camera = makeCamera();
    camera.SetPosition(100, 0, 0);
    camera.lookAtTarget(glm::vec3(0, 0, 0)); // now looking down -X
    const Frustum f(camera);
    CHECK(sphereVisible(f, 90, 0, 0, 1));
    CHECK(sphereVisible(f, 0, 0, 0, 1));
    CHECK_FALSE(sphereVisible(f, 110, 0, 0, 1));
    CHECK_FALSE(sphereVisible(f, 90, 0, 30, 1));
}

TEST_CASE("cylinders are tested through their bounding box") {
    Camera camera = makeCamera();
    const Frustum f(camera);
    CHECK(f.isCylinderInside({-1, 0, 10}, {1, 0, 10}, 0.5f));
    CHECK(f.isCylinderInside({0, 0, 10}, {50, 0, 10}, 0.5f));       // crosses a side plane
    CHECK(f.isCylinderInside({-50, 0, 10}, {50, 0, 10}, 0.5f));     // both ends outside
    CHECK_FALSE(f.isCylinderInside({30, 0, 10}, {50, 0, 10}, 0.5f));
    CHECK_FALSE(f.isCylinderInside({-1, 0, -10}, {1, 0, -10}, 0.5f));
    CHECK_FALSE(f.isCylinderInside({0, 30, 10}, {0, 50, 10}, 0.5f));
}

TEST_CASE("Plane stores a unit normal and the signed offset") {
    const Plane plane(glm::vec3(0, 3, 0), glm::vec3(0, 10, 0));
    CHECK(plane.normal == glm::vec3(0, 1, 0));
    CHECK(plane.distance == doctest::Approx(3.0f));
    BBox3D above{{-1, 4, -1}, {1, 5, 1}};
    BBox3D straddling{{-1, 2, -1}, {1, 4, 1}};
    BBox3D below{{-1, 0, -1}, {1, 2, 1}};
    CHECK(plane.isOnOrForwardPlaneAABB(above));
    CHECK(plane.isOnOrForwardPlaneAABB(straddling));
    CHECK_FALSE(plane.isOnOrForwardPlaneAABB(below));
}
