#include <cmath>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include "doctest/doctest.h"
#include "glm_approx.h"
#include "ux/camera.h"

namespace {

glm::vec3 toNdc(const glm::mat4& m, glm::vec3 p) {
    const glm::vec4 clip = m * glm::vec4(p, 1.0f);
    return glm::vec3(clip) / clip.w;
}

} // namespace

TEST_CASE("a new camera sits at the origin looking down +Z") {
    Camera camera(800, 600);
    CHECK_VEC3(camera.getPosition(), glm::vec3(0, 0, 0));
    CHECK_VEC3(camera.getFront(), glm::vec3(0, 0, 1));
    CHECK_VEC3(camera.getUp(), glm::vec3(0, 1, 0));
    CHECK_VEC3(camera.getRight(), glm::vec3(-1, 0, 0));
    CHECK(camera.getFov() == 45.0f);
    CHECK(camera.getNear() == 0.1f);
    CHECK(camera.getFar() == 1000.0f);
    CHECK(camera.getModel() == glm::mat4(1.0f));
}

TEST_CASE("view matrix maps world points into camera space") {
    Camera camera(800, 600);
    camera.SetPosition(1, 2, 3);
    const glm::mat4 view = camera.getView();
    // Looking down +Z: right is -X, up is +Y, forward is -Z in camera space.
    CHECK_VEC3(glm::vec3(view * glm::vec4(1, 2, 3, 1)), glm::vec3(0, 0, 0));
    CHECK_VEC3(glm::vec3(view * glm::vec4(0, 2, 3, 1)), glm::vec3(1, 0, 0));
    CHECK_VEC3(glm::vec3(view * glm::vec4(1, 3, 3, 1)), glm::vec3(0, 1, 0));
    CHECK_VEC3(glm::vec3(view * glm::vec4(1, 2, 8, 1)), glm::vec3(0, 0, -5));
}

TEST_CASE("projection matrix matches the analytic perspective matrix") {
    Camera camera(800, 600);
    const glm::mat4 p = camera.getProjection();
    const float f = 1.0f / std::tan(glm::radians(45.0f) / 2.0f);
    const float n = 0.1f, fa = 1000.0f, aspect = 800.0f / 600.0f;
    CHECK(p[0][0] == doctest::Approx(f / aspect));
    CHECK(p[1][1] == doctest::Approx(f));
    CHECK(p[2][2] == doctest::Approx(-(fa + n) / (fa - n)));
    CHECK(p[3][2] == doctest::Approx(-2.0f * fa * n / (fa - n)));
    CHECK(p[2][3] == -1.0f);
    CHECK(p[3][3] == 0.0f);
    CHECK(toNdc(p, {0, 0, -n}).z == doctest::Approx(-1.0f));
    CHECK(toNdc(p, {0, 0, -fa}).z == doctest::Approx(1.0f));
}

TEST_CASE("SetScrSize changes the projection aspect ratio") {
    Camera camera(800, 600);
    camera.SetScrSize(500, 500);
    const glm::mat4 p = camera.getProjection();
    CHECK(p[0][0] == doctest::Approx(p[1][1]));
}

TEST_CASE("getOrthographic maps the given box to the NDC cube") {
    Camera camera(800, 600);
    const glm::mat4 o = camera.getOrthographic(-2, 6, -1, 3, 1, 11);
    CHECK_VEC3(toNdc(o, {-2, -1, -1}), glm::vec3(-1, -1, -1));
    CHECK_VEC3(toNdc(o, {6, 3, -11}), glm::vec3(1, 1, 1));
}

TEST_CASE("lookAtTarget points the camera at the target with an orthonormal basis") {
    Camera camera(800, 600);
    camera.SetPosition(10, 5, -3);
    const glm::vec3 target(-4, 9, 12);
    camera.lookAtTarget(target);

    const glm::vec3 front = camera.getFront();
    CHECK_VEC3(front, glm::normalize(target - camera.getPosition()));
    CHECK_VEC3(camera.getRight(), glm::normalize(glm::cross(front, glm::vec3(0, 1, 0))));
    CHECK_VEC3(camera.getUp(), glm::cross(camera.getRight(), front));

    const glm::vec3 ndc = toNdc(camera.getProjection() * camera.getView(), target);
    CHECK(std::abs(ndc.x) < 1e-4f);
    CHECK(std::abs(ndc.y) < 1e-4f);
}

TEST_CASE("update derives the basis from yaw and pitch") {
    Camera camera(800, 600);
    camera.yaw = 90.0f;
    camera.update();
    CHECK_VEC3(camera.getFront(), glm::vec3(0, 0, 1));
    camera.yaw = 0.0f;
    camera.pitch = 30.0f;
    camera.update();
    CHECK_VEC3(camera.getFront(), glm::vec3(std::sqrt(3.0f) / 2.0f, 0.5f, 0.0f));
}

TEST_CASE("keyboard moves along the camera axes at speed * dt") {
    Camera camera(800, 600);
    camera.OnKeyboard('w', 0.5f);
    CHECK_VEC3(camera.getPosition(), glm::vec3(0, 0, 5));
    camera.OnKeyboard('s', 0.5f);
    camera.OnKeyboard('d', 0.1f);
    CHECK_VEC3(camera.getPosition(), glm::vec3(-1, 0, 0));
    camera.OnKeyboard('a', 0.1f);
    camera.OnKeyboard(' ', 0.2f);
    CHECK_VEC3(camera.getPosition(), glm::vec3(0, 2, 0));
    camera.OnKeyboard('l', 0.2f);
    CHECK_VEC3(camera.getPosition(), glm::vec3(0, 0, 0));
}

TEST_CASE("mouse pitch and scroll fov are clamped") {
    Camera camera(800, 600);
    camera.OnMouse(400, -5000);
    CHECK(camera.getPitch() == 89.0f);
    camera.OnMouse(400, 5000);
    CHECK(camera.getPitch() == -89.0f);
    camera.OnScroll(500);
    CHECK(camera.getFov() == 1.0f);
    camera.OnScroll(-500);
    CHECK(camera.getFov() == 180.0f);
}

TEST_CASE("pose constructor derives right from front and up") {
    Camera camera(800, 600, glm::vec3(0), glm::vec3(1, 0, 0), glm::vec3(0, 1, 0));
    CHECK_VEC3(camera.getRight(), glm::vec3(0, 0, 1));
}

TEST_CASE("pose constructor with front +Z keeps the default right vector") {
    Camera camera(800, 600, glm::vec3(0), glm::vec3(0, 0, 1), glm::vec3(0, 1, 0));
    CHECK_VEC3(camera.getRight(), glm::vec3(-1, 0, 0));
}
