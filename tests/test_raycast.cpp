// kernels/common/raycast.cuh compiled as plain host code: the same functions the CUDA
// rasterizers call on the device. Rays are unit length; the camera looks down -z.
#include <algorithm>
#include <cmath>
#include <glm/glm.hpp>

#include "doctest/doctest.h"
#include "glm_approx.h"
#include "common/raycast.cuh"
#include "outofcore/ooc_raster_constants.h"

namespace {

const glm::vec3 kForward(0, 0, -1);

// Same construction as the renderer: identity view, 90 degree vertical fov.
rc::RayCamera makeCamera(int width, int height, const glm::vec3& position = glm::vec3(0.0f))
{
    rc::RayCamera cam;
    cam.position = position;
    cam.front = kForward;
    cam.up = glm::vec3(0, 1, 0);
    cam.right = glm::vec3(1, 0, 0);
    const float fovTan = 1.0f;
    const float halfFovTan = fovTan * (float)width / (float)height;
    const glm::vec3 c00 = glm::normalize(glm::vec3(-halfFovTan, -fovTan, -1.0f));
    const glm::vec3 c10 = glm::normalize(glm::vec3(halfFovTan, -fovTan, -1.0f));
    const glm::vec3 c01 = glm::normalize(glm::vec3(-halfFovTan, fovTan, -1.0f));
    cam.rayStart = c00;
    cam.dx = (c10 - c00) / (float)width;
    cam.dy = (c01 - c00) / (float)height;
    cam.pxScale = 2.0f * fovTan / (float)height;
    return cam;
}

}  // namespace

TEST_CASE("sphere: head-on hit at the near surface")
{
    const rc::Hit hit = rc::intersectSphere({0, 0, 5}, kForward, {0, 0, 0}, 1.0f);
    CHECK(hit.valid);
    CHECK(hit.t == doctest::Approx(4.0f));
    CHECK_VEC3(glm::normalize(hit.normal), glm::vec3(0, 0, 1));
}

TEST_CASE("sphere: a miss and a sphere behind the origin are invalid")
{
    CHECK_FALSE(rc::intersectSphere({0, 2, 5}, kForward, {0, 0, 0}, 1.0f).valid);
    CHECK_FALSE(rc::intersectSphere({0, 0, 5}, kForward, {0, 0, 10}, 1.0f).valid);
}

TEST_CASE("sphere: the edge is right far from the camera")
{
    // An atom at 20000: rays that pass just inside and just outside of its edge. The squared distance
    // is 4e8, where a float steps by 32, more than the squared radius.
    const glm::vec3 center(3000, -4000, -19365);
    const float radius = 1.7f;
    const glm::vec3 toCenter = glm::normalize(center);
    const glm::vec3 side = glm::normalize(glm::cross(toCenter, glm::vec3(0, 1, 0)));
    const glm::vec3 other = glm::cross(side, toCenter);
    for (int i = 0; i < 64; i++) {
        const float angle = 0.0981748f * static_cast<float>(i);
        const glm::vec3 out = std::cos(angle) * side + std::sin(angle) * other;
        const rc::Hit in = rc::intersectSphere(glm::vec3(0), glm::normalize(center + 0.99f * radius * out), center, radius);
        CHECK(in.valid);
        CHECK(glm::length(in.normal) == doctest::Approx(radius).epsilon(0.005));
        CHECK_FALSE(rc::intersectSphere(glm::vec3(0), glm::normalize(center + 1.01f * radius * out), center, radius).valid);
    }
}

TEST_CASE("cylinder side: hit from the side, normal points away from the axis")
{
    // Axis along +y from -1 to 1, radius 0.5.
    const rc::Hit hit = rc::intersectCylinder({0, 0, 5}, kForward, {0, -1, 0}, {0, 1, 0}, 0.5f);
    CHECK(hit.valid);
    CHECK(hit.t == doctest::Approx(4.5f));
    CHECK_VEC3(glm::normalize(hit.normal), glm::vec3(0, 0, 1));
}

TEST_CASE("cylinder side: a ray above the end of the tube misses")
{
    CHECK_FALSE(rc::intersectCylinder({0, 1.5f, 5}, kForward, {0, -1, 0}, {0, 1, 0}, 0.5f).valid);
}

TEST_CASE("cylinder: open tube seen end-on has no hit, caps close it")
{
    // Axis along -z from z = 0 (A) to z = -3 (B), seen from +z: the near cap is A.
    const glm::vec3 pa(0, 0, 0), pb(0, 0, -3);
    const glm::vec3 ro(0.2f, 0.1f, 5.0f);
    CHECK_FALSE(rc::intersectCylinder(ro, kForward, pa, pb, 0.5f).valid);

    const rc::Hit capped = rc::intersectCylinderCapped(ro, kForward, pa, pb, 0.5f);
    CHECK(capped.valid);
    CHECK(capped.t == doctest::Approx(5.0f));
    CHECK_VEC3(glm::normalize(capped.normal), glm::vec3(0, 0, 1));

    // The far cap faces away from this ray and is never reported.
    const rc::Hit back = rc::intersectCylinderCapped({0, 0, -8}, glm::vec3(0, 0, 1), pa, pb, 0.5f);
    CHECK(back.valid);
    CHECK(back.t == doctest::Approx(5.0f));
    CHECK_VEC3(glm::normalize(back.normal), glm::vec3(0, 0, -1));
}

TEST_CASE("cylinder caps: the disc has the cylinder's radius")
{
    const glm::vec3 pa(0, 0, 0), pb(0, 0, -3);
    CHECK(rc::intersectCylinderCapped({0.49f, 0, 5}, kForward, pa, pb, 0.5f).valid);
    CHECK_FALSE(rc::intersectCylinderCapped({0.51f, 0, 5}, kForward, pa, pb, 0.5f).valid);
}

TEST_CASE("cylinder caps: an oblique ray takes the nearest of tube and cap")
{
    // Axis along +x from 0 to 4, radius 1. A ray coming down -x and slightly -y enters
    // through the cap at x = 4 (B end) and must not report the tube behind it.
    const glm::vec3 pa(0, 0, 0), pb(4, 0, 0);
    const glm::vec3 rd = glm::normalize(glm::vec3(-1.0f, -0.1f, 0.0f));
    const glm::vec3 ro = glm::vec3(10, 0.3f, 0) ;
    const rc::Hit hit = rc::intersectCylinderCapped(ro, rd, pa, pb, 1.0f);
    CHECK(hit.valid);
    CHECK_VEC3(glm::normalize(hit.normal), glm::vec3(1, 0, 0));
    const glm::vec3 point = ro + hit.t * rd;
    CHECK(point.x == doctest::Approx(4.0f));
    // The side of the tube would be hit farther away.
    CHECK(hit.t < glm::length(glm::vec3(10, 0.3f, 0) - glm::vec3(0, 0, 0)));
}

TEST_CASE("cylinder: capped and open agree where the tube is hit first")
{
    const glm::vec3 pa(0, -1, 0), pb(0, 1, 0);
    const rc::Hit open = rc::intersectCylinder({0, 0.3f, 5}, kForward, pa, pb, 0.5f);
    const rc::Hit capped = rc::intersectCylinderCapped({0, 0.3f, 5}, kForward, pa, pb, 0.5f);
    REQUIRE(open.valid);
    CHECK(capped.valid);
    CHECK(capped.t == doctest::Approx(open.t));
}

TEST_CASE("depth: nearer hits encode smaller and win the atomic min")
{
    float previous = 0.0f;
    unsigned long long previousWord = 0;
    for (float t = 0.25f; t < 4096.0f; t *= 1.37f) {
        CHECK(rc::encodeDepth(t) > rc::encodeDepth(previous));
        CHECK(rc::decodeDepth(rc::encodeDepth(t)) == t);
        const unsigned long long word = rc::packVisibility(t, rc::makePrimitiveId(false, false, 7));
        CHECK(word > previousWord);
        previous = t;
        previousWord = word;
    }
}

TEST_CASE("depth: the visibility word breaks ties by primitive id")
{
    const unsigned long long a = rc::packVisibility(2.0f, rc::makePrimitiveId(false, false, 3));
    const unsigned long long b = rc::packVisibility(2.0f, rc::makePrimitiveId(false, false, 9));
    CHECK(std::min(a, b) == a);
    CHECK(rc::visibilityDepth(a) == 2.0f);
    CHECK(rc::primitiveIndex(rc::visibilityPrimitive(b)) == 9u);
}

TEST_CASE("depth: view depth is the distance along the camera axis, not along the ray")
{
    const rc::RayCamera cam = makeCamera(64, 64);
    const glm::vec3 rd = rc::primaryRay(cam, 26, 26);  // off the axis, still inside the sphere
    const rc::Hit hit = rc::intersectSphere(cam.position, rd, {0, 0, -50}, 20.0f);
    REQUIRE(hit.valid);
    const float depth = rc::viewDepth(cam, rd, hit.t);
    CHECK(depth < hit.t);
    CHECK(depth == doctest::Approx(-(cam.position + hit.t * rd).z));
}

TEST_CASE("depth: along a row the sphere depth is monotonic away from the center")
{
    const rc::RayCamera cam = makeCamera(64, 64);
    float previous = 0.0f;
    for (int px = 32; px < 40; ++px) {
        const glm::vec3 rd = rc::primaryRay(cam, px, 32);
        const rc::Hit hit = rc::intersectSphere(cam.position, rd, {0, 0, -10}, 3.0f);
        REQUIRE(hit.valid);
        const float depth = rc::viewDepth(cam, rd, hit.t);
        CHECK(depth > previous);
        previous = depth;
    }
}

TEST_CASE("resolve: empty pixels are the background, colors are optional")
{
    const rc::RayCamera cam = makeCamera(64, 64);
    CHECK_VEC3(rc::resolvePixel(cam, rc::kEmptyVisibility, 0, 0, nullptr, nullptr), rc::backgroundColor());
}

TEST_CASE("resolve: a sphere takes its own color, the default look without colors")
{
    const rc::RayCamera cam = makeCamera(64, 64);
    const glm::vec4 spheres[] = {{0, 0, -5, 1.0f}};
    const unsigned int colors[] = {0xFF0000FFu};  // opaque red: bytes R,G,B,A
    const unsigned long long word = rc::packVisibility(4.0f, rc::makePrimitiveId(false, false, 0));

    const glm::vec3 plain = rc::resolvePixel(cam, word, 32, 32, spheres, nullptr);
    const glm::vec3 colored = rc::resolvePixel(cam, word, 32, 32, spheres, nullptr, colors);
    const float lambert = plain.x / rc::atomColor().x;
    CHECK(lambert > 0.8f);
    CHECK_VEC3(plain, rc::atomColor() * lambert);
    CHECK_VEC3(colored, glm::vec3(lambert, 0, 0));
}

TEST_CASE("resolve: each half of a bond takes the color of its nearer sphere")
{
    const rc::RayCamera cam = makeCamera(64, 64);
    const glm::vec4 spheres[] = {{-2, 0, -5, 0.4f}, {2, 0, -5, 0.4f}};
    const CylinderIndex bonds[] = {CylinderIndex(0, 1, 0.5f)};
    const unsigned int colors[] = {0xFF0000FFu /* red */, 0xFFFF0000u /* blue */};
    const unsigned long long word = rc::packVisibility(5.0f, rc::makePrimitiveId(true, false, 0));

    // Pixels at x = -1 and x = +1 world units on the bond (z = -5 plane).
    const glm::vec3 left = rc::resolvePixel(cam, word, 32 - 6, 32, spheres, bonds, colors);
    const glm::vec3 right = rc::resolvePixel(cam, word, 32 + 6, 32, spheres, bonds, colors);
    CHECK(left.x > 0.0f);
    CHECK(left.z == 0.0f);
    CHECK(right.z > 0.0f);
    CHECK(right.x == 0.0f);

    // Without colors both halves look the same.
    const glm::vec3 plainLeft = rc::resolvePixel(cam, word, 32 - 6, 32, spheres, bonds);
    const glm::vec3 plainRight = rc::resolvePixel(cam, word, 32 + 6, 32, spheres, bonds);
    CHECK(plainLeft.x / rc::bondColor().x == doctest::Approx(plainLeft.y / rc::bondColor().y));
    CHECK(plainRight.x / rc::bondColor().x == doctest::Approx(plainRight.z / rc::bondColor().z));
}

TEST_CASE("resolve: sub-pixel bonds blend both colors")
{
    const rc::RayCamera cam = makeCamera(64, 64);
    const glm::vec4 spheres[] = {{-2, 0, -5, 0.4f}, {2, 0, -5, 0.4f}};
    const CylinderIndex bonds[] = {CylinderIndex(0, 1, 0.5f)};
    const unsigned int colors[] = {0xFF0000FFu, 0xFFFF0000u};
    const unsigned long long word = rc::packVisibility(5.0f, rc::makePrimitiveId(true, true, 0));
    const glm::vec3 pixel = rc::resolvePixel(cam, word, 0, 0, spheres, bonds, colors);
    CHECK(pixel.x == doctest::Approx(pixel.z));
    CHECK(pixel.x > 0.0f);
}

TEST_CASE("resolve: an end-on bond shows its cap lit head-on only with caps")
{
    const rc::RayCamera cam = makeCamera(64, 64);
    // Bond along -z, seen from its A end.
    const glm::vec4 spheres[] = {{0, 0, -5, 0.4f}, {0, 0, -8, 0.4f}};
    const CylinderIndex bonds[] = {CylinderIndex(0, 1, 1.0f)};
    const unsigned long long word = rc::packVisibility(5.0f, rc::makePrimitiveId(true, false, 0));
    const glm::vec3 capped = rc::resolvePixel(cam, word, 32, 32, spheres, bonds, nullptr, true);
    CHECK(capped.x == doctest::Approx(rc::bondColor().x * rc::kDiffuse).epsilon(0.01));
    CHECK(capped.z == doctest::Approx(rc::bondColor().z * rc::kDiffuse).epsilon(0.01));
}

TEST_CASE("capsule: the round end is hit where the open tube is not")
{
    // Axis along +y from -1 to 1, radius 0.5. The ray passes 0.2 above the end of the tube.
    const glm::vec3 ro(0, 1.2f, 5);
    CHECK_FALSE(rc::intersectCylinder(ro, kForward, {0, -1, 0}, {0, 1, 0}, 0.5f).valid);
    const rc::Hit hit = rc::intersectCapsule(ro, kForward, {0, -1, 0}, {0, 1, 0}, 0.5f);
    REQUIRE(hit.valid);
    CHECK(hit.t == doctest::Approx(5.0f - std::sqrt(0.25f - 0.04f)));
    CHECK_VEC3(glm::normalize(hit.normal), glm::normalize(glm::vec3(0, 0.2f, std::sqrt(0.25f - 0.04f))));
}

TEST_CASE("capsule: along the tube it is the cylinder")
{
    const rc::Hit tube = rc::intersectCylinder({0.1f, 0.3f, 5}, kForward, {0, -1, 0}, {0, 1, 0}, 0.5f);
    const rc::Hit capsule = rc::intersectCapsule({0.1f, 0.3f, 5}, kForward, {0, -1, 0}, {0, 1, 0}, 0.5f);
    REQUIRE(capsule.valid);
    CHECK(capsule.t == doctest::Approx(tube.t));
    CHECK_VEC3(capsule.normal, tube.normal);
}

TEST_CASE("resolve: native cylinders are shaded as capsules with the true radius")
{
    const rc::RayCamera cam = makeCamera(64, 64);
    // A bond along x whose end at x = 2 is a free end: the pixel just beyond it sees the round part.
    const glm::vec4 spheres[] = {{-2, 0, -5, 0.1f}, {2, 0, -5, 0.1f}};
    const CylinderIndex bonds[] = {CylinderIndex(0, 1, 0.5f)};
    const unsigned long long word = rc::packVisibility(5.0f, rc::makePrimitiveId(true, false, 0));
    const int px = 32 + 14, py = 32 + 1;  // about x = 2.3, y = 0.2 in the z = -5 plane
    const glm::vec3 rd = rc::primaryRay(cam, px, py);
    const rc::Hit hit = rc::intersectCapsule(cam.position, rd, glm::vec3(spheres[0]), glm::vec3(spheres[1]), 0.5f);
    REQUIRE(hit.valid);
    const glm::vec3 native = rc::resolvePixel(cam, word, px, py, spheres, bonds, nullptr, false, {false, true});
    CHECK_VEC3(native, rc::shadeLambert(rc::bondColor(), hit.normal, rd));
}

TEST_CASE("exact box: almost no ray hits a sphere outside the pixels of its box")
{
    // Spheres of about a pixel are where rounding moves the border most. All near the axis, where the
    // border on screen is a circle of rad / (distance * pxScale) pixels. A hit beyond it is an error of the
    // ray and not a part of the sphere: the margin keeps nearly all, so that the picture does not change.
    for (const int height : {512, 1024, 2160}) {
        const rc::RayCamera cam = makeCamera(height, height);
        const float pad = oocExactBoxPad(cam.pxScale);
        const int middle = height / 2;
        int hits = 0;
        int lost = 0;
        for (int i = 0; i < 20000; i++) {
            const float distance = 50.0f + 0.37f * i;
            const float pixel = distance * cam.pxScale;
            const glm::vec2 offset((i % 97) / 97.0f, (i % 89) / 89.0f);
            const glm::vec3 center(offset * pixel, -distance);
            const float rad = rc::effectiveSphereRadius(cam, center, 0.1f);
            for (int py = middle - 4; py < middle + 5; py++)
                for (int px = middle - 4; px < middle + 5; px++) {
                    if (!rc::intersectSphere(cam.position, rc::primaryRay(cam, px, py), center, rad).valid) continue;
                    hits++;
                    const glm::vec2 away = glm::abs(glm::vec2(px - middle, py - middle) + 0.5f - offset);
                    if (std::max(away.x, away.y) - rad / pixel > pad + 0.5f) lost++;
                }
        }
        CHECK(hits > 20000);
        MESSAGE(height, " rows: ", lost, " of ", hits, " hits outside the box");
        CHECK(lost * 500 < hits);
        CHECK(pad < 1.0f);
    }
}
