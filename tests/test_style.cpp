#include <cmath>

#include "doctest/doctest.h"
#include "scene/style.h"

namespace {

using namespace scene;

// Water-like molecule: O (8) bonded to two H (1), plus a synthetic atom without element.
SceneData makeScene() {
    SceneData data;
    data.spheres = {{0, 0, 0, 0.3f}, {1, 0, 0, 0.24f}, {-1, 0, 0, 0.24f}, {5, 5, 5, 0.5f}};
    data.atomicNumbers = {8, 1, 1, 0};
    data.cylinders = {CylinderIndex(0, 1, 0.2f), CylinderIndex(0, 2, 0.1f)};
    data.checkpoints = {{glm::vec3(0, 0, -10), glm::vec3(0)}};
    return data;
}

} // namespace

TEST_CASE("the default style changes nothing and leaves colors empty") {
    const SceneData original = makeScene();
    const SceneData styled = applyStyle(original, Style{});
    CHECK(styled.spheres == original.spheres);
    CHECK(styled.cylinders.size() == original.cylinders.size());
    CHECK(styled.colors.empty());
    CHECK(styled.atomicNumbers == original.atomicNumbers);
    CHECK(styled.checkpoints == original.checkpoints);
}

TEST_CASE("applyStyle does not modify the original scene") {
    const SceneData original = makeScene();
    SceneData copy = original;
    applyStyle(copy, {ColorMode::Cpk, Representation::SpaceFilling});
    CHECK(copy.spheres == original.spheres);
    CHECK(copy.cylinders.size() == original.cylinders.size());
    CHECK(copy.colors.empty());
}

TEST_CASE("CPK colors follow the Jmol palette, packed 0xAABBGGRR") {
    CHECK(cpkColor(1) == 0xFFFFFFFFu);   // H white
    CHECK(cpkColor(6) == 0xFF909090u);   // C gray
    CHECK(cpkColor(7) == 0xFFF85030u);   // N 3050F8: R=0x30 is the lowest byte
    CHECK(cpkColor(8) == 0xFF0D0DFFu);   // O FF0D0D
    CHECK(cpkColor(26) == 0xFF3366E0u);  // Fe E06633
    CHECK(cpkColor(0) == 0xFF808080u);   // unknown: gray
    CHECK(cpkColor(200) == 0xFF808080u); // out of the table
}

TEST_CASE("every element of the table has an opaque color") {
    for (int z = 1; z <= 109; z++) CHECK((cpkColor(static_cast<uint8_t>(z)) >> 24) == 0xFFu);
}

TEST_CASE("cpk gives one color per sphere and unknown atoms are gray") {
    const SceneData styled = applyStyle(makeScene(), {ColorMode::Cpk, Representation::Default});
    REQUIRE(styled.colors.size() == 4);
    CHECK(styled.colors[0] == cpkColor(8));
    CHECK(styled.colors[1] == cpkColor(1));
    CHECK(styled.colors[3] == cpkColor(0));
}

TEST_CASE("cpk copes with a scene that has no atomic numbers") {
    SceneData original = makeScene();
    original.atomicNumbers.clear();
    const SceneData styled = applyStyle(original, {ColorMode::Cpk, Representation::Default});
    REQUIRE(styled.colors.size() == 4);
    for (uint32_t c : styled.colors) CHECK(c == cpkColor(0));
}

TEST_CASE("space filling uses van der Waals radii and drops the bonds") {
    const SceneData styled = applyStyle(makeScene(), {ColorMode::Uniform, Representation::SpaceFilling});
    CHECK(styled.cylinders.empty());
    CHECK(styled.spheres[0].w == doctest::Approx(vanDerWaalsRadius(8)));
    CHECK(styled.spheres[1].w == doctest::Approx(vanDerWaalsRadius(1)));
    CHECK(styled.spheres[3].w == doctest::Approx(vanDerWaalsRadius(0)));
    CHECK(styled.spheres[1].x == 1.0f);
}

TEST_CASE("ball and stick scales the radii and keeps sticks thinner than the balls") {
    const SceneData styled = applyStyle(makeScene(), {ColorMode::Uniform, Representation::BallAndStick});
    REQUIRE(styled.cylinders.size() == 2);
    CHECK(styled.spheres[0].w == doctest::Approx(BALL_AND_STICK_SCALE * vanDerWaalsRadius(8)));
    for (const CylinderIndex& bond : styled.cylinders) {
        const float smallest = std::fmin(styled.spheres[bond.sphereIndexA].w, styled.spheres[bond.sphereIndexB].w);
        CHECK(bond.radius <= 0.5f * smallest + 1e-6f);
    }
    // The thin bond (0.1) is already thinner than the limit and stays as it is.
    CHECK(styled.cylinders[1].radius == doctest::Approx(0.1f));
}

TEST_CASE("licorice makes every atom as wide as the thinnest bond") {
    const SceneData styled = applyStyle(makeScene(), {ColorMode::Uniform, Representation::Licorice});
    for (const glm::vec4& sphere : styled.spheres) CHECK(sphere.w == doctest::Approx(0.1f));
    for (const CylinderIndex& bond : styled.cylinders) CHECK(bond.radius == doctest::Approx(0.1f));
}

TEST_CASE("licorice without bonds leaves the radii alone") {
    SceneData original = makeScene();
    original.cylinders.clear();
    const SceneData styled = applyStyle(original, {ColorMode::Uniform, Representation::Licorice});
    CHECK(styled.spheres == original.spheres);
}

TEST_CASE("checkpoints always come from the original scene") {
    const SceneData original = makeScene();
    for (Representation r : {Representation::BallAndStick, Representation::SpaceFilling, Representation::Licorice})
        CHECK(applyStyle(original, {ColorMode::Cpk, r}).checkpoints == original.checkpoints);
}

TEST_CASE("style names parse and unknown names throw") {
    CHECK(parseColorMode("uniform") == ColorMode::Uniform);
    CHECK(parseColorMode("cpk") == ColorMode::Cpk);
    CHECK(parseRepresentation("default") == Representation::Default);
    CHECK(parseRepresentation("ball_and_stick") == Representation::BallAndStick);
    CHECK(parseRepresentation("space_filling") == Representation::SpaceFilling);
    CHECK(parseRepresentation("licorice") == Representation::Licorice);
    CHECK_THROWS(parseColorMode("rainbow"));
    CHECK_THROWS(parseRepresentation("cartoon"));
}

TEST_CASE("styleFrom reads the view settings") {
    ViewSettings view;
    view.colorMode = "cpk";
    view.representation = "licorice";
    const Style style = styleFrom(view);
    CHECK(style.colorMode == ColorMode::Cpk);
    CHECK(style.representation == Representation::Licorice);
    const Style defaults = styleFrom(ViewSettings{});
    CHECK(defaults.colorMode == ColorMode::Uniform);
    CHECK(defaults.representation == Representation::Default);
}
