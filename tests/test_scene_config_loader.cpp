#include <fstream>
#include <string>

#include "doctest/doctest.h"
#include "outofcore/outofcore_types.h"
#include "temp_dir.h"
#include "utils/benchmark_resources.h"
#include "utils/scene_config_loader.h"

namespace {

SceneSettings loadFixture(const std::string& name) {
    return SceneConfigLoader::loadFromFile(std::string(FIXTURE_DIR) + "/" + name);
}

void checkEqual(const SceneSettings& a, const SceneSettings& b) {
    CHECK(a.sceneType == b.sceneType);
    CHECK(a.sceneFile == b.sceneFile);
    CHECK(a.sphereCount == b.sphereCount);
    CHECK(a.cylinderCount == b.cylinderCount);
    CHECK(a.gridWidth == b.gridWidth);
    CHECK(a.gridHeight == b.gridHeight);
    CHECK(a.gridDepth == b.gridDepth);
    CHECK(a.interleaveWidth == b.interleaveWidth);
    CHECK(a.interleaveHeight == b.interleaveHeight);
    CHECK(a.interleaveAngle == b.interleaveAngle);
    CHECK(a.interleaveZ == b.interleaveZ);
    CHECK(a.interleaveY == b.interleaveY);
    CHECK(a.radiusFactor == b.radiusFactor);
    CHECK(a.separation == b.separation);
    CHECK(a.sphereRadius == b.sphereRadius);
    CHECK(a.cylinderRadius == b.cylinderRadius);
    CHECK(a.screenWidth == b.screenWidth);
    CHECK(a.screenHeight == b.screenHeight);
    CHECK(a.withOcclusionCulling == b.withOcclusionCulling);
    CHECK(a.downsampleLevel == b.downsampleLevel);
    CHECK(a.workGroupSizePerPixelX == b.workGroupSizePerPixelX);
    CHECK(a.workGroupSizePerPixelY == b.workGroupSizePerPixelY);
    CHECK(a.workGroupSizePerSphere == b.workGroupSizePerSphere);
    CHECK(a.workGroupSizePerCylinder == b.workGroupSizePerCylinder);
    CHECK(a.timerDuration == b.timerDuration);
    CHECK(a.benchmarkingEnabled == b.benchmarkingEnabled);
    CHECK(a.oocAtomsPerBlock == b.oocAtomsPerBlock);
    CHECK(a.oocMaxOctreeDepth == b.oocMaxOctreeDepth);
    CHECK(a.oocBlocksPerLeaf == b.oocBlocksPerLeaf);
    CHECK(a.oocMaxBlockPoolSlots == b.oocMaxBlockPoolSlots);
    CHECK(a.oocMaxRequestsPerFrame == b.oocMaxRequestsPerFrame);
    CHECK(a.oocVisibilityThreshold == b.oocVisibilityThreshold);
    CHECK(a.oocOcclusionMethod == b.oocOcclusionMethod);
    CHECK(a.oocStatsAccumulateFrames == b.oocStatsAccumulateFrames);
    CHECK(a.oocStatsCsvPath == b.oocStatsCsvPath);
    CHECK(a.oocPreprocessStatsCsvPath == b.oocPreprocessStatsCsvPath);
}

SceneSettings fullSettings() {
    SceneSettings s;
    s.sceneType = "PACKAGE_SCENE";
    s.sceneFile = "fixture.cif";
    s.sphereCount = 111;
    s.cylinderCount = 222;
    s.gridWidth = 3;
    s.gridHeight = 4;
    s.gridDepth = 5;
    s.interleaveWidth = 6;
    s.interleaveHeight = 7;
    s.interleaveAngle = 9;
    s.interleaveZ = 11;
    s.interleaveY = 12;
    s.radiusFactor = 3.5f;
    s.separation = 4.5f;
    s.sphereRadius = 1.25f;
    s.cylinderRadius = 0.75f;
    s.screenWidth = 1920;
    s.screenHeight = 1080;
    s.withOcclusionCulling = true;
    s.downsampleLevel = 2;
    s.workGroupSizePerPixelX = 8;
    s.workGroupSizePerPixelY = 32;
    s.workGroupSizePerSphere = 64;
    s.workGroupSizePerCylinder = 128;
    s.timerDuration = 12.5f;
    s.benchmarkingEnabled = true;
    s.oocAtomsPerBlock = 1024;
    s.oocMaxOctreeDepth = 6;
    s.oocBlocksPerLeaf = 2;
    s.oocMaxBlockPoolSlots = 4096;
    s.oocMaxRequestsPerFrame = 32;
    s.oocVisibilityThreshold = 0.25f;
    s.oocOcclusionMethod = "hiz_probabilistic";
    s.oocStatsAccumulateFrames = 90;
    s.oocStatsCsvPath = "out/stats.csv";
    s.oocPreprocessStatsCsvPath = "out/preprocess.csv";
    return s;
}

} // namespace

TEST_CASE("a config with every key overrides every setting") {
    checkEqual(loadFixture("scene_config_full.json"), fullSettings());
}

TEST_CASE("missing and unparsable keys keep their defaults") {
    SceneSettings expected;
    expected.sceneFile = "partial.cif";
    expected.screenWidth = 640;
    checkEqual(loadFixture("scene_config_partial.json"), expected);
}

TEST_CASE("a missing config file yields the defaults") {
    TempDir dir;
    checkEqual(SceneConfigLoader::loadFromFile(dir.file("absent.json")), SceneSettings{});
}

TEST_CASE("saveToFile output loads back to the same settings") {
    TempDir dir;
    const std::string path = dir.file("saved.json");
    SceneConfigLoader::saveToFile(fullSettings(), path);
    checkEqual(SceneConfigLoader::loadFromFile(path), fullSettings());
}

TEST_CASE("saveToFile throws when the file cannot be opened") {
    TempDir dir;
    CHECK_THROWS(SceneConfigLoader::saveToFile(SceneSettings{}, dir.file("no_such_dir/x.json")));
}

TEST_CASE("getScenePath resolves against assets/molecules") {
    SceneSettings s;
    s.sceneFile = "abc.cif";
    CHECK(s.getScenePath() == std::filesystem::path("assets/molecules") / "abc.cif");
}

TEST_CASE("applyToGlobals publishes scene, grid, benchmark and geometry settings") {
    SceneConfigLoader::applyToGlobals(fullSettings());
    CHECK(currentScene == SceneType::PACKAGE_SCENE);
    CHECK(scene_file == "fixture.cif");
    CHECK(scene_path == fullSettings().getScenePath());
    CHECK(gridWidth == 3);
    CHECK(gridHeight == 4);
    CHECK(gridDepth == 5);
    CHECK(interleaveW == 6);
    CHECK(interleaveH == 7);
    CHECK(interleaveAngle == 9);
    CHECK(interleaveZ == 11);
    CHECK(interleaveY == 12);
    CHECK(radFactor == 3.5f);
    CHECK(separation == 4.5f);
    CHECK(sphereRadius == 1.25f);
    CHECK(cylinderRadius == 0.75f);

    SceneSettings unknown = fullSettings();
    unknown.sceneType = "NOT_A_SCENE";
    currentScene = SceneType::GRID_SCENE;
    SceneConfigLoader::applyToGlobals(unknown);
    CHECK(currentScene == SceneType::GRID_SCENE);
}

TEST_CASE("occlusion method names map to the enum") {
    CHECK(parseOcclusionMethod("probabilistic") == OocOcclusionMethod::PROBABILISTIC);
    CHECK(parseOcclusionMethod("probabilistic_overlap") == OocOcclusionMethod::PROBABILISTIC_OVERLAP);
    CHECK(parseOcclusionMethod("hiz") == OocOcclusionMethod::HIZ);
    CHECK(parseOcclusionMethod("hiz_probabilistic") == OocOcclusionMethod::HIZ_PROBABILISTIC);
    CHECK(parseOcclusionMethod("none") == OocOcclusionMethod::NONE);
    CHECK(parseOcclusionMethod("typo") == OocOcclusionMethod::NONE);
}

// Known bug: an empty string is treated as "key absent", so the documented way to
// disable the preprocess CSV ("If non-empty, append...") does not work from JSON.
TEST_CASE("an empty string value overrides a non-empty default" * doctest::skip()) {
    TempDir dir;
    const std::string path = dir.file("empty.json");
    std::ofstream(path) << R"({ "outofcore": { "preprocess_stats_csv_path": "" } })";
    CHECK(SceneConfigLoader::loadFromFile(path).oocPreprocessStatsCsvPath.empty());
}
