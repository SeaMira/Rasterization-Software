#include <fstream>
#include <string>

#include "doctest/doctest.h"
#include "outofcore/outofcore_types.h"
#include "temp_dir.h"
#include "utils/scene_config_loader.h"

namespace {

SceneSettings loadFixture(const std::string& name) {
    return SceneConfigLoader::loadFromFile(std::string(FIXTURE_DIR) + "/" + name);
}

void checkEqual(const SceneSettings& a, const SceneSettings& b) {
    CHECK(a.sceneType == b.sceneType);
    CHECK(a.sceneFile == b.sceneFile);
    CHECK(a.frameMode == b.frameMode);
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
    CHECK(a.view.colorMode == b.view.colorMode);
    CHECK(a.view.representation == b.view.representation);
    CHECK(a.view.cylinderCaps == b.view.cylinderCaps);
    CHECK(a.view.ambientOcclusion == b.view.ambientOcclusion);
    CHECK(a.view.ambientOcclusionBlur == b.view.ambientOcclusionBlur);
    CHECK(a.view.outlines == b.view.outlines);
    CHECK(a.view.trajectoryFps == b.view.trajectoryFps);
    CHECK(a.oocAtomsPerBlock == b.oocAtomsPerBlock);
    CHECK(a.oocMaxOctreeDepth == b.oocMaxOctreeDepth);
    CHECK(a.oocBlocksPerLeaf == b.oocBlocksPerLeaf);
    CHECK(a.oocMaxBlockPoolSlots == b.oocMaxBlockPoolSlots);
    CHECK(a.oocMaxRequestsPerFrame == b.oocMaxRequestsPerFrame);
    CHECK(a.oocVisibilityThreshold == b.oocVisibilityThreshold);
    CHECK(a.oocOcclusionMethod == b.oocOcclusionMethod);
    CHECK(a.oocHierarchy == b.oocHierarchy);
    CHECK(a.oocPreload == b.oocPreload);
    CHECK(a.oocCompactPool == b.oocCompactPool);
    CHECK(a.oocProxies == b.oocProxies);
    CHECK(a.oocEllipsoidsPerBlock == b.oocEllipsoidsPerBlock);
    CHECK(a.oocLodArea == b.oocLodArea);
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
    s.frameMode = "3";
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
    s.view.colorMode = "cpk";
    s.view.representation = "ball_and_stick";
    s.view.cylinderCaps = true;
    s.view.ambientOcclusion = true;
    s.view.ambientOcclusionBlur = false;
    s.view.outlines = true;
    s.view.trajectoryFps = 24.5f;
    s.oocAtomsPerBlock = 1024;
    s.oocMaxOctreeDepth = 6;
    s.oocBlocksPerLeaf = 2;
    s.oocMaxBlockPoolSlots = 4096;
    s.oocMaxRequestsPerFrame = 32;
    s.oocVisibilityThreshold = 0.25f;
    s.oocOcclusionMethod = "hiz_probabilistic";
    s.oocHierarchy = "octree";
    s.oocPreload = true;
    s.oocCompactPool = true;
    s.oocProxies = "spheres";
    s.oocEllipsoidsPerBlock = 4;
    s.oocLodArea = 0.01f;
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

TEST_CASE("frame_mode defaults to merge_all and parses all accepted forms") {
    CHECK(SceneSettings{}.frameMode == "merge_all");
    CHECK(parseFrameMode("merge_all") == kMergeAllFrames);
    CHECK(parseFrameMode("first") == 0);
    CHECK(parseFrameMode("7") == 7);
    CHECK_THROWS(parseFrameMode(""));
    CHECK_THROWS(parseFrameMode("-1"));
    CHECK_THROWS(parseFrameMode("2x"));
    CHECK_THROWS(parseFrameMode("last"));
}

TEST_CASE("an unknown scene type or frame mode is an error, not a silent default") {
    TempDir dir;
    const std::string badType = dir.file("bad_type.json");
    std::ofstream(badType) << R"({ "scene": { "type": "GRDI_SCENE" } })";
    CHECK_THROWS_AS(SceneConfigLoader::loadFromFile(badType), std::runtime_error);

    const std::string badMode = dir.file("bad_mode.json");
    std::ofstream(badMode) << R"({ "scene": { "frame_mode": "bogus" } })";
    CHECK_THROWS_AS(SceneConfigLoader::loadFromFile(badMode), std::runtime_error);
}

TEST_CASE("the old config without frame_mode still loads") {
    SceneSettings s = loadFixture("scene_config_partial.json");
    CHECK(s.frameMode == "merge_all");
    CHECK(s.sceneType == "LOADED_SCENE");
}

TEST_CASE("occlusion method names map to the enum") {
    CHECK(parseOcclusionMethod("probabilistic") == OocOcclusionMethod::PROBABILISTIC);
    CHECK(parseOcclusionMethod("probabilistic_overlap") == OocOcclusionMethod::PROBABILISTIC_OVERLAP);
    CHECK(parseOcclusionMethod("hiz") == OocOcclusionMethod::HIZ);
    CHECK(parseOcclusionMethod("hiz_probabilistic") == OocOcclusionMethod::HIZ_PROBABILISTIC);
    CHECK(parseOcclusionMethod("none") == OocOcclusionMethod::NONE);
    CHECK(parseOcclusionMethod("typo") == OocOcclusionMethod::NONE);
}

// An empty string is a value, not an absent key: it is how the preprocess CSV is disabled.
TEST_CASE("an empty string value overrides a non-empty default") {
    TempDir dir;
    const std::string path = dir.file("empty.json");
    std::ofstream(path) << R"({ "outofcore": { "preprocess_stats_csv_path": "" } })";
    CHECK(SceneConfigLoader::loadFromFile(path).oocPreprocessStatsCsvPath.empty());
}

TEST_CASE("a config without a view section keeps today's picture") {
    const SceneSettings s = loadFixture("scene_config_partial.json");
    CHECK(s.view.colorMode == "uniform");
    CHECK(s.view.representation == "default");
    CHECK_FALSE(s.view.cylinderCaps);
    CHECK_FALSE(s.view.ambientOcclusion);
    CHECK(s.view.ambientOcclusionBlur);
    CHECK_FALSE(s.view.outlines);
    CHECK(s.view.trajectoryFps == 10.0f);
}

TEST_CASE("a partial view section overrides only the keys it names") {
    TempDir dir;
    const std::string path = dir.file("view.json");
    std::ofstream(path) << R"({ "view": { "color_mode": "cpk", "outlines": true } })";
    const SceneSettings s = SceneConfigLoader::loadFromFile(path);
    CHECK(s.view.colorMode == "cpk");
    CHECK(s.view.outlines);
    CHECK(s.view.representation == "default");
    CHECK_FALSE(s.view.ambientOcclusion);
}

TEST_CASE("an unknown view.color_mode or view.representation is an error") {
    TempDir dir;
    const std::string badColor = dir.file("bad_color.json");
    std::ofstream(badColor) << R"({ "view": { "color_mode": "rainbow" } })";
    CHECK_THROWS_AS(SceneConfigLoader::loadFromFile(badColor), std::runtime_error);

    const std::string badRepr = dir.file("bad_repr.json");
    std::ofstream(badRepr) << R"({ "view": { "representation": "cartoon" } })";
    CHECK_THROWS_AS(SceneConfigLoader::loadFromFile(badRepr), std::runtime_error);
}
