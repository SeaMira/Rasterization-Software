// Test-only definitions of the globals declared in utils/benchmark_resources.h.
// The real ones live next to the scene generators, which require chemfiles.
#include "utils/benchmark_resources.h"

SceneType currentScene = SceneType::GRID_SCENE;
std::string scene_file;
std::filesystem::path scene_path;
int gridWidth = 0;
int gridHeight = 0;
int gridDepth = 0;
int interleaveW = 0;
int interleaveH = 0;
int interleaveAngle = 0;
int interleaveZ = 0;
int interleaveY = 0;
float radFactor = 0.0f;
float separation = 0.0f;
float sphereRadius = 0.0f;
float cylinderRadius = 0.0f;
