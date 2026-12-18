#ifndef SCENE_INTERNAL_H
#define SCENE_INTERNAL_H

// Generators and camera paths behind scene::loadScene. Only the scene module
// includes this header.

#include "scene/scene_data.h"

namespace scene::detail
{

enum class Kind { Loaded, Grid, Package };

/** @throws std::runtime_error if settings.sceneType is not a known type. */
Kind parseKind(const std::string& sceneType);

/** Loads the molecule file, truncated to the requested counts. checkpoints stays empty. */
SceneData loadMolecule(const SceneSettings& settings, int sphereCount, int cylinderCount);

SceneData completeGrid(const SceneSettings& settings, int sphereCount, int cylinderCount);
SceneData completePackage(const SceneSettings& settings, int sphereCount, int cylinderCount);

std::vector<Checkpoint> gridCheckpoints(const SceneSettings& settings, const std::vector<glm::vec4>& spheres);
std::vector<Checkpoint> packageCheckpoints(const SceneSettings& settings, const std::vector<glm::vec4>& spheres);

/** Orbit path for loaded molecules; hasCylinders only matters when there are no spheres. */
std::vector<Checkpoint> moleculeCheckpoints(const std::vector<glm::vec4>& spheres, bool hasCylinders,
                                            int interleaveAngle, int interleaveZ, int interleaveY,
                                            float radFactor);

/** Picks the camera path matching settings.sceneType. */
std::vector<Checkpoint> checkpointsFor(const SceneSettings& settings,
                                       const std::vector<glm::vec4>& spheres, bool hasCylinders);

} // namespace scene::detail

#endif // SCENE_INTERNAL_H
