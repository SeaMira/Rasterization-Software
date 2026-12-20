#ifndef SCENE_INTERNAL_H
#define SCENE_INTERNAL_H

// Generators and camera paths behind scene::loadScene. Only the scene module
// includes this header.

#include "scene/scene_data.h"

namespace scene::detail
{

enum class Kind { Loaded, Grid, Package, Assembly };

/** @throws std::runtime_error if settings.sceneType is not a known type. */
Kind parseKind(const std::string& sceneType);

/** Loads the molecule file, truncated to the requested counts. checkpoints stays empty. */
SceneData loadMolecule(const SceneSettings& settings, int sphereCount, int cylinderCount);

/**
 * Reads molecules and placements from a text file, one per line ('#' starts a comment):
 *   molecule <file>                                  relative to the folder of the assembly
 *   place <molecule> <x> <y> <z> [<qw> <qx> <qy> <qz>]   molecules count from 0; center and rotation
 */
SceneData loadAssembly(const SceneSettings& settings);

/** Places the whole scene as a lattice of copies, with a gap of a tenth of its size. */
void placeLattice(SceneData& data, const glm::ivec3& copies);

SceneData completeGrid(const SceneSettings& settings, int sphereCount, int cylinderCount);
SceneData completePackage(const SceneSettings& settings, int sphereCount, int cylinderCount);

std::vector<Checkpoint> gridCheckpoints(const SceneSettings& settings, const std::vector<glm::vec4>& spheres);
std::vector<Checkpoint> packageCheckpoints(const SceneSettings& settings, const std::vector<glm::vec4>& spheres);

/** Orbit path for loaded molecules; hasCylinders only matters when there are no spheres. */
std::vector<Checkpoint> moleculeCheckpoints(const std::vector<glm::vec4>& spheres, bool hasCylinders,
                                            int interleaveAngle, int interleaveZ, int interleaveY,
                                            float radFactor);

/** Path of a placed scene: overview, approach, beside the middle molecule, turned to it, in front of it, inside it. */
std::vector<Checkpoint> placedCheckpoints(const SceneData& data);

/** Picks the camera path matching settings.sceneType. */
std::vector<Checkpoint> checkpointsFor(const SceneSettings& settings,
                                       const std::vector<glm::vec4>& spheres, bool hasCylinders);

} // namespace scene::detail

#endif // SCENE_INTERNAL_H
