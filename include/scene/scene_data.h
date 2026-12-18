#ifndef SCENE_SCENE_DATA_H
#define SCENE_SCENE_DATA_H

#include <cstdint>
#include <utility>
#include <vector>

#include <glm/glm.hpp>

#include "geometry/cylinder/cylinder.h"
#include "utils/scene_config_loader.h"

/**
 * @brief Scene loading: everything a renderer needs, built from a SceneSettings value.
 *
 * No function here reads or writes global state.
 */
namespace scene
{

/** One step of the benchmark camera path: (camera position, look-at target). */
using Checkpoint = std::pair<glm::vec3, glm::vec3>;

struct SceneData
{
    std::vector<glm::vec4> spheres;        ///< Center (xyz) and radius (w).
    std::vector<CylinderIndex> cylinders;  ///< Bonds as indices into spheres.
    std::vector<uint8_t> atomicNumbers;    ///< One per sphere; 0 if synthetic or unknown.
    std::vector<uint32_t> colors;          ///< One per sphere, 0xAABBGGRR (bytes R,G,B,A); empty: uniform colors.
    std::vector<Checkpoint> checkpoints;   ///< Benchmark camera path for this scene.
};

/**
 * @brief Builds the scene described by the settings.
 *
 * settings.sceneType selects a loaded molecule, a grid or a package; settings.sphereCount
 * and settings.cylinderCount cap the result.
 *
 * @throws std::runtime_error for an unknown scene type, an invalid frame mode or an
 *         unreadable molecule file.
 */
SceneData loadScene(const SceneSettings& settings);

} // namespace scene

#endif // SCENE_SCENE_DATA_H
