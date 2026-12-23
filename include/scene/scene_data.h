#ifndef SCENE_SCENE_DATA_H
#define SCENE_SCENE_DATA_H

#include <cstdint>
#include <utility>
#include <vector>

#include <glm/glm.hpp>

#include "geometry/cylinder/cylinder.h"
#include "scene/placement.h"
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

    /**
     * Big scenes. If there are placements, the arrays above hold each molecule once and the scene is
     * the placed copies. Atom ids then count the atoms of every placement, in order.
     */
    std::vector<Molecule> molecules;
    std::vector<Placement> placements;
};

/**
 * @brief Builds the scene described by the settings.
 *
 * settings.sceneType selects a loaded molecule, a grid, a package or an assembly; settings.sphereCount
 * and settings.cylinderCount cap the first three. settings.copiesX/Y/Z place it as a lattice.
 *
 * @throws std::runtime_error for an unknown scene type, an invalid frame mode or an
 *         unreadable molecule file.
 */
SceneData loadScene(const SceneSettings& settings);

/** @brief Atoms of the scene, the placed copies included. */
uint64_t atomCount(const SceneData& data);

/** @brief The atom of data.spheres behind an id of a placed scene, and where that copy is. False if there is none. */
bool placedAtom(const SceneData& data, uint64_t id, uint32_t& atom, glm::vec3& position);

/**
 * @brief Writes every placed copy into the arrays, for the pipelines that know nothing of placements.
 * @throws std::runtime_error if that is more than 100 million atoms.
 */
void expandPlacements(SceneData& data);

} // namespace scene

#endif // SCENE_SCENE_DATA_H
