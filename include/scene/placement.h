#ifndef SCENE_PLACEMENT_H
#define SCENE_PLACEMENT_H

#include <cstdint>

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

/**
 * @file placement.h
 * @brief Big scenes described as molecules and where each one goes.
 *
 * It only describes the scene: every placed atom is an atom of its own for the renderers.
 */
namespace scene
{

/** Atoms [first, first + count) of SceneData::spheres are one molecule. */
struct Molecule
{
    uint32_t first = 0;
    uint32_t count = 0;
    glm::vec3 center{0.0f};  ///< Of its bounding box
};

/** One copy of a molecule, turned around its center and moved so that the center is at @c position. */
struct Placement
{
    uint32_t molecule = 0;
    glm::vec3 position{0.0f};
    glm::quat rotation{1.0f, 0.0f, 0.0f, 0.0f};  ///< w, x, y, z; unit length

    /** @param matrix mat3_cast(rotation), so that it is computed once per placement. */
    glm::vec3 apply(const glm::mat3& matrix, const glm::vec3& atom, const Molecule& of) const
    {
        return matrix * (atom - of.center) + position;
    }
};

} // namespace scene

#endif // SCENE_PLACEMENT_H
