#ifndef SCENE_STYLE_H
#define SCENE_STYLE_H

#include <cstdint>
#include <string>

#include "scene/scene_data.h"

/**
 * @brief How a loaded scene is drawn: pure functions SceneData -> SceneData.
 *
 * The viewer keeps the loaded scene and derives the one it hands to the renderer, so a
 * style change never reloads the molecule.
 */
namespace scene
{

enum class ColorMode
{
    Uniform,  ///< scene.colors stays empty: every pipeline draws its own colors.
    Cpk,      ///< One color per sphere from its atomic number (Jmol palette).
};

enum class Representation
{
    Default,       ///< Radii as loaded.
    BallAndStick,  ///< Spheres at a fraction of the van der Waals radius, thinner sticks.
    SpaceFilling,  ///< Van der Waals radii, no bonds.
    Licorice,      ///< Atoms as wide as their bonds.
};

struct Style
{
    ColorMode colorMode = ColorMode::Uniform;
    Representation representation = Representation::Default;
};

/** @throws std::runtime_error for names isKnownColorMode / isKnownRepresentation reject. */
ColorMode parseColorMode(const std::string& name);
Representation parseRepresentation(const std::string& name);

/** @brief Style named by the (already validated) settings. */
Style styleFrom(const ViewSettings& view);

/** Sphere radius of ball_and_stick, as a fraction of the van der Waals radius. */
constexpr float BALL_AND_STICK_SCALE = 0.3f;

/** @brief Jmol color of an element, packed 0xAABBGGRR; gray for 0 and unknown elements. */
uint32_t cpkColor(uint8_t atomicNumber);

/** @brief Van der Waals radius in the units of the molecule files (angstrom); 1.2 for unknown elements. */
float vanDerWaalsRadius(uint8_t atomicNumber);

/**
 * @brief The scene as it is drawn with the given style.
 *
 * Positions, atomic numbers and checkpoints are those of @p original; only radii, bonds
 * and colors change. Checkpoints always describe the original scene so the benchmark path
 * does not depend on the representation.
 */
SceneData applyStyle(const SceneData& original, const Style& style);

} // namespace scene

#endif // SCENE_STYLE_H
