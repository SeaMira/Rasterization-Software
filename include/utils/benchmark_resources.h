#ifndef BENCHMARKS_RESOURCES_H
#define BENCHMARKS_RESOURCES_H

#include <SDL3/SDL.h>
#include <vector>
#include <utility>
#include <filesystem>
#include <string>
#include <glm/glm.hpp>
#include <chrono>

#include "geometry/cylinder/cylinder.h"

/**
 * @enum SceneType
 * @brief Enumeration for the type of scene to load.
 * 
 * Enumeration that tells which kind of scene should be created and how spheres should be distributed.
 */
enum class SceneType 
{
    LOADED_SCENE,
    GRID_SCENE,
    PACKAGE_SCENE
};

#define BENCHMARKING 0

// Deprecated compatibility layer over scene/scene_data.h. New code should call
// scene::loadScene(settings).

struct SceneSettings;

/**
 * @brief Sets the settings the functions below work with, and the two shim variables.
 *
 * Called by SceneConfigLoader::applyToGlobals.
 *
 * @throws std::runtime_error if settings.sceneType is unknown.
 */
void setLegacySceneSettings(const SceneSettings& settings);

/**
 * @brief Scene type of the applied settings.
 * @deprecated Read-only shim for executables that name their output files after it.
 */
extern SceneType currentScene;

/**
 * @brief Scene file name of the applied settings.
 * @deprecated Read-only shim for executables that name their output files after it.
 */
extern std::string scene_file;

/**
 * @brief Gets the vector of spheres depending on the applied settings.
 * 
 * Gets the vector of spheres depending on the applied settings. The applied scene type is used to know which kind of scene to create and 
 * the spheres amount to save.
 * 
 * @param sphere_count reference to the amount of spheres
 */
std::vector<glm::vec4> getScene(int sphere_count);

/**
 * @brief Gets the vector of cylinders depending on the applied settings.
 * 
 * Gets the vector of cylinders depending on the applied settings. The applied scene type is used to know which kind of scene to create and 
 * the cylinders amount to save.
 * 
 * @param cylinder_count reference to the amount of cylinders
 */
std::vector<CylinderIndex> getCylinderScene(int cylinder_count);

/**
 * @brief Fills the vectors of spheres and cyinders depending on the applied settings.
 * 
 * Fills the vector of spheres and cylinders depending on the applied settings. The applied scene type is used to know which kind of scene to create and 
 * the spheres/cylinders amount to save.
 * 
 * @param spheres reference to the amount of spheres
 * @param sphere_count reference to the amount of spheres
 * @param cylinders reference to the amount of cylinders
 * @param cylinder_count reference to the amount of cylinders
 */
void getCompleteScene(std::vector<glm::vec4>& spheres, int sphere_count, std::vector<CylinderIndex>& cylinders, int cylinder_count);

/**
 * @brief Gets the strategic checkpoints and camera targets for a benchmarck on an specific scene.
 * 
 * Given the applied settings, this function returns the strategic checkpoints and camera targets for a benchmarck on an specific scene depending also on the distribution of the
 * spheres in the vector.
 * 
 * @param sphere_count a reference to the value that represents the amount of spheres on the scene.
 * @param spheres reference to the vector with the spheres positions.
 * @param cylinders reference to the vector with the cylinders positions.
 * 
 * @return vector of pairs with the checkpoints and camera targets.
 */
std::vector<std::pair<glm::vec3, glm::vec3>> getCheckpoints(int& sphere_count, std::vector<glm::vec4>& spheres, std::vector<CylinderIndex>& cylinders);

/**
 * @brief Gets the strategic checkpoints and camera targets for a benchmarck on an specific scene.
 * 
 * Given the applied settings, this function returns the strategic checkpoints and camera targets for a benchmarck on an specific scene depending also on the distribution of the
 * spheres in the vector.
 * 
 * @param sphere_count a reference to the value that represents the amount of spheres on the scene.
 * @param spheres reference to the vector with the spheres positions.
 * 
 * @return vector of pairs with the checkpoints and camera targets.
 */
std::vector<std::pair<glm::vec3, glm::vec3>> getCheckpoints(int& sphere_count, std::vector<glm::vec4>& spheres);

/**
 * @brief Takes a screenshot of the current renderer.
 * 
 * Takes a screenshot of the current renderer and saves it to a file with the name given.
 * 
 * @param renderer the SDL renderer to take the screenshot from.
 * @param sshot_name the name of the file to save the screenshot.
 */
void takeScreenshot(SDL_Renderer* renderer, std::string& sshot_name);

#endif // BENCHMARKS_RESOURCES_H