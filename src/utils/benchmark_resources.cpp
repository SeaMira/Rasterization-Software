// Deprecated wrappers over the scene module, kept until the executables call
// scene::loadScene directly.

#include <iostream>

#include "../scene/scene_internal.h"
#include "utils/benchmark_resources.h"

namespace
{

/** What applies before setLegacySceneSettings is called. */
SceneSettings initialSettings()
{
    SceneSettings settings;
    settings.sceneType = "GRID_SCENE";
    settings.sceneFile = "8wql.cif";
    return settings;
}

// The only mutable state left: the old API takes no settings argument.
SceneSettings g_legacySettings = initialSettings();

} // namespace

SceneType currentScene = SceneType::GRID_SCENE;
std::string scene_file = "8wql.cif";

void setLegacySceneSettings(const SceneSettings& settings)
{
    switch (scene::detail::parseKind(settings.sceneType))
    {
    case scene::detail::Kind::Loaded:  currentScene = SceneType::LOADED_SCENE;  break;
    case scene::detail::Kind::Grid:    currentScene = SceneType::GRID_SCENE;    break;
    case scene::detail::Kind::Package: currentScene = SceneType::PACKAGE_SCENE; break;
    }
    scene_file = settings.sceneFile;
    g_legacySettings = settings;
}

void SceneConfigLoader::applyToGlobals(const SceneSettings& settings)
{
    setLegacySceneSettings(settings);
    std::cout << "Global variables updated from configuration." << std::endl;
}

std::vector<glm::vec4> getScene(int sphere_count)
{
    using namespace scene::detail;
    switch (parseKind(g_legacySettings.sceneType))
    {
    case Kind::Loaded:
        return loadMolecule(g_legacySettings, sphere_count, 0).spheres;
    case Kind::Package:
        return packageSpheres(g_legacySettings, sphere_count);
    case Kind::Grid:
    default:
        return gridSpheres(g_legacySettings, sphere_count);
    }
}

std::vector<CylinderIndex> getCylinderScene(int cylinder_count)
{
    using namespace scene::detail;
    switch (parseKind(g_legacySettings.sceneType))
    {
    case Kind::Loaded:
        return loadMolecule(g_legacySettings, 0, cylinder_count).cylinders;
    case Kind::Package:
        return packageCylinders(g_legacySettings, cylinder_count);
    case Kind::Grid:
    default:
        return gridCylinders(g_legacySettings, cylinder_count);
    }
}

void getCompleteScene(std::vector<glm::vec4>& spheres, int sphere_count, std::vector<CylinderIndex>& cylinders, int cylinder_count)
{
    SceneSettings settings = g_legacySettings;
    settings.sphereCount = sphere_count;
    settings.cylinderCount = cylinder_count;

    using namespace scene::detail;
    scene::SceneData data;
    switch (parseKind(settings.sceneType))
    {
    case Kind::Loaded:
        data = loadMolecule(settings, sphere_count, cylinder_count);
        break;
    case Kind::Package:
        data = completePackage(settings, sphere_count, cylinder_count);
        break;
    case Kind::Grid:
    default:
        data = completeGrid(settings, sphere_count, cylinder_count);
        break;
    }
    spheres = std::move(data.spheres);
    cylinders = std::move(data.cylinders);
}

std::vector<std::pair<glm::vec3, glm::vec3>> getCheckpoints(int& sphere_count, std::vector<glm::vec4>& spheres, std::vector<CylinderIndex>& cylinders)
{
    return scene::detail::checkpointsFor(g_legacySettings, spheres, !cylinders.empty());
}

std::vector<std::pair<glm::vec3, glm::vec3>> getCheckpoints(int& sphere_count, std::vector<glm::vec4>& spheres)
{
    return scene::detail::checkpointsFor(g_legacySettings, spheres, false);
}

void takeScreenshot(SDL_Renderer* renderer, std::string& sshot_name)
{
    SDL_Surface* sshot = SDL_RenderReadPixels(renderer, nullptr);
    bool sshot_saved = SDL_SaveBMP(sshot, sshot_name.c_str());
    if (sshot_saved) std::cout << "Screenshot " << sshot_name << " saved." << std::endl;
    else std::cout << "Screenshot couldnt be saved." << std::endl;
    SDL_DestroySurface(sshot);
}
