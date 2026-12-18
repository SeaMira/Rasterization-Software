#include <algorithm>
#include <stdexcept>

#include "molecule_loader/basic_loader.h"
#include "scene_internal.h"

namespace scene
{

namespace detail
{

Kind parseKind(const std::string& sceneType)
{
    if (sceneType == "LOADED_SCENE") return Kind::Loaded;
    if (sceneType == "GRID_SCENE") return Kind::Grid;
    if (sceneType == "PACKAGE_SCENE") return Kind::Package;
    // Keep in step with isKnownSceneType in utils/scene_config_loader.h.
    throw std::runtime_error("Unknown scene.type '" + sceneType +
                             "' (expected LOADED_SCENE, GRID_SCENE or PACKAGE_SCENE)");
}

SceneData loadMolecule(const SceneSettings& settings, int sphereCount, int cylinderCount)
{
    ChemFilesLoader loader(settings.getScenePath(), parseFrameMode(settings.frameMode));

    const auto& positions = loader.getSphereInfo();
    const auto& elements = loader.getAtomicNumbers();
    const size_t atoms = std::min(positions.size(), static_cast<size_t>(sphereCount));

    SceneData data;
    data.spheres.assign(positions.begin(), positions.begin() + atoms);
    data.atomicNumbers.assign(elements.begin(), elements.begin() + atoms);

    const auto& bonds = loader.getBondsInfo();
    for (int i = 0; i < std::min(loader.getBondsAmount(), cylinderCount); i++)
    {
        data.cylinders.push_back(CylinderIndex(bonds[i].first, bonds[i].second, settings.cylinderRadius));
    }
    return data;
}

} // namespace detail

SceneData loadScene(const SceneSettings& settings)
{
    using detail::Kind;

    SceneData data;
    switch (detail::parseKind(settings.sceneType))
    {
    case Kind::Loaded:
        data = detail::loadMolecule(settings, settings.sphereCount, settings.cylinderCount);
        break;
    case Kind::Grid:
        data = detail::completeGrid(settings, settings.sphereCount, settings.cylinderCount);
        break;
    case Kind::Package:
        data = detail::completePackage(settings, settings.sphereCount, settings.cylinderCount);
        break;
    }
    data.checkpoints = detail::checkpointsFor(settings, data.spheres, !data.cylinders.empty());
    return data;
}

} // namespace scene
