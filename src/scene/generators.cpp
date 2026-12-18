#include <algorithm>
#include <cmath>

#include "scene_internal.h"

// Synthetic scenes. The package layout ignores the geometry settings (fixed spacing and
// radii); that is intentional here, existing benchmarks depend on it.

namespace scene::detail
{

std::vector<glm::vec4> gridSpheres(const SceneSettings& settings, int sphereCount)
{
    std::vector<glm::vec4> spheres;
    for (int i = 0; i < sphereCount; i++)
    {
        const int column = i % settings.gridWidth;
        spheres.push_back({(float)column * settings.separation,
                           (float)(i / settings.gridWidth) * settings.separation,
                           (float)column * settings.separation,
                           settings.sphereRadius});
    }
    return spheres;
}

std::vector<CylinderIndex> gridCylinders(const SceneSettings& settings, int cylinderCount)
{
    std::vector<CylinderIndex> cylinders;
    for (int i = 0; i < cylinderCount; i++)
    {
        // Connect sphere i to sphere i+1
        cylinders.push_back(CylinderIndex(i, i + 1, settings.cylinderRadius));
    }
    return cylinders;
}

SceneData completeGrid(const SceneSettings& settings, int sphereCount, int cylinderCount)
{
    SceneData data;
    data.spheres.reserve(sphereCount);
    data.cylinders.reserve(cylinderCount);

    const int entities = std::max(sphereCount, cylinderCount);
    const int side = std::sqrt(entities) + 1;

    for (int i = 0; i < sphereCount; i++)
    {
        data.spheres.push_back({(float)(i % side) * settings.separation,
                                (float)(i / side) * settings.separation,
                                1.0f,
                                settings.sphereRadius});
    }
    for (int i = 0; i < cylinderCount; i++)
    {
        // Connect sphere i to sphere i+1 (clamped to valid range)
        uint32_t idxA = i % sphereCount;
        uint32_t idxB = (i + 1) % sphereCount;
        data.cylinders.push_back(CylinderIndex(idxA, idxB, settings.cylinderRadius));
    }
    data.atomicNumbers.assign(data.spheres.size(), 0);
    return data;
}

SceneData completePackage(const SceneSettings& settings, int sphereCount, int cylinderCount)
{
    const int width = settings.gridWidth;
    const int height = settings.gridHeight;
    const int depth = settings.gridDepth;

    SceneData data;
    data.spheres.reserve(sphereCount);
    data.cylinders.reserve(cylinderCount);
    int spheresAdded = 0;
    int cylindersAdded = 0;
    for (int i = 0; i < width; i++)
    {
        for (int j = 0; j < height; j++)
        {
            for (int k = 0; k < depth; k++)
            {
                if (spheresAdded < sphereCount)
                {
                    data.spheres.push_back({(float)i * 2.0f, (float)j * 2.0f, (float)k * 2.0f, 1.0f});
                    spheresAdded++;
                }

                if (cylindersAdded < cylinderCount)
                {
                    const int current = i * height * depth + j * depth + k;
                    const int next = (k + 1 < depth) ? (current + 1) : current;
                    data.cylinders.push_back(CylinderIndex(current, next, .5f));
                    cylindersAdded++;
                }
            }
        }
    }
    data.atomicNumbers.assign(data.spheres.size(), 0);
    return data;
}

std::vector<glm::vec4> packageSpheres(const SceneSettings& settings, int sphereCount)
{
    return completePackage(settings, sphereCount, 0).spheres;
}

std::vector<CylinderIndex> packageCylinders(const SceneSettings& settings, int cylinderCount)
{
    return completePackage(settings, 0, cylinderCount).cylinders;
}

} // namespace scene::detail
