#include <algorithm>
#include <cfloat>
#include <cmath>

#include "scene_internal.h"

// Benchmark camera paths. The arithmetic is part of the measured workload: changing it
// invalidates earlier benchmark results.

namespace scene::detail
{

namespace {

/** Exterior-only benchmark path for synthetic sphere clouds (grid sheet or 3D package). */
std::vector<Checkpoint> exteriorCheckpoints(
    const SceneSettings& settings,
    const std::vector<glm::vec4>& spheres,
    bool package3D)
{
    const float radFactor = settings.radiusFactor;

    std::vector<Checkpoint> chkPoints;
    if (spheres.empty())
        return {{glm::vec3(0.0f), glm::vec3(0.0f)}};

    glm::vec3 com(0.0f);
    glm::vec3 minp(FLT_MAX);
    glm::vec3 maxp(-FLT_MAX);
    float maxR = 0.0f;
    for (const auto& s : spheres)
    {
        glm::vec3 c(s);
        float r = s.w;
        maxR = std::max(maxR, r);
        com += c;
        minp = glm::min(minp, c - glm::vec3(r));
        maxp = glm::max(maxp, c + glm::vec3(r));
    }
    com /= static_cast<float>(spheres.size());

    const int nAng = std::max(1, settings.interleaveAngle);
    const int nRad = std::max(1, settings.interleaveZ);
    const int nCorner = std::max(1, settings.interleaveWidth);
    const int sliceMax = std::max(0, settings.interleaveY);

    float x_dis_max = std::max(std::fabs(maxp.x - com.x), std::fabs(minp.x - com.x));
    float y_dis_max = std::max(std::fabs(maxp.y - com.y), std::fabs(minp.y - com.y));
    float z_dis_max = std::max(std::fabs(maxp.z - com.z), std::fabs(minp.z - com.z));

    auto orbit_radius = [&](float a, float b, float rf) -> float {
        float R = std::sqrt(a * a + b * b) * rf;
        if (R < 1e-4f)
            R = std::max(maxR * 4.0f, 1.0f);
        return R;
    };

    const float d_theta = 360.0f / static_cast<float>(nAng);

    // Orbit in XZ, multiple Y slices (works for flat grid and 3D)
    {
        float orbitRBase = orbit_radius(x_dis_max, z_dis_max, radFactor);
        float d_radius = orbitRBase / static_cast<float>(nRad);
        float y_min = minp.y;
        float y_max = maxp.y;
        float d_height = (sliceMax > 0 && y_max > y_min) ? (y_max - y_min) / static_cast<float>(sliceMax) : 0.0f;
        for (int j = 1; j <= nRad; ++j)
        {
            float d = static_cast<float>(j) * d_radius;
            for (int i = 0; i < nAng; ++i)
            {
                float ang = glm::radians(static_cast<float>(i) * d_theta);
                float c0 = std::cos(ang);
                float s0 = std::sin(ang);
                for (int k = 0; k <= sliceMax; ++k)
                {
                    float y = (sliceMax == 0 || y_max <= y_min) ? com.y : (y_min + static_cast<float>(k) * d_height);
                    chkPoints.emplace_back(
                        glm::vec3(com.x + d * c0, y, com.z + d * s0),
                        glm::vec3(com.x, y, com.z));
                }
            }
        }
    }

    if (package3D)
    {
        // Orbit in XY, multiple Z slices
        {
            float orbitRBase = orbit_radius(x_dis_max, y_dis_max, radFactor);
            float d_radius = orbitRBase / static_cast<float>(nRad);
            float z_min = minp.z;
            float z_max = maxp.z;
            float d_depth = (sliceMax > 0 && z_max > z_min) ? (z_max - z_min) / static_cast<float>(sliceMax) : 0.0f;
            for (int j = 1; j <= nRad; ++j)
            {
                float d = static_cast<float>(j) * d_radius;
                for (int i = 0; i < nAng; ++i)
                {
                    float ang = glm::radians(static_cast<float>(i) * d_theta);
                    float c0 = std::cos(ang);
                    float s0 = std::sin(ang);
                    for (int k = 0; k <= sliceMax; ++k)
                    {
                        float z = (sliceMax == 0 || z_max <= z_min) ? com.z : (z_min + static_cast<float>(k) * d_depth);
                        chkPoints.emplace_back(
                            glm::vec3(com.x + d * c0, com.y + d * s0, z),
                            glm::vec3(com.x, com.y, z));
                    }
                }
            }
        }
        // Orbit in YZ, multiple X slices
        {
            float orbitRBase = orbit_radius(y_dis_max, z_dis_max, radFactor);
            float d_radius = orbitRBase / static_cast<float>(nRad);
            float x_min = minp.x;
            float x_max = maxp.x;
            float d_width = (sliceMax > 0 && x_max > x_min) ? (x_max - x_min) / static_cast<float>(sliceMax) : 0.0f;
            for (int j = 1; j <= nRad; ++j)
            {
                float d = static_cast<float>(j) * d_radius;
                for (int i = 0; i < nAng; ++i)
                {
                    float ang = glm::radians(static_cast<float>(i) * d_theta);
                    float c0 = std::cos(ang);
                    float s0 = std::sin(ang);
                    for (int k = 0; k <= sliceMax; ++k)
                    {
                        float x = (sliceMax == 0 || x_max <= x_min) ? com.x : (x_min + static_cast<float>(k) * d_width);
                        chkPoints.emplace_back(
                            glm::vec3(x, com.y + d * c0, com.z + d * s0),
                            glm::vec3(x, com.y, com.z));
                    }
                }
            }
        }
    }

    glm::vec3 diag = maxp - minp;
    float diagonal = glm::length(diag);
    if (diagonal < 1e-6f)
        diagonal = std::max(maxR * 4.0f, 1.0f);

    const float clearance = std::max(maxR * 2.5f, 0.5f);
    const float farExtra = diagonal * std::max(radFactor, 1.0f);

    for (int ix = 0; ix < 2; ++ix)
    {
        for (int iy = 0; iy < 2; ++iy)
        {
            for (int iz = 0; iz < 2; ++iz)
            {
                glm::vec3 corner(
                    ix ? maxp.x : minp.x,
                    iy ? maxp.y : minp.y,
                    iz ? maxp.z : minp.z);
                glm::vec3 toCorner = corner - com;
                float len = glm::length(toCorner);
                if (len < 1e-5f)
                    continue;
                glm::vec3 u = toCorner / len;

                for (int s = 0; s < nCorner; ++s)
                {
                    float alpha = (nCorner == 1) ? 0.5f : static_cast<float>(s) / static_cast<float>(nCorner - 1);
                    float tNear = len + clearance;
                    float tFar = len + clearance + farExtra;
                    float t = tNear + alpha * (tFar - tNear);
                    chkPoints.emplace_back(com + u * t, com);
                }
            }
        }
    }

    return chkPoints;
}

} // namespace

std::vector<Checkpoint> gridCheckpoints(const SceneSettings& settings, const std::vector<glm::vec4>& spheres)
{
    return exteriorCheckpoints(settings, spheres, false);
}

std::vector<Checkpoint> packageCheckpoints(const SceneSettings& settings, const std::vector<glm::vec4>& spheres)
{
    return exteriorCheckpoints(settings, spheres, true);
}

std::vector<Checkpoint> moleculeCheckpoints(const std::vector<glm::vec4>& spheres, bool hasCylinders,
                                            int interleaveAngle, int interleaveZ, int interleaveY,
                                            float radFactor)
{
    float x_dis_max;
    float z_dis_max;
    glm::vec3 mass_center(0.0f);
    glm::vec3 min_point(FLT_MAX);
    glm::vec3 max_point(FLT_MIN);

    if (spheres.empty() && !hasCylinders) return {{mass_center, mass_center}};

    // Always compute from spheres (cylinder endpoints are sphere positions)
    for (const auto& sphere : spheres)
    {
        mass_center += glm::vec3(sphere);
        min_point = glm::min(min_point, glm::vec3(sphere));
        max_point = glm::max(max_point, glm::vec3(sphere));
    }
    if (!spheres.empty()) mass_center /= spheres.size();

    float d_theta = 360.0f/(float)interleaveAngle;
    x_dis_max = glm::max(abs(max_point.x - mass_center.x), abs(min_point.x - mass_center.x));
    z_dis_max = glm::max(abs(max_point.z - mass_center.z), abs(min_point.z - mass_center.z));
    float radius = sqrt(x_dis_max*x_dis_max + z_dis_max*z_dis_max) * radFactor;
    float d_radius = radius/(float) interleaveZ;
    float d_height = (max_point.y - min_point.y) / (float) interleaveY;

    std::vector<Checkpoint> chkPoints;
    
    for (int i = 1; i <= interleaveZ; i++)
    {
        float d = (float)i * d_radius;
        for (int j = 0; j < interleaveAngle; j++)
        {
            for (int k = 0; k <= interleaveY; k++)
            {
                chkPoints.push_back(
                    {
                        mass_center +
                        glm::vec3(d*cos(glm::radians((float)j*d_theta)), 
                        min_point.y + (float)k*d_height, 
                        d*sin(glm::radians((float)j*d_theta))), 
                        glm::vec3(mass_center.x, min_point.y + (float)k*d_height, mass_center.z)
                    }
                );
            }
        }
    }

    return chkPoints;
}

std::vector<Checkpoint> checkpointsFor(const SceneSettings& settings,
                                       const std::vector<glm::vec4>& spheres, bool hasCylinders)
{
    switch (parseKind(settings.sceneType))
    {
    case Kind::Loaded:
        return moleculeCheckpoints(spheres, hasCylinders, settings.interleaveAngle,
                                   settings.interleaveZ, settings.interleaveY, settings.radiusFactor);
    case Kind::Package:
        return packageCheckpoints(settings, spheres);
    case Kind::Grid:
    default:
        return gridCheckpoints(settings, spheres);
    }
}

} // namespace scene::detail
