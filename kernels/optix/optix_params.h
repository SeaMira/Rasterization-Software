/**
 * @file optix_params.h
 * @brief Launch parameters shared by the OptiX programs and the host.
 */

#ifndef OPTIX_PARAMS_H
#define OPTIX_PARAMS_H

#include <optix.h>
#include <glm/glm.hpp>

#include "common/raycast.cuh"

namespace ox {

/** Instance masks, so that a primitive type is switched off without touching the structure. */
enum RayMask : unsigned int { MaskSpheres = 1u, MaskCylinders = 2u };

struct LaunchParams {
    rc::RayCamera camera;
    OptixTraversableHandle scene;
    const glm::vec4* spheres;
    const CylinderIndex* cylinders;
    unsigned long long* visibility;  ///< Same words as the rasterizers write
    unsigned int width;
    unsigned int mask;
    int caps;
};

}  // namespace ox

#endif
