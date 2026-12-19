/**
 * @file resolve.cuh
 * @brief Deferred shading of the ray tracing pipeline: the shading code of the rasterizers
 *        (rc::resolvePixel) over the visibility buffer, told which primitives were hit natively.
 */

#ifndef OPTIX_RESOLVE_CUH
#define OPTIX_RESOLVE_CUH

#include <cuda_runtime.h>
#include <glm/glm.hpp>

#include "common/raycast.cuh"

struct RayResolveParams {
    rc::RayCamera camera;
    const unsigned long long* visibility;
    const glm::vec4* spheres;
    const CylinderIndex* cylinders;
    const unsigned int* colors;      ///< One 0xAABBGGRR per sphere; null for the uniform colors
    unsigned int width, height;
    unsigned int sphereCount;        ///< Offsets cylinder ids in the entity target
    float farDepth;                  ///< View depth written where nothing was drawn
    int caps;                        ///< Cylinders were intersected with end caps
    rc::NativeHits native;           ///< Primitives that OptiX intersected itself
    cudaSurfaceObject_t color;       ///< RGBA8
    cudaSurfaceObject_t viewDepth;   ///< R32F; 0 skips the write
    cudaSurfaceObject_t entityId;    ///< R32UI; 0 skips the write
};
extern "C" void launchRayResolve(const RayResolveParams& params, cudaStream_t stream);

#endif
