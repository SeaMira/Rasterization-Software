/**
 * @file bounds.cuh
 * @brief Data the acceleration structures are built from (boxes, curve vertices), computed on the device.
 */

#ifndef OPTIX_BOUNDS_CUH
#define OPTIX_BOUNDS_CUH

#include <cuda_runtime.h>
#include <glm/glm.hpp>

#include "geometry/cylinder/cylinder.h"

/** Six floats per primitive, min then max: the layout of OptixAabb. */
extern "C" void launchSphereBounds(const glm::vec4* spheres, float* boxes, int count, cudaStream_t stream);
extern "C" void launchCylinderBounds(const CylinderIndex* cylinders, const glm::vec4* spheres, float* boxes,
                                     int count, cudaStream_t stream);

/**
 * Data of the round linear curves, one segment per cylinder: two vertices (x, y, z, radius)
 * each, and the index of the first vertex of every segment.
 */
extern "C" void launchCurveData(const CylinderIndex* cylinders, const glm::vec4* spheres, glm::vec4* vertices,
                                unsigned int* segments, int count, cudaStream_t stream);

#endif
