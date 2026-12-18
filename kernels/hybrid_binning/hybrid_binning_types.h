/**
 * @file hybrid_binning_types.h
 * @brief Shared types for hybrid binning-by-sort pipeline (no linked lists).
 * Uses CUB DeviceRadixSort + DeviceRunLengthEncode for tile binning.
 */

#ifndef HYBRID_BINNING_TYPES_H
#define HYBRID_BINNING_TYPES_H

#include <cstdio>
#include <cuda_runtime.h>
#include <glm/glm.hpp>

#include "common/raycast.cuh"

#define SMALL_ENTITY_THRESHOLD 256
#define TILE_SIZE 16
/** Average entities per tile for pair buffer sizing: buffer size = AVG_ENTITIES_PER_TILE * totalTiles */
#define AVG_ENTITIES_PER_TILE 500
#define TILE_SIZE_SHIFT 4
#define CULL_BLOCK_SIZE 256
#define SMALL_RASTER_BLOCK_SIZE 256
#define TILE_BLOCK_SIZE_X 16
#define TILE_BLOCK_SIZE_Y 16
#define SHARED_BATCH_SIZE 64

struct SphereBillboard {
    glm::vec4 positionRadius;
    glm::vec2 screenMin;
    glm::vec2 screenMax;
    float centerDepth;
    unsigned int originalIndex;
    unsigned int tileMinX;
    unsigned int tileMinY;
    unsigned int tileMaxX;
    unsigned int tileMaxY;
};

struct CylinderBillboard {
    glm::vec4 pa_r;
    glm::vec4 pb_r;
    glm::vec2 screenMin;
    glm::vec2 screenMax;
    float centerDepth;
    unsigned int originalIndex;
    unsigned int tileMinX;
    unsigned int tileMinY;
    unsigned int tileMaxX;
    unsigned int tileMaxY;
};

struct _BBox3D
{
    glm::vec3 mMin;
    glm::vec3 mMax;
};

struct HybridConstants {
    glm::mat4 view;
    glm::mat4 proj;
    glm::vec4 frustumPlanes[6];
    int screenWidth;
    int screenHeight;
    int sphereCount;
    int cylinderCount;
    int tilesX;
    int tilesY;
    int totalTiles;
    int smallEntityThreshold;
    int benchmark;
    /** Cylinders are closed with discs: bounds must cover them and the raster tests them. */
    int cylinderCaps;
    /** Primary-ray generator used by the raster and resolve passes. */
    rc::RayCamera camera;
};

/** Per primitive type counters written by the classify pass. */
struct BinningCounters {
    unsigned int smallEntities;  ///< Primitives sent to the small-entity raster
    unsigned int tiledEntities;  ///< Primitives sent to the tiled raster (one count each, not per tile)
    unsigned int pairs;          ///< (tile, primitive) pairs requested, may exceed the buffer
    unsigned int frustumPassed;  ///< Primitives that passed frustum culling
};

/** Error check after kernel launches, enabled in debug builds or with HB_CHECK_KERNELS. */
#if !defined(NDEBUG) || defined(HB_CHECK_KERNELS)
#define HB_CHECK_LAUNCH(name)                                                          \
    do {                                                                               \
        const cudaError_t hbError = cudaGetLastError();                                \
        if (hbError != cudaSuccess)                                                    \
            fprintf(stderr, "CUDA launch error (%s): %s\n", name,                      \
                    cudaGetErrorString(hbError));                                      \
    } while (0)
#else
#define HB_CHECK_LAUNCH(name) ((void)0)
#endif

#endif
