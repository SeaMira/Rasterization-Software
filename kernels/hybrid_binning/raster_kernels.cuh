/**
 * @file raster_kernels.cuh
 * @brief Launch wrappers of the hybrid binning kernels.
 *
 * Raster passes only write depth and primitive id into the visibility buffer; the
 * resolve pass turns that buffer into colors.
 */

#ifndef HYBRID_BINNING_RASTER_KERNELS_CUH
#define HYBRID_BINNING_RASTER_KERNELS_CUH

#include <cstddef>
#include <cuda_runtime.h>
#include <glm/glm.hpp>

#include "hybrid_binning_types.h"
#include "geometry/cylinder/cylinder.h"

// frustum_bbox_classify.cu
extern "C" void uploadHybridConstants(const HybridConstants& constants, cudaStream_t stream);
extern "C" void launchSphereFrustumBBoxClassify(
    const glm::vec4* d_spheres, unsigned int* d_smallIndices, BinningCounters* d_counters,
    unsigned long long* d_pairs, int sphereCount, unsigned int maxPairs, cudaStream_t stream);
extern "C" void launchCylinderFrustumBBoxClassify(
    const Cylinder* d_cylinders, const glm::vec4* d_spheres, unsigned int* d_smallIndices,
    BinningCounters* d_counters, unsigned long long* d_pairs, int cylinderCount,
    unsigned int maxPairs, cudaStream_t stream);

// screen_clear.cu
extern "C" void launchVisibilityClear(
    unsigned long long* d_visibility, unsigned int screenWidth, unsigned int screenHeight,
    cudaStream_t stream);

// small_entity_raster.cu. count only sizes the launch; the kernels read the real one.
extern "C" void launchSmallSphereRaster(
    const glm::vec4* d_spheres, const unsigned int* d_smallIndices, const BinningCounters* d_counters,
    unsigned int count, unsigned long long* d_visibility, cudaStream_t stream);
extern "C" void launchSmallCylinderRaster(
    const Cylinder* d_cylinders, const glm::vec4* d_spheres, const unsigned int* d_smallIndices,
    const BinningCounters* d_counters, unsigned int count, unsigned long long* d_visibility, bool caps, cudaStream_t stream);

// sort_and_rle.cu
extern "C" void sortPairs64AndBuildTileOffsets(
    unsigned long long* d_pairs_in, unsigned long long* d_pairs_out, unsigned int num_pairs,
    unsigned int total_tiles, unsigned int tile_bits, unsigned int* d_tile_offsets, unsigned int* d_unique_out,
    unsigned int* d_counts_out, unsigned int* d_run_offsets, unsigned int* d_num_runs,
    void* d_temp_sort64, size_t temp_sort64_bytes, void* d_temp_rle, size_t temp_rle_bytes,
    void* d_temp_scan, size_t temp_scan_bytes, cudaStream_t stream);
extern "C" void getRleTempStorageBytesForPairs64(size_t* out_bytes, int maxPairs);

// tiled_raster_binning.cu
extern "C" void launchExpandWorkGroups(
    const unsigned int* d_runTileId, const unsigned int* d_runCount,
    const unsigned int* d_runStart, const unsigned int* d_numRuns, unsigned int maxRuns,
    unsigned int* d_wgTileId, unsigned int* d_wgEntityStart, unsigned int* d_wgEntityCount,
    unsigned int* d_wgTotalCount, cudaStream_t stream);
extern "C" void launchTiledSphereRasterWG(
    const glm::vec4* d_spheres, const unsigned long long* d_pairsSorted,
    const unsigned int* d_wgTileId, const unsigned int* d_wgEntityStart,
    const unsigned int* d_wgEntityCount, const unsigned int* d_wgTotalCount,
    unsigned int maxWorkGroups, unsigned long long* d_visibility, cudaStream_t stream);
extern "C" void launchTiledCylinderRasterWG(
    const Cylinder* d_cylinders, const glm::vec4* d_spheres,
    const unsigned long long* d_pairsSorted, const unsigned int* d_wgTileId,
    const unsigned int* d_wgEntityStart, const unsigned int* d_wgEntityCount,
    const unsigned int* d_wgTotalCount, unsigned int maxWorkGroups,
    unsigned long long* d_visibility, bool caps, cudaStream_t stream);

// resolve.cu
struct ResolveParams {
    const unsigned long long* visibility;
    const glm::vec4* spheres;
    const Cylinder* cylinders;
    const unsigned int* colors;      ///< One 0xAABBGGRR per sphere; null for the uniform colors
    unsigned int width, height;
    unsigned int sphereCount;        ///< Offsets cylinder ids in the entity target
    float farDepth;                  ///< View depth written where nothing was drawn
    int caps;                        ///< Cylinders were rasterized with caps
    cudaSurfaceObject_t color;       ///< RGBA8
    cudaSurfaceObject_t viewDepth;   ///< R32F; 0 skips the write
    cudaSurfaceObject_t entityId;    ///< R32UI; 0 skips the write
};
extern "C" void launchResolve(const ResolveParams& params, cudaStream_t stream);

#endif
