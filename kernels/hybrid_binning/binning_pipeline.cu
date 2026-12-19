/**
 * @file binning_pipeline.cu
 * @brief Host side of the binning-by-sort stages: buffers, growth and launch order.
 */

#include <algorithm>
#include <cstdio>
#include <cub/cub.cuh>
#include <nvtx3/nvToolsExt.h>

#include "binning_pipeline.cuh"
#include "raster_kernels.cuh"

#define CUDA_LOG(call)                                                                  \
    do {                                                                                \
        const cudaError_t e = (call);                                                   \
        if (e != cudaSuccess) fprintf(stderr, "CUDA error %d: %s\n", e, cudaGetErrorString(e)); \
    } while (0)

namespace {

const char* typeName(const BinningResources* r)
{
    return r->type == PrimitiveType::Sphere ? "sphere" : "cylinder";
}

void freePairBuffers(BinningResources* r)
{
    cudaFree(r->d_pairs);
    cudaFree(r->d_pairsSorted);
    cudaFree(r->d_tempSort);
    cudaFree(r->d_tempRle);
    cudaFree(r->d_wgTileId);
    cudaFree(r->d_wgEntityStart);
    cudaFree(r->d_wgEntityCount);
    r->d_pairs = r->d_pairsSorted = nullptr;
    r->d_tempSort = r->d_tempRle = nullptr;
    r->d_wgTileId = r->d_wgEntityStart = r->d_wgEntityCount = nullptr;
    r->pairCapacity = 0;
}

bool allocatePairBuffers(BinningResources* r, unsigned int capacity)
{
    r->tempSortBytes = 0;
    CUDA_LOG(cub::DeviceRadixSort::SortKeys(nullptr, r->tempSortBytes,
        (unsigned long long*)nullptr, (unsigned long long*)nullptr, (int)capacity,
        32, 32 + (int)r->tileBits + 1));
    r->tempRleBytes = 0;
    getRleTempStorageBytesForPairs64(&r->tempRleBytes, (int)capacity);
    // A run of n pairs needs ceil(n / batch) <= n / batch + 1 work groups.
    r->maxWorkGroups = capacity / SHARED_BATCH_SIZE + (unsigned int)r->totalTiles + 1;

    const bool ok =
        cudaMalloc(&r->d_pairs, capacity * sizeof(unsigned long long)) == cudaSuccess &&
        cudaMalloc(&r->d_pairsSorted, capacity * sizeof(unsigned long long)) == cudaSuccess &&
        cudaMalloc(&r->d_tempSort, r->tempSortBytes) == cudaSuccess &&
        cudaMalloc(&r->d_tempRle, r->tempRleBytes) == cudaSuccess &&
        cudaMalloc(&r->d_wgTileId, r->maxWorkGroups * sizeof(unsigned int)) == cudaSuccess &&
        cudaMalloc(&r->d_wgEntityStart, r->maxWorkGroups * sizeof(unsigned int)) == cudaSuccess &&
        cudaMalloc(&r->d_wgEntityCount, r->maxWorkGroups * sizeof(unsigned int)) == cudaSuccess;

    if (!ok) {
        cudaGetLastError();
        freePairBuffers(r);
        return false;
    }
    r->pairCapacity = capacity;
    return true;
}

}  // namespace

void initBinningResources(BinningResources* r, PrimitiveType type, int primitiveCount,
                          int totalTiles, unsigned int pairCapacity)
{
    r->type = type;
    r->primitiveCount = primitiveCount;
    r->totalTiles = totalTiles;
    r->tileBits = 1;
    while (r->tileBits < 31 && (1u << r->tileBits) < (unsigned int)totalTiles) ++r->tileBits;

    CUDA_LOG(cudaMalloc(&r->d_smallIndices, std::max(primitiveCount, 1) * sizeof(unsigned int)));
    CUDA_LOG(cudaMalloc(&r->d_counters, sizeof(BinningCounters)));
    CUDA_LOG(cudaHostAlloc(&r->h_counters, sizeof(BinningCounters), cudaHostAllocDefault));
    *r->h_counters = BinningCounters{};

    CUDA_LOG(cudaMalloc(&r->d_runTileId, (totalTiles + 1) * sizeof(unsigned int)));
    CUDA_LOG(cudaMalloc(&r->d_runCount, (totalTiles + 1) * sizeof(unsigned int)));
    CUDA_LOG(cudaMalloc(&r->d_runStart, (totalTiles + 1) * sizeof(unsigned int)));
    CUDA_LOG(cudaMalloc(&r->d_numRuns, sizeof(unsigned int)));
    CUDA_LOG(cudaMalloc(&r->d_wgTotalCount, sizeof(unsigned int)));
    r->tempScanBytes = 0;
    CUDA_LOG(cub::DeviceScan::ExclusiveSum(nullptr, r->tempScanBytes,
        (unsigned int*)nullptr, (unsigned int*)nullptr, totalTiles + 1));
    CUDA_LOG(cudaMalloc(&r->d_tempScan, r->tempScanBytes));

    if (!allocatePairBuffers(r, pairCapacity))
        fprintf(stderr, "[binning] could not allocate the %s pair buffer (%u pairs)\n",
                typeName(r), pairCapacity);
}

void freeBinningResources(BinningResources* r)
{
    if (!r) return;
    freePairBuffers(r);
    cudaFree(r->d_smallIndices);
    cudaFree(r->d_counters);
    cudaFreeHost(r->h_counters);
    cudaFree(r->d_runTileId);
    cudaFree(r->d_runCount);
    cudaFree(r->d_runStart);
    cudaFree(r->d_numRuns);
    cudaFree(r->d_wgTotalCount);
    cudaFree(r->d_tempScan);
    *r = BinningResources{};
}

void launchClassify(BinningResources* r, const glm::vec4* d_spheres,
                    const Cylinder* d_cylinders, cudaStream_t stream)
{
    cudaMemsetAsync(r->d_counters, 0, sizeof(BinningCounters), stream);
    if (r->primitiveCount == 0) return;
    if (r->type == PrimitiveType::Sphere) {
        launchSphereFrustumBBoxClassify(d_spheres, r->d_smallIndices, r->d_counters,
            r->d_pairs, r->primitiveCount, r->pairCapacity, stream);
    } else {
        launchCylinderFrustumBBoxClassify(d_cylinders, d_spheres, r->d_smallIndices,
            r->d_counters, r->d_pairs, r->primitiveCount, r->pairCapacity, stream);
    }
}

void classifyPrimitives(BinningResources* r, const glm::vec4* d_spheres,
                        const Cylinder* d_cylinders, cudaStream_t stream)
{
    launchClassify(r, d_spheres, d_cylinders, stream);
    cudaMemcpyAsync(r->h_counters, r->d_counters, sizeof(BinningCounters),
                    cudaMemcpyDeviceToHost, stream);
}

bool growPairBufferIfNeeded(BinningResources* r)
{
    const unsigned int required = r->h_counters->pairs;
    if (required <= r->pairCapacity) return false;

    ++r->overflowCount;
    const unsigned int previous = r->pairCapacity;
    const unsigned long long wanted = (unsigned long long)required + required / 2;
    const unsigned int target = (unsigned int)std::min<unsigned long long>(wanted, MAX_PAIR_CAPACITY);

    if (!r->capacityExhausted && target > previous) {
        // The stream is idle at this point, so the old buffers can be released first.
        freePairBuffers(r);
        if (allocatePairBuffers(r, target)) {
            printf("[binning] %s pair buffer overflow #%u: need %u pairs, had %u, grown to %u\n",
                   typeName(r), r->overflowCount, required, previous, target);
            if (target >= required) return true;
        } else {
            allocatePairBuffers(r, previous);
        }
    }

    if (!r->capacityExhausted) {
        r->capacityExhausted = true;
        fprintf(stderr, "[binning] %s pair buffer limited to %u pairs, %u needed: "
                        "primitives are being dropped\n",
                typeName(r), r->pairCapacity, required);
    }
    return false;
}

void launchTiledStages(BinningResources* r, unsigned int numPairs, bool padded,
                       const glm::vec4* d_spheres, const Cylinder* d_cylinders,
                       unsigned long long* d_visibility, bool caps, cudaStream_t stream)
{
    const bool spheres = r->type == PrimitiveType::Sphere;

    nvtxRangePushA(spheres ? "Sphere: Sort+RLE" : "Cylinder: Sort+RLE");
    sortPairs64AndBuildTileOffsets(
        r->d_pairs, r->d_pairsSorted, numPairs, r->totalTiles, r->tileBits + (padded ? 1 : 0),
        nullptr, r->d_runTileId, r->d_runCount, r->d_runStart, r->d_numRuns,
        r->d_tempSort, r->tempSortBytes, r->d_tempRle, r->tempRleBytes,
        r->d_tempScan, r->tempScanBytes, stream);

    // The run count stays on the device: scanning up to its upper bound gives the
    // same offsets for the valid runs, and the expand kernel reads the real count.
    const unsigned int maxRuns = std::min(numPairs, (unsigned int)r->totalTiles + (padded ? 1u : 0u));
    CUDA_LOG(cub::DeviceScan::ExclusiveSum(r->d_tempScan, r->tempScanBytes,
        r->d_runCount, r->d_runStart, maxRuns, stream));
    nvtxRangePop();

    nvtxRangePushA(spheres ? "Sphere: Tiled Raster" : "Cylinder: Tiled Raster");
    cudaMemsetAsync(r->d_wgTotalCount, 0, sizeof(unsigned int), stream);
    launchExpandWorkGroups(r->d_runTileId, r->d_runCount, r->d_runStart, r->d_numRuns,
        maxRuns, r->d_wgTileId, r->d_wgEntityStart, r->d_wgEntityCount,
        r->d_wgTotalCount, stream);

    // Same for the work-group count: launch the upper bound, extra blocks exit.
    const unsigned int maxGroups = numPairs / SHARED_BATCH_SIZE + maxRuns;
    if (spheres) {
        launchTiledSphereRasterWG(d_spheres, r->d_pairsSorted, r->d_wgTileId,
            r->d_wgEntityStart, r->d_wgEntityCount, r->d_wgTotalCount, maxGroups,
            d_visibility, stream);
    } else {
        launchTiledCylinderRasterWG(d_cylinders, d_spheres, r->d_pairsSorted, r->d_wgTileId,
            r->d_wgEntityStart, r->d_wgEntityCount, r->d_wgTotalCount, maxGroups,
            d_visibility, caps, stream);
    }
    nvtxRangePop();
}

namespace {

void launchSmallRaster(BinningResources* r, unsigned int count, const glm::vec4* d_spheres,
                       const Cylinder* d_cylinders, unsigned long long* d_visibility, bool caps,
                       cudaStream_t stream)
{
    const bool spheres = r->type == PrimitiveType::Sphere;
    nvtxRangePushA(spheres ? "Sphere: Small Raster" : "Cylinder: Small Raster");
    if (spheres)
        launchSmallSphereRaster(d_spheres, r->d_smallIndices, r->d_counters, count, d_visibility, stream);
    else
        launchSmallCylinderRaster(d_cylinders, d_spheres, r->d_smallIndices, r->d_counters, count,
                                  d_visibility, caps, stream);
    nvtxRangePop();
}

}  // namespace

void launchSmallRasterIndirect(BinningResources* r, const glm::vec4* d_spheres, const Cylinder* d_cylinders,
                               unsigned long long* d_visibility, bool caps, cudaStream_t stream)
{
    launchSmallRaster(r, (unsigned int)r->primitiveCount, d_spheres, d_cylinders, d_visibility, caps, stream);
}

void rasterizePrimitives(BinningResources* r, const glm::vec4* d_spheres,
                         const Cylinder* d_cylinders, unsigned long long* d_visibility,
                         bool caps, cudaStream_t stream)
{
    if (r->primitiveCount == 0) return;
    const unsigned int smallCount = r->h_counters->smallEntities;
    const unsigned int numPairs = std::min(r->h_counters->pairs, r->pairCapacity);
    if (numPairs > 0) launchTiledStages(r, numPairs, false, d_spheres, d_cylinders, d_visibility, caps, stream);
    if (smallCount > 0) launchSmallRaster(r, smallCount, d_spheres, d_cylinders, d_visibility, caps, stream);
}
