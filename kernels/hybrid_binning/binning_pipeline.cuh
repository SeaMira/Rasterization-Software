/**
 * @file binning_pipeline.cuh
 * @brief Binning-by-sort stages for one primitive type:
 * Classify -> Sort -> RLE -> work groups -> tiled + small raster into the visibility buffer.
 */

#ifndef HYBRID_BINNING_PIPELINE_CUH
#define HYBRID_BINNING_PIPELINE_CUH

#include <cstddef>
#include <cuda_runtime.h>
#include <glm/glm.hpp>

#include "hybrid_binning_types.h"
#include "geometry/cylinder/cylinder.h"

enum class PrimitiveType { Sphere, Cylinder };

/** Upper limit for the pair buffer, so an extreme view cannot exhaust device memory. */
constexpr unsigned int MAX_PAIR_CAPACITY = 1u << 26;

struct BinningResources {
    PrimitiveType type = PrimitiveType::Sphere;
    int primitiveCount = 0;
    int totalTiles = 0;
    unsigned int tileBits = 1;  ///< Bits needed by a tile id: the sort only looks at those

    unsigned int* d_smallIndices = nullptr;
    BinningCounters* d_counters = nullptr;
    BinningCounters* h_counters = nullptr;  ///< Pinned copy, valid after a stream sync

    // Sized by pairCapacity, reallocated on overflow
    unsigned int pairCapacity = 0;
    unsigned long long* d_pairs = nullptr;        ///< (tile_id << 32) | primitive index
    unsigned long long* d_pairsSorted = nullptr;
    void* d_tempSort = nullptr;
    size_t tempSortBytes = 0;
    void* d_tempRle = nullptr;
    size_t tempRleBytes = 0;
    unsigned int maxWorkGroups = 0;
    unsigned int* d_wgTileId = nullptr;
    unsigned int* d_wgEntityStart = nullptr;
    unsigned int* d_wgEntityCount = nullptr;

    // One entry per occupied tile (at most totalTiles, and one more for the padding)
    unsigned int* d_runTileId = nullptr;
    unsigned int* d_runCount = nullptr;
    unsigned int* d_runStart = nullptr;
    unsigned int* d_numRuns = nullptr;
    void* d_tempScan = nullptr;
    size_t tempScanBytes = 0;
    unsigned int* d_wgTotalCount = nullptr;

    unsigned int overflowCount = 0;  ///< Frames in which the pair buffer was too small
    bool capacityExhausted = false;  ///< Set once the buffer could not be grown enough
};

void initBinningResources(BinningResources* r, PrimitiveType type, int primitiveCount,
                          int totalTiles, unsigned int pairCapacity);
void freeBinningResources(BinningResources* r);

/** Resets the counters, classifies every primitive and queues the counter readback. */
void classifyPrimitives(BinningResources* r, const glm::vec4* d_spheres,
                        const Cylinder* d_cylinders, cudaStream_t stream);

/**
 * The two halves of a frame without host decisions, shared by the stream version and the graph
 * (binning_graph.cuh). launchClassify resets the counters and classifies. launchTiledStages
 * sorts and rasterizes the first @p numPairs pairs; with @p padded the tail of them belongs to
 * the tile 1 << tileBits, which does not exist.
 */
void launchClassify(BinningResources* r, const glm::vec4* d_spheres, const Cylinder* d_cylinders,
                    cudaStream_t stream);
void launchTiledStages(BinningResources* r, unsigned int numPairs, bool padded, const glm::vec4* d_spheres,
                       const Cylinder* d_cylinders, unsigned long long* d_visibility, bool caps,
                       cudaStream_t stream);
/** Small raster sized for every primitive: the kernel stops at the device count. */
void launchSmallRasterIndirect(BinningResources* r, const glm::vec4* d_spheres, const Cylinder* d_cylinders,
                               unsigned long long* d_visibility, bool caps, cudaStream_t stream);

/**
 * Checks the pair count read back by classifyPrimitives. Call after a stream sync.
 * @return true when the pair buffer was grown, so the frame must be classified again.
 */
bool growPairBufferIfNeeded(BinningResources* r);

/** Bins and rasterizes into the visibility buffer. Needs the counters on the host. */
void rasterizePrimitives(BinningResources* r, const glm::vec4* d_spheres,
                         const Cylinder* d_cylinders, unsigned long long* d_visibility,
                         bool caps, cudaStream_t stream);

#endif
