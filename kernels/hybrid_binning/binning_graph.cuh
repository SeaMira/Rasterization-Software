/**
 * @file binning_graph.cuh
 * @brief The whole binning frame, up to the visibility buffer, as one CUDA graph.
 *
 * The stream version has to bring the pair count to the host, because the sort takes its
 * item count there. Here the graph holds the binning stages once per size bucket (powers of
 * two) and a kernel picks the bucket with a conditional "switch" node, so the host neither
 * waits nor launches the stages one by one. The unused tail of a bucket is filled with
 * pairs of a tile that does not exist; they sort to the end and are skipped.
 */

#ifndef HYBRID_BINNING_GRAPH_CUH
#define HYBRID_BINNING_GRAPH_CUH

#include <cuda_runtime.h>
#include <glm/glm.hpp>

#include "binning_pipeline.cuh"
#include "common/graph_buckets.h"

/** What a graph was built for. It holds raw pointers: any change needs another graph. */
struct BinningGraphKey {
    const glm::vec4* spheres = nullptr;
    const Cylinder* cylinders = nullptr;
    unsigned long long* visibility = nullptr;
    int width = 0;
    int height = 0;
    bool caps = false;
    /** Types to draw, null when off, and the pair capacity they had. */
    BinningResources* types[2] = {nullptr, nullptr};
    unsigned int capacities[2] = {0, 0};

    bool operator==(const BinningGraphKey& o) const
    {
        return spheres == o.spheres && cylinders == o.cylinders && visibility == o.visibility &&
               width == o.width && height == o.height && caps == o.caps &&
               types[0] == o.types[0] && types[1] == o.types[1] &&
               capacities[0] == o.capacities[0] && capacities[1] == o.capacities[1];
    }
};

/**
 * Builds and instantiates the graph: clear -> per type, in parallel branches:
 * classify -> { small raster ; select bucket -> switch { pad, sort, RLE, expand, tiled raster } }.
 * The constants (uploadHybridConstants) must be queued on the launch stream before it.
 * @return null on failure, after printing the reason.
 */
cudaGraphExec_t buildBinningGraph(const BinningGraphKey& key);

#endif
