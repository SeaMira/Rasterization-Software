/**
 * @file graph_buckets.cu
 * @brief The kernel behind cudagraph::addBucketSwitch (see graph_buckets.h).
 */

#include "graph_buckets.h"

namespace cudagraph
{

__global__ void selectBucketKernel(const unsigned int* d_count, unsigned int first, unsigned int capacity,
                                   unsigned int buckets, cudaGraphConditionalHandle handle)
{
    const unsigned int items = min(*d_count, capacity);
    unsigned int chosen = buckets;  // matches no body
    if (items > 0) {
        chosen = 0;
        while (bucketSize(first, chosen, capacity) < items) ++chosen;
    }
    cudaGraphSetConditional(handle, chosen);
}

void launchSelectBucket(const unsigned int* d_count, unsigned int first, unsigned int capacity,
                        unsigned int buckets, cudaGraphConditionalHandle handle, cudaStream_t stream)
{
    selectBucketKernel<<<1, 1, 0, stream>>>(d_count, first, capacity, buckets, handle);
}

} // namespace cudagraph
