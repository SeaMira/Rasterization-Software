/**
 * @file streaming_scatter.cu
 * @brief Kernel to scatter batched block data from staging buffer to pool slots.
 */

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <glm/glm.hpp>

#include "outofcore/ooc_packed_atom.cuh"
#include "outofcore/outofcore_types.h"

static __constant__ int scatterAtomsPerBlock;

__global__ void scatterStagingToPoolKernel(
    const glm::vec4* __restrict__ d_staging,
    const uint32_t*  __restrict__ d_stagingIds,
    const uint8_t*   __restrict__ d_stagingColors,
    glm::vec4*       __restrict__ d_atomPool,
    uint32_t*        __restrict__ d_idPool,
    uint8_t*         __restrict__ d_colorPool,
    const unsigned int* __restrict__ d_slotOffsets,
    const int32_t*   __restrict__ d_slotIds,
    const unsigned int* __restrict__ d_atomCounts,
    unsigned int     numUploads)
{
    unsigned int uploadIdx = blockIdx.x;
    if (uploadIdx >= numUploads) return;

    int32_t slot      = d_slotIds[uploadIdx];
    unsigned int cnt  = d_atomCounts[uploadIdx];
    unsigned int soff = d_slotOffsets[uploadIdx];

    const glm::vec4* src = d_staging + soff;
    const uint32_t*  srcIds = d_stagingIds + soff;
    const size_t     base = static_cast<size_t>(slot) * scatterAtomsPerBlock;
    glm::vec4* dst       = d_atomPool + base;
    uint32_t*  dstIds    = d_idPool + base;
    const uint8_t* srcColors = d_stagingColors + soff;
    uint8_t*   dstColors = d_colorPool + base;

    for (unsigned int i = threadIdx.x; i < cnt; i += blockDim.x) {
        dst[i]    = src[i];
        dstIds[i] = srcIds[i];
        dstColors[i] = srcColors[i];
    }
}

extern "C" void launchScatterStagingToPool(
    const glm::vec4*    d_staging,
    const uint32_t*     d_stagingIds,
    const uint8_t*      d_stagingColors,
    glm::vec4*          d_atomPool,
    uint32_t*           d_idPool,
    uint8_t*            d_colorPool,
    const unsigned int* d_slotOffsets,
    const int32_t*      d_slotIds,
    const unsigned int* d_atomCounts,
    unsigned int        numUploads,
    int                 atomsPerBlock,
    cudaStream_t        stream)
{
    if (numUploads == 0) return;
    cudaMemcpyToSymbolAsync(scatterAtomsPerBlock, &atomsPerBlock, sizeof(int), 0,
                            cudaMemcpyHostToDevice, stream);
    scatterStagingToPoolKernel<<<numUploads, 256, 0, stream>>>(
        d_staging, d_stagingIds, d_stagingColors, d_atomPool, d_idPool, d_colorPool,
        d_slotOffsets, d_slotIds, d_atomCounts, numUploads);
}

/**
 * The same for the compact pool. The original indices do not go through the staging: they are read from the pinned ring
 * (upload u is its chunk firstChunk + u) and usually written to pinned memory too.
 */
__global__ void scatterPackedToPoolKernel(
    const unsigned long long* __restrict__ d_staging,
    const OocPackedBlock*     __restrict__ d_stagingBlocks,
    const uint32_t*           __restrict__ ringIds,
    unsigned int                           firstChunk,
    unsigned int                           ringChunks,
    unsigned long long*       __restrict__ d_words,
    OocPackedBlock*           __restrict__ d_blocks,
    uint32_t*                 __restrict__ idPool,
    const unsigned int*       __restrict__ d_slotOffsets,
    const int32_t*            __restrict__ d_slotIds,
    const unsigned int*       __restrict__ d_atomCounts,
    int                                    atomsPerBlock)
{
    const int32_t      slot  = d_slotIds[blockIdx.x];
    const unsigned int count = d_atomCounts[blockIdx.x];
    const unsigned int from  = d_slotOffsets[blockIdx.x];
    const unsigned int place = from / atomsPerBlock;  // of the block in the staging
    const size_t       ids   = static_cast<size_t>((firstChunk + place) % ringChunks) * atomsPerBlock;
    const size_t       base  = static_cast<size_t>(slot) * atomsPerBlock;

    if (threadIdx.x == 0) d_blocks[slot] = d_stagingBlocks[place];
    for (unsigned int i = threadIdx.x; i < count; i += blockDim.x) {
        d_words[base + i] = d_staging[from + i];
        idPool[base + i]  = ringIds[ids + i];
    }
}

extern "C" void launchScatterPackedToPool(
    const unsigned long long* d_staging,
    const OocPackedBlock*     d_stagingBlocks,
    const uint32_t*           ringIds,
    unsigned int              firstChunk,
    unsigned int              ringChunks,
    unsigned long long*       d_words,
    OocPackedBlock*           d_blocks,
    uint32_t*                 idPool,
    const unsigned int*       d_slotOffsets,
    const int32_t*            d_slotIds,
    const unsigned int*       d_atomCounts,
    unsigned int              numUploads,
    int                       atomsPerBlock,
    cudaStream_t              stream)
{
    if (numUploads == 0) return;
    scatterPackedToPoolKernel<<<numUploads, 256, 0, stream>>>(
        d_staging, d_stagingBlocks, ringIds, firstChunk, ringChunks, d_words, d_blocks, idPool,
        d_slotOffsets, d_slotIds, d_atomCounts, atomsPerBlock);
}

__global__ void applySlotMapUpdatesKernel(
    int32_t*       __restrict__ d_blockSlotMap,
    const uint32_t* __restrict__ d_blockIds,
    const int32_t* __restrict__ d_slots,
    unsigned int   numUpdates)
{
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numUpdates) return;

    uint32_t bid = d_blockIds[idx];
    int32_t slot = d_slots[idx];
    d_blockSlotMap[bid] = slot;
}

extern "C" void launchApplySlotMapUpdates(
    int32_t*       d_blockSlotMap,
    const uint32_t* d_blockIds,
    const int32_t*  d_slots,
    unsigned int    numUpdates,
    cudaStream_t    stream)
{
    if (numUpdates == 0) return;
    dim3 block(256);
    dim3 grid((numUpdates + block.x - 1) / block.x);
    applySlotMapUpdatesKernel<<<grid, block, 0, stream>>>(
        d_blockSlotMap, d_blockIds, d_slots, numUpdates);
}
