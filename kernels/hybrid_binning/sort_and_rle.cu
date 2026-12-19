/**
 * @file sort_and_rle.cu
 * @brief Sort of the (tile, primitive) pairs by tile and run-length encoding of the result.
 *
 * Each run is one occupied tile: its id and how many pairs it has. Empty tiles have no run.
 * The caller scans the counts to know where every run starts.
 */

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cstdint>
#include <cub/cub.cuh>
#include <thrust/iterator/transform_iterator.h>

// ---- 64-bit pair path: d_pairs = (tile_id << 32) | entity_id ----

/** Functor: extracts tile_id (high 32 bits) from a 64-bit (tile_id, entity_id) pair.
 *  Used with cub::TransformInputIterator to feed RLE without a separate extraction kernel. */
struct ExtractTileId {
    __host__ __device__ __forceinline__
    unsigned int operator()(const unsigned long long& pair) const {
        return static_cast<unsigned int>(pair >> 32);
    }
};

using TileIdIterator = thrust::transform_iterator<ExtractTileId, const unsigned long long*, unsigned int>;

/** Pairs hold the tile in the high 32 bits and the primitive in the low ones. tile_bits is the
 *  number of bits that the largest tile id needs. num_pairs must not be 0. */
extern "C" void sortPairsAndEncodeRuns(
    unsigned long long* d_pairs_in,
    unsigned long long* d_pairs_out,
    unsigned int num_pairs,
    unsigned int tile_bits,
    unsigned int* d_run_tile_id,
    unsigned int* d_run_count,
    unsigned int* d_num_runs,
    void* d_temp_sort,
    size_t temp_sort_bytes,
    void* d_temp_rle,
    size_t temp_rle_bytes,
    cudaStream_t stream)
{
    // 1) Radix sort 64-bit pairs by tile id only: just the bits [32, 32 + tile_bits) vary.
    //    The order inside a tile is irrelevant, the raster keeps the minimum of packed words.
    cub::DeviceRadixSort::SortKeys(
        d_temp_sort,
        temp_sort_bytes,
        d_pairs_in,
        d_pairs_out,
        num_pairs,
        32, 32 + (int)tile_bits,
        stream);

    // 2) Run-length encode: TransformInputIterator extracts tile_id (high 32 bits) lazily from sorted pairs
    TileIdIterator tile_id_iter(d_pairs_out, ExtractTileId{});
    cub::DeviceRunLengthEncode::Encode(
        d_temp_rle,
        temp_rle_bytes,
        tile_id_iter,
        d_run_tile_id,
        d_run_count,
        d_num_runs,
        num_pairs,
        stream);
}

/** Query CUB for the temp storage bytes needed by RLE with TransformInputIterator on 64-bit pairs.
 *  Callers use this during resource init instead of computing it directly (avoids exposing the iterator type). */
extern "C" void getRleTempStorageBytesForPairs64(size_t* out_bytes, int maxPairs) {
    *out_bytes = 0;
    TileIdIterator dummy_iter(nullptr, ExtractTileId{});
    cub::DeviceRunLengthEncode::Encode(
        nullptr, *out_bytes,
        dummy_iter,
        (unsigned int*)nullptr, (unsigned int*)nullptr,
        (unsigned int*)nullptr, maxPairs);
}
