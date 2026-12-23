#ifndef RENDER_PROFILING_CUDA_H
#define RENDER_PROFILING_CUDA_H

/**
 * @file profiling_cuda.h
 * @brief To be included by every file that calls cudaMalloc, cudaHostAlloc, cudaMallocArray or
 * their cudaFree: with RASTER_PROFILER=ON the profiler then records what they allocate.
 */
#if defined(PF_ENABLED)
#include <rastersoft_profiler/cuda_memory.h>
#endif

#endif // RENDER_PROFILING_CUDA_H
