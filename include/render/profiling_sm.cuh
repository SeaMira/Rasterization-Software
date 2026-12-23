#ifndef RENDER_PROFILING_SM_CUH
#define RENDER_PROFILING_SM_CUH

/**
 * @file profiling_sm.cuh
 * @brief PF_SM_KERNEL(); as the first line of a kernel records which SM runs each of its blocks,
 * when the run asks for it (RS_PROFILE_SM, docs/profiler.md). Only for files that define kernels.
 *
 * Only a build with RASTER_PROFILER_SM=ON compiles it: even while nothing is recorded it slows a
 * short kernel down, by 2 us in resolveKernel.
 */
#if defined(PF_ENABLED) && defined(RASTER_PROFILER_SM)
#include <rastersoft_profiler/cuda_sm.h>
#else
#define PF_SM_KERNEL() ((void)0)
#endif

#endif // RENDER_PROFILING_SM_CUH
