#ifndef HYBRID_BINNING_NVTX_RANGE_H
#define HYBRID_BINNING_NVTX_RANGE_H

/**
 * A pass for the profiler and for the NVIDIA tools (NVTX), for the duration of a scope.
 * Defined in hybrid_binning_renderer.cpp: nvcc never compiles a .cu file that uses CUB twice the
 * same, so check_profiler_off.py could not prove that marks written there leave no trace.
 */
struct NvtxRange
{
    explicit NvtxRange(const char* name);
    ~NvtxRange();
    NvtxRange(const NvtxRange&) = delete;
    NvtxRange& operator=(const NvtxRange&) = delete;
};

#endif // HYBRID_BINNING_NVTX_RANGE_H
