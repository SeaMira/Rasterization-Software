/**
 * @file screen_clear.cu
 * @brief Visibility buffer clear for the hybrid binning pipeline.
 * The background color is produced by the resolve pass.
 */

#include <cuda_runtime.h>

#include "raster_kernels.cuh"

static_assert(rc::kEmptyVisibility == ~0ull, "The clear relies on an all-ones empty value");

extern "C" void launchVisibilityClear(
    unsigned long long* d_visibility,
    unsigned int screenWidth,
    unsigned int screenHeight,
    cudaStream_t stream)
{
    cudaMemsetAsync(d_visibility, 0xFF,
                    (size_t)screenWidth * screenHeight * sizeof(unsigned long long), stream);
}
