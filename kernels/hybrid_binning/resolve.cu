/**
 * @file resolve.cu
 * @brief Deferred shading: turns the visibility buffer into the output image.
 */

#include <cuda_runtime.h>
#include <device_launch_parameters.h>

#include "raster_kernels.cuh"

extern __constant__ HybridConstants hybridCst;

__global__ void resolveKernel(
    const unsigned long long* __restrict__ visibility,
    const glm::vec4* __restrict__ spheres,
    const Cylinder* __restrict__ cylinders,
    unsigned int screenWidth,
    unsigned int screenHeight,
    cudaSurfaceObject_t outputImage)
{
    const unsigned int px = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= screenWidth || py >= screenHeight) return;

    const glm::vec3 color = rc::resolvePixel(hybridCst.camera, visibility[py * screenWidth + px],
                                             px, py, spheres, cylinders);
    const uchar4 pixel = make_uchar4(rc::toByte(color.x), rc::toByte(color.y), rc::toByte(color.z), 255);
    surf2Dwrite(pixel, outputImage, px * sizeof(uchar4), py);
}

extern "C" void launchResolve(
    const unsigned long long* d_visibility,
    const glm::vec4* d_spheres,
    const Cylinder* d_cylinders,
    unsigned int screenWidth,
    unsigned int screenHeight,
    cudaSurfaceObject_t outputImage,
    cudaStream_t stream)
{
    const dim3 block(16, 16);
    const dim3 grid((screenWidth + block.x - 1) / block.x, (screenHeight + block.y - 1) / block.y);
    resolveKernel<<<grid, block, 0, stream>>>(
        d_visibility, d_spheres, d_cylinders, screenWidth, screenHeight, outputImage);
    HB_CHECK_LAUNCH("resolve");
}
