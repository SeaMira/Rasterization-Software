/**
 * @file resolve.cu
 * @brief Same as the resolve pass of the binning pipeline (hybrid_binning/resolve.cu), with the
 *        camera by value and the primitives that OptiX intersected natively (see resolve.cuh).
 */

#include <device_launch_parameters.h>

#include "optix/resolve.cuh"

__global__ void rayResolveKernel(const RayResolveParams p)
{
    const unsigned int px = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= p.width || py >= p.height) return;

    const unsigned long long word = p.visibility[py * p.width + px];
    const glm::vec3 color = rc::resolvePixel(p.camera, word, px, py, p.spheres, p.cylinders, p.colors,
                                             p.caps != 0, p.native);
    surf2Dwrite(make_uchar4(rc::toByte(color.x), rc::toByte(color.y), rc::toByte(color.z), 255), p.color,
                px * sizeof(uchar4), py);

    // Uniform branches: the targets are only bound while the viewer reads them.
    if (p.viewDepth) {
        const float depth = word == rc::kEmptyVisibility ? p.farDepth : rc::visibilityDepth(word);
        surf2Dwrite(depth, p.viewDepth, px * sizeof(float), py);
    }
    if (p.entityId) {
        unsigned int entity = 0xFFFFFFFFu;  // render::NO_ENTITY
        if (word != rc::kEmptyVisibility) {
            const unsigned int id = rc::visibilityPrimitive(word);
            entity = rc::primitiveIndex(id) + (rc::isCylinderId(id) ? p.sphereCount : 0u);
        }
        surf2Dwrite(entity, p.entityId, px * sizeof(unsigned int), py);
    }
}

extern "C" void launchRayResolve(const RayResolveParams& params, cudaStream_t stream)
{
    const dim3 block(16, 16);
    const dim3 grid((params.width + block.x - 1) / block.x, (params.height + block.y - 1) / block.y);
    rayResolveKernel<<<grid, block, 0, stream>>>(params);
}
