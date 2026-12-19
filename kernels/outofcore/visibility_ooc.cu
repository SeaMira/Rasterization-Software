/**
 * @file visibility_ooc.cu
 * @brief Visibility-buffer rasterization of the out-of-core pipeline.
 *
 * Spheres write (view depth << 32 | list index) into a 64-bit buffer with one
 * atomicMin; a resolve pass reads the winner, rebuilds the hit and shades it. The
 * list index points into the per-frame draw list (streamed atoms followed by LOD
 * proxies), so the resolve never touches the block pool: a slot may be reused by
 * the next frame's upload without affecting the frame that is being resolved.
 * Ray and shading code is shared with the other CUDA pipelines (common/raycast.cuh).
 */

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <glm/glm.hpp>

#include "outofcore/outofcore_types.h"
#include "outofcore/ooc_raster_constants.h"
#include "common/sphere_slopes.cuh"

static __constant__ OocRasterConstants oocRasterCst;

static_assert(OOC_DEFAULT_ATOM_RGB ==
              (0x00u | (unsigned)(0.8f * 255.0f) | ((unsigned)(0.1f * 255.0f) << 8) |
               ((unsigned)(0.1f * 255.0f) << 16)),
              "OOC_DEFAULT_ATOM_RGB must be rc::atomColor() as bytes");

extern "C" void uploadOocRasterConstants(const OocRasterConstants& constants, cudaStream_t stream)
{
    cudaMemcpyToSymbolAsync(oocRasterCst, &constants, sizeof(OocRasterConstants), 0,
                            cudaMemcpyHostToDevice, stream);
}

extern "C" void launchClearVisibility(unsigned long long* d_visibility, unsigned int width,
                                      unsigned int height, cudaStream_t stream)
{
    // All bits set is rc::kEmptyVisibility.
    cudaMemsetAsync(d_visibility, 0xFF,
                    static_cast<size_t>(width) * height * sizeof(unsigned long long), stream);
}

// ─────────────────── Raster ───────────────────

__global__ void sphereRasterOocKernel(
    const glm::vec4*    __restrict__ atoms,
    unsigned int                     count,
    const unsigned int* __restrict__ d_count,
    unsigned int                     idBase,
    unsigned long long* __restrict__ visibility,
    unsigned int*       __restrict__ rasterAtomCount)
{
    const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (d_count ? min(*d_count, count) : count)) return;

    const glm::vec4 atom = atoms[idx];
    if (atom.w <= 0.0f) return;  // Unused entry of the draw list

    const glm::vec3 pos = glm::vec3(atom);
    const rc::RayCamera cam = oocRasterCst.camera;
    // Raster and resolve must agree on the radius (thin spheres are widened to ~1 px).
    const float rad = rc::effectiveSphereRadius(cam, pos, atom.w);

    const glm::vec3 c = glm::vec3(oocRasterCst.view * glm::vec4(pos, 1.0f));

    float sxMin, sxMax, syMin, syMax;
    if (!rc::sphereSlopes(c, rad, sxMin, sxMax, syMin, syMax)) return;
    // ndc = P00 * (x / zf) - P20, and the same for y.
    const glm::mat4& proj = oocRasterCst.proj;
    // One pixel of padding keeps the box conservative.
    const float padX = 2.0f / fmaxf(1.0f, float(oocRasterCst.screenWidth));
    const float padY = 2.0f / fmaxf(1.0f, float(oocRasterCst.screenHeight));
    const float minX = fmaxf(-1.0f, fmaf(proj[0][0], sxMin, -proj[2][0]) - padX);
    const float maxX = fminf(1.0f, fmaf(proj[0][0], sxMax, -proj[2][0]) + padX);
    const float minY = fmaxf(-1.0f, fmaf(proj[1][1], syMin, -proj[2][1]) - padY);
    const float maxY = fminf(1.0f, fmaf(proj[1][1], syMax, -proj[2][1]) + padY);
    if (!(maxX > minX && maxY > minY)) return;

    const int W = oocRasterCst.screenWidth;
    const int H = oocRasterCst.screenHeight;
    const int screenMinX = max(0, __float2int_rd(fmaf(minX, 0.5f, 0.5f) * W));
    const int screenMinY = max(0, __float2int_rd(fmaf(minY, 0.5f, 0.5f) * H));
    const int screenMaxX = min(W, __float2int_ru(fmaf(maxX, 0.5f, 0.5f) * W));
    const int screenMaxY = min(H, __float2int_ru(fmaf(maxY, 0.5f, 0.5f) * H));

    const unsigned int id = rc::makePrimitiveId(false, false, idBase + idx);

    // Count only atoms that actually own at least one pixel when they are drawn.
    bool wrote = false;
    for (int py = screenMinY; py < screenMaxY; py++) {
        for (int px = screenMinX; px < screenMaxX; px++) {
            const glm::vec3 rd = rc::primaryRay(cam, px, py);
            const rc::Hit hit = rc::intersectSphere(cam.position, rd, pos, rad);
            if (!hit.valid) continue;
            const unsigned long long word = rc::packVisibility(rc::viewDepth(cam, rd, hit.t), id);
            const unsigned long long old = atomicMin(&visibility[py * W + px], word);
            wrote |= word < old;
        }
    }

    if (wrote) atomicAdd(rasterAtomCount, 1u);
}

extern "C" void launchSphereRasterOoc(
    const glm::vec4*    d_atoms,
    unsigned int        count,
    const unsigned int* d_count,
    unsigned int        idBase,
    unsigned long long* d_visibility,
    unsigned int*       d_rasterAtomCount,
    cudaStream_t        stream)
{
    if (count == 0) return;
    const dim3 block(256);
    const dim3 grid((count + block.x - 1) / block.x);
    sphereRasterOocKernel<<<grid, block, 0, stream>>>(
        d_atoms, count, d_count, idBase, d_visibility, d_rasterAtomCount);
}

// ─────────────────── Resolve ───────────────────

__device__ inline glm::vec3 unpackRgb(unsigned int rgb)
{
    return glm::vec3((rgb & 0xFFu) * (1.0f / 255.0f),
                     ((rgb >> 8) & 0xFFu) * (1.0f / 255.0f),
                     ((rgb >> 16) & 0xFFu) * (1.0f / 255.0f));
}

template <bool Aux>
__global__ void resolveOocKernel(
    const unsigned long long* __restrict__ visibility,
    const glm::vec4*          __restrict__ atoms,
    const unsigned int*       __restrict__ info,
    const unsigned int*       __restrict__ colors,  // per original atom, or null
    cudaSurfaceObject_t                    colorImage,
    cudaSurfaceObject_t                    viewDepthImage,
    cudaSurfaceObject_t                    entityImage)
{
    const unsigned int px = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= (unsigned)oocRasterCst.screenWidth || py >= (unsigned)oocRasterCst.screenHeight) return;

    const unsigned long long word = visibility[py * oocRasterCst.screenWidth + px];

    glm::vec3 color(30.0f / 255.0f);  // Background
    float depth = oocRasterCst.farPlane;
    unsigned int entity = 0xFFFFFFFFu;  // render::NO_ENTITY

    if (word != rc::kEmptyVisibility) {
        const unsigned int idx = rc::primitiveIndex(rc::visibilityPrimitive(word));
        const glm::vec4 atom = atoms[idx];
        const unsigned int tag = info[idx];
        const bool proxy = (tag & OOC_INFO_PROXY_BIT) != 0u;

        glm::vec3 base = rc::atomColor();
        if (proxy)
            base = unpackRgb(tag & OOC_INFO_COLOR_MASK);
        else if (colors)
            base = unpackRgb(colors[tag]);

        // The raster pass established the hit; only the normal is needed.
        const rc::RayCamera cam = oocRasterCst.camera;
        const glm::vec3 center = glm::vec3(atom);
        const glm::vec3 rd = rc::primaryRay(cam, px, py);
        const rc::Hit hit = rc::intersectSphere(cam.position, rd, center,
                                                rc::effectiveSphereRadius(cam, center, atom.w));
        color = rc::shadeLambert(base, hit.normal, rd);
        if (Aux) {
            depth = rc::visibilityDepth(word);
            if (!proxy) entity = tag;
        }
    }

    const uchar4 pixel = make_uchar4(rc::toByte(color.x), rc::toByte(color.y), rc::toByte(color.z), 255);
    surf2Dwrite(pixel, colorImage, px * sizeof(uchar4), py);
    if (Aux) {
        surf2Dwrite(depth, viewDepthImage, px * sizeof(float), py);
        surf2Dwrite(entity, entityImage, px * sizeof(unsigned int), py);
    }
}

extern "C" void launchResolveOoc(
    const unsigned long long* d_visibility,
    const glm::vec4*          d_atoms,
    const unsigned int*       d_info,
    const unsigned int*       d_colors,
    unsigned int              width,
    unsigned int              height,
    cudaSurfaceObject_t       colorImage,
    cudaSurfaceObject_t       viewDepthImage,
    cudaSurfaceObject_t       entityImage,
    bool                      auxiliary,
    cudaStream_t              stream)
{
    const dim3 block(16, 16);
    const dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
    if (auxiliary)
        resolveOocKernel<true><<<grid, block, 0, stream>>>(
            d_visibility, d_atoms, d_info, d_colors, colorImage, viewDepthImage, entityImage);
    else
        resolveOocKernel<false><<<grid, block, 0, stream>>>(
            d_visibility, d_atoms, d_info, d_colors, colorImage, viewDepthImage, entityImage);
}

// ─────────────────── HiZ ───────────────────

// Farthest view depth of each tile; +infinity when any pixel of the tile is empty,
// so a tile with a hole never occludes (the culling kernels rely on it).
__global__ void hizDownsampleKernel(
    const unsigned long long* __restrict__ visibility,
    cudaSurfaceObject_t                    hizSurface,
    int fullWidth, int fullHeight, int hizWidth, int hizHeight)
{
    const int hx = blockIdx.x * blockDim.x + threadIdx.x;
    const int hy = blockIdx.y * blockDim.y + threadIdx.y;
    if (hx >= hizWidth || hy >= hizHeight) return;

    const int scaleX = (fullWidth + hizWidth - 1) / hizWidth;
    const int scaleY = (fullHeight + hizHeight - 1) / hizHeight;
    const int x0 = hx * scaleX;
    const int y0 = hy * scaleY;
    const int x1 = min(x0 + scaleX, fullWidth);
    const int y1 = min(y0 + scaleY, fullHeight);

    float maxD = 0.0f;
    for (int y = y0; y < y1; y++) {
        for (int x = x0; x < x1; x++) {
            const unsigned long long word = visibility[y * fullWidth + x];
            maxD = fmaxf(maxD, word == rc::kEmptyVisibility ? INFINITY : rc::visibilityDepth(word));
        }
    }
    surf2Dwrite(maxD, hizSurface, hx * static_cast<int>(sizeof(float)), hy);
}

extern "C" void launchHizDownsample(
    const unsigned long long* d_visibility,
    cudaSurfaceObject_t       hizSurface,
    int fullWidth, int fullHeight,
    int hizWidth, int hizHeight,
    cudaStream_t stream)
{
    const dim3 block(16, 16);
    const dim3 grid((hizWidth + 15) / 16, (hizHeight + 15) / 16);
    hizDownsampleKernel<<<grid, block, 0, stream>>>(
        d_visibility, hizSurface, fullWidth, fullHeight, hizWidth, hizHeight);
}
