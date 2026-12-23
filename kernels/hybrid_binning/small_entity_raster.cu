/**
 * @file small_entity_raster.cu
 * @brief Direct rasterization for small entities (1 thread per entity).
 * Writes depth and primitive id only; shading happens in resolve.cu.
 */

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <glm/glm.hpp>

#include "raster_kernels.cuh"
#include "screen_bounds.cuh"
#include "render/profiling_sm.cuh"

extern __constant__ HybridConstants hybridCst;

__global__ void smallSphereRasterKernel(
    const glm::vec4* __restrict__ spheres,
    const unsigned int* __restrict__ smallSphereIndices,
    const BinningCounters* __restrict__ counters,
    unsigned long long* __restrict__ visibility)
{
    PF_SM_KERNEL();
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= counters->smallEntities) return;  // the grid may be an upper bound

    unsigned int sphereIdx = __ldg(&smallSphereIndices[idx]);

    glm::vec4 spherePosR = spheres[sphereIdx];
    glm::vec3 spherePos = glm::vec3(spherePosR);
    float radius = spherePosR.w;

    const glm::vec4 camSpace4 = hybridCst.view * glm::vec4(spherePos, 1.0f);
    const hb::ScreenBox box = hb::sphereScreenBox(hybridCst, glm::vec3(camSpace4), radius);
    if (box.empty) return;

    const int screenMinX = __float2int_rd(box.minX);
    const int screenMinY = __float2int_rd(box.minY);
    const int screenMaxX = min(hybridCst.screenWidth, __float2int_ru(box.maxX));
    const int screenMaxY = min(hybridCst.screenHeight, __float2int_ru(box.maxY));

    const int difx = screenMaxX - screenMinX;
    const int dify = screenMaxY - screenMinY;

    // ---- Point fallback for sub-pixel spheres ---------------------------
    // Single-ray-per-pixel sampling produces concentric-ring moire when the
    // sphere is smaller than a pixel: the ray may miss the sphere depending
    // on sub-pixel alignment. For tiny bboxes we draw the projected center
    // pixel directly with the sphere's center depth.
    if (difx <= 1 && dify <= 1) {
        glm::vec4 centerClip = hybridCst.proj * camSpace4;
        // For a perspective projection clip.w is the view depth.
        if (centerClip.w > 1e-6f) {
            float invW = __fdividef(1.0f, centerClip.w);
            float ndcX = centerClip.x * invW;
            float ndcY = centerClip.y * invW;
            int px = __float2int_rd(fmaf(ndcX, 0.5f, 0.5f) * hybridCst.screenWidth);
            int py = __float2int_rd(fmaf(ndcY, 0.5f, 0.5f) * hybridCst.screenHeight);
            if (px >= 0 && px < hybridCst.screenWidth &&
                py >= 0 && py < hybridCst.screenHeight) {
                const unsigned int id = rc::makePrimitiveId(false, true, sphereIdx);
                atomicMin(&visibility[py * hybridCst.screenWidth + px],
                          rc::packVisibility(centerClip.w, id));
            }
        }
        return;
    }

    const rc::RayCamera camera = hybridCst.camera;
    const float effRadius = rc::effectiveSphereRadius(camera, spherePos, radius);
    const unsigned int id = rc::makePrimitiveId(false, false, sphereIdx);

    for (int py = screenMinY; py < screenMaxY; py++) {
        for (int px = screenMinX; px < screenMaxX; px++) {
            const glm::vec3 rd = rc::primaryRay(camera, px, py);
            const rc::Hit hit = rc::intersectSphere(camera.position, rd, spherePos, effRadius);
            if (hit.valid) {
                atomicMin(&visibility[py * hybridCst.screenWidth + px],
                          rc::packVisibility(rc::viewDepth(camera, rd, hit.t), id));
            }
        }
    }
}

template <bool Caps>
__global__ void smallCylinderRasterKernel(
    const Cylinder* __restrict__ cylinders,
    const glm::vec4* __restrict__ spheres,
    const unsigned int* __restrict__ smallCylinderIndices,
    const BinningCounters* __restrict__ counters,
    unsigned long long* __restrict__ visibility)
{
    PF_SM_KERNEL();
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= counters->smallEntities) return;  // the grid may be an upper bound
    unsigned int cylIdx = __ldg(&smallCylinderIndices[idx]);
    Cylinder cyl = cylinders[cylIdx];
    glm::vec4 sA = spheres[cyl.sphereIndexA];
    glm::vec4 sB = spheres[cyl.sphereIndexB];
    glm::vec3 pa = glm::vec3(sA), pb = glm::vec3(sB);
    float radius = cyl.radius;
    glm::vec2 projectedPoints[4];
    if (!hb::cylinderScreenQuad(hybridCst, pa, pb, radius, hybridCst.cylinderCaps != 0, projectedPoints))
        return;

    int minX = hybridCst.screenWidth;
    int maxX = 0;
    int minY = hybridCst.screenHeight;
    int maxY = 0;

    #pragma unroll 4
    for (int i = 0; i < 4; i++) {
        projectedPoints[i].x = fmaf(projectedPoints[i].x, 0.5f, 0.5f) * hybridCst.screenWidth;
        projectedPoints[i].y = fmaf(projectedPoints[i].y, 0.5f, 0.5f) * hybridCst.screenHeight;

        minY = min(minY, int(projectedPoints[i].y));
        maxY = max(maxY, int(projectedPoints[i].y));
        minX = min(minX, int(projectedPoints[i].x));
        maxX = max(maxX, int(projectedPoints[i].x));
    }

    // ---- Point fallback for sub-pixel cylinders -----------------------------
    // Avoid concentric-ring moire from sub-pixel ray-cylinder tests by writing
    // a single pixel at the projected midpoint when the impostor footprint is
    // <=1x1 pixel.
    if ((maxX - minX) <= 1 && (maxY - minY) <= 1) {
        glm::vec3 midWorld = (pa + pb) * 0.5f;
        glm::vec4 midClip = hybridCst.proj * hybridCst.view * glm::vec4(midWorld, 1.0f);
        if (midClip.w > 1e-6f) {
            float invW = __fdividef(1.0f, midClip.w);
            float ndcX = midClip.x * invW;
            float ndcY = midClip.y * invW;
            int ppx = __float2int_rd(fmaf(ndcX, 0.5f, 0.5f) * hybridCst.screenWidth);
            int ppy = __float2int_rd(fmaf(ndcY, 0.5f, 0.5f) * hybridCst.screenHeight);
            if (ppx >= 0 && ppx < hybridCst.screenWidth &&
                ppy >= 0 && ppy < hybridCst.screenHeight) {
                const unsigned int id = rc::makePrimitiveId(true, true, cylIdx);
                atomicMin(&visibility[ppy * hybridCst.screenWidth + ppx],
                          rc::packVisibility(midClip.w, id));
            }
        }
        return;
    }

    const rc::RayCamera camera = hybridCst.camera;
    const float effRadius = rc::effectiveCylinderRadius(camera, pa, pb, radius);
    const unsigned int id = rc::makePrimitiveId(true, false, cylIdx);

    for (int py = min(hybridCst.screenHeight - 1, maxY + 1); py >= max(0, minY - 1); --py) {
        // Span of the quad over a band one pixel above and below the row center. The ray test
        // decides each pixel; a span of the center line alone cuts the edges of the tube.
        const float bandLo = float(py) + rc::kPixelCenter - 1.0f;
        const float bandHi = bandLo + 2.0f;
        float rowMinX = float(hybridCst.screenWidth);
        float rowMaxX = -1.0f;

        #pragma unroll 4
        for (int i = 0; i < 4; ++i) {
            const glm::vec2 a = projectedPoints[i];
            const glm::vec2 b = projectedPoints[(i + 1) % 4];
            if (fmaxf(a.y, b.y) < bandLo || fminf(a.y, b.y) > bandHi) continue;
            const float dy = b.y - a.y;
            const float slope = fabsf(dy) > 1e-6f ? (b.x - a.x) / dy : 0.0f;
            const float xa = a.x + (fminf(fmaxf(a.y, bandLo), bandHi) - a.y) * slope;
            const float xb = b.x + (fminf(fmaxf(b.y, bandLo), bandHi) - b.y) * slope;
            rowMinX = fminf(rowMinX, fminf(xa, xb));
            rowMaxX = fmaxf(rowMaxX, fmaxf(xa, xb));
        }

        const int startX = max(0, int(floor(rowMinX)));
        const int endX   = min(hybridCst.screenWidth - 1, int(ceil(rowMaxX)));

        for (int px = startX; px <= endX; ++px) {
            const glm::vec3 rd = rc::primaryRay(camera, px, py);
            const rc::Hit hit = rc::intersectCylinderWith<Caps>(camera.position, rd, pa, pb, effRadius);
            if (hit.valid) {
                atomicMin(&visibility[py * hybridCst.screenWidth + px],
                          rc::packVisibility(rc::viewDepth(camera, rd, hit.t), id));
            }
        }
    }
}

extern "C" void launchSmallSphereRaster(
    const glm::vec4* d_spheres,
    const unsigned int* d_smallIndices,
    const BinningCounters* d_counters,
    unsigned int count,
    unsigned long long* d_visibility,
    cudaStream_t stream)
{
    if (count == 0) return;
    dim3 block(SMALL_RASTER_BLOCK_SIZE);
    dim3 grid((count + block.x - 1) / block.x);
    smallSphereRasterKernel<<<grid, block, 0, stream>>>(d_spheres, d_smallIndices, d_counters, d_visibility);
    HB_CHECK_LAUNCH("small sphere raster");
}

extern "C" void launchSmallCylinderRaster(
    const Cylinder* d_cylinders,
    const glm::vec4* d_spheres,
    const unsigned int* d_smallIndices,
    const BinningCounters* d_counters,
    unsigned int count,
    unsigned long long* d_visibility,
    bool caps,
    cudaStream_t stream)
{
    if (count == 0) return;
    dim3 block(SMALL_RASTER_BLOCK_SIZE);
    dim3 grid((count + block.x - 1) / block.x);
    if (caps)
        smallCylinderRasterKernel<true><<<grid, block, 0, stream>>>(d_cylinders, d_spheres, d_smallIndices, d_counters, d_visibility);
    else
        smallCylinderRasterKernel<false><<<grid, block, 0, stream>>>(d_cylinders, d_spheres, d_smallIndices, d_counters, d_visibility);
    HB_CHECK_LAUNCH("small cylinder raster");
}
