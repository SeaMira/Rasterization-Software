/**
 * @file small_entity_raster.cu
 * @brief Direct rasterization for small entities (1 thread per entity).
 * Writes depth and primitive id only; shading happens in resolve.cu.
 */

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <glm/glm.hpp>

#include "raster_kernels.cuh"

extern __constant__ HybridConstants hybridCst;

__global__ void smallSphereRasterKernel(
    const glm::vec4* __restrict__ spheres,
    const unsigned int* __restrict__ smallSphereIndices,
    unsigned int smallSphereCount,
    unsigned long long* __restrict__ visibility)
{
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= smallSphereCount) return;

    unsigned int sphereIdx = __ldg(&smallSphereIndices[idx]);

    glm::vec4 spherePosR = spheres[sphereIdx];
    glm::vec3 spherePos = glm::vec3(spherePosR);
    float radius = spherePosR.w;

    glm::vec4 camSpace4 = hybridCst.view * glm::vec4(spherePos, 1.0f);
    glm::vec3 cameraSpaceSphere = glm::vec3(camSpace4);
    glm::vec3 normCamSpaceSphere = glm::normalize(cameraSpaceSphere);
    glm::vec3 camImposPos = cameraSpaceSphere - normCamSpaceSphere * radius;

    float dist = glm::length(cameraSpaceSphere) + 1e-6f;
    float sinAngle = __fdividef(radius, dist);
    float tanAngle = tanf(asinf(fminf(sinAngle, 0.999f)));
    float quadScale = tanAngle * glm::length(camImposPos);

    glm::vec3 upVec(0.0f, 1.0f, 0.0f);
    glm::vec3 impU = glm::normalize(glm::cross(normCamSpaceSphere, upVec));
    if (glm::length(impU) < 0.001f) impU = glm::vec3(1.0f, 0.0f, 0.0f);
    glm::vec3 impV = glm::cross(impU, normCamSpaceSphere) * quadScale;
    impU *= quadScale;

    glm::vec3 corners[4] = {
        camImposPos + impU + impV, camImposPos - impU + impV,
        camImposPos + impU - impV, camImposPos - impU - impV
    };

    glm::vec2 minC(1e6f), maxC(-1e6f);
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        glm::vec4 clip = hybridCst.proj * glm::vec4(corners[i], 1.0f);
        float iw = __fdividef(1.0f, clip.w);
        float x = clip.x * iw;
        float y = clip.y * iw;
        minC.x = fminf(minC.x, x); minC.y = fminf(minC.y, y);
        maxC.x = fmaxf(maxC.x, x); maxC.y = fmaxf(maxC.y, y);
    }

    int screenMinX = max(0, __float2int_rd(fmaf(minC.x, 0.5f, 0.5f) * hybridCst.screenWidth));
    int screenMinY = max(0, __float2int_rd(fmaf(minC.y, 0.5f, 0.5f) * hybridCst.screenHeight));
    int screenMaxX = min(hybridCst.screenWidth,  __float2int_ru(fmaf(maxC.x, 0.5f, 0.5f) * hybridCst.screenWidth));
    int screenMaxY = min(hybridCst.screenHeight, __float2int_ru(fmaf(maxC.y, 0.5f, 0.5f) * hybridCst.screenHeight));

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

__global__ void smallCylinderRasterKernel(
    const Cylinder* __restrict__ cylinders,
    const glm::vec4* __restrict__ spheres,
    const unsigned int* __restrict__ smallCylinderIndices,
    unsigned int smallCylinderCount,
    unsigned long long* __restrict__ visibility)
{
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= smallCylinderCount) return;
    unsigned int cylIdx = __ldg(&smallCylinderIndices[idx]);
    Cylinder cyl = cylinders[cylIdx];
    glm::vec4 sA = spheres[cyl.sphereIndexA];
    glm::vec4 sB = spheres[cyl.sphereIndexB];
    glm::vec3 pa = glm::vec3(sA), pb = glm::vec3(sB);
    float radius = cyl.radius;
    glm::vec4 camA = hybridCst.view * glm::vec4(pa, 1.0f);
    glm::vec4 camB = hybridCst.view * glm::vec4(pb, 1.0f);
    glm::vec3 camImpPosA, camImpPosB;
    if (camA.z < camB.z) {
        camImpPosA = glm::vec3(camB);
        camImpPosB = glm::vec3(camA);
    } else {
        camImpPosA = glm::vec3(camA);
        camImpPosB = glm::vec3(camB);
    }
    glm::vec3 center = glm::normalize((camImpPosA + camImpPosB) * 0.5f);
    glm::vec2 projectedPoints[4];
    // Cylinder axis
    const glm::vec3 z = glm::normalize(camImpPosB - camImpPosA);

    // Find orthonormal x,y axes orthogonal to cylinder axis
    glm::vec3 x = glm::normalize(glm::cross(center, z));
    glm::vec3 y = glm::normalize(glm::cross(x, z)); // make full basis

    // Compute impostor construction vectors.
    const float dV0 = glm::length(camImpPosA);
    const float dV1 = glm::length(camImpPosB);

    const float sinAngle = __fdividef(radius, dV0);
    float angle = asinf(sinAngle);
    const glm::vec3 y1 = y * radius;
    const glm::vec3 x2 = x * radius * __cosf(angle);
    const glm::vec3 y2 = y1 * sinAngle;
    angle = asinf(__fdividef(radius, dV1));
    const glm::vec3 x3 = x * (dV1 - radius) * __tanf(angle);

    // Compute impostors vertices.
    const glm::vec3 v1 = camImpPosA - x2 + y2;
    const glm::vec3 v2 = camImpPosA + x2 + y2;
    const glm::vec3 v3 = camImpPosB - x3 + y1;
    const glm::vec3 v4 = camImpPosB + x3 + y1;

    const glm::vec4 v1Proj = hybridCst.proj * glm::vec4(v1, 1.0f);
    const glm::vec4 v2Proj = hybridCst.proj * glm::vec4(v2, 1.0f);
    const glm::vec4 v3Proj = hybridCst.proj * glm::vec4(v3, 1.0f);
    const glm::vec4 v4Proj = hybridCst.proj * glm::vec4(v4, 1.0f);

    projectedPoints[0] = glm::vec2(__fdividef(v1Proj.x, v1Proj.w), __fdividef(v1Proj.y, v1Proj.w));
    projectedPoints[1] = glm::vec2(__fdividef(v2Proj.x, v2Proj.w), __fdividef(v2Proj.y, v2Proj.w));
    projectedPoints[2] = glm::vec2(__fdividef(v4Proj.x, v4Proj.w), __fdividef(v4Proj.y, v4Proj.w));
    projectedPoints[3] = glm::vec2(__fdividef(v3Proj.x, v3Proj.w), __fdividef(v3Proj.y, v3Proj.w));

    int minX = hybridCst.screenWidth;
    int maxX = 0;
    int minY = hybridCst.screenHeight;
    int maxY = 0;

    #pragma unroll 4
    for (int i = 0; i < 4; i++) {
        projectedPoints[i].x = int(fmaf(projectedPoints[i].x, 0.5f, 0.5f) * hybridCst.screenWidth);
        projectedPoints[i].y = int(fmaf(projectedPoints[i].y, 0.5f, 0.5f) * hybridCst.screenHeight);

        minY = min(minY, __float2int_rd(projectedPoints[i].y));
        maxY = max(maxY, __float2int_ru(projectedPoints[i].y));
        minX = min(minX, __float2int_rd(projectedPoints[i].x));
        maxX = max(maxX, __float2int_ru(projectedPoints[i].x));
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

    for (int py = fminf(hybridCst.screenHeight - 1, maxY); py >= fmaxf(0, minY); --py) {
        const float fpy = float(py) + rc::kPixelCenter;

        // Span of the projected quad on this row
        float rowMinX = float(hybridCst.screenWidth);
        float rowMaxX = -1.0f;

        #pragma unroll 4
        for (int i = 0; i < 4; ++i) {
            const glm::vec2 a = projectedPoints[i];
            const glm::vec2 b = projectedPoints[(i + 1) % 4];
            // >= / < avoids counting shared vertices twice
            const bool crossing = (a.y <= fpy && b.y > fpy) || (b.y <= fpy && a.y > fpy);
            if (crossing) {
                const float s = (fpy - a.y) / (b.y - a.y);
                const float crossX = a.x + s * (b.x - a.x);
                rowMinX = min(rowMinX, crossX);
                rowMaxX = max(rowMaxX, crossX);
            }
        }

        const int startX = max(0, int(floor(rowMinX)));
        const int endX   = min(hybridCst.screenWidth - 1, int(ceil(rowMaxX)));

        for (int px = startX; px <= endX; ++px) {
            const glm::vec3 rd = rc::primaryRay(camera, px, py);
            const rc::Hit hit = rc::intersectCylinder(camera.position, rd, pa, pb, effRadius);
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
    unsigned int count,
    unsigned long long* d_visibility,
    cudaStream_t stream)
{
    if (count == 0) return;
    dim3 block(SMALL_RASTER_BLOCK_SIZE);
    dim3 grid((count + block.x - 1) / block.x);
    smallSphereRasterKernel<<<grid, block, 0, stream>>>(d_spheres, d_smallIndices, count, d_visibility);
    HB_CHECK_LAUNCH("small sphere raster");
}

extern "C" void launchSmallCylinderRaster(
    const Cylinder* d_cylinders,
    const glm::vec4* d_spheres,
    const unsigned int* d_smallIndices,
    unsigned int count,
    unsigned long long* d_visibility,
    cudaStream_t stream)
{
    if (count == 0) return;
    dim3 block(SMALL_RASTER_BLOCK_SIZE);
    dim3 grid((count + block.x - 1) / block.x);
    smallCylinderRasterKernel<<<grid, block, 0, stream>>>(d_cylinders, d_spheres, d_smallIndices, count, d_visibility);
    HB_CHECK_LAUNCH("small cylinder raster");
}
