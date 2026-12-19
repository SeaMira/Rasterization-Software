/**
 * @file bounds.cu
 * @brief Build data of the custom primitives and of the curves (see bounds.cuh).
 */

#include <device_launch_parameters.h>

#include "optix/bounds.cuh"

namespace {
constexpr int kThreads = 256;

__device__ void writeBox(float* boxes, unsigned int index, const glm::vec3& lo, const glm::vec3& hi)
{
    float* box = boxes + 6ull * index;
    box[0] = lo.x; box[1] = lo.y; box[2] = lo.z;
    box[3] = hi.x; box[4] = hi.y; box[5] = hi.z;
}
}  // namespace

__global__ void sphereBoundsKernel(const glm::vec4* __restrict__ spheres, float* __restrict__ boxes, int count)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const glm::vec4 s = spheres[i];
    writeBox(boxes, i, glm::vec3(s) - s.w, glm::vec3(s) + s.w);
}

__global__ void cylinderBoundsKernel(const CylinderIndex* __restrict__ cylinders,
                                     const glm::vec4* __restrict__ spheres, float* __restrict__ boxes, int count)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const CylinderIndex c = cylinders[i];
    const glm::vec3 pa(spheres[c.sphereIndexA]), pb(spheres[c.sphereIndexB]);
    // Exact box of the two end discs; they bound the tube too. Scalar min and max: the glm
    // versions for vec3 gave NaN boxes in this build.
    const glm::vec3 axis = pb - pa;
    const float length2 = fmaxf(glm::dot(axis, axis), 1e-20f);
    const glm::vec3 extent(c.radius * sqrtf(fmaxf(1.0f - axis.x * axis.x / length2, 0.0f)),
                           c.radius * sqrtf(fmaxf(1.0f - axis.y * axis.y / length2, 0.0f)),
                           c.radius * sqrtf(fmaxf(1.0f - axis.z * axis.z / length2, 0.0f)));
    const glm::vec3 lo(fminf(pa.x, pb.x) - extent.x, fminf(pa.y, pb.y) - extent.y, fminf(pa.z, pb.z) - extent.z);
    const glm::vec3 hi(fmaxf(pa.x, pb.x) + extent.x, fmaxf(pa.y, pb.y) + extent.y, fmaxf(pa.z, pb.z) + extent.z);
    writeBox(boxes, i, lo, hi);
}

__global__ void curveDataKernel(const CylinderIndex* __restrict__ cylinders, const glm::vec4* __restrict__ spheres,
                                glm::vec4* __restrict__ vertices, unsigned int* __restrict__ segments, int count)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const CylinderIndex c = cylinders[i];
    vertices[2 * i] = glm::vec4(glm::vec3(spheres[c.sphereIndexA]), c.radius);
    vertices[2 * i + 1] = glm::vec4(glm::vec3(spheres[c.sphereIndexB]), c.radius);
    segments[i] = 2u * i;
}

extern "C" void launchSphereBounds(const glm::vec4* spheres, float* boxes, int count, cudaStream_t stream)
{
    if (count == 0) return;
    sphereBoundsKernel<<<(count + kThreads - 1) / kThreads, kThreads, 0, stream>>>(spheres, boxes, count);
}

extern "C" void launchCylinderBounds(const CylinderIndex* cylinders, const glm::vec4* spheres, float* boxes,
                                     int count, cudaStream_t stream)
{
    if (count == 0) return;
    cylinderBoundsKernel<<<(count + kThreads - 1) / kThreads, kThreads, 0, stream>>>(cylinders, spheres, boxes, count);
}

extern "C" void launchCurveData(const CylinderIndex* cylinders, const glm::vec4* spheres, glm::vec4* vertices,
                                unsigned int* segments, int count, cudaStream_t stream)
{
    if (count == 0) return;
    curveDataKernel<<<(count + kThreads - 1) / kThreads, kThreads, 0, stream>>>(cylinders, spheres, vertices,
                                                                               segments, count);
}
