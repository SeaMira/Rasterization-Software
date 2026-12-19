/**
 * @file programs.cu
 * @brief OptiX programs: one primary ray per pixel, which writes the same visibility word as
 *        the rasterizers (view depth << 32 | primitive id). Shading is the shared resolve pass.
 *
 * The intersection programs call the same functions as the rasterizers (common/raycast.cuh),
 * so a difference in time comes from how the candidates are found and not from the math.
 */

#include <optix.h>

#include "optix/optix_params.h"

extern "C" {
__constant__ ox::LaunchParams params;
}

namespace {
constexpr unsigned int kNothing = 0xFFFFFFFFu;

__forceinline__ __device__ glm::vec3 toGlm(const float3& v) { return glm::vec3(v.x, v.y, v.z); }
__forceinline__ __device__ float3 toFloat3(const glm::vec3& v) { return make_float3(v.x, v.y, v.z); }
}  // namespace

extern "C" __global__ void __raygen__primary()
{
    const uint3 pixel = optixGetLaunchIndex();
    const glm::vec3 rd = rc::primaryRay(params.camera, (int)pixel.x, (int)pixel.y);

    unsigned int t = 0;
    unsigned int id = kNothing;
    optixTrace(params.scene, toFloat3(params.camera.position), toFloat3(rd), 0.0f, 1e16f, 0.0f,
               OptixVisibilityMask(params.mask), OPTIX_RAY_FLAG_DISABLE_ANYHIT, 0, 0, 0, t, id);

    params.visibility[pixel.y * params.width + pixel.x] =
        id == kNothing ? rc::kEmptyVisibility
                       : rc::packVisibility(rc::viewDepth(params.camera, rd, rc::decodeDepth(t)), id);
}

extern "C" __global__ void __miss__nothing() {}

extern "C" __global__ void __closesthit__sphere()
{
    optixSetPayload_0(rc::encodeDepth(optixGetRayTmax()));
    optixSetPayload_1(rc::makePrimitiveId(false, false, optixGetPrimitiveIndex()));
}

extern "C" __global__ void __closesthit__cylinder()
{
    optixSetPayload_0(rc::encodeDepth(optixGetRayTmax()));
    optixSetPayload_1(rc::makePrimitiveId(true, false, optixGetPrimitiveIndex()));
}

extern "C" __global__ void __intersection__sphere()
{
    const glm::vec4 sphere = params.spheres[optixGetPrimitiveIndex()];
    const glm::vec3 center(sphere);
    const rc::Hit hit = rc::intersectSphere(params.camera.position, toGlm(optixGetWorldRayDirection()), center,
                                            rc::effectiveSphereRadius(params.camera, center, sphere.w));
    if (hit.valid) optixReportIntersection(hit.t, 0);
}

extern "C" __global__ void __intersection__cylinder()
{
    const CylinderIndex bond = params.cylinders[optixGetPrimitiveIndex()];
    const glm::vec3 pa(params.spheres[bond.sphereIndexA]);
    const glm::vec3 pb(params.spheres[bond.sphereIndexB]);
    const float radius = rc::effectiveCylinderRadius(params.camera, pa, pb, bond.radius);
    const glm::vec3 rd = toGlm(optixGetWorldRayDirection());
    const rc::Hit hit = params.caps ? rc::intersectCylinderCapped(params.camera.position, rd, pa, pb, radius)
                                    : rc::intersectCylinder(params.camera.position, rd, pa, pb, radius);
    if (hit.valid) optixReportIntersection(hit.t, 0);
}
