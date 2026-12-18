/**
 * @file raycast.cuh
 * @brief Ray casting, visibility-buffer encoding and shading shared by the CUDA rasterizers.
 *
 * Everything here is callable from host and device, and can be compiled by a plain
 * C++ compiler (only GLM is required), so it can be unit tested on the CPU.
 * Device-only intrinsics are guarded by __CUDA_ARCH__.
 *
 * Depth convention
 *   Depth is the positive view-space distance along the camera forward axis. The bit
 *   pattern of a positive float, read as an unsigned integer, grows with the value, so
 *   an unsigned atomicMin keeps the nearest fragment. Always go through encodeDepth().
 *
 * Visibility word (64 bit, one per pixel)
 *   [63..32] encodeDepth(viewDepth)
 *   [31]     primitive is a cylinder (otherwise a sphere)
 *   [30]     sub-pixel point fallback (shaded with a constant color)
 *   [29..0]  primitive index
 *   atomicMin on the whole word makes depth and primitive id change together, and
 *   breaks depth ties by id, so the result does not depend on thread scheduling.
 */

#ifndef RASTER_COMMON_RAYCAST_CUH
#define RASTER_COMMON_RAYCAST_CUH

#include <math.h>
#include <string.h>
#include <glm/glm.hpp>

#include "geometry/cylinder/cylinder.h"

#ifdef __CUDACC__
#define RC_HD __host__ __device__ __forceinline__
#else
#define RC_HD inline
#endif

namespace rc {

// ─────────── Types ───────────

/** Primary-ray generator. */
struct RayCamera {
    glm::vec3 position;  ///< World space
    glm::vec3 front;     ///< World space, unit length
    glm::vec3 up;        ///< World space, unit length
    glm::vec3 right;     ///< World space, unit length
    glm::vec3 rayStart;  ///< Camera-space direction through image point (0, 0)
    glm::vec3 dx;        ///< Camera-space direction delta per pixel along x
    glm::vec3 dy;        ///< Camera-space direction delta per pixel along y
    float pxScale;       ///< World size of one pixel at distance 1: 2*tan(fov/2)/height
};

struct Hit {
    float t;           ///< Distance along the ray (closest approach on a miss)
    glm::vec3 normal;  ///< Surface normal, not normalized
    bool valid;        ///< True when the ray hits the primitive in front of the origin
};

// ─────────── Small math helpers ───────────

RC_HD float inverseSqrt(float x)
{
#ifdef __CUDA_ARCH__
    return rsqrtf(x);
#else
    return 1.0f / sqrtf(x);
#endif
}

RC_HD glm::vec3 normalizeFast(const glm::vec3& v) { return v * inverseSqrt(glm::dot(v, v)); }

// ─────────── Rays ───────────

/** Offset of the sample point inside a pixel. */
constexpr float kPixelCenter = 0.5f;

/** World-space unit direction of the ray through the center of pixel (px, py). */
RC_HD glm::vec3 primaryRay(const RayCamera& cam, int px, int py)
{
    const glm::vec3 ray = cam.rayStart + ((float)px + kPixelCenter) * cam.dx
                                       + ((float)py + kPixelCenter) * cam.dy;
    return normalizeFast(ray.x * cam.right + ray.y * cam.up - ray.z * cam.front);
}

/** View depth of the point at distance t along the unit direction rd. */
RC_HD float viewDepth(const RayCamera& cam, const glm::vec3& rd, float t)
{
    return t * glm::dot(rd, cam.front);
}

// ─────────── Sub-pixel radius clamp ───────────

/**
 * Grows the radius so the closest pixel center (at most sqrt(2)/2 px away) still
 * hits primitives thinner than a pixel. Avoids moire holes. Raster and resolve
 * must use the same effective radius.
 */
RC_HD float clampedRadius(float radius, float distance, float pxScale)
{
    return fmaxf(radius, 0.7071f * distance * pxScale);
}

RC_HD float effectiveSphereRadius(const RayCamera& cam, const glm::vec3& center, float radius)
{
    return clampedRadius(radius, glm::length(center - cam.position), cam.pxScale);
}

/** Uses the farther endpoint so the whole tube covers at least half a pixel diagonal. */
RC_HD float effectiveCylinderRadius(const RayCamera& cam, const glm::vec3& pa,
                                    const glm::vec3& pb, float radius)
{
    const float farthest = fmaxf(glm::length(pa - cam.position), glm::length(pb - cam.position));
    return clampedRadius(radius, farthest, cam.pxScale);
}

// ─────────── Intersections ───────────

/** Ray / sphere. rd must be unit length. */
RC_HD Hit intersectSphere(const glm::vec3& ro, const glm::vec3& rd,
                          const glm::vec3& center, float radius)
{
    const glm::vec3 oc = ro - center;
    const float b = glm::dot(oc, rd);
    const float c = glm::dot(oc, oc) - radius * radius;
    const float h = b * b - c;

    Hit hit;
    hit.t = -b - sqrtf(fmaxf(h, 0.0f));
    hit.normal = oc + hit.t * rd;
    hit.valid = h >= 0.0f && hit.t > 0.0f;
    return hit;
}

/** Ray / open cylinder between pa and pb (no caps). rd must be unit length. */
RC_HD Hit intersectCylinder(const glm::vec3& ro, const glm::vec3& rd,
                            const glm::vec3& pa, const glm::vec3& pb, float radius)
{
    const glm::vec3 ba = pb - pa, oc = ro - pa;
    const float baba = glm::dot(ba, ba), bard = glm::dot(ba, rd), baoc = glm::dot(ba, oc);

    const float k2 = fmaf(bard, -bard, baba);
    const float k1 = fmaf(glm::dot(oc, rd), baba, -baoc * bard);
    const float k0 = fmaf(baba, glm::dot(oc, oc), fmaf(-radius * radius, baba, -baoc * baoc));
    const float h = fmaf(k1, k1, -k2 * k0);

    Hit hit;
    hit.t = (-k1 - sqrtf(fmaxf(h, 0.0f))) / k2;
    const float y = fmaf(hit.t, bard, baoc);
    hit.normal = oc + hit.t * rd - ba * y / baba;
    hit.valid = h >= 0.0f && y > 0.0f && y < baba && hit.t > 0.0f;
    return hit;
}

// ─────────── Visibility buffer ───────────

constexpr unsigned long long kEmptyVisibility = ~0ull;
constexpr unsigned int kCylinderBit = 1u << 31;
constexpr unsigned int kPointBit = 1u << 30;
constexpr unsigned int kPrimitiveIndexMask = kPointBit - 1u;

RC_HD unsigned int makePrimitiveId(bool cylinder, bool point, unsigned int index)
{
    return (cylinder ? kCylinderBit : 0u) | (point ? kPointBit : 0u) | (index & kPrimitiveIndexMask);
}

RC_HD bool isCylinderId(unsigned int id) { return (id & kCylinderBit) != 0u; }
RC_HD bool isPointId(unsigned int id) { return (id & kPointBit) != 0u; }
RC_HD unsigned int primitiveIndex(unsigned int id) { return id & kPrimitiveIndexMask; }

/** Monotonic encoding of a positive view depth. */
RC_HD unsigned int encodeDepth(float depth)
{
#ifdef __CUDA_ARCH__
    return __float_as_uint(depth);
#else
    unsigned int bits;
    memcpy(&bits, &depth, sizeof(bits));
    return bits;
#endif
}

RC_HD float decodeDepth(unsigned int bits)
{
#ifdef __CUDA_ARCH__
    return __uint_as_float(bits);
#else
    float depth;
    memcpy(&depth, &bits, sizeof(depth));
    return depth;
#endif
}

RC_HD unsigned long long packVisibility(float depth, unsigned int primitiveId)
{
    return ((unsigned long long)encodeDepth(depth) << 32) | (unsigned long long)primitiveId;
}

RC_HD float visibilityDepth(unsigned long long word) { return decodeDepth((unsigned int)(word >> 32)); }
RC_HD unsigned int visibilityPrimitive(unsigned long long word) { return (unsigned int)word; }

// ─────────── Shading ───────────

constexpr float kDiffuse = 0.9f;
/** Constant mid-range lambert for points, so far points match shaded near spheres. */
constexpr float kPointLambert = 0.7f;

RC_HD glm::vec3 atomColor() { return glm::vec3(0.8f, 0.1f, 0.1f); }
RC_HD glm::vec3 bondColor() { return glm::vec3(0.2f, 0.5f, 0.9f); }
RC_HD glm::vec3 backgroundColor() { return glm::vec3(1.0f, 1.0f, 0.0f); }

RC_HD glm::vec3 shadeLambert(const glm::vec3& base, const glm::vec3& normal, const glm::vec3& rd)
{
    const float lambert = fmaxf(0.0f, glm::dot(normalizeFast(normal), -rd));
    return base * lambert * kDiffuse;
}

RC_HD glm::vec3 shadePoint(const glm::vec3& base) { return base * kPointLambert * kDiffuse; }

/** Color channel in [0,1] to a byte. */
RC_HD unsigned char toByte(float channel) { return (unsigned char)(channel * 255.0f); }

/**
 * Deferred shading of one pixel: decodes its visibility word and rebuilds the hit
 * from the primitive data. Spheres are (center, radius); cylinders index into them.
 */
RC_HD glm::vec3 resolvePixel(const RayCamera& cam, unsigned long long word, int px, int py,
                             const glm::vec4* spheres, const CylinderIndex* cylinders)
{
    if (word == kEmptyVisibility) return backgroundColor();

    const unsigned int id = visibilityPrimitive(word);
    const unsigned int index = primitiveIndex(id);
    const bool cylinder = isCylinderId(id);
    const glm::vec3 base = cylinder ? bondColor() : atomColor();
    if (isPointId(id)) return shadePoint(base);

    const glm::vec3 rd = primaryRay(cam, px, py);
    // The raster pass already established the hit, so only the normal is needed:
    // Hit::valid is ignored to tolerate rounding differences at silhouettes.
    Hit hit;
    if (cylinder) {
        const CylinderIndex bond = cylinders[index];
        const glm::vec3 pa = glm::vec3(spheres[bond.sphereIndexA]);
        const glm::vec3 pb = glm::vec3(spheres[bond.sphereIndexB]);
        hit = intersectCylinder(cam.position, rd, pa, pb,
                                effectiveCylinderRadius(cam, pa, pb, bond.radius));
    } else {
        const glm::vec4 sphere = spheres[index];
        const glm::vec3 center = glm::vec3(sphere);
        hit = intersectSphere(cam.position, rd, center,
                              effectiveSphereRadius(cam, center, sphere.w));
    }
    return shadeLambert(base, hit.normal, rd);
}

}  // namespace rc

#endif  // RASTER_COMMON_RAYCAST_CUH
