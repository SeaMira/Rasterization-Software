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

/**
 * Ray / sphere. rd must be unit length.
 *
 * The usual discriminant, b*b - (dot(oc, oc) - r*r), subtracts two numbers of the size of the
 * squared distance: far from the camera the float has no digits left for r*r, and edge pixels
 * flip. Here the distance from the center to the ray is computed first, as a vector of the size
 * of the sphere, and compared with the radius (Haines et al., "Precision Improvements for
 * Ray/Sphere Intersection", Ray Tracing Gems, 2019). The normal is built from it for the same reason.
 */
RC_HD Hit intersectSphere(const glm::vec3& ro, const glm::vec3& rd,
                          const glm::vec3& center, float radius)
{
    const glm::vec3 oc = ro - center;
    const float b = glm::dot(oc, rd);
    const glm::vec3 closest = oc - b * rd;  // from the center to the nearest point of the ray
    const float h = radius * radius - glm::dot(closest, closest);
    const float half = sqrtf(fmaxf(h, 0.0f));

    Hit hit;
    hit.t = -b - half;
    hit.normal = closest - half * rd;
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

// ─────────── Cylinder caps ───────────

/**
 * Compile-time switch for the cap test. When false every capped query degrades to the
 * open tube, so callers can strip the feature without touching call sites.
 */
constexpr bool kCylinderCapsEnabled = true;

/**
 * Ray / flat disc. @p normal is the unit outward normal. Only the face looking at the
 * ray counts: an exit through a back face is always preceded by a nearer entry.
 */
RC_HD bool intersectDisc(const glm::vec3& ro, const glm::vec3& rd, const glm::vec3& center,
                         const glm::vec3& normal, float radius, float& t)
{
    const float facing = glm::dot(rd, normal);
    if (facing >= 0.0f) return false;
    t = glm::dot(center - ro, normal) / facing;
    const glm::vec3 offset = ro + t * rd - center;
    return t > 0.0f && glm::dot(offset, offset) <= radius * radius;
}

/** Ray / cylinder closed by a disc at each end. rd must be unit length. */
RC_HD Hit intersectCylinderCapped(const glm::vec3& ro, const glm::vec3& rd,
                                  const glm::vec3& pa, const glm::vec3& pb, float radius)
{
    Hit best = intersectCylinder(ro, rd, pa, pb, radius);
    if (!kCylinderCapsEnabled) return best;

    const glm::vec3 ba = pb - pa;
    const float baba = glm::dot(ba, ba);
    if (!(baba > 1e-20f)) return best;  // degenerate: no axis, no caps
    const glm::vec3 axis = ba * inverseSqrt(baba);

    float t = 0.0f;
    if (intersectDisc(ro, rd, pa, -axis, radius, t) && (!best.valid || t < best.t)) {
        best.t = t;
        best.normal = -axis;
        best.valid = true;
    }
    if (intersectDisc(ro, rd, pb, axis, radius, t) && (!best.valid || t < best.t)) {
        best.t = t;
        best.normal = axis;
        best.valid = true;
    }
    return best;
}

// ─────────── Capsules (native curves of a ray tracer) ───────────

/**
 * Ray / capsule: the tube between pa and pb with a sphere of the same radius at each end.
 * It is what a linear swept sphere is, so the resolve pass can rebuild a hit of OptiX curves.
 * The first entry into the union is the nearest of the three entries.
 */
RC_HD Hit intersectCapsule(const glm::vec3& ro, const glm::vec3& rd,
                           const glm::vec3& pa, const glm::vec3& pb, float radius)
{
    Hit best = intersectCylinder(ro, rd, pa, pb, radius);
    const Hit a = intersectSphere(ro, rd, pa, radius);
    if (a.valid && (!best.valid || a.t < best.t)) best = a;
    const Hit b = intersectSphere(ro, rd, pb, radius);
    if (b.valid && (!best.valid || b.t < best.t)) best = b;
    return best;
}

/** Compile-time selection between the open tube and the capped one (no runtime branch). */
template <bool Caps>
RC_HD Hit intersectCylinderWith(const glm::vec3& ro, const glm::vec3& rd,
                                const glm::vec3& pa, const glm::vec3& pb, float radius)
{
    if constexpr (Caps) return intersectCylinderCapped(ro, rd, pa, pb, radius);
    else return intersectCylinder(ro, rd, pa, pb, radius);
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

/** Per-sphere color 0xAABBGGRR (bytes R,G,B,A) to a [0,1] RGB triple. */
RC_HD glm::vec3 unpackColor(unsigned int rgba)
{
    return glm::vec3((float)(rgba & 0xFFu), (float)((rgba >> 8) & 0xFFu),
                     (float)((rgba >> 16) & 0xFFu)) * (1.0f / 255.0f);
}

/**
 * Primitives found by the native intersection of a ray tracer, which has neither the
 * widening of thin primitives nor flat ends: the hit is rebuilt with the true radius, and
 * a cylinder is a capsule.
 */
struct NativeHits {
    bool spheres = false;
    bool cylinders = false;
};

/**
 * Deferred shading of one pixel: decodes its visibility word and rebuilds the hit
 * from the primitive data. Spheres are (center, radius); cylinders index into them.
 *
 * @param colors  One color per sphere, or null for the uniform atom/bond colors. A
 *                cylinder takes the color of the sphere at its nearer end.
 * @param caps    The cylinders were rasterized with end caps.
 * @param native  Which primitives were hit by native intersection (default: none).
 */
RC_HD glm::vec3 resolvePixel(const RayCamera& cam, unsigned long long word, int px, int py,
                             const glm::vec4* spheres, const CylinderIndex* cylinders,
                             const unsigned int* colors = nullptr, bool caps = false,
                             NativeHits native = NativeHits())
{
    if (word == kEmptyVisibility) return backgroundColor();

    const unsigned int id = visibilityPrimitive(word);
    const unsigned int index = primitiveIndex(id);
    const bool cylinder = isCylinderId(id);

    if (isPointId(id)) {
        // Sub-pixel: no hit to reconstruct, a bond blends both of its colors.
        glm::vec3 base = cylinder ? bondColor() : atomColor();
        if (colors) {
            if (cylinder) {
                const CylinderIndex bond = cylinders[index];
                base = 0.5f * (unpackColor(colors[bond.sphereIndexA]) + unpackColor(colors[bond.sphereIndexB]));
            } else {
                base = unpackColor(colors[index]);
            }
        }
        return shadePoint(base);
    }

    const glm::vec3 rd = primaryRay(cam, px, py);
    // The raster pass already established the hit, so only the normal is needed:
    // Hit::valid is ignored to tolerate rounding differences at silhouettes.
    Hit hit;
    glm::vec3 base;
    if (cylinder) {
        const CylinderIndex bond = cylinders[index];
        const glm::vec3 pa = glm::vec3(spheres[bond.sphereIndexA]);
        const glm::vec3 pb = glm::vec3(spheres[bond.sphereIndexB]);
        if (native.cylinders) {
            hit = intersectCapsule(cam.position, rd, pa, pb, bond.radius);
        } else {
            const float radius = effectiveCylinderRadius(cam, pa, pb, bond.radius);
            hit = caps ? intersectCylinderCapped(cam.position, rd, pa, pb, radius)
                       : intersectCylinder(cam.position, rd, pa, pb, radius);
        }
        if (colors) {
            // Nearer half by projection of the hit on the axis.
            const glm::vec3 ba = pb - pa;
            const float along = glm::dot(cam.position + hit.t * rd - pa, ba);
            base = unpackColor(colors[along < 0.5f * glm::dot(ba, ba) ? bond.sphereIndexA : bond.sphereIndexB]);
        } else {
            base = bondColor();
        }
    } else {
        const glm::vec4 sphere = spheres[index];
        const glm::vec3 center = glm::vec3(sphere);
        hit = intersectSphere(cam.position, rd, center,
                              native.spheres ? sphere.w : effectiveSphereRadius(cam, center, sphere.w));
        base = colors ? unpackColor(colors[index]) : atomColor();
    }
    return shadeLambert(base, hit.normal, rd);
}

}  // namespace rc

#endif  // RASTER_COMMON_RAYCAST_CUH
