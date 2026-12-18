/**
 * @file screen_bounds.cuh
 * @brief Conservative screen-space bounds of spheres and cylinders, shared by the classify
 *        pass and the small-entity raster so both always agree.
 *
 * View space looks down -z. A point at view distance zf = -z projects to
 * ndc = P00 * (x / zf) - P20 (and the same for y with P11, P21).
 *
 * Sphere: the horizontal extent of its silhouette is given by the two tangent planes that
 * contain the camera's y axis, i.e. by the tangents from the eye to the circle
 * (x, zf) of the same radius. No billboard and no divide by clip.w: a sphere that crosses
 * the camera plane just gets an unbounded side, clamped to the screen edge, instead of
 * flipped or garbage coordinates.
 */

#ifndef HYBRID_BINNING_SCREEN_BOUNDS_CUH
#define HYBRID_BINNING_SCREEN_BOUNDS_CUH

#include <cuda_runtime.h>
#include <glm/glm.hpp>

#include "hybrid_binning_types.h"

namespace hb {

/** Stands in for an unbounded slope; large enough to clamp to the screen, small enough to stay finite. */
constexpr float kUnbounded = 1e18f;

/** Pixel-space rectangle clamped to the screen; empty when nothing of it is on screen. */
struct ScreenBox {
    float minX, minY, maxX, maxY;
    bool empty;
};

/**
 * Range of x/zf over a sphere whose center is (lc, lz) in the plane of the axis, radius r.
 * @return false when the whole sphere is behind the camera plane.
 */
__device__ __forceinline__ bool slopeRange(float lc, float lz, float r, float& smin, float& smax)
{
    const float l = fabsf(lc);
    const float d2 = l * l + lz * lz - r * r;
    if (d2 <= 0.0f) {  // the eye is inside (or on) the circle: every direction
        smin = -kUnbounded;
        smax = kUnbounded;
        return true;
    }
    if (lz + r <= 0.0f) return false;

    const float root = sqrtf(d2);
    const float den = l * lz + r * root;
    float lo, hi;
    if (lz > r) {
        // Entirely in front of the camera plane: both tangents are finite.
        hi = den / ((lz - r) * (lz + r));
        lo = (l * l - r * r) / den;
    } else {
        // Crosses the camera plane: the side of the center is unbounded.
        hi = kUnbounded;
        lo = den > 0.0f ? (l * l - r * r) / den : -kUnbounded;
    }
    // The formulas assume the center on the positive side.
    if (lc < 0.0f) {
        smin = -hi;
        smax = -lo;
    } else {
        smin = lo;
        smax = hi;
    }
    return true;
}

/** Slopes of a sphere to a pixel rectangle, clamped to the screen. */
__device__ __forceinline__ ScreenBox boxFromSlopes(const HybridConstants& c, float sxMin, float sxMax,
                                                   float syMin, float syMax)
{
    const float w = (float)c.screenWidth, h = (float)c.screenHeight;
    const float p00 = c.proj[0][0], p11 = c.proj[1][1], p20 = c.proj[2][0], p21 = c.proj[2][1];
    ScreenBox box;
    box.minX = fmaxf(0.0f, fmaf(fmaf(p00, sxMin, -p20), 0.5f, 0.5f) * w);
    box.maxX = fminf(w, fmaf(fmaf(p00, sxMax, -p20), 0.5f, 0.5f) * w);
    box.minY = fmaxf(0.0f, fmaf(fmaf(p11, syMin, -p21), 0.5f, 0.5f) * h);
    box.maxY = fminf(h, fmaf(fmaf(p11, syMax, -p21), 0.5f, 0.5f) * h);
    box.empty = !(box.maxX > box.minX && box.maxY > box.minY);
    return box;
}

/** Slope ranges of a sphere given by its view-space center; false when it is behind the camera. */
__device__ __forceinline__ bool sphereSlopes(const glm::vec3& centerView, float radius, float& sxMin,
                                             float& sxMax, float& syMin, float& syMax)
{
    const float zf = -centerView.z;
    return slopeRange(centerView.x, zf, radius, sxMin, sxMax) &&
           slopeRange(centerView.y, zf, radius, syMin, syMax);
}

__device__ __forceinline__ ScreenBox sphereScreenBox(const HybridConstants& c, const glm::vec3& centerView,
                                                     float radius)
{
    float sxMin, sxMax, syMin, syMax;
    if (!sphereSlopes(centerView, radius, sxMin, sxMax, syMin, syMax))
        return ScreenBox{0.0f, 0.0f, 0.0f, 0.0f, true};
    return boxFromSlopes(c, sxMin, sxMax, syMin, syMax);
}

/**
 * Screen quad of a cylinder as four NDC points in loop order.
 *
 * Default (open tube, whole bond in front of the camera): the tight impostor quad of the
 * tube silhouette. Otherwise (caps, which the quad does not cover, a bond crossing the
 * camera plane, or a degenerate quad): the rectangle around the capsule of the bond, the
 * union of the boxes of the spheres of radius r at both ends. A cylinder lies inside its
 * capsule, discs included, and a crossing bond only gets unbounded on the side it needs.
 *
 * @return false when nothing of the cylinder can be on screen.
 */
__device__ __forceinline__ bool cylinderScreenQuad(const HybridConstants& c, const glm::vec3& pa,
                                                   const glm::vec3& pb, float radius, bool caps,
                                                   glm::vec2 quad[4])
{
    const glm::vec4 camA4 = c.view * glm::vec4(pa, 1.0f);
    const glm::vec4 camB4 = c.view * glm::vec4(pb, 1.0f);

    // Both ends must clear the camera plane by more than the tube is wide, which keeps
    // every impostor vertex in front of the camera.
    if (!caps && fminf(-camA4.z, -camB4.z) > 2.0f * radius + 1e-3f) {
        // A is the nearer end.
        const bool swap = camA4.z < camB4.z;
        const glm::vec3 a = glm::vec3(swap ? camB4 : camA4);
        const glm::vec3 b = glm::vec3(swap ? camA4 : camB4);
        const glm::vec3 center = glm::normalize((a + b) * 0.5f);
        const glm::vec3 z = glm::normalize(b - a);
        const glm::vec3 x = glm::normalize(glm::cross(center, z));
        const glm::vec3 y = glm::normalize(glm::cross(x, z));

        const float dA = glm::length(a);
        const float dB = glm::length(b);
        const float sinAngle = __fdividef(radius, dA);
        float angle = asinf(sinAngle);
        const glm::vec3 y1 = y * radius;
        const glm::vec3 x2 = x * radius * __cosf(angle);
        const glm::vec3 y2 = y1 * sinAngle;
        angle = asinf(__fdividef(radius, dB));
        const glm::vec3 x3 = x * (dB - radius) * __tanf(angle);

        const glm::vec4 v1 = c.proj * glm::vec4(a - x2 + y2, 1.0f);
        const glm::vec4 v2 = c.proj * glm::vec4(a + x2 + y2, 1.0f);
        const glm::vec4 v3 = c.proj * glm::vec4(b - x3 + y1, 1.0f);
        const glm::vec4 v4 = c.proj * glm::vec4(b + x3 + y1, 1.0f);

        quad[0] = glm::vec2(__fdividef(v1.x, v1.w), __fdividef(v1.y, v1.w));
        quad[1] = glm::vec2(__fdividef(v2.x, v2.w), __fdividef(v2.y, v2.w));
        quad[2] = glm::vec2(__fdividef(v4.x, v4.w), __fdividef(v4.y, v4.w));
        quad[3] = glm::vec2(__fdividef(v3.x, v3.w), __fdividef(v3.y, v3.w));

        // An axis pointing straight at the camera makes the basis degenerate (NaN).
        bool finite = true;
        for (int i = 0; i < 4; ++i)
            finite = finite && isfinite(quad[i].x) && isfinite(quad[i].y);
        if (finite) return true;
    }

    float axMin, axMax, ayMin, ayMax, bxMin, bxMax, byMin, byMax;
    const bool inA = sphereSlopes(glm::vec3(camA4), radius, axMin, axMax, ayMin, ayMax);
    const bool inB = sphereSlopes(glm::vec3(camB4), radius, bxMin, bxMax, byMin, byMax);
    if (!inA && !inB) return false;
    if (!inA) { axMin = bxMin; axMax = bxMax; ayMin = byMin; ayMax = byMax; }
    else if (inB) {
        axMin = fminf(axMin, bxMin); axMax = fmaxf(axMax, bxMax);
        ayMin = fminf(ayMin, byMin); ayMax = fmaxf(ayMax, byMax);
    }

    const ScreenBox box = boxFromSlopes(c, axMin, axMax, ayMin, ayMax);
    if (box.empty) return false;

    // One pixel and a half of margin: the small raster truncates the corners to integers.
    const float invW = 2.0f / (float)c.screenWidth, invH = 2.0f / (float)c.screenHeight;
    const float x0 = box.minX * invW - 1.0f - 1.5f * invW, x1 = box.maxX * invW - 1.0f + 1.5f * invW;
    const float y0 = box.minY * invH - 1.0f - 1.5f * invH, y1 = box.maxY * invH - 1.0f + 1.5f * invH;
    quad[0] = glm::vec2(x0, y0);
    quad[1] = glm::vec2(x1, y0);
    quad[2] = glm::vec2(x1, y1);
    quad[3] = glm::vec2(x0, y1);
    return true;
}

}  // namespace hb

#endif
