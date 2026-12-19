/**
 * @file sphere_slopes.cuh
 * @brief Conservative screen extent of a sphere, shared by the CUDA rasterizers.
 *
 * Sphere: the horizontal extent of its silhouette is given by the two tangent planes that
 * contain the camera's y axis, i.e. by the tangents from the eye to the circle
 * (x, zf) of the same radius. No billboard and no divide by clip.w: a sphere that crosses
 * the camera plane just gets an unbounded side, clamped to the screen edge, instead of
 * flipped or garbage coordinates.
 */

#ifndef COMMON_SPHERE_SLOPES_CUH
#define COMMON_SPHERE_SLOPES_CUH

#include <cuda_runtime.h>
#include <glm/glm.hpp>

namespace rc {

/** Stands in for an unbounded slope; large enough to clamp to the screen, small enough to stay finite. */
constexpr float kUnbounded = 1e18f;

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

/** Slope ranges of a sphere given by its view-space center; false when it is behind the camera. */
__device__ __forceinline__ bool sphereSlopes(const glm::vec3& centerView, float radius, float& sxMin,
                                             float& sxMax, float& syMin, float& syMax)
{
    const float zf = -centerView.z;
    return slopeRange(centerView.x, zf, radius, sxMin, sxMax) &&
           slopeRange(centerView.y, zf, radius, syMin, syMax);
}

}  // namespace rc

#endif
