/**
 * @file ooc_ellipsoid.cuh
 * @brief The ellipsoid that stands for a group of atoms: how it is stored, its screen extent and its ray test.
 *
 * Callable from host and device, like common/raycast.cuh, so that it can be unit tested on the CPU.
 */

#ifndef OOC_ELLIPSOID_CUH
#define OOC_ELLIPSOID_CUH

#include <glm/glm.hpp>

#include "common/raycast.cuh"

/**
 * 16 bytes: center 3 x 21 bits, rotation 26 (a quaternion without its largest component), half axes
 * 3 x 7 (logarithmic) and color 5:6:5.
 *   w[0]  x 21 | y low 11
 *   w[1]  y high 10 | z 21
 *   w[2]  rotation 26 | axis 2 low 6
 *   w[3]  color 16 | axis 0 7 | axis 1 7 | axis 2 high 1
 */
struct OocEllipsoid {
    unsigned int w[4];
};

/** What turns the numbers of an OocEllipsoid into lengths; the same for the whole scene. */
struct OocEllipsoidFrame {
    glm::vec3 origin;
    float     centerStep;
    float     leastAxis;
};

namespace ooc {

constexpr int   kEllipsoidCenterBits = 21;
constexpr int   kEllipsoidAxisSteps = 127;
constexpr float kEllipsoidAxisLog2 = 0.125f;  ///< An axis is leastAxis * 2^(0.125 q): 4.4 % off at most
constexpr float kInverseSqrt2 = 0.70710678f;

/** Decoded, in world space. The surface is center + the image of the unit sphere by the three half axes. */
struct Ellipsoid {
    glm::vec3 center;
    glm::vec3 axis[3];  ///< Half axes, perpendicular to each other
};

RC_HD glm::vec3 ellipsoidCenter(const OocEllipsoidFrame& frame, const OocEllipsoid& e)
{
    const unsigned int x = e.w[0] & 0x1FFFFFu;
    const unsigned int y = (e.w[0] >> 21) | ((e.w[1] & 0x3FFu) << 11);
    const unsigned int z = (e.w[1] >> 10) & 0x1FFFFFu;
    return frame.origin + frame.centerStep * glm::vec3((float)x, (float)y, (float)z);
}

/** @param leastRadius  No half axis is shorter. */
RC_HD Ellipsoid decodeEllipsoid(const OocEllipsoidFrame& frame, const OocEllipsoid& e, float leastRadius)
{
    // Components in [-1/sqrt(2), 1/sqrt(2)]; the one left out is positive.
    const unsigned int largest = e.w[2] & 3u;
    constexpr float scale = 2.0f * kInverseSqrt2 / 255.0f;
    const float a = (float)((e.w[2] >> 2) & 0xFFu) * scale - kInverseSqrt2;
    const float b = (float)((e.w[2] >> 10) & 0xFFu) * scale - kInverseSqrt2;
    const float c = (float)((e.w[2] >> 18) & 0xFFu) * scale - kInverseSqrt2;
    const float d = sqrtf(fmaxf(0.0f, 1.0f - a * a - b * b - c * c));
    const float x = largest == 0 ? d : a;
    const float y = largest == 1 ? d : (largest == 0 ? a : b);
    const float z = largest == 2 ? d : (largest == 3 ? c : b);
    const float w = largest == 3 ? d : c;
    // Rounded components may add up to more than 1: divide by the length they really have.
    const float s = 2.0f / (x * x + y * y + z * z + w * w);

    const unsigned int q0 = (e.w[3] >> 16) & 0x7Fu;
    const unsigned int q1 = (e.w[3] >> 23) & 0x7Fu;
    const unsigned int q2 = (e.w[2] >> 26) | ((e.w[3] >> 30) << 6);
    const float r0 = fmaxf(leastRadius, frame.leastAxis * exp2f(kEllipsoidAxisLog2 * (float)q0));
    const float r1 = fmaxf(leastRadius, frame.leastAxis * exp2f(kEllipsoidAxisLog2 * (float)q1));
    const float r2 = fmaxf(leastRadius, frame.leastAxis * exp2f(kEllipsoidAxisLog2 * (float)q2));

    Ellipsoid out;
    out.center = ellipsoidCenter(frame, e);
    out.axis[0] = r0 * glm::vec3(1.0f - s * (y * y + z * z), s * (x * y + w * z), s * (x * z - w * y));
    out.axis[1] = r1 * glm::vec3(s * (x * y - w * z), 1.0f - s * (x * x + z * z), s * (y * z + w * x));
    out.axis[2] = r2 * glm::vec3(s * (x * z + w * y), s * (y * z - w * x), 1.0f - s * (x * x + y * y));
    return out;
}

/** As the camera draws it: widened when it is thinner than a pixel. Raster and resolve must both use this. */
RC_HD Ellipsoid drawnEllipsoid(const OocEllipsoidFrame& frame, const OocEllipsoid& e, const rc::RayCamera& cam)
{
    const float distance = glm::length(ellipsoidCenter(frame, e) - cam.position);
    return decodeEllipsoid(frame, e, rc::clampedRadius(0.0f, distance, cam.pxScale));
}

RC_HD glm::vec3 ellipsoidColor(const OocEllipsoid& e)
{
    return glm::vec3((float)(e.w[3] & 31u) / 31.0f, (float)((e.w[3] >> 5) & 63u) / 63.0f,
                     (float)((e.w[3] >> 11) & 31u) / 31.0f);
}

/** How far it reaches from its center along the unit direction @p d. */
RC_HD float ellipsoidReach(const Ellipsoid& e, const glm::vec3& d)
{
    const glm::vec3 p(glm::dot(e.axis[0], d), glm::dot(e.axis[1], d), glm::dot(e.axis[2], d));
    return sqrtf(glm::dot(p, p));
}

/**
 * Ray / ellipsoid, in the space where the ellipsoid is the unit sphere. As in rc::intersectSphere() the distance
 * from the center to the ray comes first; here the direction is not of unit length.
 */
RC_HD rc::Hit intersectEllipsoid(const glm::vec3& ro, const glm::vec3& rd, const Ellipsoid& e)
{
    const glm::vec3 oc = ro - e.center;
    const glm::vec3 inv(1.0f / glm::dot(e.axis[0], e.axis[0]), 1.0f / glm::dot(e.axis[1], e.axis[1]),
                        1.0f / glm::dot(e.axis[2], e.axis[2]));
    const glm::vec3 o = inv * glm::vec3(glm::dot(oc, e.axis[0]), glm::dot(oc, e.axis[1]), glm::dot(oc, e.axis[2]));
    const glm::vec3 d = inv * glm::vec3(glm::dot(rd, e.axis[0]), glm::dot(rd, e.axis[1]), glm::dot(rd, e.axis[2]));
    const float invDd = 1.0f / glm::dot(d, d);
    const float b = glm::dot(o, d) * invDd;
    const glm::vec3 closest = o - b * d;
    const float h = 1.0f - glm::dot(closest, closest);
    const float half = sqrtf(fmaxf(h, 0.0f) * invDd);
    const glm::vec3 n = inv * (closest - half * d);

    rc::Hit hit;
    hit.t = -b - half;
    hit.normal = n.x * e.axis[0] + n.y * e.axis[1] + n.z * e.axis[2];
    hit.valid = h >= 0.0f && hit.t > 0.0f;
    return hit;
}

/**
 * Range of a/zf over an ellipsoid, where a is x or y of the camera space and zf the depth. (ca, cz) is its center;
 * saa, szz and saz are the sums over the half axes of a*a, zf*zf and a*zf. The slope s of a plane through the eye that
 * touches it has (ca - s cz)^2 = saa - 2 s saz + s^2 szz.
 * @return false when it is all behind the camera plane. When it crosses the plane the range is unbounded.
 */
RC_HD bool ellipsoidSlopeRange(float ca, float cz, float saa, float szz, float saz, float& smin, float& smax)
{
    constexpr float unbounded = 1e18f;
    const float a = cz * cz - szz;
    if (cz <= 0.0f && a >= 0.0f) return false;
    if (cz <= 0.0f || a <= 0.0f) {
        smin = -unbounded;
        smax = unbounded;
        return true;
    }
    const float b = ca * cz - saz;
    // b*b - a*(ca*ca - saa) with the fourth powers of the distance already cancelled: a float has no digits for them.
    const float disc = cz * cz * saa - 2.0f * ca * cz * saz + ca * ca * szz - (saa * szz - saz * saz);
    const float root = sqrtf(fmaxf(disc, 0.0f));
    smin = (b - root) / a;
    smax = (b + root) / a;
    return true;
}

/** Slope ranges of an ellipsoid; @p toCamera turns world directions into the camera space of the rays. */
RC_HD bool ellipsoidSlopes(const glm::mat3& toCamera, const glm::vec3& eye, const Ellipsoid& e,
                           float& sxMin, float& sxMax, float& syMin, float& syMax)
{
    const glm::vec3 c = toCamera * (e.center - eye);
    float sxx = 0.0f, syy = 0.0f, szz = 0.0f, sxz = 0.0f, syz = 0.0f;
    for (int i = 0; i < 3; i++) {
        const glm::vec3 v = toCamera * e.axis[i];
        sxx += v.x * v.x;
        syy += v.y * v.y;
        szz += v.z * v.z;
        sxz -= v.x * v.z;  // the depth is -z
        syz -= v.y * v.z;
    }
    return ellipsoidSlopeRange(c.x, -c.z, sxx, szz, sxz, sxMin, sxMax) &&
           ellipsoidSlopeRange(c.y, -c.z, syy, szz, syz, syMin, syMax);
}

}  // namespace ooc

#endif  // OOC_ELLIPSOID_CUH
