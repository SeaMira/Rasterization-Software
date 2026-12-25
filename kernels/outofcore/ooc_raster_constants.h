/**
 * @file ooc_raster_constants.h
 * @brief Constants of the visibility raster, resolve and HiZ kernels (host + device).
 */

#ifndef OOC_RASTER_CONSTANTS_H
#define OOC_RASTER_CONSTANTS_H

#include <glm/glm.hpp>

#include "common/raycast.cuh"
#include "outofcore/ooc_ellipsoid.cuh"
#include "outofcore/ooc_packed_atom.cuh"

/**
 * A sphere that covers many pixels: the raster leaves it here and launchNearRaster() draws it by
 * screen tiles. Ranges are in pixels, first | end << 16.
 */
struct OocNearSphere {
    unsigned int index;    ///< As in the visibility buffer; OOC_NEAR_DRAWN once it gets a pixel
    unsigned int xRange;
    unsigned int yRange;
    float        nearest;  ///< No point of the sphere has a smaller view depth
};
constexpr unsigned int OOC_NEAR_DRAWN = 1u << 31;
/** In OocNearSphere::index: a proxy drawn in the place of a missing block. The position itself has 30 bits. */
constexpr unsigned int OOC_NEAR_STAND_IN = 1u << 30;
/** Spheres the list holds; the ones that do not fit are drawn as the small ones. */
constexpr unsigned int OOC_NEAR_CAPACITY = 1u << 16;
/** Side in pixels of the tiles that draw them. */
constexpr int OOC_NEAR_TILE = 16;

/**
 * Pixels added to each side of a sphere to keep only the pixels whose center can be inside: a pixel
 * belongs to a sphere when its center does, half a pixel inside its border. The rest is for rounding. It was
 * measured (test_raycast) when the ray subtracted two squared distances, which near the border of a sphere of about
 * a pixel is wrong by some ulp / pxScale^2 pixels (pxScale: size of a pixel at distance 1), whatever the distance.
 * intersectSphere() is more exact since then, so this has room to spare; it could be made smaller.
 */
inline float oocExactBoxPad(float pxScale)
{
    constexpr float ulp = 5.96e-8f;
    const float rounding = 0.01f + 2.5f * ulp / (pxScale * pxScale);
    return rounding < 1.5f ? rounding - 0.5f : 1.0f;
}

/** The atoms on the GPU: atom i of a slot is at slot * atomsPerBlock + i. With words it is the compact pool. */
struct OocPool {
    const glm::vec4*          atoms = nullptr;
    const unsigned char*      colors = nullptr;  ///< Entries of the color table
    const unsigned int*       ids = nullptr;     ///< Original indices
    const unsigned long long* words = nullptr;
    const OocPackedBlock*     blocks = nullptr;  ///< One per slot
    const OocAtomKind*        kinds = nullptr;
    unsigned int              atomsPerBlock = 1;
};

/**
 * What is drawn in the place of a group of atoms: the ellipsoids when there are, the spheres otherwise. In the
 * visibility buffer, proxy i has the index first + i.
 */
struct OocProxies {
    const glm::vec4*    spheres = nullptr;
    const unsigned int* info = nullptr;        ///< Colors of the spheres
    const unsigned int* standIn = nullptr;     ///< The sphere of every block
    const OocEllipsoid* ellipsoids = nullptr;  ///< Those of block b are perBlock from b * perBlock
    unsigned int        perBlock = 1;
    unsigned int        first = 0;
    bool                drawStandIns = true;   ///< Draw the ones of a block that is not in the pool yet
};

/** Uploaded once per frame to the __constant__ block of visibility_ooc.cu. */
struct OocRasterConstants {
    glm::mat3 rayView;  ///< From the camera position to the camera space of the rays (see makeRasterConstants)
    glm::mat4 proj;
    rc::RayCamera camera;
    int       screenWidth;
    int       screenHeight;
    int       nearPixels;  ///< Boxes with more pixels go to the list of near spheres.
    /** Pixels added to each side of the exact extent of a sphere before it is rounded outwards to whole
     *  pixels: 1, or oocExactBoxPad() to keep only the pixels whose center can be inside. */
    float     boxPad;
    float     farPlane;  ///< View depth reported where nothing was drawn.
    OocEllipsoidFrame ellipsoidFrame;
};

#endif // OOC_RASTER_CONSTANTS_H
