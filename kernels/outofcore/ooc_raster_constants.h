/**
 * @file ooc_raster_constants.h
 * @brief Constants of the visibility raster, resolve and HiZ kernels (host + device).
 */

#ifndef OOC_RASTER_CONSTANTS_H
#define OOC_RASTER_CONSTANTS_H

#include <glm/glm.hpp>

#include "common/raycast.cuh"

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
/** Spheres the list holds; the ones that do not fit are drawn as the small ones. */
constexpr unsigned int OOC_NEAR_CAPACITY = 1u << 16;
/** Side in pixels of the tiles that draw them. */
constexpr int OOC_NEAR_TILE = 16;

/**
 * A pixel belongs to a sphere when its center does, half a pixel inside its border. The hundredth is
 * a margin for rounding.
 */
constexpr float OOC_EXACT_BOX_PAD = -0.5f + 0.01f;

/** Uploaded once per frame to the __constant__ block of visibility_ooc.cu. */
struct OocRasterConstants {
    glm::mat4 view;
    glm::mat4 proj;
    rc::RayCamera camera;
    int       screenWidth;
    int       screenHeight;
    int       nearPixels;  ///< Boxes with more pixels go to the list of near spheres.
    /** Pixels added to each side of the exact extent of a sphere before it is rounded outwards to whole
     *  pixels: 1, or OOC_EXACT_BOX_PAD to keep only the pixels whose center can be inside. */
    float     boxPad;
    float     farPlane;  ///< View depth reported where nothing was drawn.
};

#endif // OOC_RASTER_CONSTANTS_H
