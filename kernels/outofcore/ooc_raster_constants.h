/**
 * @file ooc_raster_constants.h
 * @brief Constants of the visibility raster, resolve and HiZ kernels (host + device).
 */

#ifndef OOC_RASTER_CONSTANTS_H
#define OOC_RASTER_CONSTANTS_H

#include <glm/glm.hpp>

#include "common/raycast.cuh"

/** Uploaded once per frame to the __constant__ block of visibility_ooc.cu. */
struct OocRasterConstants {
    glm::mat4 view;
    glm::mat4 proj;
    rc::RayCamera camera;
    int       screenWidth;
    int       screenHeight;
    float     nearPlane;
    float     farPlane;  ///< View depth reported where nothing was drawn.
};

#endif // OOC_RASTER_CONSTANTS_H
