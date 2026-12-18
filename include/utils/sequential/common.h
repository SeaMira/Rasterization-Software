#ifndef _AUX_SEQUENTIAL_COMMON_H_
#define _AUX_SEQUENTIAL_COMMON_H_

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <iostream>
#include <vector>
#include <cmath>
#include <omp.h>

using Sphere = glm::vec4; ///< Sphere type defined as a 4D vector (x, y, z, radius).


/**
 * @struct BBox3D
 * @brief Represents a 3D bounding box.
 */
struct BBox3D
{
    glm::vec3 mMin;
    glm::vec3 mMax;
};

/**
 * Global component for scene illuminance.
 */
const glm::vec3 lightColor(0.01f, 1.0f, 0.05f);

/**
 * Global component for scene ambient light.
 */
const float diffuseI = 0.9f;

/**
 * @struct ScreenRayCasting
 * @brief Represents a screen ray casting setup.
 * 
 * This struct is used to calculate the ray direction for each pixel on the screen based on the camera's
 * view and projection matrices. It contains the starting point of the ray and the delta direction vectors
 * for the x and y axes.
 */
struct ScreenRayCasting
{
    glm::vec3 rayStart; ///< Starting caster ray in world coordinates.
    glm::vec3 dx; ///< Per pixel delta direction vector for the x-axis.
    glm::vec3 dy; ///< Per pixel delta direction vector for the y-axis.

    /**
     * @brief Constructs a ScreenRayCasting object.
     * 
     * @param fov Field of view in degrees.
     * @param aspectRatio Aspect ratio of the screen (width / height).
     * @param SCR_WIDTH Screen width in pixels.
     * @param SCR_HEIGHT Screen height in pixels.
     * @param right Right camera orientation vector.
     * @param up Up camera orientation vector.
     * @param front Front camera orientation vector.
     * @param view View matrix of the camera.
     */
    ScreenRayCasting(const float& fov, const float& aspectRatio, 
        const int& SCR_WIDTH, const int& SCR_HEIGHT,
        const glm::vec3& right, const glm::vec3& up, const glm::vec3& front,
        const glm::mat4& view)
    {
        float fovRad = glm::radians(fov);
        float fovTan = tan(fovRad * 0.5f);
        float halfFovTan = fovTan * aspectRatio;

        // View-space ray directions for screen corners
        glm::vec3 corner00 = glm::normalize((-1.0f * halfFovTan) * right + (-1.0f * fovTan) * up + front); // bottom-left
        glm::vec3 corner10 = glm::normalize(( 1.0f * halfFovTan) * right + (-1.0f * fovTan) * up + front); // bottom-right
        glm::vec3 corner01 = glm::normalize((-1.0f * halfFovTan) * right + ( 1.0f * fovTan) * up + front); // top-left

        // Transform to world space only once
        glm::vec3 wCorner00 = glm::mat3(view) * corner00;
        glm::vec3 wCorner10 = glm::mat3(view) * corner10;
        glm::vec3 wCorner01 = glm::mat3(view) * corner01;

        // Delta per pixel
        dx = (wCorner10 - wCorner00) / float(SCR_WIDTH);
        dy = (wCorner01 - wCorner00) / float(SCR_HEIGHT);

        rayStart = wCorner00;
    }
};

/**
 * @brief Takes a color represented in three integers and packages it in an unsigned int.
 * 
 * Thought for obtaining a basic shading color for evey sphere pixel.
 * 
 * @param lambertCos
 */
uint32_t vecToColor(glm::vec3 lambertCos);

/**
 * @struct RasterExtras
 * @brief Optional per-primitive output of the draw functions; the default value changes nothing.
 *
 * Colors are 0xAABBGGRR (bytes R,G,B,A) as in scene::SceneData::colors. Buffers share the row
 * order of the framebuffer vector passed to the draw functions.
 */
struct RasterExtras
{
    bool useColor = false;            ///< Shade with colorA/colorB instead of the uniform light color.
    uint32_t colorA = 0;              ///< Sphere color, or color of the half of a cylinder next to end A.
    uint32_t colorB = 0;              ///< Color of the half of a cylinder next to end B.
    bool caps = false;                ///< Cylinders: close the ends with flat discs.
    uint32_t entityId = 0;            ///< Written to entityIds where this primitive wins the depth test.
    uint32_t* entityIds = nullptr;    ///< nullptr unless the auxiliary targets are wanted.
    float* viewDepth = nullptr;       ///< Distance to the camera plane; written with entityIds.
};

/** Lambert shading of an atom color (0xAABBGGRR) to an opaque 0xAARRGGBB pixel. */
inline uint32_t shadeAtomColor(uint32_t abgr, float lambertCos)
{
    const float k = (lambertCos > 0.0f ? lambertCos : 0.0f) * diffuseI;
    const uint32_t r = (uint32_t)((abgr & 0xFFu) * k);
    const uint32_t g = (uint32_t)(((abgr >> 8) & 0xFFu) * k);
    const uint32_t b = (uint32_t)(((abgr >> 16) & 0xFFu) * k);
    return 0xFF000000u | (r << 16) | (g << 8) | b;
}

/** Pixel color of a hit: the original uniform shading unless ex.useColor. */
inline uint32_t shadePixel(const RasterExtras& ex, uint32_t atomColor, float lambertCos)
{
    return ex.useColor ? shadeAtomColor(atomColor, lambertCos)
                       : vecToColor(255 * lambertCos * lightColor * diffuseI);
}

/** Writes the auxiliary outputs of a winning pixel, if they are wanted. */
inline void writeAux(const RasterExtras& ex, int index, float viewDepth)
{
    if (ex.entityIds)
    {
        ex.entityIds[index] = ex.entityId;
        ex.viewDepth[index] = viewDepth;
    }
}

#endif // _AUX_SEQUENTIAL_COMMON_H_