/**
 * @file prefetch.h
 * @brief Which blocks the camera is about to need, computed on the CPU.
 *
 * The GPU asks for a block when it is already missing from the picture, and it arrives some
 * frames later. Extrapolating the motion of the camera tells a little earlier.
 */

#ifndef OOC_PREFETCH_H
#define OOC_PREFETCH_H

#include <cstdint>
#include <vector>
#include <glm/glm.hpp>

#include "outofcore/outofcore_types.h"

namespace ooc {

struct CameraPose {
    glm::vec3 position{0.0f};
    glm::vec3 front{0.0f, 0.0f, -1.0f};
    glm::vec3 up{0.0f, 1.0f, 0.0f};
};

/** Where the camera will be @p frames later if it keeps moving as from @p previous to @p current. */
CameraPose extrapolate(const CameraPose& previous, const CameraPose& current, float frames);

/** @p pose turned @p degrees to its right (0), left (1), up (2) or down (3). */
CameraPose turned(const CameraPose& pose, int side, float degrees);

glm::mat4 viewMatrix(const CameraPose& pose);

/**
 * Appends to @p out the blocks inside the frustum of @p viewProj. Nodes that cover less than
 * @p lodAreaThreshold of the screen are skipped: the GPU draws their LOD proxies (the same rule
 * as computeNodeAreaFraction in outofcore_kernels.cu).
 */
void blocksInView(const std::vector<OocOctreeNode>& nodes,
                  const std::vector<uint32_t>& blockIndexBuffer,
                  const glm::mat4& viewProj,
                  float lodAreaThreshold,
                  std::vector<uint32_t>& out);

} // namespace ooc

#endif // OOC_PREFETCH_H
