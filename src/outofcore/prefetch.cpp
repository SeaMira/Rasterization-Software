#include "outofcore/prefetch.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <glm/gtc/matrix_transform.hpp>

namespace ooc {

namespace {

enum class Visibility { Outside, Proxies, Blocks };

/** Frustum and area test of a box from its 8 corners in clip space. */
Visibility classify(const OocOctreeNode& node, const glm::mat4& viewProj, float lodAreaThreshold)
{
    unsigned int outsideAll = 0x1Fu;  // left, right, bottom, top, behind
    bool behind = false;
    glm::vec2 lo(FLT_MAX), hi(-FLT_MAX);
    for (int i = 0; i < 8; i++) {
        const glm::vec4 corner((i & 1) ? node.aabbMax.x : node.aabbMin.x,
                               (i & 2) ? node.aabbMax.y : node.aabbMin.y,
                               (i & 4) ? node.aabbMax.z : node.aabbMin.z, 1.0f);
        const glm::vec4 c = viewProj * corner;
        outsideAll &= (c.x < -c.w ? 1u : 0u) | (c.x > c.w ? 2u : 0u) | (c.y < -c.w ? 4u : 0u) |
                      (c.y > c.w ? 8u : 0u) | (c.w <= 0.0f ? 16u : 0u);
        if (c.w <= 0.1f) {
            behind = true;
            continue;
        }
        const glm::vec2 p = glm::vec2(c) / c.w;  // not clamped, as in computeNodeAreaFraction()
        lo = glm::min(lo, p);
        hi = glm::max(hi, p);
    }
    if (outsideAll) return Visibility::Outside;
    if (node.childBaseIndex < 0 || node.lodCount == 0 || behind) return Visibility::Blocks;
    const glm::vec2 size = (hi - lo) * 0.5f;
    return size.x * size.y < lodAreaThreshold ? Visibility::Proxies : Visibility::Blocks;
}

} // namespace

CameraPose extrapolate(const CameraPose& previous, const CameraPose& current, float frames)
{
    CameraPose next;
    next.position = current.position + frames * (current.position - previous.position);
    next.front = current.front + frames * (current.front - previous.front);
    next.up = current.up + frames * (current.up - previous.up);
    // A very fast turn may cancel the direction out: then the current one is the best guess.
    if (glm::length(next.front) < 1e-3f || glm::length(glm::cross(next.front, next.up)) < 1e-3f) {
        next.front = current.front;
        next.up = current.up;
    }
    next.front = glm::normalize(next.front);
    return next;
}

CameraPose turned(const CameraPose& pose, int side, float degrees)
{
    const glm::vec3 right = glm::normalize(glm::cross(pose.front, pose.up));
    const glm::vec3 up = glm::cross(right, pose.front);
    const glm::vec3 to = side == 0 ? right : side == 1 ? -right : side == 2 ? up : -up;
    const float angle = glm::radians(degrees);
    CameraPose next = pose;
    next.front = glm::normalize(std::cos(angle) * pose.front + std::sin(angle) * to);
    // Turning up or down moves the up direction too, or it would end parallel to the front.
    next.up = side < 2 ? up : glm::normalize(glm::cross(right, next.front));
    return next;
}

glm::mat4 viewMatrix(const CameraPose& pose)
{
    return glm::lookAt(pose.position, pose.position + pose.front, pose.up);
}

void blocksInView(const std::vector<OocOctreeNode>& nodes, const std::vector<uint32_t>& blockIndexBuffer,
                  const glm::mat4& viewProj, float lodAreaThreshold, std::vector<uint32_t>& out)
{
    if (nodes.empty()) return;
    std::vector<int> stack{0};
    while (!stack.empty()) {
        const OocOctreeNode& node = nodes[static_cast<size_t>(stack.back())];
        stack.pop_back();
        if (classify(node, viewProj, lodAreaThreshold) != Visibility::Blocks) continue;
        if (node.childBaseIndex < 0) {
            for (int i = node.blockRangeStart; i < node.blockRangeEnd; i++)
                out.push_back(blockIndexBuffer[static_cast<size_t>(i)]);
            continue;
        }
        int child = node.childBaseIndex;
        for (int bit = 0; bit < 8; bit++)
            if (node.childMask & (1u << bit)) stack.push_back(child++);
    }
}

} // namespace ooc
