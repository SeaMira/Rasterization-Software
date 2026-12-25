/**
 * @file ellipsoids.h
 * @brief The ellipsoids that stand for groups of atoms, far away or while a block is on its way.
 *
 * A sphere per block turns a thin arm of a molecule into a ball. Here every block is cut into a few
 * compact groups, and each is an ellipsoid with the center, the spread and the direction of its atoms.
 *
 * Those of the blocks come first, perBlock for each one in the order of the blocks, so a node with few blocks
 * uses a run of them and stores nothing. The nodes with more blocks have a list of their own, made by
 * joining neighbours.
 *
 * They are computed from the block file and not while it is written: a scene that was prepared before
 * they existed only has to be read once. Scenes prepared in parts keep them in a file next to it.
 */

#ifndef OOC_ELLIPSOIDS_H
#define OOC_ELLIPSOIDS_H

#include <cstdint>
#include <string>
#include <vector>

#include "outofcore/ooc_ellipsoid.cuh"
#include "outofcore/preprocessor.h"

namespace ooc {

/** A node is drawn with at most the ellipsoids of this many blocks. */
constexpr int kEllipsoidBlocksPerNode = 64;
constexpr int kMostEllipsoidsPerBlock = 8;

struct EllipsoidLods {
    struct Node {
        int32_t  offset = -1;     ///< In shapes; -1 for the leaves, which are never drawn this way
        uint32_t count = 0;
        float    outside = 0.0f;  ///< How far its ellipsoids stick out of the box of the node
    };
    int                       perBlock = 0;
    OocEllipsoidFrame         frame{};
    std::vector<OocEllipsoid> shapes;
    std::vector<Node>         nodes;  ///< One per node of the hierarchy
};

/** 1, 2, 4 or 8: the largest that is not more than @p wanted. */
int validEllipsoidsPerBlock(int wanted);

/** Reads the whole block file. False if it cannot be read. */
bool buildEllipsoids(const PreprocessResult& scene, int perBlock, EllipsoidLods& out);

/** Reads them from @p cachePath, or builds them and leaves them there. Without a path they are built every time. */
bool prepareEllipsoids(const PreprocessResult& scene, int perBlock, const std::string& cachePath, EllipsoidLods& out);

/** @param e  Its half axes, perpendicular and in any order. */
OocEllipsoid encodeEllipsoid(const OocEllipsoidFrame& frame, const Ellipsoid& e, const glm::vec3& color);

} // namespace ooc

#endif // OOC_ELLIPSOIDS_H
