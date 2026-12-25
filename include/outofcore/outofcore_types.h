/**
 * @file outofcore_types.h
 * @brief Shared types for the out-of-core octree streaming pipeline.
 *
 * Defines data structures used across CPU preprocessing, GPU kernels,
 * and the runtime streaming manager. Based on the hierarchical view
 * frustum culling (Atomsviewer, Sharma et al. 2004) combined with
 * ray-guided streaming ideas (GigaVoxels, Crassin et al. 2009).
 */

#ifndef OUTOFCORE_TYPES_H
#define OUTOFCORE_TYPES_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <glm/glm.hpp>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif

// Default values (used when no JSON config is loaded)
static constexpr int OOC_DEFAULT_ATOMS_PER_BLOCK       = 512;
static constexpr int OOC_DEFAULT_MAX_OCTREE_DEPTH      = 10;
static constexpr int OOC_DEFAULT_BLOCKS_PER_LEAF       = 4;
static constexpr int OOC_DEFAULT_MAX_BLOCK_POOL_SLOTS  = 2048;
static constexpr int OOC_DEFAULT_MAX_REQUESTS_PER_FRAME = 1024;
static constexpr float OOC_DEFAULT_VISIBILITY_THRESHOLD = 0.01f;
static constexpr int   OOC_DEFAULT_LOD_MAX_ATOMS_PER_NODE = 64;
static constexpr int   OOC_DEFAULT_MAX_VISIBLE_BLOCKS = 1 << 18;  ///< First room of the lists of visible blocks; they grow
static constexpr int   OOC_DEFAULT_IO_THREADS         = 32;     ///< Blocks read from the disk at the same time
static constexpr int   OOC_DEFAULT_READ_TOGETHER      = 8;      ///< Neighbouring blocks that one read may bring
static constexpr float OOC_DEFAULT_LOD_AREA_THRESHOLD = 0.005f; ///< Projected area fraction below which LOD is used

/**
 * Magic number for the binary block file header ("OOCBLKDT").
 */
static constexpr uint64_t OOC_BLOCK_FILE_MAGIC = 0x4F4F43424C4B4454ULL;

/**
 * Block file layout version. Bump it whenever the layout changes: readers refuse
 * other versions, so an old file is rebuilt instead of being misread.
 *   1: per block [aabb, count, atoms]
 *   2: per block [aabb, count, atoms, original atom indices]
 *   3: per block [aabb, count, atoms, original atom indices, color table entries (1 byte each)]
 *   4: a block may be in the compact form of block_codec.h instead; its size is in the metadata
 */
static constexpr uint32_t OOC_BLOCK_FILE_VERSION = 4;

/** The pages of the disk: a block does not touch one more than it needs. */
static constexpr uint64_t OOC_PAGE_BYTES = 4096;

/** Bytes of a block of @p atoms atoms in the block file, in the exact form. The compact one is always smaller. */
constexpr uint64_t oocBlockFileBytes(uint64_t atoms) {
    return 6 * sizeof(float) + sizeof(uint32_t) + atoms * (4 * sizeof(float) + sizeof(uint32_t) + 1);
}

/**
 * Per-atom info word of the lists the rasterizer draws.
 *   bit 31 clear: a streamed atom; the word is its index in the original scene.
 *   bit 31 set:   a LOD proxy standing for many atoms; bits 0..23 are its RGB
 *                 (R in the low byte, like SceneData::colors).
 */
static constexpr uint32_t OOC_INFO_PROXY_BIT   = 0x80000000u;
static constexpr uint32_t OOC_INFO_COLOR_MASK  = 0x00FFFFFFu;
/** The uniform atom color (0.8, 0.1, 0.1) as bytes, for scenes without colors. */
static constexpr uint32_t OOC_DEFAULT_ATOM_RGB = 0x001919CCu;

// ─────────────────── Occlusion method enum ───────────────────

enum class OocOcclusionMethod : int {
    NONE                  = 0,
    PROBABILISTIC         = 1,
    PROBABILISTIC_OVERLAP = 2,
    HIZ                   = 3,
    HIZ_PROBABILISTIC     = 4,
    HIZ_TWO_PHASE         = 5
};

inline OocOcclusionMethod parseOcclusionMethod(const std::string& s) {
    if (s == "probabilistic")         return OocOcclusionMethod::PROBABILISTIC;
    if (s == "probabilistic_overlap") return OocOcclusionMethod::PROBABILISTIC_OVERLAP;
    if (s == "hiz")                   return OocOcclusionMethod::HIZ;
    if (s == "hiz_probabilistic")     return OocOcclusionMethod::HIZ_PROBABILISTIC;
    if (s == "hiz_two_phase")         return OocOcclusionMethod::HIZ_TWO_PHASE;
    return OocOcclusionMethod::NONE;
}

// ─────────────────── Hierarchy builder enum ───────────────────

/** What builds the blocks and the hierarchy over them (outofcore.hierarchy). */
enum class OocHierarchy : int {
    BVH    = 0,  ///< SAH BVH over the atoms; it defines the blocks (default)
    OCTREE = 1   ///< Blocks are runs of the Morton order, grouped by octants (the original builder)
};

inline OocHierarchy parseHierarchy(const std::string& s) {
    return s == "octree" ? OocHierarchy::OCTREE : OocHierarchy::BVH;
}

// ─────────────────── Runtime OOC config (from JSON) ──────────────────

struct OocConfig {
    int   atomsPerBlock       = OOC_DEFAULT_ATOMS_PER_BLOCK;
    int   maxOctreeDepth      = OOC_DEFAULT_MAX_OCTREE_DEPTH;
    int   blocksPerLeaf       = OOC_DEFAULT_BLOCKS_PER_LEAF;
    int   maxBlockPoolSlots   = OOC_DEFAULT_MAX_BLOCK_POOL_SLOTS;
    int   maxVisibleBlocks    = OOC_DEFAULT_MAX_VISIBLE_BLOCKS;  ///< 0: the whole scene
    int   maxRequestsPerFrame = OOC_DEFAULT_MAX_REQUESTS_PER_FRAME;
    int   ioThreads       = OOC_DEFAULT_IO_THREADS;
    bool  compactBlocks       = true;   ///< Blocks in the form of block_codec.h; false: every float as it is
    float visibilityThreshold = OOC_DEFAULT_VISIBILITY_THRESHOLD;
    OocOcclusionMethod occlusionMethod = OocOcclusionMethod::NONE;
    OocHierarchy       hierarchy       = OocHierarchy::BVH;
};

// ─────────────────── Block metadata ───────────────────

struct OocBlockMetadata {
    glm::vec3 aabbMin;
    glm::vec3 aabbMax;
    glm::vec3 center;
    uint32_t  atomCount;
    uint64_t  fileOffset;
    uint32_t  blockId;
    uint32_t  fileBytes;   ///< oocBlockFileBytes(atomCount) if it is in the exact form
};

// The box of a block is 6 contiguous floats in the GPU array of OocBlockMetadata, so with a stride of
// sizeof(OocBlockMetadata) the array can be handed to OptiX as OptixAabb (RT-core culling, one GAS per block).
static_assert(offsetof(OocBlockMetadata, aabbMax) == offsetof(OocBlockMetadata, aabbMin) + 3 * sizeof(float),
              "block box must be 6 contiguous floats");

// ─────────────────── Octree node (GPU-resident) ───────────────────

/**
 * Reduced octree node stored in a linear GPU buffer. Interior nodes
 * contain a childBaseIndex pointing to the first of up to 8 contiguous
 * children. Leaf nodes store a range of block IDs.
 */
struct OocOctreeNode {
    glm::vec3 aabbMin;
    float     lodRadius;       ///< Largest radius of its proxies: they stick out of the box. Set when it goes to the GPU
    glm::vec3 aabbMax;
    int32_t   lodOffset;       ///< Offset into LOD atom buffer (-1 = no LOD)

    int32_t  childBaseIndex;   ///< Index of first child (-1 = leaf)
    uint8_t  childMask;        ///< Bitmask of which of the 8 octants exist
    uint8_t  _reserved[1];
    uint16_t lodCount;         ///< Number of LOD atoms for this node (0 = none)

    int32_t  blockRangeStart;  ///< First block ID in this leaf (valid when leaf)
    int32_t  blockRangeEnd;    ///< Past-the-end block ID in this leaf
};

// ─────────────────── GPU constant buffer ───────────────────

struct OocConstants {
    glm::mat4 view;
    glm::mat4 proj;
    glm::mat4 viewProj;
    glm::vec4 frustumPlanes[6];
    glm::vec3 cameraPos;
    int       screenWidth;
    int       screenHeight;
    float     fov;
    int       totalBlocks;
    int       octreeNodeCount;
    float     visibilityThreshold;
    int       maxPoolSlots;
    int       atomsPerBlock;
    int       occlusionMethod;

    glm::vec3 front;

    float     nearPlane;
    float     farPlane;

    /** LOD rendering: projected area fraction threshold for using LOD atoms. */
    float     lodAreaThreshold;
    int       lodTotalAtoms;     ///< Total atoms in the LOD buffer
};

// ─────────────────── Block file header ───────────────────

struct OocBlockFileHeader {
    uint64_t  magic;
    uint32_t  numBlocks;
    uint32_t  atomsPerBlock;
    glm::vec3 sceneMin;
    uint32_t  version;      ///< OOC_BLOCK_FILE_VERSION
    glm::vec3 sceneMax;
    float     _pad1;
};

// ─────────────────── Depth-sorted block (GPU side) ───────────────────

struct OocBlockDepthInfo {
    uint32_t blockId;
    float    depth;
    float    projectedArea;
    float    screenMinX;
    float    screenMinY;
    float    screenMaxX;
    float    screenMaxY;
    uint32_t atomCount;
    float    minViewDepth;   ///< Closest view depth of the AABB, 0 if it reaches the near plane (HiZ test)
};

#endif // OUTOFCORE_TYPES_H
