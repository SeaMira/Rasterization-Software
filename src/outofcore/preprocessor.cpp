/**
 * @file preprocessor.cpp
 * @brief Full preprocessing pipeline: atom order → blocks → hierarchy.
 *
 * Two builders (OocConfig::hierarchy). The octree one sorts the atoms by Morton code and cuts
 * blocks out of that order. The BVH one splits the atoms with a SAH and the blocks are the
 * leaves of that tree (bvh_builder.cpp).
 *
 * Optimised for very large datasets (500 M – 1 B+ atoms):
 *   • Octree: packed (morton, index) uint64_t avoids a separate index array, and a
 *     4-pass LSB radix sort is O(N). BVH: one uint32 per atom for the order.
 *   • Streaming block-file write: never materialises a full sorted copy
 *     of the atom array (saves 16 GB at 1 B atoms).
 *   • LOD generation uses block boxes (bottom-up merge), so it never
 *     accesses atom data and runs in O(numNodes × maxLodPerNode).
 */

#ifdef _MSC_VER
#define _CRT_SECURE_NO_WARNINGS
#endif

#include "outofcore/preprocessor.h"
#include "outofcore/morton.h"
#include "outofcore/block_file_io.h"
#include "outofcore/bvh_builder.h"
#include "outofcore/octree_builder.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <filesystem>
#include <vector>

namespace ooc {

// ═════════════════════════════════════════════════════════
// Helpers
// ═════════════════════════════════════════════════════════

namespace {

double elapsedMs(std::chrono::steady_clock::time_point t0,
                 std::chrono::steady_clock::time_point t1)
{
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// ─────────────── 4-pass LSB radix sort on upper 32 bits ───────────────
// Sorts an array of uint64_t values by their upper 32 bits (the morton
// code).  The lower 32 bits carry the original atom index and come along
// for the ride.  4 passes × 8-bit digits = 32-bit key.
// After an even number of passes the result is back in `data`.
//
// Memory: requires a temporary buffer of the same size as `data`.

void radixSortByUpper32(uint64_t* data, uint64_t* temp, size_t n)
{
    uint64_t* src = data;
    uint64_t* dst = temp;

    for (int pass = 0; pass < 4; pass++)
    {
        const int shift = pass * 8 + 32;   // +32 → upper half

        // Histogram
        size_t count[256] = {};
        for (size_t i = 0; i < n; i++)
            count[(src[i] >> shift) & 0xFF]++;

        // Prefix sum → write offsets
        size_t offset[256];
        offset[0] = 0;
        for (int b = 1; b < 256; b++)
            offset[b] = offset[b - 1] + count[b - 1];

        // Scatter
        for (size_t i = 0; i < n; i++) {
            uint8_t byte = static_cast<uint8_t>((src[i] >> shift) & 0xFF);
            dst[offset[byte]++] = src[i];
        }

        std::swap(src, dst);
    }
    // After 4 (even) passes: src == data, result is in data. ✓
}

// ─── Streaming block-file writer (avoids full sortedAtoms copy) ───
//
// Gathers each block's atoms on the fly from the *original* (unsorted)
// atom array: order(i) is the original index of the atom at position i, and
// block b holds the positions [b * atomsPerBlock, ...).

/**
 * Orders the atoms of one block along a Morton curve over the block's own extent, so that
 * atoms that are close in the block are close in space (the BVH leaves them unordered).
 */
void sortBlockByMorton(glm::vec4* buf, uint32_t* ids, uint32_t count,
                       std::vector<uint64_t>& keys, std::vector<glm::vec4>& bufTmp, std::vector<uint32_t>& idsTmp)
{
    glm::vec3 lo(1e18f), hi(-1e18f);
    for (uint32_t i = 0; i < count; i++) {
        lo = glm::min(lo, glm::vec3(buf[i]));
        hi = glm::max(hi, glm::vec3(buf[i]));
    }
    const glm::vec3 e = hi - lo;
    const glm::vec3 inv(e.x > 1e-6f ? 1.0f / e.x : 0.0f, e.y > 1e-6f ? 1.0f / e.y : 0.0f, e.z > 1e-6f ? 1.0f / e.z : 0.0f);
    for (uint32_t i = 0; i < count; i++) {
        const glm::vec3 n = (glm::vec3(buf[i]) - lo) * inv;
        keys[i] = (static_cast<uint64_t>(mortonFromNormalized(n.x, n.y, n.z)) << 32) | i;
    }
    std::sort(keys.begin(), keys.begin() + count);
    for (uint32_t i = 0; i < count; i++) {
        const uint32_t from = static_cast<uint32_t>(keys[i] & 0xFFFFFFFFu);
        bufTmp[i] = buf[from];
        idsTmp[i] = ids[from];
    }
    std::copy(bufTmp.begin(), bufTmp.begin() + count, buf);
    std::copy(idsTmp.begin(), idsTmp.begin() + count, ids);
}

template <class Order>
bool writeBlockFileStreaming(
    const std::string& path,
    const glm::vec4*   atoms,        // original unsorted atoms
    Order              order,        // position -> original atom index
    bool               sortInBlock,  // order the atoms inside every block along a Morton curve
    uint32_t           numAtoms,
    glm::vec3          sceneMin,
    glm::vec3          sceneMax,
    int                atomsPerBlock,
    std::vector<OocBlockMetadata>& blocks,
    const uint32_t*    colors,       // optional, original order
    std::vector<uint32_t>& blockRgb) // mean color of each block
{
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) {
        std::cerr << "[OOC] Failed to open block file for writing: " << path << std::endl;
        return false;
    }

    const uint32_t apb = static_cast<uint32_t>(atomsPerBlock);
    const uint32_t numBlocks = (numAtoms + apb - 1) / apb;
    blocks.resize(numBlocks);

    OocBlockFileHeader header{};
    header.magic         = OOC_BLOCK_FILE_MAGIC;
    header.numBlocks     = numBlocks;
    header.atomsPerBlock = apb;
    header.sceneMin      = sceneMin;
    header.sceneMax      = sceneMax;
    header.version       = OOC_BLOCK_FILE_VERSION;
    fwrite(&header, sizeof(header), 1, f);

    // Small reusable gather buffers (atomsPerBlock × 20 B ≈ 10 KB)
    std::vector<glm::vec4> buf(apb), bufTmp(apb);
    std::vector<uint32_t>  ids(apb), idsTmp(apb);
    std::vector<uint64_t>  mortonKeys(apb);
    blockRgb.assign(numBlocks, OOC_DEFAULT_ATOM_RGB);
    uint64_t fileOffset = sizeof(header);

    const uint32_t logInterval = std::max(numBlocks / 20u, 1u);

    for (uint32_t b = 0; b < numBlocks; b++)
    {
        const size_t start = static_cast<size_t>(b) * apb;
        const uint32_t count = std::min(apb, numAtoms - static_cast<uint32_t>(start));

        // Gather atoms from original array via permutation
        glm::vec3 bboxMin(1e18f);
        glm::vec3 bboxMax(-1e18f);
        glm::vec3 centerSum(0.0f);
        uint64_t rgbSum[3] = {0, 0, 0};

        for (uint32_t i = 0; i < count; i++) {
            const uint32_t origIdx = order(start + i);
            buf[i] = atoms[origIdx];
            ids[i] = origIdx;
        }
        if (sortInBlock && count > 1)
            sortBlockByMorton(buf.data(), ids.data(), count, mortonKeys, bufTmp, idsTmp);

        for (uint32_t i = 0; i < count; i++) {
            const uint32_t origIdx = ids[i];
            const glm::vec4 atom = buf[i];
            if (colors) {
                const uint32_t c = colors[origIdx];
                rgbSum[0] += c & 0xFFu;
                rgbSum[1] += (c >> 8) & 0xFFu;
                rgbSum[2] += (c >> 16) & 0xFFu;
            }

            glm::vec3 p(atom);
            float r = atom.w;
            bboxMin = glm::min(bboxMin, p - glm::vec3(r));
            bboxMax = glm::max(bboxMax, p + glm::vec3(r));
            centerSum += p;
        }

        blocks[b].aabbMin    = bboxMin;
        blocks[b].aabbMax    = bboxMax;
        blocks[b].center     = centerSum / static_cast<float>(count);
        blocks[b].atomCount  = count;
        blocks[b].fileOffset = fileOffset;
        blocks[b].blockId    = b;

        fwrite(&bboxMin, sizeof(glm::vec3), 1, f);
        fwrite(&bboxMax, sizeof(glm::vec3), 1, f);
        fwrite(&count,   sizeof(uint32_t),  1, f);
        fwrite(buf.data(), sizeof(glm::vec4), count, f);
        fwrite(ids.data(), sizeof(uint32_t),  count, f);

        if (colors) {
            blockRgb[b] = static_cast<uint32_t>(rgbSum[0] / count) |
                          (static_cast<uint32_t>(rgbSum[1] / count) << 8) |
                          (static_cast<uint32_t>(rgbSum[2] / count) << 16);
        }

        fileOffset += 2 * sizeof(glm::vec3) + sizeof(uint32_t)
                    + static_cast<uint64_t>(count) * (sizeof(glm::vec4) + sizeof(uint32_t));

        if (b % logInterval == 0)
            std::cout << "\r[OOC]   Writing blocks... "
                      << (b * 100 / numBlocks) << "%" << std::flush;
    }

    fclose(f);
    std::cout << "\r[OOC] Wrote " << numBlocks << " blocks to " << path
              << "                    " << std::endl;
    return true;
}

/**
 * A proxy of a block is a sphere of the same projected area as the block. The mean projected
 * area of a convex body is a quarter of its surface; the box of a block is bigger than the
 * atoms inside it, so the area is taken as surface / 6 and scaled by this factor, calibrated
 * on the far views of the 3J3Q capsid (silhouette pixels missing / extra against the full draw).
 */
constexpr float kProxyAreaFactor = 0.8f;

/** Depth of the deepest leaf (the root is 0). Children always come after their parent. */
int hierarchyDepth(const std::vector<OocOctreeNode>& nodes)
{
    std::vector<int> depth(nodes.size(), 0);
    int deepest = 0;
    for (size_t i = 0; i < nodes.size(); i++) {
        deepest = std::max(deepest, depth[i]);
        if (nodes[i].childBaseIndex < 0) continue;
        int child = nodes[i].childBaseIndex;
        for (int bit = 0; bit < 8; bit++)
            if (nodes[i].childMask & (1u << bit)) depth[child++] = depth[i] + 1;
    }
    return deepest;
}

} // anonymous namespace

// ═════════════════════════════════════════════════════════
// Public API
// ═════════════════════════════════════════════════════════

PreprocessResult preprocess(const glm::vec4* atoms,
                            uint32_t numAtoms,
                            const std::string& outputDir,
                            const OocConfig& config,
                            bool verbose,
                            const uint32_t* colors)
{
    PreprocessResult result{};
    std::cout << "[OOC] Preprocessing " << numAtoms << " atoms ("
              << (static_cast<double>(numAtoms) * sizeof(glm::vec4) / (1024.0 * 1024.0))
              << " MiB)..." << std::endl;

    // ── 1. Compute scene AABB + average atom radius ──────────────

    auto tMorton0 = std::chrono::steady_clock::now();

    glm::vec3 sceneMin(1e18f);
    glm::vec3 sceneMax(-1e18f);
    double radiusSum = 0.0;

    for (uint32_t i = 0; i < numAtoms; i++) {
        glm::vec3 p(atoms[i]);
        float r = atoms[i].w;
        sceneMin = glm::min(sceneMin, p - glm::vec3(r));
        sceneMax = glm::max(sceneMax, p + glm::vec3(r));
        radiusSum += static_cast<double>(r);
    }
    float avgAtomRadius = (numAtoms > 0)
        ? static_cast<float>(radiusSum / static_cast<double>(numAtoms))
        : 1.0f;

    glm::vec3 sceneExtent = sceneMax - sceneMin;
    glm::vec3 safeExtent(
        sceneExtent.x > 1e-6f ? sceneExtent.x : 1.0f,
        sceneExtent.y > 1e-6f ? sceneExtent.y : 1.0f,
        sceneExtent.z > 1e-6f ? sceneExtent.z : 1.0f);

    result.sceneMin = sceneMin;
    result.sceneMax = sceneMax;

    std::cout << "[OOC] AABB done.  avgRadius=" << avgAtomRadius << std::endl;

    // ── 2-4. Order the atoms and write the block file ────────────
    // Gathers each block from the original atom array using the permutation, so no
    // full sorted copy of the atoms is ever created.

    const bool useBvh = config.hierarchy == OocHierarchy::BVH;
    std::filesystem::create_directories(outputDir);
    result.blockFilePath = outputDir + "/block_data.bin";
    std::vector<uint32_t> blockRgb;
    BvhOrder bvh;  // BVH only: the order of the atoms and the shape of the binary tree
    double msBlocks = 0.0;
    bool written = false;

    if (useBvh) {
        std::cout << "[OOC] Building the SAH BVH over " << numAtoms << " atoms..." << std::endl;
        bvh = buildBvhOrder(atoms, numAtoms, config.atomsPerBlock);
        auto tOrder1 = std::chrono::steady_clock::now();
        result.metrics.msMortonPipeline = elapsedMs(tMorton0, tOrder1);

        auto tBlocks0 = std::chrono::steady_clock::now();
        written = writeBlockFileStreaming(
            result.blockFilePath, atoms, [&](size_t i) { return bvh.atoms[i]; }, true,
            numAtoms, sceneMin, sceneMax, config.atomsPerBlock, result.blocks, colors, blockRgb);
        msBlocks = elapsedMs(tBlocks0, std::chrono::steady_clock::now());
        { std::vector<uint32_t>().swap(bvh.atoms); }  // no longer needed
    } else {
        // Packed keys: upper 32 bits = morton code, lower 32 bits = original atom index.
        std::cout << "[OOC] Computing Morton codes..." << std::endl;
        std::vector<uint64_t> keys(numAtoms);
        {
            const float invX = 1.0f / safeExtent.x;
            const float invY = 1.0f / safeExtent.y;
            const float invZ = 1.0f / safeExtent.z;
            for (uint32_t i = 0; i < numAtoms; i++) {
                glm::vec3 p(atoms[i]);
                float nx = (p.x - sceneMin.x) * invX;
                float ny = (p.y - sceneMin.y) * invY;
                float nz = (p.z - sceneMin.z) * invZ;
                uint32_t morton = mortonFromNormalized(nx, ny, nz);
                keys[i] = (static_cast<uint64_t>(morton) << 32) | static_cast<uint64_t>(i);
            }
        }

        // Radix sort (O(N), 4 passes on 32-bit key)
        std::cout << "[OOC] Radix sort (" << numAtoms << " keys)..." << std::endl;
        {
            std::vector<uint64_t> temp(numAtoms);   // temporary for radix sort
            radixSortByUpper32(keys.data(), temp.data(), numAtoms);
        }   // `temp` freed here — saves 8 GB at 1 B atoms
        std::cout << "[OOC] Sort complete." << std::endl;
        result.metrics.msMortonPipeline = elapsedMs(tMorton0, std::chrono::steady_clock::now());

        auto tBlocks0 = std::chrono::steady_clock::now();
        written = writeBlockFileStreaming(
            result.blockFilePath, atoms, [&](size_t i) { return static_cast<uint32_t>(keys[i] & 0xFFFFFFFFu); }, false,
            numAtoms, sceneMin, sceneMax, config.atomsPerBlock, result.blocks, colors, blockRgb);
        msBlocks = elapsedMs(tBlocks0, std::chrono::steady_clock::now());
    }
    if (!written) {
        std::cerr << "[OOC] Failed to write block file!" << std::endl;
        return result;
    }
    result.metrics.msBlocksAndFile = msBlocks;

    if (std::filesystem::exists(result.blockFilePath)) {
        std::error_code ec;
        auto sz = std::filesystem::file_size(result.blockFilePath, ec);
        if (!ec)
            result.metrics.blockFileBytes = static_cast<size_t>(sz);
    }

    // ── 5. Build the hierarchy over the blocks ───────────────────
    auto tOct0 = std::chrono::steady_clock::now();
    if (useBvh) {
        result.octreeNodes = buildBvhHierarchy(
            result.blocks.data(), static_cast<uint32_t>(result.blocks.size()), bvh.split,
            config.blocksPerLeaf, result.blockIndexBuffer);
        { std::vector<uint32_t>().swap(bvh.split); }
    } else {
        result.octreeNodes = buildReducedOctree(
            result.blocks.data(),
            static_cast<uint32_t>(result.blocks.size()),
            sceneMin, sceneMax, config.maxOctreeDepth, config.blocksPerLeaf,
            result.blockIndexBuffer,
            verbose);
    }
    auto tOct1 = std::chrono::steady_clock::now();
    result.metrics.msOctreeBuild = elapsedMs(tOct0, tOct1);
    result.treeDepth = hierarchyDepth(result.octreeNodes);

    // ── 6. LOD generation (block based, no atom access) ──────────
    // Bottom-up: leaves build one proxy per block; internal nodes merge their children's
    // proxies and subsample to maxLodPerNode. Only internal nodes keep their proxies (the
    // traversal draws them instead of descending). Total work: O(numNodes × maxLodPerNode).
    {
        const int maxLodPerNode = OOC_DEFAULT_LOD_MAX_ATOMS_PER_NODE;
        auto& nodes  = result.octreeNodes;
        auto& lodBuf = result.lodAtoms;
        auto& lodInfo = result.lodInfo;
        lodBuf.clear();
        lodInfo.clear();

        // A proxy stands for part of the molecule: a position, the screen area it has to
        // cover (as the area of a disc, pi r^2) and the mean color of its block.
        struct Proxy { glm::vec3 pos; float area; uint32_t info; };

        // Drops proxies down to maxLodPerNode, evenly along the list (which is in tree
        // order, so evenly in space). The area of the dropped ones goes to the kept ones.
        auto subsample = [&](std::vector<Proxy>& v) {
            if (static_cast<int>(v.size()) <= maxLodPerNode) return;
            std::vector<Proxy> sub;
            sub.reserve(maxLodPerNode);
            double total = 0.0, kept = 0.0;
            for (const Proxy& p : v) total += p.area;
            const double step = static_cast<double>(v.size()) / maxLodPerNode;
            for (int i = 0; i < maxLodPerNode; i++) {
                sub.push_back(v[static_cast<size_t>(step * i)]);
                kept += sub.back().area;
            }
            const float grow = static_cast<float>(total / kept);
            for (Proxy& p : sub) p.area *= grow;
            v = std::move(sub);
        };

        const size_t numNodes = nodes.size();
        // Per-node LOD candidates (small vectors, max 64 elements each)
        std::vector<std::vector<Proxy>> nodeLod(numNodes);

        // Children come after their parents → walk backwards
        for (int ni = static_cast<int>(numNodes) - 1; ni >= 0; ni--)
        {
            auto& node = nodes[ni];
            node.lodOffset = -1;
            node.lodCount  = 0;

            if (node.childBaseIndex < 0)
            {
                // Leaf: one proxy per block
                for (int32_t b = node.blockRangeStart; b < node.blockRangeEnd; b++) {
                    if (b < 0 || b >= static_cast<int32_t>(result.blockIndexBuffer.size()))
                        continue;
                    uint32_t bid = result.blockIndexBuffer[b];
                    if (bid >= result.blocks.size()) continue;
                    const auto& blk = result.blocks[bid];
                    const glm::vec3 e = blk.aabbMax - blk.aabbMin;
                    const float boxArea = 2.0f * (e.x * e.y + e.y * e.z + e.z * e.x);
                    nodeLod[ni].push_back({blk.center, kProxyAreaFactor * boxArea / 6.0f,
                                           OOC_INFO_PROXY_BIT | (blockRgb[bid] & OOC_INFO_COLOR_MASK)});
                }
                subsample(nodeLod[ni]);
                continue;  // the traversal never draws a leaf's proxies
            }

            // Internal: merge children's LOD sets
            std::vector<Proxy> merged;
            int child = node.childBaseIndex;
            for (int bit = 0; bit < 8; bit++) {
                if (!(node.childMask & (1u << bit))) continue;
                const int ci = child++;
                if (ci < 0 || ci >= static_cast<int>(numNodes)) continue;
                merged.insert(merged.end(), nodeLod[ci].begin(), nodeLod[ci].end());
                // Free child's LOD to reduce peak memory
                { std::vector<Proxy>().swap(nodeLod[ci]); }
            }
            subsample(merged);
            nodeLod[ni] = std::move(merged);

            // Append to flat LOD buffer
            if (!nodeLod[ni].empty()) {
                node.lodOffset = static_cast<int32_t>(lodBuf.size());
                node.lodCount  = static_cast<uint16_t>(
                    std::min(static_cast<int>(nodeLod[ni].size()), 65535));
                for (int i = 0; i < node.lodCount; i++) {
                    const Proxy& p = nodeLod[ni][i];
                    lodBuf.push_back(glm::vec4(p.pos, std::sqrt(p.area / 3.14159265f)));
                    lodInfo.push_back(p.info);
                }
            }
        }

        std::cout << "[OOC] LOD generated: " << lodBuf.size() << " atoms for "
                  << numNodes << " nodes." << std::endl;
    }

    // ── Metrics ──────────────────────────────────────────────────
    result.metrics.blockCount      = static_cast<int>(result.blocks.size());
    result.metrics.octreeNodeCount = static_cast<int>(result.octreeNodes.size());
    result.metrics.hostStructuresBytes =
        result.blocks.size()      * sizeof(OocBlockMetadata) +
        result.octreeNodes.size() * sizeof(OocOctreeNode) +
        result.blockIndexBuffer.size() * sizeof(uint32_t) +
        result.lodAtoms.size()    * (sizeof(glm::vec4) + sizeof(uint32_t));

    std::cout << "[OOC] Hierarchy (" << (useBvh ? "bvh" : "octree") << ") built: " << result.octreeNodes.size()
              << " nodes, " << result.blocks.size() << " blocks, depth " << result.treeDepth << "." << std::endl;
    std::cout << "[OOC] Preprocess timing: " << (useBvh ? "bvh order=" : "morton+sort=")
              << result.metrics.msMortonPipeline << " ms, "
              << "blocks+file=" << result.metrics.msBlocksAndFile << " ms, "
              << "hierarchy=" << result.metrics.msOctreeBuild << " ms" << std::endl;
    std::cout << "[OOC] Host structures (blocks+octree+index+lod): "
              << (result.metrics.hostStructuresBytes / (1024.0 * 1024.0)) << " MiB, "
              << "block file: "
              << (result.metrics.blockFileBytes / (1024.0 * 1024.0)) << " MiB" << std::endl;

    return result;
}

} // namespace ooc
