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
#include "outofcore/block_codec.h"
#include "outofcore/block_file_io.h"
#include "outofcore/bvh_builder.h"
#include "outofcore/color_table.h"
#include "outofcore/hierarchy_levels.h"
#include "outofcore/octree_builder.h"
#include "outofcore/parallel_for.h"
#include "preprocess_internal.h"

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

/**
 * Orders the atoms of one block along a Morton curve over the block's own extent, so that
 * atoms that are close in the block are close in space (the BVH leaves them unordered).
 */
void sortBlockByMorton(glm::vec4* buf, uint32_t* from, uint32_t count,
                       std::vector<uint64_t>& keys, std::vector<glm::vec4>& bufTmp, std::vector<uint32_t>& fromTmp)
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
        const uint32_t k = static_cast<uint32_t>(keys[i] & 0xFFFFFFFFu);
        bufTmp[i] = buf[k];
        fromTmp[i] = from[k];
    }
    std::copy(bufTmp.begin(), bufTmp.begin() + count, buf);
    std::copy(fromTmp.begin(), fromTmp.begin() + count, from);
}

/**
 * A proxy of a block is a sphere of the same projected area as the block. The mean projected
 * area of a convex body is a quarter of its surface; the box of a block is bigger than the
 * atoms inside it, so the area is taken as surface / 6 and scaled by this factor, calibrated
 * on the far views of the 3J3Q capsid (silhouette pixels missing / extra against the full draw).
 */
constexpr float kProxyAreaFactor = 0.8f;

} // anonymous namespace

namespace detail {

// ─────────────────── Block file ───────────────────

BlockWriter::~BlockWriter()
{
    if (m_file) fclose(m_file);
}

bool BlockWriter::open(const std::string& path, int atomsPerBlock, bool compact)
{
    m_file = fopen(path.c_str(), "wb");
    if (!m_file) {
        std::cerr << "[OOC] Failed to open block file for writing: " << path << std::endl;
        return false;
    }
    m_atomsPerBlock = static_cast<uint32_t>(atomsPerBlock);
    m_compact = compact;
    m_numBlocks = 0;
    m_offset = sizeof(OocBlockFileHeader);
    const OocBlockFileHeader empty{};  // close() writes the real one
    return fwrite(&empty, sizeof(empty), 1, m_file) == 1;
}

bool BlockWriter::append(const AtomView& view, const std::function<uint32_t(size_t)>& order, uint32_t count,
                         bool sortInBlock, std::vector<OocBlockMetadata>& blocks, std::vector<uint32_t>& blockRgb)
{
    constexpr uint32_t kBatch = 4096;  // blocks gathered in memory before each write
    const uint32_t apb = m_atomsPerBlock;
    const uint32_t numBlocks = static_cast<uint32_t>((static_cast<uint64_t>(count) + apb - 1) / apb);
    const uint64_t fullBytes = oocBlockFileBytes(apb);
    const size_t firstMeta = blocks.size();
    blocks.resize(firstMeta + numBlocks);
    blockRgb.resize(firstMeta + numBlocks, OOC_DEFAULT_ATOM_RGB);

    std::vector<unsigned char> buffer(static_cast<size_t>(std::min(kBatch, numBlocks) * fullBytes));
    std::vector<unsigned char> packed;  // the blocks of the batch where they go in the file
    for (uint32_t first = 0; first < numBlocks; first += kBatch) {
        const uint32_t batch = std::min(kBatch, numBlocks - first);
        parallelChunks(batch, chunksFor(batch, 16), [&](int, size_t i0, size_t i1) {
            std::vector<glm::vec4> buf(apb), bufTmp(apb);
            std::vector<uint32_t>  from(apb), fromTmp(apb);
            std::vector<uint64_t>  keys(apb);
            std::vector<uint8_t>   colors(apb);
            for (size_t i = i0; i < i1; i++) {
                const size_t start = (first + i) * apb;
                const uint32_t n = static_cast<uint32_t>(std::min<size_t>(apb, count - start));
                const auto idOf = [&view](uint32_t f) { return view.ids ? view.ids[f] : f; };
                const auto gather = [&] {
                    for (uint32_t k = 0; k < n; k++) {
                        buf[k] = view.atoms[from[k]];
                        colors[k] = view.colors ? view.colors[from[k]] : uint8_t(0);
                    }
                };
                for (uint32_t k = 0; k < n; k++) from[k] = order(start + k);
                bool compact = m_compact;
                if (compact) {
                    std::sort(from.begin(), from.begin() + n, [&](uint32_t a, uint32_t b) { return idOf(a) < idOf(b); });
                    gather();
                    compact = roundForCodec(buf.data(), colors.data(), n);
                }
                if (!compact) {
                    for (uint32_t k = 0; k < n; k++) from[k] = order(start + k);
                    gather();
                    if (sortInBlock && n > 1) {
                        sortBlockByMorton(buf.data(), from.data(), n, keys, bufTmp, fromTmp);
                        gather();  // the colors too
                    }
                }

                OocBlockMetadata& block = blocks[firstMeta + first + i];
                glm::vec3 lo(1e18f), hi(-1e18f), sum(0.0f);
                for (uint32_t k = 0; k < n; k++) {
                    const glm::vec3 p(buf[k]);
                    lo = glm::min(lo, p - glm::vec3(buf[k].w));
                    hi = glm::max(hi, p + glm::vec3(buf[k].w));
                    sum += p;
                }
                block.aabbMin    = lo;
                block.aabbMax    = hi;
                block.center     = sum / static_cast<float>(n);
                block.atomCount  = n;
                block.blockId    = m_numBlocks + first + static_cast<uint32_t>(i);

                for (uint32_t k = 0; k < n; k++) fromTmp[k] = idOf(from[k]);
                unsigned char* out = buffer.data() + i * fullBytes;
                const size_t exactBytes = static_cast<size_t>(oocBlockFileBytes(n));
                size_t bytes = compact ? encodeBlock(buf.data(), fromTmp.data(), colors.data(), n, out, exactBytes - 1) : 0;
                if (bytes == 0) {
                    auto put = [&out](const void* data, size_t size) { std::memcpy(out, data, size); out += size; };
                    put(&lo, sizeof(lo));
                    put(&hi, sizeof(hi));
                    put(&n, sizeof(n));
                    put(buf.data(), n * sizeof(glm::vec4));
                    put(fromTmp.data(), n * sizeof(uint32_t));
                    put(colors.data(), n);
                    bytes = exactBytes;
                }
                block.fileBytes = static_cast<uint32_t>(bytes);

                uint64_t rgb[3] = {0, 0, 0};
                for (uint32_t k = 0; view.colors && k < n; k++) {
                    const uint32_t c = view.palette[colors[k]];
                    rgb[0] += c & 0xFFu;
                    rgb[1] += (c >> 8) & 0xFFu;
                    rgb[2] += (c >> 16) & 0xFFu;
                }
                if (view.colors)
                    blockRgb[firstMeta + first + i] = static_cast<uint32_t>(rgb[0] / n) |
                                                      (static_cast<uint32_t>(rgb[1] / n) << 8) |
                                                      (static_cast<uint32_t>(rgb[2] / n) << 16);
            }
        });
        const OocBlockMetadata* metas = blocks.data() + firstMeta + first;
        uint64_t end = m_offset;
        for (uint32_t i = 0; i < batch; i++) {
            OocBlockMetadata& block = blocks[firstMeta + first + i];
            if (m_compact) {
                const uint64_t skip = (OOC_PAGE_BYTES - end % OOC_PAGE_BYTES) % OOC_PAGE_BYTES;
                const auto pages = [&block](uint64_t at) {
                    return (at % OOC_PAGE_BYTES + block.fileBytes + OOC_PAGE_BYTES - 1) / OOC_PAGE_BYTES;
                };
                if (pages(end + skip) < pages(end)) end += skip;
            }
            block.fileOffset = end;
            end += block.fileBytes;
        }
        const uint64_t bytes = end - m_offset;
        packed.assign(static_cast<size_t>(bytes), 0);
        parallelChunks(batch, chunksFor(batch, 16), [&](int, size_t i0, size_t i1) {
            for (size_t i = i0; i < i1; i++)
                std::memcpy(packed.data() + (metas[i].fileOffset - m_offset), buffer.data() + i * fullBytes, metas[i].fileBytes);
        });
        if (fwrite(packed.data(), 1, static_cast<size_t>(bytes), m_file) != bytes) {
            std::cerr << "[OOC] Could not write the block file (is the disk full?)" << std::endl;
            return false;
        }
        m_offset += bytes;
    }
    m_numBlocks += numBlocks;
    return true;
}

bool BlockWriter::close(const glm::vec3& sceneMin, const glm::vec3& sceneMax)
{
    OocBlockFileHeader header{};
    header.magic         = OOC_BLOCK_FILE_MAGIC;
    header.numBlocks     = m_numBlocks;
    header.atomsPerBlock = m_atomsPerBlock;
    header.sceneMin      = sceneMin;
    header.sceneMax      = sceneMax;
    header.version       = OOC_BLOCK_FILE_VERSION;
    bool ok = fseek(m_file, 0, SEEK_SET) == 0 && fwrite(&header, sizeof(header), 1, m_file) == 1;
    ok = fclose(m_file) == 0 && ok;
    m_file = nullptr;
    return ok;
}

// ─────────────────── LOD proxies ───────────────────

void subsampleProxies(std::vector<Proxy>& v)
{
    constexpr int most = OOC_DEFAULT_LOD_MAX_ATOMS_PER_NODE;
    if (static_cast<int>(v.size()) <= most) return;
    // Evenly along the list, which is in tree order, so evenly in space.
    std::vector<Proxy> sub;
    sub.reserve(most);
    double total = 0.0, kept = 0.0;
    for (const Proxy& p : v) total += p.area;
    const double step = static_cast<double>(v.size()) / most;
    for (int i = 0; i < most; i++) {
        sub.push_back(v[static_cast<size_t>(step * i)]);
        kept += sub.back().area;
    }
    const float grow = static_cast<float>(total / kept);
    for (Proxy& p : sub) p.area *= grow;
    v = std::move(sub);
}

void storeProxies(OocOctreeNode& node, const std::vector<Proxy>& proxies,
                  std::vector<glm::vec4>& lodAtoms, std::vector<uint32_t>& lodInfo)
{
    node.lodOffset = -1;
    node.lodCount  = 0;
    if (proxies.empty()) return;
    node.lodOffset = static_cast<int32_t>(lodAtoms.size());
    node.lodCount  = static_cast<uint16_t>(proxies.size());
    for (const Proxy& p : proxies) {
        lodAtoms.push_back(glm::vec4(p.pos, std::sqrt(p.area / 3.14159265f)));
        lodInfo.push_back(p.info);
    }
}

std::vector<Proxy> buildProxies(PreprocessResult& result, const std::vector<uint32_t>& blockRgb)
{
    auto& nodes = result.octreeNodes;
    result.lodAtoms.clear();
    result.lodInfo.clear();
    if (nodes.empty()) return {};
    std::vector<std::vector<Proxy>> nodeLod(nodes.size());  // small vectors, freed once merged

    // Children come after their parents: walk backwards.
    for (size_t ni = nodes.size(); ni-- > 0;) {
        OocOctreeNode& node = nodes[ni];
        node.lodOffset = -1;
        node.lodCount  = 0;
        std::vector<Proxy>& lod = nodeLod[ni];
        if (node.childBaseIndex < 0) {
            // A leaf: one proxy per block. It is not stored, the traversal never draws it.
            for (int32_t b = node.blockRangeStart; b < node.blockRangeEnd; b++) {
                const uint32_t bid = result.blockIndexBuffer[static_cast<size_t>(b)];
                const OocBlockMetadata& block = result.blocks[bid];
                const glm::vec3 e = block.aabbMax - block.aabbMin;
                const float boxArea = 2.0f * (e.x * e.y + e.y * e.z + e.z * e.x);
                lod.push_back({block.center, kProxyAreaFactor * boxArea / 6.0f,
                               OOC_INFO_PROXY_BIT | (blockRgb[bid] & OOC_INFO_COLOR_MASK)});
            }
            subsampleProxies(lod);
            continue;
        }
        int child = node.childBaseIndex;
        for (int bit = 0; bit < 8; bit++) {
            if (!(node.childMask & (1u << bit))) continue;
            std::vector<Proxy>& from = nodeLod[static_cast<size_t>(child++)];
            lod.insert(lod.end(), from.begin(), from.end());
            std::vector<Proxy>().swap(from);
        }
        subsampleProxies(lod);
        storeProxies(node, lod, result.lodAtoms, result.lodInfo);
    }
    return std::move(nodeLod[0]);
}

int hierarchyDepth(const std::vector<OocOctreeNode>& nodes)
{
    return std::max(static_cast<int>(nodesPerLevel(nodes).size()) - 1, 0);
}

void measure(PreprocessResult& result)
{
    result.metrics.blockCount      = static_cast<int>(result.blocks.size());
    result.metrics.octreeNodeCount = static_cast<int>(result.octreeNodes.size());
    result.metrics.hostStructuresBytes =
        result.blocks.size()      * sizeof(OocBlockMetadata) +
        result.octreeNodes.size() * sizeof(OocOctreeNode) +
        result.blockIndexBuffer.size() * sizeof(uint32_t) +
        result.lodAtoms.size()    * (sizeof(glm::vec4) + sizeof(uint32_t));
}

} // namespace detail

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
    const ColorTable table = makeColorTable(colors, numAtoms);
    if (!table.exact) std::cerr << "[OOC] more than 256 colors: they are rounded." << std::endl;
    result.palette = table.palette;
    const detail::AtomView view{atoms, nullptr, table.empty() ? nullptr : table.index.data(), table.palette.data()};
    detail::BlockWriter writer;
    auto writeBlocks = [&](const std::function<uint32_t(size_t)>& order, bool sortInBlock) {
        return writer.open(result.blockFilePath, config.atomsPerBlock, config.compactBlocks) &&
               writer.append(view, order, numAtoms, sortInBlock, result.blocks, blockRgb) &&
               writer.close(sceneMin, sceneMax);
    };
    BvhOrder bvh;  // BVH only: the order of the atoms and the shape of the binary tree
    double msBlocks = 0.0;
    bool written = false;

    if (useBvh) {
        std::cout << "[OOC] Building the SAH BVH over " << numAtoms << " atoms..." << std::endl;
        bvh = buildBvhOrder(atoms, numAtoms, config.atomsPerBlock);
        auto tOrder1 = std::chrono::steady_clock::now();
        result.metrics.msMortonPipeline = elapsedMs(tMorton0, tOrder1);

        auto tBlocks0 = std::chrono::steady_clock::now();
        written = writeBlocks([&](size_t i) { return bvh.atoms[i]; }, true);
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
        written = writeBlocks([&](size_t i) { return static_cast<uint32_t>(keys[i] & 0xFFFFFFFFu); }, false);
        msBlocks = elapsedMs(tBlocks0, std::chrono::steady_clock::now());
    }
    if (!written) {
        std::cerr << "[OOC] Failed to write block file!" << std::endl;
        return result;
    }
    result.metrics.msBlocksAndFile = msBlocks;

    result.metrics.blockFileBytes = static_cast<size_t>(writer.bytes());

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
    result.treeDepth = detail::hierarchyDepth(result.octreeNodes);

    // ── 6. LOD proxies (from the blocks, no atom access) ─────────
    detail::buildProxies(result, blockRgb);
    std::cout << "[OOC] LOD generated: " << result.lodAtoms.size() << " atoms for "
              << result.octreeNodes.size() << " nodes." << std::endl;
    detail::measure(result);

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
