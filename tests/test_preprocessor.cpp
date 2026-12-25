#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <vector>
#include <glm/glm.hpp>

#include "doctest/doctest.h"
#include "outofcore/block_file_io.h"
#include "outofcore/octree_builder.h"
#include "outofcore/preprocessor.h"
#include "synthetic_atoms.h"
#include "temp_dir.h"

namespace {

constexpr float kEps = 1e-4f;

bool contains(glm::vec3 outerMin, glm::vec3 outerMax, glm::vec3 innerMin, glm::vec3 innerMax) {
    return glm::all(glm::greaterThanEqual(innerMin, outerMin - kEps)) &&
           glm::all(glm::lessThanEqual(innerMax, outerMax + kEps));
}

std::vector<std::array<float, 4>> sortedAtoms(const std::vector<glm::vec4>& atoms) {
    std::vector<std::array<float, 4>> out;
    out.reserve(atoms.size());
    for (const auto& a : atoms) out.push_back({a.x, a.y, a.z, a.w});
    std::sort(out.begin(), out.end());
    return out;
}

struct Scene {
    TempDir dir;
    std::vector<glm::vec4> atoms;
    OocConfig config{.compactBlocks = false};  // the atoms are compared bit by bit
    ooc::PreprocessResult result;

    std::vector<uint32_t> colors;  // Empty unless the test asked for colors.

    // These tests check the octree builder (tests of the BVH are in test_bvh_builder.cpp).
    Scene(uint32_t atomCount, int atomsPerBlock, int blocksPerLeaf, int maxDepth, bool withColors = false)
        : atoms(makeAtoms(atomCount)) {
        config.hierarchy = OocHierarchy::OCTREE;
        config.atomsPerBlock = atomsPerBlock;
        config.blocksPerLeaf = blocksPerLeaf;
        config.maxOctreeDepth = maxDepth;
        if (withColors) {
            // Red for even atoms, blue for odd ones; the alpha byte is set too.
            colors.resize(atomCount);
            for (uint32_t i = 0; i < atomCount; ++i) colors[i] = (i % 2 == 0) ? 0xFF0000FFu : 0xFFFF0000u;
        }
        result = ooc::preprocess(atoms.data(), atomCount, dir.path.string(), config, false,
                                 withColors ? colors.data() : nullptr);
    }
};

// Walks the tree from the root, checking the structural invariants of each node
// and collecting the block ids referenced by leaves.
void walk(const Scene& s, int nodeIdx, int depth,
          std::vector<int>& nodeVisits, std::vector<uint32_t>& leafBlocks) {
    const auto& r = s.result;
    REQUIRE(nodeIdx >= 0);
    REQUIRE(nodeIdx < static_cast<int>(r.octreeNodes.size()));
    nodeVisits[nodeIdx]++;
    const OocOctreeNode& node = r.octreeNodes[nodeIdx];
    CHECK(depth <= s.config.maxOctreeDepth);

    if (node.childBaseIndex < 0) {
        REQUIRE(node.blockRangeStart >= 0);
        REQUIRE(node.blockRangeEnd > node.blockRangeStart);
        REQUIRE(node.blockRangeEnd <= static_cast<int>(r.blockIndexBuffer.size()));
        if (depth < s.config.maxOctreeDepth)
            CHECK(node.blockRangeEnd - node.blockRangeStart <= s.config.blocksPerLeaf);
        for (int i = node.blockRangeStart; i < node.blockRangeEnd; ++i) {
            const uint32_t id = r.blockIndexBuffer[i];
            REQUIRE(id < r.blocks.size());
            leafBlocks.push_back(id);
            CHECK(contains(node.aabbMin, node.aabbMax, r.blocks[id].aabbMin, r.blocks[id].aabbMax));
        }
        return;
    }

    REQUIRE(node.childMask != 0);
    int child = node.childBaseIndex;
    for (int oct = 0; oct < 8; ++oct) {
        if (!(node.childMask & (1u << oct))) continue;
        REQUIRE(child < static_cast<int>(r.octreeNodes.size()));
        CHECK(contains(node.aabbMin, node.aabbMax,
                       r.octreeNodes[child].aabbMin, r.octreeNodes[child].aabbMax));
        walk(s, child, depth + 1, nodeVisits, leafBlocks);
        ++child;
    }
}

void checkTree(const Scene& s) {
    const auto& r = s.result;
    REQUIRE_FALSE(r.octreeNodes.empty());
    std::vector<int> nodeVisits(r.octreeNodes.size(), 0);
    std::vector<uint32_t> leafBlocks;
    walk(s, 0, 0, nodeVisits, leafBlocks);

    CHECK(std::all_of(nodeVisits.begin(), nodeVisits.end(), [](int v) { return v == 1; }));
    std::sort(leafBlocks.begin(), leafBlocks.end());
    REQUIRE(leafBlocks.size() == r.blocks.size());
    for (uint32_t i = 0; i < leafBlocks.size(); ++i) CHECK(leafBlocks[i] == i);
}

} // namespace

TEST_CASE("preprocess splits atoms into ceil(n / atomsPerBlock) blocks") {
    struct { uint32_t atoms; int perBlock; uint32_t blocks; } cases[] = {
        {1000, 64, 16}, {1024, 64, 16}, {1025, 64, 17}, {1, 64, 1}, {63, 64, 1}};
    for (const auto& c : cases) {
        CAPTURE(c.atoms);
        Scene s(c.atoms, c.perBlock, 4, 10);
        REQUIRE(s.result.blocks.size() == c.blocks);
        CHECK(s.result.metrics.blockCount == static_cast<int>(c.blocks));
        uint32_t total = 0;
        for (uint32_t i = 0; i < c.blocks; ++i) {
            const auto& b = s.result.blocks[i];
            CHECK(b.blockId == i);
            CHECK(b.atomCount <= static_cast<uint32_t>(c.perBlock));
            if (i + 1 < c.blocks) CHECK(b.atomCount == static_cast<uint32_t>(c.perBlock));
            total += b.atomCount;
        }
        CHECK(total == c.atoms);
    }
}

TEST_CASE("every atom is in exactly one block and inside that block's AABB") {
    Scene s(3000, 100, 4, 10);
    ooc::BlockFileReader reader;
    REQUIRE(reader.open(s.result.blockFilePath));

    std::vector<glm::vec4> readBack;
    for (const auto& block : s.result.blocks) {
        std::vector<glm::vec4> buffer(block.atomCount);
        REQUIRE(reader.readBlockDirect(block, buffer.data()) == block.atomCount);
        for (const auto& a : buffer) {
            const glm::vec3 p(a);
            CHECK(contains(block.aabbMin, block.aabbMax, p - a.w, p + a.w));
            CHECK(contains(s.result.sceneMin, s.result.sceneMax, p - a.w, p + a.w));
        }
        readBack.insert(readBack.end(), buffer.begin(), buffer.end());
    }
    CHECK(sortedAtoms(readBack) == sortedAtoms(s.atoms));
}

TEST_CASE("the block file keeps the original index of every atom") {
    Scene s(3000, 100, 4, 10);
    ooc::BlockFileReader reader;
    REQUIRE(reader.open(s.result.blockFilePath));

    std::vector<int> seen(s.atoms.size(), 0);
    for (const auto& block : s.result.blocks) {
        std::vector<glm::vec4> buffer(block.atomCount);
        std::vector<uint32_t> ids(block.atomCount);
        REQUIRE(reader.readBlockDirect(block, buffer.data(), ids.data()) == block.atomCount);
        for (uint32_t i = 0; i < block.atomCount; ++i) {
            REQUIRE(ids[i] < s.atoms.size());
            CHECK(buffer[i] == s.atoms[ids[i]]);  // The index recovers the atom exactly.
            seen[ids[i]]++;
        }
    }
    CHECK(std::all_of(seen.begin(), seen.end(), [](int n) { return n == 1; }));
}

TEST_CASE("octree references every block once and parents contain their children") {
    SUBCASE("default-like tree") {
        Scene s(5000, 32, 4, 10);
        CHECK(s.result.octreeNodes.size() > 1);
        checkTree(s);
    }
    SUBCASE("one block per leaf") {
        Scene s(2000, 25, 1, 10);
        checkTree(s);
    }
    SUBCASE("depth limit forces oversized leaves") {
        Scene s(2000, 10, 1, 1);
        checkTree(s);
    }
    SUBCASE("everything fits in the root") {
        Scene s(100, 64, 4, 10);
        CHECK(s.result.octreeNodes.size() == 1);
        checkTree(s);
    }
}

TEST_CASE("LOD ranges stay inside the LOD buffer and respect the per-node cap") {
    Scene s(20000, 16, 4, 10);
    const auto& r = s.result;
    for (const auto& node : r.octreeNodes) {
        if (node.childBaseIndex < 0) {  // the traversal never draws a leaf's proxies
            CHECK(node.lodCount == 0);
            continue;
        }
        REQUIRE(node.lodOffset >= 0);
        CHECK(node.lodCount > 0);
        CHECK(node.lodCount <= OOC_DEFAULT_LOD_MAX_ATOMS_PER_NODE);
        CHECK(static_cast<size_t>(node.lodOffset) + node.lodCount <= r.lodAtoms.size());
    }
}

TEST_CASE("every LOD proxy has an info word, with the mean color of its block") {
    SUBCASE("without colors the proxies use the default atom color") {
        Scene s(5000, 32, 4, 10);
        REQUIRE(s.result.lodInfo.size() == s.result.lodAtoms.size());
        for (uint32_t info : s.result.lodInfo) {
            CHECK((info & OOC_INFO_PROXY_BIT) != 0);
            CHECK((info & OOC_INFO_COLOR_MASK) == OOC_DEFAULT_ATOM_RGB);
        }
    }
    SUBCASE("with colors they take the block mean") {
        Scene s(5000, 32, 4, 10, true);
        REQUIRE(s.result.lodInfo.size() == s.result.lodAtoms.size());
        for (uint32_t info : s.result.lodInfo) {
            CHECK((info & OOC_INFO_PROXY_BIT) != 0);
            const uint32_t r = info & 0xFFu, g = (info >> 8) & 0xFFu, b = (info >> 16) & 0xFFu;
            CHECK(g == 0);
            // Half the atoms are pure red and half pure blue: a mean of both, never pure.
            CHECK(r + b >= 200);
            CHECK(r + b <= 255);
        }
    }
}

TEST_CASE("preprocess metrics describe the produced data") {
    Scene s(1000, 64, 4, 10);
    const auto& r = s.result;
    CHECK(r.metrics.octreeNodeCount == static_cast<int>(r.octreeNodes.size()));
    CHECK(r.metrics.blockFileBytes == std::filesystem::file_size(r.blockFilePath));
}

TEST_CASE("the depth of the tree is the depth of its deepest leaf") {
    Scene s(5000, 32, 1, 10);
    // Walk by parent links: children come after their parent.
    std::vector<int> depth(s.result.octreeNodes.size(), 0);
    int deepest = 0;
    for (size_t i = 0; i < s.result.octreeNodes.size(); ++i) {
        const auto& node = s.result.octreeNodes[i];
        deepest = std::max(deepest, depth[i]);
        int child = node.childBaseIndex;
        for (int bit = 0; bit < 8 && node.childBaseIndex >= 0; ++bit)
            if (node.childMask & (1u << bit)) depth[child++] = depth[i] + 1;
    }
    CHECK(s.result.treeDepth == deepest);
    CHECK(s.result.treeDepth <= s.config.maxOctreeDepth);
}

TEST_CASE("buildReducedOctree with no blocks returns no nodes") {
    std::vector<uint32_t> indices;
    const auto nodes = ooc::buildReducedOctree(nullptr, 0, glm::vec3(0), glm::vec3(1), 8, 4, indices);
    CHECK(nodes.empty());
}
