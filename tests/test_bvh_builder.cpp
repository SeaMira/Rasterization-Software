#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <vector>
#include <glm/glm.hpp>

#include "doctest/doctest.h"
#include "outofcore/block_file_io.h"
#include "outofcore/bvh_builder.h"
#include "outofcore/preprocessor.h"
#include "synthetic_atoms.h"
#include "temp_dir.h"

namespace {

constexpr float kEps = 1e-4f;

bool contains(glm::vec3 outerMin, glm::vec3 outerMax, glm::vec3 innerMin, glm::vec3 innerMax) {
    return glm::all(glm::greaterThanEqual(innerMin, outerMin - kEps)) &&
           glm::all(glm::lessThanEqual(innerMax, outerMax + kEps));
}

struct BvhScene {
    TempDir dir;
    std::vector<glm::vec4> atoms;
    OocConfig config;
    ooc::PreprocessResult result;

    BvhScene(std::vector<glm::vec4> a, int atomsPerBlock, int blocksPerLeaf = 4) : atoms(std::move(a)) {
        config.hierarchy = OocHierarchy::BVH;
        config.compactBlocks = false;  // the atoms are compared bit by bit
        config.atomsPerBlock = atomsPerBlock;
        config.blocksPerLeaf = blocksPerLeaf;
        result = ooc::preprocess(atoms.data(), static_cast<uint32_t>(atoms.size()), dir.path.string(), config);
    }
};

// Walks the hierarchy from the root: children inside parents, every node once, every block in one
// leaf, children contiguous with the low bits of the mask set. Returns the depth of the deepest leaf.
int walk(const BvhScene& s, int nodeIdx, int depth, std::vector<int>& nodeVisits, std::vector<int>& blockVisits) {
    const auto& r = s.result;
    REQUIRE(nodeIdx >= 0);
    REQUIRE(nodeIdx < static_cast<int>(r.octreeNodes.size()));
    nodeVisits[nodeIdx]++;
    const OocOctreeNode& node = r.octreeNodes[nodeIdx];

    if (node.childBaseIndex < 0) {
        REQUIRE(node.blockRangeStart >= 0);
        REQUIRE(node.blockRangeEnd > node.blockRangeStart);
        REQUIRE(node.blockRangeEnd <= static_cast<int>(r.blockIndexBuffer.size()));
        CHECK(node.blockRangeEnd - node.blockRangeStart <= s.config.blocksPerLeaf);
        for (int i = node.blockRangeStart; i < node.blockRangeEnd; ++i) {
            const uint32_t id = r.blockIndexBuffer[i];
            REQUIRE(id < r.blocks.size());
            blockVisits[id]++;
            CHECK(contains(node.aabbMin, node.aabbMax, r.blocks[id].aabbMin, r.blocks[id].aabbMax));
        }
        return depth;
    }

    REQUIRE(node.childMask != 0);
    const int children = std::popcount(static_cast<unsigned>(node.childMask));
    CHECK(node.childMask == (1u << children) - 1u);  // the low n bits
    CHECK(children >= 2);
    int deepest = depth;
    for (int c = 0; c < children; ++c) {
        const int child = node.childBaseIndex + c;
        REQUIRE(child < static_cast<int>(r.octreeNodes.size()));
        CHECK(child > nodeIdx);
        CHECK(contains(node.aabbMin, node.aabbMax, r.octreeNodes[child].aabbMin, r.octreeNodes[child].aabbMax));
        deepest = std::max(deepest, walk(s, child, depth + 1, nodeVisits, blockVisits));
    }
    return deepest;
}

// Every invariant the pipeline relies on.
void checkBvh(const BvhScene& s) {
    const auto& r = s.result;
    const uint32_t apb = static_cast<uint32_t>(s.config.atomsPerBlock);
    const uint32_t n = static_cast<uint32_t>(s.atoms.size());
    const uint32_t numBlocks = (n + apb - 1) / apb;

    // All blocks full but the last one; block ids are the positions in tree order.
    REQUIRE(r.blocks.size() == numBlocks);
    uint32_t total = 0;
    for (uint32_t b = 0; b < numBlocks; ++b) {
        CHECK(r.blocks[b].blockId == b);
        CHECK(r.blocks[b].atomCount == (b + 1 < numBlocks ? apb : n - apb * (numBlocks - 1)));
        total += r.blocks[b].atomCount;
    }
    CHECK(total == n);

    // Every atom is in exactly one block, inside the box of that block.
    ooc::BlockFileReader reader;
    REQUIRE(reader.open(r.blockFilePath));
    std::vector<int> seen(n, 0);
    for (const auto& block : r.blocks) {
        std::vector<glm::vec4> buffer(block.atomCount);
        std::vector<uint32_t> ids(block.atomCount);
        REQUIRE(reader.readBlockDirect(block, buffer.data(), ids.data()) == block.atomCount);
        for (uint32_t i = 0; i < block.atomCount; ++i) {
            REQUIRE(ids[i] < n);
            seen[ids[i]]++;
            CHECK(buffer[i] == s.atoms[ids[i]]);
            const glm::vec3 p(buffer[i]);
            CHECK(contains(block.aabbMin, block.aabbMax, p - buffer[i].w, p + buffer[i].w));
        }
    }
    CHECK(std::all_of(seen.begin(), seen.end(), [](int v) { return v == 1; }));

    if (numBlocks == 0) {
        CHECK(r.octreeNodes.empty());
        return;
    }

    // The hierarchy: the index buffer is the identity and every block is reachable once.
    REQUIRE(r.blockIndexBuffer.size() == numBlocks);
    for (uint32_t i = 0; i < numBlocks; ++i) CHECK(r.blockIndexBuffer[i] == i);
    std::vector<int> nodeVisits(r.octreeNodes.size(), 0), blockVisits(numBlocks, 0);
    const int depth = walk(s, 0, 0, nodeVisits, blockVisits);
    CHECK(std::all_of(nodeVisits.begin(), nodeVisits.end(), [](int v) { return v == 1; }));
    CHECK(std::all_of(blockVisits.begin(), blockVisits.end(), [](int v) { return v == 1; }));
    CHECK(r.treeDepth == depth);
}

std::vector<glm::vec4> lattice(int side, float spacing = 1.0f) {
    std::vector<glm::vec4> atoms;
    for (int x = 0; x < side; ++x)
        for (int y = 0; y < side; ++y)
            for (int z = 0; z < side; ++z) atoms.emplace_back(x * spacing, y * spacing, z * spacing, 0.4f);
    return atoms;
}

} // namespace

TEST_CASE("bvh: atom counts around a block boundary") {
    for (uint32_t n : {0u, 1u, 511u, 512u, 513u, 1024u, 1025u, 3000u}) {
        CAPTURE(n);
        BvhScene s(makeAtoms(n), 512);
        checkBvh(s);
    }
}

TEST_CASE("bvh: small blocks, several leaf sizes") {
    for (int perLeaf : {1, 2, 4, 8}) {
        CAPTURE(perLeaf);
        BvhScene s(makeAtoms(6000), 37, perLeaf);
        checkBvh(s);
    }
}

TEST_CASE("bvh: degenerate clouds") {
    SUBCASE("coincident atoms") {
        BvhScene s(std::vector<glm::vec4>(2000, glm::vec4(3.0f, -1.0f, 2.0f, 0.7f)), 64);
        checkBvh(s);
    }
    SUBCASE("a flat scene (all z equal)") {
        auto atoms = makeAtoms(2000);
        for (auto& a : atoms) a.z = 5.0f;
        BvhScene s(atoms, 64);
        checkBvh(s);
    }
    SUBCASE("a line") {
        auto atoms = makeAtoms(2000);
        for (auto& a : atoms) a.y = a.z = 0.0f;
        BvhScene s(atoms, 64);
        checkBvh(s);
    }
    SUBCASE("two far clusters of coincident atoms") {
        std::vector<glm::vec4> atoms(700, glm::vec4(0.0f, 0.0f, 0.0f, 0.5f));
        atoms.insert(atoms.end(), 900, glm::vec4(1000.0f, 0.0f, 0.0f, 0.5f));
        BvhScene s(atoms, 100);
        checkBvh(s);
    }
    SUBCASE("most atoms on one point and a few elsewhere") {
        auto atoms = makeAtoms(100);
        atoms.insert(atoms.end(), 3000, glm::vec4(1.0f, 2.0f, 3.0f, 1.0f));
        BvhScene s(atoms, 128);
        checkBvh(s);
    }
}

TEST_CASE("bvh: scenes that go through the parallel split of big nodes") {
    // More atoms than a node built on a local copy (131072): the first splits use the
    // histogram selection with all threads.
    SUBCASE("random cloud") {
        BvhScene s(makeAtoms(300000), 512);
        checkBvh(s);
    }
    SUBCASE("lattice: millions of equal coordinates") {
        BvhScene s(lattice(70), 512);  // 343000 atoms
        checkBvh(s);
    }
    SUBCASE("coincident atoms") {
        BvhScene s(std::vector<glm::vec4>(200000, glm::vec4(1.0f, 1.0f, 1.0f, 1.0f)), 512);
        checkBvh(s);
    }
}

TEST_CASE("bvh: blocks of a separated pair of clusters never mix them") {
    // A gap this size makes any sane SAH cut between the clusters first.
    auto atoms = makeAtoms(2000, 1);
    auto other = makeAtoms(2000, 2);
    for (auto& a : other) a.x += 10000.0f;
    atoms.insert(atoms.end(), other.begin(), other.end());
    BvhScene s(atoms, 100);
    checkBvh(s);
    for (const auto& b : s.result.blocks) CHECK((b.aabbMax.x - b.aabbMin.x) < 1000.0f);
}

TEST_CASE("bvh: the atoms of a block are in a spatially coherent order") {
    BvhScene s(makeAtoms(5000), 256);
    ooc::BlockFileReader reader;
    REQUIRE(reader.open(s.result.blockFilePath));
    double along = 0.0, random = 0.0;
    for (const auto& block : s.result.blocks) {
        if (block.atomCount < 256) continue;
        std::vector<glm::vec4> buf(block.atomCount);
        REQUIRE(reader.readBlockDirect(block, buf.data()) == block.atomCount);
        for (uint32_t i = 1; i < block.atomCount; ++i) {
            along += glm::length(glm::vec3(buf[i]) - glm::vec3(buf[i - 1]));
            random += glm::length(glm::vec3(buf[i]) - glm::vec3(buf[(i * 97) % block.atomCount]));
        }
    }
    CHECK(along < 0.6 * random);  // Neighbours in the list are much closer than arbitrary pairs.
}

TEST_CASE("bvh: the proxy of a block covers its area") {
    // Five blocks under one root: the root keeps five proxies, one per block.
    BvhScene s(makeAtoms(5 * 64), 64, 1);
    const auto& r = s.result;
    const OocOctreeNode& root = r.octreeNodes[0];
    REQUIRE(root.childBaseIndex >= 0);
    REQUIRE(root.lodCount == 5);
    for (const auto& n : r.octreeNodes)
        if (n.childBaseIndex < 0) CHECK(n.lodCount == 0);  // the traversal never draws a leaf's proxies
    for (int i = 0; i < 5; ++i) {
        const glm::vec4 proxy = r.lodAtoms[root.lodOffset + i];
        bool found = false;
        for (const auto& b : r.blocks) {
            const glm::vec3 e = b.aabbMax - b.aabbMin;
            const float area = 2.0f * (e.x * e.y + e.y * e.z + e.z * e.x);
            const float radius = std::sqrt(0.8f * area / 6.0f / 3.14159265f);
            if (glm::length(glm::vec3(proxy) - b.center) < 1e-3f && std::fabs(proxy.w - radius) < 1e-3f * radius)
                found = true;
        }
        CHECK(found);
    }
}

TEST_CASE("bvh: subsampled proxies grow to keep the area") {
    // 200 blocks under a few nodes: the root merges more than 64 proxies, so it keeps 64 that
    // together cover what the 200 covered.
    BvhScene s(makeAtoms(200 * 16), 16, 1);
    const auto& r = s.result;
    const OocOctreeNode& root = r.octreeNodes[0];
    REQUIRE(root.lodCount == OOC_DEFAULT_LOD_MAX_ATOMS_PER_NODE);
    double blockArea = 0.0, proxyArea = 0.0;
    for (const auto& b : r.blocks) {
        const glm::vec3 e = b.aabbMax - b.aabbMin;
        blockArea += 0.8 * 2.0 * (e.x * e.y + e.y * e.z + e.z * e.x) / 6.0;
    }
    for (int i = 0; i < root.lodCount; ++i) {
        const float w = r.lodAtoms[root.lodOffset + i].w;
        proxyArea += 3.14159265 * w * w;
    }
    CHECK(proxyArea == doctest::Approx(blockArea).epsilon(1e-3));
}

TEST_CASE("buildBvhOrder: the tree shape is consistent") {
    const auto atoms = makeAtoms(5000);
    const auto order = ooc::buildBvhOrder(atoms.data(), 5000, 64);
    const size_t blocks = (5000 + 63) / 64;
    REQUIRE(order.split.size() == 2 * blocks - 1);
    REQUIRE(order.atoms.size() == 5000);
    // Node o owns nb blocks; its children own split[o] and nb - split[o]; a leaf is one block.
    size_t leaves = 0;
    struct Item { size_t o, nb; };
    std::vector<Item> stack = {{0, blocks}};
    while (!stack.empty()) {
        const Item it = stack.back();
        stack.pop_back();
        if (it.nb == 1) {
            CHECK(order.split[it.o] == 0);
            leaves++;
            continue;
        }
        const size_t left = order.split[it.o];
        REQUIRE(left >= 1);
        REQUIRE(left < it.nb);
        stack.push_back({it.o + 1, left});
        stack.push_back({it.o + 2 * left, it.nb - left});
    }
    CHECK(leaves == blocks);
}
