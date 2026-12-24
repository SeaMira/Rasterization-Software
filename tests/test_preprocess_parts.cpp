#include <algorithm>
#include <bit>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <vector>
#include <glm/glm.hpp>

#include "doctest/doctest.h"
#include "outofcore/block_codec.h"
#include "outofcore/block_file_io.h"
#include "outofcore/preprocess_parts.h"
#include "outofcore/hierarchy_levels.h"
#include "outofcore/stand_ins.h"
#include "synthetic_atoms.h"
#include "temp_dir.h"

namespace {

constexpr float kEps = 1e-3f;

bool contains(glm::vec3 outerMin, glm::vec3 outerMax, glm::vec3 innerMin, glm::vec3 innerMax) {
    return glm::all(glm::greaterThanEqual(innerMin, outerMin - kEps)) &&
           glm::all(glm::lessThanEqual(innerMax, outerMax + kEps));
}

// Two molecules of 700 and 300 atoms, placed 12 times with turns.
struct Placed {
    std::vector<glm::vec4> atoms = makeAtoms(1000);
    std::vector<uint32_t> colors;
    std::vector<scene::Molecule> molecules{{0, 700, glm::vec3(1, 2, 3)}, {700, 300, glm::vec3(0)}};
    std::vector<scene::Placement> placements;
    OocConfig config;

    Placed() {
        for (uint32_t i = 0; i < 1000; ++i) colors.push_back(0xFF000000u | (i % 5) * 0x112233u);
        for (int i = 0; i < 12; ++i)
            placements.push_back({static_cast<uint32_t>(i % 2), glm::vec3(120.0f * (i % 4), 90.0f * (i / 4), 10.0f * i),
                                  glm::normalize(glm::quat(1.0f, 0.1f * i, 0.0f, 0.3f))});
        config.atomsPerBlock = 32;
        config.blocksPerLeaf = 4;
    }
    ooc::PlacedAtoms source() const { return {atoms, colors, molecules, placements}; }
};

int walk(const ooc::PreprocessResult& r, int at, int depth, std::vector<int>& visits, std::vector<int>& blockVisits) {
    REQUIRE(at < static_cast<int>(r.octreeNodes.size()));
    visits[at]++;
    const OocOctreeNode& node = r.octreeNodes[at];
    if (node.childBaseIndex < 0) {
        REQUIRE(node.blockRangeEnd > node.blockRangeStart);
        for (int i = node.blockRangeStart; i < node.blockRangeEnd; ++i) {
            const OocBlockMetadata& block = r.blocks[r.blockIndexBuffer[i]];
            blockVisits[block.blockId]++;
            CHECK(contains(node.aabbMin, node.aabbMax, block.aabbMin, block.aabbMax));
        }
        return depth;
    }
    REQUIRE(node.lodOffset >= 0);
    CHECK(node.lodCount > 0);
    CHECK(node.lodCount <= OOC_DEFAULT_LOD_MAX_ATOMS_PER_NODE);
    REQUIRE(node.lodOffset + node.lodCount <= static_cast<int>(r.lodAtoms.size()));
    for (int i = 0; i < node.lodCount; ++i) {
        const glm::vec3 p(r.lodAtoms[node.lodOffset + i]);
        CHECK(contains(node.aabbMin, node.aabbMax, p, p));
    }
    int deepest = depth;
    for (int c = 0; c < std::popcount(static_cast<unsigned>(node.childMask)); ++c) {
        const int child = node.childBaseIndex + c;
        CHECK(child > at);
        CHECK(contains(node.aabbMin, node.aabbMax, r.octreeNodes[child].aabbMin, r.octreeNodes[child].aabbMax));
        deepest = std::max(deepest, walk(r, child, depth + 1, visits, blockVisits));
    }
    return deepest;
}

void check(const ooc::AtomSource& source, const ooc::PreprocessResult& r, bool exact = false) {
    const size_t n = static_cast<size_t>(source.size());
    std::vector<glm::vec4> atoms(n);
    std::vector<uint8_t> colors(n);
    source.read(0, n, atoms.data(), colors.data());

    // Every atom is in exactly one block, with its place and its color.
    ooc::BlockFileReader reader;
    REQUIRE(reader.open(r.blockFilePath));
    std::vector<int> seen(n, 0);
    for (size_t b = 0; b < r.blocks.size(); ++b) {
        const OocBlockMetadata& block = r.blocks[b];
        CHECK(block.blockId == b);
        std::vector<glm::vec4> out(block.atomCount);
        std::vector<uint32_t> ids(block.atomCount);
        std::vector<uint8_t> blockColors(block.atomCount);
        REQUIRE(reader.readBlockDirect(block, out.data(), ids.data(), blockColors.data()) == block.atomCount);
        for (uint32_t i = 0; i < block.atomCount; ++i) {
            REQUIRE(ids[i] < n);
            seen[ids[i]]++;
            if (exact) CHECK(out[i] == atoms[ids[i]]);
            const glm::vec4 off = glm::abs(out[i] - atoms[ids[i]]);
            CHECK(std::max({off.x, off.y, off.z}) <= ooc::kPositionStep / 2);
            CHECK(off.w == 0.0f);
            CHECK(blockColors[i] == colors[ids[i]]);
            const glm::vec3 p(out[i]);
            CHECK(contains(block.aabbMin, block.aabbMax, p - out[i].w, p + out[i].w));
        }
    }
    CHECK(std::all_of(seen.begin(), seen.end(), [](int v) { return v == 1; }));
    // Several blocks with one read give the same atoms.
    for (size_t b = 0; b < r.blocks.size(); b += 7) {
        const uint32_t count = static_cast<uint32_t>(std::min<size_t>(7, r.blocks.size() - b));
        std::vector<glm::vec4> alone(4096), together(4096);
        REQUIRE(reader.readBlockDirect(r.blocks[b + count - 1], alone.data()) > 0);
        REQUIRE(reader.readTogether(&r.blocks[b], count));
        REQUIRE(reader.unpack(r.blocks[b + count - 1], together.data(), nullptr, nullptr) == r.blocks[b + count - 1].atomCount);
        CHECK(alone == together);
    }

    // One tree: every node reached once and every block in one leaf.
    std::vector<int> visits(r.octreeNodes.size(), 0), blockVisits(r.blocks.size(), 0);
    CHECK(walk(r, 0, 0, visits, blockVisits) == r.treeDepth);
    CHECK(std::all_of(visits.begin(), visits.end(), [](int v) { return v == 1; }));
    CHECK(std::all_of(blockVisits.begin(), blockVisits.end(), [](int v) { return v == 1; }));
    CHECK(contains(r.sceneMin, r.sceneMax, r.octreeNodes[0].aabbMin, r.octreeNodes[0].aabbMax));
}

int temporaryFiles(const std::filesystem::path& dir) {
    int count = 0;
    for (const auto& e : std::filesystem::directory_iterator(dir)) count += e.path().extension() == ".tmp";
    return count;
}

} // namespace

TEST_CASE("a scene in many parts holds the same atoms in one valid tree") {
    const Placed s;
    const auto source = s.source();
    for (const uint64_t limit : {uint64_t(100), uint64_t(700), uint64_t(1) << 20}) {
        TempDir dir;
        const auto r = ooc::preprocessInParts(source, dir.path.string(), s.config, limit);
        check(source, r);
        CHECK(temporaryFiles(dir.path) == 0);
        OocConfig exact = s.config;
        exact.compactBlocks = false;
        TempDir other;
        const auto e = ooc::preprocessInParts(source, other.path.string(), exact, limit);
        check(source, e, true);
        CHECK(e.blocks.size() == r.blocks.size());
    }
}

TEST_CASE("the atoms of a placement are the ones of the molecule, turned around its center") {
    const Placed s;
    const auto source = s.source();
    CHECK(source.size() == 6 * 700 + 6 * 300);
    // Placement 3 is the molecule 1 and starts after 700 + 300 + 700 atoms. Read across its border.
    glm::vec4 out[4];
    uint8_t colors[4];
    source.read(1698, 4, out, colors);
    const scene::Placement& p = s.placements[3];
    for (int i = 0; i < 2; ++i) {
        const glm::vec4& atom = s.atoms[700 + i];
        const glm::vec3 expected = p.rotation * (glm::vec3(atom) - s.molecules[1].center) + p.position;
        CHECK(glm::distance(glm::vec3(out[2 + i]), expected) < 1e-3f);
        CHECK(out[2 + i].w == atom.w);
        CHECK(source.palette()[colors[2 + i]] == (s.colors[700 + i] & 0xFFFFFFu));
    }
}

TEST_CASE("more atoms in one cell than a part holds") {
    Placed s;
    // A far atom makes the grid so coarse that everything else falls in one cell.
    s.placements.push_back({1, glm::vec3(1.0e6f, 0.0f, 0.0f), glm::quat(1, 0, 0, 0)});
    for (auto& p : s.placements) if (p.position.x < 1.0e5f) p.position = glm::vec3(0.0f);
    const auto source = s.source();
    TempDir dir;
    check(source, ooc::preprocessInParts(source, dir.path.string(), s.config, 500));
}

TEST_CASE("the result is used again only for the same scene and settings") {
    Placed s;
    TempDir dir;
    const std::string path = dir.path.string();
    const auto first = ooc::preprocessInParts(s.source(), path, s.config, 700);
    const auto stamp = std::filesystem::last_write_time(first.blockFilePath);

    const auto again = ooc::preprocessInParts(s.source(), path, s.config, 700);
    CHECK(std::filesystem::last_write_time(first.blockFilePath) == stamp);
    CHECK(again.blocks.size() == first.blocks.size());
    CHECK(again.lodInfo == first.lodInfo);
    CHECK(again.palette == first.palette);
    check(s.source(), again);

    s.placements[0].position.x += 1.0f;
    check(s.source(), ooc::preprocessInParts(s.source(), path, s.config, 700));
    s.config.atomsPerBlock = 16;
    const auto smaller = ooc::preprocessInParts(s.source(), path, s.config, 700);
    CHECK(smaller.blocks[0].atomCount == 16);
    check(s.source(), smaller);
    s.config.compactBlocks = false;
    check(s.source(), ooc::preprocessInParts(s.source(), path, s.config, 700), true);
    // A damaged block file is not trusted either.
    std::filesystem::resize_file(smaller.blockFilePath, 1000);
    check(s.source(), ooc::preprocessInParts(s.source(), path, s.config, 700));
}

TEST_CASE("every block has a proxy of its own to stand for it") {
    const Placed s;
    TempDir dir;
    const auto r = ooc::preprocessInParts(s.source(), dir.path.string(), s.config, 700);
    const auto standIn = ooc::standInProxies(r.octreeNodes, r.blockIndexBuffer, r.blocks.size());
    REQUIRE(standIn.size() == r.blocks.size());
    std::vector<int> used(r.lodAtoms.size(), 0);
    for (size_t b = 0; b < standIn.size(); ++b) {
        REQUIRE(standIn[b] < r.lodAtoms.size());
        CHECK(glm::vec3(r.lodAtoms[standIn[b]]) == r.blocks[b].center);
        used[standIn[b]]++;
    }
    CHECK(*std::max_element(used.begin(), used.end()) == 1);

    OocOctreeNode leaf{};
    leaf.childBaseIndex = -1;
    leaf.blockRangeEnd = 2;
    CHECK(ooc::standInProxies({leaf}, {0, 1}, 2) == std::vector<uint32_t>(2, ooc::OOC_NO_STAND_IN));
}

TEST_CASE("the levels of the hierarchy hold every node, and no traversal step needs more room") {
    const Placed s;
    TempDir dir;
    const auto r = ooc::preprocessInParts(s.source(), dir.path.string(), s.config, 700);
    const auto levels = ooc::nodesPerLevel(r.octreeNodes);
    REQUIRE(levels.size() == static_cast<size_t>(r.treeDepth) + 1);
    CHECK(levels[0] == 1);

    // The widest traversal: every node of a level goes on to its children.
    std::vector<int> level{0};
    for (const unsigned int expected : levels) {
        CHECK(level.size() == expected);
        std::vector<int> next;
        for (const int n : level) {
            int child = r.octreeNodes[n].childBaseIndex;
            for (int bit = 0; child >= 0 && bit < 8; bit++)
                if (r.octreeNodes[n].childMask & (1u << bit)) next.push_back(child++);
        }
        level = next;
    }
    CHECK(level.empty());
    CHECK(ooc::nodesPerLevel({}).empty());
}

TEST_CASE("the same scene gives the same file every time") {
    // Enough atoms for several threads, and molecules on top of each other so that there are ties.
    Placed s;
    s.placements.clear();
    for (int i = 0; i < 400; ++i)
        s.placements.push_back({0, glm::vec3(40.0f * (i / 2 % 20), 40.0f * (i / 40), 0.0f), glm::quat(1, 0, 0, 0)});
    std::vector<char> first;
    for (int run = 0; run < 3; ++run) {
        TempDir dir;
        const auto r = ooc::preprocessInParts(s.source(), dir.path.string(), s.config, 50000);
        std::ifstream file(r.blockFilePath, std::ios::binary);
        const std::vector<char> bytes{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
        if (run == 0) first = bytes;
        CHECK(bytes.size() > 280000 * 8);
        CHECK((bytes == first));
    }
}

TEST_CASE("color table") {
    std::vector<uint32_t> colors{0xFF0000FFu, 0x000000FFu, 0xFF00FF00u};
    const ooc::ColorTable table = ooc::makeColorTable(colors.data(), colors.size());
    CHECK(table.exact);
    CHECK(table.palette.size() == 256);
    CHECK(table.index[0] == table.index[1]);  // alpha does not count
    CHECK(table.palette[table.index[2]] == 0x0000FF00u);
    CHECK(ooc::makeColorTable(nullptr, 5).empty());

    std::vector<uint32_t> many(5000);
    for (uint32_t i = 0; i < many.size(); ++i) many[i] = i * 2503u & 0xFFFFFFu;
    const ooc::ColorTable rounded = ooc::makeColorTable(many.data(), many.size());
    CHECK_FALSE(rounded.exact);
    for (uint32_t i = 0; i < many.size(); ++i)
        for (int shift : {0, 8, 16}) {
            const int a = (many[i] >> shift) & 0xFF, b = (rounded.palette[rounded.index[i]] >> shift) & 0xFF;
            CHECK(std::abs(a - b) <= (shift == 16 ? 43 : 19));
        }
}
