/**
 * @file ellipsoids.cpp
 * @brief Fits the ellipsoids of the blocks and of the nodes with many blocks.
 */

#if defined(_MSC_VER) && !defined(_CRT_SECURE_NO_WARNINGS)
#define _CRT_SECURE_NO_WARNINGS
#endif

#include "outofcore/ellipsoids.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <memory>

#include "outofcore/block_file_io.h"
#include "outofcore/parallel_for.h"

namespace ooc {

namespace {

/**
 * Size of an ellipsoid against the solid one with the same spread as its atoms, which is too big because the
 * groups overlap. Around here the outline of a ribosome has the fewest pixels missing plus left over.
 */
constexpr float kSize = 0.85f;
constexpr std::size_t kBlocksPerRead = 64;

/** Mean, spread and color of a group of atoms. Two can be joined without going back to the atoms. */
struct Moments {
    float     weight = 0.0f;
    glm::vec3 mean{0.0f};
    glm::vec3 color{0.0f};
    float     xx = 0.0f, yy = 0.0f, zz = 0.0f, xy = 0.0f, xz = 0.0f, yz = 0.0f;
};

Moments join(const Moments& a, const Moments& b)
{
    Moments out;
    out.weight = a.weight + b.weight;
    const float u = a.weight / out.weight, v = b.weight / out.weight;
    const glm::vec3 d = b.mean - a.mean;
    const auto mix = [&](float p, float q, float between) { return u * p + v * q + u * v * between; };
    out.mean = a.mean + v * d;
    out.color = u * a.color + v * b.color;
    out.xx = mix(a.xx, b.xx, d.x * d.x);
    out.yy = mix(a.yy, b.yy, d.y * d.y);
    out.zz = mix(a.zz, b.zz, d.z * d.z);
    out.xy = mix(a.xy, b.xy, d.x * d.y);
    out.xz = mix(a.xz, b.xz, d.x * d.z);
    out.yz = mix(a.yz, b.yz, d.y * d.z);
    return out;
}

Moments momentsOfAtoms(const glm::vec4* atoms, const uint8_t* colors, const std::vector<glm::vec3>& palette,
                       const uint16_t* group, uint32_t n)
{
    Moments out;
    out.weight = static_cast<float>(n);
    const float inv = 1.0f / out.weight;
    const glm::vec3 origin(atoms[group[0]]);  // small numbers: the squares keep their digits
    glm::vec3 sum(0.0f);
    float own = 0.0f;  // spread of a solid ball along any axis: r^2 / 5
    for (uint32_t i = 0; i < n; i++) {
        const glm::vec4& a = atoms[group[i]];
        const glm::vec3 p = glm::vec3(a) - origin;
        sum += p;
        own += 0.2f * a.w * a.w;
        out.color += palette[colors[group[i]]];
        out.xx += p.x * p.x;
        out.yy += p.y * p.y;
        out.zz += p.z * p.z;
        out.xy += p.x * p.y;
        out.xz += p.x * p.z;
        out.yz += p.y * p.z;
    }
    const glm::vec3 mean = sum * inv;
    out.mean = origin + mean;
    out.color *= inv;
    own *= inv;
    out.xx = std::max(out.xx * inv - mean.x * mean.x, 0.0f) + own;
    out.yy = std::max(out.yy * inv - mean.y * mean.y, 0.0f) + own;
    out.zz = std::max(out.zz * inv - mean.z * mean.z, 0.0f) + own;
    out.xy = out.xy * inv - mean.x * mean.y;
    out.xz = out.xz * inv - mean.x * mean.z;
    out.yz = out.yz * inv - mean.y * mean.z;
    return out;
}

/** Back from what was stored, to join the ellipsoids of the blocks into those of the nodes. */
Moments momentsOfShape(const OocEllipsoidFrame& frame, const OocEllipsoid& shape, float weight)
{
    const Ellipsoid e = decodeEllipsoid(frame, shape, 0.0f);
    constexpr float f = 1.0f / (5.0f * kSize * kSize);
    Moments m;
    m.weight = weight;
    m.mean = e.center;
    m.color = ellipsoidColor(shape);
    for (const glm::vec3& a : e.axis) {
        m.xx += f * a.x * a.x;
        m.yy += f * a.y * a.y;
        m.zz += f * a.z * a.z;
        m.xy += f * a.x * a.y;
        m.xz += f * a.x * a.z;
        m.yz += f * a.y * a.z;
    }
    return m;
}

/** The ellipsoid of that spread: eigenvectors by Jacobi rotations. */
Ellipsoid fit(const Moments& m)
{
    double s[3][3] = {{m.xx, m.xy, m.xz}, {m.xy, m.yy, m.yz}, {m.xz, m.yz, m.zz}};
    double v[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    for (int sweep = 0; sweep < 12; sweep++) {
        const double off = s[0][1] * s[0][1] + s[0][2] * s[0][2] + s[1][2] * s[1][2];
        const double diagonal = s[0][0] * s[0][0] + s[1][1] * s[1][1] + s[2][2] * s[2][2];
        if (off <= 1e-14 * diagonal) break;
        for (int p = 0; p < 2; p++)
            for (int q = p + 1; q < 3; q++) {
                if (s[p][q] == 0.0) continue;
                const double theta = (s[q][q] - s[p][p]) / (2.0 * s[p][q]);
                const double t = (theta >= 0.0 ? 1.0 : -1.0) / (std::abs(theta) + std::sqrt(theta * theta + 1.0));
                const double c = 1.0 / std::sqrt(t * t + 1.0), n = t * c;
                const auto turn = [&](double& a, double& b) {
                    const double old = a;
                    a = c * old - n * b;
                    b = n * old + c * b;
                };
                for (int k = 0; k < 3; k++) turn(s[k][p], s[k][q]);
                for (int k = 0; k < 3; k++) turn(s[p][k], s[q][k]);
                for (int k = 0; k < 3; k++) turn(v[k][p], v[k][q]);
            }
    }
    Ellipsoid out;
    out.center = m.mean;
    for (int i = 0; i < 3; i++) {
        const float half = kSize * std::sqrt(5.0f * static_cast<float>(std::max(s[i][i], 0.0)));
        out.axis[i] = half * glm::vec3(static_cast<float>(v[0][i]), static_cast<float>(v[1][i]), static_cast<float>(v[2][i]));
    }
    return out;
}

/** Cuts the group in halves along its longest side until there are @p parts, and calls done(place, atoms, count) for each. */
template <class F>
void cut(const glm::vec4* atoms, uint16_t* group, uint32_t n, int parts, int place, const F& done)
{
    if (parts == 1) {
        done(place, group, n);
        return;
    }
    if (n == 1) {  // fewer atoms than parts: the atom is repeated, which draws the same
        cut(atoms, group, 1, parts / 2, place, done);
        cut(atoms, group, 1, parts / 2, place + parts / 2, done);
        return;
    }
    glm::vec3 lo(atoms[group[0]]), hi = lo;
    for (uint32_t i = 1; i < n; i++) {
        lo = glm::min(lo, glm::vec3(atoms[group[i]]));
        hi = glm::max(hi, glm::vec3(atoms[group[i]]));
    }
    const glm::vec3 side = hi - lo;
    const int axis = side.x >= side.y && side.x >= side.z ? 0 : side.y >= side.z ? 1 : 2;
    const uint32_t half = n / 2;
    // Equal coordinates by index, so that the result does not depend on the library.
    std::nth_element(group, group + half, group + n, [&](uint16_t a, uint16_t b) {
        return atoms[a][axis] != atoms[b][axis] ? atoms[a][axis] < atoms[b][axis] : a < b;
    });
    cut(atoms, group, half, parts / 2, place, done);
    cut(atoms, group + half, n - half, parts / 2, place + parts / 2, done);
}

int childCount(const OocOctreeNode& node)
{
    int count = 0;
    for (int bit = 0; bit < 8; bit++) count += (node.childMask >> bit) & 1;
    return count;
}

float reachOutside(const OocOctreeNode& node, const Ellipsoid& e)
{
    float outside = 0.0f;
    for (int c = 0; c < 3; c++) {
        const float reach = std::sqrt(e.axis[0][c] * e.axis[0][c] + e.axis[1][c] * e.axis[1][c] + e.axis[2][c] * e.axis[2][c]);
        outside = std::max({outside, node.aabbMin[c] - (e.center[c] - reach), e.center[c] + reach - node.aabbMax[c]});
    }
    return outside;
}

/** The ellipsoids of every block, in the first places of out.shapes. */
bool fitBlocks(const PreprocessResult& scene, EllipsoidLods& out)
{
    const std::size_t blocks = scene.blocks.size();
    uint32_t most = 1;
    bool inOrder = true;
    for (std::size_t b = 0; b < blocks; b++) {
        most = std::max(most, scene.blocks[b].atomCount);
        inOrder &= b == 0 || scene.blocks[b].fileOffset > scene.blocks[b - 1].fileOffset;
    }
    if (most > 0xFFFFu) return false;  // the groups are lists of 16 bits
    std::vector<glm::vec3> palette(256, rc::unpackColor(OOC_DEFAULT_ATOM_RGB));
    for (std::size_t i = 0; i < std::min<std::size_t>(scene.palette.size(), 256); i++) palette[i] = rc::unpackColor(scene.palette[i]);

    const std::size_t together = inOrder ? kBlocksPerRead : 1;
    std::atomic<std::size_t> next{0};
    std::atomic<bool> good{true};
    ThreadPool::get().run([&](int) {
        BlockFileReader reader;
        if (!reader.open(scene.blockFilePath)) {
            good = false;
            return;
        }
        std::vector<glm::vec4> atoms(most);
        std::vector<uint8_t> colors(most);
        std::vector<uint16_t> group(most);
        for (std::size_t first = next.fetch_add(together); first < blocks && good; first = next.fetch_add(together)) {
            const std::size_t count = std::min(together, blocks - first);
            if (!reader.readTogether(&scene.blocks[first], static_cast<uint32_t>(count))) {
                good = false;
                return;
            }
            for (std::size_t b = first; b < first + count; b++) {
                const uint32_t n = reader.unpack(scene.blocks[b], atoms.data(), nullptr, colors.data());
                if (n == 0) {
                    good = false;
                    return;
                }
                for (uint32_t i = 0; i < n; i++) group[i] = static_cast<uint16_t>(i);
                cut(atoms.data(), group.data(), n, out.perBlock, 0, [&](int place, const uint16_t* part, uint32_t size) {
                    const Moments m = momentsOfAtoms(atoms.data(), colors.data(), palette, part, size);
                    out.shapes[b * static_cast<std::size_t>(out.perBlock) + place] = encodeEllipsoid(out.frame, fit(m), m.color);
                });
            }
        }
    });
    return good;
}

/** Points the nodes with few blocks at the ellipsoids of those, and makes the lists of the others. */
void fitNodes(const PreprocessResult& scene, EllipsoidLods& out)
{
    const std::vector<OocOctreeNode>& nodes = scene.octreeNodes;
    const uint32_t perBlock = static_cast<uint32_t>(out.perBlock);
    const std::size_t most = static_cast<std::size_t>(kEllipsoidBlocksPerNode) * perBlock;
    out.nodes.assign(nodes.size(), {});

    // The blocks under every node: how many, and between which numbers. Children come after their parents.
    std::vector<uint32_t> low(nodes.size(), 0xFFFFFFFFu), high(nodes.size(), 0), below(nodes.size(), 0);
    for (std::size_t n = nodes.size(); n-- > 0;) {
        const OocOctreeNode& node = nodes[n];
        if (node.childBaseIndex < 0) {
            for (int32_t b = node.blockRangeStart; b < node.blockRangeEnd; b++) {
                low[n] = std::min(low[n], scene.blockIndexBuffer[b]);
                high[n] = std::max(high[n], scene.blockIndexBuffer[b] + 1);
            }
            below[n] = static_cast<uint32_t>(node.blockRangeEnd - node.blockRangeStart);
            continue;
        }
        for (int c = node.childBaseIndex; c < node.childBaseIndex + childCount(node); c++) {
            low[n] = std::min(low[n], low[c]);
            high[n] = std::max(high[n], high[c]);
            below[n] += below[c];
        }
    }

    std::vector<int> depth(nodes.size(), 0);
    std::vector<uint8_t> hasOwn(nodes.size(), 0);
    std::vector<std::vector<uint32_t>> levels;  // the nodes with a list of their own, by depth
    for (std::size_t n = 0; n < nodes.size(); n++) {
        const OocOctreeNode& node = nodes[n];
        if (node.childBaseIndex < 0) continue;
        for (int c = node.childBaseIndex; c < node.childBaseIndex + childCount(node); c++) depth[c] = depth[n] + 1;
        if (below[n] <= static_cast<uint32_t>(kEllipsoidBlocksPerNode) && high[n] - low[n] == below[n]) {
            out.nodes[n].offset = static_cast<int32_t>(low[n] * perBlock);
            out.nodes[n].count = below[n] * perBlock;
            continue;
        }
        hasOwn[n] = 1;
        levels.resize(std::max(levels.size(), static_cast<std::size_t>(depth[n]) + 1));
        levels[depth[n]].push_back(static_cast<uint32_t>(n));
    }

    std::vector<std::vector<Moments>> kept(nodes.size());  // of each finished level, until its parents take them
    const auto listOf = [&](int n) {
        std::vector<Moments> list;
        if (hasOwn[n]) {
            list.swap(kept[n]);
            return list;
        }
        const auto add = [&](uint32_t block) {
            const float weight = static_cast<float>(scene.blocks[block].atomCount) / static_cast<float>(perBlock);
            for (uint32_t i = 0; i < perBlock; i++)
                list.push_back(momentsOfShape(out.frame, out.shapes[static_cast<std::size_t>(block) * perBlock + i], weight));
        };
        if (nodes[n].childBaseIndex < 0)
            for (int32_t b = nodes[n].blockRangeStart; b < nodes[n].blockRangeEnd; b++) add(scene.blockIndexBuffer[b]);
        else
            for (uint32_t b = low[n]; b < high[n]; b++) add(b);
        return list;
    };
    for (std::size_t level = levels.size(); level-- > 0;) {
        const std::vector<uint32_t>& ids = levels[level];
        parallelForEach(ids.size(), [&](std::size_t i) {
            const OocOctreeNode& node = nodes[ids[i]];
            std::vector<std::vector<Moments>> children;
            std::size_t total = 0;
            for (int c = 0; c < childCount(node); c++) {
                children.push_back(listOf(node.childBaseIndex + c));
                total += children.back().size();
            }
            // Two that follow each other are neighbours: the order is that of the tree.
            while (total > most) {
                total = 0;
                for (std::vector<Moments>& child : children) {
                    const std::size_t half = child.size() / 2;
                    for (std::size_t k = 0; k < half; k++) child[k] = join(child[2 * k], child[2 * k + 1]);
                    if (child.size() % 2) child[half] = child.back();
                    child.resize(half + child.size() % 2);
                    total += child.size();
                }
            }
            std::vector<Moments>& mine = kept[ids[i]];
            mine.reserve(total);
            for (const std::vector<Moments>& child : children) mine.insert(mine.end(), child.begin(), child.end());
        });

        std::size_t end = out.shapes.size();
        for (const uint32_t n : ids) {
            out.nodes[n].offset = static_cast<int32_t>(end);
            out.nodes[n].count = static_cast<uint32_t>(kept[n].size());
            end += kept[n].size();
        }
        out.shapes.resize(end);
        parallelForEach(ids.size(), [&](std::size_t i) {
            const std::vector<Moments>& mine = kept[ids[i]];
            for (std::size_t k = 0; k < mine.size(); k++)
                out.shapes[static_cast<std::size_t>(out.nodes[ids[i]].offset) + k] = encodeEllipsoid(out.frame, fit(mine[k]), mine[k].color);
        });
    }

    parallelChunks(nodes.size(), chunksFor(nodes.size(), 1024), [&](int, std::size_t n0, std::size_t n1) {
        for (std::size_t n = n0; n < n1; n++) {
            EllipsoidLods::Node& node = out.nodes[n];
            for (uint32_t i = 0; i < node.count; i++)
                node.outside = std::max(node.outside, reachOutside(nodes[n],
                    decodeEllipsoid(out.frame, out.shapes[static_cast<std::size_t>(node.offset) + i], 0.0f)));
        }
    });
}

// ─────────────────── File ───────────────────

struct FileHeader {
    uint64_t magic = 0x44495350494C4C45ull;  // "ELLIPSID"
    uint32_t version = 1;
    int32_t  perBlock = 0;
    uint64_t scene = 0;
    uint64_t shapes = 0, nodes = 0;
    OocEllipsoidFrame frame{};
    uint32_t reserved = 0;
};

struct CloseFile { void operator()(FILE* f) const { std::fclose(f); } };
using File = std::unique_ptr<FILE, CloseFile>;

/** Tells one block file from another without reading it: its sizes and some of its blocks. */
uint64_t signatureOf(const PreprocessResult& scene)
{
    uint64_t h = 0xCBF29CE484222325ull;
    const auto add = [&h](const void* data, std::size_t bytes) {
        for (std::size_t i = 0; i < bytes; i++) h = (h ^ static_cast<const unsigned char*>(data)[i]) * 0x100000001B3ull;
    };
    const uint64_t sizes[3] = {scene.blocks.size(), scene.octreeNodes.size(), scene.metrics.blockFileBytes};
    add(sizes, sizeof(sizes));
    for (std::size_t b = 0; b < scene.blocks.size(); b += 61) {
        add(&scene.blocks[b].fileOffset, sizeof(uint64_t));
        add(&scene.blocks[b].center, sizeof(glm::vec3));
    }
    add(scene.palette.data(), scene.palette.size() * sizeof(uint32_t));
    return h;
}

bool load(const std::string& path, uint64_t scene, std::size_t nodeCount, int perBlock, EllipsoidLods& out)
{
    File f(std::fopen(path.c_str(), "rb"));
    const FileHeader expected;
    FileHeader h;
    if (!f || std::fread(&h, sizeof(h), 1, f.get()) != 1) return false;
    if (h.magic != expected.magic || h.version != expected.version || h.perBlock != perBlock || h.scene != scene || h.nodes != nodeCount)
        return false;
    std::error_code ec;
    if (std::filesystem::file_size(path, ec) != sizeof(h) + h.shapes * sizeof(OocEllipsoid) + h.nodes * sizeof(EllipsoidLods::Node) || ec)
        return false;
    out.perBlock = perBlock;
    out.frame = h.frame;
    out.shapes.resize(static_cast<std::size_t>(h.shapes));
    out.nodes.resize(static_cast<std::size_t>(h.nodes));
    return std::fread(out.shapes.data(), sizeof(OocEllipsoid), out.shapes.size(), f.get()) == out.shapes.size() &&
           std::fread(out.nodes.data(), sizeof(EllipsoidLods::Node), out.nodes.size(), f.get()) == out.nodes.size();
}

void save(const std::string& path, uint64_t scene, const EllipsoidLods& lods)
{
    FileHeader h;
    h.perBlock = lods.perBlock;
    h.scene = scene;
    h.shapes = lods.shapes.size();
    h.nodes = lods.nodes.size();
    h.frame = lods.frame;
    File f(std::fopen(path.c_str(), "wb"));
    const bool ok = f && std::fwrite(&h, sizeof(h), 1, f.get()) == 1 &&
                    std::fwrite(lods.shapes.data(), sizeof(OocEllipsoid), lods.shapes.size(), f.get()) == lods.shapes.size() &&
                    std::fwrite(lods.nodes.data(), sizeof(EllipsoidLods::Node), lods.nodes.size(), f.get()) == lods.nodes.size();
    if (f && std::fclose(f.release()) == 0 && ok) return;
    std::cerr << "[OOC] could not write " << path << ": the ellipsoids will be made again next time" << std::endl;
    std::error_code ec;
    std::filesystem::remove(path, ec);
}

} // namespace

int validEllipsoidsPerBlock(int wanted)
{
    int valid = 1;
    while (valid * 2 <= std::min(wanted, kMostEllipsoidsPerBlock)) valid *= 2;
    return valid;
}

OocEllipsoid encodeEllipsoid(const OocEllipsoidFrame& frame, const Ellipsoid& e, const glm::vec3& color)
{
    const auto quantize = [](float x, int most) {
        return static_cast<uint32_t>(std::lround(std::clamp(x, 0.0f, static_cast<float>(most))));
    };
    const glm::vec3 c = (e.center - frame.origin) / frame.centerStep;
    constexpr int mostCenter = (1 << kEllipsoidCenterBits) - 1;
    const uint32_t x = quantize(c.x, mostCenter), y = quantize(c.y, mostCenter), z = quantize(c.z, mostCenter);

    glm::vec3 u[3];
    uint32_t a[3];
    for (int i = 0; i < 3; i++) {
        const float length = std::max(glm::length(e.axis[i]), 1e-18f);
        u[i] = e.axis[i] / length;
        a[i] = quantize(std::log2(length / frame.leastAxis) / kEllipsoidAxisLog2, kEllipsoidAxisSteps);
    }
    if (glm::dot(glm::cross(u[0], u[1]), u[2]) < 0.0f) u[2] = -u[2];  // a rotation; the ellipsoid is the same

    // The matrix with the columns u as a quaternion (x, y, z, w) times 4 of its largest component.
    const float m00 = u[0].x, m11 = u[1].y, m22 = u[2].z;
    const float squares[4] = {1.0f + m00 - m11 - m22, 1.0f - m00 + m11 - m22, 1.0f - m00 - m11 + m22, 1.0f + m00 + m11 + m22};
    const int largest = static_cast<int>(std::max_element(squares, squares + 4) - squares);
    const float xy = u[0].y + u[1].x, xz = u[0].z + u[2].x, yz = u[1].z + u[2].y;
    const float wx = u[1].z - u[2].y, wy = u[2].x - u[0].z, wz = u[0].y - u[1].x;
    const float all[4][4] = {{squares[0], xy, xz, wx}, {xy, squares[1], yz, wy}, {xz, yz, squares[2], wz}, {wx, wy, wz, squares[3]}};
    const float* q = all[largest];
    const float norm = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    uint32_t rotation = static_cast<uint32_t>(largest);
    int shift = 2;
    for (int i = 0; i < 4; i++) {
        if (i == largest) continue;
        rotation |= quantize((q[i] / norm + kInverseSqrt2) * 255.0f / (2.0f * kInverseSqrt2), 255) << shift;
        shift += 8;
    }

    OocEllipsoid out;
    out.w[0] = x | (y << 21);
    out.w[1] = (y >> 11) | (z << 10);
    out.w[2] = rotation | (a[2] << 26);
    out.w[3] = quantize(color.r * 31.0f, 31) | (quantize(color.g * 63.0f, 63) << 5) | (quantize(color.b * 31.0f, 31) << 11) |
               (a[0] << 16) | (a[1] << 23) | ((a[2] >> 6) << 30);
    return out;
}

bool buildEllipsoids(const PreprocessResult& scene, int perBlock, EllipsoidLods& out)
{
    out = {};
    if (scene.blocks.empty()) return false;
    out.perBlock = validEllipsoidsPerBlock(perBlock);
    const glm::vec3 size = scene.sceneMax - scene.sceneMin;
    const float side = std::max({size.x, size.y, size.z, 1e-6f});
    out.frame.origin = scene.sceneMin;
    out.frame.centerStep = side / static_cast<float>((1 << kEllipsoidCenterBits) - 1);
    // The axes span a factor of 2^15.9 = 60000, from here to a little more than the scene.
    out.frame.leastAxis = side / 50000.0f;
    out.shapes.resize(scene.blocks.size() * static_cast<std::size_t>(out.perBlock));
    if (!fitBlocks(scene, out)) return false;
    fitNodes(scene, out);
    return true;
}

bool prepareEllipsoids(const PreprocessResult& scene, int perBlock, const std::string& cachePath, EllipsoidLods& out)
{
    const auto start = std::chrono::steady_clock::now();
    const uint64_t signature = cachePath.empty() ? 0 : signatureOf(scene);
    perBlock = validEllipsoidsPerBlock(perBlock);
    const bool reused = !cachePath.empty() && load(cachePath, signature, scene.octreeNodes.size(), perBlock, out);
    if (!reused) {
        std::cout << "[OOC] Making " << perBlock << " ellipsoids per block..." << std::endl;
        if (!buildEllipsoids(scene, perBlock, out)) {
            std::cerr << "[OOC] the ellipsoids could not be made from " << scene.blockFilePath << std::endl;
            return false;
        }
        if (!cachePath.empty()) save(cachePath, signature, out);
    }
    std::cout << "[OOC] " << out.shapes.size() << " ellipsoids (" << ((out.shapes.size() * sizeof(OocEllipsoid)) >> 20) << " MiB) "
              << (reused ? "read" : "made") << " in "
              << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() << " ms" << std::endl;
    return true;
}

} // namespace ooc
