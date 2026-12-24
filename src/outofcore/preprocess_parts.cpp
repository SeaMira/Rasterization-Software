/**
 * @file preprocess_parts.cpp
 * @brief Splits a scene into parts that fit in RAM, prepares each one and joins their trees.
 */

#if defined(_MSC_VER) && !defined(_CRT_SECURE_NO_WARNINGS)
#define _CRT_SECURE_NO_WARNINGS
#endif

#include "outofcore/preprocess_parts.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <future>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>

#include "outofcore/bvh_builder.h"
#include "outofcore/parallel_for.h"
#include "preprocess_internal.h"

namespace ooc {

namespace {

using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;

constexpr int         kGrid = 128;            ///< Cells per axis
constexpr std::size_t kCells = static_cast<std::size_t>(kGrid) * kGrid * kGrid;
constexpr std::size_t kReadAtoms = 1u << 16;  ///< Atoms asked from the source at once
constexpr std::size_t kBufferedAtoms = 3072;  ///< Per thread and part, before writing to its file
constexpr uint64_t    kIndexMagic = 0x4F4F43494E444558ull;  // "OOCINDEX"
constexpr uint32_t    kIndexVersion = 2;

double msSince(Clock::time_point start)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

#pragma pack(push, 1)
/** An atom in the file of its part. */
struct Record {
    glm::vec4 atom;
    uint32_t  id;
    uint8_t   color;
};
#pragma pack(pop)

struct FileCloser { void operator()(FILE* f) const { if (f) std::fclose(f); } };
using File = std::unique_ptr<FILE, FileCloser>;

struct Box {
    glm::vec3 lo{1e30f}, hi{-1e30f};
    float area() const {
        const glm::vec3 e = glm::max(hi - lo, glm::vec3(0.0f));
        return 2.0f * (e.x * e.y + e.y * e.z + e.z * e.x);
    }
};

/** Reads the whole source by ranges on all threads: fn(thread, first, count, atoms, colors). */
template <class F>
void forAtoms(const AtomSource& source, F&& fn)
{
    std::atomic<uint64_t> next{0};
    const uint64_t total = source.size();
    ThreadPool::get().run([&](int t) {
        std::vector<glm::vec4> atoms(kReadAtoms);
        std::vector<uint8_t> colors(kReadAtoms);
        for (uint64_t first = next.fetch_add(kReadAtoms); first < total; first = next.fetch_add(kReadAtoms)) {
            const std::size_t count = static_cast<std::size_t>(std::min<uint64_t>(kReadAtoms, total - first));
            source.read(first, count, atoms.data(), colors.data());
            fn(t, first, count, atoms.data(), colors.data());
        }
    });
}

// ─────────────────── 1. Box and grid ───────────────────

struct Grid {
    glm::vec3 lo, cell, scale;

    Grid(const glm::vec3& boxLo, const glm::vec3& boxHi) : lo(boxLo)
    {
        const glm::vec3 size = glm::max(boxHi - boxLo, glm::vec3(1e-6f));
        cell = size / static_cast<float>(kGrid);
        scale = static_cast<float>(kGrid) / size;
    }
    static std::size_t index(const glm::ivec3& c)
    {
        return (static_cast<std::size_t>(c.z) * kGrid + c.y) * kGrid + c.x;
    }
    std::size_t of(const glm::vec4& atom) const
    {
        const glm::ivec3 c((glm::vec3(atom) - lo) * scale);
        return index(glm::clamp(c, glm::ivec3(0), glm::ivec3(kGrid - 1)));
    }
};

/** How many atoms there are in any box of cells. */
class Counts {
public:
    explicit Counts(const std::vector<uint64_t>& cells) : m_sum(static_cast<std::size_t>(kSide) * kSide * kSide, 0)
    {
        for (int z = 0; z < kGrid; z++)
            for (int y = 0; y < kGrid; y++)
                for (int x = 0; x < kGrid; x++)
                    m_sum[at(x + 1, y + 1, z + 1)] = cells[Grid::index({x, y, z})] +
                        get(x, y + 1, z + 1) + get(x + 1, y, z + 1) + get(x + 1, y + 1, z) -
                        get(x, y, z + 1) - get(x, y + 1, z) - get(x + 1, y, z) + get(x, y, z);
    }
    /** In the cells [a, b). */
    uint64_t in(const glm::ivec3& a, const glm::ivec3& b) const
    {
        return get(b.x, b.y, b.z) - get(a.x, b.y, b.z) - get(b.x, a.y, b.z) - get(b.x, b.y, a.z) +
               get(a.x, a.y, b.z) + get(a.x, b.y, a.z) + get(b.x, a.y, a.z) - get(a.x, a.y, a.z);
    }

private:
    static constexpr int kSide = kGrid + 1;
    static std::size_t at(int x, int y, int z) { return (static_cast<std::size_t>(z) * kSide + y) * kSide + x; }
    uint64_t get(int x, int y, int z) const { return m_sum[at(x, y, z)]; }
    std::vector<uint64_t> m_sum;
};

// ─────────────────── 2. Parts ───────────────────

/** A node of the binary tree over the parts. */
struct TopNode {
    int left = -1, right = -1;
    int part = -1;  ///< For a leaf
    Box box;        ///< Filled once the parts are ready
};

struct Partition {
    const Grid&   grid;
    const Counts& counts;
    uint64_t      limit;
    std::vector<TopNode>  nodes;
    std::vector<uint32_t> partOfCell = std::vector<uint32_t>(kCells, 0);  ///< The first one of the cell...
    std::vector<uint32_t> sharedBy;  ///< ...and, for that part, how many consecutive ones share the cell

    int add(int left, int right, int part = -1)
    {
        TopNode node;
        node.left = left;
        node.right = right;
        node.part = part;
        nodes.push_back(node);
        return static_cast<int>(nodes.size()) - 1;
    }

    /** Usually one part. Several for a single cell with more atoms than a part holds. */
    int leaves(uint32_t parts)
    {
        if (parts == 1) {
            sharedBy.push_back(1);
            return add(-1, -1, static_cast<int>(sharedBy.size()) - 1);
        }
        const int left = leaves(parts / 2);
        const int right = leaves(parts - parts / 2);
        return add(left, right);
    }

    float area(const glm::ivec3& a, const glm::ivec3& b) const
    {
        return Box{glm::vec3(a) * grid.cell, glm::vec3(b) * grid.cell}.area();
    }

    /** @return the index in nodes of the tree over the cells [a, b). */
    int split(glm::ivec3 a, glm::ivec3 b)
    {
        const uint64_t total = counts.in(a, b);
        for (int axis = 0; axis < 3; axis++) {  // leave out the empty sides
            auto empty = [&](int from, int to) {
                glm::ivec3 lo = a, hi = b;
                lo[axis] = from;
                hi[axis] = to;
                return counts.in(lo, hi) == 0;
            };
            while (b[axis] - a[axis] > 1 && empty(a[axis], a[axis] + 1)) a[axis]++;
            while (b[axis] - a[axis] > 1 && empty(b[axis] - 1, b[axis])) b[axis]--;
        }
        if (total <= limit || b - a == glm::ivec3(1)) {
            const uint32_t parts = static_cast<uint32_t>(std::max<uint64_t>(1, (total + limit - 1) / limit));
            const std::size_t first = sharedBy.size();
            for (int z = a.z; z < b.z; z++)
                for (int y = a.y; y < b.y; y++)
                    for (int x = a.x; x < b.x; x++) partOfCell[Grid::index({x, y, z})] = static_cast<uint32_t>(first);
            const int node = leaves(parts);
            sharedBy[first] = parts;
            return node;
        }
        // Surface area heuristic over the planes of the grid. A plane that leaves almost everything on
        // one side is only taken when there is no other: the parts would have very different sizes.
        // There is always one, because the empty sides are gone.
        float best = 1e38f;
        glm::ivec3 upper = b, lower = a;
        for (const uint64_t least : {std::max<uint64_t>(1, total / 8), uint64_t(1)}) {
            for (int axis = 0; axis < 3; axis++)
                for (int k = a[axis] + 1; k < b[axis]; k++) {
                    glm::ivec3 leftEnd = b, rightStart = a;
                    leftEnd[axis] = rightStart[axis] = k;
                    const uint64_t left = counts.in(a, leftEnd), right = total - left;
                    if (std::min(left, right) < least) continue;
                    const float cost = area(a, leftEnd) * static_cast<float>(left) +
                                       area(rightStart, b) * static_cast<float>(right);
                    if (cost < best) {
                        best = cost;
                        upper = leftEnd;
                        lower = rightStart;
                    }
                }
            if (best < 1e38f) break;
        }
        const int left = split(a, upper);
        const int right = split(lower, b);
        return add(left, right);
    }

    uint32_t partOf(const glm::vec4& atom, uint64_t id) const
    {
        const uint32_t first = partOfCell[grid.of(atom)];
        const uint32_t sharing = sharedBy[first];
        return sharing == 1 ? first : first + static_cast<uint32_t>(((id * 0x9E3779B97F4A7C15ull) >> 32) % sharing);
    }
};

// ─────────────────── 3. One file per part ───────────────────

/** Temporary files, removed at the end whatever happens. */
struct PartFiles {
    std::vector<std::string> paths;
    ~PartFiles() { for (const std::string& p : paths) remove(p); }
    static void remove(const std::string& path) { std::error_code ec; fs::remove(path, ec); }
};

void scatter(const AtomSource& source, const Partition& partition, const PartFiles& files)
{
    const std::size_t parts = files.paths.size();
#ifdef _MSC_VER
    _setmaxstdio(static_cast<int>(std::clamp<std::size_t>(parts + 64, 512, 8192)));
#endif
    std::vector<File> out;
    for (const std::string& path : files.paths) {
        out.emplace_back(std::fopen(path.c_str(), "wb"));
        if (!out.back()) throw std::runtime_error("[OOC] cannot write " + path);
        std::setvbuf(out.back().get(), nullptr, _IONBF, 0);  // the writes are already big
    }
    std::vector<std::mutex> locks(parts);
    std::atomic<bool> failed{false};
    auto flush = [&](std::size_t part, std::vector<Record>& records) {
        std::lock_guard<std::mutex> lock(locks[part]);
        if (std::fwrite(records.data(), sizeof(Record), records.size(), out[part].get()) != records.size()) failed = true;
        records.clear();
    };

    std::vector<std::vector<std::vector<Record>>> buffers(ThreadPool::get().size(), std::vector<std::vector<Record>>(parts));
    forAtoms(source, [&](int t, uint64_t first, std::size_t count, const glm::vec4* atoms, const uint8_t* colors) {
        if (failed) return;
        for (std::size_t i = 0; i < count; i++) {
            const uint32_t part = partition.partOf(atoms[i], first + i);
            std::vector<Record>& buffer = buffers[t][part];
            if (buffer.capacity() == 0) buffer.reserve(kBufferedAtoms);
            buffer.push_back({atoms[i], static_cast<uint32_t>(first + i), colors[i]});
            if (buffer.size() == kBufferedAtoms) flush(part, buffer);
        }
    });
    for (auto& perThread : buffers)
        for (std::size_t p = 0; p < parts; p++)
            if (!perThread[p].empty()) flush(p, perThread[p]);
    for (File& f : out)
        if (std::fclose(f.release()) != 0) failed = true;
    if (failed) throw std::runtime_error("[OOC] could not write the atoms of the parts (is the disk full?)");
}

// ─────────────────── 4. One part ───────────────────

struct PartAtoms {
    std::vector<glm::vec4> atoms;
    std::vector<uint32_t>  ids;
    std::vector<uint8_t>   colors;
};

/**
 * Puts the atoms in the order of the scene. The threads write them in a different order every time,
 * and ties in the BVH would give other blocks: the same scene must give the same file.
 */
void sortByIds(PartAtoms& part)
{
    std::vector<uint64_t> order(part.ids.size());  // the number of the atom, then where it is
    for (std::size_t i = 0; i < order.size(); i++) order[i] = (static_cast<uint64_t>(part.ids[i]) << 32) | i;
    std::sort(order.begin(), order.end());
    const auto from = [&](std::size_t i) { return static_cast<uint32_t>(order[i]); };
    {
        std::vector<glm::vec4> atoms(order.size());
        for (std::size_t i = 0; i < order.size(); i++) atoms[i] = part.atoms[from(i)];
        part.atoms.swap(atoms);
    }
    std::vector<uint8_t> colors(order.size());
    for (std::size_t i = 0; i < order.size(); i++) colors[i] = part.colors[from(i)];
    part.colors.swap(colors);
    for (std::size_t i = 0; i < order.size(); i++) part.ids[i] = static_cast<uint32_t>(order[i] >> 32);
}

/** Reads the file of a part, in the order of the scene, and deletes it. */
PartAtoms loadPart(const std::string& path)
{
    PartAtoms part;
    const std::size_t count = static_cast<std::size_t>(fs::file_size(path)) / sizeof(Record);
    part.atoms.resize(count);
    part.ids.resize(count);
    part.colors.resize(count);
    File f(std::fopen(path.c_str(), "rb"));
    if (!f) throw std::runtime_error("[OOC] cannot read " + path);
    std::vector<Record> records(1u << 18);
    for (std::size_t done = 0; done < count;) {
        const std::size_t n = std::fread(records.data(), sizeof(Record), std::min(records.size(), count - done), f.get());
        if (n == 0) throw std::runtime_error("[OOC] cannot read " + path);
        for (std::size_t i = 0; i < n; i++) {
            part.atoms[done + i]  = records[i].atom;
            part.ids[done + i]    = records[i].id;
            part.colors[done + i] = records[i].color;
        }
        done += n;
    }
    f.reset();
    PartFiles::remove(path);
    sortByIds(part);
    return part;
}

/** What is left of a part once its blocks are in the file. Nodes, blocks and proxies count from 0. */
struct PartTree {
    std::vector<OocOctreeNode> nodes;
    std::vector<glm::vec4>     lodAtoms;
    std::vector<uint32_t>      lodInfo;
    std::vector<detail::Proxy> root;
    int                        firstBlock = 0;
};

// ─────────────────── 5. The tree over the parts ───────────────────

struct Joiner {
    std::vector<TopNode>&         top;
    const std::vector<PartTree>&  parts;
    PreprocessResult&             result;
    std::vector<int>              rootOf;    ///< Node of the result that is the root of every part
    std::vector<int>              interior;  ///< Nodes of the result made here, parents first

    Box fillBoxes(int n)
    {
        Box box;
        if (top[n].part >= 0) {
            const OocOctreeNode& root = parts[top[n].part].nodes[0];
            box = {root.aabbMin, root.aabbMax};
        } else {
            const Box l = fillBoxes(top[n].left), r = fillBoxes(top[n].right);
            box = {glm::min(l.lo, r.lo), glm::max(l.hi, r.hi)};
        }
        top[n].box = box;
        return box;
    }

    /** As the 8-wide collapse of bvh_builder.cpp: the biggest child is opened until there are 8. */
    void emit(int at, int n)
    {
        if (top[n].part >= 0) {
            rootOf[top[n].part] = at;
            return;
        }
        std::vector<int> kids{top[n].left, top[n].right};
        while (kids.size() < 8) {
            int open = -1;
            for (int i = 0; i < static_cast<int>(kids.size()); i++)
                if (top[kids[i]].part < 0 && (open < 0 || top[kids[i]].box.area() > top[kids[open]].box.area())) open = i;
            if (open < 0) break;
            const TopNode parent = top[kids[open]];
            kids[open] = parent.left;
            kids.insert(kids.begin() + open + 1, parent.right);
        }
        const int base = static_cast<int>(result.octreeNodes.size());
        result.octreeNodes.resize(base + kids.size());
        OocOctreeNode& node = result.octreeNodes[at];
        node = {};
        node.aabbMin = top[n].box.lo;
        node.aabbMax = top[n].box.hi;
        node.lodOffset = -1;
        node.childBaseIndex = base;
        node.childMask = static_cast<uint8_t>((1u << kids.size()) - 1u);
        node.blockRangeStart = node.blockRangeEnd = -1;
        interior.push_back(at);
        for (std::size_t i = 0; i < kids.size(); i++) emit(base + static_cast<int>(i), kids[i]);
    }

    void join(int root)
    {
        rootOf.assign(parts.size(), 0);
        fillBoxes(root);
        result.octreeNodes.assign(1, {});
        emit(0, root);

        std::vector<std::vector<detail::Proxy>> proxies(result.octreeNodes.size());
        for (std::size_t p = 0; p < parts.size(); p++) {
            const PartTree& part = parts[p];
            // The root takes the place kept for it; the others follow at the end, still parents first.
            const int nodeShift = static_cast<int>(result.octreeNodes.size()) - 1;
            const int lodShift = static_cast<int>(result.lodAtoms.size());
            for (std::size_t i = 0; i < part.nodes.size(); i++) {
                OocOctreeNode node = part.nodes[i];
                if (node.childBaseIndex >= 0) {
                    node.childBaseIndex += nodeShift;
                } else {
                    node.blockRangeStart += part.firstBlock;
                    node.blockRangeEnd += part.firstBlock;
                }
                if (node.lodOffset >= 0) node.lodOffset += lodShift;
                if (i == 0) result.octreeNodes[rootOf[p]] = node;
                else result.octreeNodes.push_back(node);
            }
            result.lodAtoms.insert(result.lodAtoms.end(), part.lodAtoms.begin(), part.lodAtoms.end());
            result.lodInfo.insert(result.lodInfo.end(), part.lodInfo.begin(), part.lodInfo.end());
            proxies[rootOf[p]] = part.root;
        }
        for (auto it = interior.rbegin(); it != interior.rend(); ++it) {
            OocOctreeNode& node = result.octreeNodes[*it];
            std::vector<detail::Proxy>& lod = proxies[*it];
            int child = node.childBaseIndex;
            for (int bit = 0; bit < 8; bit++) {
                if (!(node.childMask & (1u << bit))) continue;
                lod.insert(lod.end(), proxies[child].begin(), proxies[child].end());
                child++;
            }
            detail::subsampleProxies(lod);
            detail::storeProxies(node, lod, result.lodAtoms, result.lodInfo);
        }
    }
};

// ─────────────────── Reuse ───────────────────

struct IndexHeader {
    uint64_t  magic = kIndexMagic;
    uint32_t  version = kIndexVersion;
    uint32_t  blockFileVersion = OOC_BLOCK_FILE_VERSION;
    uint64_t  signature = 0;
    uint64_t  blockFileBytes = 0;
    uint64_t  blocks = 0, nodes = 0, proxies = 0, palette = 0;
    glm::vec3 sceneMin{0.0f}, sceneMax{0.0f};
    int32_t   treeDepth = 0;
    uint32_t  reserved = 0;
};

template <class T>
bool put(FILE* f, const std::vector<T>& v)
{
    return std::fwrite(v.data(), sizeof(T), v.size(), f) == v.size();
}

template <class T>
bool get(FILE* f, std::vector<T>& v, uint64_t n)
{
    v.resize(static_cast<std::size_t>(n));
    return std::fread(v.data(), sizeof(T), v.size(), f) == v.size();
}

void saveIndex(const std::string& path, uint64_t signature, const PreprocessResult& r)
{
    IndexHeader h;
    h.signature = signature;
    h.blockFileBytes = r.metrics.blockFileBytes;
    h.blocks = r.blocks.size();
    h.nodes = r.octreeNodes.size();
    h.proxies = r.lodAtoms.size();
    h.palette = r.palette.size();
    h.sceneMin = r.sceneMin;
    h.sceneMax = r.sceneMax;
    h.treeDepth = r.treeDepth;
    File f(std::fopen(path.c_str(), "wb"));
    const bool ok = f && std::fwrite(&h, sizeof(h), 1, f.get()) == 1 && put(f.get(), r.blocks) && put(f.get(), r.octreeNodes) &&
                    put(f.get(), r.lodAtoms) && put(f.get(), r.lodInfo) && put(f.get(), r.palette);
    if (f && std::fclose(f.release()) == 0 && ok) return;
    std::cerr << "[OOC] could not write " << path << ": the scene will be prepared again next time" << std::endl;
    PartFiles::remove(path);
}

bool loadIndex(const std::string& path, uint64_t signature, PreprocessResult& r)
{
    File f(std::fopen(path.c_str(), "rb"));
    IndexHeader h;
    if (!f || std::fread(&h, sizeof(h), 1, f.get()) != 1) return false;
    std::error_code ec;
    if (h.magic != kIndexMagic || h.version != kIndexVersion || h.blockFileVersion != OOC_BLOCK_FILE_VERSION ||
        h.signature != signature || fs::file_size(r.blockFilePath, ec) != h.blockFileBytes || ec)
        return false;
    if (!get(f.get(), r.blocks, h.blocks) || !get(f.get(), r.octreeNodes, h.nodes) || !get(f.get(), r.lodAtoms, h.proxies) ||
        !get(f.get(), r.lodInfo, h.proxies) || !get(f.get(), r.palette, h.palette))
        return false;
    r.sceneMin = h.sceneMin;
    r.sceneMax = h.sceneMax;
    r.treeDepth = h.treeDepth;
    r.metrics.blockFileBytes = static_cast<std::size_t>(h.blockFileBytes);
    return true;
}

/** The leaves refer to the blocks through this buffer; here it is always the identity. */
void fillBlockIndex(PreprocessResult& r)
{
    r.blockIndexBuffer.resize(r.blocks.size());
    for (std::size_t i = 0; i < r.blocks.size(); i++) r.blockIndexBuffer[i] = static_cast<uint32_t>(i);
}

} // namespace

PreprocessResult preprocessInParts(const AtomSource& source, const std::string& outputDir, const OocConfig& config,
                                   uint64_t atomsPerPart, bool reuse)
{
    PreprocessResult result{};
    const uint64_t numAtoms = source.size();
    if (numAtoms == 0) return result;
    if (numAtoms >= 0xFFFFFFFFull)
        throw std::runtime_error("[OOC] " + std::to_string(numAtoms) + " atoms: the limit is 2^32 - 2");
    atomsPerPart = std::clamp<uint64_t>(atomsPerPart, static_cast<uint64_t>(config.atomsPerBlock), 0x7FFFFFFFull);

    fs::create_directories(outputDir);
    result.blockFilePath = outputDir + "/parts_blocks.bin";
    const std::string indexPath = outputDir + "/parts_index.bin";
    uint64_t signature = source.signature();
    for (const uint64_t v : {numAtoms, atomsPerPart, uint64_t(config.atomsPerBlock), uint64_t(config.blocksPerLeaf), uint64_t(config.compactBlocks)})
        signature = (signature ^ v) * 0x100000001B3ull;

    const auto start = Clock::now();
    if (reuse && loadIndex(indexPath, signature, result)) {
        fillBlockIndex(result);
        detail::measure(result);
        std::cout << "[OOC] Reused " << result.blockFilePath << ": " << numAtoms << " atoms, " << result.blocks.size()
                  << " blocks, index read in " << msSince(start) << " ms" << std::endl;
        return result;
    }
    PartFiles::remove(indexPath);  // the block file is about to change
    PartFiles::remove(result.blockFilePath);

    std::error_code ec;
    // A part leaves the disk before its blocks are written, so the total hardly grows.
    const uint64_t needed = numAtoms * (sizeof(Record) + 1) + 2ull * atomsPerPart * sizeof(Record);
    const fs::space_info disk = fs::space(outputDir, ec);
    if (!ec && disk.available < needed)
        throw std::runtime_error("[OOC] preparing the scene needs " + std::to_string((needed >> 30) + 1) + " GiB free in " +
                                 fs::absolute(outputDir).string() + " and there are " + std::to_string(disk.available >> 30));

    std::cout << "[OOC] Preprocessing " << numAtoms << " atoms in parts of up to " << atomsPerPart << "..." << std::endl;

    // ── 1. Box of the scene and atoms per cell ──
    struct Bounds { Box centers, scene; };
    std::vector<Bounds> bounds(ThreadPool::get().size());
    forAtoms(source, [&](int t, uint64_t, std::size_t count, const glm::vec4* atoms, const uint8_t*) {
        Bounds b = bounds[t];
        for (std::size_t i = 0; i < count; i++) {
            const glm::vec3 p(atoms[i]);
            b.centers.lo = glm::min(b.centers.lo, p);
            b.centers.hi = glm::max(b.centers.hi, p);
            b.scene.lo = glm::min(b.scene.lo, p - atoms[i].w);
            b.scene.hi = glm::max(b.scene.hi, p + atoms[i].w);
        }
        bounds[t] = b;
    });
    Bounds all;
    for (const Bounds& b : bounds) {
        all.centers = {glm::min(all.centers.lo, b.centers.lo), glm::max(all.centers.hi, b.centers.hi)};
        all.scene = {glm::min(all.scene.lo, b.scene.lo), glm::max(all.scene.hi, b.scene.hi)};
    }
    result.sceneMin = all.scene.lo;
    result.sceneMax = all.scene.hi;

    const Grid grid(all.centers.lo, all.centers.hi);
    std::vector<uint64_t> cells(kCells, 0);
    {
        std::vector<std::vector<uint32_t>> perThread(ThreadPool::get().size());
        forAtoms(source, [&](int t, uint64_t, std::size_t count, const glm::vec4* atoms, const uint8_t*) {
            if (perThread[t].empty()) perThread[t].assign(kCells, 0);
            for (std::size_t i = 0; i < count; i++) perThread[t][grid.of(atoms[i])]++;
        });
        for (const auto& counts : perThread)
            for (std::size_t i = 0; i < counts.size(); i++) cells[i] += counts[i];
    }

    // ── 2. Parts ──
    const Counts counts(cells);
    Partition partition{grid, counts, atomsPerPart};
    const int topRoot = partition.split(glm::ivec3(0), glm::ivec3(kGrid));
    const std::size_t numParts = partition.sharedBy.size();
    const double msSplit = msSince(start);
    std::cout << "[OOC] " << numParts << " parts, chosen in " << msSplit << " ms" << std::endl;

    // ── 3. Every atom to the file of its part ──
    const auto scatterStart = Clock::now();
    PartFiles files;
    for (std::size_t p = 0; p < numParts; p++) files.paths.push_back(outputDir + "/part_" + std::to_string(p) + ".tmp");
    scatter(source, partition, files);
    const double msScatter = msSince(scatterStart);
    std::cout << "[OOC] Atoms given to their parts in " << msScatter << " ms" << std::endl;

    // ── 4. Every part as a scene of its own; the next one is read meanwhile ──
    result.palette = source.palette();
    detail::BlockWriter writer;
    if (!writer.open(result.blockFilePath, config.atomsPerBlock, config.compactBlocks)) throw std::runtime_error("[OOC] no block file");
    std::vector<PartTree> trees(numParts);
    double msWait = 0.0, msOrder = 0.0, msBlocks = 0.0, msTree = 0.0;
    std::future<PartAtoms> next = std::async(std::launch::async, loadPart, files.paths[0]);
    for (std::size_t p = 0; p < numParts; p++) {
        auto t = Clock::now();
        auto lap = [&t](double& total) { total += msSince(t); t = Clock::now(); };
        const PartAtoms atoms = next.get();
        if (p + 1 < numParts) next = std::async(std::launch::async, loadPart, files.paths[p + 1]);
        lap(msWait);
        if (atoms.atoms.empty()) throw std::runtime_error("[OOC] a part has no atoms");

        const uint32_t count = static_cast<uint32_t>(atoms.atoms.size());
        const BvhOrder order = buildBvhOrder(atoms.atoms.data(), count, config.atomsPerBlock);
        lap(msOrder);

        PreprocessResult part{};
        std::vector<uint32_t> blockRgb;
        const detail::AtomView view{atoms.atoms.data(), atoms.ids.data(),
                                    result.palette.empty() ? nullptr : atoms.colors.data(), result.palette.data()};
        if (!writer.append(view, [&](std::size_t i) { return order.atoms[i]; }, count, true, part.blocks, blockRgb))
            throw std::runtime_error("[OOC] could not write the block file");
        lap(msBlocks);

        part.octreeNodes = buildBvhHierarchy(part.blocks.data(), static_cast<uint32_t>(part.blocks.size()), order.split,
                                             config.blocksPerLeaf, part.blockIndexBuffer);
        trees[p].root = detail::buildProxies(part, blockRgb);
        trees[p].nodes = std::move(part.octreeNodes);
        trees[p].lodAtoms = std::move(part.lodAtoms);
        trees[p].lodInfo = std::move(part.lodInfo);
        trees[p].firstBlock = static_cast<int>(result.blocks.size());
        result.blocks.insert(result.blocks.end(), part.blocks.begin(), part.blocks.end());
        lap(msTree);
        std::cout << "\r[OOC] Part " << p + 1 << " of " << numParts << std::flush;
    }
    std::cout << std::endl;
    if (!writer.close(result.sceneMin, result.sceneMax)) throw std::runtime_error("[OOC] could not finish the block file");

    // ── 5. One tree ──
    const auto joinStart = Clock::now();
    Joiner{partition.nodes, trees, result, {}, {}}.join(topRoot);
    fillBlockIndex(result);
    result.treeDepth = detail::hierarchyDepth(result.octreeNodes);
    result.metrics.blockFileBytes = static_cast<std::size_t>(writer.bytes());
    result.metrics.msMortonPipeline = msSplit + msScatter + msWait + msOrder;
    result.metrics.msBlocksAndFile = msBlocks;
    result.metrics.msOctreeBuild = msTree + msSince(joinStart);
    detail::measure(result);
    saveIndex(indexPath, signature, result);

    std::cout << "[OOC] " << result.blocks.size() << " blocks, " << result.octreeNodes.size() << " nodes, depth "
              << result.treeDepth << ", " << result.lodAtoms.size() << " proxies, block file "
              << (result.metrics.blockFileBytes >> 20) << " MiB, RAM structures "
              << (result.metrics.hostStructuresBytes >> 20) << " MiB" << std::endl;
    std::cout << "[OOC] Prepared in " << msSince(start) / 1000.0 << " s: split " << msSplit / 1000.0 << ", scatter "
              << msScatter / 1000.0 << ", wait for the disk " << msWait / 1000.0 << ", BVH " << msOrder / 1000.0
              << ", blocks " << msBlocks / 1000.0 << ", trees " << msTree / 1000.0 << std::endl;
    return result;
}

} // namespace ooc
