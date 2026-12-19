/**
 * @file bvh_builder.cpp
 * @brief Top-down binned SAH over atoms, snapped to whole blocks, and its 8-wide collapse.
 *
 * Big nodes (more than kLocalAtoms atoms) are split one after the other with every thread
 * working inside the node, reaching the atoms through the order array. Once a node is small
 * its atoms are copied to a private array and a single thread builds the whole subtree there,
 * so the many levels below read contiguous memory; different subtrees run in parallel.
 */

#include "outofcore/bvh_builder.h"
#include "outofcore/parallel_for.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>

namespace ooc {

namespace {

constexpr int    kBins         = 64;               // SAH bins per axis
constexpr int    kSelectBins   = 256;              // bins of the exact selection
constexpr size_t kSelectWindow = 4096;             // below this many candidates, nth_element finishes
constexpr size_t kLocalAtoms   = size_t(1) << 17;  // subtrees up to this size are built on a local copy
constexpr int    kMedianDepth  = 64;               // deeper than this, split at the median: bounds the depth

struct Box {
    glm::vec3 lo{1e30f}, hi{-1e30f};
    void add(glm::vec3 l, glm::vec3 h) { lo = glm::min(lo, l); hi = glm::max(hi, h); }
    void add(const Box& b) { add(b.lo, b.hi); }
    float area() const {
        if (hi.x < lo.x) return 0.0f;
        const glm::vec3 e = hi - lo;
        return 2.0f * (e.x * e.y + e.y * e.z + e.z * e.x);
    }
};

struct Atom { glm::vec3 p; float r; };

struct Hist {
    uint32_t count[3][kBins] = {};
    Box      box[3][kBins];
};

int binOf(float f, int bins) {
    return f > 0.0f ? (f < static_cast<float>(bins) ? static_cast<int>(f) : bins - 1) : 0;  // also maps NaN to 0
}

// ───────────────────────── the two ways of reaching the atoms ─────────────────────────

/** The whole scene: atoms are reached through the order array, all threads work inside a node. */
struct OrderStore {
    static constexpr bool kBig = true;
    const glm::vec4* atoms;
    uint32_t*        order;
    uint32_t*        scratch;  // same size as order

    int  chunks(size_t m) const { return chunksFor(m); }
    template <class F>
    void forChunks(size_t a, size_t b, int chunks, F&& fn) const {
        parallelChunks(b - a, chunks, [&](int c, size_t i0, size_t i1) { fn(c, a + i0, a + i1); });
    }
    Atom  at(size_t i) const { const glm::vec4& v = atoms[order[i]]; return {glm::vec3(v), v.w}; }
    float coord(size_t i, int ax) const { return atoms[order[i]][ax]; }

    /**
     * Puts the k atoms with the smallest coordinate on axis ax in [a, a + k), the rest after.
     * Narrows a window of values with histograms until few candidates remain, finds the value
     * t of the k-th atom exactly, then scatters in one pass (equal values fill the left side
     * in order). [lo, hi] are the coordinate bounds of the range.
     */
    void select(size_t a, size_t b, size_t k, int ax, float lo, float hi) const {
        const size_t m = b - a;
        const int chunks = this->chunks(m);

        size_t rank = k;
        float t = lo;
        for (;;) {
            if (!(lo < hi)) { t = lo; break; }
            const float scale = static_cast<float>(kSelectBins) / (hi - lo);
            std::vector<uint32_t> count(static_cast<size_t>(chunks) * kSelectBins, 0);
            std::vector<float> bmin(count.size(), 1e30f), bmax(count.size(), -1e30f);
            forChunks(a, b, chunks, [&](int c, size_t i0, size_t i1) {
                uint32_t* cc = &count[static_cast<size_t>(c) * kSelectBins];
                float* mn = &bmin[static_cast<size_t>(c) * kSelectBins];
                float* mx = &bmax[static_cast<size_t>(c) * kSelectBins];
                for (size_t i = i0; i < i1; i++) {
                    const float v = coord(i, ax);
                    if (v < lo || v > hi) continue;
                    const int q = binOf((v - lo) * scale, kSelectBins);
                    cc[q]++;
                    mn[q] = std::min(mn[q], v);
                    mx[q] = std::max(mx[q], v);
                }
            });
            size_t cum = 0, inBin = 0;
            int j = 0;
            for (; j < kSelectBins; j++) {
                inBin = 0;
                for (int c = 0; c < chunks; c++) inBin += count[static_cast<size_t>(c) * kSelectBins + j];
                if (rank < cum + inBin) break;
                cum += inBin;
            }
            if (j == kSelectBins) { j = kSelectBins - 1; cum -= inBin; }  // not reachable with finite coordinates
            rank -= cum;
            float jmin = 1e30f, jmax = -1e30f;
            for (int c = 0; c < chunks; c++) {
                jmin = std::min(jmin, bmin[static_cast<size_t>(c) * kSelectBins + j]);
                jmax = std::max(jmax, bmax[static_cast<size_t>(c) * kSelectBins + j]);
            }
            // The values of a bin form an interval that no other bin enters (binning is monotonic),
            // so [jmin, jmax] selects exactly this bin's atoms in the next round.
            if (inBin <= kSelectWindow) {
                std::vector<std::vector<float>> found(chunks);
                forChunks(a, b, chunks, [&](int c, size_t i0, size_t i1) {
                    for (size_t i = i0; i < i1; i++) {
                        const float v = coord(i, ax);
                        if (v >= jmin && v <= jmax) found[c].push_back(v);
                    }
                });
                std::vector<float> window;
                for (const auto& f : found) window.insert(window.end(), f.begin(), f.end());
                if (!window.empty()) {
                    rank = std::min(rank, window.size() - 1);
                    std::nth_element(window.begin(), window.begin() + rank, window.end());
                    t = window[rank];
                }
                break;
            }
            lo = jmin;
            hi = jmax;
        }

        std::vector<size_t> less(chunks, 0), equal(chunks, 0);
        forChunks(a, b, chunks, [&](int c, size_t i0, size_t i1) {
            size_t l = 0, e = 0;
            for (size_t i = i0; i < i1; i++) {
                const float v = coord(i, ax);
                l += v < t;
                e += v == t;
            }
            less[c] = l;
            equal[c] = e;
        });
        size_t totalLess = 0;
        for (size_t l : less) totalLess += l;
        size_t need = k > totalLess ? k - totalLess : 0;  // atoms equal to t that go left

        std::vector<size_t> take(chunks), leftAt(chunks), rightAt(chunks);
        size_t equalBefore = 0, left = a, right = a + k;
        for (int c = 0; c < chunks; c++) {
            take[c] = need > equalBefore ? std::min(equal[c], need - equalBefore) : 0;
            equalBefore += equal[c];
            leftAt[c] = left;
            rightAt[c] = right;
            const size_t size = m * (c + 1) / chunks - m * c / chunks;
            left += less[c] + take[c];
            right += size - less[c] - take[c];
        }
        forChunks(a, b, chunks, [&](int c, size_t i0, size_t i1) {
            size_t l = leftAt[c], r = rightAt[c], seen = 0;
            for (size_t i = i0; i < i1; i++) {
                const float v = coord(i, ax);
                if (v < t || (v == t && seen++ < take[c])) scratch[l++] = order[i];
                else scratch[r++] = order[i];
            }
        });
        forChunks(a, b, chunks, [&](int, size_t i0, size_t i1) {
            std::memcpy(order + i0, scratch + i0, (i1 - i0) * sizeof(uint32_t));
        });
    }
};

struct Rec { glm::vec3 p; float r; uint32_t id; };

/** A private copy of a small subtree's atoms, built by one thread. */
struct LocalStore {
    static constexpr bool kBig = false;
    Rec* recs;

    int  chunks(size_t) const { return 1; }
    template <class F>
    void forChunks(size_t a, size_t b, int, F&& fn) const { fn(0, a, b); }
    Atom at(size_t i) const { return {recs[i].p, recs[i].r}; }

    void select(size_t a, size_t b, size_t k, int ax, float, float) const {
        std::nth_element(recs + a, recs + a + k, recs + b,
                         [ax](const Rec& x, const Rec& y) { return x.p[ax] < y.p[ax]; });
    }
};

// ───────────────────────── the SAH decision ─────────────────────────

/**
 * Picks the axis and the number of atoms k of the left child (a multiple of apb) for the atoms
 * [a, b), or axis -1 when every atom is at the same place (any split will do).
 * Binned SAH over the centroids; the boxes of the bins include the radii. The cost is counted
 * in whole blocks, as every block costs the same however full it is.
 */
template <class Store>
void chooseSplit(const Store& s, size_t a, size_t b, uint32_t apb, int depth,
                 int& axis, size_t& k, glm::vec3& cmin, glm::vec3& cmax)
{
    const size_t m = b - a;
    const size_t nb = (m + apb - 1) / apb;
    const int chunks = s.chunks(m);

    std::vector<glm::vec3> los(chunks, glm::vec3(1e30f)), his(chunks, glm::vec3(-1e30f));
    s.forChunks(a, b, chunks, [&](int c, size_t i0, size_t i1) {
        glm::vec3 l(1e30f), h(-1e30f);
        for (size_t i = i0; i < i1; i++) {
            const glm::vec3 p = s.at(i).p;
            l = glm::min(l, p);
            h = glm::max(h, p);
        }
        los[c] = l;
        his[c] = h;
    });
    cmin = los[0];
    cmax = his[0];
    for (int c = 1; c < chunks; c++) { cmin = glm::min(cmin, los[c]); cmax = glm::max(cmax, his[c]); }
    const glm::vec3 ext = cmax - cmin;

    glm::vec3 scale(0.0f);
    for (int d = 0; d < 3; d++)
        if (ext[d] > 0.0f && std::isfinite(kBins / ext[d])) scale[d] = kBins / ext[d];

    float best = std::numeric_limits<float>::max();
    int bestAxis = -1;
    size_t bestLeft = 0;
    if (depth < kMedianDepth) {
        std::vector<Hist> hists(chunks);
        s.forChunks(a, b, chunks, [&](int c, size_t i0, size_t i1) {
            Hist& h = hists[c];
            for (size_t i = i0; i < i1; i++) {
                const Atom at = s.at(i);
                const glm::vec3 lo = at.p - at.r, hi = at.p + at.r;
                for (int d = 0; d < 3; d++) {
                    if (scale[d] <= 0.0f) continue;
                    const int q = binOf((at.p[d] - cmin[d]) * scale[d], kBins);
                    h.count[d][q]++;
                    h.box[d][q].add(lo, hi);
                }
            }
        });
        Hist& h = hists[0];
        for (int c = 1; c < chunks; c++)
            for (int d = 0; d < 3; d++)
                for (int q = 0; q < kBins; q++) {
                    h.count[d][q] += hists[c].count[d][q];
                    h.box[d][q].add(hists[c].box[d][q]);
                }

        for (int d = 0; d < 3; d++) {
            if (scale[d] <= 0.0f) continue;
            float rightArea[kBins];
            Box r;
            for (int q = kBins - 1; q > 0; q--) { r.add(h.box[d][q]); rightArea[q] = r.area(); }
            Box l;
            size_t nl = 0;
            for (int q = 1; q < kBins; q++) {
                l.add(h.box[d][q - 1]);
                nl += h.count[d][q - 1];
                if (nl == 0 || nl == m) continue;
                const float cost = l.area() * static_cast<float>((nl + apb - 1) / apb) +
                                   rightArea[q] * static_cast<float>((m - nl + apb - 1) / apb);
                if (cost < best) { best = cost; bestAxis = d; bestLeft = nl; }
            }
        }
    }

    if (bestAxis < 0) {
        // Every atom in one bin, a flat or coincident cloud, or too deep: split the widest axis in the middle.
        axis = ext.x >= ext.y && ext.x >= ext.z ? 0 : (ext.y >= ext.z ? 1 : 2);
        if (!(ext[axis] > 0.0f)) axis = -1;
        k = (nb / 2) * apb;
        return;
    }
    axis = bestAxis;
    k = std::clamp(((bestLeft + apb / 2) / apb) * apb, size_t(apb), (nb - 1) * apb);
}

// ───────────────────────── recursion ─────────────────────────

struct Builder {
    const glm::vec4*       atoms;
    uint32_t               apb;
    std::vector<uint32_t>& order;
    std::vector<uint32_t>& split;

    struct Task { size_t a, b, o; int depth; };
    std::vector<Task> tasks;  // small subtrees found while splitting the big nodes

    /** Builds the subtree of the atoms [a, b), whose root is node o of the pre-order tree. */
    template <class Store>
    void build(Store& s, size_t a, size_t b, size_t o, int depth) {
        const size_t m = b - a;
        if (m <= apb) { split[o] = 0; return; }
        if constexpr (Store::kBig) {
            if (m <= kLocalAtoms) { tasks.push_back({a, b, o, depth}); return; }
        }
        int axis;
        size_t k;
        glm::vec3 cmin, cmax;
        chooseSplit(s, a, b, apb, depth, axis, k, cmin, cmax);
        if (axis >= 0) s.select(a, b, k, axis, cmin[axis], cmax[axis]);
        const size_t leftBlocks = k / apb;
        split[o] = static_cast<uint32_t>(leftBlocks);
        build(s, a, a + k, o + 1, depth + 1);
        build(s, a + k, b, o + 2 * leftBlocks, depth + 1);
    }

    void buildLocal(const Task& t) {
        const size_t m = t.b - t.a;
        std::vector<Rec> recs(m);
        for (size_t i = 0; i < m; i++) {
            const uint32_t id = order[t.a + i];
            recs[i] = {glm::vec3(atoms[id]), atoms[id].w, id};
        }
        LocalStore s{recs.data()};
        build(s, 0, m, t.o, t.depth);
        for (size_t i = 0; i < m; i++) order[t.a + i] = recs[i].id;
    }
};

// ───────────────────────── 8-wide collapse ─────────────────────────

struct Bin { uint32_t o, b0, nb; };  // a node of the binary tree: pre-order index, first block, block count

struct Collapser {
    const OocBlockMetadata*      blocks;
    const std::vector<uint32_t>& split;
    uint32_t                     leafBlocks;
    std::vector<Box>             box;  // of every binary node
    std::vector<OocOctreeNode>   nodes;

    Bin left(const Bin& n) const  { return {n.o + 1, n.b0, split[n.o]}; }
    Bin right(const Bin& n) const { return {n.o + 2 * split[n.o], n.b0 + split[n.o], n.nb - split[n.o]}; }

    void fillBoxes(const Bin& n) {
        if (n.nb == 1) {
            box[n.o].add(blocks[n.b0].aabbMin, blocks[n.b0].aabbMax);
            return;
        }
        const Bin l = left(n), r = right(n);
        fillBoxes(l);
        fillBoxes(r);
        box[n.o].add(box[l.o]);
        box[n.o].add(box[r.o]);
    }

    void emit(size_t nodeIdx, const Bin& n) {
        {
            OocOctreeNode& node = nodes[nodeIdx];
            node = {};
            node.aabbMin = box[n.o].lo;
            node.aabbMax = box[n.o].hi;
            node.lodOffset = -1;
            node.childBaseIndex = -1;
            node.blockRangeStart = static_cast<int32_t>(n.b0);
            node.blockRangeEnd = static_cast<int32_t>(n.b0 + n.nb);
        }
        if (n.nb <= leafBlocks) return;

        // Open the child with the largest area until there are 8 (children stay in tree order).
        std::vector<Bin> kids = {left(n), right(n)};
        while (kids.size() < 8) {
            int open = -1;
            float openArea = -1.0f;
            for (int i = 0; i < static_cast<int>(kids.size()); i++) {
                if (kids[i].nb <= leafBlocks) continue;
                const float area = box[kids[i].o].area();
                if (area > openArea) { openArea = area; open = i; }
            }
            if (open < 0) break;
            const Bin parent = kids[open];
            kids[open] = left(parent);
            kids.insert(kids.begin() + open + 1, right(parent));
        }

        const size_t base = nodes.size();
        nodes.resize(base + kids.size());
        OocOctreeNode& node = nodes[nodeIdx];
        node.childBaseIndex = static_cast<int32_t>(base);
        node.childMask = static_cast<uint8_t>((1u << kids.size()) - 1u);
        node.blockRangeStart = node.blockRangeEnd = -1;
        for (size_t i = 0; i < kids.size(); i++) emit(base + i, kids[i]);
    }
};

} // anonymous namespace

BvhOrder buildBvhOrder(const glm::vec4* atoms, uint32_t numAtoms, int atomsPerBlock)
{
    BvhOrder result;
    if (numAtoms == 0) return result;

    const uint32_t apb = static_cast<uint32_t>(std::max(1, atomsPerBlock));
    const size_t numBlocks = (static_cast<size_t>(numAtoms) + apb - 1) / apb;
    result.atoms.resize(numAtoms);
    result.split.assign(2 * numBlocks - 1, 0);
    parallelChunks(numAtoms, chunksFor(numAtoms), [&](int, size_t i0, size_t i1) {
        std::iota(result.atoms.begin() + i0, result.atoms.begin() + i1, static_cast<uint32_t>(i0));
    });

    // The scratch of the partition is only needed while nodes are split with all threads.
    std::vector<uint32_t> scratch(numAtoms > kLocalAtoms ? numAtoms : 0);
    Builder builder{atoms, apb, result.atoms, result.split, {}};
    OrderStore store{atoms, result.atoms.data(), scratch.data()};
    builder.build(store, 0, numAtoms, 0, 0);
    { std::vector<uint32_t>().swap(scratch); }
    parallelForEach(builder.tasks.size(), [&](size_t i) { builder.buildLocal(builder.tasks[i]); });
    return result;
}

std::vector<OocOctreeNode> buildBvhHierarchy(
    const OocBlockMetadata* blocks,
    uint32_t numBlocks,
    const std::vector<uint32_t>& split,
    int blocksPerLeaf,
    std::vector<uint32_t>& indexBuffer)
{
    Collapser c{blocks, split, static_cast<uint32_t>(std::max(1, blocksPerLeaf)), {}, {}};
    indexBuffer.clear();
    if (numBlocks == 0) return c.nodes;

    indexBuffer.resize(numBlocks);
    std::iota(indexBuffer.begin(), indexBuffer.end(), 0u);
    c.box.resize(split.size());
    c.fillBoxes({0, 0, numBlocks});
    c.nodes.resize(1);
    c.emit(0, {0, 0, numBlocks});
    return std::move(c.nodes);
}

} // namespace ooc
