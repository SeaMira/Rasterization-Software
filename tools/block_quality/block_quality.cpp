// block_quality: measures how good different partitions of the atoms into fixed-size blocks are
// for view culling (frustum, Hi-Z occlusion, cache traffic, far-away proxies).
//
// Usage:
//   block_quality blocks    <file.bin> <views> <atoms_per_block> <pool_fraction>
//   block_quality proxies   <file.bin> <atoms_per_block>
//   block_quality occlusion <file.bin> <views> <atoms_per_block>
//
// <file.bin> holds records of 4 floats (x, y, z, radius), see prepare_scenes.py.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <list>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

using std::max;
using std::min;
using std::string;
using std::vector;
typedef uint32_t u32;

// ---------------------------------------------------------------------------------------------
// Basic geometry
// ---------------------------------------------------------------------------------------------

struct Vec3 {
    float x, y, z;

    float& operator[](int i) { return (&x)[i]; }
    float operator[](int i) const { return (&x)[i]; }
};

Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3 operator*(Vec3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }

float dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

Vec3 cross(Vec3 a, Vec3 b)
{
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

Vec3 normalized(Vec3 a) { return a * (1 / sqrtf(dot(a, a))); }

const float kPi = 3.14159265f;

// Axis-aligned box. A default-constructed box is empty and grows with extend().
struct Box {
    Vec3 lo{1e18f, 1e18f, 1e18f};
    Vec3 hi{-1e18f, -1e18f, -1e18f};

    void extend(const Box& other)
    {
        for (int k = 0; k < 3; k++) {
            lo[k] = min(lo[k], other.lo[k]);
            hi[k] = max(hi[k], other.hi[k]);
        }
    }

    void extendPoint(Vec3 p) { extend({p, p}); }

    // Surface area, the cost measure of the SAH. An empty box has area 0.
    float surfaceArea() const
    {
        Vec3 e = hi - lo;
        if (e.x < 0) {
            return 0;
        }
        return 2 * (e.x * e.y + e.y * e.z + e.z * e.x);
    }

    float volume() const
    {
        Vec3 e = hi - lo;
        return e.x * e.y * e.z;
    }

    Vec3 center() const { return (lo + hi) * .5f; }
};

struct Atom {
    Vec3 position;
    float radius;

    Box box() const
    {
        Vec3 r{radius, radius, radius};
        return {position - r, position + r};
    }
};

typedef vector<Atom> Atoms;

// Reads the 16-byte (x, y, z, radius) records of a .bin file.
Atoms loadAtoms(const char* path)
{
    Atoms atoms;
    FILE* file = fopen(path, "rb");
    if (!file) {
        fprintf(stderr, "cannot open %s\n", path);
        exit(1);
    }
    Atom atom;
    while (fread(&atom, 16, 1, file) == 1) {
        atoms.push_back(atom);
    }
    fclose(file);
    return atoms;
}

// Box that contains every atom sphere.
Box boundsOfAtoms(const Atoms& atoms)
{
    Box bounds;
    for (const Atom& atom : atoms) {
        bounds.extend(atom.box());
    }
    return bounds;
}

// Box that contains the atom centers only.
Box boundsOfCenters(const Atoms& atoms)
{
    Box bounds;
    for (const Atom& atom : atoms) {
        bounds.extendPoint(atom.position);
    }
    return bounds;
}

// ---------------------------------------------------------------------------------------------
// Partitions: a permutation of the atoms cut into consecutive blocks
// ---------------------------------------------------------------------------------------------

struct Partition {
    string name;
    vector<u32> order;  // atom indices, grouped by block
    vector<u32> starts; // first position of each block in order, plus the end
    vector<Box> boxes;  // box of every block
    vector<Vec3> sphereCenters;
    vector<float> sphereRadii;
    vector<Vec3> centroids; // mean atom position of every block

    int blockCount() const { return (int)boxes.size(); }
    u32 blockBegin(int b) const { return starts[b]; }
    u32 blockEnd(int b) const { return starts[b + 1]; }
    u32 blockSize(int b) const { return starts[b + 1] - starts[b]; }
};

// Bounding sphere of one block: start at the box center and nudge it towards the farthest atom
// 40 times, keeping the smallest sphere seen. A tighter volume than the box for round blocks.
void fitBoundingSphere(Partition& part, const Atoms& atoms, int b)
{
    Vec3 center = part.boxes[b].center();
    float bestRadius = 1e18f;
    Vec3 bestCenter = center;
    for (int iteration = 0; iteration < 40; iteration++) {
        float farthest = 0;
        u32 farthestAtom = part.order[part.blockBegin(b)];
        for (u32 i = part.blockBegin(b); i < part.blockEnd(b); i++) {
            const Atom& atom = atoms[part.order[i]];
            Vec3 d = atom.position - center;
            float reach = sqrtf(dot(d, d)) + atom.radius;
            if (reach > farthest) {
                farthest = reach;
                farthestAtom = part.order[i];
            }
        }
        if (farthest < bestRadius) {
            bestRadius = farthest;
            bestCenter = center;
        }
        center = center + (atoms[farthestAtom].position - center) * (0.5f / (iteration + 2));
    }
    part.sphereCenters[b] = bestCenter;
    part.sphereRadii[b] = bestRadius;
}

// Fills the per-block data (box, centroid, bounding sphere) once order and starts are set.
void finalizePartition(Partition& part, const Atoms& atoms)
{
    int blocks = (int)part.starts.size() - 1;
    part.boxes.assign(blocks, {});
    part.sphereCenters.resize(blocks);
    part.sphereRadii.resize(blocks);
    part.centroids.resize(blocks);
    for (int b = 0; b < blocks; b++) {
        Vec3 sum{0, 0, 0};
        for (u32 i = part.blockBegin(b); i < part.blockEnd(b); i++) {
            part.boxes[b].extend(atoms[part.order[i]].box());
            sum = sum + atoms[part.order[i]].position;
        }
        part.centroids[b] = sum * (1.f / part.blockSize(b));
        fitBoundingSphere(part, atoms, b);
    }
}

// Spreads the low 10 bits of v so that two zero bits separate each one (for Morton codes).
u32 spreadBits(u32 v)
{
    v = (v | v << 16) & 0x030000FF;
    v = (v | v << 8) & 0x0300F00F;
    v = (v | v << 4) & 0x030C30C3;
    v = (v | v << 2) & 0x09249249;
    return v;
}

// The current scheme: sort atoms along a Morton curve and cut every `capacity` atoms.
Partition partitionByMorton(const Atoms& atoms, u32 capacity)
{
    Partition part;
    part.name = "fixed Morton (current)";
    int n = (int)atoms.size();
    Box bounds = boundsOfAtoms(atoms);
    Vec3 extent = bounds.hi - bounds.lo;
    vector<uint64_t> keys(n);
    for (int i = 0; i < n; i++) {
        u32 cell[3];
        for (int d = 0; d < 3; d++) {
            float unit = (atoms[i].position[d] - bounds.lo[d]) / extent[d] * 1024;
            cell[d] = min(1023.f, max(0.f, unit));
        }
        u32 code = spreadBits(cell[0]) | spreadBits(cell[1]) << 1 | spreadBits(cell[2]) << 2;
        keys[i] = (uint64_t)code << 32 | i;
    }
    std::sort(keys.begin(), keys.end());
    part.order.resize(n);
    for (int i = 0; i < n; i++) {
        part.order[i] = (u32)keys[i];
    }
    for (int i = 0; i < n; i += capacity) {
        part.starts.push_back(i);
    }
    part.starts.push_back(n);
    finalizePartition(part, atoms);
    return part;
}

// Octant of a point relative to a split center, as a number 0..7.
int octantOf(Vec3 p, Vec3 center)
{
    return (p.x >= center.x) | (p.y >= center.y) << 1 | (p.z >= center.z) << 2;
}

// Recursive octree split of the atoms in order[begin, end) into blocks of at most `capacity`.
// With `merge`, consecutive small octants are packed together into one block.
struct OctantSplitter {
    Partition& part;
    const Atoms& atoms;
    u32 capacity;
    bool merge;

    // Sorts order[begin, end) by octant and fills the 9 octant boundaries.
    void groupByOctant(u32 begin, u32 end, Vec3 center, u32 offsets[9])
    {
        u32 counts[9] = {};
        for (u32 i = begin; i < end; i++) {
            counts[octantOf(atoms[part.order[i]].position, center) + 1]++;
        }
        offsets[0] = begin;
        for (int i = 0; i < 8; i++) {
            offsets[i + 1] = offsets[i] + counts[i + 1];
        }
        vector<u32> sorted(end - begin);
        u32 cursor[8];
        memcpy(cursor, offsets, 32);
        for (u32 i = begin; i < end; i++) {
            int o = octantOf(atoms[part.order[i]].position, center);
            sorted[cursor[o]++ - begin] = part.order[i];
        }
        std::copy(sorted.begin(), sorted.end(), part.order.begin() + begin);
    }

    void split(u32 begin, u32 end, Vec3 center, float half, int depth)
    {
        if (end - begin <= capacity || depth > 20) {
            part.starts.push_back(end);
            return;
        }
        u32 offsets[9];
        groupByOctant(begin, end, center, offsets);
        u32 openBlockSize = 0;
        for (int o = 0; o < 8; o++) {
            u32 size = offsets[o + 1] - offsets[o];
            if (!size) {
                continue;
            }
            Vec3 childCenter = center;
            for (int d = 0; d < 3; d++) {
                childCenter[d] += (o >> d & 1) ? half / 2 : -half / 2;
            }
            if (merge && size <= capacity) {
                if (openBlockSize && openBlockSize + size <= capacity) {
                    part.starts.back() = offsets[o + 1];
                    openBlockSize += size;
                } else {
                    part.starts.push_back(offsets[o + 1]);
                    openBlockSize = size;
                }
            } else {
                openBlockSize = 0;
                split(offsets[o], offsets[o + 1], childCenter, half / 2, depth + 1);
            }
        }
    }
};

// Octree over the atom centers, stopping at `capacity` atoms. Blocks are the leaves (exact) or
// leaves packed together when they are small (merge).
Partition partitionByOctants(const Atoms& atoms, u32 capacity, bool merge)
{
    Partition part;
    part.name = merge ? "octants + merge" : "octants, exact";
    part.order.resize(atoms.size());
    std::iota(part.order.begin(), part.order.end(), 0);
    Box bounds = boundsOfCenters(atoms);
    Vec3 extent = bounds.hi - bounds.lo;
    float half = max(extent.x, max(extent.y, extent.z)) * .5f * 1.0001f;
    part.starts.push_back(0);
    OctantSplitter splitter{part, atoms, capacity, merge};
    splitter.split(0, (u32)atoms.size(), bounds.center(), half, 0);
    finalizePartition(part, atoms);
    return part;
}

// Best SAH split found for a range of atoms.
struct SahSplit {
    float cost = 1e30f;
    int axis = 0;
    u32 leftCount = 0;
};

// Number of atoms a group occupies once rounded up to whole blocks (when blocks must be full).
float paddedCount(u32 count, bool fullBlocks, u32 capacity)
{
    if (fullBlocks) {
        return ceilf(count / (float)capacity) * capacity;
    }
    return count;
}

// Scans 64 bins of the atom centers along one axis and keeps the cheapest split in `best`.
void scanAxisForSahSplit(const Partition& part, const Atoms& atoms, u32 begin, u32 end, int axis,
                         const Box& centerBounds, bool fullBlocks, u32 capacity, SahSplit& best)
{
    const int bins = 64;
    u32 total = end - begin;
    float width = centerBounds.hi[axis] - centerBounds.lo[axis];
    if (width <= 0) {
        return;
    }
    vector<Box> binBoxes(bins);
    u32 binCounts[bins] = {};
    for (u32 i = begin; i < end; i++) {
        const Atom& atom = atoms[part.order[i]];
        float unit = (atom.position[axis] - centerBounds.lo[axis]) / width * bins;
        int bin = min(bins - 1, (int)unit);
        binBoxes[bin].extend(atom.box());
        binCounts[bin]++;
    }
    Box rightBoxes[bins];
    Box right;
    for (int bin = bins - 1; bin > 0; bin--) {
        right.extend(binBoxes[bin]);
        rightBoxes[bin] = right;
    }
    Box left;
    u32 leftCount = 0;
    for (int bin = 1; bin < bins; bin++) {
        left.extend(binBoxes[bin - 1]);
        leftCount += binCounts[bin - 1];
        if (!leftCount || leftCount == total) {
            continue;
        }
        float leftSize = paddedCount(leftCount, fullBlocks, capacity);
        float rightSize = paddedCount(total - leftCount, fullBlocks, capacity);
        float cost = left.surfaceArea() * leftSize + rightBoxes[bin].surfaceArea() * rightSize;
        if (cost < best.cost) {
            best = {cost, axis, leftCount};
        }
    }
}

// Number of atoms that go to the left child; rounded to whole blocks when blocks must be full.
u32 chooseLeftCount(const SahSplit& best, u32 total, bool fullBlocks, u32 capacity)
{
    u32 k = best.leftCount;
    if (fullBlocks) {
        k = (u32)((best.leftCount + capacity / 2) / capacity) * capacity;
        k = max(k, capacity);
        if (k >= total) {
            k = (total - 1) / capacity * capacity;
        }
    }
    if (best.cost > 1e29f) {
        u32 half = total / 2;
        k = fullBlocks ? max(capacity, (half + capacity / 2) / capacity * capacity) : half;
    }
    return k;
}

void splitSah(Partition& part, const Atoms& atoms, u32 begin, u32 end, bool fullBlocks, u32 capacity)
{
    u32 total = end - begin;
    if (total <= capacity) {
        part.starts.push_back(end);
        return;
    }
    Box centerBounds;
    for (u32 i = begin; i < end; i++) {
        centerBounds.extendPoint(atoms[part.order[i]].position);
    }
    SahSplit best;
    for (int axis = 0; axis < 3; axis++) {
        scanAxisForSahSplit(part, atoms, begin, end, axis, centerBounds, fullBlocks, capacity, best);
    }
    u32 k = chooseLeftCount(best, total, fullBlocks, capacity);
    int axis = best.axis;
    auto byCoordinate = [&](u32 x, u32 y) {
        return atoms[x].position[axis] < atoms[y].position[axis];
    };
    std::nth_element(part.order.begin() + begin, part.order.begin() + begin + k,
                     part.order.begin() + end, byCoordinate);
    splitSah(part, atoms, begin, begin + k, fullBlocks, capacity);
    splitSah(part, atoms, begin + k, end, fullBlocks, capacity);
}

// Binary BVH built with a binned surface-area heuristic; leaves are the blocks.
// With fullBlocks every block but possibly the last one holds exactly `capacity` atoms.
Partition partitionBySah(const Atoms& atoms, u32 capacity, bool fullBlocks)
{
    Partition part;
    part.name = fullBlocks ? "SAH BVH, full blocks" : "SAH BVH, free";
    part.order.resize(atoms.size());
    std::iota(part.order.begin(), part.order.end(), 0);
    part.starts.push_back(0);
    splitSah(part, atoms, 0, (u32)atoms.size(), fullBlocks, capacity);
    finalizePartition(part, atoms);
    return part;
}

// Indices of the partitions built below, used by the studies.
const int kMortonPartition = 0;
const int kSahFullPartition = 4;

vector<Partition> buildPartitions(const Atoms& atoms, u32 capacity)
{
    vector<Partition> parts;
    parts.push_back(partitionByMorton(atoms, capacity));
    parts.push_back(partitionByOctants(atoms, capacity, false));
    parts.push_back(partitionByOctants(atoms, capacity, true));
    parts.push_back(partitionBySah(atoms, capacity, false));
    parts.push_back(partitionBySah(atoms, capacity, true));
    return parts;
}

// ---------------------------------------------------------------------------------------------
// Hierarchies over the blocks (used to count how many tests a traversal needs)
// ---------------------------------------------------------------------------------------------

struct TreeNode {
    Box box;
    vector<int> children;
    vector<int> blocks; // blocks stored directly in this node
};

// Octree over the block centroids; a node is a leaf with at most 4 blocks or at depth 10.
struct CentroidOctreeBuilder {
    const Partition& part;
    vector<TreeNode> nodes;

    int build(const vector<int>& blocks, Vec3 lo, Vec3 hi, int depth)
    {
        int me = (int)nodes.size();
        nodes.push_back({});
        for (int b : blocks) {
            nodes[me].box.extend(part.boxes[b]);
        }
        if (blocks.size() <= 4 || depth >= 10) {
            nodes[me].blocks = blocks;
            return me;
        }
        Vec3 mid = (lo + hi) * .5f;
        vector<int> octants[8];
        for (int b : blocks) {
            octants[octantOf(part.centroids[b], mid)].push_back(b);
        }
        for (int q = 0; q < 8; q++) {
            if (octants[q].empty()) {
                continue;
            }
            Vec3 childLo = lo;
            Vec3 childHi = hi;
            for (int k = 0; k < 3; k++) {
                (q >> k & 1 ? childLo : childHi)[k] = mid[k];
            }
            int child = build(octants[q], childLo, childHi, depth + 1);
            nodes[me].children.push_back(child);
        }
        return me;
    }
};

vector<TreeNode> buildCentroidOctree(const Partition& part)
{
    Box bounds;
    for (const Box& box : part.boxes) {
        bounds.extend(box);
    }
    vector<int> all(part.blockCount());
    std::iota(all.begin(), all.end(), 0);
    CentroidOctreeBuilder builder{part, {}};
    builder.build(all, bounds.lo, bounds.hi, 0);
    return builder.nodes;
}

// Binary SAH tree over the blocks, later collapsed into nodes of up to 8 children.
struct BinaryNode {
    Box box;
    int left = -1;
    int right = -1;
    int block = -1; // >= 0 for a leaf
};

struct BinaryBvhBuilder {
    const Partition& part;
    vector<BinaryNode> nodes;
    vector<int> ids; // blocks, reordered while building

    float centerSum(int block, int axis) const
    {
        return part.boxes[block].lo[axis] + part.boxes[block].hi[axis];
    }

    void sortByCenter(int begin, int end, int axis)
    {
        auto lessOnAxis = [&](int x, int y) { return centerSum(x, axis) < centerSum(y, axis); };
        std::sort(ids.begin() + begin, ids.begin() + end, lessOnAxis);
    }

    // Cheapest split position of ids[begin, end) along one axis; updates the best found so far.
    void scanAxis(int begin, int end, int axis, float& bestCost, int& bestAxis, int& bestSplit)
    {
        sortByCenter(begin, end, axis);
        vector<float> rightAreas(end - begin + 1);
        Box right;
        for (int i = end - 1; i > begin; i--) {
            right.extend(part.boxes[ids[i]]);
            rightAreas[i - begin] = right.surfaceArea();
        }
        Box left;
        for (int i = begin + 1; i < end; i++) {
            left.extend(part.boxes[ids[i - 1]]);
            float cost = left.surfaceArea() * (i - begin) + rightAreas[i - begin] * (end - i);
            if (cost < bestCost) {
                bestCost = cost;
                bestAxis = axis;
                bestSplit = i;
            }
        }
    }

    int build(int begin, int end)
    {
        int me = (int)nodes.size();
        nodes.push_back({});
        for (int i = begin; i < end; i++) {
            nodes[me].box.extend(part.boxes[ids[i]]);
        }
        if (end - begin == 1) {
            nodes[me].block = ids[begin];
            return me;
        }
        float bestCost = 1e30f;
        int bestAxis = 0;
        int bestSplit = 0;
        for (int axis = 0; axis < 3; axis++) {
            scanAxis(begin, end, axis, bestCost, bestAxis, bestSplit);
        }
        sortByCenter(begin, end, bestAxis);
        int left = build(begin, bestSplit);
        int right = build(bestSplit, end);
        nodes[me].left = left;
        nodes[me].right = right;
        return me;
    }

    // Opens the internal node of the frontier with the largest surface area, if any.
    bool openWidestNode(vector<int>& frontier) const
    {
        int widest = -1;
        float widestArea = -1;
        for (int j = 0; j < (int)frontier.size(); j++) {
            const BinaryNode& candidate = nodes[frontier[j]];
            if (candidate.block < 0 && candidate.box.surfaceArea() > widestArea) {
                widestArea = candidate.box.surfaceArea();
                widest = j;
            }
        }
        if (widest < 0) {
            return false;
        }
        int opened = frontier[widest];
        frontier[widest] = nodes[opened].left;
        frontier.push_back(nodes[opened].right);
        return true;
    }

    // Turns the binary subtree at `index` into a node with up to 8 children.
    int collapse(int index, vector<TreeNode>& out)
    {
        int me = (int)out.size();
        out.push_back({});
        out[me].box = nodes[index].box;
        if (nodes[index].block >= 0) {
            out[me].blocks = {nodes[index].block};
            return me;
        }
        vector<int> frontier = {nodes[index].left, nodes[index].right};
        while (frontier.size() < 8 && openWidestNode(frontier)) {
        }
        for (int x : frontier) {
            if (nodes[x].block >= 0) {
                out[me].blocks.push_back(nodes[x].block);
            }
        }
        for (int x : frontier) {
            if (nodes[x].block < 0) {
                int child = collapse(x, out);
                out[me].children.push_back(child);
            }
        }
        return me;
    }
};

vector<TreeNode> buildWideBvh(const Partition& part)
{
    BinaryBvhBuilder builder{part, {}, {}};
    builder.ids.resize(part.blockCount());
    std::iota(builder.ids.begin(), builder.ids.end(), 0);
    int root = builder.build(0, part.blockCount());
    vector<TreeNode> wide;
    builder.collapse(root, wide);
    return wide;
}

// ---------------------------------------------------------------------------------------------
// Camera and view generation
// ---------------------------------------------------------------------------------------------

const int kImageSize = 512;
const int kTileSize = 8;
const int kTiles = kImageSize / kTileSize;

struct Camera {
    Vec3 origin, right, up, forward;
    float tanHalfFov = tanf(22.5f * 3.14159265f / 180);

    // Position p in camera coordinates (x right, y up, z forward).
    Vec3 toCamera(Vec3 p) const
    {
        Vec3 d = p - origin;
        return {dot(d, right), dot(d, up), dot(d, forward)};
    }

    float pixelsPerUnit() const { return kImageSize / 2 / tanHalfFov; }
};

Camera lookAt(Vec3 origin, Vec3 target)
{
    Camera camera;
    camera.origin = origin;
    camera.forward = normalized(target - origin);
    camera.right = normalized(cross(camera.forward, {0, 1, 0}));
    camera.up = cross(camera.right, camera.forward);
    return camera;
}

// True if a sphere touches the view frustum (near plane at 0.1).
bool sphereInFrustum(const Camera& camera, Vec3 center, float radius)
{
    Vec3 q = camera.toCamera(center);
    if (q.z + radius < .1f) {
        return false;
    }
    float t = camera.tanHalfFov;
    float k = 1 / sqrtf(1 + t * t);
    return (fabsf(q.x) - q.z * t) * k <= radius && (fabsf(q.y) - q.z * t) * k <= radius;
}

// Half-length of a box (given by its half sizes) projected on a direction.
float boxExtentAlong(Vec3 half, Vec3 n)
{
    return fabsf(n.x) * half.x + fabsf(n.y) * half.y + fabsf(n.z) * half.z;
}

// True if a box touches the view frustum (separating-axis test against the 4 side planes).
bool boxInFrustum(const Camera& camera, const Box& box)
{
    Vec3 half = (box.hi - box.lo) * .5f;
    Vec3 q = camera.toCamera(box.center());
    float t = camera.tanHalfFov;
    if (q.z + boxExtentAlong(half, camera.forward) < .1f) {
        return false;
    }
    for (int s = -1; s <= 1; s += 2) {
        Vec3 nx = camera.right * (float)s - camera.forward * t;
        if (s * q.x - q.z * t - boxExtentAlong(half, nx) > 0) {
            return false;
        }
        Vec3 ny = camera.up * (float)s - camera.forward * t;
        if (s * q.y - q.z * t - boxExtentAlong(half, ny) > 0) {
            return false;
        }
    }
    return true;
}

// The corner of a box selected by the 3 low bits of `index`.
Vec3 boxCorner(const Box& box, int index)
{
    return {(index & 1 ? box.hi : box.lo).x, (index & 2 ? box.hi : box.lo).y,
            (index & 4 ? box.hi : box.lo).z};
}

// Scene center and the distance from it to the farthest atom center.
struct SceneBounds {
    Vec3 center;
    float radius;
};

SceneBounds measureScene(const Atoms& atoms)
{
    SceneBounds scene;
    scene.center = boundsOfAtoms(atoms).center();
    scene.radius = 0;
    for (const Atom& atom : atoms) {
        Vec3 d = atom.position - scene.center;
        scene.radius = max(scene.radius, sqrtf(dot(d, d)));
    }
    return scene;
}

enum DistanceGroup { kOutside = 0, kSurface = 1, kInside = 2 };
const char* kGroupNames[3] = {"outside", "surface", "inside"};

// One view of the camera path: it spirals twice around the scene while flying into it.
struct View {
    Camera camera;
    int group;
};

View makeView(int index, float inverseCount, const SceneBounds& scene)
{
    float t = (index + .5f) * inverseCount;
    float angle = t * 4 * kPi;
    float height = .5f * sinf(t * 9);
    float distance = scene.radius * (2.6f - 2.2f * t);
    Vec3 direction = normalized({cosf(angle), height, sinf(angle)});
    View view;
    view.camera = lookAt(scene.center + direction * distance, scene.center);
    if (distance > 1.5f * scene.radius) {
        view.group = kOutside;
    } else if (distance > .95f * scene.radius) {
        view.group = kSurface;
    } else {
        view.group = kInside;
    }
    return view;
}

// ---------------------------------------------------------------------------------------------
// Software depth rendering of the atoms as spheres, and the Hi-Z tile maxima
// ---------------------------------------------------------------------------------------------

// Tangent range [low, high] of the directions that hit a sphere seen at depth z with lateral
// offset l. Wide open range when the camera is inside or touching the sphere.
void sphereSlopes(float l, float z, float r, float& low, float& high)
{
    if (l * l + z * z <= r * r || z <= r) {
        low = -1e9f;
        high = 1e9f;
        return;
    }
    float s = sqrtf(l * l + z * z - r * r);
    low = (l * s - z * r) / (z * s + l * r);
    high = (l * s + z * r) / (z * s - l * r);
    if (low > high) {
        std::swap(low, high);
    }
}

struct DepthImage {
    vector<float> depth;
    vector<int> owner; // index of the atom drawn at each pixel, -1 if empty
    float tileMax[kTiles][kTiles];

    // Farthest depth of every 8x8 tile: the Hi-Z level used for conservative occlusion tests.
    void computeTileMax()
    {
        for (int ty = 0; ty < kTiles; ty++) {
            for (int tx = 0; tx < kTiles; tx++) {
                float farthest = 0;
                for (int j = 0; j < kTileSize; j++) {
                    for (int i = 0; i < kTileSize; i++) {
                        int pixel = (ty * kTileSize + j) * kImageSize + tx * kTileSize + i;
                        farthest = max(farthest, depth[pixel]);
                    }
                }
                tileMax[ty][tx] = farthest;
            }
        }
    }

    // Renders the given atoms as depth-tested spheres and builds the tile maxima.
    void render(const Camera& camera, const Atoms& atoms)
    {
        const int half = kImageSize / 2;
        float F = half / camera.tanHalfFov;
        depth.assign(kImageSize * kImageSize, 1e30f);
        owner.assign(kImageSize * kImageSize, -1);
        for (int i = 0; i < (int)atoms.size(); i++) {
            Vec3 q = camera.toCamera(atoms[i].position);
            float r = atoms[i].radius;
            if (q.z <= r + .1f) {
                continue;
            }
            float x0, x1, y0, y1;
            sphereSlopes(q.x, q.z, r, x0, x1);
            sphereSlopes(q.y, q.z, r, y0, y1);
            int xa = max(0.f, ceilf(x0 * F + half - .5f));
            int xb = min(kImageSize - 1.f, floorf(x1 * F + half - .5f));
            int ya = max(0.f, ceilf(y0 * F + half - .5f));
            int yb = min(kImageSize - 1.f, floorf(y1 * F + half - .5f));
            if (xa > xb || ya > yb) {
                continue;
            }
            if (depth[(ya + yb) / 2 * kImageSize + (xa + xb) / 2] < q.z - r && xa == xb && ya == yb) {
                continue;
            }
            for (int y = ya; y <= yb; y++) {
                for (int x = xa; x <= xb; x++) {
                    Vec3 v{(x + .5f - half) / F, (y + .5f - half) / F, 1};
                    float A = dot(v, v);
                    float H = dot(v, q);
                    float D = H * H - A * (dot(q, q) - r * r);
                    if (D < 0) {
                        continue;
                    }
                    float z = (H - sqrtf(D)) / A;
                    if (z < depth[y * kImageSize + x]) {
                        depth[y * kImageSize + x] = z;
                        owner[y * kImageSize + x] = i;
                    }
                }
            }
        }
        computeTileMax();
    }

    int coveredPixels() const
    {
        return (int)std::count_if(owner.begin(), owner.end(), [](int x) { return x >= 0; });
    }
};

// True if a screen rectangle (in tangent units) with nearest depth z may be seen: some tile it
// overlaps is farther than z.
bool rectangleVisible(const DepthImage& image, const Camera& camera, float x0, float x1, float y0,
                      float y1, float z)
{
    const int half = kImageSize / 2;
    float F = camera.pixelsPerUnit();
    int a = max(0.f, floorf((x0 * F + half) / kTileSize));
    int b = min(kTiles - 1.f, floorf((x1 * F + half) / kTileSize));
    int d = max(0.f, floorf((y0 * F + half) / kTileSize));
    int e = min(kTiles - 1.f, floorf((y1 * F + half) / kTileSize));
    for (int y = d; y <= e; y++) {
        for (int x = a; x <= b; x++) {
            if (z <= image.tileMax[y][x]) {
                return true;
            }
        }
    }
    return false;
}

// Hi-Z test of a box: project its 8 corners; anything crossing the near plane counts as visible.
bool boxPassesHiZ(const DepthImage& image, const Camera& camera, const Box& box)
{
    float x0 = 1e9f, x1 = -1e9f, y0 = 1e9f, y1 = -1e9f, z = 1e9f;
    for (int i = 0; i < 8; i++) {
        Vec3 q = camera.toCamera(boxCorner(box, i));
        if (q.z < .1f) {
            return true;
        }
        x0 = min(x0, q.x / q.z);
        x1 = max(x1, q.x / q.z);
        y0 = min(y0, q.y / q.z);
        y1 = max(y1, q.y / q.z);
        z = min(z, q.z);
    }
    return rectangleVisible(image, camera, x0, x1, y0, y1, z);
}

// Hi-Z test of a sphere using its exact screen-space tangent range.
bool spherePassesHiZ(const DepthImage& image, const Camera& camera, Vec3 center, float radius)
{
    Vec3 q = camera.toCamera(center);
    if (q.z - radius < .1f) {
        return true;
    }
    float x0, x1, y0, y1;
    sphereSlopes(q.x, q.z, radius, x0, x1);
    sphereSlopes(q.y, q.z, radius, y0, y1);
    return rectangleVisible(image, camera, x0, x1, y0, y1, q.z - radius);
}

// ---------------------------------------------------------------------------------------------
// Shared study state
// ---------------------------------------------------------------------------------------------

// Everything the three studies need: the atoms, the partitions and their derived data.
struct Study {
    Atoms atoms;
    u32 capacity;
    SceneBounds scene;
    vector<Partition> parts;
    vector<vector<u32>> blockOfAtom; // per partition: block that owns each atom
    vector<vector<TreeNode>> octrees;
    vector<vector<TreeNode>> wideBvhs;
};

vector<u32> computeBlockOfAtom(const Partition& part, size_t atomCount)
{
    vector<u32> owner(atomCount);
    for (int b = 0; b < part.blockCount(); b++) {
        for (u32 i = part.blockBegin(b); i < part.blockEnd(b); i++) {
            owner[part.order[i]] = b;
        }
    }
    return owner;
}

// Prints one line for a partition: how well its blocks fit the atoms.
void printPartitionSummary(const Study& study, int p)
{
    const Partition& part = study.parts[p];
    double areaSum = 0, volumeSum = 0, sphereAreaSum = 0, maxDiagonal = 0;
    for (int b = 0; b < part.blockCount(); b++) {
        areaSum += part.boxes[b].surfaceArea();
        volumeSum += part.boxes[b].volume();
        sphereAreaSum += 4 * 3.14159265 * part.sphereRadii[b] * part.sphereRadii[b];
        Vec3 e = part.boxes[b].hi - part.boxes[b].lo;
        maxDiagonal = max(maxDiagonal, (double)sqrtf(dot(e, e)));
    }
    int blocks = part.blockCount();
    double fill = 100. * study.atoms.size() / (blocks * (double)study.capacity);
    printf("Partition %-24s: blocks=%d, fill=%.1f%%, mean box area=%.0f, "
           "total box volume/1e6=%.2f, largest box diagonal=%.0f, sphere area/box area=%.2f, "
           "octree nodes=%zu, wide BVH nodes=%zu\n",
           part.name.c_str(), blocks, fill, areaSum / blocks, volumeSum / 1e6, maxDiagonal,
           sphereAreaSum / areaSum, study.octrees[p].size(), study.wideBvhs[p].size());
}

// Loads the atoms, builds every partition and hierarchy, and prints the partition summaries.
Study prepareStudy(const char* path, u32 capacity)
{
    Study study;
    study.atoms = loadAtoms(path);
    study.capacity = capacity;
    study.scene = measureScene(study.atoms);
    study.parts = buildPartitions(study.atoms, capacity);
    printf("## %s atoms=%zu\n", path, study.atoms.size());
    for (int p = 0; p < (int)study.parts.size(); p++) {
        study.blockOfAtom.push_back(computeBlockOfAtom(study.parts[p], study.atoms.size()));
        study.octrees.push_back(buildCentroidOctree(study.parts[p]));
        study.wideBvhs.push_back(buildWideBvh(study.parts[p]));
        printPartitionSummary(study, p);
    }
    return study;
}

// ---------------------------------------------------------------------------------------------
// Study 1: far-away proxies (command "proxies")
// ---------------------------------------------------------------------------------------------

// Collects every block stored under a node.
void collectBlocks(const vector<TreeNode>& tree, int index, vector<int>& out)
{
    for (int b : tree[index].blocks) {
        out.push_back(b);
    }
    for (int child : tree[index].children) {
        collectBlocks(tree, child, out);
    }
}

// Fraction of the screen that the projected box of a node covers (can exceed 1).
float screenCoverage(const Camera& camera, const Box& box)
{
    float x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9;
    for (int k = 0; k < 8; k++) {
        Vec3 q = camera.toCamera(boxCorner(box, k));
        x0 = min(x0, q.x / q.z);
        x1 = max(x1, q.x / q.z);
        y0 = min(y0, q.y / q.z);
        y1 = max(y1, q.y / q.z);
    }
    return (x1 - x0) * (y1 - y0) / (4 * camera.tanHalfFov * camera.tanHalfFov);
}

// Builds the list of spheres to draw: real atoms for nodes that are big on screen, and proxy
// spheres (one per sampled block) for nodes that cover under 0.5% of the screen.
struct ProxyBuilder {
    const Atoms& atoms;
    const Partition& part;
    const vector<TreeNode>& tree;
    const Camera& camera;
    float averageRadius;
    bool radiusFromArea; // proxy radius from the block's surface area instead of the mean radius
    Atoms drawn;
    size_t proxyCount = 0;

    void addAtomsOfLeaf(const TreeNode& node)
    {
        for (int b : node.blocks) {
            for (u32 k = part.blockBegin(b); k < part.blockEnd(b); k++) {
                drawn.push_back(atoms[part.order[k]]);
            }
        }
    }

    // Proxies for the blocks under a node: about 64 sampled blocks, each radius scaled up to
    // stand in for the blocks skipped.
    void addProxies(int nodeIndex)
    {
        vector<int> blocks;
        collectBlocks(tree, nodeIndex, blocks);
        double step = max(1., blocks.size() / 64.);
        float scale = sqrtf(step);
        for (double k = 0; k < blocks.size(); k += step) {
            int b = blocks[(int)k];
            proxyCount++;
            float radius = averageRadius;
            if (radiusFromArea) {
                radius = scale * sqrtf(part.boxes[b].surfaceArea() / 6 / 3.14159f * .8f);
            }
            drawn.push_back({part.centroids[b], radius});
        }
    }

    void visit(int nodeIndex)
    {
        const TreeNode& node = tree[nodeIndex];
        if (node.children.empty()) {
            addAtomsOfLeaf(node);
        } else if (screenCoverage(camera, node.box) < .005f) {
            addProxies(nodeIndex);
        } else {
            for (int child : node.children) {
                visit(child);
            }
        }
    }
};

double averageAtomRadius(const Atoms& atoms)
{
    double sum = 0;
    for (const Atom& atom : atoms) {
        sum += atom.radius;
    }
    return sum / atoms.size();
}

// Renders the scene with proxies for one partition and prints the pixels lost and invented
// compared with the full render (`covered` marks the pixels of the full render).
void reportProxyRender(const Study& study, int p, const Camera& camera, float distance,
                       bool radiusFromArea, const vector<char>& covered, int coveredCount,
                       DepthImage& image)
{
    ProxyBuilder builder{study.atoms, study.parts[p], study.octrees[p], camera,
                         (float)averageAtomRadius(study.atoms), radiusFromArea, {}, 0};
    builder.visit(0);
    image.render(camera, builder.drawn);
    int lost = 0;
    int invented = 0;
    for (int i = 0; i < kImageSize * kImageSize; i++) {
        bool now = image.owner[i] >= 0;
        lost += covered[i] && !now;
        invented += !covered[i] && now;
    }
    const char* radiusRule = radiusFromArea ? "proxy radius from block area" : "proxy radius = mean atom";
    printf("Proxies at distance %.0f scene radii, partition %-24s, %s: proxy spheres=%zu, "
           "spheres drawn=%zu, pixels lost=%.1f%%, pixels invented=%.1f%% (of %d covered pixels)\n",
           distance, study.parts[p].name.c_str(), radiusRule, builder.proxyCount,
           builder.drawn.size(), 100. * lost / coveredCount, 100. * invented / coveredCount,
           coveredCount);
}

// For several camera distances and two partitions, renders with proxies and compares the
// covered pixels against the full render.
void runProxies(Study& study)
{
    DepthImage image;
    for (float distance : {3.f, 5.f, 8.f, 12.f}) {
        Vec3 direction = normalized({1, .4f, .7f});
        Vec3 origin = study.scene.center + direction * (study.scene.radius * distance);
        Camera camera = lookAt(origin, study.scene.center);
        image.render(camera, study.atoms);
        vector<char> covered(kImageSize * kImageSize);
        int coveredCount = 0;
        for (int i = 0; i < kImageSize * kImageSize; i++) {
            covered[i] = image.owner[i] >= 0;
            coveredCount += covered[i];
        }
        for (int p : {kMortonPartition, kSahFullPartition}) {
            for (int radiusFromArea = 0; radiusFromArea < 2; radiusFromArea++) {
                reportProxyRender(study, p, camera, distance, radiusFromArea != 0, covered,
                                  coveredCount, image);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Study 2: block culling quality and memory traffic (command "blocks")
// ---------------------------------------------------------------------------------------------

// Least-recently-used set of resident blocks, to estimate how many blocks must be fetched.
class BlockCache {
public:
    explicit BlockCache(int slots) : slots_(slots) {}

    // Marks a block as used; returns true if it was not resident (a miss).
    bool touch(int block)
    {
        bool miss = true;
        auto it = position_.find(block);
        if (it != position_.end()) {
            order_.erase(it->second);
            miss = false;
        }
        order_.push_front(block);
        position_[block] = order_.begin();
        if ((int)order_.size() > slots_) {
            position_.erase(order_.back());
            order_.pop_back();
        }
        return miss;
    }

private:
    int slots_;
    std::list<int> order_;
    std::unordered_map<int, std::list<int>::iterator> position_;
};

// Sums, over the views of one distance group, of the per-view counts of one partition.
struct CullingTotals {
    double frustumBoxes = 0;
    double frustumIdeal = 0;
    double hizBoxes = 0;
    double blocksUsed = 0;
    double frustumSpheres = 0;
    double hizSpheres = 0;
    double hizBoth = 0;
    double atomsLoaded = 0;
    double octreeTests = 0;
    double wideBvhTests = 0;
    double cacheMisses = 0;
    double megabytesFetched = 0;
};

// Number of nodes and blocks tested by a traversal that descends into nodes whose box is in view.
double countTraversalTests(const Camera& camera, const vector<TreeNode>& tree)
{
    double tests = 0;
    vector<int> stack = {0};
    while (stack.size()) {
        int i = stack.back();
        stack.pop_back();
        tests++;
        if (!boxInFrustum(camera, tree[i].box)) {
            continue;
        }
        tests += tree[i].blocks.size();
        for (int child : tree[i].children) {
            stack.push_back(child);
        }
    }
    return tests;
}

// Blocks with an atom inside the frustum (ideal) and blocks owning a pixel (really useful).
void markBlocks(const Study& study, int p, const Camera& camera, const DepthImage& image,
                vector<char>& inFrustum, vector<char>& owningPixel)
{
    for (size_t i = 0; i < study.atoms.size(); i++) {
        if (sphereInFrustum(camera, study.atoms[i].position, study.atoms[i].radius)) {
            inFrustum[study.blockOfAtom[p][i]] = 1;
        }
    }
    for (int atom : image.owner) {
        if (atom >= 0) {
            owningPixel[study.blockOfAtom[p][atom]] = 1;
        }
    }
}

// Adds the counts of one view for one partition to its totals.
void accumulateView(const Study& study, int p, const Camera& camera, const DepthImage& image,
                    BlockCache& cache, CullingTotals& totals)
{
    const Partition& part = study.parts[p];
    vector<char> inFrustum(part.blockCount());
    vector<char> owningPixel(part.blockCount());
    markBlocks(study, p, camera, image, inFrustum, owningPixel);
    for (int b = 0; b < part.blockCount(); b++) {
        Vec3 sphereCenter = part.sphereCenters[b];
        float sphereRadius = part.sphereRadii[b];
        bool boxVisible = boxInFrustum(camera, part.boxes[b]);
        bool sphereVisible = sphereInFrustum(camera, sphereCenter, sphereRadius);
        bool boxHiz = boxVisible && boxPassesHiZ(image, camera, part.boxes[b]);
        bool sphereHiz = sphereVisible && spherePassesHiZ(image, camera, sphereCenter, sphereRadius);
        totals.frustumIdeal += inFrustum[b];
        totals.blocksUsed += owningPixel[b];
        totals.frustumBoxes += boxVisible;
        totals.hizBoxes += boxHiz;
        totals.frustumSpheres += sphereVisible;
        totals.hizSpheres += sphereHiz;
        totals.hizBoth += boxHiz && sphereHiz;
        if (boxHiz) {
            int size = part.blockSize(b);
            totals.atomsLoaded += size;
            if (cache.touch(b)) {
                totals.cacheMisses++;
                totals.megabytesFetched += size * 20 / 1e6;
            }
        }
    }
    totals.octreeTests += countTraversalTests(camera, study.octrees[p]);
    totals.wideBvhTests += countTraversalTests(camera, study.wideBvhs[p]);
}

void printCullingGroup(const Study& study, int group, double views, int slots,
                       const vector<CullingTotals>& totals)
{
    printf("Views %s: %.0f views (cache slots=%d)\n", kGroupNames[group], views, slots);
    for (size_t p = 0; p < study.parts.size(); p++) {
        const CullingTotals& z = totals[p];
        printf("  %-24s blocks in frustum=%.0f (ideal %.0f), after Hi-Z=%.0f (useful %.0f), "
               "sphere bounds: frustum=%.0f Hi-Z=%.0f both=%.0f | "
               "thousands of atoms loaded=%.0f | traversal tests octree=%.0f wide BVH=%.0f | "
               "cache misses per view=%.1f, MB fetched per view=%.2f\n",
               study.parts[p].name.c_str(), z.frustumBoxes / views, z.frustumIdeal / views,
               z.hizBoxes / views, z.blocksUsed / views, z.frustumSpheres / views,
               z.hizSpheres / views, z.hizBoth / views, z.atomsLoaded / views / 1000,
               z.octreeTests / views, z.wideBvhTests / views, z.cacheMisses / views,
               z.megabytesFetched / views);
    }
}

void runBlocks(Study& study, int viewCount, float poolFraction)
{
    int slots = max(64, (int)(study.atoms.size() / study.capacity * poolFraction));
    size_t partCount = study.parts.size();
    vector<vector<CullingTotals>> totals(3, vector<CullingTotals>(partCount));
    double viewsInGroup[3] = {};
    vector<BlockCache> caches(partCount, BlockCache(slots));
    DepthImage image;
    for (int v = 0; v < viewCount; v++) {
        View view = makeView(v, 1.0f / viewCount, study.scene);
        viewsInGroup[view.group]++;
        image.render(view.camera, study.atoms);
        for (size_t p = 0; p < partCount; p++) {
            accumulateView(study, (int)p, view.camera, image, caches[p], totals[view.group][p]);
        }
    }
    for (int g = 0; g < 3; g++) {
        printCullingGroup(study, g, viewsInGroup[g], slots, totals[g]);
    }
}

// ---------------------------------------------------------------------------------------------
// Study 3: occlusion ideas on the SAH full-block partition (command "occlusion")
// ---------------------------------------------------------------------------------------------

// Splits each block into about `pieces` sub-boxes by median cuts on the widest axis of the atom
// centers. Reorders the atoms inside each block (the block membership does not change).
vector<vector<Box>> splitBlocksIntoSubBoxes(Partition& part, const Atoms& atoms, int pieces)
{
    vector<vector<Box>> subBoxes(part.blockCount());
    for (int b = 0; b < part.blockCount(); b++) {
        std::function<void(u32, u32, int)> cut = [&](u32 begin, u32 end, int count) {
            if (count == 1 || end - begin < 2) {
                Box box;
                for (u32 i = begin; i < end; i++) {
                    box.extend(atoms[part.order[i]].box());
                }
                subBoxes[b].push_back(box);
                return;
            }
            Box centers;
            for (u32 i = begin; i < end; i++) {
                centers.extendPoint(atoms[part.order[i]].position);
            }
            Vec3 w = centers.hi - centers.lo;
            int axis = w.x > w.y ? (w.x > w.z ? 0 : 2) : (w.y > w.z ? 1 : 2);
            u32 middle = (begin + end) / 2;
            auto byCoordinate = [&](u32 x, u32 y) {
                return atoms[x].position[axis] < atoms[y].position[axis];
            };
            std::nth_element(part.order.begin() + begin, part.order.begin() + middle,
                             part.order.begin() + end, byCoordinate);
            cut(begin, middle, count / 2);
            cut(middle, end, count / 2);
        };
        cut(part.blockBegin(b), part.blockEnd(b), pieces);
    }
    return subBoxes;
}

// True if any box of the list is in view and passes the Hi-Z test.
bool anyBoxVisible(const DepthImage& image, const Camera& camera, const vector<Box>& boxes)
{
    for (const Box& box : boxes) {
        if (boxInFrustum(camera, box) && boxPassesHiZ(image, camera, box)) {
            return true;
        }
    }
    return false;
}

// Totals per distance group of the occlusion variants; see printOcclusionGroup for the meaning.
struct OcclusionTotals {
    double frustum = 0;
    double hiz = 0;
    double hizWith8SubBoxes = 0;
    double hizWith32SubBoxes = 0;
    double useful = 0;
    double twoPass = 0;
    double twoPassWith8SubBoxes = 0;
    double missedByRays[3] = {}; // 1 ray per 8x8, 4x4 and 2x2 pixels
    double percentPixelsMissedAtQuarter = 0;
};

// Two-pass occlusion: draw the blocks that were useful in the previous view, build the Hi-Z
// from that, and test all the other blocks against it. Adds the number of blocks kept, without
// and with the 8 sub-boxes refinement.
void runTwoPassView(const Study& study, const Partition& part, const Camera& camera,
                    const vector<char>& usefulBefore, const vector<vector<Box>>& boxes8,
                    DepthImage& image, OcclusionTotals& totals)
{
    Atoms previouslyUseful;
    for (int b = 0; b < part.blockCount(); b++) {
        if (!usefulBefore[b]) {
            continue;
        }
        for (u32 i = part.blockBegin(b); i < part.blockEnd(b); i++) {
            previouslyUseful.push_back(study.atoms[part.order[i]]);
        }
    }
    image.render(camera, previouslyUseful);
    double kept = 0;
    double keptWithSubBoxes = 0;
    for (int b = 0; b < part.blockCount(); b++) {
        bool inView = boxInFrustum(camera, part.boxes[b]);
        if (usefulBefore[b] && inView) {
            kept++;
            keptWithSubBoxes++;
            continue;
        }
        bool passes = inView && boxPassesHiZ(image, camera, part.boxes[b]);
        kept += passes;
        keptWithSubBoxes += passes && anyBoxVisible(image, camera, boxes8[b]);
    }
    totals.twoPass += kept;
    totals.twoPassWith8SubBoxes += keptWithSubBoxes;
}

// Sparse ray test: one ray every `spacing` pixels; counts useful blocks no ray reaches. For
// spacing 4 also accumulates the share of covered pixels that belong to unreached blocks.
void runRayView(const Partition& part, const vector<u32>& blockOfAtom, const DepthImage& image,
                const vector<char>& useful, int spacing, int slot, OcclusionTotals& totals)
{
    vector<char> reached(part.blockCount());
    for (int y = spacing / 2; y < kImageSize; y += spacing) {
        for (int x = spacing / 2; x < kImageSize; x += spacing) {
            int atom = image.owner[y * kImageSize + x];
            if (atom >= 0) {
                reached[blockOfAtom[atom]] = 1;
            }
        }
    }
    int missedBlocks = 0;
    for (int b = 0; b < part.blockCount(); b++) {
        missedBlocks += useful[b] && !reached[b];
    }
    totals.missedByRays[slot] += missedBlocks;
    if (spacing == 4) {
        size_t missedPixels = 0;
        for (int atom : image.owner) {
            missedPixels += atom >= 0 && !reached[blockOfAtom[atom]];
        }
        size_t covered = max<size_t>(1, image.coveredPixels());
        totals.percentPixelsMissedAtQuarter += 100. * missedPixels / covered;
    }
}

void printOcclusionGroup(int group, double views, const OcclusionTotals& z)
{
    printf("Views %s: blocks in frustum %.0f | after ideal Hi-Z %.0f | with 8 sub-boxes %.0f | "
           "with 32 sub-boxes %.0f | useful %.0f | two passes %.0f, with 8 sub-boxes %.0f | "
           "useful blocks missed by 1 ray per 64, 16 and 4 pixels: %.0f %.0f %.0f "
           "(1 per 16: %.2f%% of the pixels)\n",
           kGroupNames[group], z.frustum / views, z.hiz / views, z.hizWith8SubBoxes / views,
           z.hizWith32SubBoxes / views, z.useful / views, z.twoPass / views,
           z.twoPassWith8SubBoxes / views, z.missedByRays[0] / views, z.missedByRays[1] / views,
           z.missedByRays[2] / views, z.percentPixelsMissedAtQuarter / views);
}

void runOcclusion(Study& study, int viewCount)
{
    Partition& part = study.parts[kSahFullPartition];
    const vector<u32>& blockOfAtom = study.blockOfAtom[kSahFullPartition];
    int blocks = part.blockCount();
    vector<vector<Box>> boxes8 = splitBlocksIntoSubBoxes(part, study.atoms, 8);
    vector<vector<Box>> boxes32 = splitBlocksIntoSubBoxes(part, study.atoms, 32);
    OcclusionTotals totals[3];
    double viewsInGroup[3] = {};
    vector<char> usefulBefore(blocks, 0);
    DepthImage image;
    for (int v = 0; v < viewCount; v++) {
        View view = makeView(v, 1.0f / viewCount, study.scene);
        const Camera& camera = view.camera;
        image.render(camera, study.atoms);
        vector<char> useful(blocks);
        for (int atom : image.owner) {
            if (atom >= 0) {
                useful[blockOfAtom[atom]] = 1;
            }
        }
        if (v == 0) {
            usefulBefore = useful;
            continue;
        }
        viewsInGroup[view.group]++;
        OcclusionTotals& z = totals[view.group];
        for (int b = 0; b < blocks; b++) {
            bool inView = boxInFrustum(camera, part.boxes[b]);
            bool passes = inView && boxPassesHiZ(image, camera, part.boxes[b]);
            z.frustum += inView;
            z.hiz += passes;
            z.hizWith8SubBoxes += passes && anyBoxVisible(image, camera, boxes8[b]);
            z.hizWith32SubBoxes += passes && anyBoxVisible(image, camera, boxes32[b]);
            z.useful += useful[b];
        }
        runTwoPassView(study, part, camera, usefulBefore, boxes8, image, z);
        int slot = 0;
        for (int spacing : {8, 4, 2}) {
            image.render(camera, study.atoms);
            runRayView(part, blockOfAtom, image, useful, spacing, slot++, z);
        }
        usefulBefore = useful;
    }
    for (int g = 0; g < 3; g++) {
        printOcclusionGroup(g, viewsInGroup[g], totals[g]);
    }
}

// ---------------------------------------------------------------------------------------------
// Command line
// ---------------------------------------------------------------------------------------------

void printUsage()
{
    fprintf(stderr,
            "usage:\n"
            "  block_quality blocks    <file.bin> <views> <atoms_per_block> <pool_fraction>\n"
            "  block_quality proxies   <file.bin> <atoms_per_block>\n"
            "  block_quality occlusion <file.bin> <views> <atoms_per_block>\n");
}

int main(int argc, char** argv)
{
    string command = argc > 1 ? argv[1] : "";
    if (command == "blocks" && argc == 6) {
        Study study = prepareStudy(argv[2], atoi(argv[4]));
        runBlocks(study, atoi(argv[3]), (float)atof(argv[5]));
    } else if (command == "proxies" && argc == 4) {
        Study study = prepareStudy(argv[2], atoi(argv[3]));
        runProxies(study);
    } else if (command == "occlusion" && argc == 5) {
        Study study = prepareStudy(argv[2], atoi(argv[4]));
        runOcclusion(study, atoi(argv[3]));
    } else {
        printUsage();
        return 1;
    }
    return 0;
}
