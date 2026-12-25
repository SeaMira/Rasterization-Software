/**
 * @file visibility_ooc.cu
 * @brief Visibility-buffer rasterization of the out-of-core pipeline.
 *
 * Spheres write (view depth << 32 | atom index) into a 64-bit buffer with one atomicMin; a
 * resolve pass reads the winner, rebuilds the hit and shades it. The index is the position of
 * the atom in the block pool, or OocProxies::first + i for the LOD proxy i of the scene. Proxies are drawn for a
 * far node, or in the place of a block that is still on the disk; they are ellipsoids or spheres. No list of atoms is copied:
 * the raster walks the filtered block list and reads the pool. Because the resolve reads the
 * pool too, a slot may only be overwritten after the resolve (StreamingManager::markFrameEnd).
 * Ray and shading code is shared with the other CUDA pipelines (common/raycast.cuh).
 */

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <glm/glm.hpp>
#include <type_traits>

#include "outofcore/outofcore_types.h"
#include "outofcore/ooc_raster_constants.h"
#include "common/sphere_slopes.cuh"

static __constant__ OocRasterConstants oocRasterCst;

static_assert(OOC_DEFAULT_ATOM_RGB ==
              (0x00u | (unsigned)(0.8f * 255.0f) | ((unsigned)(0.1f * 255.0f) << 8) |
               ((unsigned)(0.1f * 255.0f) << 16)),
              "OOC_DEFAULT_ATOM_RGB must be rc::atomColor() as bytes");

extern "C" void uploadOocRasterConstants(const OocRasterConstants& constants, cudaStream_t stream)
{
    cudaMemcpyToSymbolAsync(oocRasterCst, &constants, sizeof(OocRasterConstants), 0,
                            cudaMemcpyHostToDevice, stream);
}

extern "C" void launchClearVisibility(unsigned long long* d_visibility, unsigned int width,
                                      unsigned int height, cudaStream_t stream)
{
    // All bits set is rc::kEmptyVisibility.
    cudaMemsetAsync(d_visibility, 0xFF,
                    static_cast<size_t>(width) * height * sizeof(unsigned long long), stream);
}

// ─────────────────── Atoms of the pool ───────────────────

template <bool Packed>
__device__ __forceinline__ glm::vec4 poolAtom(const OocPool& pool, unsigned int slot, unsigned int index)
{
    if (!Packed) return pool.atoms[index];
    const OocPackedBlock block = pool.blocks[slot];
    const unsigned long long word = pool.words[index];
    return glm::vec4(ooc::packedPosition(block, word), pool.kinds[ooc::packedKind(block, word)].radius);
}

template <bool Packed>
__device__ __forceinline__ unsigned int poolColor(const OocPool& pool, unsigned int slot, unsigned int index)
{
    if (!Packed) return pool.colors[index];
    return pool.kinds[ooc::packedKind(pool.blocks[slot], pool.words[index])].color;
}

/** Calls @p f with two constants, so that a kernel for each case can be chosen. */
template <class F>
auto withConstants(bool a, bool b, const F& f)
{
    if (a) return b ? f(std::true_type(), std::true_type()) : f(std::true_type(), std::false_type());
    return b ? f(std::false_type(), std::true_type()) : f(std::false_type(), std::false_type());
}

// ─────────────────── Raster ───────────────────

/**
 * Added to the word of a stand-in. Depths are positive floats, so their top bit is free: with it a
 * stand-in is behind every atom and still in front of an empty pixel. It only fills holes. Drawn at its
 * real depth, one sphere per block hid more right atoms than the hole had lost.
 */
constexpr unsigned long long kStandInBit = 1ull << 63;

/** A sphere as it is drawn: never thinner than a pixel. */
struct SphereShape {
    glm::vec3 center;
    float     radius;

    __device__ __forceinline__ bool slopes(const glm::vec3& toCenter, float& x0, float& x1, float& y0, float& y1) const
    {
        return rc::sphereSlopes(oocRasterCst.rayView * toCenter, radius, x0, x1, y0, y1);
    }
    __device__ __forceinline__ float reach(const glm::vec3&) const { return radius; }
    __device__ __forceinline__ rc::Hit intersect(const glm::vec3& ro, const glm::vec3& rd) const
    {
        return rc::intersectSphere(ro, rd, center, radius);
    }
};

struct EllipsoidShape : ooc::Ellipsoid {
    __device__ __forceinline__ bool slopes(const glm::vec3&, float& x0, float& x1, float& y0, float& y1) const
    {
        return ooc::ellipsoidSlopes(oocRasterCst.rayView, oocRasterCst.camera.position, *this, x0, x1, y0, y1);
    }
    __device__ __forceinline__ float reach(const glm::vec3& d) const { return ooc::ellipsoidReach(*this, d); }
    __device__ __forceinline__ rc::Hit intersect(const glm::vec3& ro, const glm::vec3& rd) const
    {
        return ooc::intersectEllipsoid(ro, rd, *this);
    }
};

// Raster and resolve must agree on the shape, so both make it here.
__device__ __forceinline__ SphereShape sphereShape(const rc::RayCamera& cam, const glm::vec4& atom)
{
    const glm::vec3 center(atom);
    return {center, rc::effectiveSphereRadius(cam, center, atom.w)};
}

__device__ __forceinline__ EllipsoidShape ellipsoidShape(const rc::RayCamera& cam, const OocEllipsoid& e)
{
    EllipsoidShape shape;
    static_cast<ooc::Ellipsoid&>(shape) = ooc::drawnEllipsoid(oocRasterCst.ellipsoidFrame, e, cam);
    return shape;
}

/**
 * Writes one shape into the visibility buffer. One thread walks all of its pixels, so a shape
 * with many of them goes to @p nearSpheres instead. With DepthFirst a pixel that already has something
 * nearer than the whole shape is skipped before its ray is made. What is stored only gets nearer, so an
 * old value costs work and never a pixel.
 * @return true if it owned a pixel when it was drawn.
 */
template <bool DepthFirst, class Shape>
__device__ __forceinline__ bool rasterShape(const rc::RayCamera& cam, const Shape& shape, unsigned int index,
                                            unsigned long long* visibility,
                                            OocNearSphere* nearSpheres, unsigned int* nearCount,
                                            unsigned long long extraBits = 0)
{
    const glm::vec3 toCenter = shape.center - cam.position;

    float sxMin, sxMax, syMin, syMax;
    if (!shape.slopes(toCenter, sxMin, sxMax, syMin, syMax)) return false;
    // ndc = P00 * (x / zf) - P20, and the same for y.
    const glm::mat4& proj = oocRasterCst.proj;
    const float padX = 2.0f * oocRasterCst.boxPad / fmaxf(1.0f, float(oocRasterCst.screenWidth));
    const float padY = 2.0f * oocRasterCst.boxPad / fmaxf(1.0f, float(oocRasterCst.screenHeight));
    const float minX = fmaxf(-1.0f, fmaf(proj[0][0], sxMin, -proj[2][0]) - padX);
    const float maxX = fminf(1.0f, fmaf(proj[0][0], sxMax, -proj[2][0]) + padX);
    const float minY = fmaxf(-1.0f, fmaf(proj[1][1], syMin, -proj[2][1]) - padY);
    const float maxY = fminf(1.0f, fmaf(proj[1][1], syMax, -proj[2][1]) + padY);
    if (!(maxX > minX && maxY > minY)) return false;

    const int W = oocRasterCst.screenWidth;
    const int H = oocRasterCst.screenHeight;
    const int screenMinX = max(0, __float2int_rd(fmaf(minX, 0.5f, 0.5f) * W));
    const int screenMinY = max(0, __float2int_rd(fmaf(minY, 0.5f, 0.5f) * H));
    const int screenMaxX = min(W, __float2int_ru(fmaf(maxX, 0.5f, 0.5f) * W));
    const int screenMaxY = min(H, __float2int_ru(fmaf(maxY, 0.5f, 0.5f) * H));

    // View depth as the hits have it, a little less than the exact value, so that rounding never hides one.
    const float centerDepth = glm::dot(toCenter, cam.front);
    const float reach = shape.reach(cam.front);
    const float nearest = fmaxf(0.0f, centerDepth - reach - 1e-4f * (fabsf(centerDepth) + reach));
    if ((screenMaxX - screenMinX) * (screenMaxY - screenMinY) > oocRasterCst.nearPixels) {
        const unsigned int slot = atomicAdd(nearCount, 1u);
        if (slot < OOC_NEAR_CAPACITY) {
            OocNearSphere s;
            s.index = extraBits ? index | OOC_NEAR_STAND_IN : index;
            s.xRange = static_cast<unsigned int>(screenMinX) | static_cast<unsigned int>(screenMaxX) << 16;
            s.yRange = static_cast<unsigned int>(screenMinY) | static_cast<unsigned int>(screenMaxY) << 16;
            s.nearest = nearest;
            nearSpheres[slot] = s;
            return false;
        }
    }

    const unsigned int id = rc::makePrimitiveId(false, false, index);

    const unsigned long long best = static_cast<unsigned long long>(rc::encodeDepth(nearest)) << 32 | extraBits;

    bool wrote = false;
    for (int py = screenMinY; py < screenMaxY; py++) {
        for (int px = screenMinX; px < screenMaxX; px++) {
            if (DepthFirst && best > visibility[py * W + px]) continue;
            const glm::vec3 rd = rc::primaryRay(cam, px, py);
            const rc::Hit hit = shape.intersect(cam.position, rd);
            if (!hit.valid) continue;
            const unsigned long long word = rc::packVisibility(rc::viewDepth(cam, rd, hit.t), id) | extraBits;
            const unsigned long long old = atomicMin(&visibility[py * W + px], word);
            wrote |= word < old;
        }
    }

    return wrote;
}

/** The proxy @p i, whatever its shape. */
template <bool DepthFirst, bool Ellipsoids>
__device__ __forceinline__ bool rasterProxy(const rc::RayCamera& cam, const OocProxies& proxies, unsigned int i,
                                            unsigned long long* visibility, OocNearSphere* nearSpheres,
                                            unsigned int* nearCount, unsigned long long extraBits = 0)
{
    if (Ellipsoids)
        return rasterShape<DepthFirst>(cam, ellipsoidShape(cam, proxies.ellipsoids[i]), proxies.first + i, visibility,
                                       nearSpheres, nearCount, extraBits);
    return rasterShape<DepthFirst>(cam, sphereShape(cam, proxies.spheres[i]), proxies.first + i, visibility,
                                   nearSpheres, nearCount, extraBits);
}

/**
 * Entries [*d_first, *d_last) of the filtered block list, straight from the pool. Each entry gets
 * ceil(atomsPerBlock / 256) thread groups. A block that is not resident is counted, and with
 * drawStandIns its proxies fill the pixels where nothing else is drawn.
 */
template <bool DepthFirst, bool Ellipsoids, bool Packed>
__global__ void blockRasterKernel(
    OocPool                          pool,
    const int32_t*      __restrict__ slotMap,
    const unsigned int* __restrict__ filteredBlockIds,
    const unsigned int* __restrict__ d_first,
    const unsigned int* __restrict__ d_last,
    const unsigned int* __restrict__ blockAtomCounts,
    OocProxies                       proxies,
    unsigned int                     atomsPerBlock,
    unsigned long long* __restrict__ visibility,
    OocNearSphere*      __restrict__ nearSpheres,
    unsigned int*       __restrict__ nearCount,
    unsigned int*       __restrict__ rasterAtomCount,
    unsigned int*       __restrict__ activeCount,
    unsigned int*       __restrict__ missingCount)
{
    const unsigned int groups = (atomsPerBlock + blockDim.x - 1) / blockDim.x;
    const unsigned int entry = *d_first + blockIdx.x / groups;
    if (entry >= *d_last) return;
    const unsigned int group = blockIdx.x % groups;
    const bool leader = group == 0 && threadIdx.x == 0;

    const unsigned int bid = filteredBlockIds[entry];
    const int32_t slot = slotMap[bid];
    const rc::RayCamera cam = oocRasterCst.camera;
    if (slot < 0) {
        if (leader) atomicAdd(missingCount, 1u);
        if (!proxies.drawStandIns || group > 0 || threadIdx.x >= (Ellipsoids ? proxies.perBlock : 1u)) return;
        const unsigned int proxy = Ellipsoids ? bid * proxies.perBlock + threadIdx.x : proxies.standIn[bid];
        if (proxy != 0xFFFFFFFFu &&
            rasterProxy<DepthFirst, Ellipsoids>(cam, proxies, proxy, visibility, nearSpheres, nearCount, kStandInBit))
            atomicAdd(rasterAtomCount, 1u);
        return;
    }
    const unsigned int count = min(blockAtomCounts[bid], atomsPerBlock);
    if (leader) atomicAdd(activeCount, count);
    const unsigned int i = group * blockDim.x + threadIdx.x;
    if (i >= count) return;

    const unsigned int index = static_cast<unsigned int>(slot) * atomsPerBlock + i;
    if (rasterShape<DepthFirst>(cam, sphereShape(cam, poolAtom<Packed>(pool, static_cast<unsigned int>(slot), index)), index, visibility, nearSpheres, nearCount))
        atomicAdd(rasterAtomCount, 1u);
}

extern "C" void launchBlockRaster(
    const OocPool& pool, const int32_t* d_slotMap, const unsigned int* d_filteredBlockIds,
    const unsigned int* d_first, const unsigned int* d_last, const unsigned int* d_blockAtomCounts,
    const OocProxies& proxies, unsigned int entryBound, unsigned int atomsPerBlock, unsigned long long* d_visibility,
    OocNearSphere* d_nearSpheres, unsigned int* d_nearCount, unsigned int* d_rasterAtomCount, unsigned int* d_activeCount, unsigned int* d_missingCount,
    bool depthFirst, cudaStream_t stream)
{
    if (entryBound == 0) return;
    const auto kernel = withConstants(proxies.ellipsoids != nullptr, pool.words != nullptr, [&](auto ellipsoids, auto packed) {
        constexpr bool E = decltype(ellipsoids)::value, P = decltype(packed)::value;
        return depthFirst ? &blockRasterKernel<true, E, P> : &blockRasterKernel<false, E, P>;
    });
    kernel<<<entryBound * ((atomsPerBlock + 255) / 256), 256, 0, stream>>>(
        pool, d_slotMap, d_filteredBlockIds, d_first, d_last, d_blockAtomCounts,
        proxies, atomsPerBlock,
        d_visibility, d_nearSpheres, d_nearCount, d_rasterAtomCount, d_activeCount, d_missingCount);
}

/**
 * The LOD proxies of the entries [*d_first, *d_last) of the list of nodes, read from the scene: proxiesPerNode()
 * threads per node. Most are small on screen.
 */
__host__ __device__ __forceinline__ unsigned int proxiesPerNode(const OocProxies& proxies)
{
    return OOC_DEFAULT_LOD_MAX_ATOMS_PER_NODE * (proxies.ellipsoids ? proxies.perBlock : 1u);
}

template <bool DepthFirst, bool Ellipsoids>
__global__ void lodRasterKernel(
    const OocOctreeNode* __restrict__ octree,
    const unsigned int*  __restrict__ lodNodes,
    const unsigned int*  __restrict__ d_first,
    const unsigned int*  __restrict__ d_last,
    OocProxies                        proxies,
    unsigned long long*  __restrict__ visibility,
    OocNearSphere*       __restrict__ nearSpheres,
    unsigned int*        __restrict__ nearCount,
    unsigned int*        __restrict__ rasterAtomCount)
{
    const unsigned int perNode = proxiesPerNode(proxies);
    const unsigned int thread = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int entry = *d_first + thread / perNode, i = thread % perNode;
    if (entry >= *d_last) return;
    const OocOctreeNode& node = octree[lodNodes[entry]];
    if (i >= node.lodCount) return;
    const unsigned int proxy = static_cast<unsigned int>(node.lodOffset) + i;
    if (rasterProxy<DepthFirst, Ellipsoids>(oocRasterCst.camera, proxies, proxy, visibility, nearSpheres, nearCount))
        atomicAdd(rasterAtomCount, 1u);
}

extern "C" void launchLodRaster(
    const OocOctreeNode* d_octree, const unsigned int* d_lodNodes, const unsigned int* d_first, const unsigned int* d_last, unsigned int bound,
    const OocProxies& proxies,
    unsigned long long* d_visibility, OocNearSphere* d_nearSpheres, unsigned int* d_nearCount,
    unsigned int* d_rasterAtomCount, bool depthFirst, cudaStream_t stream)
{
    if (bound == 0) return;
    const auto kernel = proxies.ellipsoids ? (depthFirst ? lodRasterKernel<true, true> : lodRasterKernel<false, true>)
                                           : (depthFirst ? lodRasterKernel<true, false> : lodRasterKernel<false, false>);
    kernel<<<(bound * proxiesPerNode(proxies) + 255) / 256, 256, 0, stream>>>(
        d_octree, d_lodNodes, d_first, d_last, proxies, d_visibility, d_nearSpheres, d_nearCount,
        d_rasterAtomCount);
}

// ─────────────────── Near spheres, by tiles ───────────────────

/**
 * One thread group per screen tile, one thread per pixel. The group goes through the whole list
 * of near spheres: its threads keep in shared memory the ones that touch the tile and are not
 * behind everything drawn in it, and when a batch is full every thread tests it with its ray.
 *
 * The tiles of the binning pipeline do the same work, but there every (tile, sphere) pair is
 * written, sorted and counted first. Here near spheres are few and cover most of the screen, so
 * the pairs would be many and the list is short: each tile just reads it.
 */
template <bool Ellipsoids, bool Packed>
__global__ void nearRasterKernel(
    OocPool                          pool,
    OocProxies                       proxies,
    OocNearSphere*      __restrict__ nearSpheres,
    const unsigned int* __restrict__ nearCount,
    unsigned long long* __restrict__ visibility,
    unsigned int*       __restrict__ rasterAtomCount)
{
    constexpr unsigned int kThreads = OOC_NEAR_TILE * OOC_NEAR_TILE;
    // Center and radius of a sphere; an ellipsoid adds the rest of its axes in shAxes.
    __shared__ glm::vec4 shSphere[2 * kThreads];
    __shared__ glm::vec4 shAxes[Ellipsoids ? 4 * kThreads : 1];
    __shared__ float shNearest[2 * kThreads];
    __shared__ unsigned int shEntry[2 * kThreads];
    __shared__ unsigned int shIndex[2 * kThreads];  // with OOC_NEAR_STAND_IN
    __shared__ unsigned int shCount;
    __shared__ unsigned int shFar;  // encoded depth of the farthest pixel of the tile

    const unsigned int total = min(*nearCount, OOC_NEAR_CAPACITY);
    if (total == 0) return;

    const unsigned int thread = threadIdx.y * OOC_NEAR_TILE + threadIdx.x;
    const unsigned int x0 = blockIdx.x * OOC_NEAR_TILE, y0 = blockIdx.y * OOC_NEAR_TILE;
    const unsigned int px = x0 + threadIdx.x, py = y0 + threadIdx.y;
    const unsigned int W = oocRasterCst.screenWidth, H = oocRasterCst.screenHeight;
    const bool onScreen = px < W && py < H;
    const rc::RayCamera cam = oocRasterCst.camera;
    const glm::vec3 rd = rc::primaryRay(cam, px, py);

    // A pixel outside the screen has depth 0: nothing improves it.
    const unsigned long long before = onScreen ? visibility[py * W + px] : 0ull;
    unsigned long long word = before;
    unsigned int winner = 0;

    if (thread == 0) {
        shCount = 0;
        shFar = 0;
    }
    __syncthreads();
    atomicMax(&shFar, static_cast<unsigned int>(word >> 32));
    __syncthreads();

    for (unsigned int base = 0; base < total; base += kThreads) {
        const unsigned int entry = base + thread;
        if (entry < total) {
            const OocNearSphere s = nearSpheres[entry];
            if ((s.xRange & 0xFFFFu) < x0 + OOC_NEAR_TILE && (s.xRange >> 16) > x0 &&
                (s.yRange & 0xFFFFu) < y0 + OOC_NEAR_TILE && (s.yRange >> 16) > y0 &&
                rc::encodeDepth(s.nearest) <= shFar) {
                const unsigned int index = s.index & ~OOC_NEAR_DRAWN;
                const unsigned int place = index & ~OOC_NEAR_STAND_IN;
                const bool proxy = place >= proxies.first;
                const unsigned int k = atomicAdd(&shCount, 1u);
                if (Ellipsoids && proxy) {
                    const EllipsoidShape e = ellipsoidShape(cam, proxies.ellipsoids[place - proxies.first]);
                    shSphere[k] = glm::vec4(e.center, e.axis[0].x);
                    shAxes[2 * k] = glm::vec4(e.axis[0].y, e.axis[0].z, e.axis[1].x, e.axis[1].y);
                    shAxes[2 * k + 1] = glm::vec4(e.axis[1].z, e.axis[2]);
                } else {
                    const SphereShape s = sphereShape(cam, proxy ? proxies.spheres[place - proxies.first]
                                                                : poolAtom<Packed>(pool, place / pool.atomsPerBlock, place));
                    shSphere[k] = glm::vec4(s.center, s.radius);
                }
                shNearest[k] = s.nearest;
                shEntry[k] = entry;
                shIndex[k] = index;
            }
        }
        __syncthreads();
        const unsigned int count = shCount;
        if (count <= kThreads && base + kThreads < total) {
            __syncthreads();  // nobody adds before everybody has read the count
            continue;
        }

        for (unsigned int k = 0; k < count; k++) {
            if (rc::encodeDepth(shNearest[k]) > static_cast<unsigned int>(word >> 32)) continue;
            const glm::vec4 sphere = shSphere[k];
            rc::Hit hit;
            if (Ellipsoids && (shIndex[k] & ~OOC_NEAR_STAND_IN) >= proxies.first) {
                const glm::vec4 a = shAxes[2 * k], b = shAxes[2 * k + 1];
                ooc::Ellipsoid e;
                e.center = glm::vec3(sphere);
                e.axis[0] = glm::vec3(sphere.w, a.x, a.y);
                e.axis[1] = glm::vec3(a.z, a.w, b.x);
                e.axis[2] = glm::vec3(b.y, b.z, b.w);
                hit = ooc::intersectEllipsoid(cam.position, rd, e);
            } else {
                hit = rc::intersectSphere(cam.position, rd, glm::vec3(sphere), sphere.w);
            }
            if (!hit.valid) continue;
            const unsigned long long candidate =
                rc::packVisibility(rc::viewDepth(cam, rd, hit.t), rc::makePrimitiveId(false, false, shIndex[k] & ~OOC_NEAR_STAND_IN)) |
                (shIndex[k] & OOC_NEAR_STAND_IN ? kStandInBit : 0ull);
            if (candidate < word) {
                word = candidate;
                winner = shEntry[k];
            }
        }
        __syncthreads();
        if (thread == 0) {
            shCount = 0;
            shFar = 0;
        }
        __syncthreads();
        atomicMax(&shFar, static_cast<unsigned int>(word >> 32));
        __syncthreads();
    }

    if (word < before && word < atomicMin(&visibility[py * W + px], word) &&
        !(nearSpheres[winner].index & OOC_NEAR_DRAWN) &&
        !(atomicOr(&nearSpheres[winner].index, OOC_NEAR_DRAWN) & OOC_NEAR_DRAWN))
        atomicAdd(rasterAtomCount, 1u);
}

extern "C" void launchNearRaster(
    const OocPool& pool, const OocProxies& proxies,
    OocNearSphere* d_nearSpheres, const unsigned int* d_nearCount,
    unsigned int width, unsigned int height, unsigned long long* d_visibility,
    unsigned int* d_rasterAtomCount, cudaStream_t stream)
{
    const dim3 block(OOC_NEAR_TILE, OOC_NEAR_TILE);
    const dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
    const auto kernel = withConstants(proxies.ellipsoids != nullptr, pool.words != nullptr, [](auto ellipsoids, auto packed) {
        return &nearRasterKernel<decltype(ellipsoids)::value, decltype(packed)::value>;
    });
    kernel<<<grid, block, 0, stream>>>(pool, proxies, d_nearSpheres, d_nearCount, d_visibility, d_rasterAtomCount);
}

// ─────────────────── Resolve ───────────────────

__device__ inline glm::vec3 unpackRgb(unsigned int rgb)
{
    return glm::vec3((rgb & 0xFFu) * (1.0f / 255.0f),
                     ((rgb >> 8) & 0xFFu) * (1.0f / 255.0f),
                     ((rgb >> 16) & 0xFFu) * (1.0f / 255.0f));
}

template <bool Aux, bool Ellipsoids, bool Packed>
__global__ void resolveOocKernel(
    const unsigned long long* __restrict__ visibility,
    OocPool                                pool,
    OocProxies                             proxies,
    const unsigned int*       __restrict__ palette,     // 256 colors, or null
    cudaSurfaceObject_t                    colorImage,
    cudaSurfaceObject_t                    viewDepthImage,
    cudaSurfaceObject_t                    entityImage)
{
    const unsigned int px = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= (unsigned)oocRasterCst.screenWidth || py >= (unsigned)oocRasterCst.screenHeight) return;

    const unsigned long long word = visibility[py * oocRasterCst.screenWidth + px];

    glm::vec3 color(30.0f / 255.0f);  // Background
    float depth = oocRasterCst.farPlane;
    unsigned int entity = 0xFFFFFFFFu;  // render::NO_ENTITY

    if (word != rc::kEmptyVisibility) {
        const unsigned int idx = rc::primitiveIndex(rc::visibilityPrimitive(word));
        const bool proxy = idx >= proxies.first;

        // The raster pass established the hit; only the normal is needed.
        const rc::RayCamera cam = oocRasterCst.camera;
        const glm::vec3 rd = rc::primaryRay(cam, px, py);
        glm::vec3 base = rc::atomColor();
        rc::Hit hit;
        if (Ellipsoids && proxy) {
            const OocEllipsoid e = proxies.ellipsoids[idx - proxies.first];
            base = ooc::ellipsoidColor(e);
            hit = ellipsoidShape(cam, e).intersect(cam.position, rd);
        } else {
            const unsigned int slot = idx / pool.atomsPerBlock;
            if (proxy)
                base = unpackRgb(proxies.info[idx - proxies.first] & OOC_INFO_COLOR_MASK);
            else if (palette)
                base = unpackRgb(palette[poolColor<Packed>(pool, slot, idx)]);
            hit = sphereShape(cam, proxy ? proxies.spheres[idx - proxies.first] : poolAtom<Packed>(pool, slot, idx))
                      .intersect(cam.position, rd);
        }
        color = rc::shadeLambert(base, hit.normal, rd);
        if (Aux) {
            depth = rc::visibilityDepth(word & ~kStandInBit);
            if (!proxy) entity = pool.ids[idx];
        }
    }

    const uchar4 pixel = make_uchar4(rc::toByte(color.x), rc::toByte(color.y), rc::toByte(color.z), 255);
    surf2Dwrite(pixel, colorImage, px * sizeof(uchar4), py);
    if (Aux) {
        surf2Dwrite(depth, viewDepthImage, px * sizeof(float), py);
        surf2Dwrite(entity, entityImage, px * sizeof(unsigned int), py);
    }
}

extern "C" void launchResolveOoc(
    const unsigned long long* d_visibility,
    const OocPool&            pool,
    const OocProxies&         proxies,
    const unsigned int*       d_palette,
    unsigned int              width,
    unsigned int              height,
    cudaSurfaceObject_t       colorImage,
    cudaSurfaceObject_t       viewDepthImage,
    cudaSurfaceObject_t       entityImage,
    bool                      auxiliary,
    cudaStream_t              stream)
{
    const dim3 block(16, 16);
    const dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
    const auto kernel = withConstants(proxies.ellipsoids != nullptr, pool.words != nullptr, [&](auto ellipsoids, auto packed) {
        constexpr bool E = decltype(ellipsoids)::value, P = decltype(packed)::value;
        return auxiliary ? &resolveOocKernel<true, E, P> : &resolveOocKernel<false, E, P>;
    });
    kernel<<<grid, block, 0, stream>>>(d_visibility, pool, proxies, d_palette,
                                       colorImage, viewDepthImage, entityImage);
}

// ─────────────────── HiZ ───────────────────

// Farthest view depth of each tile; +infinity when any pixel of the tile is empty,
// so a tile with a hole (or a stand-in) never occludes (the culling kernels rely on it).
__global__ void hizDownsampleKernel(
    const unsigned long long* __restrict__ visibility,
    cudaSurfaceObject_t                    hizSurface,
    int fullWidth, int fullHeight, int hizWidth, int hizHeight)
{
    const int hx = blockIdx.x * blockDim.x + threadIdx.x;
    const int hy = blockIdx.y * blockDim.y + threadIdx.y;
    if (hx >= hizWidth || hy >= hizHeight) return;

    const int scaleX = (fullWidth + hizWidth - 1) / hizWidth;
    const int scaleY = (fullHeight + hizHeight - 1) / hizHeight;
    const int x0 = hx * scaleX;
    const int y0 = hy * scaleY;
    const int x1 = min(x0 + scaleX, fullWidth);
    const int y1 = min(y0 + scaleY, fullHeight);

    float maxD = 0.0f;
    for (int y = y0; y < y1; y++) {
        for (int x = x0; x < x1; x++) {
            const unsigned long long word = visibility[y * fullWidth + x];
            // A stand-in hides nothing: what is behind may be needed. The empty word has the bit too.
            maxD = fmaxf(maxD, word & kStandInBit ? INFINITY : rc::visibilityDepth(word));
        }
    }
    surf2Dwrite(maxD, hizSurface, hx * static_cast<int>(sizeof(float)), hy);
}

extern "C" void launchHizDownsample(
    const unsigned long long* d_visibility,
    cudaSurfaceObject_t       hizSurface,
    int fullWidth, int fullHeight,
    int hizWidth, int hizHeight,
    cudaStream_t stream)
{
    const dim3 block(16, 16);
    const dim3 grid((hizWidth + 15) / 16, (hizHeight + 15) / 16);
    hizDownsampleKernel<<<grid, block, 0, stream>>>(
        d_visibility, hizSurface, fullWidth, fullHeight, hizWidth, hizHeight);
}
