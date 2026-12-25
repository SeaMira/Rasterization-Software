#include "outofcore_renderer.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <vector>

#include <imgui.h>
#include <nvtx3/nvToolsExt.h>

#include "ooc_kernels.h"
#include "outofcore/atom_source.h"
#include "outofcore/preprocess_parts.h"
#include "outofcore/preprocessor.h"
#include "render/profiling.h"

namespace ooc
{

namespace
{

/** The prefetch looks this many frames ahead (a block takes 2 to 4 frames to arrive)... */
constexpr float kPrefetchFrames = 12.0f;
/** ...and is computed again every so many frames. */
constexpr uint64_t kPrefetchEvery = 2;
/** The views at the sides are turned this part of the field of view, so that they touch this one. */
constexpr float kSideTurn = 0.9f;
/** Change of the direction of the camera in a frame (radians) above which it is turning. */
constexpr float kTurning = 1e-4f;
/** How far the side is looked for while it turns. */
constexpr float kFarFrames = 100.0f;

const char* methodName(OocOcclusionMethod method)
{
    static const char* names[] = {"none", "probabilistic", "probabilistic_overlap", "hiz", "hiz_probabilistic",
                                  "hiz_two_phase"};
    return names[static_cast<int>(method)];
}

const char* hierarchyName(OocHierarchy hierarchy)
{
    return hierarchy == OocHierarchy::OCTREE ? "octree" : "bvh";
}

} // namespace

OutOfCoreRenderer::OutOfCoreRenderer(const SceneSettings& settings, bool useGraph)
    : m_settings(settings), m_useGraph(useGraph)
{
    int deviceCount = 0;
    cudaGetDeviceCount(&deviceCount);
    if (deviceCount == 0)
        throw std::runtime_error("[OOC] No CUDA devices found");
    cudaCheck(cudaSetDevice(0), "cudaSetDevice");

    m_config.atomsPerBlock       = std::max(1, settings.oocAtomsPerBlock);
    m_config.maxOctreeDepth      = settings.oocMaxOctreeDepth;
    m_config.blocksPerLeaf       = settings.oocBlocksPerLeaf;
    m_config.maxBlockPoolSlots   = std::max(1, settings.oocMaxBlockPoolSlots);
    m_config.maxVisibleBlocks    = std::max(0, settings.oocMaxVisibleBlocks);
    m_config.maxRequestsPerFrame = std::max(1, settings.oocMaxRequestsPerFrame);
    m_config.compactBlocks       = settings.oocCompactBlocks;
    m_streaming.setReadTogether(settings.oocReadTogether);
    m_config.ioThreads           = std::clamp(settings.oocIoThreads, 1, 64);
    m_config.visibilityThreshold = settings.oocVisibilityThreshold;
    m_config.occlusionMethod     = parseOcclusionMethod(settings.oocOcclusionMethod);
    m_config.hierarchy           = parseHierarchy(settings.oocHierarchy);
    m_visibilityThreshold        = m_config.visibilityThreshold;
    if (settings.oocProxies != "ellipsoids" && settings.oocProxies != "spheres")
        std::cerr << "[OOC] unknown outofcore.proxies \"" << settings.oocProxies << "\": using ellipsoids" << std::endl;
    m_packedPool                 = settings.oocCompactPool;
    m_ellipsoids                 = settings.oocProxies != "spheres";
    m_ellipsoidsPerBlock         = validEllipsoidsPerBlock(settings.oocEllipsoidsPerBlock);
    m_lodArea                    = std::max(0.0f, settings.oocLodArea);
    m_useHiz = needsHiz(m_config.occlusionMethod);
    m_verbose = std::getenv("OOC_VERBOSE") != nullptr;

    std::cout << "[OOC] Config: atomsPerBlock=" << m_config.atomsPerBlock
              << " maxDepth=" << m_config.maxOctreeDepth
              << " blocksPerLeaf=" << m_config.blocksPerLeaf
              << " poolSlots=" << m_config.maxBlockPoolSlots
              << " maxReq=" << m_config.maxRequestsPerFrame
              << " ioThreads=" << m_config.ioThreads
              << " compactBlocks=" << m_config.compactBlocks
              << " visThreshold=" << m_config.visibilityThreshold
              << " occlusion=" << methodName(m_config.occlusionMethod)
              << " hierarchy=" << hierarchyName(m_config.hierarchy) << std::endl;

    PF_MEMORY("counters");
    m_one.allocate(1);
    m_one[0] = 1;
    m_syncCounts.allocate(3);
}

OutOfCoreRenderer::~OutOfCoreRenderer()
{
    // Let the finished frames reach the statistics file, then free what the GPU may still use.
    try {
        m_stream.synchronize();
        consumeFinishedFrames(false);
        discardFrames();
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
    }
    m_statsLog.flush();

    const StreamingStats& ss = m_streaming.stats();
    std::cout << "[OOC] Streaming totals: uploaded=" << ss.blocksUploaded
              << " evicted=" << ss.blocksEvicted << " dropped=" << ss.blocksDropped
              << " prefetched=" << ss.blocksPrefetched << std::endl;
}

// ───────────────────────── scene ─────────────────────────

void OutOfCoreRenderer::waitIdle()
{
    m_stream.synchronize();
    discardFrames();
}

void OutOfCoreRenderer::discardFrames()
{
    while (m_frameCount > 0) {
        Targets::destroySurfaces(m_frames[m_frameFirst].surfaces);
        m_frames[m_frameFirst].surfaces = {};
        m_frameFirst = (m_frameFirst + 1) % kFramesInFlight;
        m_frameCount--;
    }
}

void OutOfCoreRenderer::allocateFrameRecords()
{
    PF_MEMORY("counters");
    for (FrameRecord& frame : m_frames) {
        frame.counters.allocate(7);
        frame.filteredIds.allocate(static_cast<std::size_t>(m_gpu.maxVisibleBlocks));
    }
}

void OutOfCoreRenderer::growLists()
{
    if (m_mostVisible <= static_cast<unsigned int>(m_gpu.maxVisibleBlocks)) return;
    const auto start = std::chrono::steady_clock::now();
    waitIdle();
    m_graphs.reset();  // they point into the lists
    const int before = m_gpu.maxVisibleBlocks;
    // Half as much again, so that a camera that moves back does not come here every few frames.
    const uint64_t wanted = static_cast<uint64_t>(m_mostVisible) * 3 / 2;
    m_gpu.resizeLists(static_cast<int>(std::min<uint64_t>(wanted, m_totalBlocks)), m_config.occlusionMethod);
    allocateFrameRecords();
    resetTemporalState();  // the list to reuse is gone
    std::cout << "[OOC] " << m_mostVisible << " blocks in view and room for " << before << ": the lists grew to "
              << m_gpu.maxVisibleBlocks << " in "
              << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count()
              << " ms" << std::endl;
}

void OutOfCoreRenderer::setScene(const scene::SceneData& scene)
{
    waitIdle();
    m_graphs.reset();  // it points into the buffers released below
    m_statsLog.flush();
    m_ready = false;
    m_prefetch.stop();  // it reads the hierarchy
    m_streaming.destroy();
    m_gpu.destroy();
    m_palette.reset();
    m_stats = {};
    resetTemporalState();

    const uint64_t atomCount = scene::atomCount(scene);
    m_atomCount = atomCount;
    m_scene = &scene;
    std::cout << "[OOC] setScene: preprocessing " << atomCount << " atoms (" << hierarchyName(m_config.hierarchy)
              << ", block file, LOD); rendering resumes when it finishes." << std::endl;
    if (atomCount == 0) return;
    const bool hasColors = scene.colors.size() == scene.spheres.size();
    if (!scene.colors.empty() && !hasColors)
        std::cerr << "[OOC] setScene: " << scene.colors.size() << " colors for " << scene.spheres.size()
                  << " atoms; the colors are ignored." << std::endl;

    m_disks = findDataDisks();
    m_chosenDisk = loadChosenDisk();
    const DataPlace place = placeData(m_settings.oocDataDir, m_chosenDisk, m_disks, dataBytes(atomCount));
    m_dataDir = place.folder;
    m_dataDisk = place.disk;
    std::cout << "[OOC] Block file in " << m_dataDir;
    if (place.disk >= 0)
        std::cout << " (" << m_disks[place.disk].name << " " << diskKindName(m_disks[place.disk].kind) << ")";
    std::cout << ", " << place.reason << std::endl;
    if (place.disk >= 0 && m_disks[place.disk].kind == DiskKind::Mechanical)
        std::cout << "[OOC] A mechanical disk is too slow for a scene larger than the block pool." << std::endl;

    PreprocessResult prep;
    if (!scene.placements.empty()) {
        if (m_config.hierarchy == OocHierarchy::OCTREE)
            std::cerr << "[OOC] scenes with placements always use the BVH." << std::endl;
        const PlacedAtoms source(scene.spheres, scene.colors, scene.molecules, scene.placements);
        prep = preprocessInParts(source, m_dataDir, m_config,
                                 static_cast<uint64_t>(std::max(1, m_settings.oocAtomsPerPart)));
    } else {
        if (atomCount > 0x7FFFFFFFu)
            throw std::runtime_error("[OOC] more than 2^31 atoms are not supported");
        prep = preprocess(scene.spheres.data(), static_cast<uint32_t>(atomCount), m_dataDir,
                          m_config, m_verbose, hasColors ? scene.colors.data() : nullptr);
    }
    if (prep.blocks.empty())
        throw std::runtime_error("[OOC] preprocessing produced no blocks");

    EllipsoidLods shapes;
    // Only the scenes in parts keep their hierarchy in the disk; the others are prepared every time.
    const std::string shapesPath = scene.placements.empty() ? std::string() : m_dataDir + "/parts_ellipsoids.bin";
    const bool ellipsoids = m_ellipsoids && prepareEllipsoids(prep, m_ellipsoidsPerBlock, shapesPath, shapes);
    if (m_ellipsoids && !ellipsoids) std::cerr << "[OOC] the far groups are drawn as spheres" << std::endl;

    m_totalBlocks = static_cast<int>(prep.blocks.size());
    m_mostVisible = 0;
    m_poolSlots   = std::min(m_config.maxBlockPoolSlots, m_totalBlocks);
    // The visibility buffer has 30 bits for the position in the pool and, after it, the LOD proxies.
    if (static_cast<std::size_t>(m_poolSlots) * m_config.atomsPerBlock + (ellipsoids ? shapes.shapes.size() : prep.lodAtoms.size()) + 1 >= (std::size_t(1) << 30))
        throw std::runtime_error("[OOC] the block pool is too large (max_block_pool_slots): 2^30 atoms at most");

    m_gpu.create(prep, ellipsoids ? &shapes : nullptr, m_config.maxVisibleBlocks > 0 ? m_config.maxVisibleBlocks : m_totalBlocks,
                 m_config.occlusionMethod);
    const bool packedPool = m_packedPool && canPackPool(prep.blocks);
    if (m_packedPool && !packedPool)
        std::cerr << "[OOC] compact_pool needs every block in the compact form (compact_blocks): using the normal pool" << std::endl;
    m_streaming.initialize(m_poolSlots, m_totalBlocks, prep.blockFilePath, prep.blocks,
                           m_config.atomsPerBlock, m_config.maxRequestsPerFrame, m_config.ioThreads, packedPool);
    if (!prep.palette.empty()) {
        PF_MEMORY("scene");
        m_palette.allocate(prep.palette.size());
        cudaCheck(cudaMemcpy(m_palette.get(), prep.palette.data(), prep.palette.size() * sizeof(uint32_t),
                             cudaMemcpyHostToDevice), "upload colors");
    }
    allocateFrameRecords();
    m_nodes = std::move(prep.octreeNodes);
    m_blockIndex = std::move(prep.blockIndexBuffer);
    m_blocks = std::move(prep.blocks);
    m_prefetch.start(m_nodes, m_blockIndex, m_blocks);
    m_hasLastPose = false;

    // One-time setup sync so that cudaMemGetInfo sees every allocation.
    cudaCheck(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    VramEstimate vram;
    vram.pipelineBytes   = m_gpu.deviceBytes() + m_palette.bytes();
    vram.streamingBytes  = m_streaming.deviceMemoryBytes();
    vram.visibilityBytes = m_visibility.bytes();
    vram.hizBytes        = (m_useHiz && m_hiz) ? static_cast<std::size_t>(m_hizWidth) * m_hizHeight * sizeof(float) : 0;
    vram.colorBytes      = static_cast<std::size_t>(m_width) * m_height * 4;
    cudaMemGetInfo(&vram.cudaFreeBytes, &vram.cudaTotalBytes);
    std::cout << "[OOC] VRAM (estimated device buffers): pipeline=" << vram.pipelineBytes
              << " B, streaming=" << vram.streamingBytes << " B, visibility=" << vram.visibilityBytes
              << " B, HiZ=" << vram.hizBytes << " B, color~RGBA8=" << vram.colorBytes << " B" << std::endl;
    appendPreprocessAndVramCsv(m_settings.oocPreprocessStatsCsvPath, m_settings.sceneType, m_atomCount, prep, vram);

    if (m_settings.oocPreload) preloadPool();

    m_statsLog.configure(m_settings.oocStatsAccumulateFrames, m_settings.oocStatsCsvPath,
                         m_settings.sceneType, m_atomCount, m_totalBlocks, m_poolSlots);
    PF_META("ooc_pool_slots", std::to_string(m_poolSlots));
    PF_META("ooc_blocks", std::to_string(m_totalBlocks));
    m_frameId = 0;
    m_ready = true;
}

// ───────────────────────── screen ─────────────────────────

void OutOfCoreRenderer::resize(int width, int height)
{
    waitIdle();
    m_graphs.reset();  // it points into the visibility buffer and the HiZ
    m_width = std::max(1, width);
    m_height = std::max(1, height);
    resetTemporalState();

    // Before the first frame an "empty" view depth is just a very large distance.
    PF_MEMORY("screen");
    m_targets.resize(m_width, m_height, 1.0e30f);
    m_visibility.allocate(static_cast<std::size_t>(m_width) * m_height);
    launchClearVisibility(m_visibility.get(), m_width, m_height, m_stream.get());

    // Allocated with every method (a few KB), so the method can change while running.
    m_hiz.reset();
    const int level = std::max(0, m_settings.downsampleLevel);
    m_hizWidth = m_width >> level;
    m_hizHeight = m_height >> level;
    if (m_hizWidth >= 1 && m_hizHeight >= 1) {
        m_hiz = std::make_unique<DepthDownsampleCUDA>(level, m_width, m_height);
        // An empty frame is +infinity everywhere: nothing is occluded before the first frame.
        launchHizDownsample(m_visibility.get(), m_hiz->getSurface(), m_width, m_height,
                            m_hizWidth, m_hizHeight, m_stream.get());
    } else {
        m_hizWidth = m_hizHeight = 0;
        std::cerr << "[OOC] the window is too small for HiZ level " << level
                  << "; occlusion falls back to none/probabilistic." << std::endl;
    }
    m_stream.synchronize();
}

HizView OutOfCoreRenderer::hizView() const
{
    HizView view;
    if (m_useHiz && m_hiz && m_hiz->isValid()) {
        view.texture = m_hiz->getTexture();
        view.surface = m_hiz->getSurface();
        view.width = m_hizWidth;
        view.height = m_hizHeight;
        view.screenWidth = m_width;
        view.screenHeight = m_height;
    }
    return view;
}

bool OutOfCoreRenderer::cullsProxies() const
{
    // With few nodes there is little to hide, and the two extra steps of the graph cost 0.03 ms.
    constexpr int kFewNodes = 4096;
    return m_proxyOcclusion && m_gpu.maxLodNodes >= kFewNodes &&
           m_config.occlusionMethod == OocOcclusionMethod::HIZ_TWO_PHASE && hizView().texture != 0;
}

DrawSource OutOfCoreRenderer::drawSource() const
{
    DrawSource source;
    source.pool = m_streaming.getPool();
    source.slotMap = m_streaming.getSlotMap();
    source.atomsPerBlock = m_config.atomsPerBlock;
    source.width = m_width;
    source.height = m_height;
    source.nearTiles = m_nearTiles;
    source.depthFirst = m_depthFirst;
    source.proxies.spheres = m_gpu.lodAtoms.get();
    source.proxies.info = m_gpu.lodInfo.get();
    source.proxies.standIn = m_gpu.standIn.get();
    source.proxies.ellipsoids = m_gpu.ellipsoids.get();
    source.proxies.perBlock = static_cast<unsigned int>(std::max(1, m_gpu.ellipsoidsPerBlock));
    source.proxies.first = static_cast<unsigned int>(m_poolSlots * m_config.atomsPerBlock);
    source.proxies.drawStandIns = m_standIns;
    source.cullProxies = cullsProxies();
    return source;
}

void OutOfCoreRenderer::setOcclusionMethod(OocOcclusionMethod method)
{
    if (method == m_config.occlusionMethod) return;
    waitIdle();
    m_graphs.reset();  // they hold the passes of the old method
    m_config.occlusionMethod = method;
    if (m_ready) {
        m_gpu.resizeLists(m_gpu.maxVisibleBlocks, method);
        cudaMemsetAsync(m_gpu.lodFirstPhaseCount.get(), 0, sizeof(unsigned int), m_stream.get());
    }
    m_useHiz = needsHiz(method);
    // No frame kept the HiZ up to date with the other methods: rebuild it from the last picture.
    updateHiz(hizView(), m_visibility.get(), m_stream.get());
    resetTemporalState();
}

void OutOfCoreRenderer::setNearTiles(bool on)
{
    if (on == m_nearTiles) return;
    waitIdle();
    m_graphs.reset();  // they hold, or lack, the pass
    m_nearTiles = on;
}

void OutOfCoreRenderer::setProxyOcclusion(bool on)
{
    if (on == m_proxyOcclusion) return;
    waitIdle();
    m_graphs.reset();  // they hold, or lack, the passes
    m_proxyOcclusion = on;
    if (m_ready)  // without the test the whole list is drawn at once
        cudaMemsetAsync(m_gpu.lodFirstPhaseCount.get(), 0, sizeof(unsigned int), m_stream.get());
    resetTemporalState();  // the two ways draw from different lists
}

void OutOfCoreRenderer::setDepthFirst(bool on)
{
    if (on == m_depthFirst) return;
    waitIdle();
    m_graphs.reset();  // they hold one of the two kernels
    m_depthFirst = on;
}

void OutOfCoreRenderer::setStandIns(bool on)
{
    if (on == m_standIns) return;
    waitIdle();
    m_graphs.reset();  // they hold whether the raster has them
    m_standIns = on;
}

void OutOfCoreRenderer::setProxies(bool ellipsoids, int perBlock)
{
    perBlock = validEllipsoidsPerBlock(perBlock);
    if (ellipsoids == m_ellipsoids && perBlock == m_ellipsoidsPerBlock) return;
    // Another number of them changes nothing while spheres are drawn.
    m_rebuildScene |= ellipsoids || m_ellipsoids;  // done at the start of the next frame
    m_ellipsoids = ellipsoids;
    m_ellipsoidsPerBlock = perBlock;
}

void OutOfCoreRenderer::setLodArea(float area)
{
    if (area == m_lodArea) return;
    m_lodArea = area;
    resetTemporalState();  // the list to reuse was made with the other
}

void OutOfCoreRenderer::chooseDataDisk(const std::string& name)
{
    m_diskMessage.clear();
    const std::vector<DataDisk> disks = findDataDisks();
    const int disk = findDisk(disks, name);
    if (disk >= 0 && !hasRoom(disks[disk], dataBytes(m_atomCount))) {
        m_diskMessage = "No room in " + disks[disk].name + " for this scene: it needs " +
                        std::to_string(dataBytes(m_atomCount) / 1000000000 + 1) + " GB. Nothing was changed.";
        std::cerr << "[OOC] " << m_diskMessage << std::endl;
        return;
    }
    m_previousDisk = m_chosenDisk;
    saveChosenDisk(name);
    m_diskChanged = true;
    m_rebuildScene = true;  // done at the start of the next frame
}

void OutOfCoreRenderer::updatePrefetch(Camera& camera)
{
    const CameraPose pose{camera.getPosition(), camera.getFront(), camera.getUp()};
    if (m_prefetchOn) {
        if (m_prefetch.take(m_prefetchLists)) m_streaming.setPrefetch(m_prefetchLists.ahead, m_prefetchLists.side);
        if (m_hasLastPose && m_frameId % kPrefetchEvery == 0) {
            PrefetchWorker::Request request;
            request.projection = camera.getProjection();
            request.ahead = extrapolate(m_lastPose, pose, kPrefetchFrames);
            // A fast turn asks for thousands of blocks at once, too late for the disk. While the camera
            // turns, the side is the one it turns to; otherwise the four sides, one each time.
            request.withSide = m_aroundOn;
            const float sideTurn = kSideTurn * camera.getFov();
            const float step = glm::length(pose.front - m_lastPose.front);
            const bool turning = step > kTurning;
            request.side = turning
                ? extrapolate(m_lastPose, pose, std::min(kFarFrames, std::tan(glm::radians(sideTurn)) / step))
                : turned(pose, m_nextSide, sideTurn);
            request.sideBlocks = static_cast<std::size_t>(m_poolSlots) / 8;
            request.lodAreaThreshold = m_lodArea;
            if (m_prefetch.request(request) && !turning) m_nextSide = (m_nextSide + 1) % 4;
        }
    }
    m_lastPose = pose;
    m_hasLastPose = true;
}

void OutOfCoreRenderer::preloadPool()
{
    const int wanted = std::min(m_poolSlots, m_totalBlocks);
    std::vector<uint32_t> blocks(static_cast<std::size_t>(wanted));
    std::iota(blocks.begin(), blocks.end(), 0u);
    const auto start = std::chrono::steady_clock::now();
    while (m_streaming.stats().blocksUploaded < static_cast<uint64_t>(wanted) &&
           std::chrono::steady_clock::now() - start < std::chrono::seconds(60)) {
        m_streaming.endFrame(blocks.data(), static_cast<uint32_t>(wanted), glm::vec3(0.0f));
        m_streaming.beginUploads();
        m_streaming.publishUploads(m_stream.get());
        m_streaming.markFrameEnd(m_stream.get());
        m_stream.synchronize();
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    std::cout << "[OOC] Preloaded " << m_streaming.stats().blocksUploaded << " of " << m_totalBlocks << " blocks in "
              << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count()
              << " ms" << std::endl;
}

// ───────────────────────── frames ─────────────────────────

void OutOfCoreRenderer::consumeFinishedFrames(bool waitForOldest)
{
    while (m_frameCount > 0) {
        FrameRecord& record = m_frames[m_frameFirst];
        if (!record.done.done()) {
            if (!waitForOldest) break;
            record.done.synchronize();
            waitForOldest = false;
        }
        retire(record);
        m_frameFirst = (m_frameFirst + 1) % kFramesInFlight;
        m_frameCount--;
    }
}

void OutOfCoreRenderer::retire(FrameRecord& record)
{
    Targets::destroySurfaces(record.surfaces);
    record.surfaces = {};

    if (record.graph) {
        // The counts stayed on the device while the frame was queued.
        m_mostVisible = std::max(m_mostVisible, record.counters[4]);
        record.numVisible = std::min(record.counters[4], static_cast<unsigned int>(m_gpu.maxVisibleBlocks));
        record.lodCount = record.counters[5];
    }
    unsigned int numFiltered = 0;
    unsigned int numMissing = 0;
    unsigned int drawn = 0;
    if (record.streamed) {
        numFiltered = record.counters[0];
        numMissing = record.counters[1];
        // Hands the list to the LRU and what is missing from the pool to the I/O thread.
        m_streaming.endFrame(record.filteredIds.get(), std::min(numFiltered, record.listCopied), record.eye);
        updateSettled(record, numFiltered, numMissing);
        m_lastFiltered = numFiltered;
        PF_VALUE("ooc_blocks_wanted", numFiltered);
        PF_VALUE("ooc_blocks_missing", numMissing);
        PF_VALUE("ooc_blocks_resident", m_streaming.stats().blocksUploaded - m_streaming.stats().blocksEvicted);
        PF_VALUE("ooc_uploaded_total", m_streaming.stats().blocksUploaded);
        PF_VALUE("ooc_evicted_total", m_streaming.stats().blocksEvicted);
        PF_VALUE("ooc_dropped_total", m_streaming.stats().blocksDropped);
        PF_VALUE("ooc_prefetched_total", m_streaming.stats().blocksPrefetched);
    }
    if (record.streamed || record.lodCount > 0)
        drawn = record.counters[3];

    m_stats.visibleSpheres = static_cast<int>(record.numVisible) * m_config.atomsPerBlock + static_cast<int>(record.lodCount);
    m_stats.drawnSpheres = static_cast<int>(drawn);
    m_stats.visibleCylinders = 0;
    m_stats.drawnCylinders = 0;

    m_statsLog.addFrame(record.numVisible, numFiltered, numMissing, drawn, record.frameMs, record.frameId);
}

void OutOfCoreRenderer::updateSettled(const FrameRecord& record, unsigned int numFiltered, unsigned int numMissing)
{
    if (m_listSettled || !record.culledInView || record.viewId != m_viewId) return;
    // While blocks are missing the depth has holes and the culling lets hidden blocks pass.
    // Freezing that list would draw them for as long as the camera stays still.
    if (numMissing > 0) {
        m_hasViewCount = false;
        return;
    }
    const unsigned int lodNodes = record.culledProxies ? record.counters[6] : 0;
    m_listSettled = m_hasViewCount && numFiltered == m_viewCount && lodNodes == m_viewLodNodes;
    m_hasViewCount = true;
    m_viewCount = numFiltered;
    m_viewLodNodes = lodNodes;
}

void OutOfCoreRenderer::render(Camera& camera, const render::FrameOptions& options)
{
    const auto start = std::chrono::steady_clock::now();
    const double periodMs = m_hasLastStart ? std::chrono::duration<double, std::milli>(start - m_lastStart).count() : 0.0;
    m_lastStart = start;
    m_hasLastStart = true;
    if (!m_targets.valid()) return;
    growLists();

    // The hierarchy or the disk was changed in the GUI: preprocess the scene again (blocks until done).
    if (m_rebuildScene && m_scene) {
        m_rebuildScene = false;
        try {
            setScene(*m_scene);
            m_diskMessage.clear();
        } catch (const std::exception& e) {
            if (!m_diskChanged) throw;
            // A disk that cannot be written: back to the one before.
            m_diskMessage = e.what();
            std::cerr << m_diskMessage << std::endl;
            saveChosenDisk(m_previousDisk);
            m_diskChanged = false;
            setScene(*m_scene);
        }
        m_diskChanged = false;
    }

    nvtxRangePushA("OOC Frame");
    PF_PUSH_CUDA("OOC Frame");
    const cudaStream_t stream = m_stream.get();

    // Make room for this frame; a frame that finished earlier feeds the LRU and the statistics.
    consumeFinishedFrames(m_frameCount == kFramesInFlight);
    FrameRecord& record = m_frames[(m_frameFirst + m_frameCount) % kFramesInFlight];
    record.streamed = false;
    record.graph = false;
    record.cameraStatic = false;
    record.culledInView = false;
    record.numVisible = record.lodCount = 0;
    record.eye = camera.getPosition();
    record.frameId = m_frameId++;
    record.frameMs = periodMs;

    const bool drawSpheres = m_ready && options.spheres;
    const bool graphFrame = graphWanted(drawSpheres);
    // The two modes keep different bookkeeping of the reused list (counts on the host or on the device).
    if (graphFrame != m_lastFrameGraph) resetTemporalState();
    m_lastFrameGraph = graphFrame;
    record.graph = graphFrame;
    unsigned int listBound = 0;  ///< Upper bound of the length of the filtered list
    unsigned int lodCount = 0;
    unsigned int lodNodes = 0;   ///< Nodes drawn with their proxies
    const HizView hiz = hizView();
    const bool twoPhase = m_config.occlusionMethod == OocOcclusionMethod::HIZ_TWO_PHASE && hiz.texture != 0;
    bool hizUpdated = false;  ///< The second phase leaves the HiZ of this frame

    nvtxRangePushA("Upload Constants");
    PF_PUSH_CUDA("Upload Constants");
    uploadOocRasterConstants(makeRasterConstants(camera, m_width, m_height, m_nearTiles, m_exactBox, m_gpu.ellipsoidFrame), stream);
    PF_POP();
    nvtxRangePop();
    launchClearVisibility(m_visibility.get(), m_width, m_height, stream);

    if (drawSpheres) {
        updatePrefetch(camera);
        uploadOocConstants(makeCullConstants(camera, m_width, m_height, m_gpu, m_config, m_poolSlots,
                                             m_visibilityThreshold, m_lodArea), stream);

        // Exact comparison: at hundreds of frames per second a tolerance per frame would take
        // a slowly turning camera for a still one and never cull again.
        const glm::mat4 viewProj = camera.getProjection() * camera.getView();
        const bool sameView = m_hasHistory && viewProj == m_prevViewProj &&
                              m_prevThreshold == m_visibilityThreshold;
        if (!sameView) startView();
        // (A graph frame does not know the counts on the host; an empty list is drawn as nothing.)
        const bool reuseList = sameView && m_listSettled &&
                               (graphFrame || m_lastNumVisible > 0 || m_lastLodCount > 0);
        record.cameraStatic = reuseList;
        // The HiZ holds the previous frame. If that frame had another view it may have culled
        // blocks this view needs, so only lists culled against this same view can settle.
        record.culledInView = sameView && !reuseList;
        record.viewId = m_viewId;

        if (graphFrame) {
            if (!reuseList) {
                m_graphs.launchCull(stream);
                if (hiz.texture == 0) m_listSettled = true;  // it does not depend on any depth
            } else {
                // The list already holds both phases: the second one has nothing to add.
                cudaMemsetAsync(m_gpu.rejectedCount.get(), 0, sizeof(unsigned int), stream);
                if (cullsProxies()) cudaMemsetAsync(m_gpu.lodRejectedCount.get(), 0, sizeof(unsigned int), stream);
            }
            // The host work below overlaps with the culling on the GPU.
            consumeFinishedFrames(false);
            nvtxRangePushA("Stream Uploads");
            PF_PUSH_CUDA("Stream Uploads");
            m_streaming.beginUploads();
            PF_POP();
            nvtxRangePop();
            m_streaming.publishUploads(stream);
            m_graphs.launchDraw(stream);
            hizUpdated = twoPhase;
            // Upper bounds: the real counts are read back with the frame.
            listBound = static_cast<unsigned int>(m_gpu.maxVisibleBlocks);
        } else if (reuseList) {
            // The previous frame's block list and LOD proxies are still on the device (a
            // still camera runs none of the passes that overwrite them): draw them again.
            listBound = m_lastNumVisible;
            lodCount = m_lastLodCount;
            lodNodes = m_lastLodNodes;
            record.numVisible = m_lastNumVisible;
            consumeFinishedFrames(false);
            nvtxRangePushA("Stream Uploads");
            PF_PUSH_CUDA("Stream Uploads");
            m_streaming.beginUploads();
            PF_POP();
            nvtxRangePop();
        } else {
            traverseOctree(m_gpu, m_one.get(), stream);

            cudaMemcpyAsync(&m_syncCounts[0], m_gpu.visibleBlockCount.get(), sizeof(unsigned int),
                            cudaMemcpyDeviceToHost, stream);
            cudaMemcpyAsync(&m_syncCounts[1], m_gpu.lodActiveCount.get(), sizeof(unsigned int),
                            cudaMemcpyDeviceToHost, stream);
            cudaMemcpyAsync(&m_syncCounts[2], m_gpu.lodNodeCount.get(), sizeof(unsigned int),
                            cudaMemcpyDeviceToHost, stream);
            m_stream.synchronize();  // the only sync of the frame: the counts size the launches

            m_mostVisible = std::max(m_mostVisible, m_syncCounts[0]);
            record.numVisible = std::min(m_syncCounts[0], static_cast<unsigned int>(m_gpu.maxVisibleBlocks));
            lodCount = m_syncCounts[1];
            lodNodes = m_syncCounts[2];
            listBound = record.numVisible;

            // Everything before the sync has finished, so the frame before this one is readable.
            consumeFinishedFrames(false);

            // The upload overlaps with the culling below.
            nvtxRangePushA("Stream Uploads");
            PF_PUSH_CUDA("Stream Uploads");
            m_streaming.beginUploads();
            PF_POP();
            nvtxRangePop();

            cullByOcclusion(m_gpu, m_config.occlusionMethod, hiz, record.numVisible, stream);
            if (drawSource().cullProxies) {
                resetProxyLists(m_gpu, stream);
                cullProxies(m_gpu, hiz, lodNodes, stream);
            }
            if (hiz.texture == 0) m_listSettled = true;  // it does not depend on any depth
        }

        if (!graphFrame) {
            // Make the uploaded blocks resident: the stream waits for the copy, not the host.
            m_streaming.publishUploads(stream);
            const DrawSource source = drawSource();
            resetDrawCounters(m_gpu, source, stream);
            rasterizeBlocks(m_gpu, source, listBound, m_visibility.get(), stream);
            rasterizeLod(m_gpu, source, lodNodes, m_visibility.get(), stream);
            rasterizeNear(m_gpu, source, m_visibility.get(), stream);
            if (twoPhase && !reuseList && (listBound > 0 || (source.cullProxies && lodNodes > 0))) {
                beginSecondPhase(m_gpu, hiz, m_visibility.get(), stream);
                testRejected(m_gpu, hiz, listBound, stream);
                rasterizeBlocks(m_gpu, source, listBound, m_visibility.get(), stream);
                rasterizeNear(m_gpu, source, m_visibility.get(), stream);
                if (source.cullProxies && lodNodes > 0) {
                    testRejectedProxies(m_gpu, hiz, lodNodes, stream);
                    rasterizeLod(m_gpu, source, lodNodes, m_visibility.get(), stream);
                    rasterizeNear(m_gpu, source, m_visibility.get(), stream);
                }
                hizUpdated = true;
            }
        }

        m_prevViewProj = viewProj;
        m_prevThreshold = m_visibilityThreshold;
        m_hasHistory = true;
        m_lastNumVisible = listBound;
        m_lastLodCount = lodCount;
        m_lastLodNodes = lodNodes;
    } else {
        // Nothing is culled, so there is no list to reuse next frame.
        resetTemporalState();
    }

    // HiZ of this frame, used by the culling of the next one.
    if (!hizUpdated) updateHiz(hiz, m_visibility.get(), stream);

    // Resolve into the GL textures. They are mapped for this pass only; unmapping on the
    // stream makes the GL work that follows wait for it without a host synchronization.
    {
        nvtxRangePushA("Resolve");
        PF_PUSH_CUDA("Resolve");
        const Targets::Surfaces surfaces = m_targets.map(stream, options.auxiliaryTargets);
        const DrawSource source = drawSource();
        launchResolveOoc(m_visibility.get(), source.pool, source.proxies, m_palette.get(), m_width, m_height, surfaces.color, surfaces.viewDepth, surfaces.entityId,
                         options.auxiliaryTargets, stream);
        // Nothing reads the pool after the resolve: the next scatter may overwrite slots.
        m_streaming.markFrameEnd(stream);
        m_targets.unmap(stream);
        record.surfaces = surfaces;  // the kernel may still be running: destroyed in retire()
        PF_POP();
        nvtxRangePop();
    }

    // Results the host needs a frame or two later.
    record.lodCount = lodCount;
    record.streamed = drawSpheres && (graphFrame || listBound > 0);
    // A graph frame does not know the length: copy some more than the last one had. An entry left
    // out only reaches the LRU and the I/O thread a frame later.
    record.listCopied = graphFrame ? std::min(listBound, 2 * m_lastFiltered + 4096) : listBound;
    if (record.streamed) {
        cudaMemcpyAsync(&record.counters[0], m_gpu.filteredCount.get(), sizeof(unsigned int), cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(&record.counters[1], m_gpu.missingCount.get(), sizeof(unsigned int), cudaMemcpyDeviceToHost, stream);
        record.culledProxies = cullsProxies();
        if (record.culledProxies)
            cudaMemcpyAsync(&record.counters[6], m_gpu.lodDrawnCount.get(), sizeof(unsigned int), cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(&record.counters[2], m_gpu.activeCount.get(), sizeof(unsigned int), cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(record.filteredIds.get(), m_gpu.filteredBlockIds.get(),
                        record.listCopied * sizeof(unsigned int), cudaMemcpyDeviceToHost, stream);
    }
    if (drawSpheres && (graphFrame || listBound > 0 || lodCount > 0))
        cudaMemcpyAsync(&record.counters[3], m_gpu.rasterAtomCount.get(), sizeof(unsigned int), cudaMemcpyDeviceToHost, stream);
    if (graphFrame) {
        cudaMemcpyAsync(&record.counters[4], m_gpu.visibleBlockCount.get(), sizeof(unsigned int), cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(&record.counters[5], m_gpu.lodActiveCount.get(), sizeof(unsigned int), cudaMemcpyDeviceToHost, stream);
    }
    record.done.record(stream);
    m_frameCount++;

    if (m_verbose && record.frameId % 60 == 0 && !graphFrame) {
        const StreamingStats& ss = m_streaming.stats();
        std::cout << "[OOC] Frame " << record.frameId << " visible=" << record.numVisible
                  << " lod=" << lodCount
                  << " uploaded=" << ss.blocksUploaded << " evicted=" << ss.blocksEvicted
                  << " dropped=" << ss.blocksDropped << (record.cameraStatic ? " [CACHED]" : "") << std::endl;
    }
    PF_POP();
    nvtxRangePop();  // OOC Frame
}

bool OutOfCoreRenderer::graphWanted(bool drawSpheres)
{
    if (!drawSpheres || !m_useGraph || m_graphFailed) return false;
    if (!m_graphs.valid()) {
        GraphInputs in;
        in.gpu = &m_gpu;
        in.source = drawSource();
        in.method = m_config.occlusionMethod;
        in.hiz = hizView();
        in.visibility = m_visibility.get();
        in.oneOnHost = m_one.get();
        m_graphFailed = !m_graphs.build(in);
    }
    return m_graphs.valid();
}

std::vector<render::Param> OutOfCoreRenderer::params()
{
    using render::Param;
    using render::ParamValue;
    std::vector<Param> list;
    const auto flag = [&](const char* id, const char* label, const char* help, auto get, auto set) -> Param& {
        Param param{id, label, help, true};
        param.get = get;
        param.set = [set](const ParamValue& value) { set(std::get<bool>(value)); };
        list.push_back(std::move(param));
        return list.back();
    };

    Param method{"occlusion_method", "Descarte de lo oculto", "Cómo decide qué bloques están tapados y no hace falta dibujar.",
                 std::string("none")};
    method.choices = {"none", "probabilistic", "probabilistic_overlap", "hiz", "hiz_probabilistic", "hiz_two_phase"};
    method.choiceLabels = {"Ninguno", "Probabilístico", "Probabilístico con solape", "Hi-Z", "Hi-Z y probabilístico",
                           "Hi-Z en dos fases (exacto)"};
    method.get = [this] { return std::string(methodName(m_config.occlusionMethod)); };
    method.set = [this](const ParamValue& value) { setOcclusionMethod(parseOcclusionMethod(std::get<std::string>(value))); };
    method.alias = "occlusion";
    list.push_back(method);

    Param threshold{"visibility_threshold", "Umbral de visibilidad",
                    "Los bloques con menos probabilidad de verse no se dibujan. Solo en los métodos probabilísticos y Hi-Z.",
                    OOC_DEFAULT_VISIBILITY_THRESHOLD};
    threshold.get = [this] { return m_visibilityThreshold; };
    threshold.set = [this](const ParamValue& value) { m_visibilityThreshold = std::get<float>(value); };
    threshold.min = 1e-10;
    threshold.max = 1.0;
    threshold.logarithmic = true;
    threshold.enabled = [this] { return m_config.occlusionMethod != OocOcclusionMethod::NONE; };
    list.push_back(threshold);

    flag("cuda_graph", "Usar CUDA Graphs", "La CPU no espera a la tarjeta entre las pasadas de un cuadro.",
         [this] { return m_useGraph; }, [this](bool on) { m_useGraph = on; })
        .enabled = [this] { return !m_graphFailed; };
    flag("near_tiles", "Átomos cercanos por zonas", "Reparte por zonas de la pantalla los átomos que se ven muy grandes.",
         [this] { return m_nearTiles; }, [this](bool on) { setNearTiles(on); });
    flag("exact_box", "Probar solo los píxeles de la esfera", "Ajusta el rectángulo de cada átomo a los píxeles que de verdad puede cubrir.",
         [this] { return m_exactBox; }, [this](bool on) { m_exactBox = on; });
    flag("depth_first", "Mirar la profundidad antes del rayo", "Se salta el cálculo en los píxeles donde ya hay algo más cerca.",
         [this] { return m_depthFirst; }, [this](bool on) { setDepthFirst(on); });
    flag("proxy_occlusion", "Descartar también los grupos lejanos", "No dibuja las formas de los grupos lejanos que quedan tapados. Solo con Hi-Z en dos fases.",
         [this] { return m_proxyOcclusion; }, [this](bool on) { setProxyOcclusion(on); })
        .enabled = [this] { return m_config.occlusionMethod == OocOcclusionMethod::HIZ_TWO_PHASE; };
    flag("stand_ins", "Rellenar mientras llega el bloque", "Dibuja la forma aproximada de un bloque que todavía se está leyendo.",
         [this] { return m_standIns; }, [this](bool on) { setStandIns(on); });
    Param proxies{"proxies", "Forma de los grupos lejanos",
                  "Con qué se dibuja un grupo de átomos lejano o que todavía se está leyendo. Cambiarlo carga otra vez la escena.",
                  std::string("ellipsoids")};
    proxies.choices = {"ellipsoids", "spheres"};
    proxies.choiceLabels = {"Elipsoides", "Una esfera por bloque"};
    proxies.get = [this] { return std::string(m_ellipsoids ? "ellipsoids" : "spheres"); };
    proxies.set = [this](const ParamValue& value) { setProxies(std::get<std::string>(value) == "ellipsoids", m_ellipsoidsPerBlock); };
    proxies.slow = true;
    list.push_back(proxies);
    Param shapes{"ellipsoids_per_block", "Elipsoides por bloque",
                 "1, 2, 4 u 8. Más siguen mejor la forma de la molécula y ocupan más memoria. Cambiarlo los calcula otra vez.",
                 kMostEllipsoidsPerBlock};
    shapes.get = [this] { return m_ellipsoidsPerBlock; };
    shapes.set = [this](const ParamValue& value) { setProxies(m_ellipsoids, std::get<int>(value)); };
    shapes.min = 1;
    shapes.max = kMostEllipsoidsPerBlock;
    shapes.slow = shapes.advanced = true;
    shapes.enabled = [this] { return m_ellipsoids; };
    list.push_back(shapes);
    Param area{"lod_area", "Tamaño de un grupo lejano",
               "Parte de la pantalla por debajo de la cual un grupo se dibuja con su forma aproximada y no átomo por átomo. 0: nunca.",
               OOC_DEFAULT_LOD_AREA_THRESHOLD};
    area.get = [this] { return m_lodArea; };
    area.set = [this](const ParamValue& value) { setLodArea(std::get<float>(value)); };
    area.min = 0.0;
    area.max = 0.05;
    area.advanced = true;
    list.push_back(area);
    flag("stream_priorities", "Leer primero lo más cercano", "Pide al disco antes los bloques más cercanos a la cámara.",
         [this] { return m_streaming.priorities(); }, [this](bool on) { m_streaming.setPriorities(on); });
    Param together{"read_together", "Bloques por lectura", "Cuántos bloques vecinos en el disco puede traer una sola lectura. 1: de uno en uno.",
                   OOC_DEFAULT_READ_TOGETHER};
    together.get = [this] { return m_streaming.readTogether(); };
    together.set = [this](const ParamValue& value) { m_streaming.setReadTogether(std::get<int>(value)); };
    together.min = 1;
    together.max = AsyncBlockLoader::kMostTogether;
    together.advanced = true;
    list.push_back(together);
    flag("prefetch", "Adelantarse a la cámara", "Lee los bloques que la cámara está por ver.",
         [this] { return m_prefetchOn; }, [this](bool on) {
             m_prefetchOn = on;
             if (!on) m_streaming.setPrefetch({}, {});
         });
    flag("prefetch_around", "Leer también alrededor", "Lee los bloques que rodean la vista, por si la cámara gira.",
         [this] { return m_aroundOn; }, [this](bool on) { m_aroundOn = on; })
        .enabled = [this] { return m_prefetchOn; };

    Param hierarchy{"hierarchy", "Reparto en bloques", "Cambiarlo prepara otra vez la escena en el disco.", std::string("bvh")};
    hierarchy.choices = {"bvh", "octree"};
    hierarchy.choiceLabels = {"BVH", "Octree"};
    hierarchy.get = [this] { return std::string(hierarchyName(m_config.hierarchy)); };
    hierarchy.set = [this](const ParamValue& value) {
        const OocHierarchy wanted = parseHierarchy(std::get<std::string>(value));
        if (wanted == m_config.hierarchy) return;
        m_config.hierarchy = wanted;
        m_rebuildScene = true;  // done at the start of the next frame
    };
    hierarchy.slow = true;
    list.push_back(hierarchy);
    flag("compact_blocks", "Bloques comprimidos en el disco",
         "Cada bloque ocupa menos de la mitad y se lee antes; las posiciones se redondean a 0,00012 Å. Cambiarlo prepara otra vez la escena.",
         [this] { return m_config.compactBlocks; }, [this](bool on) {
             if (on == m_config.compactBlocks) return;
             m_config.compactBlocks = on;
             m_rebuildScene = true;
         })
        .slow = true;
    flag("compact_pool", "Bloques comprimidos en la tarjeta",
         "Un átomo ocupa 8 bytes de la tarjeta y no 21: caben 2,6 veces más bloques. Necesita los bloques comprimidos en el disco. Cambiarlo carga otra vez la escena.",
         [this] { return m_packedPool; }, [this](bool on) {
             if (on == m_packedPool) return;
             m_packedPool = on;
             m_rebuildScene = true;
         })
        .slow = true;
    return list;
}

bool OutOfCoreRenderer::toggleOption(const std::string& name)
{
    if (name.rfind("disk=", 0) != 0) return render::applyToggle(params(), name);
    if (m_settings.oocDataDir != "auto") return false;
    chooseDataDisk(name.substr(5));  // "disk=auto" goes back to the automatic choice
    return true;
}

// ───────────────────────── gui ─────────────────────────

void OutOfCoreRenderer::drawDiskGui()
{
    constexpr double GB = 1e9;
    if (m_settings.oocDataDir != "auto" || m_disks.empty()) {
        ImGui::TextWrapped("Data in %s (outofcore.data_dir)", m_dataDir.c_str());
        return;
    }
    const auto label = [&](const DataDisk& d) {
        char text[96];
        std::snprintf(text, sizeof(text), "%s %s, %.0f GB free", d.name.c_str(), diskKindName(d.kind), d.freeBytes / GB);
        return std::string(text);
    };
    const std::string& chosen = m_chosenDisk;
    const std::string now = m_dataDisk >= 0 ? label(m_disks[m_dataDisk]) : m_dataDir;
    if (ImGui::BeginCombo("Disk", (chosen.empty() ? "Automatic: " + now : now).c_str())) {
        // Another disk prepares the scene again there, unless it already did.
        if (ImGui::Selectable("Automatic (the fastest with room)", chosen.empty()) && !chosen.empty()) chooseDataDisk("");
        for (const DataDisk& d : m_disks)
            if (ImGui::Selectable(label(d).c_str(), d.name == chosen) && d.name != chosen) chooseDataDisk(d.name);
        ImGui::EndCombo();
    }
    if (!m_diskMessage.empty()) ImGui::TextWrapped("%s", m_diskMessage.c_str());
    for (int i = 0; i < static_cast<int>(m_disks.size()); i++) {
        DataDisk& d = m_disks[i];
        if (i == m_dataDisk || d.usedBytes == 0) continue;
        ImGui::PushID(i);
        ImGui::Text("%s still has %.1f GB of this program", d.name.c_str(), d.usedBytes / GB);
        ImGui::SameLine();
        if (ImGui::SmallButton("Delete")) {
            removeDataFiles(d.folder);
            d.usedBytes = dataFilesBytes(d.folder);
        }
        ImGui::PopID();
    }
}

void OutOfCoreRenderer::drawGui()
{
    ImGui::TextWrapped("Only spheres are drawn. Bonds are not part of the octree: the cylinder and cap "
                       "toggles have no effect and their counters stay at 0. Trajectory playback is not supported.");
    ImGui::Separator();
    if (m_graphFailed)
        ImGui::TextUnformatted("The graph could not be built: using the stream path.");
    else if (m_graphs.valid())
        ImGui::Text("Graphs built in %.1f ms (%s)", m_graphs.buildMs(), methodName(m_config.occlusionMethod));
    ImGui::Text("Blocks: %d, pool slots: %d%s", m_totalBlocks, m_poolSlots, m_streaming.packed() ? " (compact)" : "");
    drawDiskGui();
    if (m_ready) {
        const StreamingStats& ss = m_streaming.stats();
        ImGui::Text("Uploaded %llu, evicted %llu, dropped %llu",
                    static_cast<unsigned long long>(ss.blocksUploaded),
                    static_cast<unsigned long long>(ss.blocksEvicted),
                    static_cast<unsigned long long>(ss.blocksDropped));
    }
}

} // namespace ooc
