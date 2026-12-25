/**
 * @file outofcore_renderer.h
 * @brief Out-of-core octree streaming pipeline as a render::Renderer.
 *
 * Preprocessing (atom order, block file, hierarchy, LOD) runs in setScene(). Per frame:
 *   1. GPU: octree frustum culling (BFS by levels), LOD proxies for distant nodes.
 *   2. Host sync: the visible block and LOD counts size the following launches.
 *   3. GPU: depth + area, occlusion culling (depth sort first for the probabilistic methods).
 *   4. Copy stream: blocks the I/O thread has read are uploaded to the pool.
 *   5. GPU: sphere raster, straight from the pool, into a 64-bit visibility buffer; with
 *      hiz_two_phase the hidden blocks are tested again and the missed ones drawn;
 *      resolve into the color texture (and view depth / entity id when asked).
 *   6. CPU, a frame or two later and without waiting: the block list of the frame
 *      refreshes the LRU and tells which blocks have to be read.
 *
 * The only host synchronization per frame is the one of step 2, and the CUDA graph option
 * (ooc_graph.h, on by default, --cuda-graph 0) removes it: steps 1-3 and 5 run as two graph launches with
 * the stream waiting for the copy stream in between. The interop textures
 * are mapped on the stream around the resolve and unmapped on it, so GL work that
 * follows waits on the GPU, not on the host. Occlusion method: none, probabilistic,
 * probabilistic_overlap, hiz, hiz_probabilistic, hiz_two_phase (scene_config.json).
 *
 * Only spheres are drawn. Bonds are not part of the octree, so cylinders and caps are
 * ignored and their statistics are 0.
 */

#ifndef OUTOFCORE_RENDERER_H
#define OUTOFCORE_RENDERER_H

#include <array>
#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "ooc_cuda.h"
#include "ooc_frame_passes.h"
#include "ooc_gpu_resources.h"
#include "ooc_graph.h"
#include "ooc_stats_log.h"
#include "ooc_targets.h"
#include "outofcore/data_disk.h"
#include "outofcore/outofcore_types.h"
#include "outofcore/prefetch.h"
#include "outofcore/prefetch_worker.h"
#include "outofcore/streaming_manager.h"
#include "render/renderer.h"
#include "utils/scene_config_loader.h"
#include "vis/gl/cu/depth_downsample_cu.h"

namespace ooc
{

class OutOfCoreRenderer final : public render::Renderer
{
public:
    /** @param useGraph Start with the CUDA graph option on (--cuda-graph, RS_CUDA_GRAPH). */
    explicit OutOfCoreRenderer(const SceneSettings& settings, bool useGraph = false);
    ~OutOfCoreRenderer() override;

    /**
     * Replaces the scene: runs the whole preprocessing again, which blocks until done. The scene
     * must outlive the renderer (or the next setScene): the "Hierarchy" combo of the GUI reruns it.
     */
    void setScene(const scene::SceneData& scene) override;
    /** The octree is built from the positions, so a moving scene would need a rebuild every frame. */
    bool updateSpheres(const std::vector<glm::vec4>&) override { return false; }
    void resize(int width, int height) override;
    void render(Camera& camera, const render::FrameOptions& options) override;

    render::RenderTargets targets() const override { return m_targets.targets(); }
    render::RenderStats stats() const override { return m_stats; }
    void drawGui() override;
    std::vector<render::Param> params() override;
    /** Also "disk=<name>", which is remembered and so is not one of params(). */
    bool toggleOption(const std::string& name) override;

private:
    /** Frames in flight: the GPU can be this many frames behind before render() waits for it. */
    static constexpr int kFramesInFlight = 3;

    /** What a frame leaves behind for the host. Filled by the GPU, read once its event is done. */
    struct FrameRecord
    {
        CudaEvent done;
        PinnedBuffer<unsigned int> counters;     ///< filtered, missing, active atoms, drawn atoms,
                                                 ///< and for a graph frame visible blocks, LOD atoms;
                                                 ///< the last one, nodes drawn with proxies
        PinnedBuffer<unsigned int> filteredIds;  ///< Blocks the frame wanted to draw
        unsigned int listCopied = 0;             ///< Entries of filteredIds that were copied
        glm::vec3 eye{0.0f};                     ///< Camera position, for the streaming priorities
        Targets::Surfaces surfaces;              ///< Destroyed once the frame is done
        unsigned int numVisible = 0;
        unsigned int lodCount = 0;
        bool streamed = false;                   ///< Counters and lists above were read back
        bool graph = false;                      ///< numVisible and lodCount are only known once it is done
        bool culledProxies = false;              ///< The count of drawn nodes was read back
        bool cameraStatic = false;
        bool culledInView = false;               ///< Its list was culled against the depth of this same view
        unsigned int viewId = 0;
        uint64_t frameId = 0;
        double frameMs = 0.0;
    };

    /** The GPU is idle and no frame is in flight. */
    void waitIdle();
    void discardFrames();
    /** Reads the finished frames (the oldest one is waited for if @p waitForOldest). */
    void consumeFinishedFrames(bool waitForOldest);
    void retire(FrameRecord& record);
    void allocateFrameRecords();
    /** Gives the lists of blocks more room when a finished frame saw more than fit. */
    void growLists();
    /** The camera moved (or the history is gone): the block list has to settle again. */
    void startView()
    {
        ++m_viewId;
        m_listSettled = false;
        m_hasViewCount = false;
    }
    /** Decides from a finished frame whether the list of a still camera stopped changing. */
    void updateSettled(const FrameRecord& record, unsigned int numFiltered, unsigned int numMissing);
    void resetTemporalState()
    {
        m_hasHistory = false;
        startView();
        m_lastNumVisible = 0;
        m_lastLodCount = 0;
        m_lastLodNodes = 0;
    }
    HizView hizView() const;
    DrawSource drawSource() const;
    /** The far nodes pass the HiZ: it is on, the method has two phases and the scene has enough of them. */
    bool cullsProxies() const;
    static bool needsHiz(OocOcclusionMethod method)
    {
        return method == OocOcclusionMethod::HIZ || method == OocOcclusionMethod::HIZ_PROBABILISTIC ||
               method == OocOcclusionMethod::HIZ_TWO_PHASE;
    }
    /** Changes the occlusion method between two frames. */
    void setOcclusionMethod(OocOcclusionMethod method);
    /** Near spheres by screen tiles, or each by one thread like the others. */
    void setNearTiles(bool on);
    void setDepthFirst(bool on);
    void setProxyOcclusion(bool on);
    void setStandIns(bool on);
    /** Ellipsoids or spheres for the groups of atoms; the scene is loaded again. */
    void setProxies(bool ellipsoids, int perBlock);
    void setLodArea(float area);
    /** Moves the block file to the disk @p name (empty: automatic) and prepares the scene again there. */
    void chooseDataDisk(const std::string& name);
    void drawDiskGui();
    /** Tells the streaming which blocks the moving camera will need soon. */
    void updatePrefetch(Camera& camera);
    /** Loads blocks until the pool is full or holds the whole scene (outofcore.preload). Blocks. */
    void preloadPool();
    /** True when this frame runs as graphs; builds them when needed. */
    bool graphWanted(bool drawSpheres);

    SceneSettings m_settings;
    OocConfig     m_config;
    bool          m_verbose = false;
    bool          m_useHiz = false;

    bool          m_useGraph = false;
    bool          m_graphFailed = false;
    bool          m_lastFrameGraph = false;
    FrameGraphs   m_graphs;

    CudaStream m_stream;
    PinnedBuffer<unsigned int> m_one;        ///< The constant 1, for async host-to-device copies
    PinnedBuffer<unsigned int> m_syncCounts; ///< Visible blocks, LOD atoms and their nodes, read after the sync

    // Scene
    bool m_ready = false;
    uint64_t m_atomCount = 0;
    int  m_totalBlocks = 0;
    unsigned int m_mostVisible = 0;          ///< Visible blocks of the frame that saw most
    const scene::SceneData* m_scene = nullptr; ///< Last scene given to setScene(); the viewer keeps it alive
    bool m_rebuildScene = false;             ///< Set by the GUI when the hierarchy changes
    int  m_poolSlots = 0;
    GpuResources     m_gpu;
    StreamingManager m_streaming;
    DeviceBuffer<unsigned int> m_palette;    ///< The 256 colors the blocks refer to; empty without scene colors
    StatsBatchWriter m_statsLog;

    // Prefetch: host copy of the hierarchy and the last camera
    bool m_prefetchOn = true;
    bool m_nearTiles = true;
    bool m_exactBox = true;      ///< Test only the pixels whose center can be inside the sphere
    bool m_proxyOcclusion = true;  ///< Far nodes pass the two-phase HiZ like the blocks
    bool m_depthFirst = true;    ///< Read the depth of a pixel before its ray is made
    std::vector<DataDisk> m_disks;
    std::string m_dataDir;       ///< Folder of the block file
    int m_dataDisk = -1;         ///< Its disk in m_disks, -1 when the configuration names a folder
    bool m_diskChanged = false;  ///< m_rebuildScene is because of a new disk
    std::string m_chosenDisk;    ///< By hand; empty: automatic
    std::string m_previousDisk;  ///< To go back to when the new one fails
    std::string m_diskMessage;
    bool m_aroundOn = true;      ///< Load what is just outside the view when there is nothing more urgent
    int m_nextSide = 0;
    bool m_standIns = true;  ///< Draw the proxies of a block until the block arrives
    bool m_packedPool = false;    ///< Wanted; m_streaming.packed() says if the scene allows it
    bool m_ellipsoids = true;     ///< The proxies are ellipsoids and not spheres
    int m_ellipsoidsPerBlock = 8;
    float m_lodArea = OOC_DEFAULT_LOD_AREA_THRESHOLD;  ///< Part of the screen under which a node is drawn with its proxies
    std::vector<OocOctreeNode> m_nodes;
    std::vector<uint32_t> m_blockIndex;
    std::vector<OocBlockMetadata> m_blocks;
    PrefetchWorker::Result m_prefetchLists;
    PrefetchWorker m_prefetch;  ///< After the arrays it reads, so that it stops before they go
    CameraPose m_lastPose;
    bool m_hasLastPose = false;

    // Screen
    int m_width = 0;
    int m_height = 0;
    Targets m_targets;
    DeviceBuffer<unsigned long long> m_visibility;
    std::unique_ptr<DepthDownsampleCUDA> m_hiz;
    int m_hizWidth = 0;
    int m_hizHeight = 0;

    // Frames
    std::array<FrameRecord, kFramesInFlight> m_frames;
    int m_frameFirst = 0;
    int m_frameCount = 0;
    uint64_t m_frameId = 0;
    std::chrono::steady_clock::time_point m_lastStart;
    bool m_hasLastStart = false;

    // Temporal coherence: with a still camera the culling result of the last frame is reused.
    bool m_hasHistory = false;
    bool m_listSettled = false;         ///< The list of this view is final and can be drawn again as it is
    unsigned int m_viewId = 0;          ///< Changes whenever the camera moves
    bool m_hasViewCount = false;        ///< m_viewCount holds the list size of a frame with nothing missing
    unsigned int m_viewCount = 0;
    unsigned int m_viewLodNodes = 0;    ///< The same for the nodes drawn with proxies
    glm::mat4 m_prevViewProj{1.0f};
    float m_prevThreshold = 0.0f;
    unsigned int m_lastNumVisible = 0;  ///< Upper bound of the length of the last list
    unsigned int m_lastFiltered = 0;    ///< Length of the newest list that reached the host
    unsigned int m_lastLodCount = 0;
    unsigned int m_lastLodNodes = 0;

    float m_visibilityThreshold = OOC_DEFAULT_VISIBILITY_THRESHOLD;
    render::RenderStats m_stats;
};

} // namespace ooc

#endif // OUTOFCORE_RENDERER_H
