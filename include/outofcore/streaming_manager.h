/**
 * @file streaming_manager.h
 * @brief Asynchronous LRU block pool: disk I/O thread, pinned staging ring,
 *        dedicated copy stream. Inspired by the brick cache of GigaVoxels
 *        (Crassin et al. 2009).
 *
 * The render thread never waits for the disk or for the GPU. A block that is not
 * in the pool is simply absent from the slot map (and is not drawn) until it
 * arrives.
 *
 * Per frame, in this order:
 *   1. beginUploads()    copy the blocks read since the last frame to the pool,
 *                        on the copy stream.
 *   2. publishUploads()  the render stream waits for that copy, then applies the
 *                        slot map changes.
 *   3. markFrameEnd()    after the last kernel of the frame that reads the pool (the
 *                        resolve): records the event the next scatter waits for.
 *   4. endFrame()        whenever the frame's block list has arrived (it may lag
 *                        by a frame or two): refresh the LRU and ask the I/O
 *                        thread for the listed blocks that are not resident.
 *
 * Slot safety. The scatter that overwrites a slot waits, on the GPU, for the end
 * of the previous frame (markFrameEnd), so no kernel of an earlier frame can still
 * be reading the pool or the slot map. Kernels of the
 * next frame run after publishUploads(), so they only see consistent slots. The
 * CPU never has to wait for any of it. endFrame() only steers which slot is
 * evicted: a slot whose block was in the visible list of the newest consumed
 * frame is kept, and when every slot is kept the newly read block is dropped.
 *
 * Priorities (setPriorities, on by default). The blocks that cover most of the screen are read
 * first, and when the list is longer than the pool only the first numSlots of them are kept and
 * asked for. Without them the order is the one in which the GPU threads wrote the list.
 *
 * Compact pool (initialize, packed). An atom takes 8 bytes of GPU memory instead of 21, so the same memory holds 2.6
 * times the blocks: position, radius and color go in one word (ooc_packed_atom.cuh). The original indices, which only
 * picking and outlines read, stay in the memory of the host, where the GPU reads the few it needs.
 *
 * The host staging memory of an upload (pinned) is only reused once the GPU work
 * that reads it has finished (an event per upload set, polled, never waited for).
 * With every set busy no upload is started that frame.
 */

#ifndef OOC_STREAMING_MANAGER_H
#define OOC_STREAMING_MANAGER_H

#include <string>
#include <vector>
#include <cstdint>
#include <cuda_runtime.h>
#include <glm/glm.hpp>

#include "outofcore/outofcore_types.h"
#include "outofcore/async_block_loader.h"
#include "outofcore/ooc_raster_constants.h"
#include "outofcore/pool_codec.h"

namespace ooc {

/** Totals since initialize(). */
struct StreamingStats {
    uint64_t blocksUploaded = 0;
    uint64_t blocksEvicted  = 0;
    uint64_t blocksDropped  = 0;  ///< Arrived when every slot was in use.
    uint64_t blocksPrefetched = 0; ///< Of the uploaded ones, those asked for by the prefetch.
};

class StreamingManager {
public:
    StreamingManager() = default;
    ~StreamingManager();

    StreamingManager(const StreamingManager&) = delete;
    StreamingManager& operator=(const StreamingManager&) = delete;

    /**
     * Allocate the pool and staging buffers and start the I/O thread.
     *
     * @param numSlots             Number of block slots in the pool.
     * @param totalBlocks          Total number of blocks in the dataset.
     * @param blockFilePath        Path to the binary block file on disk.
     * @param blockMeta            Per-block metadata from preprocessing.
     * @param atomsPerBlock        Capacity of one slot.
     * @param maxRequestsPerFrame  Upper bound of blocks uploaded per frame.
     * @param ioThreads            Blocks read from the disk at the same time.
     * @param packed               Compact pool; canPackPool() must be true.
     */
    void initialize(int numSlots,
                    int totalBlocks,
                    const std::string& blockFilePath,
                    const std::vector<OocBlockMetadata>& blockMeta,
                    int atomsPerBlock,
                    int maxRequestsPerFrame,
                    int ioThreads,
                    bool packed);

    /** Stops the I/O thread and frees everything. The render stream must be idle. */
    void destroy();

    /** Start copying the blocks the I/O thread has finished. Never blocks. */
    void beginUploads();

    /** Make the blocks of beginUploads() visible to later work of renderStream. */
    void publishUploads(cudaStream_t renderStream);

    /** Call after the last kernel of a frame that used the pool or the slot map. */
    void markFrameEnd(cudaStream_t renderStream);

    /**
     * Close a frame whose results are on the host. May be called late; frames
     * must be closed in order.
     *
     * @param blockIds  Blocks the frame wanted to draw, without repetitions.
     * @param eye       Camera position, for the priorities.
     */
    void endFrame(const uint32_t* blockIds, uint32_t count, const glm::vec3& eye);

    /**
     * Blocks worth loading before they are seen, for the next endFrame() calls until replaced. They only
     * use what the missing blocks leave free of the queue, and only take slots that are empty or have not
     * been used for a while.
     *
     * @param ahead  Where the camera is going, the most urgent ones first.
     * @param side   Around the camera, asked for after those. The ones already in the pool are kept there.
     */
    void setPrefetch(const std::vector<uint32_t>& ahead, const std::vector<uint32_t>& side);

    void setPriorities(bool on) { m_priorities = on; }
    bool priorities() const { return m_priorities; }

    /** Neighbouring blocks that one read of the disk may bring; 1: each on its own. */
    void setReadTogether(int blocks) { m_loader.setReadTogether(blocks); }
    int readTogether() const { return m_loader.readTogether(); }

    /** How the kernels find the atom i of a slot. */
    OocPool    getPool() const;
    bool       packed() const { return m_packed; }
    int32_t*   getSlotMap()  const { return m_d_slotMap; }

    int getNumSlots() const { return m_numSlots; }
    const StreamingStats& stats() const { return m_stats; }

    /** Device (VRAM) bytes allocated here (excludes pinned host memory). */
    size_t deviceMemoryBytes() const;

private:
    /** Host side of one upload; stays busy until the GPU has consumed it. */
    struct UploadSet {
        std::vector<LoadedBlock> batch;
        unsigned int* h_slotOffsets = nullptr;
        int32_t*      h_slotIds     = nullptr;
        unsigned int* h_atomCounts  = nullptr;
        uint32_t*     h_mapBlockIds = nullptr;
        int32_t*      h_mapSlots    = nullptr;
        unsigned int  numUploads    = 0;
        unsigned int  numMapUpdates = 0;
        cudaEvent_t   copyDone      = nullptr;  ///< Recorded on the copy stream.
        cudaEvent_t   published     = nullptr;  ///< Recorded on the render stream.
        bool          busy          = false;
    };

    void moveToMostRecent(int slot);
    void releaseFinishedSets();
    void freeEverything();
    void allocatePool();
    /** Copies chunks of the ring, @p count from @p first on, to the start of a device buffer; at most two copies. */
    template <class T>
    void copyFromRing(T* device, const T* ring, std::size_t perChunk, std::size_t first, std::size_t count);

    AsyncBlockLoader              m_loader;
    std::vector<OocBlockMetadata> m_blockMeta;
    int m_numSlots            = 0;
    int m_totalBlocks         = 0;
    int m_atomsPerBlock       = OOC_DEFAULT_ATOMS_PER_BLOCK;
    int m_maxRequestsPerFrame = OOC_DEFAULT_MAX_REQUESTS_PER_FRAME;

    // Device
    glm::vec4*    m_d_atomPool    = nullptr;
    uint32_t*     m_d_idPool      = nullptr;
    uint8_t*      m_d_colorPool   = nullptr;
    // The compact pool has these in place of the atom and color pools
    bool                m_packed = false;
    unsigned long long* m_d_words = nullptr;
    OocPackedBlock*     m_d_packedBlocks = nullptr;  ///< One per slot
    OocAtomKind*        m_d_kinds = nullptr;
    unsigned long long* m_d_stagingWords = nullptr;
    OocPackedBlock*     m_d_stagingBlocks = nullptr;
    unsigned long long* m_h_ringWords = nullptr;
    OocPackedBlock*     m_h_ringBlocks = nullptr;
    OocAtomKind*        m_h_kinds = nullptr;
    uint32_t*           m_h_idPool = nullptr;        ///< Pinned; m_d_idPool is this one when it is not null
    AtomKinds           m_kinds;
    PackedRing          m_packedRing;
    uint32_t            m_kindsSent = 0;             ///< Entries of the table that are on the GPU

    int32_t*      m_d_slotMap     = nullptr;  ///< block id -> slot, -1 if absent
    glm::vec4*    m_d_staging     = nullptr;
    uint32_t*     m_d_stagingIds  = nullptr;
    uint8_t*      m_d_stagingColors = nullptr;
    unsigned int* m_d_slotOffsets = nullptr;
    int32_t*      m_d_slotIds     = nullptr;
    unsigned int* m_d_atomCounts  = nullptr;
    uint32_t*     m_d_mapBlockIds = nullptr;
    int32_t*      m_d_mapSlots    = nullptr;

    // Pinned host
    glm::vec4*    m_h_ring        = nullptr;  ///< Filled by the I/O thread
    uint32_t*     m_h_ringIds     = nullptr;
    uint8_t*      m_h_ringColors  = nullptr;
    uint32_t      m_ringChunks    = 0;

    static constexpr int kUploadSets = 2;
    UploadSet     m_sets[kUploadSets];
    UploadSet*    m_current = nullptr;        ///< Set of the beginUploads() in progress

    cudaStream_t m_copyStream = nullptr;
    cudaEvent_t  m_frameEnd   = nullptr;
    bool         m_frameEndRecorded = false;

    // LRU: doubly linked list of slots, least recently used first. Index
    // m_numSlots is the list sentinel.
    std::vector<int>      m_lruPrev;
    std::vector<int>      m_lruNext;
    std::vector<uint64_t> m_lastUsed;     ///< Per slot, frame stamp
    std::vector<uint32_t> m_slotBlock;    ///< Per slot, UINT32_MAX if free
    std::vector<int32_t>  m_blockSlot;    ///< CPU mirror of the slot map
    uint64_t              m_frame = 1;

    /** Grows with the distance in block sizes: the lowest value covers most of the screen. */

    struct Ranked { float key; uint32_t blockId; };
    bool                  m_priorities = true;
    std::vector<Ranked>   m_ranked;       ///< Scratch of endFrame()
    std::vector<uint32_t> m_wanted;
    std::vector<uint32_t> m_prefetch;     ///< Not resident when set, nearest first
    std::vector<uint8_t>  m_speculative;  ///< Per block: last asked for by the prefetch, not by a frame
    StreamingStats        m_stats;
};

} // namespace ooc

#endif // OOC_STREAMING_MANAGER_H
