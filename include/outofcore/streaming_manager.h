/**
 * @file streaming_manager.h
 * @brief Asynchronous LRU block pool: disk I/O thread, pinned staging ring,
 *        dedicated copy stream. Inspired by the brick cache of GigaVoxels
 *        (Crassin et al. 2009).
 *
 * The render thread never waits for the disk. A block that is not in the pool
 * is simply absent from the slot map (and is not drawn) until it arrives.
 *
 * Per frame, in this order:
 *   1. beginUploads()    copy the blocks read since the last frame to the pool,
 *                        on the copy stream.
 *   2. publishUploads()  the render stream waits for that copy, then applies the
 *                        slot map changes.
 *   3. endFrame()        once the render stream is idle: refresh the LRU and
 *                        hand the new requests to the I/O thread.
 *
 * Slot safety: a slot is only reassigned if its block was not in the visible
 * list of the last completed frame. No kernel of that frame is still running,
 * and every later kernel runs after publishUploads(), so none reads a slot while
 * it is being overwritten. This makes a single pool enough (no double buffer).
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

namespace ooc {

/** Totals since initialize(). */
struct StreamingStats {
    uint64_t blocksUploaded = 0;
    uint64_t blocksEvicted  = 0;
    uint64_t blocksDropped  = 0;  ///< Arrived when every slot was in use.
};

class StreamingManager {
public:
    StreamingManager() = default;
    ~StreamingManager();

    /**
     * Allocate the pool and staging buffers and start the I/O thread.
     *
     * @param numSlots             Number of block slots in the pool.
     * @param totalBlocks          Total number of blocks in the dataset.
     * @param blockFilePath        Path to the binary block file on disk.
     * @param blockMeta            Per-block metadata from preprocessing.
     * @param atomsPerBlock        Capacity of one slot.
     * @param maxRequestsPerFrame  Upper bound of blocks uploaded per frame.
     */
    void initialize(int numSlots,
                    int totalBlocks,
                    const std::string& blockFilePath,
                    const std::vector<OocBlockMetadata>& blockMeta,
                    int atomsPerBlock,
                    int maxRequestsPerFrame);

    void destroy();

    /** Start copying the blocks the I/O thread has finished. Never blocks on disk. */
    void beginUploads();

    /** Make the blocks of beginUploads() visible to later work of renderStream. */
    void publishUploads(cudaStream_t renderStream);

    /**
     * Close the frame. The caller must have synchronized the render stream.
     *
     * @param usedBlockIds  Blocks of this frame's visible list, front to back.
     * @param requestIds    Blocks of that list that were not resident.
     */
    void endFrame(const uint32_t* usedBlockIds, uint32_t usedCount,
                  const uint32_t* requestIds, uint32_t requestCount);

    glm::vec4* getAtomPool() const { return m_d_atomPool; }
    int32_t*   getSlotMap()  const { return m_d_slotMap; }

    int getNumSlots() const { return m_numSlots; }
    const StreamingStats& stats() const { return m_stats; }

    /** Device (VRAM) bytes allocated here (excludes pinned host memory). */
    size_t deviceMemoryBytes() const;

private:
    void moveToMostRecent(int slot);

    AsyncBlockLoader              m_loader;
    std::vector<OocBlockMetadata> m_blockMeta;
    int m_numSlots            = 0;
    int m_totalBlocks         = 0;
    int m_atomsPerBlock       = OOC_DEFAULT_ATOMS_PER_BLOCK;
    int m_maxRequestsPerFrame = OOC_DEFAULT_MAX_REQUESTS_PER_FRAME;

    // Device
    glm::vec4*    m_d_atomPool    = nullptr;
    int32_t*      m_d_slotMap     = nullptr;  ///< block id -> slot, -1 if absent
    glm::vec4*    m_d_staging     = nullptr;
    unsigned int* m_d_slotOffsets = nullptr;
    int32_t*      m_d_slotIds     = nullptr;
    unsigned int* m_d_atomCounts  = nullptr;
    uint32_t*     m_d_mapBlockIds = nullptr;
    int32_t*      m_d_mapSlots    = nullptr;

    // Pinned host
    glm::vec4*    m_h_ring        = nullptr;  ///< Filled by the I/O thread
    uint32_t      m_ringChunks    = 0;
    unsigned int* m_h_slotOffsets = nullptr;
    int32_t*      m_h_slotIds     = nullptr;
    unsigned int* m_h_atomCounts  = nullptr;
    uint32_t*     m_h_mapBlockIds = nullptr;
    int32_t*      m_h_mapSlots    = nullptr;

    cudaStream_t m_copyStream = nullptr;
    cudaEvent_t  m_uploadDone = nullptr;

    // Batch of the current frame
    std::vector<LoadedBlock> m_batch;
    unsigned int             m_numMapUpdates = 0;

    // LRU: doubly linked list of slots, least recently used first. Index
    // m_numSlots is the list sentinel.
    std::vector<int>      m_lruPrev;
    std::vector<int>      m_lruNext;
    std::vector<uint64_t> m_lastUsed;     ///< Per slot, frame stamp
    std::vector<uint32_t> m_slotBlock;    ///< Per slot, UINT32_MAX if free
    std::vector<int32_t>  m_blockSlot;    ///< CPU mirror of the slot map
    uint64_t              m_frame = 1;

    std::vector<uint32_t> m_wanted;
    StreamingStats        m_stats;
};

} // namespace ooc

#endif // OOC_STREAMING_MANAGER_H
