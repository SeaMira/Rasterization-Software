/**
 * @file async_block_loader.h
 * @brief Dedicated disk I/O threads that load blocks into a staging ring.
 *
 * The render thread only posts requests and collects finished blocks; neither
 * call waits for the disk.
 */

#ifndef OOC_ASYNC_BLOCK_LOADER_H
#define OOC_ASYNC_BLOCK_LOADER_H

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <glm/glm.hpp>

#include "outofcore/block_file_io.h"
#include "outofcore/outofcore_types.h"

namespace ooc {

struct PackedRing;

/** A block that has been read into chunk `chunk` of the staging ring. */
struct LoadedBlock {
    uint32_t blockId;
    uint32_t atomCount;  ///< 0 if the read failed.
    uint32_t chunk;
};

/**
 * Several producers (the I/O threads) and one consumer (the render thread) over a
 * ring of fixed-size chunks. The threads read at the same time, because a solid state
 * disk serves many small reads together much faster than one after another. Blocks that were asked for and
 * follow each other in the file are read at once (setReadTogether). Chunks are
 * handed out, taken and released in the same FIFO order whatever read ends first, so the blocks of one takeCompleted() call occupy consecutive
 * chunks (modulo the ring size).
 */
class AsyncBlockLoader {
public:
    AsyncBlockLoader() = default;
    ~AsyncBlockLoader();

    AsyncBlockLoader(const AsyncBlockLoader&) = delete;
    AsyncBlockLoader& operator=(const AsyncBlockLoader&) = delete;

    /**
     * Open the block file, once per thread, and start the I/O threads.
     *
     * @param blockFilePath  Binary block file.
     * @param blockMeta      Per-block metadata; must outlive the loader.
     * @param ring           Host buffer of chunkCount * atomsPerChunk vec4s.
     * @param ringIds        Host buffer of chunkCount * atomsPerChunk original atom indices.
     * @param ringColors     Host buffer of chunkCount * atomsPerChunk color table entries.
     * @param chunkCount     Number of chunks in the ring.
     * @param atomsPerChunk  Capacity of one chunk.
     * @param threads        Reads at the same time (at least 1).
     * @param packed         If not null, the blocks are left there in the form of the compact pool, and only their
     *                       indices in @p ringIds: @p ring and @p ringColors are not used. Must outlive the loader.
     */
    bool start(const std::string& blockFilePath,
               const std::vector<OocBlockMetadata>& blockMeta,
               glm::vec4* ring, uint32_t* ringIds, uint8_t* ringColors, uint32_t chunkCount, uint32_t atomsPerChunk,
               int threads, const PackedRing* packed = nullptr);

    /** Stop and join the I/O threads. Safe to call twice. */
    void stop();

    /**
     * Replace the not-yet-started requests with `blockIds` (in priority order).
     * Blocks already being read, or read but not released, are skipped.
     */
    void request(const uint32_t* blockIds, std::size_t count);

    /** Up to how many blocks a read may bring, 1 to kMostTogether. */
    void setReadTogether(int blocks);
    int readTogether() const { return m_together; }
    static constexpr int kMostTogether = 32;

    /** Move up to `maxCount` finished blocks into `out`, oldest first, up to the first one still being read. */
    void takeCompleted(std::vector<LoadedBlock>& out, std::size_t maxCount);

    /** Give the chunks of previously taken blocks back to the I/O threads. */
    void release(const std::vector<LoadedBlock>& blocks);

private:
    struct Reading {
        LoadedBlock block;
        bool        done = false;
    };
    void run(BlockFileReader& reader);

    std::vector<std::unique_ptr<BlockFileReader>> m_readers;  ///< One per thread
    const std::vector<OocBlockMetadata>* m_blockMeta = nullptr;
    glm::vec4*                           m_ring = nullptr;
    uint32_t*                            m_ringIds = nullptr;
    uint8_t*                             m_ringColors = nullptr;
    const PackedRing*                    m_packed = nullptr;
    uint32_t                             m_chunkCount = 0;
    uint32_t                             m_atomsPerChunk = 0;

    std::vector<std::thread> m_threads;
    std::mutex              m_mutex;
    std::condition_variable m_wake;

    // All members below are guarded by m_mutex.
    std::deque<uint32_t>    m_queue;
    std::deque<Reading>     m_reading;  ///< Started and not taken yet, in the order of the ring
    uint64_t                m_taken = 0;  ///< Blocks ever moved out of m_reading
    std::vector<uint8_t>    m_pending;  ///< Per block: being read or not yet released.
    std::vector<uint8_t>    m_queued;   ///< Per block: in m_queue and not taken from it yet
    uint64_t                m_filled = 0;    ///< Chunks ever handed to the I/O threads.
    uint64_t                m_released = 0;  ///< Chunks ever returned.
    bool                    m_stop = false;

    std::atomic<int>        m_together{OOC_DEFAULT_READ_TOGETHER};
};

} // namespace ooc

#endif // OOC_ASYNC_BLOCK_LOADER_H
