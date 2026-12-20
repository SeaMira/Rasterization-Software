/**
 * @file async_block_loader.h
 * @brief Dedicated disk I/O thread that loads blocks into a staging ring.
 *
 * The render thread only posts requests and collects finished blocks; neither
 * call waits for the disk.
 */

#ifndef OOC_ASYNC_BLOCK_LOADER_H
#define OOC_ASYNC_BLOCK_LOADER_H

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <glm/glm.hpp>

#include "outofcore/block_file_io.h"
#include "outofcore/outofcore_types.h"

namespace ooc {

/** A block that has been read into chunk `chunk` of the staging ring. */
struct LoadedBlock {
    uint32_t blockId;
    uint32_t atomCount;  ///< 0 if the read failed.
    uint32_t chunk;
};

/**
 * One producer (the I/O thread) and one consumer (the render thread) over a
 * ring of fixed-size chunks. Chunks are filled, taken and released in the same
 * FIFO order, so the blocks of one takeCompleted() call occupy consecutive
 * chunks (modulo the ring size).
 */
class AsyncBlockLoader {
public:
    AsyncBlockLoader() = default;
    ~AsyncBlockLoader();

    AsyncBlockLoader(const AsyncBlockLoader&) = delete;
    AsyncBlockLoader& operator=(const AsyncBlockLoader&) = delete;

    /**
     * Open the block file and start the I/O thread.
     *
     * @param blockFilePath  Binary block file.
     * @param blockMeta      Per-block metadata; must outlive the loader.
     * @param ring           Host buffer of chunkCount * atomsPerChunk vec4s.
     * @param ringIds        Host buffer of chunkCount * atomsPerChunk original atom indices.
     * @param ringColors     Host buffer of chunkCount * atomsPerChunk color table entries.
     * @param chunkCount     Number of chunks in the ring.
     * @param atomsPerChunk  Capacity of one chunk.
     */
    bool start(const std::string& blockFilePath,
               const std::vector<OocBlockMetadata>& blockMeta,
               glm::vec4* ring, uint32_t* ringIds, uint8_t* ringColors, uint32_t chunkCount, uint32_t atomsPerChunk);

    /** Stop and join the I/O thread. Safe to call twice. */
    void stop();

    /**
     * Replace the not-yet-started requests with `blockIds` (in priority order).
     * Blocks already being read, or read but not released, are skipped.
     */
    void request(const uint32_t* blockIds, std::size_t count);

    /** Move up to `maxCount` finished blocks into `out`, oldest first. */
    void takeCompleted(std::vector<LoadedBlock>& out, std::size_t maxCount);

    /** Give the chunks of previously taken blocks back to the I/O thread. */
    void release(const std::vector<LoadedBlock>& blocks);

private:
    void run();

    BlockFileReader                      m_reader;
    const std::vector<OocBlockMetadata>* m_blockMeta = nullptr;
    glm::vec4*                           m_ring = nullptr;
    uint32_t*                            m_ringIds = nullptr;
    uint8_t*                             m_ringColors = nullptr;
    uint32_t                             m_chunkCount = 0;
    uint32_t                             m_atomsPerChunk = 0;

    std::thread             m_thread;
    std::mutex              m_mutex;
    std::condition_variable m_wake;

    // All members below are guarded by m_mutex.
    std::deque<uint32_t>    m_queue;
    std::deque<LoadedBlock> m_completed;
    std::vector<uint8_t>    m_pending;  ///< Per block: being read or not yet released.
    uint64_t                m_filled = 0;    ///< Chunks ever handed to the I/O thread.
    uint64_t                m_released = 0;  ///< Chunks ever returned.
    bool                    m_stop = false;
};

} // namespace ooc

#endif // OOC_ASYNC_BLOCK_LOADER_H
