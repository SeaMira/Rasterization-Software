/**
 * @file async_block_loader.cpp
 * @brief Disk I/O thread of the out-of-core streaming pipeline.
 */

#include "outofcore/async_block_loader.h"

#include <iostream>

namespace ooc {

AsyncBlockLoader::~AsyncBlockLoader()
{
    stop();
}

bool AsyncBlockLoader::start(const std::string& blockFilePath,
                             const std::vector<OocBlockMetadata>& blockMeta,
                             glm::vec4* ring, uint32_t* ringIds, uint8_t* ringColors,
                             uint32_t chunkCount, uint32_t atomsPerChunk)
{
    stop();
    if (!m_reader.open(blockFilePath))
        return false;

    m_blockMeta     = &blockMeta;
    m_ring          = ring;
    m_ringIds       = ringIds;
    m_ringColors    = ringColors;
    m_chunkCount    = chunkCount;
    m_atomsPerChunk = atomsPerChunk;

    m_queue.clear();
    m_completed.clear();
    m_pending.assign(blockMeta.size(), 0);
    m_filled   = 0;
    m_released = 0;
    m_stop     = false;

    m_thread = std::thread(&AsyncBlockLoader::run, this);
    return true;
}

void AsyncBlockLoader::stop()
{
    if (m_thread.joinable()) {
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_stop = true;
        }
        m_wake.notify_all();
        m_thread.join();
    }
    m_reader.close();
}

void AsyncBlockLoader::request(const uint32_t* blockIds, std::size_t count)
{
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_queue.clear();
        for (std::size_t i = 0; i < count; i++) {
            const uint32_t id = blockIds[i];
            if (id < m_pending.size() && !m_pending[id])
                m_queue.push_back(id);
        }
    }
    m_wake.notify_one();
}

void AsyncBlockLoader::takeCompleted(std::vector<LoadedBlock>& out, std::size_t maxCount)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    out.clear();
    while (!m_completed.empty() && out.size() < maxCount) {
        out.push_back(m_completed.front());
        m_completed.pop_front();
    }
}

void AsyncBlockLoader::release(const std::vector<LoadedBlock>& blocks)
{
    if (blocks.empty()) return;
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        for (const LoadedBlock& b : blocks)
            m_pending[b.blockId] = 0;
        m_released += blocks.size();
    }
    m_wake.notify_one();
}

void AsyncBlockLoader::run()
{
    std::unique_lock<std::mutex> lock(m_mutex);
    for (;;) {
        m_wake.wait(lock, [this] {
            return m_stop || (!m_queue.empty() && m_filled - m_released < m_chunkCount);
        });
        if (m_stop) return;

        const uint32_t id = m_queue.front();
        m_queue.pop_front();
        if (m_pending[id]) continue;
        m_pending[id] = 1;

        const uint32_t chunk = static_cast<uint32_t>(m_filled % m_chunkCount);
        m_filled++;

        lock.unlock();
        const OocBlockMetadata& meta = (*m_blockMeta)[id];
        uint32_t count = 0;
        if (meta.atomCount <= m_atomsPerChunk) {
            const std::size_t first = static_cast<std::size_t>(chunk) * m_atomsPerChunk;
            count = m_reader.readBlockDirect(meta, m_ring + first, m_ringIds + first, m_ringColors + first);
        }
        if (count == 0)
            std::cerr << "[OOC] Failed to read block " << id << std::endl;
        lock.lock();

        m_completed.push_back({ id, count, chunk });
    }
}

} // namespace ooc
