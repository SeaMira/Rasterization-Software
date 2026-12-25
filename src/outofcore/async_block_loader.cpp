/**
 * @file async_block_loader.cpp
 * @brief Disk I/O threads of the out-of-core streaming pipeline.
 */

#include "outofcore/async_block_loader.h"
#include "outofcore/pool_codec.h"

#include <algorithm>
#include <functional>
#include <iostream>

namespace ooc {

AsyncBlockLoader::~AsyncBlockLoader()
{
    stop();
}

bool AsyncBlockLoader::start(const std::string& blockFilePath,
                             const std::vector<OocBlockMetadata>& blockMeta,
                             glm::vec4* ring, uint32_t* ringIds, uint8_t* ringColors,
                             uint32_t chunkCount, uint32_t atomsPerChunk, int threads,
                             const PackedRing* packed)
{
    stop();
    for (int t = 0; t < std::max(1, threads); t++) {
        m_readers.push_back(std::make_unique<BlockFileReader>());
        if (!m_readers.back()->open(blockFilePath)) {
            m_readers.clear();
            return false;
        }
    }

    m_blockMeta     = &blockMeta;
    m_ring          = ring;
    m_ringIds       = ringIds;
    m_ringColors    = ringColors;
    m_packed        = packed;
    m_chunkCount    = chunkCount;
    m_atomsPerChunk = atomsPerChunk;

    m_queue.clear();
    m_reading.clear();
    m_pending.assign(blockMeta.size(), 0);
    m_queued.assign(blockMeta.size(), 0);
    m_filled   = 0;
    m_taken    = 0;
    m_released = 0;
    m_stop     = false;

    for (auto& reader : m_readers) m_threads.emplace_back(&AsyncBlockLoader::run, this, std::ref(*reader));
    return true;
}

void AsyncBlockLoader::stop()
{
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_stop = true;
    }
    m_wake.notify_all();
    for (std::thread& t : m_threads) t.join();
    m_threads.clear();
    m_readers.clear();
}

void AsyncBlockLoader::request(const uint32_t* blockIds, std::size_t count)
{
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        for (uint32_t id : m_queue) m_queued[id] = 0;
        m_queue.clear();
        for (std::size_t i = 0; i < count; i++) {
            const uint32_t id = blockIds[i];
            if (id < m_pending.size() && !m_pending[id]) {
                m_queue.push_back(id);
                m_queued[id] = 1;
            }
        }
    }
    m_wake.notify_all();
}

void AsyncBlockLoader::setReadTogether(int blocks)
{
    m_together = std::clamp(blocks, 1, kMostTogether);
}

void AsyncBlockLoader::takeCompleted(std::vector<LoadedBlock>& out, std::size_t maxCount)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    out.clear();
    while (!m_reading.empty() && m_reading.front().done && out.size() < maxCount) {
        out.push_back(m_reading.front().block);
        m_reading.pop_front();
        m_taken++;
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
    m_wake.notify_all();
}

void AsyncBlockLoader::run(BlockFileReader& reader)
{
    std::vector<glm::vec4> atoms(m_packed ? m_atomsPerChunk : 0);  // a block on its way to the compact form
    std::vector<uint8_t> colors(atoms.size());
    std::unique_lock<std::mutex> lock(m_mutex);
    for (;;) {
        m_wake.wait(lock, [this] {
            return m_stop || (!m_queue.empty() && m_filled - m_released < m_chunkCount);
        });
        if (m_stop) return;

        const uint32_t id = m_queue.front();
        m_queue.pop_front();
        if (!m_queued[id]) continue;  // it was read together with another one

        // The other blocks of the queue right before and after it in the file. They stay in the queue, and are
        // skipped there.
        const uint64_t room = std::min<uint64_t>(m_chunkCount - (m_filled - m_released), static_cast<uint64_t>(m_together));
        const auto wanted = [this](uint32_t b) { return m_queued[b] != 0; };
        uint32_t first = id, end = id + 1;
        while (end - first < room && end < m_pending.size() && wanted(end)) end++;
        while (end - first < room && first > 0 && wanted(first - 1)) first--;

        const uint64_t ticket = m_filled;
        for (uint32_t b = first; b < end; b++) {
            m_queued[b] = 0;
            m_pending[b] = 1;
            m_reading.push_back({{b, 0, static_cast<uint32_t>(m_filled++ % m_chunkCount)}});
        }

        lock.unlock();
        const OocBlockMetadata* metas = m_blockMeta->data() + first;
        const uint32_t blocks = end - first;
        uint32_t counts[kMostTogether] = {};
        const bool read = reader.readTogether(metas, blocks);
        for (uint32_t i = 0; i < blocks; i++) {
            if (read && metas[i].atomCount <= m_atomsPerChunk) {
                const std::size_t chunk = static_cast<std::size_t>((ticket + i) % m_chunkCount);
                const std::size_t at = chunk * m_atomsPerChunk;
                if (m_packed) {
                    counts[i] = reader.unpack(metas[i], atoms.data(), m_ringIds + at, colors.data());
                    if (counts[i] > 0)
                        packBlock(atoms.data(), colors.data(), counts[i], *m_packed->kinds, m_packed->blocks[chunk], m_packed->words + at);
                } else {
                    counts[i] = reader.unpack(metas[i], m_ring + at, m_ringIds + at, m_ringColors + at);
                }
            }
            if (counts[i] == 0)
                std::cerr << "[OOC] Failed to read block " << first + i << std::endl;
        }
        lock.lock();

        // Not taken yet: only finished blocks leave the queue.
        for (uint32_t i = 0; i < blocks; i++) {
            Reading& mine = m_reading[static_cast<std::size_t>(ticket + i - m_taken)];
            mine.block.atomCount = counts[i];
            mine.done = true;
        }
    }
}

} // namespace ooc
