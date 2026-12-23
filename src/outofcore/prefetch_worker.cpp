/**
 * @file prefetch_worker.cpp
 * @brief The prefetch thread.
 */

#include "outofcore/prefetch_worker.h"

#include <algorithm>
#include <utility>

namespace ooc {

namespace {

/** Leaves in @p ids the @p keep most urgent ones, in order. */
void rank(std::vector<uint32_t>& ids, const std::vector<OocBlockMetadata>& blocks, const glm::vec3& eye, std::size_t keep)
{
    std::vector<std::pair<float, uint32_t>> ranked;
    ranked.reserve(ids.size());
    for (uint32_t id : ids) ranked.emplace_back(blockPriorityKey(blocks[id], eye), id);
    if (ranked.size() > keep) {
        std::nth_element(ranked.begin(), ranked.begin() + static_cast<std::ptrdiff_t>(keep), ranked.end());
        ranked.resize(keep);
    }
    std::sort(ranked.begin(), ranked.end());
    ids.resize(ranked.size());
    for (std::size_t i = 0; i < ranked.size(); i++) ids[i] = ranked[i].second;
}

} // namespace

float blockPriorityKey(const OocBlockMetadata& block, const glm::vec3& eye)
{
    const glm::vec3 toBox = glm::max(glm::max(block.aabbMin - eye, eye - block.aabbMax), glm::vec3(0.0f));
    const glm::vec3 size = block.aabbMax - block.aabbMin;
    return glm::dot(toBox, toBox) / std::max(glm::dot(size, size), 1e-12f);
}

void PrefetchWorker::start(const std::vector<OocOctreeNode>& nodes, const std::vector<uint32_t>& blockIndexBuffer,
                           const std::vector<OocBlockMetadata>& blocks)
{
    stop();
    m_nodes = &nodes;
    m_blockIndex = &blockIndexBuffer;
    m_blocks = &blocks;
    m_state = State::Idle;
    m_stop = false;
    m_thread = std::thread(&PrefetchWorker::run, this);
}

void PrefetchWorker::stop()
{
    if (!m_thread.joinable()) return;
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_stop = true;
    }
    m_wake.notify_one();
    m_thread.join();
}

bool PrefetchWorker::request(const Request& request)
{
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (!m_thread.joinable() || m_state != State::Idle) return false;
        m_request = request;
        m_state = State::Asked;
    }
    m_wake.notify_one();
    return true;
}

bool PrefetchWorker::take(Result& result)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    if (m_state != State::Ready) return false;
    std::swap(result, m_result);
    m_state = State::Idle;
    return true;
}

void PrefetchWorker::run()
{
    std::unique_lock<std::mutex> lock(m_mutex);
    for (;;) {
        m_wake.wait(lock, [this] { return m_stop || m_state == State::Asked; });
        if (m_stop) return;
        m_state = State::Working;
        lock.unlock();

        const Request& r = m_request;
        m_result.ahead.clear();
        m_result.side.clear();
        blocksInView(*m_nodes, *m_blockIndex, r.projection * viewMatrix(r.ahead), r.lodAreaThreshold, m_result.ahead);
        rank(m_result.ahead, *m_blocks, r.ahead.position, m_result.ahead.size());
        if (r.withSide) {
            blocksInView(*m_nodes, *m_blockIndex, r.projection * viewMatrix(r.side), r.lodAreaThreshold, m_result.side);
            rank(m_result.side, *m_blocks, r.side.position, r.sideBlocks);
        }

        lock.lock();
        m_state = State::Ready;
    }
}

} // namespace ooc
