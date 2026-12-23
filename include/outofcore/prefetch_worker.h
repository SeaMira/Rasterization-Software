/**
 * @file prefetch_worker.h
 * @brief Works out on a thread of its own which blocks are worth loading before they are seen.
 *
 * Going through the hierarchy of a big scene takes some milliseconds, longer than a frame. The render
 * thread leaves the pose of the camera and picks up the lists some frames later.
 */

#ifndef OOC_PREFETCH_WORKER_H
#define OOC_PREFETCH_WORKER_H

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>
#include <glm/glm.hpp>

#include "outofcore/outofcore_types.h"
#include "outofcore/prefetch.h"

namespace ooc {

/** How soon a block is wanted seen from @p eye: smaller is sooner. Close and big blocks go first. */
float blockPriorityKey(const OocBlockMetadata& block, const glm::vec3& eye);

class PrefetchWorker {
public:
    struct Request {
        glm::mat4   projection{1.0f};
        CameraPose  ahead;             ///< Where the camera is going
        CameraPose  side;              ///< Turned from where it is
        bool        withSide = false;
        std::size_t sideBlocks = 0;    ///< Only this many blocks of the side, the nearest ones
        float       lodAreaThreshold = 0.0f;
    };
    /** Block ids, the most urgent ones first. */
    struct Result {
        std::vector<uint32_t> ahead;
        std::vector<uint32_t> side;
    };

    PrefetchWorker() = default;
    ~PrefetchWorker() { stop(); }
    PrefetchWorker(const PrefetchWorker&) = delete;
    PrefetchWorker& operator=(const PrefetchWorker&) = delete;

    /** The arrays must live, unchanged, until stop(). */
    void start(const std::vector<OocOctreeNode>& nodes, const std::vector<uint32_t>& blockIndexBuffer,
               const std::vector<OocBlockMetadata>& blocks);
    void stop();

    /** Leaves work for the thread. Does nothing, and returns false, while it is busy or its last result was not taken. */
    bool request(const Request& request);

    /** Moves the last result into @p result, if there is a new one. Never waits for the work. */
    bool take(Result& result);

private:
    enum class State { Idle, Asked, Working, Ready };
    void run();

    const std::vector<OocOctreeNode>*    m_nodes = nullptr;
    const std::vector<uint32_t>*         m_blockIndex = nullptr;
    const std::vector<OocBlockMetadata>* m_blocks = nullptr;

    std::thread             m_thread;
    std::mutex              m_mutex;
    std::condition_variable m_wake;
    // Guarded by m_mutex. The thread has m_request and m_result for itself while Working.
    State   m_state = State::Idle;
    bool    m_stop = false;
    Request m_request;
    Result  m_result;
};

} // namespace ooc

#endif // OOC_PREFETCH_WORKER_H
