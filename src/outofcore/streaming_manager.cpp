/**
 * @file streaming_manager.cpp
 * @brief CPU-side LRU block pool with asynchronous GPU uploads.
 *
 * The blocks read in one frame are sent with a single staging copy and a
 * scatter kernel instead of one transfer per block.
 */

#include "outofcore/streaming_manager.h"

#include <algorithm>
#include <iostream>
#include <numeric>

#define OOC_CUDA_CHECK(call)                                                   \
    do {                                                                       \
        cudaError_t e = (call);                                                \
        if (e != cudaSuccess)                                                  \
            std::cerr << "[OOC CUDA] " << cudaGetErrorString(e)                \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl;   \
    } while (0)

extern "C" void launchScatterStagingToPool(
    const glm::vec4* d_staging, glm::vec4* d_atomPool,
    const unsigned int* d_slotOffsets, const int32_t* d_slotIds,
    const unsigned int* d_atomCounts, unsigned int numUploads,
    int atomsPerBlock, cudaStream_t stream);

extern "C" void launchApplySlotMapUpdates(
    int32_t* d_blockSlotMap, const uint32_t* d_blockIds,
    const int32_t* d_slots, unsigned int numUpdates,
    cudaStream_t stream);

namespace ooc {

namespace {
constexpr uint32_t FREE_SLOT = UINT32_MAX;
/** Ring size in frames: one batch uploading while the next one is being read. */
constexpr int RING_BATCHES = 2;
}

StreamingManager::~StreamingManager()
{
    destroy();
}

void StreamingManager::initialize(int numSlots,
                                  int totalBlocks,
                                  const std::string& blockFilePath,
                                  const std::vector<OocBlockMetadata>& blockMeta,
                                  int atomsPerBlock,
                                  int maxRequestsPerFrame)
{
    m_numSlots            = numSlots;
    m_totalBlocks         = totalBlocks;
    m_blockMeta           = blockMeta;
    m_atomsPerBlock       = atomsPerBlock;
    m_maxRequestsPerFrame = maxRequestsPerFrame;

    const size_t blockBytes    = static_cast<size_t>(atomsPerBlock) * sizeof(glm::vec4);
    const size_t atomPoolBytes = static_cast<size_t>(numSlots) * blockBytes;
    const size_t slotMapBytes  = static_cast<size_t>(totalBlocks) * sizeof(int32_t);
    const size_t mr            = static_cast<size_t>(maxRequestsPerFrame);

    OOC_CUDA_CHECK(cudaMalloc(&m_d_atomPool, atomPoolBytes));
    OOC_CUDA_CHECK(cudaMemset(m_d_atomPool, 0, atomPoolBytes));
    OOC_CUDA_CHECK(cudaMalloc(&m_d_slotMap, slotMapBytes));
    OOC_CUDA_CHECK(cudaMemset(m_d_slotMap, 0xFF, slotMapBytes)); // every entry -1

    OOC_CUDA_CHECK(cudaMalloc(&m_d_staging,     mr * blockBytes));
    OOC_CUDA_CHECK(cudaMalloc(&m_d_slotOffsets, mr * sizeof(unsigned int)));
    OOC_CUDA_CHECK(cudaMalloc(&m_d_slotIds,     mr * sizeof(int32_t)));
    OOC_CUDA_CHECK(cudaMalloc(&m_d_atomCounts,  mr * sizeof(unsigned int)));
    OOC_CUDA_CHECK(cudaMalloc(&m_d_mapBlockIds, mr * 2 * sizeof(uint32_t)));
    OOC_CUDA_CHECK(cudaMalloc(&m_d_mapSlots,    mr * 2 * sizeof(int32_t)));

    m_ringChunks = static_cast<uint32_t>(RING_BATCHES * maxRequestsPerFrame);
    OOC_CUDA_CHECK(cudaHostAlloc(&m_h_ring, m_ringChunks * blockBytes, cudaHostAllocDefault));
    OOC_CUDA_CHECK(cudaHostAlloc(&m_h_slotOffsets, mr * sizeof(unsigned int), cudaHostAllocDefault));
    OOC_CUDA_CHECK(cudaHostAlloc(&m_h_slotIds,     mr * sizeof(int32_t), cudaHostAllocDefault));
    OOC_CUDA_CHECK(cudaHostAlloc(&m_h_atomCounts,  mr * sizeof(unsigned int), cudaHostAllocDefault));
    OOC_CUDA_CHECK(cudaHostAlloc(&m_h_mapBlockIds, mr * 2 * sizeof(uint32_t), cudaHostAllocDefault));
    OOC_CUDA_CHECK(cudaHostAlloc(&m_h_mapSlots,    mr * 2 * sizeof(int32_t), cudaHostAllocDefault));

    OOC_CUDA_CHECK(cudaStreamCreate(&m_copyStream));
    OOC_CUDA_CHECK(cudaEventCreateWithFlags(&m_uploadDone, cudaEventDisableTiming));

    // LRU list 0 -> 1 -> ... -> numSlots-1, all free.
    m_lruPrev.resize(numSlots + 1);
    m_lruNext.resize(numSlots + 1);
    std::iota(m_lruNext.begin(), m_lruNext.end(), 1);
    std::iota(m_lruPrev.begin(), m_lruPrev.end(), -1);
    m_lruNext[numSlots] = 0;
    m_lruPrev[0]        = numSlots;
    m_lastUsed.assign(numSlots, 0);
    m_slotBlock.assign(numSlots, FREE_SLOT);
    m_blockSlot.assign(totalBlocks, -1);
    m_frame = 1;
    m_stats = {};

    m_batch.reserve(mr);
    m_wanted.reserve(mr);

    if (!m_loader.start(blockFilePath, m_blockMeta, m_h_ring, m_ringChunks,
                        static_cast<uint32_t>(atomsPerBlock)))
        std::cerr << "[OOC] StreamingManager: I/O thread not started." << std::endl;

    std::cout << "[OOC] StreamingManager: " << numSlots << " slots, "
              << totalBlocks << " blocks, pool = "
              << (atomPoolBytes / (1024 * 1024)) << " MB, staging ring = "
              << (m_ringChunks * blockBytes / (1024 * 1024)) << " MB." << std::endl;
}

size_t StreamingManager::deviceMemoryBytes() const
{
    if (m_numSlots <= 0 || m_totalBlocks <= 0)
        return 0;

    const size_t blockBytes = static_cast<size_t>(m_atomsPerBlock) * sizeof(glm::vec4);
    const size_t mr = static_cast<size_t>(m_maxRequestsPerFrame);
    const size_t pool = static_cast<size_t>(m_numSlots) * blockBytes +
                        static_cast<size_t>(m_totalBlocks) * sizeof(int32_t);
    const size_t scatter =
        mr * sizeof(unsigned int) + mr * sizeof(int32_t) + mr * sizeof(unsigned int) +
        mr * 2u * sizeof(uint32_t) + mr * 2u * sizeof(int32_t);
    return pool + mr * blockBytes + scatter;
}

void StreamingManager::destroy()
{
    // The I/O thread writes into the pinned ring: stop it before freeing.
    m_loader.stop();

    if (m_copyStream) {
        OOC_CUDA_CHECK(cudaStreamSynchronize(m_copyStream));
        OOC_CUDA_CHECK(cudaStreamDestroy(m_copyStream));
        m_copyStream = nullptr;
    }
    if (m_uploadDone) { cudaEventDestroy(m_uploadDone); m_uploadDone = nullptr; }

    auto freeDevice = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    auto freeHost   = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
    freeDevice(m_d_atomPool);
    freeDevice(m_d_slotMap);
    freeDevice(m_d_staging);
    freeDevice(m_d_slotOffsets);
    freeDevice(m_d_slotIds);
    freeDevice(m_d_atomCounts);
    freeDevice(m_d_mapBlockIds);
    freeDevice(m_d_mapSlots);
    freeHost(m_h_ring);
    freeHost(m_h_slotOffsets);
    freeHost(m_h_slotIds);
    freeHost(m_h_atomCounts);
    freeHost(m_h_mapBlockIds);
    freeHost(m_h_mapSlots);
    m_batch.clear();
}

void StreamingManager::moveToMostRecent(int slot)
{
    const int head = m_numSlots;
    m_lruNext[m_lruPrev[slot]] = m_lruNext[slot];
    m_lruPrev[m_lruNext[slot]] = m_lruPrev[slot];

    const int last = m_lruPrev[head];
    m_lruNext[last] = slot;
    m_lruPrev[slot] = last;
    m_lruNext[slot] = head;
    m_lruPrev[head] = slot;
}

void StreamingManager::beginUploads()
{
    m_numMapUpdates = 0;
    m_loader.takeCompleted(m_batch, static_cast<size_t>(m_maxRequestsPerFrame));
    if (m_batch.empty()) return;

    unsigned int numUploads = 0;
    for (size_t i = 0; i < m_batch.size(); i++) {
        const LoadedBlock& b = m_batch[i];
        if (b.atomCount == 0 || m_blockSlot[b.blockId] >= 0) continue;

        // Least recently used slot. If even that one was visible in the last
        // frame, so was every other one: nothing can be evicted.
        const int slot = m_lruNext[m_numSlots];
        if (m_lastUsed[slot] >= m_frame) {
            m_stats.blocksDropped++;
            continue;
        }

        const uint32_t evicted = m_slotBlock[slot];
        if (evicted != FREE_SLOT) {
            m_blockSlot[evicted] = -1;
            m_h_mapBlockIds[m_numMapUpdates] = evicted;
            m_h_mapSlots[m_numMapUpdates]    = -1;
            m_numMapUpdates++;
            m_stats.blocksEvicted++;
        }

        m_slotBlock[slot]      = b.blockId;
        m_blockSlot[b.blockId] = slot;
        m_lastUsed[slot]       = m_frame;
        moveToMostRecent(slot);

        m_h_slotOffsets[numUploads] = static_cast<unsigned int>(i) * m_atomsPerBlock;
        m_h_slotIds[numUploads]     = slot;
        m_h_atomCounts[numUploads]  = b.atomCount;
        numUploads++;

        m_h_mapBlockIds[m_numMapUpdates] = b.blockId;
        m_h_mapSlots[m_numMapUpdates]    = slot;
        m_numMapUpdates++;
    }
    if (numUploads == 0) return;
    m_stats.blocksUploaded += numUploads;

    // The batch occupies consecutive chunks: at most two copies (ring wrap).
    const size_t apb   = static_cast<size_t>(m_atomsPerBlock);
    const size_t first = m_batch.front().chunk;
    const size_t head  = std::min(m_batch.size(), m_ringChunks - first);
    const size_t tail  = m_batch.size() - head;
    OOC_CUDA_CHECK(cudaMemcpyAsync(m_d_staging, m_h_ring + first * apb,
                                   head * apb * sizeof(glm::vec4),
                                   cudaMemcpyHostToDevice, m_copyStream));
    if (tail > 0) {
        OOC_CUDA_CHECK(cudaMemcpyAsync(m_d_staging + head * apb, m_h_ring,
                                       tail * apb * sizeof(glm::vec4),
                                       cudaMemcpyHostToDevice, m_copyStream));
    }

    OOC_CUDA_CHECK(cudaMemcpyAsync(m_d_slotOffsets, m_h_slotOffsets,
                                   numUploads * sizeof(unsigned int),
                                   cudaMemcpyHostToDevice, m_copyStream));
    OOC_CUDA_CHECK(cudaMemcpyAsync(m_d_slotIds, m_h_slotIds,
                                   numUploads * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, m_copyStream));
    OOC_CUDA_CHECK(cudaMemcpyAsync(m_d_atomCounts, m_h_atomCounts,
                                   numUploads * sizeof(unsigned int),
                                   cudaMemcpyHostToDevice, m_copyStream));
    launchScatterStagingToPool(
        m_d_staging, m_d_atomPool,
        m_d_slotOffsets, m_d_slotIds, m_d_atomCounts, numUploads,
        m_atomsPerBlock, m_copyStream);

    OOC_CUDA_CHECK(cudaEventRecord(m_uploadDone, m_copyStream));
}

void StreamingManager::publishUploads(cudaStream_t renderStream)
{
    if (m_numMapUpdates == 0) return;

    OOC_CUDA_CHECK(cudaStreamWaitEvent(renderStream, m_uploadDone, 0));
    OOC_CUDA_CHECK(cudaMemcpyAsync(m_d_mapBlockIds, m_h_mapBlockIds,
                                   m_numMapUpdates * sizeof(uint32_t),
                                   cudaMemcpyHostToDevice, renderStream));
    OOC_CUDA_CHECK(cudaMemcpyAsync(m_d_mapSlots, m_h_mapSlots,
                                   m_numMapUpdates * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, renderStream));
    launchApplySlotMapUpdates(m_d_slotMap, m_d_mapBlockIds, m_d_mapSlots,
                              m_numMapUpdates, renderStream);
    m_numMapUpdates = 0;
}

void StreamingManager::endFrame(const uint32_t* usedBlockIds, uint32_t usedCount,
                                const uint32_t* requestIds, uint32_t requestCount)
{
    // The upload of this frame has completed: its chunks can be refilled.
    m_loader.release(m_batch);
    m_batch.clear();

    m_frame++;
    // Back to front, so that the nearest blocks end up as the most recent ones.
    for (uint32_t i = usedCount; i-- > 0;) {
        const int slot = m_blockSlot[usedBlockIds[i]];
        if (slot < 0) continue;
        m_lastUsed[slot] = m_frame;
        moveToMostRecent(slot);
    }

    m_wanted.clear();
    for (uint32_t i = 0; i < requestCount; i++) {
        if (m_blockSlot[requestIds[i]] < 0)
            m_wanted.push_back(requestIds[i]);
    }
    std::sort(m_wanted.begin(), m_wanted.end()); // ascending file offsets
    m_loader.request(m_wanted.data(), m_wanted.size());
}

} // namespace ooc
