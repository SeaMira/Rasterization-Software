/**
 * @file streaming_manager.cpp
 * @brief CPU-side LRU block pool with asynchronous GPU uploads.
 *
 * The blocks read in one frame are sent with a single staging copy and a
 * scatter kernel instead of one transfer per block.
 */

#include "outofcore/streaming_manager.h"
#include "outofcore/prefetch_worker.h"

#include <algorithm>
#include <iostream>
#include <numeric>

#include "render/profiling.h"
#include "render/profiling_cuda.h"

#define OOC_CUDA_CHECK(call)                                                   \
    do {                                                                       \
        cudaError_t e = (call);                                                \
        if (e != cudaSuccess)                                                  \
            std::cerr << "[OOC CUDA] " << cudaGetErrorString(e)                \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl;   \
    } while (0)

extern "C" void launchScatterStagingToPool(
    const glm::vec4* d_staging, const uint32_t* d_stagingIds, const uint8_t* d_stagingColors,
    glm::vec4* d_atomPool, uint32_t* d_idPool, uint8_t* d_colorPool,
    const unsigned int* d_slotOffsets, const int32_t* d_slotIds,
    const unsigned int* d_atomCounts, unsigned int numUploads,
    int atomsPerBlock, cudaStream_t stream);

extern "C" void launchScatterPackedToPool(
    const unsigned long long* d_staging, const OocPackedBlock* d_stagingBlocks, const uint32_t* ringIds,
    unsigned int firstChunk, unsigned int ringChunks,
    unsigned long long* d_words, OocPackedBlock* d_blocks, uint32_t* idPool,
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
/** A prefetched block may only evict a block that no frame has used for this many frames. */
constexpr uint64_t PREFETCH_EVICT_AGE = 60;
/** Blocks around the view are marked as used again after this many frames, before that age. */
constexpr uint64_t PREFETCH_KEEP_AGE = 20;
/**
 * Ring size in batches: one per upload set still in the GPU's hands, plus one the
 * I/O thread is filling.
 */
constexpr int RING_BATCHES = 3;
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
                                  int maxRequestsPerFrame,
                                  int ioThreads,
                                  bool packed)
{
    destroy();

    m_numSlots            = numSlots;
    m_totalBlocks         = totalBlocks;
    m_blockMeta           = blockMeta;
    m_atomsPerBlock       = atomsPerBlock;
    m_maxRequestsPerFrame = maxRequestsPerFrame;
    m_packed              = packed;

    const size_t mr            = static_cast<size_t>(maxRequestsPerFrame);
    const size_t stagingAtoms  = mr * atomsPerBlock;
    allocatePool();

    PF_MEMORY("staging");
    if (m_packed) {
        OOC_CUDA_CHECK(cudaMalloc(&m_d_stagingWords,  stagingAtoms * sizeof(unsigned long long)));
        OOC_CUDA_CHECK(cudaMalloc(&m_d_stagingBlocks, mr * sizeof(OocPackedBlock)));
    } else {
        OOC_CUDA_CHECK(cudaMalloc(&m_d_staging,     stagingAtoms * sizeof(glm::vec4)));
        OOC_CUDA_CHECK(cudaMalloc(&m_d_stagingIds,  stagingAtoms * sizeof(uint32_t)));
        OOC_CUDA_CHECK(cudaMalloc(&m_d_stagingColors, stagingAtoms));
    }
    OOC_CUDA_CHECK(cudaMalloc(&m_d_slotOffsets, mr * sizeof(unsigned int)));
    OOC_CUDA_CHECK(cudaMalloc(&m_d_slotIds,     mr * sizeof(int32_t)));
    OOC_CUDA_CHECK(cudaMalloc(&m_d_atomCounts,  mr * sizeof(unsigned int)));
    OOC_CUDA_CHECK(cudaMalloc(&m_d_mapBlockIds, mr * 2 * sizeof(uint32_t)));
    OOC_CUDA_CHECK(cudaMalloc(&m_d_mapSlots,    mr * 2 * sizeof(int32_t)));

    m_ringChunks = static_cast<uint32_t>(RING_BATCHES * maxRequestsPerFrame);
    const size_t ringAtoms = static_cast<size_t>(m_ringChunks) * atomsPerBlock;
    OOC_CUDA_CHECK(cudaHostAlloc(&m_h_ringIds, ringAtoms * sizeof(uint32_t),  cudaHostAllocDefault));
    if (m_packed) {
        OOC_CUDA_CHECK(cudaHostAlloc(&m_h_ringWords, ringAtoms * sizeof(unsigned long long), cudaHostAllocDefault));
        OOC_CUDA_CHECK(cudaHostAlloc(&m_h_ringBlocks, m_ringChunks * sizeof(OocPackedBlock), cudaHostAllocDefault));
        OOC_CUDA_CHECK(cudaHostAlloc(&m_h_kinds, OOC_MOST_ATOM_KINDS * sizeof(OocAtomKind), cudaHostAllocDefault));
        m_kinds.reset(m_h_kinds);
        m_kindsSent = 0;
        m_packedRing = {m_h_ringWords, m_h_ringBlocks, &m_kinds};
    } else {
        OOC_CUDA_CHECK(cudaHostAlloc(&m_h_ring,    ringAtoms * sizeof(glm::vec4), cudaHostAllocDefault));
        OOC_CUDA_CHECK(cudaHostAlloc(&m_h_ringColors, ringAtoms, cudaHostAllocDefault));
    }
    for (UploadSet& s : m_sets) {
        OOC_CUDA_CHECK(cudaHostAlloc(&s.h_slotOffsets, mr * sizeof(unsigned int), cudaHostAllocDefault));
        OOC_CUDA_CHECK(cudaHostAlloc(&s.h_slotIds,     mr * sizeof(int32_t), cudaHostAllocDefault));
        OOC_CUDA_CHECK(cudaHostAlloc(&s.h_atomCounts,  mr * sizeof(unsigned int), cudaHostAllocDefault));
        OOC_CUDA_CHECK(cudaHostAlloc(&s.h_mapBlockIds, mr * 2 * sizeof(uint32_t), cudaHostAllocDefault));
        OOC_CUDA_CHECK(cudaHostAlloc(&s.h_mapSlots,    mr * 2 * sizeof(int32_t), cudaHostAllocDefault));
        OOC_CUDA_CHECK(cudaEventCreateWithFlags(&s.copyDone,  cudaEventDisableTiming));
        OOC_CUDA_CHECK(cudaEventCreateWithFlags(&s.published, cudaEventDisableTiming));
        s.batch.reserve(mr);
        s.busy = false;
    }

    OOC_CUDA_CHECK(cudaStreamCreate(&m_copyStream));
    OOC_CUDA_CHECK(cudaEventCreateWithFlags(&m_frameEnd, cudaEventDisableTiming));
    m_frameEndRecorded = false;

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
    m_current = nullptr;

    m_wanted.reserve(2 * mr);
    m_prefetch.clear();
    m_speculative.assign(totalBlocks, 0);

    if (!m_loader.start(blockFilePath, m_blockMeta, m_h_ring, m_h_ringIds, m_h_ringColors, m_ringChunks,
                        static_cast<uint32_t>(atomsPerBlock), ioThreads, m_packed ? &m_packedRing : nullptr))
        std::cerr << "[OOC] StreamingManager: I/O thread not started." << std::endl;

    const size_t ringAtomBytes = sizeof(uint32_t) + (m_packed ? sizeof(unsigned long long) : sizeof(glm::vec4) + 1);
    std::cout << "[OOC] StreamingManager: " << numSlots << " slots, "
              << totalBlocks << " blocks, " << (m_packed ? "compact pool = " : "pool = ")
              << (deviceMemoryBytes() / (1024 * 1024)) << " MB of GPU memory";
    if (m_h_idPool) std::cout << " and " << (static_cast<size_t>(numSlots) * atomsPerBlock * sizeof(uint32_t) / (1024 * 1024)) << " MB of RAM";
    std::cout << ", staging ring = " << (ringAtoms * ringAtomBytes / (1024 * 1024)) << " MB." << std::endl;
}

void StreamingManager::allocatePool()
{
    PF_MEMORY("block pool");
    const size_t slotAtoms    = static_cast<size_t>(m_numSlots) * m_atomsPerBlock;
    const size_t slotMapBytes = static_cast<size_t>(m_totalBlocks) * sizeof(int32_t);
    if (m_packed) {
        OOC_CUDA_CHECK(cudaMalloc(&m_d_words, slotAtoms * sizeof(unsigned long long)));
        OOC_CUDA_CHECK(cudaMalloc(&m_d_packedBlocks, static_cast<size_t>(m_numSlots) * sizeof(OocPackedBlock)));
        OOC_CUDA_CHECK(cudaMalloc(&m_d_kinds, OOC_MOST_ATOM_KINDS * sizeof(OocAtomKind)));
        // A slot is only read once it holds a block, so nothing is cleared.
        if (cudaHostAlloc(&m_h_idPool, slotAtoms * sizeof(uint32_t), cudaHostAllocDefault) == cudaSuccess) {
            m_d_idPool = m_h_idPool;
        } else {
            m_h_idPool = nullptr;
            cudaGetLastError();
            std::cerr << "[OOC] no room in RAM for the indices of the atoms: they go to the GPU" << std::endl;
            OOC_CUDA_CHECK(cudaMalloc(&m_d_idPool, slotAtoms * sizeof(uint32_t)));
        }
    } else {
        OOC_CUDA_CHECK(cudaMalloc(&m_d_atomPool, slotAtoms * sizeof(glm::vec4)));
        OOC_CUDA_CHECK(cudaMemset(m_d_atomPool, 0, slotAtoms * sizeof(glm::vec4)));
        OOC_CUDA_CHECK(cudaMalloc(&m_d_idPool, slotAtoms * sizeof(uint32_t)));
        OOC_CUDA_CHECK(cudaMemset(m_d_idPool, 0, slotAtoms * sizeof(uint32_t)));
        OOC_CUDA_CHECK(cudaMalloc(&m_d_colorPool, slotAtoms));
        OOC_CUDA_CHECK(cudaMemset(m_d_colorPool, 0, slotAtoms));
    }
    OOC_CUDA_CHECK(cudaMalloc(&m_d_slotMap, slotMapBytes));
    OOC_CUDA_CHECK(cudaMemset(m_d_slotMap, 0xFF, slotMapBytes)); // every entry -1
}

OocPool StreamingManager::getPool() const
{
    OocPool pool;
    pool.atoms = m_d_atomPool;
    pool.colors = m_d_colorPool;
    pool.ids = m_d_idPool;
    pool.words = m_d_words;
    pool.blocks = m_d_packedBlocks;
    pool.kinds = m_d_kinds;
    pool.atomsPerBlock = static_cast<unsigned int>(m_atomsPerBlock);
    return pool;
}

size_t StreamingManager::deviceMemoryBytes() const
{
    if (m_numSlots <= 0 || m_totalBlocks <= 0)
        return 0;

    const size_t apb = static_cast<size_t>(m_atomsPerBlock);
    const size_t slots = static_cast<size_t>(m_numSlots);
    const size_t mr = static_cast<size_t>(m_maxRequestsPerFrame);
    const size_t blockBytes = m_packed ? apb * sizeof(unsigned long long) + sizeof(OocPackedBlock)
                                       : apb * (sizeof(glm::vec4) + sizeof(uint32_t) + 1);
    size_t pool = slots * blockBytes + static_cast<size_t>(m_totalBlocks) * sizeof(int32_t);
    if (m_packed) {
        pool += OOC_MOST_ATOM_KINDS * sizeof(OocAtomKind);
        if (!m_h_idPool) pool += slots * apb * sizeof(uint32_t);
    }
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
    freeEverything();
}

void StreamingManager::freeEverything()
{
    if (m_frameEnd) { cudaEventDestroy(m_frameEnd); m_frameEnd = nullptr; }
    m_frameEndRecorded = false;

    auto freeDevice = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    auto freeHost   = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
    freeDevice(m_d_atomPool);
    if (m_h_idPool) m_d_idPool = nullptr;  // the same memory, freed below
    freeDevice(m_d_idPool);
    freeHost(m_h_idPool);
    freeDevice(m_d_words);
    freeDevice(m_d_packedBlocks);
    freeDevice(m_d_kinds);
    freeDevice(m_d_stagingWords);
    freeDevice(m_d_stagingBlocks);
    freeHost(m_h_ringWords);
    freeHost(m_h_ringBlocks);
    freeHost(m_h_kinds);
    freeDevice(m_d_colorPool);
    freeDevice(m_d_slotMap);
    freeDevice(m_d_staging);
    freeDevice(m_d_stagingIds);
    freeDevice(m_d_stagingColors);
    freeDevice(m_d_slotOffsets);
    freeDevice(m_d_slotIds);
    freeDevice(m_d_atomCounts);
    freeDevice(m_d_mapBlockIds);
    freeDevice(m_d_mapSlots);
    freeHost(m_h_ring);
    freeHost(m_h_ringIds);
    freeHost(m_h_ringColors);
    for (UploadSet& s : m_sets) {
        freeHost(s.h_slotOffsets);
        freeHost(s.h_slotIds);
        freeHost(s.h_atomCounts);
        freeHost(s.h_mapBlockIds);
        freeHost(s.h_mapSlots);
        if (s.copyDone)  { cudaEventDestroy(s.copyDone);  s.copyDone = nullptr; }
        if (s.published) { cudaEventDestroy(s.published); s.published = nullptr; }
        s.batch.clear();
        s.busy = false;
    }
    m_current = nullptr;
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

void StreamingManager::releaseFinishedSets()
{
    for (UploadSet& s : m_sets) {
        if (!s.busy || cudaEventQuery(s.published) != cudaSuccess) continue;
        // The GPU has read the pinned chunks of this batch: the I/O thread may refill them.
        m_loader.release(s.batch);
        s.batch.clear();
        s.busy = false;
    }
    cudaGetLastError(); // cudaEventQuery reports "not ready" through the error state
}

template <class T>
void StreamingManager::copyFromRing(T* device, const T* ring, std::size_t perChunk, std::size_t first, std::size_t count)
{
    const std::size_t head = std::min<std::size_t>(count, m_ringChunks - first);
    OOC_CUDA_CHECK(cudaMemcpyAsync(device, ring + first * perChunk, head * perChunk * sizeof(T),
                                   cudaMemcpyHostToDevice, m_copyStream));
    if (head < count)
        OOC_CUDA_CHECK(cudaMemcpyAsync(device + head * perChunk, ring, (count - head) * perChunk * sizeof(T),
                                       cudaMemcpyHostToDevice, m_copyStream));
}

void StreamingManager::beginUploads()
{
    m_current = nullptr;
    releaseFinishedSets();

    UploadSet* set = nullptr;
    for (UploadSet& s : m_sets) {
        if (!s.busy) { set = &s; break; }
    }
    if (!set) return;  // The GPU is two uploads behind: try again next frame.

    std::vector<LoadedBlock>& batch = set->batch;
    m_loader.takeCompleted(batch, static_cast<size_t>(m_maxRequestsPerFrame));
    if (batch.empty()) return;

    unsigned int numUploads = 0;
    unsigned int numMapUpdates = 0;
    for (size_t i = 0; i < batch.size(); i++) {
        const LoadedBlock& b = batch[i];
        if (b.atomCount == 0 || m_blockSlot[b.blockId] >= 0) continue;

        // Least recently used slot. If even that one was visible in the last
        // frame, so was every other one: nothing can be evicted.
        const int slot = m_lruNext[m_numSlots];
        const uint32_t evicted = m_slotBlock[slot];
        const bool speculative = m_speculative[b.blockId] != 0;
        if (m_lastUsed[slot] >= m_frame ||
            (speculative && evicted != FREE_SLOT && m_lastUsed[slot] + PREFETCH_EVICT_AGE > m_frame)) {
            m_stats.blocksDropped++;
            continue;
        }
        if (speculative) m_stats.blocksPrefetched++;

        if (evicted != FREE_SLOT) {
            m_blockSlot[evicted] = -1;
            set->h_mapBlockIds[numMapUpdates] = evicted;
            set->h_mapSlots[numMapUpdates]    = -1;
            numMapUpdates++;
            m_stats.blocksEvicted++;
        }

        m_slotBlock[slot]      = b.blockId;
        m_blockSlot[b.blockId] = slot;
        m_lastUsed[slot]       = m_frame;
        moveToMostRecent(slot);

        set->h_slotOffsets[numUploads] = static_cast<unsigned int>(i) * m_atomsPerBlock;
        set->h_slotIds[numUploads]     = slot;
        set->h_atomCounts[numUploads]  = b.atomCount;
        numUploads++;

        set->h_mapBlockIds[numMapUpdates] = b.blockId;
        set->h_mapSlots[numMapUpdates]    = slot;
        numMapUpdates++;
    }
    if (numUploads == 0) {
        // Nothing goes to the GPU: the chunks are free right away.
        m_loader.release(batch);
        batch.clear();
        return;
    }
    m_stats.blocksUploaded += numUploads;
    set->numUploads    = numUploads;
    set->numMapUpdates = numMapUpdates;
    set->busy          = true;
    m_current          = set;

    // The batch occupies consecutive chunks.
    const size_t apb   = static_cast<size_t>(m_atomsPerBlock);
    const size_t first = batch.front().chunk;
    if (m_packed) {
        copyFromRing(m_d_stagingWords, m_h_ringWords, apb, first, batch.size());
        copyFromRing(m_d_stagingBlocks, m_h_ringBlocks, 1, first, batch.size());
        // The kinds of these blocks were added before the blocks were given as read.
        const uint32_t kinds = m_kinds.count();
        if (kinds > m_kindsSent)
            OOC_CUDA_CHECK(cudaMemcpyAsync(m_d_kinds + m_kindsSent, m_h_kinds + m_kindsSent,
                                           (kinds - m_kindsSent) * sizeof(OocAtomKind),
                                           cudaMemcpyHostToDevice, m_copyStream));
        m_kindsSent = kinds;
    } else {
        copyFromRing(m_d_staging, m_h_ring, apb, first, batch.size());
        copyFromRing(m_d_stagingIds, m_h_ringIds, apb, first, batch.size());
        copyFromRing(m_d_stagingColors, m_h_ringColors, apb, first, batch.size());
    }

    OOC_CUDA_CHECK(cudaMemcpyAsync(m_d_slotOffsets, set->h_slotOffsets,
                                   numUploads * sizeof(unsigned int),
                                   cudaMemcpyHostToDevice, m_copyStream));
    OOC_CUDA_CHECK(cudaMemcpyAsync(m_d_slotIds, set->h_slotIds,
                                   numUploads * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, m_copyStream));
    OOC_CUDA_CHECK(cudaMemcpyAsync(m_d_atomCounts, set->h_atomCounts,
                                   numUploads * sizeof(unsigned int),
                                   cudaMemcpyHostToDevice, m_copyStream));

    // Everything above overlaps with the previous frame. The scatter overwrites
    // slots that frame may still be reading, so it waits for the frame to end.
    if (m_frameEndRecorded)
        OOC_CUDA_CHECK(cudaStreamWaitEvent(m_copyStream, m_frameEnd, 0));
    if (m_packed)
        launchScatterPackedToPool(
            m_d_stagingWords, m_d_stagingBlocks, m_h_ringIds, static_cast<unsigned int>(first), m_ringChunks,
            m_d_words, m_d_packedBlocks, m_d_idPool,
            m_d_slotOffsets, m_d_slotIds, m_d_atomCounts, numUploads,
            m_atomsPerBlock, m_copyStream);
    else
        launchScatterStagingToPool(
            m_d_staging, m_d_stagingIds, m_d_stagingColors, m_d_atomPool, m_d_idPool, m_d_colorPool,
            m_d_slotOffsets, m_d_slotIds, m_d_atomCounts, numUploads,
            m_atomsPerBlock, m_copyStream);

    OOC_CUDA_CHECK(cudaEventRecord(set->copyDone, m_copyStream));
}

void StreamingManager::publishUploads(cudaStream_t renderStream)
{
    UploadSet* set = m_current;
    if (!set) return;
    m_current = nullptr;

    OOC_CUDA_CHECK(cudaStreamWaitEvent(renderStream, set->copyDone, 0));
    OOC_CUDA_CHECK(cudaMemcpyAsync(m_d_mapBlockIds, set->h_mapBlockIds,
                                   set->numMapUpdates * sizeof(uint32_t),
                                   cudaMemcpyHostToDevice, renderStream));
    OOC_CUDA_CHECK(cudaMemcpyAsync(m_d_mapSlots, set->h_mapSlots,
                                   set->numMapUpdates * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, renderStream));
    launchApplySlotMapUpdates(m_d_slotMap, m_d_mapBlockIds, m_d_mapSlots,
                              set->numMapUpdates, renderStream);
    // Polled by releaseFinishedSets(); it also covers the copy stream work above.
    OOC_CUDA_CHECK(cudaEventRecord(set->published, renderStream));
}

void StreamingManager::markFrameEnd(cudaStream_t renderStream)
{
    if (!m_frameEnd) return;
    OOC_CUDA_CHECK(cudaEventRecord(m_frameEnd, renderStream));
    m_frameEndRecorded = true;
}

void StreamingManager::endFrame(const uint32_t* blockIds, uint32_t count, const glm::vec3& eye)
{
    m_frame++;
    const auto nearer = [](const Ranked& a, const Ranked& b) { return a.key < b.key; };

    // More blocks than slots: keep and ask for the best ones only. Otherwise the pool would hold
    // whichever arrived first and read the others again every frame just to drop them.
    const uint32_t slots = static_cast<uint32_t>(m_numSlots);
    const bool ranked = m_priorities && count > slots;
    if (ranked) {
        m_ranked.clear();
        for (uint32_t i = 0; i < count; i++) m_ranked.push_back({blockPriorityKey(m_blockMeta[blockIds[i]], eye), blockIds[i]});
        std::nth_element(m_ranked.begin(), m_ranked.begin() + slots, m_ranked.end(), nearer);
        count = slots;
    }

    m_wanted.clear();
    for (uint32_t i = 0; i < count; i++) {
        const uint32_t id = ranked ? m_ranked[i].blockId : blockIds[i];
        const int slot = m_blockSlot[id];
        if (slot < 0) {
            m_wanted.push_back(id);
            continue;
        }
        m_lastUsed[slot] = m_frame;
        moveToMostRecent(slot);
    }

    // The queue is replaced every frame, so it only needs what one frame can upload.
    const size_t limit = static_cast<size_t>(m_maxRequestsPerFrame);
    if (m_priorities) {
        m_ranked.clear();
        for (uint32_t id : m_wanted) m_ranked.push_back({blockPriorityKey(m_blockMeta[id], eye), id});
        const size_t n = std::min(limit, m_ranked.size());
        std::partial_sort(m_ranked.begin(), m_ranked.begin() + n, m_ranked.end(), nearer);
        m_wanted.clear();
        for (size_t i = 0; i < n; i++) m_wanted.push_back(m_ranked[i].blockId);
    } else {
        if (m_wanted.size() > limit) m_wanted.resize(limit);
        std::sort(m_wanted.begin(), m_wanted.end()); // ascending file offsets
    }
    for (uint32_t id : m_wanted) m_speculative[id] = 0;
    // With no old slot to give away the prefetched blocks would be read only to be dropped.
    const int victim = m_lruNext[m_numSlots];
    const bool room = m_slotBlock[victim] == FREE_SLOT || m_lastUsed[victim] + PREFETCH_EVICT_AGE <= m_frame;
    for (uint32_t id : m_prefetch) {
        if (!room || m_wanted.size() >= limit) break;
        if (m_blockSlot[id] >= 0) continue;
        m_speculative[id] = 1;
        m_wanted.push_back(id);
    }
    m_loader.request(m_wanted.data(), m_wanted.size());
}

void StreamingManager::setPrefetch(const std::vector<uint32_t>& ahead, const std::vector<uint32_t>& side)
{
    const size_t limit = static_cast<size_t>(m_maxRequestsPerFrame);
    m_prefetch.clear();
    for (uint32_t id : ahead) {
        if (m_prefetch.size() == limit) break;
        if (m_blockSlot[id] < 0) m_prefetch.push_back(id);
    }
    for (uint32_t id : side) {
        const int slot = m_blockSlot[id];
        if (slot < 0) {
            if (m_prefetch.size() < limit) m_prefetch.push_back(id);
        } else if (m_lastUsed[slot] + PREFETCH_KEEP_AGE < m_frame) {
            // Without this the sides would push each other out of the pool.
            m_lastUsed[slot] = m_frame - 1;
            moveToMostRecent(slot);
        }
    }
}

} // namespace ooc
