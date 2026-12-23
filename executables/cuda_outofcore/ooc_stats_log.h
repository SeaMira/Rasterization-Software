/**
 * @file ooc_stats_log.h
 * @brief CSV logging of the out-of-core pipeline: per-batch frame statistics and the
 *        preprocessing / VRAM summary. Paths come from the scene configuration.
 */

#ifndef OOC_STATS_LOG_H
#define OOC_STATS_LOG_H

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

#include "outofcore/preprocessor.h"

namespace ooc
{

/** Sizes written next to the preprocessing metrics. */
struct VramEstimate
{
    std::size_t pipelineBytes  = 0;
    std::size_t streamingBytes = 0;
    std::size_t visibilityBytes = 0;
    std::size_t hizBytes       = 0;
    std::size_t colorBytes     = 0;  ///< RGBA8 output
    std::size_t cudaFreeBytes  = 0;
    std::size_t cudaTotalBytes = 0;
};

/** Appends one row (header first if the file is new). Does nothing for an empty path. */
void appendPreprocessAndVramCsv(const std::string& csvPath, const std::string& sceneType,
                                uint64_t atomCount, const PreprocessResult& prep, const VramEstimate& vram);

/** Accumulates frame statistics and appends one CSV row per batch of frames. */
class StatsBatchWriter
{
public:
    /** @param batchSize frames per row; 0 disables the writer. */
    void configure(int batchSize, std::string csvPath, std::string sceneType,
                   uint64_t sphereCount, int totalBlocks, int poolSlots);

    void addFrame(uint32_t numVisible, uint32_t numFiltered, uint32_t numRequests,
                  uint32_t activeCount, double frameMs, uint64_t frameId);

    /** Writes the frames of an incomplete batch. */
    void flush();

private:
    void resetBatchSums();
    void writeRow();

    int         m_batchSize = 0;
    std::string m_csvPath;
    std::string m_sceneType;
    uint64_t    m_sphereCount = 0;
    int         m_totalBlocks = 0;
    int         m_poolSlots   = 0;
    uint64_t    m_batchIndex   = 0;
    uint64_t    m_firstFrameId = 0;
    int         m_framesInBatch = 0;

    uint64_t m_sumVisible = 0, m_sumFiltered = 0, m_sumRequests = 0, m_sumActive = 0;
    uint32_t m_minVisible = UINT32_MAX, m_maxVisible = 0;
    uint32_t m_minFiltered = UINT32_MAX, m_maxFiltered = 0;
    uint32_t m_minRequests = UINT32_MAX, m_maxRequests = 0;
    uint32_t m_minActive = UINT32_MAX, m_maxActive = 0;
    double   m_sumFrameMs = 0.0;
    double   m_minFrameMs = std::numeric_limits<double>::max();
    double   m_maxFrameMs = 0.0;
};

} // namespace ooc

#endif // OOC_STATS_LOG_H
