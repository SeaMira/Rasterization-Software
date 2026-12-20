#include "ooc_stats_log.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <utility>
#include <iostream>

namespace ooc
{

namespace
{

/** Opens @p path for appending; writes @p header first when the file is new or empty. */
bool openForAppend(const std::string& path, const char* header, std::ofstream& out)
{
    const std::filesystem::path p(path);
    if (p.has_parent_path())
        std::filesystem::create_directories(p.parent_path());

    const bool needHeader = !std::filesystem::exists(p) || std::filesystem::file_size(p) == 0;
    out.open(path, std::ios::app);
    if (!out) {
        std::cerr << "[OOC] stats: cannot open " << path << std::endl;
        return false;
    }
    if (needHeader) out << header;
    return true;
}

} // namespace

void appendPreprocessAndVramCsv(const std::string& csvPath, const std::string& sceneType,
                                uint64_t atomCount, const PreprocessResult& prep, const VramEstimate& vram)
{
    if (csvPath.empty()) return;

    std::ofstream out;
    if (!openForAppend(csvPath,
            "scene_type,sphere_count,block_count,octree_node_count,"
            "ms_morton_pipeline,ms_blocks_and_file,ms_octree_build,"
            "host_structures_bytes,block_file_bytes,"
            "vram_ooc_pipeline_bytes,vram_streaming_bytes,vram_depth_buffer_bytes,"
            "vram_hiz_bytes,vram_color_rgba8_est_bytes,vram_sum_estimated_bytes,"
            "cuda_mem_free_bytes,cuda_mem_total_bytes\n", out))
        return;

    const auto& m = prep.metrics;
    const std::size_t sum = vram.pipelineBytes + vram.streamingBytes + vram.visibilityBytes +
                            vram.hizBytes + vram.colorBytes;
    out << sceneType << ',' << atomCount << ',' << m.blockCount << ',' << m.octreeNodeCount << ','
        << m.msMortonPipeline << ',' << m.msBlocksAndFile << ',' << m.msOctreeBuild << ','
        << m.hostStructuresBytes << ',' << m.blockFileBytes << ','
        << vram.pipelineBytes << ',' << vram.streamingBytes << ',' << vram.visibilityBytes << ','
        << vram.hizBytes << ',' << vram.colorBytes << ',' << sum << ','
        << vram.cudaFreeBytes << ',' << vram.cudaTotalBytes << '\n';
    std::cout << "[OOC] preprocess/VRAM metrics -> " << csvPath << std::endl;
}

void StatsBatchWriter::configure(int batchSize, std::string csvPath, std::string sceneType,
                                 uint64_t sphereCount, int totalBlocks, int poolSlots)
{
    flush();
    m_batchSize   = batchSize;
    m_csvPath     = std::move(csvPath);
    m_sceneType   = std::move(sceneType);
    m_sphereCount = sphereCount;
    m_totalBlocks = totalBlocks;
    m_poolSlots   = poolSlots;
    resetBatchSums();
}

void StatsBatchWriter::resetBatchSums()
{
    m_sumVisible = m_sumFiltered = m_sumRequests = m_sumActive = 0;
    m_minVisible = m_minFiltered = m_minRequests = m_minActive = UINT32_MAX;
    m_maxVisible = m_maxFiltered = m_maxRequests = m_maxActive = 0;
    m_sumFrameMs = 0.0;
    m_minFrameMs = std::numeric_limits<double>::max();
    m_maxFrameMs = 0.0;
    m_framesInBatch = 0;
}

void StatsBatchWriter::addFrame(uint32_t numVisible, uint32_t numFiltered, uint32_t numRequests,
                                uint32_t activeCount, double frameMs, uint64_t frameId)
{
    if (m_batchSize <= 0) return;
    if (m_framesInBatch == 0) m_firstFrameId = frameId;

    m_sumVisible  += numVisible;
    m_sumFiltered += numFiltered;
    m_sumRequests += numRequests;
    m_sumActive   += activeCount;
    m_minVisible  = std::min(m_minVisible, numVisible);   m_maxVisible  = std::max(m_maxVisible, numVisible);
    m_minFiltered = std::min(m_minFiltered, numFiltered); m_maxFiltered = std::max(m_maxFiltered, numFiltered);
    m_minRequests = std::min(m_minRequests, numRequests); m_maxRequests = std::max(m_maxRequests, numRequests);
    m_minActive   = std::min(m_minActive, activeCount);   m_maxActive   = std::max(m_maxActive, activeCount);
    m_sumFrameMs += frameMs;
    m_minFrameMs  = std::min(m_minFrameMs, frameMs);
    m_maxFrameMs  = std::max(m_maxFrameMs, frameMs);
    m_framesInBatch++;

    if (m_framesInBatch >= m_batchSize) {
        writeRow();
        resetBatchSums();
    }
}

void StatsBatchWriter::flush()
{
    if (m_batchSize <= 0 || m_framesInBatch == 0) return;
    writeRow();
    resetBatchSums();
}

void StatsBatchWriter::writeRow()
{
    if (m_framesInBatch <= 0 || m_csvPath.empty()) return;

    std::ofstream out;
    if (!openForAppend(m_csvPath,
            "batch_index,first_frame,last_frame,frames,scene_type,sphere_count,total_blocks,pool_slots,"
            "avg_numVisible,min_numVisible,max_numVisible,"
            "avg_numFiltered,min_numFiltered,max_numFiltered,"
            "avg_numRequests,min_numRequests,max_numRequests,"
            "avg_activeCount,min_activeCount,max_activeCount,"
            "avg_frame_ms,min_frame_ms,max_frame_ms\n", out))
        return;

    const double inv = 1.0 / static_cast<double>(m_framesInBatch);
    out << m_batchIndex << ',' << m_firstFrameId << ','
        << (m_firstFrameId + static_cast<uint64_t>(m_framesInBatch) - 1) << ',' << m_framesInBatch << ','
        << m_sceneType << ',' << m_sphereCount << ',' << m_totalBlocks << ',' << m_poolSlots << ','
        << static_cast<double>(m_sumVisible) * inv << ',' << m_minVisible << ',' << m_maxVisible << ','
        << static_cast<double>(m_sumFiltered) * inv << ',' << m_minFiltered << ',' << m_maxFiltered << ','
        << static_cast<double>(m_sumRequests) * inv << ',' << m_minRequests << ',' << m_maxRequests << ','
        << static_cast<double>(m_sumActive) * inv << ',' << m_minActive << ',' << m_maxActive << ','
        << m_sumFrameMs * inv << ',' << m_minFrameMs << ',' << m_maxFrameMs << '\n';
    m_batchIndex++;
}

} // namespace ooc
