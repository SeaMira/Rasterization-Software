/**
 * @file gpu_stage_timer.h
 * @brief GPU time of one stage of a frame, for the visibility-only benchmark.
 *
 * Off unless RS_STAGE_TIMES=N is set: then the statistics of the last N frames are printed
 * when the timer is destroyed. Off, begin() and end() are one branch each.
 */

#ifndef GPU_STAGE_TIMER_H
#define GPU_STAGE_TIMER_H

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

class GpuStageTimer
{
public:
    explicit GpuStageTimer(std::string name) : m_name(std::move(name))
    {
        const char* frames = std::getenv("RS_STAGE_TIMES");
        m_lastFrames = frames ? static_cast<size_t>((std::max)(0, std::atoi(frames))) : 0;
        if (m_lastFrames == 0) return;
        for (Slot& slot : m_slots) {
            cudaEventCreate(&slot.begin);
            cudaEventCreate(&slot.end);
        }
    }
    ~GpuStageTimer()
    {
        if (m_lastFrames == 0) return;
        for (Slot& slot : m_slots) {
            collect(slot);
            cudaEventDestroy(slot.begin);
            cudaEventDestroy(slot.end);
        }
        report();
    }
    GpuStageTimer(const GpuStageTimer&) = delete;
    GpuStageTimer& operator=(const GpuStageTimer&) = delete;

    void begin(cudaStream_t stream)
    {
        if (m_lastFrames == 0) return;
        collect(m_slots[m_next]);
        cudaEventRecord(m_slots[m_next].begin, stream);
    }
    void end(cudaStream_t stream)
    {
        if (m_lastFrames == 0) return;
        cudaEventRecord(m_slots[m_next].end, stream);
        m_slots[m_next].used = true;
        m_next = (m_next + 1) % m_slots.size();
    }

private:
    struct Slot
    {
        cudaEvent_t begin = nullptr;
        cudaEvent_t end = nullptr;
        bool used = false;
    };

    void collect(Slot& slot)
    {
        if (!slot.used) return;
        slot.used = false;
        float ms = 0.0f;
        cudaEventSynchronize(slot.end);
        if (cudaEventElapsedTime(&ms, slot.begin, slot.end) == cudaSuccess) m_times.push_back(ms);
    }

    void report()
    {
        // The slots are collected in ring order, so at most the ring size is out of order.
        if (m_times.size() > m_lastFrames) m_times.erase(m_times.begin(), m_times.end() - m_lastFrames);
        if (m_times.empty()) return;
        std::sort(m_times.begin(), m_times.end());
        double sum = 0.0;
        for (float t : m_times) sum += t;
        const size_t n = m_times.size();
        std::printf("[stage] %s frames=%zu median_ms=%.4f mean_ms=%.4f p95_ms=%.4f\n", m_name.c_str(), n,
                    m_times[n / 2], sum / static_cast<double>(n), m_times[(std::min)(n * 95 / 100, n - 1)]);
        std::fflush(stdout);
    }

    std::string m_name;
    size_t m_lastFrames = 0;
    std::array<Slot, 4> m_slots;
    size_t m_next = 0;
    std::vector<float> m_times;
};

#endif // GPU_STAGE_TIMER_H
