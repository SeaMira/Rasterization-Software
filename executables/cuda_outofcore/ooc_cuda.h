/**
 * @file ooc_cuda.h
 * @brief Small RAII wrappers for the CUDA objects of the out-of-core renderer.
 */

#ifndef OOC_CUDA_H
#define OOC_CUDA_H

#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

#include <cuda_runtime.h>

#include "render/profiling_cuda.h"

namespace ooc
{

inline void cudaCheck(cudaError_t error, const char* what)
{
    if (error != cudaSuccess)
        throw std::runtime_error(std::string("[OOC] ") + what + ": " + cudaGetErrorString(error));
}

/** Device array owned by the object. Moves, never copies. */
template <class T>
class DeviceBuffer
{
public:
    DeviceBuffer() = default;
    ~DeviceBuffer() { reset(); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& o) noexcept : m_ptr(std::exchange(o.m_ptr, nullptr)), m_count(std::exchange(o.m_count, 0)) {}
    DeviceBuffer& operator=(DeviceBuffer&& o) noexcept
    {
        if (this != &o) { reset(); m_ptr = std::exchange(o.m_ptr, nullptr); m_count = std::exchange(o.m_count, 0); }
        return *this;
    }

    /** Replaces the allocation. Contents are undefined. At least one element is allocated. */
    void allocate(std::size_t count)
    {
        reset();
        const std::size_t n = count > 0 ? count : 1;
        cudaCheck(cudaMalloc(&m_ptr, n * sizeof(T)), "cudaMalloc");
        m_count = n;
    }

    void reset()
    {
        if (m_ptr) cudaFree(m_ptr);
        m_ptr = nullptr;
        m_count = 0;
    }

    T* get() const { return m_ptr; }
    std::size_t count() const { return m_count; }
    std::size_t bytes() const { return m_count * sizeof(T); }

private:
    T* m_ptr = nullptr;
    std::size_t m_count = 0;
};

/** Page-locked host array owned by the object. */
template <class T>
class PinnedBuffer
{
public:
    PinnedBuffer() = default;
    ~PinnedBuffer() { reset(); }
    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;
    PinnedBuffer(PinnedBuffer&& o) noexcept : m_ptr(std::exchange(o.m_ptr, nullptr)) {}
    PinnedBuffer& operator=(PinnedBuffer&& o) noexcept
    {
        if (this != &o) { reset(); m_ptr = std::exchange(o.m_ptr, nullptr); }
        return *this;
    }

    void allocate(std::size_t count)
    {
        reset();
        cudaCheck(cudaHostAlloc(&m_ptr, (count > 0 ? count : 1) * sizeof(T), cudaHostAllocDefault), "cudaHostAlloc");
    }

    void reset()
    {
        if (m_ptr) cudaFreeHost(m_ptr);
        m_ptr = nullptr;
    }

    T* get() const { return m_ptr; }
    T& operator[](std::size_t i) const { return m_ptr[i]; }

private:
    T* m_ptr = nullptr;
};

class CudaStream
{
public:
    CudaStream() { cudaCheck(cudaStreamCreateWithFlags(&m_stream, cudaStreamNonBlocking), "cudaStreamCreate"); }
    ~CudaStream() { if (m_stream) { cudaStreamSynchronize(m_stream); cudaStreamDestroy(m_stream); } }
    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;

    cudaStream_t get() const { return m_stream; }
    void synchronize() const { cudaCheck(cudaStreamSynchronize(m_stream), "cudaStreamSynchronize"); }

private:
    cudaStream_t m_stream = nullptr;
};

class CudaEvent
{
public:
    CudaEvent() { cudaCheck(cudaEventCreateWithFlags(&m_event, cudaEventDisableTiming), "cudaEventCreate"); }
    ~CudaEvent() { if (m_event) cudaEventDestroy(m_event); }
    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;

    void record(cudaStream_t stream) const { cudaCheck(cudaEventRecord(m_event, stream), "cudaEventRecord"); }
    void synchronize() const { cudaCheck(cudaEventSynchronize(m_event), "cudaEventSynchronize"); }
    /** True once everything recorded before it has finished. Never blocks. */
    bool done() const
    {
        const cudaError_t status = cudaEventQuery(m_event);
        if (status == cudaErrorNotReady) { cudaGetLastError(); return false; }
        cudaCheck(status, "cudaEventQuery");
        return true;
    }

private:
    cudaEvent_t m_event = nullptr;
};

} // namespace ooc

#endif // OOC_CUDA_H
