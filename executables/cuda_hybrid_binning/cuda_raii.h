/**
 * @file cuda_raii.h
 * @brief Owners for the CUDA and GL objects of the hybrid binning renderer.
 *
 * Each one releases its object in the destructor, so an exception while building the
 * renderer or a scene never leaks. They are movable and not copyable.
 */

#ifndef HYBRID_BINNING_CUDA_RAII_H
#define HYBRID_BINNING_CUDA_RAII_H

#include <cstddef>
#include <utility>

#include <glad/glad.h>
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>

#include "render/profiling_cuda.h"
#include "utils/parallel/cuda_checks.h"

namespace hybrid
{

class CudaStream
{
public:
    CudaStream() { CUDA_CHECK(cudaStreamCreate(&m_stream)); }
    ~CudaStream() { if (m_stream) cudaStreamDestroy(m_stream); }
    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;
    cudaStream_t get() const { return m_stream; }

private:
    cudaStream_t m_stream = nullptr;
};

class CudaEvent
{
public:
    CudaEvent() { CUDA_CHECK(cudaEventCreateWithFlags(&m_event, cudaEventDisableTiming)); }
    ~CudaEvent() { if (m_event) cudaEventDestroy(m_event); }
    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;
    cudaEvent_t get() const { return m_event; }

private:
    cudaEvent_t m_event = nullptr;
};

/** Device memory of @c count elements. */
template <typename T>
class DeviceBuffer
{
public:
    DeviceBuffer() = default;
    ~DeviceBuffer() { reset(); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& other) noexcept { swap(other); }
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept { reset(); swap(other); return *this; }

    /** Replaces the allocation; the old one must not be in use by queued work. */
    void allocate(size_t count)
    {
        reset();
        if (count == 0) return;
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&m_ptr), count * sizeof(T)));
        m_count = count;
    }
    void reset() { if (m_ptr) cudaFree(m_ptr); m_ptr = nullptr; m_count = 0; }
    T* get() const { return m_ptr; }
    size_t size() const { return m_count; }

private:
    void swap(DeviceBuffer& other) { std::swap(m_ptr, other.m_ptr); std::swap(m_count, other.m_count); }
    T* m_ptr = nullptr;
    size_t m_count = 0;
};

/** Page-locked host memory, the source of truly asynchronous uploads. */
template <typename T>
class PinnedBuffer
{
public:
    PinnedBuffer() = default;
    ~PinnedBuffer() { reset(); }
    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;

    void allocate(size_t count)
    {
        reset();
        if (count == 0) return;
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&m_ptr), count * sizeof(T), cudaHostAllocDefault));
        m_count = count;
    }
    void reset() { if (m_ptr) cudaFreeHost(m_ptr); m_ptr = nullptr; m_count = 0; }
    T* get() const { return m_ptr; }
    size_t size() const { return m_count; }

private:
    T* m_ptr = nullptr;
    size_t m_count = 0;
};

/**
 * A GL_TEXTURE_2D that CUDA can write through a surface object. The texture stays
 * registered for its whole life; it is mapped only around the work that needs it.
 */
class SharedTexture
{
public:
    SharedTexture() = default;
    ~SharedTexture() { destroy(); }
    SharedTexture(const SharedTexture&) = delete;
    SharedTexture& operator=(const SharedTexture&) = delete;

    void create(GLenum internalFormat, int width, int height)
    {
        destroy();
        glCreateTextures(GL_TEXTURE_2D, 1, &m_texture);
        glTextureStorage2D(m_texture, 1, internalFormat, width, height);
        glTextureParameteri(m_texture, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTextureParameteri(m_texture, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTextureParameteri(m_texture, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTextureParameteri(m_texture, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        const cudaError_t error = cudaGraphicsGLRegisterImage(&m_resource, m_texture, GL_TEXTURE_2D,
                                                              cudaGraphicsRegisterFlagsSurfaceLoadStore);
        if (error != cudaSuccess) {
            destroy();
            CUDA_CHECK(error);
        }
    }

    void destroy()
    {
        if (m_resource) cudaGraphicsUnregisterResource(m_resource);
        m_resource = nullptr;
        if (m_texture) glDeleteTextures(1, &m_texture);
        m_texture = 0;
    }

    GLuint id() const { return m_texture; }
    cudaGraphicsResource_t resource() const { return m_resource; }

private:
    GLuint m_texture = 0;
    cudaGraphicsResource_t m_resource = nullptr;
};

class GlFramebuffer
{
public:
    GlFramebuffer() = default;
    ~GlFramebuffer() { destroy(); }
    GlFramebuffer(const GlFramebuffer&) = delete;
    GlFramebuffer& operator=(const GlFramebuffer&) = delete;

    /** Creates a framebuffer with @p colorTexture as its only attachment. */
    void create(GLuint colorTexture)
    {
        destroy();
        glCreateFramebuffers(1, &m_fbo);
        glNamedFramebufferTexture(m_fbo, GL_COLOR_ATTACHMENT0, colorTexture, 0);
    }
    void destroy() { if (m_fbo) glDeleteFramebuffers(1, &m_fbo); m_fbo = 0; }
    GLuint id() const { return m_fbo; }

private:
    GLuint m_fbo = 0;
};

}  // namespace hybrid

#endif
