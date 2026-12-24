#include "images.h"

#include <cstdlib>
#include <cstring>
#include <utility>

#ifdef _WIN32
#include <windows.h>
#include <wincodec.h>
#include <wrl/client.h>
#endif

namespace viewer
{

namespace
{

size_t rowBytes(int width)
{
    return (static_cast<size_t>(width) * 3 + 3) / 4 * 4;
}

/** Enough different pixels to be worth sending again: some versions change a few from one frame to the next. */
bool looksDifferent(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b)
{
    if (a.size() != b.size()) return true;
    int different = 0;
    for (size_t i = 0; i < a.size(); ++i)
        if (std::abs(a[i] - b[i]) > 24 && ++different > 60) return true;
    return false;
}

#ifdef _WIN32
/** The JPEG compressor of Windows, so that no other library is needed. Empty if it fails. */
std::string jpegOf(IWICImagingFactory* factory, std::vector<uint8_t>& pixels, int width, int height, float quality, bool fullColor)
{
    using Microsoft::WRL::ComPtr;
    ComPtr<IStream> stream;
    ComPtr<IWICBitmapEncoder> encoder;
    ComPtr<IWICBitmapFrameEncode> frame;
    ComPtr<IPropertyBag2> options;
    WICPixelFormatGUID format = GUID_WICPixelFormat24bppBGR;
    const auto set = [&](const wchar_t* name, VARIANT value) {
        PROPBAG2 property{};
        property.pstrName = const_cast<wchar_t*>(name);
        return options->Write(1, &property, &value);
    };
    VARIANT level{}, sampling{};
    level.vt = VT_R4;
    level.fltVal = quality;
    sampling.vt = VT_UI1;
    sampling.bVal = static_cast<BYTE>(fullColor ? WICJpegYCrCbSubsampling444 : WICJpegYCrCbSubsampling420);
    if (FAILED(CreateStreamOnHGlobal(nullptr, TRUE, &stream)) ||
        FAILED(factory->CreateEncoder(GUID_ContainerFormatJpeg, nullptr, &encoder)) ||
        FAILED(encoder->Initialize(stream.Get(), WICBitmapEncoderNoCache)) ||
        FAILED(encoder->CreateNewFrame(&frame, &options)) || FAILED(set(L"ImageQuality", level)) ||
        FAILED(set(L"JpegYCrCbSubsampling", sampling)) || FAILED(frame->Initialize(options.Get())) ||
        FAILED(frame->SetSize(static_cast<UINT>(width), static_cast<UINT>(height))) || FAILED(frame->SetPixelFormat(&format)) ||
        !IsEqualGUID(format, GUID_WICPixelFormat24bppBGR) ||
        FAILED(frame->WritePixels(static_cast<UINT>(height), static_cast<UINT>(rowBytes(width)), static_cast<UINT>(pixels.size()), pixels.data())) ||
        FAILED(frame->Commit()) || FAILED(encoder->Commit()))
        return {};
    STATSTG size{};
    HGLOBAL memory = nullptr;
    if (FAILED(stream->Stat(&size, STATFLAG_NONAME)) || FAILED(GetHGlobalFromStream(stream.Get(), &memory))) return {};
    std::string jpeg;
    if (const void* data = GlobalLock(memory))
    {
        jpeg.assign(static_cast<const char*>(data), static_cast<size_t>(size.cbSize.QuadPart));
        GlobalUnlock(memory);
    }
    return jpeg;
}
#endif

}  // namespace

PhoneImages::PhoneImages(std::function<void(Result)> give) : m_give(std::move(give))
{
    glCreateFramebuffers(1, &m_from);
    glCreateFramebuffers(1, &m_to);
    m_thread = std::thread([this] { compress(); });
}

PhoneImages::~PhoneImages()
{
    {
        std::lock_guard lock(m_mutex);
        m_stopping = true;
    }
    m_wake.notify_all();
    m_thread.join();
    if (m_ready) glDeleteSync(m_ready);
    glDeleteFramebuffers(1, &m_from);
    glDeleteFramebuffers(1, &m_to);
    glDeleteTextures(1, &m_small);
    glDeleteBuffers(1, &m_buffer);
}

void PhoneImages::start(GLuint texture, int width, int height, const Order& order)
{
    if (m_ready || !texture || order.width <= 0 || order.height <= 0) return;
    if (order.width != m_smallWidth || order.height != m_smallHeight)
    {
        glDeleteTextures(1, &m_small);
        glCreateTextures(GL_TEXTURE_2D, 1, &m_small);
        glTextureStorage2D(m_small, 1, GL_RGB8, order.width, order.height);
        glNamedFramebufferTexture(m_to, GL_COLOR_ATTACHMENT0, m_small, 0);
        glDeleteBuffers(1, &m_buffer);
        glCreateBuffers(1, &m_buffer);
        glNamedBufferStorage(m_buffer, static_cast<GLsizeiptr>(rowBytes(order.width) * order.height), nullptr, GL_MAP_READ_BIT);
        m_smallWidth = order.width;
        m_smallHeight = order.height;
    }
    glNamedFramebufferTexture(m_from, GL_COLOR_ATTACHMENT0, texture, 0);
    glDisable(GL_SCISSOR_TEST);
    // Upside down on purpose: JPEG starts at the top.
    glBlitNamedFramebuffer(m_from, m_to, 0, 0, width, height, 0, order.height, order.width, 0, GL_COLOR_BUFFER_BIT, GL_LINEAR);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, m_to);
    glReadBuffer(GL_COLOR_ATTACHMENT0);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, m_buffer);
    glPixelStorei(GL_PACK_ALIGNMENT, 4);
    glReadPixels(0, 0, order.width, order.height, GL_BGR, GL_UNSIGNED_BYTE, nullptr);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
    glNamedFramebufferTexture(m_from, GL_COLOR_ATTACHMENT0, 0, 0);  // the session may delete it
    m_ready = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    glFlush();
    m_order = order;
}

bool PhoneImages::busy()
{
    if (m_ready) return true;
    std::lock_guard lock(m_mutex);
    return m_waiting.has_value();
}

void PhoneImages::collect()
{
    if (!m_ready) return;
    std::unique_lock lock(m_mutex);
    if (m_waiting) return;  // the other thread is late: the copy stays in the card
    const GLenum state = glClientWaitSync(m_ready, 0, 0);
    if (state != GL_ALREADY_SIGNALED && state != GL_CONDITION_SATISFIED) return;
    Work work{m_order, std::move(m_spare)};
    lock.unlock();

    glDeleteSync(m_ready);
    m_ready = nullptr;
    const size_t bytes = rowBytes(m_smallWidth) * static_cast<size_t>(m_smallHeight);
    const void* data = glMapNamedBufferRange(m_buffer, 0, static_cast<GLsizeiptr>(bytes), GL_MAP_READ_BIT);
    if (!data) return;
    work.pixels.resize(bytes);
    std::memcpy(work.pixels.data(), data, bytes);
    glUnmapNamedBuffer(m_buffer);

    lock.lock();
    m_waiting = std::move(work);
    m_wake.notify_all();
}

void PhoneImages::compress()
{
#ifdef _WIN32
    CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    Microsoft::WRL::ComPtr<IWICImagingFactory> factory;
    CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&factory));
#endif
    std::unique_lock lock(m_mutex);
    while (true)
    {
        m_wake.wait(lock, [&] { return m_stopping || m_waiting; });
        if (m_stopping) break;
        Work work = std::move(*m_waiting);
        m_waiting.reset();
        lock.unlock();

        const Order& order = work.order;
        Result result;
        result.changed = !order.onlyIfChanged || looksDifferent(work.pixels, m_lastSharp);
        if (result.changed)
        {
#ifdef _WIN32
            if (factory) result.image.jpeg = jpegOf(factory.Get(), work.pixels, order.width, order.height, order.quality, order.sharp);
#endif
            result.image.width = order.width;
            result.image.height = order.height;
            result.image.gesture = order.gesture;
            result.image.sharp = order.sharp;
            result.image.window = order.window;
        }
        // Only the ones that go out: small changes add up until they are seen.
        if (order.sharp && result.changed) m_lastSharp.swap(work.pixels);
        m_give(std::move(result));
        lock.lock();
        m_spare = std::move(work.pixels);
    }
    lock.unlock();
#ifdef _WIN32
    factory.Reset();
    CoUninitialize();
#endif
}

}  // namespace viewer
