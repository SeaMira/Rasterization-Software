#include "video.h"

#include <stdexcept>

#ifdef VIEWER_WITH_VIDEO

#include <array>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <utility>

#include <windows.h>

#include <cuda.h>
#include <cudaGL.h>
#include <nvEncodeAPI.h>

namespace viewer
{

namespace
{

double nowMs()
{
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void cuda(CUresult result, const char* what)
{
    if (result == CUDA_SUCCESS) return;
    const char* name = nullptr;
    cuGetErrorName(result, &name);
    throw std::runtime_error(std::string("Video, ") + what + ": " + (name ? name : "error de CUDA"));
}

void nvenc(NVENCSTATUS result, const char* what)
{
    if (result != NV_ENC_SUCCESS) throw std::runtime_error(std::string("Video, ") + what + ": error " + std::to_string(result) + " de NVENC");
}

/** Makes the CUDA context current while it lives. */
struct Inside
{
    explicit Inside(CUcontext context) { cuda(cuCtxPushCurrent(context), "contexto"); }
    ~Inside()
    {
        CUcontext before;
        cuCtxPopCurrent(&before);
    }
};

constexpr size_t kSlots = 3;  // one that is copied, one that waits and one that is compressed

}  // namespace

struct PhoneVideo::State
{
    struct Slot
    {
        CUdeviceptr pixels = 0;
        CUevent copied = nullptr;
        NV_ENC_REGISTERED_PTR input = nullptr;
        NV_ENC_OUTPUT_PTR output = nullptr;
        Order order;
        double started = 0.0;
    };

    int most = 0;
    std::function<void(Frame)> give;

    CUdevice device = 0;
    CUcontext context = nullptr;
    CUstream stream = nullptr;
    size_t pitch = 0;
    std::array<Slot, kSlots> slots;

    HMODULE library = nullptr;
    NV_ENCODE_API_FUNCTION_LIST api{};
    void* encoder = nullptr;
    NV_ENC_INITIALIZE_PARAMS setup{};
    NV_ENC_CONFIG config{};
    Order current;  // what the encoder is set to

    GLuint from = 0, to = 0, scaled = 0;
    int scaledWidth = 0, scaledHeight = 0;
    CUgraphicsResource shared = nullptr;

    mutable std::mutex mutex;
    std::condition_variable wake;
    bool stopping = false;
    std::string problem;
    std::deque<size_t> waiting, idle;
    std::thread thread;

    void open()
    {
        unsigned count = 0;
        cuda(cuInit(0), "CUDA");
        cuda(cuGLGetDevices(&count, &device, 1, CU_GL_DEVICE_LIST_ALL), "tarjeta");
        cuda(cuDevicePrimaryCtxRetain(&context, device), "contexto");
        Inside inside(context);
        cuda(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "cola");

        library = LoadLibraryExW(L"nvEncodeAPI64.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!library) throw std::runtime_error("Video: el controlador de la tarjeta no trae NVENC.");
        const auto create =
            reinterpret_cast<NVENCSTATUS(NVENCAPI*)(NV_ENCODE_API_FUNCTION_LIST*)>(GetProcAddress(library, "NvEncodeAPICreateInstance"));
        if (!create) throw std::runtime_error("Video: NVENC está incompleto.");
        api.version = NV_ENCODE_API_FUNCTION_LIST_VER;
        nvenc(create(&api), "el controlador es más antiguo que el programa");

        NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS session{};
        session.version = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER;
        session.deviceType = NV_ENC_DEVICE_TYPE_CUDA;
        session.device = context;
        session.apiVersion = NVENCAPI_VERSION;
        nvenc(api.nvEncOpenEncodeSessionEx(&session, &encoder), "abrir");

        NV_ENC_PRESET_CONFIG preset{};
        preset.version = NV_ENC_PRESET_CONFIG_VER;
        preset.presetCfg.version = NV_ENC_CONFIG_VER;
        nvenc(api.nvEncGetEncodePresetConfigEx(encoder, NV_ENC_CODEC_H264_GUID, NV_ENC_PRESET_P3_GUID, NV_ENC_TUNING_INFO_ULTRA_LOW_LATENCY, &preset),
              "ajustes");
        config = preset.presetCfg;
        config.version = NV_ENC_CONFIG_VER;
        config.profileGUID = NV_ENC_H264_PROFILE_BASELINE_GUID;
        config.gopLength = NVENC_INFINITE_GOPLENGTH;  // a complete image only when the phone asks for it
        config.frameIntervalP = 1;
        config.rcParams.rateControlMode = NV_ENC_PARAMS_RC_CBR;
        config.rcParams.zeroReorderDelay = 1;
        config.rcParams.enableAQ = 0;  // it takes bits from where there is detail, and here the detail is the atoms
        NV_ENC_CONFIG_H264& h264 = config.encodeCodecConfig.h264Config;
        h264.idrPeriod = NVENC_INFINITE_GOPLENGTH;
        h264.repeatSPSPPS = 1;
        h264.level = NV_ENC_LEVEL_AUTOSELECT;
        NV_ENC_CONFIG_H264_VUI_PARAMETERS& color = h264.h264VUIParameters;
        color.videoSignalTypePresentFlag = 1;
        color.videoFormat = NV_ENC_VUI_VIDEO_FORMAT_UNSPECIFIED;
        color.colourDescriptionPresentFlag = 1;
        color.colourPrimaries = NV_ENC_VUI_COLOR_PRIMARIES_BT709;
        color.transferCharacteristics = NV_ENC_VUI_TRANSFER_CHARACTERISTIC_BT709;
        color.colourMatrix = NV_ENC_VUI_MATRIX_COEFFS_BT709;
        color.bitstreamRestrictionFlag = 1;  // no image waits for a later one

        setup.version = NV_ENC_INITIALIZE_PARAMS_VER;
        setup.encodeGUID = NV_ENC_CODEC_H264_GUID;
        setup.presetGUID = NV_ENC_PRESET_P3_GUID;
        setup.tuningInfo = NV_ENC_TUNING_INFO_ULTRA_LOW_LATENCY;
        setup.enablePTD = 1;
        setup.maxEncodeWidth = setup.maxEncodeHeight = static_cast<uint32_t>(most);
        setup.encodeConfig = &config;
        current.width = current.height = most;
        apply(current);
        nvenc(api.nvEncInitializeEncoder(encoder, &setup), "iniciar");

        const auto side = static_cast<size_t>(most);
        for (Slot& slot : slots)
        {
            cuda(cuMemAllocPitch(&slot.pixels, &pitch, side * 4, side, 16), "memoria");
            cuda(cuEventCreate(&slot.copied, CU_EVENT_BLOCKING_SYNC | CU_EVENT_DISABLE_TIMING), "aviso");
            NV_ENC_CREATE_BITSTREAM_BUFFER output{};
            output.version = NV_ENC_CREATE_BITSTREAM_BUFFER_VER;
            nvenc(api.nvEncCreateBitstreamBuffer(encoder, &output), "salida");
            slot.output = output.bitstreamBuffer;
        }
        for (size_t i = 0; i < kSlots; ++i) idle.push_back(i);
        glCreateFramebuffers(1, &from);
        glCreateFramebuffers(1, &to);
    }

    /** Writes in `setup` and `config` what an order asks. */
    void apply(const Order& order)
    {
        setup.encodeWidth = setup.darWidth = static_cast<uint32_t>(order.width);
        setup.encodeHeight = setup.darHeight = static_cast<uint32_t>(order.height);
        setup.frameRateNum = static_cast<uint32_t>(order.framesPerSecond);
        setup.frameRateDen = 1;
        config.rcParams.averageBitRate = config.rcParams.maxBitRate = static_cast<uint32_t>(order.kbps) * 1000u;
        // The size of one image: a large one would wait in the network.
        config.rcParams.vbvBufferSize = config.rcParams.vbvInitialDelay = config.rcParams.averageBitRate / setup.frameRateNum;
    }

    /** The inputs know their size: with another one they are made again. */
    void forgetInputs()
    {
        for (Slot& slot : slots)
            if (slot.input) api.nvEncUnregisterResource(encoder, std::exchange(slot.input, nullptr));
    }

    void close()
    {
        if (thread.joinable())
        {
            {
                std::lock_guard lock(mutex);
                stopping = true;
            }
            wake.notify_all();
            thread.join();
        }
        if (context)
        {
            cuCtxPushCurrent(context);
            if (stream) cuStreamSynchronize(stream);
            if (shared) cuGraphicsUnregisterResource(shared);
            if (encoder)
            {
                forgetInputs();
                for (Slot& slot : slots)
                    if (slot.output) api.nvEncDestroyBitstreamBuffer(encoder, slot.output);
                api.nvEncDestroyEncoder(encoder);
            }
            for (Slot& slot : slots)
            {
                if (slot.pixels) cuMemFree(slot.pixels);
                if (slot.copied) cuEventDestroy(slot.copied);
            }
            if (stream) cuStreamDestroy(stream);
            CUcontext before;
            cuCtxPopCurrent(&before);
            cuDevicePrimaryCtxRelease(device);
        }
        if (library) FreeLibrary(library);
        glDeleteFramebuffers(1, &from);
        glDeleteFramebuffers(1, &to);
        glDeleteTextures(1, &scaled);
    }

    void copy(GLuint texture, int width, int height, Slot& slot)
    {
        const Order& order = slot.order;
        if (order.width != scaledWidth || order.height != scaledHeight)
        {
            if (shared) cuda(cuGraphicsUnregisterResource(std::exchange(shared, nullptr)), "textura");
            glDeleteTextures(1, &scaled);
            glCreateTextures(GL_TEXTURE_2D, 1, &scaled);
            glTextureStorage2D(scaled, 1, GL_RGBA8, order.width, order.height);
            glNamedFramebufferTexture(to, GL_COLOR_ATTACHMENT0, scaled, 0);
            scaledWidth = scaledHeight = 0;  // if the next line fails, all is made again
            cuda(cuGraphicsGLRegisterImage(&shared, scaled, GL_TEXTURE_2D, CU_GRAPHICS_REGISTER_FLAGS_READ_ONLY), "textura");
            scaledWidth = order.width;
            scaledHeight = order.height;
        }
        glNamedFramebufferTexture(from, GL_COLOR_ATTACHMENT0, texture, 0);
        glDisable(GL_SCISSOR_TEST);
        // Upside down on purpose: a video starts at the top.
        glBlitNamedFramebuffer(from, to, 0, 0, width, height, 0, order.height, order.width, 0, GL_COLOR_BUFFER_BIT, GL_LINEAR);
        glNamedFramebufferTexture(from, GL_COLOR_ATTACHMENT0, 0, 0);  // the session may delete it

        cuda(cuGraphicsMapResources(1, &shared, stream), "tomar la imagen");
        CUDA_MEMCPY2D rows{};
        CUresult copied = cuGraphicsSubResourceGetMappedArray(&rows.srcArray, shared, 0, 0);
        rows.srcMemoryType = CU_MEMORYTYPE_ARRAY;
        rows.dstMemoryType = CU_MEMORYTYPE_DEVICE;
        rows.dstDevice = slot.pixels;
        rows.dstPitch = pitch;
        rows.WidthInBytes = static_cast<size_t>(order.width) * 4;
        rows.Height = static_cast<size_t>(order.height);
        if (copied == CUDA_SUCCESS) copied = cuMemcpy2DAsync(&rows, stream);
        cuda(cuGraphicsUnmapResources(1, &shared, stream), "soltar la imagen");
        cuda(copied, "copiar");
        cuda(cuEventRecord(slot.copied, stream), "aviso");
    }

    Frame encode(Slot& slot)
    {
        Frame frame;
        frame.order = slot.order;
        const Order& order = slot.order;
        cuda(cuEventSynchronize(slot.copied), "esperar");
        const double ready = nowMs();
        frame.waitMs = ready - slot.started;

        const bool resized = order.width != current.width || order.height != current.height;
        if (resized || order.kbps != current.kbps || order.framesPerSecond != current.framesPerSecond)
        {
            if (resized) forgetInputs();
            apply(order);
            NV_ENC_RECONFIGURE_PARAMS change{};
            change.version = NV_ENC_RECONFIGURE_PARAMS_VER;
            change.reInitEncodeParams = setup;
            change.resetEncoder = change.forceIDR = resized;
            nvenc(api.nvEncReconfigureEncoder(encoder, &change), "cambiar");
            current = order;
        }
        if (!slot.input)
        {
            NV_ENC_REGISTER_RESOURCE input{};
            input.version = NV_ENC_REGISTER_RESOURCE_VER;
            input.resourceType = NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
            input.width = static_cast<uint32_t>(order.width);
            input.height = static_cast<uint32_t>(order.height);
            input.pitch = static_cast<uint32_t>(pitch);
            input.resourceToRegister = reinterpret_cast<void*>(slot.pixels);
            input.bufferFormat = NV_ENC_BUFFER_FORMAT_ABGR;  // red is the first byte
            input.bufferUsage = NV_ENC_INPUT_IMAGE;
            nvenc(api.nvEncRegisterResource(encoder, &input), "entrada");
            slot.input = input.registeredResource;
        }
        NV_ENC_MAP_INPUT_RESOURCE mapped{};
        mapped.version = NV_ENC_MAP_INPUT_RESOURCE_VER;
        mapped.registeredResource = slot.input;
        nvenc(api.nvEncMapInputResource(encoder, &mapped), "entrada");

        NV_ENC_PIC_PARAMS picture{};
        picture.version = NV_ENC_PIC_PARAMS_VER;
        picture.inputWidth = static_cast<uint32_t>(order.width);
        picture.inputHeight = static_cast<uint32_t>(order.height);
        picture.inputPitch = static_cast<uint32_t>(pitch);
        picture.inputBuffer = mapped.mappedResource;
        picture.bufferFmt = mapped.mappedBufferFmt;
        picture.outputBitstream = slot.output;
        picture.pictureStruct = NV_ENC_PIC_STRUCT_FRAME;
        picture.inputTimeStamp = order.time;
        if (order.key) picture.encodePicFlags = NV_ENC_PIC_FLAG_FORCEIDR | NV_ENC_PIC_FLAG_OUTPUT_SPSPPS;
        NVENCSTATUS result = api.nvEncEncodePicture(encoder, &picture);
        if (result == NV_ENC_SUCCESS)
        {
            NV_ENC_LOCK_BITSTREAM output{};
            output.version = NV_ENC_LOCK_BITSTREAM_VER;
            output.outputBitstream = slot.output;
            result = api.nvEncLockBitstream(encoder, &output);  // waits for the circuit
            if (result == NV_ENC_SUCCESS)
            {
                frame.h264.assign(static_cast<const char*>(output.bitstreamBufferPtr), output.bitstreamSizeInBytes);
                api.nvEncUnlockBitstream(encoder, slot.output);
            }
        }
        api.nvEncUnmapInputResource(encoder, mapped.mappedResource);
        nvenc(result, "comprimir");
        frame.encodeMs = nowMs() - ready;
        return frame;
    }

    void run()
    {
        std::unique_lock lock(mutex);
        while (true)
        {
            wake.wait(lock, [&] { return stopping || !waiting.empty(); });
            if (stopping) return;
            const size_t index = waiting.front();
            waiting.pop_front();
            lock.unlock();
            std::string wrong;
            try
            {
                Inside inside(context);
                give(encode(slots[index]));
            }
            catch (const std::exception& e)
            {
                wrong = e.what();
            }
            lock.lock();
            idle.push_back(index);
            if (wrong.empty()) continue;
            problem = wrong;
            return;
        }
    }
};

PhoneVideo::PhoneVideo(int most, std::function<void(Frame)> give) : m_state(std::make_unique<State>())
{
    m_state->most = most;
    m_state->give = std::move(give);
    try
    {
        m_state->open();
    }
    catch (...)
    {
        m_state->close();
        throw;
    }
    m_state->thread = std::thread([state = m_state.get()] { state->run(); });
}

PhoneVideo::~PhoneVideo()
{
    m_state->close();
}

int PhoneVideo::most() const
{
    return m_state->most;
}

bool PhoneVideo::busy() const
{
    std::lock_guard lock(m_state->mutex);
    return !m_state->waiting.empty() || m_state->idle.empty();
}

std::string PhoneVideo::problem() const
{
    std::lock_guard lock(m_state->mutex);
    return m_state->problem;
}

void PhoneVideo::start(GLuint texture, int width, int height, const Order& order)
{
    State& s = *m_state;
    size_t index;
    {
        std::lock_guard lock(s.mutex);
        if (s.idle.empty() || !texture) return;
        index = s.idle.front();
        s.idle.pop_front();
    }
    State::Slot& slot = s.slots[index];
    slot.order = order;
    slot.started = nowMs();
    try
    {
        Inside inside(s.context);
        s.copy(texture, width, height, slot);
    }
    catch (...)
    {
        std::lock_guard lock(s.mutex);
        s.idle.push_back(index);
        throw;
    }
    {
        std::lock_guard lock(s.mutex);
        s.waiting.push_back(index);
    }
    s.wake.notify_all();
}

}  // namespace viewer

#else

namespace viewer
{

struct PhoneVideo::State {};
PhoneVideo::PhoneVideo(int, std::function<void(Frame)>) { throw std::runtime_error("Este programa se compiló sin video."); }
PhoneVideo::~PhoneVideo() = default;
int PhoneVideo::most() const { return 0; }
bool PhoneVideo::busy() const { return true; }
std::string PhoneVideo::problem() const { return {}; }
void PhoneVideo::start(GLuint, int, int, const Order&) {}

}  // namespace viewer

#endif
