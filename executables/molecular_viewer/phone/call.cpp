#include "call.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <mutex>
#include <random>
#include <stdexcept>
#include <utility>

#ifdef VIEWER_WITH_VIDEO
#include <rtc/rtc.h>
#endif

namespace viewer
{

#ifdef VIEWER_WITH_VIDEO

namespace
{

constexpr int kPayload = 102, kPlayoutDelay = 5;
constexpr size_t kMaxGesture = 1024, kMaxAnswer = 32 * 1024;

void must(int result, const char* what)
{
    if (result < 0) throw std::runtime_error(std::string("Video: ") + what);
}

double now()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

}  // namespace

// The C functions of the library and not the C++ ones: those need the same compiler options on both sides.
struct PhoneCall::State
{
    int connection = -1, track = -1, channel = -1;
    std::atomic<bool> trackOpen{false}, over{false}, key{true};
    std::atomic<unsigned> estimate{0};

    std::mutex mutex;
    std::string offer;
    std::vector<Message> messages;
    RateLimit gestures{150.0, 150.0};

    static State& of(void* pointer) { return *static_cast<State*>(pointer); }

    void gathered(int id)
    {
        char text[16384];
        if (rtcGetLocalDescription(id, text, sizeof text) <= 0) return;
        std::lock_guard lock(mutex);
        offer = text;
    }

    /** Only gestures come this way. The rest needs the connection that loses nothing. */
    void heard(const char* data, int size)
    {
        // The library marks a text with a negative size, and it ends in zero.
        if (size >= 0 || static_cast<size_t>(-size) > kMaxGesture) return;
        std::lock_guard lock(mutex);
        if (!gestures.allow(now()) || messages.size() > 500) return;
        try
        {
            Message message = parseMessage(data);
            if (message["type"] == "gesture") messages.push_back(std::move(message));
        }
        catch (const std::exception&)  // the next one comes soon
        {
        }
    }

    void close()
    {
        // Each one waits until its functions of below are not running.
        if (channel >= 0) rtcDelete(channel);
        if (track >= 0) rtcDelete(track);
        if (connection >= 0) rtcDeletePeerConnection(connection);
    }

    void open(const std::string& address)
    {
        rtcConfiguration configuration{};
        configuration.bindAddress = address.c_str();
        configuration.disableAutoNegotiation = true;
        configuration.forceMediaTransport = true;
        configuration.mtu = 1200;  // Tailscale carries at most 1280 bytes
        connection = rtcCreatePeerConnection(&configuration);
        must(connection, "no se pudo crear la conexión");
        rtcSetUserPointer(connection, this);
        rtcSetStateChangeCallback(connection, [](int, rtcState state, void* p) {
            if (state == RTC_FAILED || state == RTC_CLOSED || state == RTC_DISCONNECTED) of(p).over = true;
        });
        rtcSetGatheringStateChangeCallback(connection, [](int id, rtcGatheringState state, void* p) {
            if (state == RTC_GATHERING_COMPLETE) of(p).gathered(id);
        });

        // H.264 baseline, that every phone decodes with its own circuit. The "playout delay" of zero asks the
        // browser to show each image as soon as it arrives.
        const uint32_t source = std::random_device{}() | 1u;
        const std::string id = std::to_string(source), payload = std::to_string(kPayload);
        const std::string media =
            "video 9 UDP/TLS/RTP/SAVPF " + payload + "\r\na=mid:video\r\na=sendonly\r\na=rtcp-mux\r\n"
            "a=rtpmap:" + payload + " H264/90000\r\n"
            "a=fmtp:" + payload + " level-asymmetry-allowed=1;packetization-mode=1;profile-level-id=42e034\r\n"
            "a=rtcp-fb:" + payload + " nack\r\na=rtcp-fb:" + payload + " nack pli\r\na=rtcp-fb:" + payload + " goog-remb\r\n"
            "a=extmap:" + std::to_string(kPlayoutDelay) + " http://www.webrtc.org/experiments/rtp-hdrext/playout-delay\r\n"
            "a=ssrc:" + id + " cname:viewer\r\na=ssrc:" + id + " msid:viewer image\r\n";
        track = rtcAddTrack(connection, media.c_str());
        must(track, "no se pudo crear la imagen");
        rtcSetUserPointer(track, this);
        rtcPacketizerInit packets{};
        packets.ssrc = source;
        packets.cname = "viewer";
        packets.payloadType = kPayload;
        packets.clockRate = 90000;
        packets.sequenceNumber = static_cast<uint16_t>(std::random_device{}() & 0x7FFF);
        packets.maxFragmentSize = 1100;
        packets.nalSeparator = RTC_NAL_SEPARATOR_START_SEQUENCE;
        packets.playoutDelayId = kPlayoutDelay;
        must(rtcSetH264Packetizer(track, &packets), "paquetes");
        must(rtcChainRtcpSrReporter(track), "informes");
        must(rtcChainRtcpNackResponder(track, 2048), "reenvíos");
        must(rtcChainPliHandler(track, [](int, void* p) { of(p).key = true; }), "imagen completa");
        must(rtcChainRembHandler(track, [](int, unsigned bits, void* p) { of(p).estimate = bits; }), "estimación");
        rtcSetOpenCallback(track, [](int, void* p) { of(p).trackOpen = true; });
        rtcSetClosedCallback(track, [](int, void* p) { of(p).trackOpen = false; });

        rtcDataChannelInit options{};
        options.reliability.unordered = true;
        options.reliability.unreliable = true;  // each gesture says everything: an old one is of no use
        channel = rtcCreateDataChannelEx(connection, "now", &options);
        must(channel, "no se pudo crear el canal");
        rtcSetUserPointer(channel, this);
        rtcSetMessageCallback(channel, [](int, const char* data, int size, void* p) { of(p).heard(data, size); });
        must(rtcSetLocalDescription(connection, "offer"), "no se pudo preparar la conexión");
    }
};

bool PhoneCall::possible()
{
    return true;
}

PhoneCall::PhoneCall(const std::string& address) : m_state(std::make_unique<State>())
{
    try
    {
        m_state->open(address);
    }
    catch (...)
    {
        m_state->close();
        throw;
    }
}

PhoneCall::~PhoneCall()
{
    m_state->close();
}

std::string PhoneCall::takeOffer()
{
    std::lock_guard lock(m_state->mutex);
    return std::exchange(m_state->offer, {});
}

void PhoneCall::answer(const std::string& sdp)
{
    if (sdp.size() > kMaxAnswer) throw std::runtime_error("Video: respuesta demasiado larga");
    // Without the addresses: the phone calls here, and this computer never calls where a message says.
    std::string kept;
    for (size_t at = 0; at < sdp.size();)
    {
        const size_t end = std::min(sdp.find('\n', at), sdp.size() - 1) + 1;
        if (sdp.compare(at, 12, "a=candidate:") != 0) kept.append(sdp, at, end - at);
        at = end;
    }
    must(rtcSetRemoteDescription(m_state->connection, kept.c_str(), "answer"), "no se entiende la respuesta del navegador");
}

bool PhoneCall::open() const
{
    return m_state->trackOpen && !m_state->over;
}

bool PhoneCall::ended() const
{
    return m_state->over;
}

void PhoneCall::sendFrame(const std::string& h264, uint32_t time, uint32_t gesture)
{
    if (!open()) return;
    // Before the image, so that the page already knows it when the image is shown.
    const std::string about = "{\"type\":\"frame\",\"time\":" + std::to_string(time) + ",\"gesture\":" + std::to_string(gesture) + "}";
    if (rtcIsOpen(m_state->channel)) rtcSendMessage(m_state->channel, about.c_str(), -1);
    rtcSetTrackRtpTimestamp(m_state->track, time);
    rtcSendMessage(m_state->track, h264.data(), static_cast<int>(h264.size()));
}

bool PhoneCall::takeKeyRequest()
{
    return m_state->key.exchange(false);
}

double PhoneCall::takeEstimate()
{
    return m_state->estimate.exchange(0) / 1000.0;
}

std::vector<Message> PhoneCall::take()
{
    std::lock_guard lock(m_state->mutex);
    return std::exchange(m_state->messages, {});
}

#else

struct PhoneCall::State {};
bool PhoneCall::possible() { return false; }
PhoneCall::PhoneCall(const std::string&) { throw std::runtime_error("Este programa se compiló sin video."); }
PhoneCall::~PhoneCall() = default;
std::string PhoneCall::takeOffer() { return {}; }
void PhoneCall::answer(const std::string&) {}
bool PhoneCall::open() const { return false; }
bool PhoneCall::ended() const { return true; }
void PhoneCall::sendFrame(const std::string&, uint32_t, uint32_t) {}
bool PhoneCall::takeKeyRequest() { return false; }
double PhoneCall::takeEstimate() { return 0.0; }
std::vector<Message> PhoneCall::take() { return {}; }

#endif

}  // namespace viewer
