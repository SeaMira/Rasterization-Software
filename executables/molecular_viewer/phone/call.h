#ifndef MOLECULAR_VIEWER_PHONE_CALL_H
#define MOLECULAR_VIEWER_PHONE_CALL_H

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "message.h"

namespace viewer
{

/**
 * The connection of the video with one browser (WebRTC): the image goes in packets that do not wait for a lost one,
 * and the gestures come the same way. It uses no server of anybody else, and listens on a single address.
 *
 * The browser learns how to connect from takeOffer(), that travels through the page's own connection: only who
 * entered there gets it. All functions may be called from any thread, and none waits for the network.
 */
class PhoneCall
{
public:
    /** False if this program was built without video. */
    static bool possible();

    /** @param address Of this computer, the only one that listens. @throws std::runtime_error */
    explicit PhoneCall(const std::string& address);
    ~PhoneCall();
    PhoneCall(const PhoneCall&) = delete;
    PhoneCall& operator=(const PhoneCall&) = delete;

    /** The text for the browser, once; empty while there is none. */
    std::string takeOffer();
    /** What the browser answers. @throws std::runtime_error */
    void answer(const std::string& sdp);

    /** The browser is there and may get images. */
    bool open() const;
    /** It could not connect, or it ended. */
    bool ended() const;

    /** @param time Of the image, in 1/90000 s. The browser gives it back when it shows the image. */
    void sendFrame(const std::string& h264, uint32_t time, uint32_t gesture);
    /** True once if the browser needs a complete image. */
    bool takeKeyRequest();
    /** Last estimate of the browser of how much fits, in kb/s, once; 0 if there is no new one. */
    double takeEstimate();
    /** Gestures that arrived since the last call. */
    std::vector<Message> take();

private:
    struct State;
    std::unique_ptr<State> m_state;
};

}  // namespace viewer

#endif
