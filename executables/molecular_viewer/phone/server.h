#ifndef MOLECULAR_VIEWER_PHONE_SERVER_H
#define MOLECULAR_VIEWER_PHONE_SERVER_H

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "message.h"

namespace viewer
{

/** An image that is ready to travel. */
struct PhoneImage
{
    std::string jpeg;
    int width = 0, height = 0;
    uint32_t gesture = 0;    ///< Last gesture that the image already shows.
    uint32_t time = 0;       ///< When it was drawn, in 1/90000 s: the page compares it with the one of the video.
    bool sharp = false;      ///< Complete resolution, with the camera still. A moving one takes its place.
    size_t window = 131072;  ///< Bytes that may travel without an answer of the phone.
};

/** How the last moving images arrived. */
struct PhoneDelivery
{
    int arrived = 0;       ///< Images since the last question.
    double queueMs = 0.0;  ///< Mean time from sending one until its answer, without the trip of the network.
};

/**
 * The web page and its WebSocket, in threads of their own. It only listens to this same computer: Tailscale
 * brings the phone here. Knows nothing of the scene, and none of its functions waits for the network,
 * except stop().
 *
 * One phone at a time. The link holds a key that works once and for a short time; in exchange the phone
 * gets another one, which serves to connect again until the viewer ends or forget() is called.
 */
class PhoneServer
{
public:
    struct Settings
    {
        int port = 8765;
        std::string publicAddress;  ///< "https://name:port" that the phone opens; empty: only this computer.
        double keySeconds = 120.0;
    };
    struct Status
    {
        bool connected = false;
        std::string device;        ///< What the browser says it is.
        int connection = 0;        ///< Changes with every phone that enters: it knows nothing yet.
        double secondsAway = 0.0;  ///< Since the last one left.
        int rejected = 0;          ///< Connections refused since start().
    };

    PhoneServer();
    ~PhoneServer();
    PhoneServer(const PhoneServer&) = delete;
    PhoneServer& operator=(const PhoneServer&) = delete;

    /** @throws std::runtime_error if the port is taken. */
    void start(const Settings& settings);
    void stop();
    bool running() const;

    /** The link, with a key that still works: it changes by itself when it expires or is used. */
    std::string link();
    double keySecondsLeft() const;
    /** Closes the connection. The phone needs a new link to come back. */
    void forget();

    Status status() const;
    /** What the phone asked since the last call. */
    std::vector<Message> take();
    void send(std::string json);
    /** True if another image would leave soon. */
    bool wantsImage() const;
    void send(PhoneImage image);
    /** Gives up a complete image that is not there yet: something moves again and the video shows it. */
    void dropSharp();
    PhoneDelivery delivery();

private:
    struct State;
    std::unique_ptr<State> m_state;
};

}  // namespace viewer

#endif
