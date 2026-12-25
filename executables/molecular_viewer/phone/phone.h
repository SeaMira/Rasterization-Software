#ifndef MOLECULAR_VIEWER_PHONE_PHONE_H
#define MOLECULAR_VIEWER_PHONE_PHONE_H

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "../control.h"
#include "../navigator.h"
#include "../session.h"
#include "call.h"
#include "images.h"
#include "rate.h"
#include "server.h"
#include "tailscale.h"
#include "video.h"

namespace viewer
{

/**
 * The phone as another way of using the viewer: its gestures move the same camera, its options are orders to the
 * same Control, and it gets the image of the Session: a video while something moves, and a complete JPEG when it stops.
 * Where there can be no video, small JPEG images take its place.
 *
 * The phone never sends paths or code. It changes the options marked as Option::remote, with a value that the
 * option accepts, gives the commands of a closed list, and opens one of the scenes that the computer offers.
 *
 * Only the thread that owns OpenGL may use it. Off, it does nothing and has no threads.
 */
class Phone
{
public:
    struct Settings
    {
        int port = 8765;           ///< On this computer.
        int publicPort = 8443;     ///< On the Tailscale network.
        bool onlyHere = false;     ///< Without Tailscale, to try the page on this computer.
        double keySeconds = 120.0; ///< Life of the link.
        bool video = true;         ///< If not, only JPEG.
    };
    /** The scenes that the phone may open. */
    struct Scenes
    {
        std::function<std::vector<std::string>()> names;
        std::function<void(size_t)> open;  ///< Position in the last list of names().
    };

    Phone(Session& session, Control& control, Camera& camera, Navigator& navigator, Scenes scenes);
    ~Phone();

    Settings settings;

    /** Starts to listen. Tailscale takes a moment: see state(). */
    void turnOn();
    void turnOff();
    enum class State { Off, Starting, On, Stopping };
    State state() const { return m_state; }
    /** Why it could not start. */
    const std::string& problem() const { return m_problem; }

    std::string link() { return m_server.link(); }
    double linkSeconds() const { return m_server.keySecondsLeft(); }
    void forget() { m_server.forget(); }
    PhoneServer::Status status() const { return m_server.status(); }

    /** Someone is looking at the image. */
    bool watched() const { return m_watched; }
    /** The image has the size of the phone. If not, the one of the computer. */
    bool hasControl() const { return m_inControl; }
    /** What moves goes as video. */
    bool videoOn() const { return m_call && m_call->open(); }
    /** Someone moves the camera on the computer. */
    void giveControlBack();

    /** At the start of a frame, before Control::apply(). */
    void update();
    /** Shows a text while the viewer does something long; the next image takes it away. */
    void tellBusy(const std::string& text);
    /** After Session::render(). */
    void afterRender(float seconds);

private:
    struct Gesture
    {
        double number = -1.0;
        bool turning = true;  ///< One finger. If not, two: move and zoom.
        bool ready = false;   ///< It is known what is under the fingers.
        glm::vec2 start{0.0f};
        glm::vec2 wanted{0.0f}, done{0.0f};  ///< Movement since the start, in heights of the image.
        double wantedScale = 1.0, doneScale = 1.0;
        uint32_t sequence = 0;
    };

    void readWork();
    void welcome();
    void handle(const Message& message);
    void gesture(const Message& message);
    void moveCamera();
    void setOption(const Message& message);
    void command(const std::string& name);
    void askFor(glm::vec2 point);
    void readPick();
    void sendImage(PhoneImages::Result result);
    void sendImages(float seconds);
    void startVideo();
    void endVideo(const std::string& reason);
    void updateVideo();
    void sendVideo();
    void watched(const Message& message);
    void adapt();
    void sendState();

    Session& m_session;
    Control& m_control;
    Camera& m_camera;
    Navigator& m_navigator;
    Scenes m_scenes;

    PhoneServer m_server;
    std::unique_ptr<PhoneImages> m_images;
    State m_state = State::Off;
    std::string m_problem;
    std::future<tailscale::Place> m_work;  ///< Tailscale, in its own thread.
    std::string m_address;                 ///< Where the video listens.
    bool m_published = false;

    int m_connection = 0;
    bool m_connected = false, m_visible = true, m_watched = false, m_inControl = false;
    glm::ivec2 m_size{0};

    Gesture m_gesture;
    enum class Asked { Nothing, Gesture, Tap, DoubleTap } m_asked = Asked::Nothing;
    glm::vec2 m_askedPoint{0.0f};
    uint32_t m_shownSequence = 0;

    // Images
    std::array<float, 6> m_pose{};
    std::array<int64_t, 5> m_content{};  ///< What the image shows, apart from the camera.
    float m_still = 0.0f;                ///< Seconds without moving.
    bool m_sharpAsked = false;           ///< The complete image of this view is on its way or there.
    float m_check = 0.0f;
    std::atomic<float> m_checkEvery{0.25f};  ///< The thread that compresses makes it longer.
    int m_level = 2;
    double m_lastImage = 0.0;
    double m_lastAdapt = 0.0, m_lastUp = 0.0, m_noUpUntil = 0.0;
    int m_good = 0;
    bool m_wasCut = false;

    // Video
    std::mutex m_callMutex;             ///< The thread that compresses takes m_call. This one changes it.
    std::shared_ptr<PhoneCall> m_call;  ///< Exists while there is a connection or it is being made.
    std::unique_ptr<PhoneVideo> m_video;
    VideoRate m_rate;
    bool m_videoWanted = false;         ///< The page can show it.
    int m_videoTries = 0;
    int m_blind = 0, m_deaf = 0;        ///< Reports in a row with packets and no image, and without packets.
    bool m_videoSent = false;           ///< Since the last report.
    double m_callStart = 0.0, m_nextTry = 0.0, m_lastKey = 0.0;
    bool m_keyAsked = false;
    std::atomic<size_t> m_videoBytes{0};  ///< Sent since the last frame of the viewer.
    std::atomic<float> m_waitMs{0.0f}, m_encodeMs{0.0f};  ///< Smoothed.

    // What the phone already knows
    size_t m_sceneCount = 0;
    std::string m_sentOptions, m_sentStatus, m_sentOff;
    std::map<std::string, std::string> m_sentValues;
    bool m_sentBusy = false;
    double m_lastState = 0.0, m_lastTimes = 0.0;
    int m_frames = 0;
};

}  // namespace viewer

#endif
