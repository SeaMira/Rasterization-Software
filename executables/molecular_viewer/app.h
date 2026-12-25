#ifndef MOLECULAR_VIEWER_APP_H
#define MOLECULAR_VIEWER_APP_H

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <SDL3/SDL.h>

#include "control.h"
#include "interface.h"
#include "navigator.h"
#include "phone/phone.h"
#include "session.h"

namespace viewer
{

/** The window and the loop that joins the session, the camera and the panels. */
class App
{
public:
    /** Throws std::exception if there is no window, no OpenGL 4.5 or no scene. @p unattended: for the self test. */
    App(std::vector<Version> versions, bool unattended, bool minimized = false);
    ~App();
    App(const App&) = delete;
    App& operator=(const App&) = delete;

    /** One frame. False when the user closes the program. */
    bool frame();

    Session& session() { return *m_session; }
    Camera& camera() { return m_camera; }
    Navigator& navigator() { return m_navigator; }
    Control& control() { return *m_control; }
    Interface& panels() { return *m_interface; }
    Phone& phone() { return *m_phone; }
    SDL_Window* window() { return m_window; }

    int apiErrors = 0;                ///< OpenGL and CUDA errors so far.
    std::string screenshotPath;       ///< If not empty, the next frame saves the window there.
    bool ignoreMeasurements = false;  ///< Draws even if another program measures times on this card.
    std::function<void()> fakeInput;  ///< Runs just before ImGui reads its input.

private:
    void present(float seconds, const std::string& busy);
    bool waitsForMeasurement();
    void keepPace(uint64_t frameStart);

    SDL_Window* m_window = nullptr;
    SDL_GLContext m_context = nullptr;
    bool m_unattended;
    bool m_vsync = true;
    uint64_t m_lastTime = 0;
    uint64_t m_frames = 0;
    int m_sceneNumber = 0;
    bool m_givenPose = false;  ///< The file of --config says where the camera is.
    Camera m_camera;
    Navigator m_navigator;
    std::unique_ptr<Session> m_session;
    std::unique_ptr<Control> m_control;
    std::unique_ptr<Phone> m_phone;
    std::unique_ptr<Interface> m_interface;
    bool m_measuring = false;
    uint64_t m_lastLook = 0;
};

}  // namespace viewer

#endif
