#ifndef MOLECULAR_VIEWER_INTERFACE_H
#define MOLECULAR_VIEWER_INTERFACE_H

#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <SDL3/SDL.h>
#include <imgui.h>

#include "navigator.h"
#include "session.h"

namespace viewer
{

/**
 * The panels. They read the Session and change Session::wanted and the camera; they never touch
 * a renderer, except to let the live version draw its own widgets.
 */
class Interface
{
public:
    Interface(SDL_Window* window, Session& session, Camera& camera, Navigator& navigator);

    /** Builds the panels between ImGui::NewFrame() and ImGui::Render(). @p busy is shown over the image. */
    void draw(float seconds, const std::string& busy);

    bool quitRequested() const { return m_quit; }
    bool vsync = true;

    /** Rectangle of the image on the window: left, top, width and height. */
    ImVec4 imageRect() const { return m_imageRect; }
    /** Image of a fixed size, or the size of the panel if it is zero. */
    void setFixedSize(int width, int height) { m_fixedSize = {width, height}; }
    void showPanels(bool show) { m_showPanels = show; }
    /** Opens a molecule: a name of assets/molecules or a whole path. */
    void openFile(const std::string& path);

private:
    void menu();
    void toolbar();
    void statusBar();
    void defaultLayout(ImGuiID dockspace);
    void imagePanel(float seconds, const std::string& busy);
    void mouse(float seconds);
    void scenePanel();
    void cameraSection();
    void playbackSection();
    void propertiesPanel();
    void performancePanel();
    void logPanel();
    void openConfig(const std::string& path);
    void askForFile();
    void saveView();
    void saveImage();
    void refreshFiles();
    glm::vec3 pointUnder(const ImVec2& pointer);

    SDL_Window* m_window;
    Session& m_session;
    Camera& m_camera;
    Navigator& m_navigator;

    bool m_quit = false;
    bool m_showPanels = true;
    bool m_showDemo = false;
    bool m_resetLayout = false;
    bool m_showScene = true, m_showProperties = true, m_showPerformance = true, m_showLog = true;
    bool m_showHelp = false;

    glm::ivec2 m_fixedSize{0};
    glm::ivec2 m_panelSize{0};
    float m_panelSizeAge = 0.0f;  ///< Seconds since the panel last changed size.
    ImVec4 m_imageRect{0, 0, 1, 1};

    // Mouse: a press asks what is under the pointer; the answer comes a frame later.
    enum class Asked { Nothing, Press, Wheel } m_asked = Asked::Nothing;
    std::optional<Pick> m_press;
    bool m_selectWhenKnown = false, m_focusWhenKnown = false;
    float m_wheel = 0.0f;                ///< Notches that wait for their answer.
    std::optional<glm::vec3> m_wheelPoint;
    ImVec2 m_wheelPointer{-1, -1};
    double m_wheelTime = 0.0;

    std::vector<std::string> m_files, m_configs;
    bool m_mergeFrames = true;
    std::vector<scene::Checkpoint> m_views;
    float m_pathPosition = 0.0f;

    std::mutex m_dialogMutex;
    std::string m_dialogFile;  ///< Written by the thread of the system dialog.

    // Times of the last frames, only of the version and scene on screen.
    static constexpr size_t kSamples = 240;
    std::vector<float> m_frameMs, m_drawMs;
    std::pair<const void*, int> m_measured;
};

}  // namespace viewer

#endif
