#ifndef MOLECULAR_VIEWER_INTERFACE_H
#define MOLECULAR_VIEWER_INTERFACE_H

#include <array>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <SDL3/SDL.h>
#include <imgui.h>

#include "control.h"
#include "navigator.h"
#include "phone/phone.h"
#include "session.h"

namespace viewer
{

/**
 * The panels. They read the Session and change it with orders to the Control, except for the mouse, which
 * moves the camera at once. The controls of the options are made from their declaration: a new option
 * appears here by itself.
 */
class Interface
{
public:
    Interface(SDL_Window* window, Session& session, Control& control, Camera& camera, Navigator& navigator, Phone& phone);

    /** Builds the panels between ImGui::NewFrame() and ImGui::Render(). @p busy is shown over the image. */
    void draw(float seconds, const std::string& busy);

    bool quitRequested() const { return m_quit; }

    /** Rectangle of the image on the window: left, top, width and height. */
    ImVec4 imageRect() const { return m_imageRect; }
    /** Image of a fixed size, or the size of the panel if it is zero. */
    void setFixedSize(int width, int height);
    void showPanels(bool show) { m_showPanels = show; }
    void showPhone(bool show) { m_showPhone = show; }
    /** Writes in the search box of the properties. */
    void search(const std::string& text) { m_search = text; }
    /** Rectangle that the control of an option had in the last frame; empty if it was not shown. */
    ImVec4 optionRect(const std::string& id) const;
    /** Value of a slow option that waits for «Aplicar», as text; empty if it does not wait. */
    std::string waitingValue(const std::string& id) const;
    /** Opens a molecule: a name of assets/molecules or a whole path. */
    void openFile(const std::string& path);

    /** What the scene panel offers to open: molecules and then configurations. */
    std::vector<std::string> sceneNames();
    /** @p index: position in the last sceneNames(). */
    void openScene(size_t index);
    /** True once after the mouse or the keys took the camera. */
    bool takeTouched() { return std::exchange(m_touched, false); }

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
    void optionControl(const Option& option);
    void optionGroup(const std::vector<Option>& options, const std::string& group);
    void foundOptions(const std::vector<Option>& options);
    void waitingOptions(const std::vector<Option>& options);
    std::vector<Command> openCommands(const std::string& path) const;
    void askForFile();
    void askForSettings(bool save);
    void phoneWindow();
    void saveView();
    void saveImage();
    void refreshFiles();
    glm::vec3 pointUnder(const ImVec2& pointer) const;

    SDL_Window* m_window;
    Session& m_session;
    Control& m_control;
    Camera& m_camera;
    Navigator& m_navigator;
    Phone& m_phone;

    bool m_quit = false;
    bool m_showPanels = true;
    bool m_showDemo = false;
    bool m_resetLayout = false;
    bool m_showScene = true, m_showProperties = true, m_showPerformance = true, m_showLog = true;
    bool m_showHelp = false;
    bool m_showPhone = false;
    bool m_touched = false;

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

    std::string m_search;
    std::map<std::string, render::ParamValue> m_waiting;  ///< Slow options changed but not applied yet.
    std::map<std::string, ImVec4> m_optionRects;

    // Times of the last frames, only of the version and scene on screen.
    static constexpr size_t kSamples = 240;
    std::vector<float> m_frameMs, m_drawMs;
    std::array<int, 3> m_measured{};  ///< Renderer, scene and options they belong to.
};

}  // namespace viewer

#endif
