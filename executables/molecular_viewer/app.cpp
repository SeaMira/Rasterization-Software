#include "app.h"

#include <algorithm>
#include <filesystem>
#include <stdexcept>
#include <vector>

#include <backends/imgui_impl_opengl3.h>
#include <backends/imgui_impl_sdl3.h>
#include <glad/glad.h>

#include "ux/harness/harness.h"

namespace viewer
{

namespace
{

void applyLook(SDL_Window* window)
{
    const float scale = std::max(SDL_GetWindowDisplayScale(window), 1.0f);
    ImGui::StyleColorsDark();
    ImGuiStyle& style = ImGui::GetStyle();
    style.WindowRounding = style.ChildRounding = style.PopupRounding = 4.0f;
    style.FrameRounding = style.GrabRounding = 3.0f;
    style.FrameBorderSize = 1.0f;  // an empty box must be seen
    style.Colors[ImGuiCol_Border] = ImVec4(0.38f, 0.40f, 0.45f, 0.65f);
    style.FramePadding = ImVec2(7.0f, 4.0f);
    style.ItemSpacing = ImVec2(8.0f, 6.0f);
    style.ScaleAllSizes(scale);
    style.FontScaleDpi = scale;
    style.FontSizeBase = 16.0f;
    ImGuiIO& io = ImGui::GetIO();
    const char* font = "C:/Windows/Fonts/segoeui.ttf";
    if (!std::filesystem::exists(font) || !io.Fonts->AddFontFromFileTTF(font)) io.Fonts->AddFontDefault();
}

}  // namespace

App::App(std::vector<Version> versions, bool unattended, bool minimized)
    : m_unattended(unattended), m_camera(1024, 1024), m_navigator(m_camera)
{
    if (!SDL_Init(SDL_INIT_VIDEO)) throw std::runtime_error(SDL_GetError());
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 4);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 5);
    SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);
    SDL_WindowFlags flags = SDL_WINDOW_OPENGL | SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY;
    if (minimized)
    {
        flags |= SDL_WINDOW_MINIMIZED;
        SDL_SetHint(SDL_HINT_WINDOW_ACTIVATE_WHEN_SHOWN, "0");
    }
    else if (!unattended) flags |= SDL_WINDOW_MAXIMIZED;
    m_window = SDL_CreateWindow("Visor molecular", 1600, 900, flags);
    if (!m_window) throw std::runtime_error(SDL_GetError());
    m_context = SDL_GL_CreateContext(m_window);
    if (!m_context) throw std::runtime_error(SDL_GetError());
    if (!gladLoadGLLoader(reinterpret_cast<GLADloadproc>(SDL_GL_GetProcAddress)) || !GLAD_GL_VERSION_4_5)
        throw std::runtime_error("Se necesita OpenGL 4.5.");
    m_vsync = !unattended;
    SDL_GL_SetSwapInterval(m_vsync ? 1 : 0);

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_DockingEnable;
    io.ConfigWindowsMoveFromTitleBarOnly = true;  // dragging the image must not move its panel
    io.IniFilename = unattended ? nullptr : "molecular_viewer.ini";
    applyLook(m_window);
    ImGui_ImplSDL3_InitForOpenGL(m_window, m_context);
    ImGui_ImplOpenGL3_Init("#version 450");

    m_session = std::make_unique<Session>(std::move(versions), SceneConfigLoader::loadDefault());
    m_session->wanted.vsync = m_vsync;
    m_control = std::make_unique<Control>(*m_session, m_camera, m_navigator);
    // The scene is already the one of the file; this adds what only this program saves in it.
    if (const std::string file = harness::configPath(""); !file.empty()) m_control->loadFile(file, false);
    m_givenPose = m_control->poseGiven();
    m_phone = std::make_unique<Phone>(*m_session, *m_control, m_camera, m_navigator,
                                      Phone::Scenes{[this] { return m_interface->sceneNames(); }, [this](size_t i) { m_interface->openScene(i); }});
    m_interface = std::make_unique<Interface>(m_window, *m_session, *m_control, m_camera, m_navigator, *m_phone);
    m_lastTime = SDL_GetTicksNS();
}

App::~App()
{
    m_interface.reset();
    m_phone.reset();
    m_control.reset();
    m_session.reset();
    if (ImGui::GetCurrentContext())
    {
        ImGui_ImplOpenGL3_Shutdown();
        ImGui_ImplSDL3_Shutdown();
        ImGui::DestroyContext();
    }
    if (m_context) SDL_GL_DestroyContext(m_context);
    if (m_window) SDL_DestroyWindow(m_window);
    SDL_Quit();
}

bool App::frame()
{
    // Input first, so that the image already answers to it.
    for (SDL_Event event; SDL_PollEvent(&event);)
    {
        ImGui_ImplSDL3_ProcessEvent(&event);
        if (event.type == SDL_EVENT_QUIT) return false;
        if (event.type == SDL_EVENT_DROP_FILE && event.drop.data)
            m_interface->openFile(event.drop.data);
    }
    const bool hidden = !m_unattended && (SDL_GetWindowFlags(m_window) & SDL_WINDOW_MINIMIZED);
    m_phone->update();
    if (hidden && !m_phone->watched())
    {
        SDL_WaitEventTimeout(nullptr, 200);
        m_lastTime = SDL_GetTicksNS();
        return true;
    }
    const uint64_t now = SDL_GetTicksNS();
    const float seconds = static_cast<float>(now - m_lastTime) * 1e-9f;
    m_lastTime = now;

    if (waitsForMeasurement())
    {
        const char* text = "Otro programa está midiendo tiempos en esta tarjeta. El visor espera para no alterar los resultados.";
        m_phone->tellBusy(text);
        present(seconds, text);
        SDL_WaitEventTimeout(nullptr, 250);
        return !m_interface->quitRequested();
    }
    if (m_interface->takeTouched()) m_phone->giveControlBack();

    const bool warn = m_control->slowPending();  // some options rebuild while the version draws
    m_control->apply();
    if (m_session->wanted.vsync != m_vsync)
    {
        m_vsync = m_session->wanted.vsync;
        SDL_GL_SetSwapInterval(m_vsync ? 1 : 0);
    }
    std::string busy = m_session->slowChange();
    if (busy.empty() && warn) busy = "Aplicando el cambio…";
    if (!busy.empty())
    {
        m_phone->tellBusy(busy);
        present(seconds, busy);
        m_session->apply();
        m_lastTime = SDL_GetTicksNS();  // the wait is not part of any movement
    }
    else m_session->apply();

    if (m_session->sceneNumber() != m_sceneNumber)
    {
        m_sceneNumber = m_session->sceneNumber();
        m_navigator.adaptTo(m_session->bounds());
        if (m_control->poseGiven() || m_givenPose) m_navigator.setPivot(m_session->bounds().center);
        else m_navigator.fitAll(m_session->bounds(), false);
        m_givenPose = false;
    }
    m_session->advancePlayback(seconds);
    m_navigator.update(seconds);
    m_session->render(m_camera);
    m_phone->afterRender(seconds);
    // Asking makes the driver wait, so only now and then.
    if (m_unattended || m_frames % 60 == 0) apiErrors += m_session->takeApiErrors();
    ++m_frames;
    if (!hidden) present(seconds, "");
    if (m_vsync && !m_unattended) keepPace(now);
    return !m_interface->quitRequested();
}

/** Windows stops waiting for the screen when nobody sees the window: without this it would draw without limit. */
void App::keepPace(uint64_t frameStart)
{
    const SDL_DisplayMode* mode = SDL_GetCurrentDisplayMode(SDL_GetDisplayForWindow(m_window));
    const double rate = mode && mode->refresh_rate >= 24.0f ? mode->refresh_rate : 60.0;
    // A little faster than the screen, so that it never competes with a wait that does work.
    const uint64_t shortest = static_cast<uint64_t>(0.95e9 / rate), spent = SDL_GetTicksNS() - frameStart;
    if (spent < shortest) SDL_DelayPrecise(shortest - spent);
}

bool App::waitsForMeasurement()
{
    // The folder that verification/run_one.ps1 creates while it measures.
    constexpr const char* lock = "D:/Users/Escritorio/.rs-gpu-lock";
    if (m_unattended || ignoreMeasurements) return false;
    const uint64_t now = SDL_GetTicks();
    if (now - m_lastLook >= 250 || m_lastLook == 0)
    {
        std::error_code ignored;
        m_measuring = std::filesystem::exists(lock, ignored);
        m_lastLook = now;
    }
    return m_measuring;
}

void App::present(float seconds, const std::string& busy)
{
    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplSDL3_NewFrame();
    if (fakeInput) fakeInput();
    ImGui::NewFrame();
    m_interface->draw(seconds, busy);
    ImGui::Render();

    int width = 0, height = 0;
    SDL_GetWindowSizeInPixels(m_window, &width, &height);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glViewport(0, 0, width, height);
    glDisable(GL_SCISSOR_TEST);
    glClearColor(0.07f, 0.07f, 0.08f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
    if (!screenshotPath.empty() && busy.empty())
    {
        std::vector<unsigned char> pixels(static_cast<size_t>(width) * height * 4);
        glPixelStorei(GL_PACK_ALIGNMENT, 1);
        glReadBuffer(GL_BACK);
        glReadPixels(0, 0, width, height, GL_RGBA, GL_UNSIGNED_BYTE, pixels.data());
        harness::saveBmp(screenshotPath, pixels.data(), width, height, true);
        screenshotPath.clear();
    }
    SDL_GL_SwapWindow(m_window);
}

}  // namespace viewer
