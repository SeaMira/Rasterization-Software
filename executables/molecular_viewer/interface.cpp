#include "interface.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <ctime>
#include <filesystem>

#include <imgui_internal.h>

#include "ux/cinematic/checkpoint_file.h"
#include "ux/harness/harness.h"

namespace viewer
{

namespace
{

// Window names: what the user reads, then the id the layout file uses.
constexpr const char* kImage = "Visor###image";
constexpr const char* kScene = "Escena###scene";
constexpr const char* kProperties = "Propiedades###properties";
constexpr const char* kPerformance = "Rendimiento###performance";
constexpr const char* kLog = "Registro###log";
constexpr const char* kViewsFile = "media/checkpoints.csv";  // the one F8 writes in the other programs

const ImVec4 kMuted(0.62f, 0.64f, 0.68f, 1.0f);
const ImVec4 kWarning(1.0f, 0.72f, 0.30f, 1.0f);

struct Size { const char* name; int width, height; };
constexpr Size kSizes[] = {{"Tamaño del panel", 0, 0},   {"1024 x 1024", 1024, 1024}, {"1280 x 720", 1280, 720},
                           {"1920 x 1080", 1920, 1080}, {"2560 x 1440", 2560, 1440}, {"3840 x 2160", 3840, 2160}};

std::string thousands(uint64_t value)
{
    std::string text = std::to_string(value);
    for (int i = static_cast<int>(text.size()) - 3; i > 0; i -= 3) text.insert(static_cast<size_t>(i), ".");
    return text;
}

void muted(const std::string& text)
{
    ImGui::PushStyleColor(ImGuiCol_Text, kMuted);
    ImGui::TextWrapped("%s", text.c_str());
    ImGui::PopStyleColor();
}

void tooltip(const std::string& text)
{
    if (!ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled | ImGuiHoveredFlags_DelayShort)) return;
    if (!ImGui::BeginTooltip()) return;
    ImGui::PushTextWrapPos(ImGui::GetFontSize() * 26.0f);
    ImGui::TextUnformatted(text.c_str());
    ImGui::PopTextWrapPos();
    ImGui::EndTooltip();
}

float median(std::vector<float> values)
{
    if (values.empty()) return 0.0f;
    std::nth_element(values.begin(), values.begin() + values.size() / 2, values.end());
    return values[values.size() / 2];
}

/** Combo over the values of an enum, in order. */
template <class Enum>
void enumCombo(const char* label, Enum& value, std::initializer_list<const char*> names)
{
    int index = static_cast<int>(value);
    if (ImGui::Combo(label, &index, names.begin(), static_cast<int>(names.size()))) value = static_cast<Enum>(index);
}

std::vector<std::string> filesIn(const char* folder, bool onlyJson)
{
    std::vector<std::string> names;
    std::error_code ignored;
    for (const auto& entry : std::filesystem::directory_iterator(folder, ignored))
    {
        const bool json = entry.path().extension() == ".json";
        if (entry.is_regular_file(ignored) && (!onlyJson || json))
            names.push_back(entry.path().filename().string());
    }
    std::sort(names.begin(), names.end());
    return names;
}

}  // namespace

Interface::Interface(SDL_Window* window, Session& session, Camera& camera, Navigator& navigator)
    : m_window(window), m_session(session), m_camera(camera), m_navigator(navigator)
{
    m_mergeFrames = session.settings().frameMode == "merge_all";
    refreshFiles();
}

void Interface::refreshFiles()
{
    m_files = filesIn("assets/molecules", false);
    m_configs = filesIn("assets/config", true);
    m_views = std::filesystem::exists(kViewsFile) ? loadCheckpoints(kViewsFile) : std::vector<scene::Checkpoint>{};
}

void Interface::draw(float seconds, const std::string& busy)
{
    const std::pair<const void*, int> measured(m_session.renderer(), m_session.sceneNumber());
    if (measured != m_measured)
    {
        m_measured = measured;
        m_frameMs.clear();
        m_drawMs.clear();
    }
    else if (busy.empty())  // the first frame still counts the change itself
    {
        auto add = [](std::vector<float>& values, float value) {
            if (values.size() == kSamples) values.erase(values.begin());
            values.push_back(value);
        };
        add(m_frameMs, seconds * 1000.0f);
        add(m_drawMs, static_cast<float>(m_session.drawMs()));
    }

    {
        std::lock_guard lock(m_dialogMutex);
        if (!m_dialogFile.empty()) openFile(m_dialogFile);
        m_dialogFile.clear();
    }

    menu();
    toolbar();
    statusBar();
    const ImGuiID dockspace = ImGui::DockSpaceOverViewport();
    if (m_resetLayout || !ImGui::DockBuilderGetNode(dockspace) || ImGui::DockBuilderGetNode(dockspace)->IsLeafNode())
        defaultLayout(dockspace);

    if (m_showPanels)
    {
        if (m_showScene) scenePanel();
        if (m_showProperties) propertiesPanel();
        if (m_showPerformance) performancePanel();
        if (m_showLog) logPanel();
    }
    imagePanel(seconds, busy);
    if (m_showDemo) ImGui::ShowDemoWindow(&m_showDemo);

    if (!ImGui::GetIO().WantTextInput)
    {
        if (ImGui::IsKeyPressed(ImGuiKey_Tab, false) && ImGui::GetIO().KeyCtrl == false) m_showPanels = !m_showPanels;
        if (ImGui::IsKeyPressed(ImGuiKey_F8, false)) saveView();
        if (ImGui::IsKeyPressed(ImGuiKey_F, false)) m_navigator.fitAll(m_session.bounds());
    }
}

void Interface::defaultLayout(ImGuiID dockspace)
{
    m_resetLayout = false;
    ImGui::DockBuilderRemoveNode(dockspace);
    ImGui::DockBuilderAddNode(dockspace, ImGuiDockNodeFlags_DockSpace);
    ImGui::DockBuilderSetNodeSize(dockspace, ImGui::GetMainViewport()->WorkSize);
    ImGuiID center = dockspace;
    const ImGuiID left = ImGui::DockBuilderSplitNode(center, ImGuiDir_Left, 0.19f, nullptr, &center);
    const ImGuiID right = ImGui::DockBuilderSplitNode(center, ImGuiDir_Right, 0.27f, nullptr, &center);
    const ImGuiID below = ImGui::DockBuilderSplitNode(center, ImGuiDir_Down, 0.23f, nullptr, &center);
    ImGui::DockBuilderDockWindow(kScene, left);
    ImGui::DockBuilderDockWindow(kProperties, right);
    ImGui::DockBuilderDockWindow(kPerformance, below);
    ImGui::DockBuilderDockWindow(kLog, below);
    ImGui::DockBuilderDockWindow(kImage, center);
    ImGui::DockBuilderFinish(dockspace);
}

// ---------------------------------------------------------------- bars

void Interface::menu()
{
    if (!ImGui::BeginMainMenuBar()) return;
    if (ImGui::BeginMenu("Archivo"))
    {
        if (ImGui::MenuItem("Abrir molécula…")) askForFile();
        if (ImGui::MenuItem("Guardar imagen", nullptr, false, m_session.output() != 0)) saveImage();
        ImGui::Separator();
        if (ImGui::MenuItem("Salir")) m_quit = true;
        ImGui::EndMenu();
    }
    if (ImGui::BeginMenu("Ver"))
    {
        ImGui::MenuItem("Mostrar paneles", "Tab", &m_showPanels);
        ImGui::Separator();
        ImGui::MenuItem("Escena", nullptr, &m_showScene);
        ImGui::MenuItem("Propiedades", nullptr, &m_showProperties);
        ImGui::MenuItem("Rendimiento", nullptr, &m_showPerformance);
        ImGui::MenuItem("Registro", nullptr, &m_showLog);
        ImGui::Separator();
        if (ImGui::MenuItem("Restaurar disposición"))
            m_resetLayout = m_showPanels = m_showScene = m_showProperties = m_showPerformance = m_showLog = true;
        ImGui::EndMenu();
    }
    if (ImGui::BeginMenu("Cámara"))
    {
        if (ImGui::MenuItem("Ver todo", "F")) m_navigator.fitAll(m_session.bounds());
        if (ImGui::MenuItem("Guardar vista", "F8")) saveView();
        ImGui::EndMenu();
    }
    if (ImGui::BeginMenu("Ayuda"))
    {
        if (ImGui::MenuItem("Controles")) m_showHelp = true;
        ImGui::MenuItem("Ejemplos de ImGui", nullptr, &m_showDemo);
        ImGui::EndMenu();
    }
    ImGui::EndMainMenuBar();

    if (m_showHelp) ImGui::OpenPopup("Controles");
    m_showHelp = false;
    ImGui::SetNextWindowPos(ImGui::GetMainViewport()->GetCenter(), ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
    if (ImGui::BeginPopupModal("Controles", nullptr, ImGuiWindowFlags_AlwaysAutoResize))
    {
        constexpr const char* rows[][2] = {
            {"Arrastrar", "girar alrededor del punto tocado"},
            {"Arrastrar con botón derecho o central", "mover la vista"},
            {"Rueda", "acercar o alejar hacia el puntero"},
            {"Clic", "elegir un átomo o enlace"},
            {"Doble clic", "ir a ese átomo o enlace"},
            {"W A S D, Q E", "volar (con Mayús, más rápido)"},
            {"F", "ver todo"},
            {"F8", "guardar la vista"},
            {"Tab", "ocultar o mostrar los paneles"},
        };
        if (ImGui::BeginTable("keys", 2, ImGuiTableFlags_SizingFixedFit))
        {
            for (const auto& row : rows)
            {
                ImGui::TableNextColumn();
                ImGui::TextUnformatted(row[0]);
                ImGui::TableNextColumn();
                ImGui::TextColored(kMuted, "%s", row[1]);
            }
            ImGui::EndTable();
        }
        if (ImGui::Button("Cerrar")) ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }
}

void Interface::toolbar()
{
    const float height = ImGui::GetFrameHeight() + 2.0f * ImGui::GetStyle().WindowPadding.y;
    const ImGuiWindowFlags flags = ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoScrollbar;
    if (ImGui::BeginViewportSideBar("##toolbar", ImGui::GetMainViewport(), ImGuiDir_Up, height, flags))
    {
        const float unit = ImGui::GetFontSize();
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted("Versión");
        ImGui::SameLine();
        ImGui::SetNextItemWidth(unit * 14.0f);
        const std::vector<Version>& versions = m_session.versions();
        if (ImGui::BeginCombo("##version", versions[m_session.wanted.version].name.c_str(), ImGuiComboFlags_HeightLarge))
        {
            for (size_t i = 0; i < versions.size(); ++i)
            {
                const Version& version = versions[i];
                const bool available = version.unavailable.empty();
                ImGui::BeginDisabled(!available);
                if (ImGui::Selectable(version.name.c_str(), i == m_session.wanted.version)) m_session.wanted.version = i;
                ImGui::EndDisabled();
                tooltip(available ? version.description : version.unavailable);
            }
            ImGui::EndCombo();
        }
        tooltip("Cambia de algoritmo sin cerrar el programa. La escena y la cámara se mantienen.");

        ImGui::SameLine(0.0f, unit);
        ImGui::TextUnformatted("Imagen");
        ImGui::SameLine();
        ImGui::SetNextItemWidth(unit * 10.5f);
        const Size* current = &kSizes[0];
        for (const Size& size : kSizes)
            if (glm::ivec2(size.width, size.height) == m_fixedSize) current = &size;
        if (ImGui::BeginCombo("##size", current->name))
        {
            for (const Size& size : kSizes)
                if (ImGui::Selectable(size.name, &size == current)) m_fixedSize = {size.width, size.height};
            ImGui::EndCombo();
        }
        tooltip("Píxeles que se dibujan. Un tamaño fijo se muestra completo dentro del panel.");

        ImGui::SameLine(0.0f, unit);
        if (ImGui::RadioButton("Girar", !m_navigator.flying)) m_navigator.flying = false;
        tooltip("Arrastrar gira alrededor del punto tocado.");
        ImGui::SameLine();
        if (ImGui::RadioButton("Volar", m_navigator.flying)) m_navigator.flying = true;
        tooltip("Arrastrar gira la mirada. W A S D y Q E mueven la cámara.");
        ImGui::SameLine(0.0f, unit);
        if (ImGui::Button("Ver todo")) m_navigator.fitAll(m_session.bounds());
        ImGui::SameLine(0.0f, unit);
        ImGui::Checkbox("Vsync", &vsync);
        tooltip("Espera a la pantalla. Quitarlo para ver cuántos cuadros por segundo alcanza la versión.");
    }
    ImGui::End();
}

void Interface::statusBar()
{
    const ImGuiWindowFlags flags = ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoScrollbar;
    if (ImGui::BeginViewportSideBar("##status", ImGui::GetMainViewport(), ImGuiDir_Down,
                                    ImGui::GetTextLineHeight() + 2.0f * ImGui::GetStyle().WindowPadding.y, flags))
    {
        const float ms = median(m_frameMs);
        ImGui::TextColored(kMuted, "%s   |   %s átomos   |   %d x %d   |   %.0f cuadros/s (%.2f ms)",
                           m_session.renderer() ? m_session.version().name.c_str() : "Sin versión activa",
                           thousands(m_session.atoms()).c_str(), m_session.width(), m_session.height(),
                           ms > 0.0f ? 1000.0f / ms : 0.0f, ms);
    }
    ImGui::End();
}

// ---------------------------------------------------------------- image

glm::vec3 Interface::pointUnder(const ImVec2& pointer)
{
    // On the plane of the pivot, for the places where there is nothing to touch.
    const float top = std::tan(glm::radians(m_camera.getFov()) * 0.5f);
    const float x = (2.0f * (pointer.x - m_imageRect.x) / m_imageRect.z - 1.0f) * top * m_imageRect.z / m_imageRect.w;
    const float y = (1.0f - 2.0f * (pointer.y - m_imageRect.y) / m_imageRect.w) * top;
    const float depth = std::max(glm::dot(m_navigator.pivot() - m_camera.getPosition(), m_camera.getFront()), 0.5f);
    return m_camera.getPosition() + depth * (m_camera.getFront() + x * m_camera.getRight() + y * m_camera.getUp());
}

void Interface::mouse(float seconds)
{
    const ImGuiIO& io = ImGui::GetIO();
    const bool hovered = ImGui::IsItemHovered();
    const bool active = ImGui::IsItemActive();
    const ImVec2 pointer = io.MousePos;
    auto ask = [&](Asked why) {
        m_asked = why;
        // ImGui gives whole pixels: half more is their center. Without it the picked row is the one above.
        const float x = (pointer.x + 0.5f - m_imageRect.x) / m_imageRect.z;
        const float y = 1.0f - (pointer.y + 0.5f - m_imageRect.y) / m_imageRect.w;
        m_session.pick({static_cast<int>(x * m_session.width()), static_cast<int>(y * m_session.height())});
    };

    if (std::optional<Pick> answer = m_session.takePick())
    {
        const glm::vec3 point = answer->hit ? answer->position : pointUnder(pointer);
        if (m_asked == Asked::Wheel)
        {
            m_wheelPoint = point;
            m_navigator.setPivot(point);
        }
        if (m_asked == Asked::Press)
        {
            m_press = answer;
            m_navigator.setPivot(answer->hit ? answer->position : m_session.bounds().center);
        }
        m_asked = Asked::Nothing;
    }

    if (ImGui::IsItemActivated())
    {
        m_press.reset();
        m_selectWhenKnown = m_focusWhenKnown = false;
        ask(Asked::Press);
    }
    if (hovered && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) m_focusWhenKnown = true;
    if (ImGui::IsItemDeactivated() && ImGui::IsMouseReleased(ImGuiMouseButton_Left) &&
        !ImGui::IsMouseDragPastThreshold(ImGuiMouseButton_Left))
        m_selectWhenKnown = true;

    if (m_press && m_selectWhenKnown)
    {
        m_session.selected = m_press->entity;
        m_selectWhenKnown = false;
        if (m_focusWhenKnown)
            if (const std::optional<SelectionInfo> info = m_session.selection())
                m_navigator.focus(info->center, std::max(info->radius * 10.0f, 3.0f));
        m_focusWhenKnown = false;
    }

    const ImVec2 delta = io.MouseDelta;
    if (active && m_press && (delta.x != 0.0f || delta.y != 0.0f))
    {
        const float dx = delta.x / m_imageRect.w, dy = delta.y / m_imageRect.w;
        const bool turning = ImGui::IsMouseDragging(ImGuiMouseButton_Left);
        const bool moving = ImGui::IsMouseDragging(ImGuiMouseButton_Right, 0.0f) ||
                            ImGui::IsMouseDragging(ImGuiMouseButton_Middle, 0.0f);
        if (moving || (turning && io.KeyShift && !m_navigator.flying)) m_navigator.pan(dx, -dy);
        else if (turning && m_navigator.flying) m_navigator.look(dx * 1.5f, -dy * 1.5f);
        else if (turning) m_navigator.orbit(dx * 4.0f, -dy * 4.0f);
    }

    if (hovered && io.MouseWheel != 0.0f) m_wheel += io.MouseWheel;
    if (m_wheel != 0.0f)
    {
        // One question for each burst of the wheel while the pointer stays still.
        const bool same = pointer.x == m_wheelPointer.x && pointer.y == m_wheelPointer.y;
        const double now = ImGui::GetTime();
        if (!m_wheelPoint || !same || now - m_wheelTime > 0.6)
        {
            if (m_asked == Asked::Nothing)
            {
                m_wheelPoint.reset();
                m_wheelPointer = pointer;
                m_wheelTime = now;
                ask(Asked::Wheel);
            }
        }
        else
        {
            m_navigator.zoom(m_wheel, *m_wheelPoint);
            m_wheel = 0.0f;
            m_wheelTime = now;
        }
    }

    if (ImGui::IsWindowFocused() && !io.WantTextInput && !io.KeyCtrl)
    {
        auto axis = [](ImGuiKey plus, ImGuiKey minus) {
            return static_cast<float>(ImGui::IsKeyDown(plus)) - static_cast<float>(ImGui::IsKeyDown(minus));
        };
        glm::vec3 direction(axis(ImGuiKey_D, ImGuiKey_A), axis(ImGuiKey_E, ImGuiKey_Q), axis(ImGuiKey_W, ImGuiKey_S));
        m_navigator.fly(direction * (io.KeyShift ? 4.0f : 1.0f), seconds);
    }
}

void Interface::imagePanel(float seconds, const std::string& busy)
{
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
    const bool visible = ImGui::Begin(kImage, nullptr, ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse |
                                                           ImGuiWindowFlags_NoNavInputs);
    ImGui::PopStyleVar();
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    const ImVec2 room = ImGui::GetContentRegionAvail();
    if (visible && room.x >= 16.0f && room.y >= 16.0f)
    {
        const glm::ivec2 panel(static_cast<int>(room.x), static_cast<int>(room.y));
        m_panelSizeAge = panel == m_panelSize ? m_panelSizeAge + seconds : 0.0f;
        m_panelSize = panel;
        if (m_fixedSize.x > 0)
        {
            m_session.wanted.width = m_fixedSize.x;
            m_session.wanted.height = m_fixedSize.y;
        }
        else if (m_panelSizeAge > 0.15f || !m_session.output())
        {
            // Not while the border is being dragged: every new size recreates the targets.
            m_session.wanted.width = panel.x;
            m_session.wanted.height = panel.y;
        }

        ImDrawList* list = ImGui::GetWindowDrawList();
        list->AddRectFilled(origin, ImVec2(origin.x + room.x, origin.y + room.y), IM_COL32(12, 13, 15, 255));
        if (m_session.output())
        {
            const float w = static_cast<float>(m_session.width()), h = static_cast<float>(m_session.height());
            float scale = std::min(room.x / w, room.y / h);
            if (w == static_cast<float>(panel.x) && h == static_cast<float>(panel.y)) scale = 1.0f;
            const ImVec2 size(w * scale, h * scale);
            const ImVec2 corner(origin.x + std::floor((room.x - size.x) * 0.5f),
                                origin.y + std::floor((room.y - size.y) * 0.5f));
            m_imageRect = ImVec4(corner.x, corner.y, size.x, size.y);
            list->AddImage(static_cast<ImTextureID>(m_session.output()), corner,
                           ImVec2(corner.x + size.x, corner.y + size.y), ImVec2(0, 1), ImVec2(1, 0));
            ImGui::SetCursorScreenPos(corner);
            ImGui::InvisibleButton("##input", size,
                                   ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight |
                                       ImGuiButtonFlags_MouseButtonMiddle);
            mouse(seconds);
        }

        // Messages over the image.
        const std::string& text = busy.empty() ? m_session.error : busy;
        if (!text.empty())
        {
            const float width = std::min(room.x * 0.8f, ImGui::GetFontSize() * 30.0f);
            ImGui::SetCursorScreenPos(ImVec2(origin.x + (room.x - width) * 0.5f, origin.y + room.y * 0.4f));
            ImGui::PushStyleColor(ImGuiCol_ChildBg, IM_COL32(28, 30, 35, 240));
            if (ImGui::BeginChild("##message", ImVec2(width, 0), ImGuiChildFlags_AutoResizeY | ImGuiChildFlags_Borders |
                                                                     ImGuiChildFlags_AlwaysUseWindowPadding))
            {
                ImGui::TextWrapped("%s", text.c_str());
                if (busy.empty() && ImGui::Button("Entendido")) m_session.error.clear();
            }
            ImGui::EndChild();
            ImGui::PopStyleColor();
        }
    }
    ImGui::End();
}

// ---------------------------------------------------------------- scene

void Interface::openFile(const std::string& path)
{
    SceneSettings settings = m_session.settings();
    settings.sceneType = "LOADED_SCENE";
    settings.sceneFile = path;
    settings.sphereCount = settings.cylinderCount = INT_MAX;  // the limits of the configuration belong to its scene
    settings.copiesX = settings.copiesY = settings.copiesZ = 1;
    settings.frameMode = m_mergeFrames ? "merge_all" : "first";
    m_session.openScene(settings);
}

void Interface::openConfig(const std::string& path)
{
    try
    {
        m_session.openScene(SceneConfigLoader::loadFromFile(path));
    }
    catch (const std::exception& e)
    {
        m_session.error = "No se pudo leer " + path + ": " + e.what();
        m_session.log(m_session.error);
    }
}

void Interface::askForFile()
{
    auto chosen = [](void* self, const char* const* files, int) {
        if (!files || !files[0]) return;
        auto* me = static_cast<Interface*>(self);
        std::lock_guard lock(me->m_dialogMutex);
        me->m_dialogFile = files[0];
    };
    static constexpr SDL_DialogFileFilter filters[] = {
        {"Moléculas", "pdb;cif;mmtf;gro;xyz;sdf;mol2;trr;xtc;nc;gz"}, {"Todos los archivos", "*"}};
    SDL_ShowOpenFileDialog(chosen, this, m_window, filters, 2, nullptr, false);
}

void Interface::saveView()
{
    const float distance = std::max(glm::distance(m_camera.getPosition(), m_navigator.pivot()), 1.0f);
    const scene::Checkpoint view(m_camera.getPosition(), m_camera.getPosition() + m_camera.getFront() * distance);
    std::error_code ignored;
    std::filesystem::create_directories("media", ignored);
    if (appendCheckpoint(kViewsFile, view)) m_views.push_back(view);
    m_session.log("Vista guardada en " + std::string(kViewsFile));
}

void Interface::saveImage()
{
    std::error_code ignored;
    std::filesystem::create_directories("media", ignored);
    std::vector<unsigned char> pixels(static_cast<size_t>(m_session.width()) * m_session.height() * 4);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glGetTextureImage(m_session.output(), 0, GL_RGBA, GL_UNSIGNED_BYTE, static_cast<GLsizei>(pixels.size()),
                      pixels.data());
    const std::string path =
        "media/" + m_session.version().id + "_" + std::to_string(static_cast<long long>(std::time(nullptr))) + ".bmp";
    const bool saved = harness::saveBmp(path, pixels.data(), m_session.width(), m_session.height(), true);
    m_session.log(saved ? "Imagen guardada en " + path : "No se pudo guardar " + path);
}

void Interface::scenePanel()
{
    if (ImGui::Begin(kScene, &m_showScene))
    {
        const SceneSettings& settings = m_session.settings();
        const bool file = settings.sceneType == "LOADED_SCENE";
        if (ImGui::CollapsingHeader("Contenido", ImGuiTreeNodeFlags_DefaultOpen))
        {
            const std::string name = file ? std::filesystem::path(settings.sceneFile).filename().string()
                                     : settings.sceneType == "GRID_SCENE"     ? "Grilla de prueba"
                                     : settings.sceneType == "PACKAGE_SCENE"  ? "Paquete de prueba"
                                     : settings.sceneType == "ASSEMBLY_SCENE" ? "Ensamble"
                                                                              : settings.sceneType;
            ImGui::TextWrapped("%s", name.c_str());
            ImGui::Text("Átomos: %s", thousands(m_session.atoms()).c_str());
            ImGui::Text("Enlaces: %s", thousands(m_session.bonds()).c_str());
            if (!m_session.scene().placements.empty())
                ImGui::Text("Copias: %s", thousands(m_session.scene().placements.size()).c_str());
            ImGui::Text("Radio: %.1f", m_session.bounds().radius);
        }
        if (ImGui::CollapsingHeader("Abrir", ImGuiTreeNodeFlags_DefaultOpen))
        {
            if (ImGui::Button("Abrir molécula…")) askForFile();
            ImGui::SameLine();
            if (ImGui::Button("Actualizar")) refreshFiles();
            ImGui::Checkbox("Unir todos los cuadros", &m_mergeFrames);
            tooltip("Si el archivo tiene varios cuadros, los dibuja juntos. Quitarlo permite reproducir la trayectoria.");
            for (const std::string& name : m_files)
                if (ImGui::Selectable((name + "##file").c_str(), file && name == settings.sceneFile)) openFile(name);
            if (!m_configs.empty()) muted("Configuraciones");
            for (const std::string& name : m_configs)
                if (ImGui::Selectable((name + "##config").c_str())) openConfig("assets/config/" + name);
        }
        cameraSection();
        playbackSection();
    }
    ImGui::End();
}

void Interface::cameraSection()
{
    if (!ImGui::CollapsingHeader("Cámara", ImGuiTreeNodeFlags_DefaultOpen)) return;
    ImGui::PushItemWidth(-ImGui::GetFontSize() * 6.0f);
    ImGui::SliderFloat("Ángulo", &m_camera.fov, 10.0f, 100.0f, "%.0f grados", ImGuiSliderFlags_AlwaysClamp);
    ImGui::SliderFloat("Velocidad", &m_navigator.flySpeed, 0.1f, 10.0f, "%.1f", ImGuiSliderFlags_Logarithmic);
    tooltip("Al volar. Además depende de la distancia al último punto tocado.");

    const std::vector<scene::Checkpoint>& path = m_session.scene().checkpoints;
    if (path.size() > 1)
    {
        const float last = static_cast<float>(path.size() - 1);
        m_pathPosition = std::min(m_pathPosition, last);
        if (ImGui::SliderFloat("Recorrido", &m_pathPosition, 0.0f, last, "%.1f", ImGuiSliderFlags_AlwaysClamp))
        {
            const size_t index = std::min(static_cast<size_t>(m_pathPosition), path.size() - 2);
            const float t = m_pathPosition - static_cast<float>(index);
            m_navigator.setPose(glm::mix(path[index].first, path[index + 1].first, t),
                                glm::mix(path[index].second, path[index + 1].second, t));
        }
        tooltip("Las posiciones de cámara que usan las mediciones.");
    }
    ImGui::PopItemWidth();

    if (ImGui::Button("Guardar vista")) saveView();
    for (size_t i = 0; i < m_views.size(); ++i)
    {
        const std::string name = "Vista " + std::to_string(i + 1);
        if (ImGui::Selectable(name.c_str())) m_navigator.setPose(m_views[i].first, m_views[i].second);
    }
}

void Interface::playbackSection()
{
    if (!ImGui::CollapsingHeader("Trayectoria")) return;
    Playback& playback = m_session.playback;
    if (!playback.reader)
    {
        muted(playback.unavailable);
        return;
    }
    if (ImGui::Button(playback.playing ? "Pausar" : "Reproducir")) playback.playing = !playback.playing;
    int frame = playback.frame;
    ImGui::PushItemWidth(-ImGui::GetFontSize() * 6.0f);
    if (ImGui::SliderInt("Cuadro", &frame, 0, static_cast<int>(playback.reader->frameCount()) - 1, "%d",
                         ImGuiSliderFlags_AlwaysClamp))
        m_session.showPlaybackFrame(frame);
    ImGui::SliderFloat("Por segundo", &playback.fps, 1.0f, 60.0f, "%.0f");
    ImGui::PopItemWidth();
}

// ---------------------------------------------------------------- properties

void Interface::propertiesPanel()
{
    if (ImGui::Begin(kProperties, &m_showProperties))
    {
        Wanted& wanted = m_session.wanted;
        ImGui::PushItemWidth(-ImGui::GetFontSize() * 7.5f);
        if (ImGui::CollapsingHeader("Aspecto", ImGuiTreeNodeFlags_DefaultOpen))
        {
            enumCombo("Representación", wanted.style.representation,
                      {"Como en el archivo", "Bolas y varillas", "Esferas completas", "Varillas"});
            enumCombo("Color", wanted.style.colorMode, {"Uniforme", "Por elemento"});
            ImGui::Checkbox("Átomos", &wanted.options.spheres);
            ImGui::SameLine();
            ImGui::Checkbox("Enlaces", &wanted.options.cylinders);
            ImGui::SameLine();
            ImGui::Checkbox("Tapas", &wanted.options.cylinderCaps);
            tooltip("Cierra los extremos sueltos de los enlaces.");
            ImGui::Checkbox("Sombra entre átomos", &wanted.effects.ambientOcclusion);
            if (wanted.effects.ambientOcclusion)
            {
                ImGui::Indent();
                ImGui::Checkbox("Suavizar", &wanted.effects.ambientOcclusionBlur);
                ImGui::SliderFloat("Alcance", &wanted.effects.aoRadius, 0.1f, 20.0f, "%.1f", ImGuiSliderFlags_Logarithmic);
                ImGui::Unindent();
            }
            ImGui::Checkbox("Contornos", &wanted.effects.outlines);
            tooltip("También resalta el átomo o enlace elegido.");
        }
        if (ImGui::CollapsingHeader("Versión", ImGuiTreeNodeFlags_DefaultOpen))
        {
            const Version& version = m_session.version();
            ImGui::TextUnformatted(version.name.c_str());
            muted(version.description);
            if (version.occlusion == render::OcclusionControl::None)
                muted("Esta versión no tiene descarte de lo oculto.");
            else if (version.occlusion == render::OcclusionControl::Flag)  // the others have it in their own options
                ImGui::Checkbox("Descartar lo oculto", &wanted.occlusion);
            if (render::Renderer* renderer = m_session.renderer())
            {
                ImGui::SeparatorText("Opciones propias");
                renderer->drawGui();
            }
        }
        ImGui::PopItemWidth();
        if (ImGui::CollapsingHeader("Selección", ImGuiTreeNodeFlags_DefaultOpen))
        {
            if (const std::optional<SelectionInfo> info = m_session.selection())
            {
                for (const std::string& line : info->lines) ImGui::TextWrapped("%s", line.c_str());
                if (ImGui::Button("Acercar"))
                    m_navigator.focus(info->center, std::max(info->radius * 10.0f, 3.0f));
                ImGui::SameLine();
                if (ImGui::Button("Soltar")) m_session.selected = render::NO_ENTITY;
            }
            else muted("Clic en un átomo o enlace para ver sus datos.");
        }
    }
    ImGui::End();
}

// ---------------------------------------------------------------- performance and log

void Interface::performancePanel()
{
    if (ImGui::Begin(kPerformance, &m_showPerformance))
    {
        auto plot = [&](const char* id, const char* title, const std::vector<float>& values) {
            ImGui::TableNextColumn();
            ImGui::Text("%s: %.2f ms", title, median(values));
            const float top = values.empty() ? 1.0f : *std::max_element(values.begin(), values.end());
            ImGui::PlotLines(id, values.data(), static_cast<int>(values.size()), 0, nullptr, 0.0f, top,
                             ImVec2(-1.0f, ImGui::GetTextLineHeight() * 3.0f));
        };
        if (ImGui::BeginTable("##times", 2))
        {
            plot("##frame", "Cuadro completo", m_frameMs);
            plot("##draw", m_session.measureGpu ? "Dibujo (medición exacta)" : "Dibujo (solo CPU)", m_drawMs);
            ImGui::EndTable();
        }

        ImGui::Checkbox("Medición exacta", &m_session.measureGpu);
        tooltip("Espera a que la tarjeta termine antes y después de dibujar. Da el tiempo real de la versión, "
                "pero baja los cuadros por segundo.");
        if (m_session.renderer())
        {
            const render::RenderStats stats = m_session.renderer()->stats();
            ImGui::SameLine(0.0f, ImGui::GetFontSize());
            ImGui::Text("Dibujados: %s átomos, %s enlaces", thousands(std::max(stats.drawnSpheres, 0)).c_str(),
                        thousands(std::max(stats.drawnCylinders, 0)).c_str());
        }
        ImGui::SameLine(0.0f, ImGui::GetFontSize());
        ImGui::Text("Último cambio: %.0f ms", m_session.switchMs());
        if (m_session.measureGpu && (m_fixedSize.x == 0 || vsync))
            ImGui::TextColored(kWarning, "Para comparar versiones conviene un tamaño de imagen fijo y sin vsync.");
    }
    ImGui::End();
}

void Interface::logPanel()
{
    if (ImGui::Begin(kLog, &m_showLog))
    {
        for (const std::string& line : m_session.messages()) ImGui::TextWrapped("%s", line.c_str());
        if (ImGui::GetScrollY() >= ImGui::GetScrollMaxY() - 1.0f) ImGui::SetScrollHereY(1.0f);
    }
    ImGui::End();
}

}  // namespace viewer
