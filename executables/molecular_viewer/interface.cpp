#include "interface.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <ctime>
#include <filesystem>

#include <imgui_internal.h>
#include <misc/cpp/imgui_stdlib.h>
#include <qrcodegen.hpp>

#include "render/param_widget.h"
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

/** Lower case and without accents, to search. */
std::string plain(const std::string& text)
{
    constexpr const char* accents[][2] = {{"á", "a"}, {"é", "e"}, {"í", "i"}, {"ó", "o"}, {"ú", "u"}, {"ü", "u"}, {"ñ", "n"},
                                          {"Á", "a"}, {"É", "e"}, {"Í", "i"}, {"Ó", "o"}, {"Ú", "u"}, {"Ü", "u"}, {"Ñ", "n"}};
    std::string result = text;
    for (const auto& [from, to] : accents)
        for (size_t at; (at = result.find(from)) != std::string::npos;) result.replace(at, 2, to);
    for (char& c : result)
        if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
    return result;
}

/** Draws a QR code of a width, with the white border that the cameras need. */
void qrCode(const std::string& text, float width)
{
    const qrcodegen::QrCode code = qrcodegen::QrCode::encodeText(text.c_str(), qrcodegen::QrCode::Ecc::MEDIUM);
    constexpr int border = 4;
    const float side = std::floor(width / static_cast<float>(code.getSize() + 2 * border));
    const float total = side * static_cast<float>(code.getSize() + 2 * border);
    const ImVec2 corner = ImGui::GetCursorScreenPos();
    ImDrawList* list = ImGui::GetWindowDrawList();
    list->AddRectFilled(corner, ImVec2(corner.x + total, corner.y + total), IM_COL32_WHITE);
    for (int y = 0; y < code.getSize(); ++y)
        for (int x = 0; x < code.getSize(); ++x)
        {
            if (!code.getModule(x, y)) continue;
            const ImVec2 at(corner.x + side * static_cast<float>(x + border), corner.y + side * static_cast<float>(y + border));
            list->AddRectFilled(at, ImVec2(at.x + side, at.y + side), IM_COL32_BLACK);
        }
    ImGui::Dummy(ImVec2(total, total));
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

Interface::Interface(SDL_Window* window, Session& session, Control& control, Camera& camera, Navigator& navigator, Phone& phone)
    : m_window(window), m_session(session), m_control(control), m_camera(camera), m_navigator(navigator), m_phone(phone)
{
    m_mergeFrames = session.settings().frameMode == "merge_all";
    refreshFiles();
}

void Interface::setFixedSize(int width, int height)
{
    Wanted& wanted = m_session.wanted;
    wanted.fitPanel = width <= 0;
    if (wanted.fitPanel) return;
    wanted.fixedWidth = width;
    wanted.fixedHeight = height;
}

ImVec4 Interface::optionRect(const std::string& id) const
{
    const auto at = m_optionRects.find(id);
    return at == m_optionRects.end() ? ImVec4(0, 0, 0, 0) : at->second;
}

std::string Interface::waitingValue(const std::string& id) const
{
    const auto at = m_waiting.find(id);
    return at == m_waiting.end() ? "" : render::toText(at->second);
}

void Interface::refreshFiles()
{
    m_files = filesIn("assets/molecules", false);
    m_configs = filesIn("assets/config", true);
    m_views = std::filesystem::exists(kViewsFile) ? loadCheckpoints(kViewsFile) : std::vector<scene::Checkpoint>{};
}

void Interface::draw(float seconds, const std::string& busy)
{
    const std::array measured{m_session.startNumber(), m_session.sceneNumber(), m_control.changeNumber()};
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

    m_optionRects.clear();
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
    if (m_showPhone) phoneWindow();
    if (m_showDemo) ImGui::ShowDemoWindow(&m_showDemo);

    if (!ImGui::GetIO().WantTextInput)
    {
        if (ImGui::IsKeyPressed(ImGuiKey_Tab, false) && ImGui::GetIO().KeyCtrl == false) m_showPanels = !m_showPanels;
        if (ImGui::IsKeyPressed(ImGuiKey_F8, false)) saveView();
        if (ImGui::IsKeyPressed(ImGuiKey_F, false)) m_control.push({Command::Action::FitAll});
        if (ImGui::IsKeyPressed(ImGuiKey_Backspace, false)) m_control.push({Command::Action::PreviousView});
        if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_Z)) m_control.push({Command::Action::Undo});
        if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_Y)) m_control.push({Command::Action::Redo});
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
        ImGui::Separator();
        if (ImGui::MenuItem("Abrir ajustes…")) askForSettings(false);
        tooltip("Escena, versión, opciones y cámara guardadas en un archivo. Lo que el archivo no dice vuelve a su valor inicial.");
        if (ImGui::MenuItem("Guardar ajustes…")) askForSettings(true);
        tooltip("Los programas separados también pueden leer ese archivo, con --config.");
        ImGui::Separator();
        if (ImGui::MenuItem("Guardar imagen", nullptr, false, m_session.output() != 0)) saveImage();
        ImGui::Separator();
        if (ImGui::MenuItem("Salir")) m_quit = true;
        ImGui::EndMenu();
    }
    if (ImGui::BeginMenu("Editar"))
    {
        if (ImGui::MenuItem("Deshacer", "Ctrl+Z", false, m_control.canUndo())) m_control.push({Command::Action::Undo});
        if (ImGui::MenuItem("Rehacer", "Ctrl+Y", false, m_control.canRedo())) m_control.push({Command::Action::Redo});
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
        if (ImGui::MenuItem("Ver todo", "F")) m_control.push({Command::Action::FitAll});
        if (ImGui::MenuItem("Vista anterior", "Retroceso", false, m_navigator.canGoBack()))
            m_control.push({Command::Action::PreviousView});
        if (ImGui::MenuItem("Guardar vista", "F8")) saveView();
        ImGui::EndMenu();
    }
    if (ImGui::BeginMenu("Teléfono"))
    {
        ImGui::MenuItem("Usar desde el teléfono…", nullptr, &m_showPhone);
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
            {"Retroceso", "volver a la vista anterior"},
            {"F8", "guardar la vista"},
            {"Ctrl+Z, Ctrl+Y", "deshacer o rehacer un cambio de opciones"},
            {"Ctrl+clic en una barra", "escribir el número"},
            {"Clic derecho en una opción", "su nombre y su valor inicial"},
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
                if (ImGui::Selectable(version.name.c_str(), i == m_session.wanted.version))
                    m_control.set("viewer.version", version.id);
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
        const Wanted& wanted = m_session.wanted;
        const Size* current = &kSizes[0];
        for (const Size& size : kSizes)
            if (!wanted.fitPanel && size.width == wanted.fixedWidth && size.height == wanted.fixedHeight) current = &size;
        const std::string other = std::to_string(wanted.fixedWidth) + " x " + std::to_string(wanted.fixedHeight);
        const bool listed = wanted.fitPanel || current != &kSizes[0];
        if (ImGui::BeginCombo("##size", listed ? current->name : other.c_str()))
        {
            for (const Size& size : kSizes)
                if (ImGui::Selectable(size.name, listed && &size == current))
                {
                    std::vector<Command> orders{{Command::Action::Set, "viewer.fit_panel", size.width ? "false" : "true"}};
                    if (size.width)
                    {
                        orders.push_back({Command::Action::Set, "render.screen_width", std::to_string(size.width)});
                        orders.push_back({Command::Action::Set, "render.screen_height", std::to_string(size.height)});
                    }
                    m_control.push(std::move(orders));
                }
            ImGui::EndCombo();
        }
        tooltip("Píxeles que se dibujan. Un tamaño fijo se muestra completo dentro del panel.");

        ImGui::SameLine(0.0f, unit);
        if (ImGui::RadioButton("Girar", !m_navigator.flying)) m_control.set("camera.fly", "false");
        tooltip("Arrastrar gira alrededor del punto tocado.");
        ImGui::SameLine();
        if (ImGui::RadioButton("Volar", m_navigator.flying)) m_control.set("camera.fly", "true");
        tooltip("Arrastrar gira la mirada. W A S D y Q E mueven la cámara.");
        ImGui::SameLine(0.0f, unit);
        if (ImGui::Button("Ver todo")) m_control.push({Command::Action::FitAll});
        ImGui::SameLine();
        ImGui::BeginDisabled(!m_navigator.canGoBack());
        if (ImGui::Button("Vista anterior")) m_control.push({Command::Action::PreviousView});
        ImGui::EndDisabled();
        tooltip("Vuelve a donde estaba la cámara antes del último salto.");
        ImGui::SameLine(0.0f, unit);
        ImGui::BeginDisabled(!m_control.canUndo());
        if (ImGui::Button("Deshacer")) m_control.push({Command::Action::Undo});
        ImGui::EndDisabled();
        tooltip("Quita el último cambio de opciones. No mueve la cámara.");
        ImGui::SameLine(0.0f, unit);
        bool vsync = m_session.wanted.vsync;
        if (ImGui::Checkbox("Vsync", &vsync)) m_control.set("viewer.vsync", vsync ? "true" : "false");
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
        if (m_phone.state() == Phone::State::On)
        {
            const PhoneServer::Status phone = m_phone.status();
            ImGui::SameLine();
            ImGui::TextColored(kWarning, "   |   Teléfono: %s", phone.connected ? phone.device.c_str() : "activado, nadie conectado");
        }
    }
    ImGui::End();
}

// ---------------------------------------------------------------- image

glm::vec3 Interface::pointUnder(const ImVec2& pointer) const
{
    return m_navigator.pointAt({(pointer.x - m_imageRect.x) / m_imageRect.z, (pointer.y - m_imageRect.y) / m_imageRect.w},
                               m_imageRect.z / m_imageRect.w);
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
        m_touched = true;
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
                m_navigator.focus(*info);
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

    if (hovered && io.MouseWheel != 0.0f)
    {
        m_touched = true;
        m_wheel += io.MouseWheel;
    }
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
        if (direction != glm::vec3(0.0f)) m_touched = true;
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
        // Not while the border is being dragged: every new size recreates the targets.
        if (m_session.wanted.fitPanel && (m_panelSizeAge > 0.15f || !m_session.output()))
        {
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

std::vector<Command> Interface::openCommands(const std::string& path) const
{
    const std::string all = std::to_string(INT_MAX);  // the limits of the configuration belong to its scene
    const std::pair<const char*, std::string> values[] = {
        {"scene.type", "LOADED_SCENE"}, {"scene.file", path},      {"scene.sphere_count", all}, {"scene.cylinder_count", all},
        {"scene.copies_x", "1"},        {"scene.copies_y", "1"},   {"scene.copies_z", "1"},
        {"scene.frame_mode", m_mergeFrames ? "merge_all" : "first"}};
    std::vector<Command> orders;
    for (const auto& [id, value] : values) orders.push_back({Command::Action::Set, id, value});
    return orders;
}

void Interface::openFile(const std::string& path)
{
    m_control.push(openCommands(path));
}

std::vector<std::string> Interface::sceneNames()
{
    refreshFiles();
    std::vector<std::string> names = m_files;
    names.insert(names.end(), m_configs.begin(), m_configs.end());
    return names;
}

void Interface::openScene(size_t index)
{
    if (index < m_files.size()) openFile(m_files[index]);
    else if (index - m_files.size() < m_configs.size())
        m_control.push({Command::Action::LoadFile, "assets/config/" + m_configs[index - m_files.size()]});
}

// The answers of the system dialogs come from another thread: they only leave orders.

void Interface::askForFile()
{
    auto chosen = [](void* self, const char* const* files, int) {
        if (files && files[0]) static_cast<Interface*>(self)->openFile(files[0]);
    };
    static constexpr SDL_DialogFileFilter filters[] = {
        {"Moléculas", "pdb;cif;mmtf;gro;xyz;sdf;mol2;trr;xtc;nc;gz"}, {"Todos los archivos", "*"}};
    SDL_ShowOpenFileDialog(chosen, this, m_window, filters, 2, nullptr, false);
}

void Interface::askForSettings(bool save)
{
    static constexpr SDL_DialogFileFilter filters[] = {{"Ajustes", "json"}, {"Todos los archivos", "*"}};
    if (!save)
    {
        auto chosen = [](void* self, const char* const* files, int) {
            if (files && files[0]) static_cast<Interface*>(self)->m_control.push({Command::Action::LoadFile, files[0]});
        };
        SDL_ShowOpenFileDialog(chosen, this, m_window, filters, 2, nullptr, false);
        return;
    }
    auto chosen = [](void* self, const char* const* files, int) {
        if (!files || !files[0]) return;
        std::string path = files[0];
        const size_t name = path.find_last_of("/\\") + 1;
        if (path.find('.', name) == std::string::npos) path += ".json";
        static_cast<Interface*>(self)->m_control.push({Command::Action::SaveFile, path});
    };
    SDL_ShowSaveFileDialog(chosen, this, m_window, filters, 2, nullptr);
}

void Interface::phoneWindow()
{
    using State = Phone::State;
    const float unit = ImGui::GetFontSize();
    ImGui::SetNextWindowSize(ImVec2(unit * 24.0f, 0.0f), ImGuiCond_Always);
    ImGui::SetNextWindowPos(ImGui::GetMainViewport()->GetCenter(), ImGuiCond_FirstUseEver, ImVec2(0.5f, 0.5f));
    if (ImGui::Begin("Teléfono###phone", &m_showPhone, ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoDocking))
    {
        const State state = m_phone.state();
        if (state == State::On)
        {
            const PhoneServer::Status status = m_phone.status();
            if (status.connected)
            {
                ImGui::TextWrapped("Conectado: %s", status.device.c_str());
                muted(m_phone.hasControl() ? "El teléfono tiene el control. Usar el mouse sobre la imagen lo recupera."
                                           : "El control está en este PC. El teléfono puede pedirlo.");
                muted(m_phone.videoOn() ? "Lo que se mueve llega como video." : "Lo que se mueve llega como imágenes sueltas.");
                if (ImGui::Button("Desconectar y olvidar")) m_phone.forget();
                tooltip("Cierra la conexión. Para volver, el teléfono tendrá que leer un código nuevo.");
            }
            else
            {
                ImGui::TextWrapped("Lee este código con la cámara del teléfono, que debe tener Tailscale encendido.");
                qrCode(m_phone.link(), ImGui::GetContentRegionAvail().x);
                ImGui::TextColored(kMuted, "Sirve una sola vez. Cambia en %.0f s.", m_phone.linkSeconds());
                if (ImGui::Button("Copiar el enlace")) ImGui::SetClipboardText(m_phone.link().c_str());
            }
            ImGui::SameLine();
            if (ImGui::Button("Desactivar")) m_phone.turnOff();
            if (status.rejected > 0) ImGui::TextColored(kWarning, "Conexiones rechazadas: %d", status.rejected);
        }
        else
        {
            muted("Muestra la imagen en el teléfono y permite moverla y cambiar opciones. Solo pueden entrar los equipos de tu red de Tailscale.");
            if (!m_phone.problem().empty()) ImGui::TextColored(kWarning, "%s", m_phone.problem().c_str());
            ImGui::BeginDisabled(state != State::Off);
            if (ImGui::Button(state == State::Off ? "Activar" : state == State::Starting ? "Activando…" : "Desactivando…")) m_phone.turnOn();
            ImGui::EndDisabled();
        }
    }
    ImGui::End();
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
                if (ImGui::Selectable((name + "##config").c_str()))
                    m_control.push({Command::Action::LoadFile, "assets/config/" + name});
        }
        cameraSection();
        playbackSection();
    }
    ImGui::End();
}

void Interface::cameraSection()
{
    if (!ImGui::CollapsingHeader("Cámara", ImGuiTreeNodeFlags_DefaultOpen)) return;
    ImGui::PushItemWidth(-ImGui::GetFontSize() * 8.0f);
    optionGroup(m_control.options(), "Cámara");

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
        if (ImGui::IsItemActivated()) m_navigator.remember();
        tooltip("Las posiciones de cámara que usan las mediciones.");
    }
    ImGui::PopItemWidth();

    if (ImGui::Button("Guardar vista")) saveView();
    for (size_t i = 0; i < m_views.size(); ++i)
    {
        const std::string name = "Vista " + std::to_string(i + 1);
        if (ImGui::Selectable(name.c_str()))
        {
            m_navigator.remember();
            m_navigator.setPose(m_views[i].first, m_views[i].second);
        }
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
    ImGui::PushItemWidth(-ImGui::GetFontSize() * 8.0f);
    if (ImGui::SliderInt("Cuadro", &frame, 0, static_cast<int>(playback.reader->frameCount()) - 1, "%d",
                         ImGuiSliderFlags_AlwaysClamp))
        m_session.showPlaybackFrame(frame);
    optionGroup(m_control.options(), "Trayectoria");
    ImGui::PopItemWidth();
}

// ---------------------------------------------------------------- properties

void Interface::optionControl(const Option& option)
{
    const auto waiting = m_waiting.find(option.id);
    const render::ParamValue now = option.get();
    const bool waits = waiting != m_waiting.end();
    if (waits) ImGui::PushStyleColor(ImGuiCol_Text, kWarning);
    const std::optional<render::ParamValue> value = render::paramWidget(option, waits ? waiting->second : now);
    if (waits) ImGui::PopStyleColor();
    const ImVec2 low = ImGui::GetItemRectMin(), high = ImGui::GetItemRectMax();
    m_optionRects[option.id] = ImVec4(low.x, low.y, high.x - low.x, high.y - low.y);

    if (ImGui::BeginPopupContextItem(("##menu_" + option.id).c_str()))
    {
        ImGui::TextColored(kMuted, "%s = %s", option.id.c_str(), render::toText(now).c_str());
        if (ImGui::MenuItem("Valor inicial", render::toText(option.initial).c_str(), false, now != option.initial))
            m_control.set(option.id, render::toText(option.initial));
        if (ImGui::MenuItem("Copiar para --set")) ImGui::SetClipboardText((option.id + "=" + render::toText(now)).c_str());
        ImGui::EndPopup();
    }

    if (!value) return;
    if (!option.slow) m_control.set(option.id, render::toText(*value));
    else if (*value == now) m_waiting.erase(option.id);
    else m_waiting[option.id] = *value;
}

void Interface::optionGroup(const std::vector<Option>& options, const std::string& group)
{
    const std::string version = m_session.version().id;
    bool more = false;
    for (const Option& option : options)
    {
        if (option.group != group || !option.usedBy(version)) continue;
        if (option.advanced) more = true;
        else optionControl(option);
    }
    if (!more || !ImGui::TreeNode(("Avanzado##" + group).c_str())) return;
    for (const Option& option : options)
        if (option.advanced && option.group == group && option.usedBy(version)) optionControl(option);
    ImGui::TreePop();
}

void Interface::foundOptions(const std::vector<Option>& options)
{
    const std::string wanted = plain(m_search);
    std::string group;
    bool any = false;
    for (const Option& option : options)
    {
        if (plain(option.label + ' ' + option.id + ' ' + option.group + ' ' + option.help).find(wanted) == std::string::npos) continue;
        any = true;
        const std::string title = option.usedBy(m_session.version().id) ? option.group : "De otras versiones";
        if (title != group) ImGui::SeparatorText(title.c_str());
        group = title;
        optionControl(option);
    }
    if (!any) muted("Ninguna opción coincide.");
}

void Interface::waitingOptions(const std::vector<Option>& options)
{
    // An option that is gone, or that someone else already changed to that value, waits no more.
    std::string names;
    for (auto at = m_waiting.begin(); at != m_waiting.end();)
    {
        const auto option = std::find_if(options.begin(), options.end(), [&](const Option& o) { return o.id == at->first; });
        if (option == options.end() || option->get() == at->second) at = m_waiting.erase(at);
        else
        {
            names += (names.empty() ? "" : ", ") + option->label;
            ++at;
        }
    }
    if (m_waiting.empty()) return;
    ImGui::PushStyleColor(ImGuiCol_Text, kWarning);
    ImGui::TextWrapped("Sin aplicar, porque pueden tardar: %s", names.c_str());
    ImGui::PopStyleColor();
    if (ImGui::Button("Aplicar"))
    {
        std::vector<Command> orders;
        for (const auto& [id, value] : m_waiting) orders.push_back({Command::Action::Set, id, render::toText(value)});
        m_control.push(std::move(orders));
        m_waiting.clear();
    }
    const ImVec2 low = ImGui::GetItemRectMin(), high = ImGui::GetItemRectMax();
    m_optionRects["apply"] = ImVec4(low.x, low.y, high.x - low.x, high.y - low.y);
    ImGui::SameLine();
    if (ImGui::Button("Descartar")) m_waiting.clear();
    ImGui::Separator();
}

void Interface::propertiesPanel()
{
    if (ImGui::Begin(kProperties, &m_showProperties))
    {
        const std::vector<Option> options = m_control.options();
        ImGui::SetNextItemWidth(-1.0f);
        ImGui::InputTextWithHint("##search", "Buscar una opción…", &m_search);
        waitingOptions(options);
        ImGui::PushItemWidth(-ImGui::GetFontSize() * 11.0f);
        if (!m_search.empty()) foundOptions(options);
        else
        {
            if (ImGui::CollapsingHeader("Aspecto", ImGuiTreeNodeFlags_DefaultOpen)) optionGroup(options, "Aspecto");
            if (ImGui::CollapsingHeader("Versión", ImGuiTreeNodeFlags_DefaultOpen))
            {
                const Version& version = m_session.version();
                ImGui::TextUnformatted(version.name.c_str());
                muted(version.description);
                if (version.occlusion == render::OcclusionControl::None) muted("Esta versión no tiene descarte de lo oculto.");
                optionGroup(options, "Versión");
                if (render::Renderer* renderer = m_session.renderer(); renderer && ImGui::TreeNode("Estado"))
                {
                    renderer->drawGui();
                    ImGui::TreePop();
                }
            }
            if (ImGui::CollapsingHeader("Escena")) optionGroup(options, "Escena");
            if (ImGui::CollapsingHeader("Visor")) optionGroup(options, "Visor");
        }
        ImGui::PopItemWidth();
        if (ImGui::CollapsingHeader("Selección", ImGuiTreeNodeFlags_DefaultOpen))
        {
            if (const std::optional<SelectionInfo> info = m_session.selection())
            {
                for (const std::string& line : info->lines) ImGui::TextWrapped("%s", line.c_str());
                if (ImGui::Button("Acercar"))
                    m_navigator.focus(*info);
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
        if (m_session.measureGpu && (m_session.wanted.fitPanel || m_session.wanted.vsync))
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
