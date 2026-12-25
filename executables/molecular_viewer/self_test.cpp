#include "self_test.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <sstream>

#include "ux/harness/harness.h"

namespace viewer
{

namespace
{

using Pixels = std::vector<unsigned char>;  // RGBA, bottom row first

struct Difference
{
    double percent = 100.0;  ///< Pixels with a channel off by more than 8, as verification/compare.py.
    int worst = 255;
};

Difference difference(const Pixels& a, const Pixels& b)
{
    if (a.size() != b.size() || a.empty()) return {};
    size_t bad = 0;
    int worst = 0;
    for (size_t i = 0; i < a.size(); i += 4)
    {
        int delta = 0;
        for (int c = 0; c < 3; ++c) delta = std::max(delta, std::abs(int(a[i + c]) - int(b[i + c])));
        worst = std::max(worst, delta);
        bad += delta > 8;
    }
    return {100.0 * static_cast<double>(bad) / static_cast<double>(a.size() / 4), worst};
}

Pixels loadBmp(const std::string& path)
{
    SDL_Surface* file = SDL_LoadBMP(path.c_str());
    if (!file) return {};
    SDL_Surface* surface = SDL_ConvertSurface(file, SDL_PIXELFORMAT_RGBA32);
    SDL_DestroySurface(file);
    const size_t row = static_cast<size_t>(surface->w) * 4;
    Pixels pixels(row * surface->h);
    for (int y = 0; y < surface->h; ++y)
    {
        const auto* source = static_cast<const unsigned char*>(surface->pixels) + static_cast<size_t>(surface->pitch) * y;
        std::copy(source, source + row, pixels.begin() + row * (surface->h - 1 - y));
    }
    SDL_DestroySurface(surface);
    return pixels;
}

Pixels readOutput(const Session& session)
{
    Pixels pixels(static_cast<size_t>(session.width()) * session.height() * 4);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glGetTextureImage(session.output(), 0, GL_RGBA, GL_UNSIGNED_BYTE, static_cast<GLsizei>(pixels.size()), pixels.data());
    return pixels;
}

const char* option(int argc, char** argv, const char* name, const char* fallback)
{
    for (int i = 1; i + 1 < argc; ++i)
        if (std::strcmp(argv[i], name) == 0) return argv[i + 1];
    return fallback;
}

/** The first sphere along the ray of a pixel, computed one by one. Row 0 at the bottom. */
uint32_t sphereUnder(const std::vector<glm::vec4>& spheres, Camera& camera, glm::vec2 pixel, glm::vec2 size)
{
    const float top = std::tan(glm::radians(camera.getFov()) * 0.5f);
    const float x = (2.0f * (pixel.x + 0.5f) / size.x - 1.0f) * top * size.x / size.y;
    const float y = (2.0f * (pixel.y + 0.5f) / size.y - 1.0f) * top;
    const glm::dvec3 ray =
        glm::normalize(glm::dvec3(camera.getFront() + x * camera.getRight() + y * camera.getUp()));
    const glm::dvec3 origin(camera.getPosition());
    double nearest = 1e30;
    uint32_t found = render::NO_ENTITY;
    for (size_t i = 0; i < spheres.size(); ++i)
    {
        const glm::dvec3 offset = glm::dvec3(spheres[i]) - origin;
        const double along = glm::dot(offset, ray);
        const double radius = spheres[i].w;
        const double inside = radius * radius - (glm::dot(offset, offset) - along * along);
        if (inside < 0.0) continue;
        const double distance = along - std::sqrt(inside);
        if (distance * glm::dot(ray, glm::dvec3(camera.getFront())) < camera.getNear() || distance >= nearest) continue;
        nearest = distance;
        found = static_cast<uint32_t>(i);
    }
    return found;
}

class Checks
{
public:
    Checks(App& app, const std::string& folder) : m_app(app), m_folder(folder)
    {
        std::filesystem::create_directories(folder);
        m_csv.open(folder + "/results.csv");
        m_csv << "check,version,previous,value,ok\n";
    }

    void row(const std::string& check, const std::string& version, const std::string& previous, const std::string& value,
             bool ok)
    {
        m_csv << check << ',' << version << ',' << previous << ',' << value << ',' << (ok ? 1 : 0) << std::endl;
        if (!ok) std::cout << "FAILED " << check << " " << version << " after " << previous << ": " << value << std::endl;
        m_failed += !ok;
    }

    /** Runs frames and says whether nothing went wrong in them. */
    bool frames(int count)
    {
        const int before = m_app.apiErrors;
        for (int i = 0; i < count; ++i)
            if (!m_app.frame()) return false;
        const bool fine = m_app.apiErrors == before && m_app.session().error.empty() && m_app.session().renderer();
        m_app.session().error.clear();
        return fine;
    }

    void picture(const std::string& name)
    {
        m_app.screenshotPath = m_folder + "/" + name + ".bmp";
        m_app.frame();
    }

    void saveOutput(const std::string& name, const Pixels& pixels)
    {
        harness::saveBmp(m_folder + "/" + name + ".bmp", pixels.data(), m_app.session().width(),
                         m_app.session().height(), true);
    }

    int failed() const { return m_failed; }

private:
    App& m_app;
    std::string m_folder;
    std::ofstream m_csv;
    int m_failed = 0;
};

/** The image takes the size of its panel a moment after it stops changing. */
void waitForPanelSize(App& app)
{
    for (int i = 0; i < 40; ++i)
    {
        app.frame();
        SDL_Delay(8);
    }
}

/** Presses and releases the left button at a point of the window, through the panels. */
void click(App& app, ImVec2 point)
{
    for (const int step : {0, 0, 1, 1, 0, 0, 0})
    {
        app.fakeInput = [=] {
            ImGui::GetIO().AddMousePosEvent(point.x, point.y);
            ImGui::GetIO().AddMouseButtonEvent(0, step == 1);
        };
        app.frame();
    }
    app.fakeInput = nullptr;
}

/** Leaves the keyboard on a control with ctrl+click, writes over what it had and presses Enter. */
void type(App& app, ImVec4 rect, const std::string& text)
{
    ImGuiIO& io = ImGui::GetIO();
    const ImVec2 point(rect.x + std::min(rect.z * 0.25f, 40.0f), rect.y + rect.w * 0.5f);
    const std::vector<std::function<void()>> steps = {
        [&] { io.AddMousePosEvent(point.x, point.y); },
        [&] { io.AddKeyEvent(ImGuiMod_Ctrl, true); },
        [&] { io.AddMouseButtonEvent(0, true); },
        [&] { io.AddMouseButtonEvent(0, false); },
        [&] { io.AddKeyEvent(ImGuiKey_A, true); },
        [&] { io.AddKeyEvent(ImGuiKey_A, false); },
        [&] { io.AddKeyEvent(ImGuiMod_Ctrl, false); },
        [&] { io.AddInputCharactersUTF8(text.c_str()); },
        [] {},
        [&] { io.AddKeyEvent(ImGuiKey_Enter, true); },
        [&] { io.AddKeyEvent(ImGuiKey_Enter, false); },
        [] {},
        [] {},
    };
    for (const auto& step : steps)
    {
        app.fakeInput = [&] {
            io.AddMousePosEvent(point.x, point.y);
            step();
        };
        app.frame();
    }
    app.fakeInput = nullptr;
    app.frame();
}

/** Every option by name, as text. */
render::ParamTexts allOptions(App& app)
{
    render::ParamTexts values;
    for (const Option& option : app.control().options()) values[option.id] = render::toText(option.get());
    return values;
}

/** Another value that the option can take. */
render::ParamValue otherValue(const render::Param& param)
{
    const render::ParamValue now = param.get();
    if (const bool* flag = std::get_if<bool>(&now)) return !*flag;
    if (!param.choices.empty()) return param.choices[param.choices.front() == render::toText(now) ? 1 : 0];
    if (const int* whole = std::get_if<int>(&now))
        return param.min == param.max || *whole + 1 <= param.max ? *whole + 1 : *whole - 1;
    if (const float* real = std::get_if<float>(&now))
        return param.min == param.max || *real * 1.25f + 0.1f <= param.max ? *real * 1.25f + 0.1f : static_cast<float>(param.min);
    return now;
}

/** Options that do not rebuild the scene: the panel, --set, a file and undo must all agree. */
void checkOptions(App& app, Checks& checks, const std::string& version, const std::string& folder, int settle)
{
    Session& session = app.session();
    Control& control = app.control();
    checks.frames(settle);
    const render::ParamTexts before = allOptions(app);
    const Pixels picture = readOutput(session);
    const std::string kept = folder + "/settings_" + version + ".json", changedFile = folder + "/changed_" + version + ".json";
    control.push({Command::Action::SaveFile, kept});
    app.frame();

    // Every option one by one: by text, then back with undo.
    int tried = 0, wrong = 0;
    for (const Option& option : control.options())
    {
        const std::string section = option.id.substr(0, option.id.find('.'));
        const bool scene = section == "scene" || section == "grid" || section == "benchmark" || section == "geometry";
        if (scene || section == "camera" || option.id == "viewer.version" || !option.usedBy(version)) continue;
        // hiz_level has one value when the map has one level
        const std::string value = render::toText(otherValue(option)), old = before.at(option.id);
        if (value == old || !render::check(option, otherValue(option)).empty()) continue;
        ++tried;
        control.set(option.id, value);
        const bool fine = checks.frames(2);
        const Option* after = control.find(option.id);
        const std::string got = after ? render::toText(after->get()) : "gone";
        control.push({Command::Action::Undo});
        const bool fineBack = checks.frames(2);
        after = control.find(option.id);
        const std::string back = after ? render::toText(after->get()) : "gone";
        if (fine && fineBack && got == value && back == old) continue;
        ++wrong;
        std::cout << "option " << option.id << " was " << old << ", asked " << value << ", got " << got << ", undone " << back << std::endl;
    }
    checks.row("option_set_and_undo", version, std::to_string(tried) + " options", std::to_string(wrong), wrong == 0 && tried > 0);

    // The same values from --set texts and from a file.
    std::vector<Command> group;
    for (const Option& option : control.options())
    {
        const std::string section = option.id.substr(0, option.id.find('.'));
        if (section != "view" && section != "hybrid" && section != "optix" && section != "std" && section != "seq" && option.id != "outofcore.near_tiles")
            continue;
        if (option.id != "view.representation" && option.id != "view.spheres" && option.usedBy(version))
            group.push_back({Command::Action::Set, option.id, render::toText(otherValue(option))});
    }
    control.push(group);
    checks.frames(settle);
    const render::ParamTexts changed = allOptions(app);
    const Pixels changedPicture = readOutput(session);
    control.push({Command::Action::SaveFile, changedFile});
    app.frame();
    control.push({Command::Action::LoadFile, kept});
    bool fine = checks.frames(settle);
    const Difference same = difference(readOutput(session), picture);
    checks.row("load_gives_same_options", version, "-", "", fine && allOptions(app) == before);
    checks.row("load_gives_same_image_pct", version, "-", std::to_string(same.percent), same.percent <= 0.5);
    app.navigator().orbit(1.0f, 0.3f);  // the camera is also in the file
    control.push({Command::Action::LoadFile, changedFile});
    fine = checks.frames(settle);
    const Difference sameChanged = difference(readOutput(session), changedPicture);
    checks.row("file_equals_set", version, "-", "", fine && allOptions(app) == changed);
    checks.row("file_equals_set_image_pct", version, "-", std::to_string(sameChanged.percent), sameChanged.percent <= 0.5);
    checks.row("changed_image_differs_pct", version, "-", std::to_string(difference(changedPicture, picture).percent),
               difference(changedPicture, picture).percent > 0.5);
    control.push({Command::Action::LoadFile, kept});
    checks.frames(settle);
}

/** Walks every ordered pair of @p count versions, one step per pair. */
std::vector<size_t> everyPair(size_t count)
{
    std::vector<size_t> visits;
    std::vector<std::vector<bool>> done(count, std::vector<bool>(count, false));
    // Hierholzer: the complete directed graph always has such a closed walk.
    std::vector<size_t> stack{0};
    while (!stack.empty())
    {
        const size_t at = stack.back();
        size_t next = 0;
        while (next < count && (next == at || done[at][next])) ++next;
        if (next == count)
        {
            visits.push_back(at);
            stack.pop_back();
        }
        else
        {
            done[at][next] = true;
            stack.push_back(next);
        }
    }
    std::reverse(visits.begin(), visits.end());
    return visits;
}

}  // namespace

Version brokenVersion()
{
    Version version{"broken", "Versión de prueba que falla", "Solo existe en la prueba automática."};
    version.create = [](const SceneSettings&) -> std::unique_ptr<render::Renderer> {
        throw std::runtime_error("fallo de prueba");
    };
    return version;
}

int selfTest(App& app, const char* folder, int argc, char** argv)
{
    Session& session = app.session();
    Checks checks(app, folder);

    std::vector<size_t> chosen;
    const std::string only = option(argc, argv, "--only", "");
    for (size_t i = 0; i < session.versions().size(); ++i)
        if (session.versions()[i].unavailable.empty() && session.versions()[i].id != "broken" &&
            (only.empty() || ("," + only + ",").find("," + session.versions()[i].id + ",") != std::string::npos))
            chosen.push_back(i);
    if (chosen.empty()) throw std::runtime_error("--only names no available version");
    auto idOf = [&](size_t version) { return session.versions()[version].id; };
    // The out-of-core version needs frames to bring its blocks; the slow ones cannot have many.
    auto settle = [&](size_t version) { return session.versions()[version].id == "ooc" ? 160 : 4; };

    // --- Every pair of versions, against the separate programs.
    session.wanted.version = chosen[0];
    app.panels().setFixedSize(1024, 1024);
    checks.frames(3);
    const std::vector<scene::Checkpoint> path = session.scene().checkpoints;
    if (path.size() > 1)
    {
        const int pose = std::clamp(std::atoi(option(argc, argv, "--pose", "195")), 0, static_cast<int>(path.size()) - 1);
        app.navigator().setPose(path[pose].first, path[pose].second);
        app.camera().setFar(1000.0f);  // as the separate programs
    }
    const std::string references = option(argc, argv, "--ref", "");
    std::map<size_t, Pixels> expected;
    for (const size_t version : chosen)
        if (!references.empty()) expected[version] = loadBmp(references + "/" + idOf(version) + ".bmp");
    std::string previous = "-";
    for (const size_t step : everyPair(chosen.size()))
    {
        const size_t version = chosen[step];
        session.wanted.version = version;
        const bool fine = checks.frames(settle(version)) && session.versionIndex() == version;
        checks.row("switch_errors", idOf(version), previous, std::to_string(!fine), fine);
        const Pixels pixels = readOutput(session);
        if (!expected.count(version)) expected[version] = pixels;  // no reference: the first visit is one
        const Difference d = difference(pixels, expected[version]);
        checks.row("switch_image_pct", idOf(version), previous, std::to_string(d.percent), d.percent <= 0.5);
        checks.row("switch_ms", idOf(version), previous, std::to_string(session.switchMs()), true);
        if (d.percent > 0.5) checks.saveOutput("bad_" + idOf(version) + "_after_" + previous, pixels);
        previous = idOf(version);
    }

    // --- Changes of size.
    const int resizes = std::atoi(option(argc, argv, "--resizes", "200"));
    for (const size_t version : chosen)
    {
        session.wanted.version = version;
        checks.frames(2);
        bool fine = true;
        const int count = idOf(version) == "seq" || idOf(version) == "snd" ? std::min(resizes, 40) : resizes;
        for (int i = 0; i < count; ++i)
        {
            const int width = 320 + (i * 397) % 1601, height = 240 + (i * 613) % 1001;  // also odd sizes
            app.panels().setFixedSize(width, height);
            fine = checks.frames(2) && session.width() == width && session.height() == height && fine;
        }
        checks.row("resize_errors", idOf(version), std::to_string(count), std::to_string(!fine), fine);
        // Back to the first size the picture must be the same one.
        app.panels().setFixedSize(1024, 1024);
        checks.frames(settle(version));
        const Difference d = difference(readOutput(session), expected[version]);
        checks.row("resize_image_pct", idOf(version), "-", std::to_string(d.percent), d.percent <= 0.5);
    }

    // --- Picking through the mouse and the panel, against a search over every sphere.
    session.wanted.options.cylinders = false;
    for (const size_t version : chosen)
        for (const glm::ivec2 size : {glm::ivec2(1024, 1024), glm::ivec2(0, 0)})  // letterboxed and filling the panel
        {
            session.wanted.version = version;
            app.panels().setFixedSize(size.x, size.y);
            if (size.x == 0) waitForPanelSize(app);
            checks.frames(settle(version));
            const std::vector<glm::vec4>& spheres = session.scene().spheres;
            int right = 0, corners = 0, hits = 0, edges = 0;
            const float positions[] = {0.02f, 0.25f, 0.5f, 0.75f, 0.98f};
            for (const float v : positions)
                for (const float u : positions)
                {
                    const ImVec4 rect = app.panels().imageRect();
                    const ImVec2 point(std::floor(rect.x + u * rect.z) + 0.5f, std::floor(rect.y + v * rect.w) + 0.5f);
                    const glm::vec2 image(session.width(), session.height());
                    const glm::vec2 pixel(std::floor((point.x - rect.x) / rect.z * image.x),
                                          std::floor((1.0f - (point.y - rect.y) / rect.w) * image.y));
                    session.selected = render::NO_ENTITY;
                    click(app, point);
                    const uint32_t truth = sphereUnder(spheres, app.camera(), pixel, image);
                    const bool same = session.selected == truth;
                    right += same;
                    if (!same)
                    {
                        // Is it the edge of a neighbor, or something else?
                        float nearest = 99.0f;
                        for (float y = -2.0f; y <= 2.0f; y += 0.25f)
                            for (float x = -2.0f; x <= 2.0f; x += 0.25f)
                                if (sphereUnder(spheres, app.camera(), pixel + glm::vec2(x, y), image) == session.selected)
                                    nearest = std::min(nearest, std::max(std::abs(x), std::abs(y)));
                        std::cout << "pick " << idOf(version) << " pixel " << pixel.x << ' ' << pixel.y << " got "
                                  << session.selected << " expected " << truth << ", which is " << nearest
                                  << " pixels away" << std::endl;
                        edges += nearest <= 1.0f;
                    }
                    hits += truth != render::NO_ENTITY;
                    corners += same && (u < 0.1f || u > 0.9f) && (v < 0.1f || v > 0.9f);
                }
            const std::string where = size.x ? "letterbox" : "panel";
            checks.row("pick_corners_of_4", idOf(version), where, std::to_string(corners), corners == 4);
            checks.row("pick_right_of_25", idOf(version), where, std::to_string(right), right + edges == 25);
            checks.row("pick_edge_of_neighbor", idOf(version), where, std::to_string(edges), true);
            checks.row("pick_not_empty", idOf(version), where, std::to_string(hits), true);
        }
    session.wanted.options.cylinders = true;
    session.selected = render::NO_ENTITY;

    // --- What fails must leave the viewer working: a version that cannot start and a file that is not there.
    {
        session.wanted.version = chosen[0];
        checks.frames(3);
        const uint64_t atoms = session.atoms();
        session.wanted.version = session.versions().size() - 1;
        app.frame();
        const bool told = !session.error.empty();
        session.error.clear();
        const bool back = checks.frames(3) && session.versionIndex() == chosen[0];
        checks.row("failed_version_returns", idOf(chosen[0]), "-", std::to_string(told && back), told && back);
        app.panels().openFile("no_existe.pdb");
        app.frame();
        const bool toldFile = !session.error.empty();
        session.error.clear();
        const bool same = checks.frames(3) && session.atoms() == atoms;
        checks.row("missing_file_keeps_scene", idOf(chosen[0]), "-", std::to_string(toldFile && same), toldFile && same);
    }

    // --- Options.
    app.panels().setFixedSize(1024, 1024);
    for (const size_t version : chosen)
    {
        session.wanted.version = version;
        checkOptions(app, checks, idOf(version), folder, settle(version));
    }
    {
        Control& control = app.control();
        session.wanted.version = chosen[0];
        checks.frames(3);
        auto rejected = [&](const std::string& id, const std::string& text) {
            const render::ParamTexts before = allOptions(app);
            control.set(id, text);
            app.frame();
            const bool told = !session.error.empty();
            session.error.clear();
            checks.row("rejected", id, text, std::to_string(told), told && allOptions(app) == before);
        };
        rejected("view.no_such_option", "1");
        rejected("nothing", "1");
        rejected("view.ambient_occlusion_radius", "500");
        rejected("view.ambient_occlusion_radius", "abc");
        rejected("viewer.version", "none_like_this");
        control.push({Command::Action::LoadFile, "no_existe.json"});
        app.frame();
        const bool told = !session.error.empty();
        session.error.clear();
        checks.row("rejected", "missing_file", "-", std::to_string(told), told);

        // A value for a version that is not running waits for it.
        const auto std_ = std::find_if(chosen.begin(), chosen.end(), [&](size_t v) { return idOf(v) == "std"; });
        if (std_ != chosen.end() && *std_ != chosen[0])
        {
            control.set("std.count_frustum", "true");
            control.set("viewer.version", "std");
            const bool fine = checks.frames(3);
            const Option* option = control.find("std.count_frustum");
            const bool got = option && render::toText(option->get()) == "true";
            checks.row("value_waits_for_version", "std", "-", std::to_string(got), fine && got);
            control.set("std.count_frustum", "false");
            control.set("viewer.version", idOf(chosen[0]));
            checks.frames(3);
        }

        // By hand: a bar, a number and a text.
        control.set("view.ambient_occlusion", "true");
        const std::pair<const char*, const char*> typed[] = {
            {"view.ambient_occlusion_radius", "3.5"}, {"scene.sphere_count", "1234567"}, {"scene.file", "otro.pdb"}};
        for (const auto& [id, text] : typed)
        {
            app.panels().search(id);
            for (int i = 0; i < 3; ++i) app.frame();
            const std::string before = allOptions(app)[id];
            type(app, app.panels().optionRect(id), text);
            const bool slow = control.find(id)->slow;
            const std::string now = allOptions(app)[id], waits = app.panels().waitingValue(id);
            checks.row("typed", id, before, slow ? waits : now, slow ? now == before && waits == text : now == text && waits.empty());
        }
        app.panels().search("escena");
        app.frame();
        checks.picture("window_search");
        // The file is not there: its scene stays, and so do the options of the scene. The test scenes read no file,
        // and may have more atoms with the new limit.
        const bool reads = session.settings().sceneType == "LOADED_SCENE";
        const uint64_t atomsBefore = session.atoms();
        const ImVec4 apply = app.panels().optionRect("apply");
        click(app, ImVec2(apply.x + apply.z * 0.5f, apply.y + apply.w * 0.5f));
        const bool toldApply = !session.error.empty();
        session.error.clear();
        const std::string file = allOptions(app)["scene.file"];
        checks.row("apply_missing_file", idOf(chosen[0]), "-", file,
                   toldApply == reads && checks.frames(3) && (!reads || session.atoms() == atomsBefore) && (file == "otro.pdb") != reads);
        app.panels().search("");
        control.set("view.ambient_occlusion", "false");

        // Another molecule and back with undo; both times the viewer reads a file.
        const uint64_t atoms = session.atoms();
        const std::string molecule = option(argc, argv, "--other", "");
        if (!molecule.empty())
        {
            app.panels().openFile(molecule);
            const bool opened = checks.frames(3) && session.atoms() != atoms;
            control.push({Command::Action::Undo});
            const bool back = checks.frames(3) && session.atoms() == atoms;
            checks.row("open_and_undo", molecule, "-", std::to_string(opened) + std::to_string(back), opened && back);
        }
    }

    // --- Gestures: the pivot must not move on the screen, and the scene must follow the pointer.
    {
        Camera& camera = app.camera();
        auto project = [&](const glm::vec3& point) {
            const glm::vec4 clip = camera.getProjection() * camera.getView() * glm::vec4(point, 1.0f);
            return glm::vec2(clip) / clip.w;
        };
        const glm::vec3 position = camera.getPosition(), front = camera.getFront();
        const glm::vec3 pivot = position + front * 30.0f + camera.getRight() * 5.0f + camera.getUp() * 3.0f;
        app.navigator().setPivot(pivot);
        const glm::vec2 before = project(pivot);
        const glm::vec3 nearer = pivot - camera.getFront();
        const glm::vec2 nearerBefore = project(nearer);
        app.navigator().orbit(0.1f, -0.05f);
        const float moved = glm::distance(project(pivot), before);
        checks.row("orbit_pivot_shift", "-", "-", std::to_string(moved), moved < 1e-3f);
        const glm::vec2 follows = project(nearer) - nearerBefore;
        checks.row("orbit_follows_pointer", "-", "-", std::to_string(follows.x), follows.x > 0.0f && follows.y < 0.0f);
        const glm::vec2 dragStart = project(pivot);
        app.navigator().pan(0.1f, 0.2f);
        const glm::vec2 dragged = project(pivot) - dragStart;
        const float aspect = camera.SCR_WIDTH / camera.SCR_HEIGHT;
        const float error = std::abs(dragged.x * aspect - 0.2f) + std::abs(dragged.y - 0.4f);
        checks.row("pan_follows_pointer", "-", "-", std::to_string(error), error < 5e-3f);
        app.navigator().setPose(position, position + front * 30.0f);
    }

    // --- Pictures of the window.
    app.panels().setFixedSize(0, 0);
    app.navigator().fitAll(session.bounds(), false);
    for (const size_t version : chosen)
    {
        session.wanted.version = version;
        waitForPanelSize(app);
        checks.frames(settle(version));
        checks.picture("window_" + idOf(version));
    }
    session.wanted.version = chosen[0];
    session.wanted.style.colorMode = scene::ColorMode::Cpk;
    session.wanted.effects.ambientOcclusion = session.wanted.effects.outlines = true;
    checks.row("style_errors", idOf(chosen[0]), "-", "", checks.frames(30));
    checks.picture("window_style");
    app.panels().showPanels(false);
    waitForPanelSize(app);
    checks.picture("window_no_panels");

    // The code for the phone, without publishing anything out of this computer.
    Phone& phone = app.phone();
    phone.settings.onlyHere = true;
    phone.settings.port = 18769;
    phone.turnOn();
    checks.frames(60);
    app.panels().showPhone(true);
    checks.frames(5);
    checks.row("phone_on", "-", "-", phone.problem(), phone.state() == Phone::State::On);
    checks.picture("window_phone");
    phone.turnOff();
    checks.frames(60);
    checks.row("phone_off", "-", "-", "", phone.state() == Phone::State::Off);

    std::cout << (checks.failed() ? "SELF TEST FAILED: " + std::to_string(checks.failed()) : std::string("SELF TEST OK"))
              << std::endl;
    return checks.failed() ? 1 : 0;
}

}  // namespace viewer
