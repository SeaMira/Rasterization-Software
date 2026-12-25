// The viewer with every version of the rasterizer inside: see docs/molecular_viewer.md.

#include <SDL3/SDL.h>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "app.h"
#include "self_test.h"

namespace
{

/** The shaders and molecules are read relative to the folder that holds assets/. */
void enterAssetsFolder()
{
    namespace fs = std::filesystem;
    const char* base = SDL_GetBasePath();
    if (fs::exists("assets/shaders") || !base) return;
    for (fs::path folder = fs::path(base); folder != folder.parent_path(); folder = folder.parent_path())
        if (fs::exists(folder / "assets/shaders"))
        {
            fs::current_path(folder);
            return;
        }
}

const char* option(int argc, char** argv, const char* name)
{
    for (int i = 1; i + 1 < argc; ++i)
        if (std::strcmp(argv[i], name) == 0) return argv[i + 1];
    return nullptr;
}

bool flag(int argc, char** argv, const char* name)
{
    return std::any_of(argv + 1, argv + argc, [&](const char* text) { return std::strcmp(text, name) == 0; });
}

/** Turns the phone on without the window, and writes the link. */
void phoneFromConsole(viewer::App& app, int argc, char** argv)
{
    viewer::Phone& phone = app.phone();
    phone.settings.onlyHere = flag(argc, argv, "--phone-only-here");
    phone.settings.video = !flag(argc, argv, "--phone-no-video");
    if (const char* port = option(argc, argv, "--phone-port")) phone.settings.port = std::stoi(port);
    if (const char* minutes = option(argc, argv, "--phone-minutes")) phone.settings.keySeconds = 60.0 * std::stod(minutes);
    phone.turnOn();
    while (phone.state() == viewer::Phone::State::Starting && app.frame()) {}
    if (phone.state() == viewer::Phone::State::On) std::cout << "[phone] " << phone.link() << std::endl;
    else std::cerr << "[phone] " << phone.problem() << std::endl;
}

}  // namespace

int main(int argc, char** argv)
{
    const char* test = option(argc, argv, "--self-test");
    try
    {
        enterAssetsFolder();
        std::vector<viewer::Version> list = viewer::allVersions(argc, argv);
        if (test) list.push_back(viewer::brokenVersion());
        viewer::App app(std::move(list), test != nullptr, flag(argc, argv, "--minimized"));
        if (const char* wanted = option(argc, argv, "--version"))
        {
            const auto& versions = app.session().versions();
            size_t i = 0;
            while (i < versions.size() && versions[i].id != wanted) ++i;
            if (i == versions.size()) throw std::runtime_error(std::string("No existe la versión ") + wanted);
            app.session().wanted.version = i;
        }
        std::vector<viewer::Command> sets;
        for (int i = 1; i < argc; ++i)
        {
            if (std::strcmp(argv[i], "--set") != 0) continue;
            const std::string text = i + 1 < argc ? argv[++i] : "";
            const size_t equals = text.find('=');
            if (equals == std::string::npos) throw std::runtime_error("Se esperaba --set sección.opción=valor");
            sets.push_back({viewer::Command::Action::Set, text.substr(0, equals), text.substr(equals + 1)});
        }
        app.control().push(std::move(sets));
        if (test) return viewer::selfTest(app, test, argc, argv);
        app.ignoreMeasurements = flag(argc, argv, "--ignore-measurements");
        if (flag(argc, argv, "--phone")) phoneFromConsole(app, argc, argv);
        while (app.frame()) {}
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << "Error: " << e.what() << std::endl;
        if (!test) SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_ERROR, "Visor molecular", e.what(), nullptr);
        return 1;
    }
}
