#include "ux/harness/harness.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <vector>

#include <SDL3/SDL.h>

namespace harness {
namespace {

/** Stages of an unattended run, in order. */
enum class Stage { Shots, Warmup, Timed, Done };

struct State {
    std::string config;
    std::string screenshot;
    std::string frameCsv;
    std::string toggles;
    std::string checkpointsFile;
    std::string route;
    std::string curve;
    std::string recordRoute;
    std::string capture;
    std::function<double(double)> lengthAt;    // with positionAt: constant speed along the path
    std::function<double(double)> positionAt;
    long totalFrames = 0;
    std::vector<long> poses{0};
    long frames = 0;
    double seconds = 0.0;
    double hold = -1.0;            // >= 0: the timed frames stay at this checkpoint...
    double holdStep = 0.0;         // ...moving this much (in checkpoints) back and forth every frame
    double poseStep = 0.0;         // screenshots: path distance per frame with which the pose is reached
    double pathFirst = 0.0;        // the timed frames go from here...
    double pathLast = -1.0;        // ...to here (checkpoints); negative: the whole path
    long warmup = 60;
    bool vsyncOff = true;
    bool profiler = false;
    bool active = false;

    Stage stage = Stage::Done;
    std::size_t shot = 0;          // index into poses while in Stage::Shots
    long frame = 0;                // frames finished inside the current stage
    bool realtimeReset = false;    // the path was rewound before real-time timing
    bool profilerPending = false;
    std::size_t checkpoints = 0;
    std::uint64_t lastCounter = 0;
    std::uint64_t timedStart = 0;
    std::vector<double> times;
    std::vector<double> positions; // path position of each timed frame
    double position = 0.0;
};

std::vector<std::string> commandLine()
{
    std::vector<std::string> args;
#ifdef _WIN32
    for (int i = 1; i < __argc; ++i) args.emplace_back(__argv[i]);
#else
    std::ifstream file("/proc/self/cmdline", std::ios::binary);
    std::string arg;
    for (bool first = true; std::getline(file, arg, '\0'); first = false)
        if (!first) args.push_back(arg);
#endif
    return args;
}

std::string option(const std::vector<std::string>& args, const std::string& name)
{
    for (std::size_t i = 0; i + 1 < args.size(); ++i)
        if (args[i] == "--" + name) return args[i + 1];

    std::string variable = "RS_" + name;
    for (char& c : variable) c = c == '-' ? '_' : static_cast<char>(SDL_toupper(c));
    const char* value = std::getenv(variable.c_str());
    return value ? value : "";
}

State parse()
{
    State s;
    const std::vector<std::string> args = commandLine();
    s.config = option(args, "config");
    s.screenshot = option(args, "screenshot");
    s.frameCsv = option(args, "frame-csv");
    s.toggles = option(args, "toggle");
    s.checkpointsFile = option(args, "checkpoints");
    s.route = option(args, "route");
    s.curve = option(args, "curve");
    s.recordRoute = option(args, "record-route");
    s.capture = option(args, "capture");
    s.frames = std::atol(option(args, "frames").c_str());
    s.seconds = std::atof(option(args, "seconds").c_str());
    const std::string hold = option(args, "hold");
    if (!hold.empty()) s.hold = std::atof(hold.c_str());
    s.holdStep = std::atof(option(args, "hold-step").c_str());
    s.poseStep = std::atof(option(args, "pose-step").c_str());
    const std::string path = option(args, "path");
    if (const std::size_t comma = path.find(','); comma != std::string::npos) {
        s.pathFirst = std::max(0.0, std::atof(path.substr(0, comma).c_str()));
        s.pathLast = std::atof(path.substr(comma + 1).c_str());
    }
    const std::string warmup = option(args, "warmup");
    if (!warmup.empty()) s.warmup = std::max(1L, std::atol(warmup.c_str()));
    s.vsyncOff = option(args, "vsync") != "keep";
    s.profiler = option(args, "profiler") == "1";

    const std::string poses = option(args, "poses");
    if (!poses.empty()) {
        s.poses.clear();
        std::stringstream list(poses);
        for (std::string item; std::getline(list, item, ',');)
            s.poses.push_back(std::atol(item.c_str()));
    }

    s.active = s.frames > 0 || s.seconds > 0.0 || !s.screenshot.empty();
    if (s.active) s.stage = s.screenshot.empty() ? Stage::Warmup : Stage::Shots;
    return s;
}

State& state()
{
    static State s = parse();
    return s;
}

std::string shotPath(const State& s)
{
    if (s.shot == 0) return s.screenshot;
    const std::size_t dot = s.screenshot.find_last_of('.');
    const std::string suffix = "_p" + std::to_string(s.poses[s.shot]);
    if (dot == std::string::npos) return s.screenshot + suffix;
    return s.screenshot.substr(0, dot) + suffix + s.screenshot.substr(dot);
}

void report(const State& s)
{
    if (!s.frameCsv.empty()) {
        std::ofstream file(s.frameCsv);
        file << "frame,path_position,ms\n";
        for (std::size_t i = 0; i < s.times.size(); ++i)
            file << i << ',' << s.positions[i] << ',' << s.times[i] << '\n';
        if (!file) std::cerr << "[harness] Could not write " << s.frameCsv << std::endl;
    }
    if (s.times.empty()) return;
    std::vector<double> sorted = s.times;
    std::sort(sorted.begin(), sorted.end());
    std::cout << "[harness] frames=" << sorted.size() << " checkpoints=" << s.checkpoints
              << " median_ms=" << sorted[sorted.size() / 2] << std::endl;
}

} // namespace

bool active() { return state().active; }

std::string configPath(const std::string& fallback)
{
    return state().config.empty() ? fallback : state().config;
}

std::string checkpointsPath() { return state().checkpointsFile; }

std::string routePath() { return state().route; }

std::string curveName() { return state().curve; }

std::string recordRoutePath() { return state().recordRoute; }

bool captures(const std::string& kind)
{
    const std::string& list = state().capture;
    if (list.empty()) return kind == "color";
    return ("," + list + ",").find("," + kind + ",") != std::string::npos;
}

void setPathLength(std::function<double(double)> distance, std::function<double(double)> position)
{
    State& s = state();
    s.lengthAt = distance && position ? std::move(distance) : nullptr;
    s.positionAt = s.lengthAt ? std::move(position) : nullptr;
}

bool timing() { return !state().active || state().stage == Stage::Timed; }

bool disableVsync() { return state().active && state().vsyncOff; }

bool cameraPose(std::size_t checkpointCount, std::size_t& index, float& progress)
{
    State& s = state();
    if (!s.active || s.stage == Stage::Done || checkpointCount < 2) return false;
    s.checkpoints = checkpointCount;

    const long segments = static_cast<long>(checkpointCount) - 1;
    double position = 0.0;
    if (s.stage == Stage::Shots) {
        long pose = s.poses[s.shot];
        if (pose < 0) pose += static_cast<long>(checkpointCount);
        position = static_cast<double>(std::clamp(pose, 0L, segments));
        // The last frame, the one that is saved, is exactly at the pose.
        position = std::clamp(position - static_cast<double>(s.warmup - 1 - s.frame) * s.poseStep,
                              0.0, static_cast<double>(segments));
    } else if (s.stage == Stage::Warmup) {
        position = s.hold >= 0.0 ? s.hold : s.pathFirst;
    } else if (s.stage == Stage::Timed) {
        if (s.frames <= 0) {
            // Real-time mode: rewind once, then let the application move the camera.
            if (s.realtimeReset) return false;
            s.realtimeReset = true;
        } else {
            const double last = s.pathLast >= 0.0 ? std::min<double>(s.pathLast, segments) : segments;
            if (s.hold >= 0.0) {
                position = s.hold + (s.frame % 2) * s.holdStep;
            } else if (s.positionAt) {
                const double first = s.lengthAt(s.pathFirst);
                position = s.positionAt(first + s.frame * (s.lengthAt(last) - first) / s.frames);
            } else {
                position = s.pathFirst + s.frame * (last - s.pathFirst) / s.frames;
            }
        }
    }

    s.position = position;
    index = static_cast<std::size_t>(std::min(static_cast<long>(position), segments - 1));
    progress = static_cast<float>(position - static_cast<double>(index));
    return true;
}

bool screenshotDue(std::string& path)
{
    State& s = state();
    if (!s.active || s.stage != Stage::Shots || s.frame + 1 < s.warmup) return false;
    path = shotPath(s);
    return true;
}

std::string siblingPath(const std::string& path, const std::string& suffix, const std::string& extension)
{
    const std::size_t slash = path.find_last_of("/\\");
    const std::size_t dot = path.find_last_of('.');
    const bool hasExtension = dot != std::string::npos && (slash == std::string::npos || dot > slash);
    return (hasExtension ? path.substr(0, dot) : path) + suffix + extension;
}

bool saveNpy(const std::string& path, const void* values, int width, int height, const char* type, bool bottomUp)
{
    // Version 1.0 of the format: magic, length of the header, a Python dict padded to 64 bytes.
    std::string header = std::string("{'descr': '") + type + "', 'fortran_order': False, 'shape': (" +
                         std::to_string(height) + ", " + std::to_string(width) + "), }";
    header.append(63 - (10 + header.size()) % 64, ' ');
    header += '\n';
    std::ofstream file(path, std::ios::binary);
    file.write("\x93NUMPY\x01\x00", 8);
    const std::uint16_t length = static_cast<std::uint16_t>(header.size());
    const char little[2] = {static_cast<char>(length & 0xFF), static_cast<char>(length >> 8)};
    file.write(little, 2);
    file << header;
    const std::size_t row = static_cast<std::size_t>(width) * 4;
    for (int y = 0; y < height; ++y)
        file.write(static_cast<const char*>(values) + row * static_cast<std::size_t>(bottomUp ? height - 1 - y : y),
                   static_cast<std::streamsize>(row));
    file.close();
    if (!file) std::cerr << "[harness] Could not save " << path << std::endl;
    return static_cast<bool>(file);
}

bool saveBmp(const std::string& path, const unsigned char* rgba, int width, int height, bool bottomUp)
{
    SDL_Surface* surface = SDL_CreateSurface(width, height, SDL_PIXELFORMAT_RGBA32);
    if (!surface) return false;
    const std::size_t row = static_cast<std::size_t>(width) * 4;
    for (int y = 0; y < height; ++y) {
        const unsigned char* src = rgba + row * static_cast<std::size_t>(bottomUp ? height - 1 - y : y);
        unsigned char* dst = static_cast<unsigned char*>(surface->pixels) + static_cast<std::size_t>(surface->pitch) * y;
        std::copy(src, src + row, dst);
        for (int x = 0; x < width; ++x) dst[x * 4 + 3] = 255;
    }
    const bool saved = SDL_SaveBMP(surface, path.c_str());
    SDL_DestroySurface(surface);
    if (!saved) std::cerr << "[harness] Could not save " << path << ": " << SDL_GetError() << std::endl;
    return saved;
}

bool consumeToggles(std::string& names)
{
    State& s = state();
    if (!s.active || s.toggles.empty() || s.totalFrames < 2) return false;
    names.swap(s.toggles);
    s.toggles.clear();
    return true;
}

bool consumeProfilerStart()
{
    State& s = state();
    if (!s.profilerPending) return false;
    s.profilerPending = false;
    return true;
}

bool endFrame()
{
    State& s = state();
    if (!s.active) return true;

    const std::uint64_t now = SDL_GetPerformanceCounter();
    const double frequency = static_cast<double>(SDL_GetPerformanceFrequency());
    const double ms = 1000.0 * static_cast<double>(now - s.lastCounter) / frequency;
    s.lastCounter = now;
    ++s.frame;
    ++s.totalFrames;

    switch (s.stage) {
    case Stage::Shots:
        if (s.frame >= s.warmup) {
            s.frame = 0;
            if (++s.shot >= s.poses.size())
                s.stage = (s.frames > 0 || s.seconds > 0.0) ? Stage::Warmup : Stage::Done;
        }
        break;
    case Stage::Warmup:
        if (s.frame >= s.warmup) {
            s.frame = 0;
            s.stage = Stage::Timed;
            s.timedStart = now;
            s.profilerPending = s.profiler;
        }
        break;
    case Stage::Timed: {
        s.times.push_back(ms);
        // In real-time mode the camera position is owned by the application.
        s.positions.push_back(s.frames > 0 ? s.position : 0.0);
        const bool framesDone = s.frames > 0 && s.frame >= s.frames;
        const bool timeDone = s.frames <= 0 && (now - s.timedStart) / frequency >= s.seconds;
        if (framesDone || timeDone) {
            s.stage = Stage::Done;
            report(s);
        }
        break;
    }
    case Stage::Done:
        break;
    }
    return s.stage != Stage::Done;
}

} // namespace harness
