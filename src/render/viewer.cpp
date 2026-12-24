#include "render/viewer.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "appSDLGL.h"
#include "molecule_loader/trajectory.h"
#include "render/param_widget.h"
#include "render/post_effects.h"
#include "render/profiling.h"
#include "render/profiling_navigation.h"
#include "scene/scene_data.h"
#include "scene/style.h"
#include "utils/math_defines.h"
#include "ux/cinematic/checkpoint_file.h"
#include "ux/camera_controller.h"
#include "ux/cinematic/benchmark.h"
#include "ux/harness/harness.h"
#include "ux/profiler/profiler.h"

namespace render
{

namespace
{

/// Mean sphere radius: the scale the outline depth threshold is derived from.
float meanRadius(const std::vector<glm::vec4>& spheres)
{
    if (spheres.empty()) return 1.0f;
    double sum = 0.0;
    for (const glm::vec4& sphere : spheres) sum += sphere.w;
    return static_cast<float>(sum / static_cast<double>(spheres.size()));
}

std::string elementName(const scene::SceneData& scene, uint32_t atom)
{
    const uint8_t z = atom < scene.atomicNumbers.size() ? scene.atomicNumbers[atom] : uint8_t(0);
    const std::string_view name = SymbolName[z < SymbolName.size() ? z : 0];
    return std::string(name) + " (Z=" + std::to_string(z) + ")";
}

/** Saves the depth and entity ids of a --screenshot frame as NumPy files next to its BMP. */
void saveTargets(const RenderTargets& targets, const std::string& shot, bool depth, bool ids, int width, int height)
{
    glMemoryBarrier(GL_ALL_BARRIER_BITS);
    std::vector<uint32_t> values(static_cast<size_t>(width) * height);
    const GLsizei bytes = static_cast<GLsizei>(values.size() * sizeof(uint32_t));
    glPixelStorei(GL_PACK_ALIGNMENT, 4);
    if (depth && targets.viewDepth == 0) std::cerr << "[harness] This pipeline gives no depth" << std::endl;
    if (depth && targets.viewDepth != 0)
    {
        glGetTextureImage(targets.viewDepth, 0, GL_RED, GL_FLOAT, bytes, values.data());
        harness::saveNpy(harness::siblingPath(shot, "_depth", ".npy"), values.data(), width, height, "<f4", true);
    }
    if (ids && targets.entityId == 0) std::cerr << "[harness] This pipeline gives no entity ids" << std::endl;
    if (ids && targets.entityId != 0)
    {
        glGetTextureImage(targets.entityId, 0, GL_RED_INTEGER, GL_UNSIGNED_INT, bytes, values.data());
        harness::saveNpy(harness::siblingPath(shot, "_id", ".npy"), values.data(), width, height, "<u4", true);
    }
}

/// Playback of the frames of the loaded file; absent when the scene cannot be animated.
struct Playback
{
    std::unique_ptr<TrajectoryReader> reader;
    std::string unavailable;  ///< Why there is no playback, when reader is null.
    bool playing = false;
    int frame = 0;
    float fps = 10.0f;
    float accumulator = 0.0f;
    std::vector<glm::vec3> positions;
};

Playback openPlayback(const SceneSettings& settings, const scene::SceneData& scene)
{
    Playback playback;
    playback.fps = settings.view.trajectoryFps;
    if (settings.sceneType != "LOADED_SCENE")
    {
        playback.unavailable = "Only for loaded molecule files.";
        return playback;
    }
    const int mode = parseFrameMode(settings.frameMode);
    if (mode == kMergeAllFrames)
    {
        // merge_all superimposes every frame, so there is no single frame to animate.
        playback.unavailable = "Set scene.frame_mode to \"first\" or a frame index.";
        return playback;
    }
    try
    {
        auto reader = std::make_unique<TrajectoryReader>(settings.getScenePath());
        if (reader->frameCount() < 2)
            playback.unavailable = "The file has a single frame.";
        else if (!reader->matches(static_cast<size_t>(mode), scene.spheres))
            playback.unavailable = "The scene's atoms differ from the file's frame (duplicates or atom cap).";
        else
        {
            playback.frame = mode;
            playback.reader = std::move(reader);
        }
    }
    catch (const std::exception& e)
    {
        playback.unavailable = e.what();
    }
    return playback;
}

int run(const ViewerInfo& info, const RendererFactory& createRenderer)
{
    const SceneSettings settings = SceneConfigLoader::loadDefault();
    scene::SceneData scene = scene::loadScene(settings);
    const bool placed = !scene.placements.empty();
    if (placed && !info.placements) scene::expandPlacements(scene);
    if (const std::string file = harness::checkpointsPath(); !file.empty()) scene.checkpoints = loadCheckpoints(file);
#if defined(PF_ENABLED)
    const profiling::Route route = profiling::routeFromOptions(scene.checkpoints);
    if (!route.checkpoints.empty()) scene.checkpoints = route.checkpoints;
#else
    if (!harness::routePath().empty() || !harness::recordRoutePath().empty() ||
        (!harness::curveName().empty() && harness::curveName() != "linear"))
        throw std::runtime_error("--route, --curve catmull_rom and --record-route need RASTER_PROFILER=ON");
#endif

    // Before the window loads OpenGL: its compute shaders are then compiled to record by SM.
    PF_SM_RECORD(std::getenv("RS_PROFILE_SM"));
    AppOpenGL window(info.title, settings.screenWidth, settings.screenHeight, true);
    // Before the renderer, so that it ends after the last GPU work and with the context alive.
    PF_SESSION(std::getenv("RS_PROFILE"), SDL_GL_GetProcAddress);
    Camera camera(settings.screenWidth, settings.screenHeight);
    camera.SetPosition(0.0f, 0.0f, 0.0f);
    if (placed) camera.setFar(1.0e6f);  // these scenes are far longer than the default
    CameraController cameraController(window, camera);

    // Pipelines build their shaders and buffers for one occlusion mode, so switching it
    // replaces the renderer and neither mode pays for the other.
    SceneSettings rendererSettings = settings;
    const bool methodOcclusion = info.occlusion == OcclusionControl::Method;
    const std::string occlusionMethod =
        settings.oocOcclusionMethod == "none" ? "hiz_two_phase" : settings.oocOcclusionMethod;
    bool occlusion = methodOcclusion ? settings.oocOcclusionMethod != "none" : settings.withOcclusionCulling;
    bool activeOcclusion = occlusion;

    // Declared after the window: the renderer owns GL objects and must go first.
    std::unique_ptr<Renderer> renderer = createRenderer(rendererSettings);
    int width = settings.screenWidth;
    int height = settings.screenHeight;
    renderer->resize(width, height);

    // The loaded scene stays as it was; the renderer gets the styled copy.
    scene::Style style = scene::styleFrom(settings.view);
    scene::SceneData styled = scene::applyStyle(scene, style);
    renderer->setScene(styled);

    int sphereCount = static_cast<int>(styled.spheres.size());
    int cylinderCount = static_cast<int>(styled.cylinders.size());
    std::cout << info.title << ": " << scene::atomCount(styled) << " spheres, " << cylinderCount << " cylinders" << std::endl;

    Benchmark benchmark(cameraController, scene.checkpoints);
#if defined(PF_ENABLED)
    benchmark.setCurve(route.curve);
    harness::setPathLength(route.distance, route.position);
#endif
    std::filesystem::create_directories(info.csvDirectory);
    Profiler profiler(window, info.csvDirectory + "/frame_times.csv", info.csvDirectory + "/process_times.csv",
                      sphereCount, cylinderCount, settings.downsampleLevel, settings.timerDuration);

    RenderStats stats;
    std::unordered_map<std::string, int*> sceneInfo = {
        {"Screen width", &width},
        {"Screen height", &height},
        {"Sphere count", &sphereCount},
        {"Visible spheres", &stats.visibleSpheres},
        {"Drawn spheres", &stats.drawnSpheres},
        {"Cylinder count", &cylinderCount},
        {"Visible cylinders", &stats.visibleCylinders},
        {"Drawn cylinders", &stats.drawnCylinders},
    };
    window.setupSceneInfoGui("Scene Info", sceneInfo);
    window.setupCameraGui("Camera Info", &camera);
    window.setupInputInfoGui("Input Info");
    window.setupBenchmarkInfoGui("Benchmark", &benchmark);

    // --- View controls -------------------------------------------------------------
    FrameOptions options;
    options.cylinderCaps = settings.view.cylinderCaps;

    static const char* const colorModes[] = {"Uniform", "CPK (by element)"};
    static const char* const representations[] = {"Default", "Ball and stick", "Space filling", "Licorice"};
    int colorModeIndex = static_cast<int>(style.colorMode);
    int representationIndex = static_cast<int>(style.representation);
    bool restyle = false;

    PostEffects::Params effects;
    effects.ambientOcclusion = settings.view.ambientOcclusion;
    effects.ambientOcclusionBlur = settings.view.ambientOcclusionBlur;
    effects.outlines = settings.view.outlines;
    effects.edgeDepth = 0.25f * meanRadius(styled.spheres);
    std::unique_ptr<PostEffects> postEffects;  // Built on first use: the default path never touches it.

    // Every technique that can be switched at run time: a checkbox and a key each.
    struct Toggle
    {
        const char* name;   ///< For the harness option --toggle.
        const char* label;
        Key key;
        bool* value;
        const bool* needs;  ///< Has no effect while this one is off; may be null.
    };
    std::vector<Toggle> toggles = {
        {"spheres", "Spheres (F1)", Key::F1, &options.spheres, nullptr},
        {"cylinders", "Cylinders (F2)", Key::F2, &options.cylinders, nullptr},
        {"cylinder_caps", "Cylinder caps (F3)", Key::F3, &options.cylinderCaps, &options.cylinders},
        {"ambient_occlusion", "Ambient occlusion (F4)", Key::F4, &effects.ambientOcclusion, nullptr},
        {"ambient_occlusion_blur", "Smooth ambient occlusion (F5)", Key::F5, &effects.ambientOcclusionBlur,
         &effects.ambientOcclusion},
        {"outlines", "Outlines (F6)", Key::F6, &effects.outlines, nullptr},
    };
    if (info.occlusion != OcclusionControl::None)
        toggles.push_back({"occlusion_culling", "Occlusion culling (F7)", Key::F7, &occlusion, nullptr});

    window.addGuiSection("View", [&] {
        for (const Toggle& toggle : toggles)
        {
            ImGui::BeginDisabled(toggle.needs && !*toggle.needs);
            ImGui::Checkbox(toggle.label, toggle.value);
            ImGui::EndDisabled();
        }
        restyle |= ImGui::Combo("Color mode", &colorModeIndex, colorModes, IM_ARRAYSIZE(colorModes));
        restyle |= ImGui::Combo("Representation", &representationIndex, representations,
                                IM_ARRAYSIZE(representations));
        if (effects.ambientOcclusion) ImGui::SliderFloat("AO radius", &effects.aoRadius, 0.5f, 10.0f);
    });

    // --- Saved poses ----------------------------------------------------------------
    // Run any pipeline with --checkpoints <file> to follow them.
    static constexpr const char* kCheckpointFile = "media/checkpoints.csv";
    bool savePose = false;
    std::string savedPoses;
#if defined(PF_ENABLED)
    // With the profiler a pose also goes to a path (--route), and F9 records every frame of a route.
    static constexpr const char* kPathFile = "media/checkpoints.json";
    static constexpr const char* kRouteFolder = "media/routes";
    profiling::RouteRecorder recorder;       // F9
    profiling::RouteRecorder timedRecorder;  // --record-route
    bool recording = false;
    bool toggleRecording = false;
    uint64_t recordingStart = 0;
#endif
    window.addGuiSection("Saved poses", [&] {
        savePose |= ImGui::Button("Save this pose (F8)");
#if defined(PF_ENABLED)
        toggleRecording |= ImGui::Button(recording ? "Stop recording the route (F9)" : "Record a route (F9)");
#endif
        if (!savedPoses.empty()) ImGui::TextUnformatted(savedPoses.c_str());
    });

    // --- Picking -------------------------------------------------------------------
    // Left click outside the panel. The camera is driven by the held right button, so the
    // two gestures never overlap.
    uint32_t selected = NO_ENTITY;
    bool pickPending = false;
    glm::ivec2 pickPixel(0);
    std::string pickStatus;

    window.addGuiSection("Selection", [&] {
        ImGui::TextUnformatted("Left click an atom or bond to select it.");
        if (!pickStatus.empty()) ImGui::TextUnformatted(pickStatus.c_str());
        const uint32_t atoms = static_cast<uint32_t>(styled.spheres.size());
        const uint32_t entities = atoms + static_cast<uint32_t>(styled.cylinders.size());
        uint32_t atom = 0;
        glm::vec3 position(0.0f);
        if (selected != NO_ENTITY && scene::placedAtom(styled, selected, atom, position))
        {
            ImGui::Text("Atom %u", selected);
            ImGui::Text("Element: %s", elementName(styled, atom).c_str());
            ImGui::Text("Position: %.3f %.3f %.3f", position.x, position.y, position.z);
            ImGui::Text("Radius: %.3f", styled.spheres[atom].w);
        }
        else if (selected == NO_ENTITY || selected >= entities)
        {
            ImGui::TextUnformatted("Nothing selected.");
        }
        else if (selected < atoms)
        {
            const glm::vec4& sphere = styled.spheres[selected];
            ImGui::Text("Atom %u", selected);
            ImGui::Text("Element: %s", elementName(styled, selected).c_str());
            ImGui::Text("Position: %.3f %.3f %.3f", sphere.x, sphere.y, sphere.z);
            ImGui::Text("Radius: %.3f", sphere.w);
        }
        else
        {
            const CylinderIndex& bond = styled.cylinders[selected - atoms];
            const bool valid = bond.sphereIndexA < atoms && bond.sphereIndexB < atoms;
            ImGui::Text("Bond %u", selected - atoms);
            if (valid)
            {
                const glm::vec3 a(styled.spheres[bond.sphereIndexA]);
                const glm::vec3 b(styled.spheres[bond.sphereIndexB]);
                ImGui::Text("Atom A: %u, %s", bond.sphereIndexA, elementName(styled, bond.sphereIndexA).c_str());
                ImGui::Text("Atom B: %u, %s", bond.sphereIndexB, elementName(styled, bond.sphereIndexB).c_str());
                ImGui::Text("Length: %.3f", glm::distance(a, b));
            }
            ImGui::Text("Radius: %.3f", bond.radius);
        }
    });

    // --- Trajectory ----------------------------------------------------------------
    Playback playback = openPlayback(settings, scene);
    bool frameChanged = false;
    window.addGuiSection("Trajectory", [&] {
        if (!playback.reader)
        {
            ImGui::TextUnformatted(playback.unavailable.c_str());
            return;
        }
        const int last = static_cast<int>(playback.reader->frameCount()) - 1;
        if (ImGui::Button(playback.playing ? "Pause" : "Play")) playback.playing = !playback.playing;
        frameChanged |= ImGui::SliderInt("Frame", &playback.frame, 0, last);
        ImGui::SliderFloat("Frames per second", &playback.fps, 1.0f, 60.0f);
    });

    // Moves the atoms to a frame of the file; false (and no playback from now on) if the
    // file or the pipeline cannot.
    auto showFrame = [&](int frame) {
        // The new positions go to the GPU here, outside any pass of the pipeline.
        PF_CUDA("Trajectory frame");
        if (!playback.reader->readPositions(static_cast<size_t>(frame), playback.positions))
        {
            playback.unavailable = "Frame " + std::to_string(frame) + " has a different atom count.";
            playback.reader.reset();
            return;
        }
        const size_t count = (std::min)(playback.positions.size(), styled.spheres.size());
        for (size_t i = 0; i < count; i++) styled.spheres[i] = glm::vec4(playback.positions[i], styled.spheres[i].w);
        if (!renderer->updateSpheres(styled.spheres))
        {
            playback.unavailable = "This pipeline cannot move atoms.";
            playback.reader.reset();
        }
    };

    window.addGuiSection("Pipeline", [&] {
        paramWidgets(renderer->params());
        renderer->drawGui();
    });

    PF_META("pipeline", info.title);
    PF_META("config", harness::configPath(""));
    PF_META("resolution", std::to_string(width) + "x" + std::to_string(height));
    PF_META("spheres", std::to_string(sphereCount));
    PF_META("cylinders", std::to_string(cylinderCount));
    bool running = true;
    while (running)
    {
        PF_FRAME();
        // The window is minimized while its size is 0.
        const int windowWidth = (std::max)(1, static_cast<int>(window.getWidth()));
        const int windowHeight = (std::max)(1, static_cast<int>(window.getHeight()));
        if (windowWidth != width || windowHeight != height)
        {
            width = windowWidth;
            height = windowHeight;
            camera.SetScrSize(width, height);
            renderer->resize(width, height);
            if (postEffects) postEffects->resize(width, height);
        }

        for (const Toggle& toggle : toggles)
            if (window.getInput().isKeyDown(toggle.key)) *toggle.value = !*toggle.value;
        std::string flipped;
        if (harness::consumeToggles(flipped))
        {
            for (const Toggle& toggle : toggles)
                if (("," + flipped + ",").find("," + std::string(toggle.name) + ",") != std::string::npos)
                    *toggle.value = !*toggle.value;
            // Whatever is not a view toggle may be an option of the pipeline.
            std::istringstream names(flipped);
            for (std::string name; std::getline(names, name, ',');)
            {
                if (name == "trajectory") playback.playing = playback.reader && !playback.playing;
                else renderer->toggleOption(name);
            }
        }

        if (occlusion != activeOcclusion)
        {
            activeOcclusion = occlusion;
            rendererSettings.withOcclusionCulling = occlusion;
            if (methodOcclusion) rendererSettings.oocOcclusionMethod = occlusion ? occlusionMethod : "none";
            renderer.reset();  // First, so both never hold GPU memory at once.
            renderer = createRenderer(rendererSettings);
            renderer->resize(width, height);
            renderer->setScene(styled);
        }

        if (restyle)
        {
            restyle = false;
            style.colorMode = static_cast<scene::ColorMode>(colorModeIndex);
            style.representation = static_cast<scene::Representation>(representationIndex);
            scene::SceneData next = scene::applyStyle(scene, style);
            // Keep the atoms where playback left them.
            for (size_t i = 0; i < next.spheres.size() && i < styled.spheres.size(); i++)
                next.spheres[i] = glm::vec4(glm::vec3(styled.spheres[i]), next.spheres[i].w);
            styled = std::move(next);
            renderer->setScene(styled);
            sphereCount = static_cast<int>(styled.spheres.size());
            cylinderCount = static_cast<int>(styled.cylinders.size());
            effects.edgeDepth = 0.25f * meanRadius(styled.spheres);
        }

        if (playback.reader)
        {
            if (playback.playing && playback.fps > 0.0f)
            {
                playback.accumulator += window.getInput().deltaTime;
                // Unattended runs move one step per drawn frame, so two runs draw the same atoms.
                const int steps = harness::active() ? 1 : static_cast<int>(playback.accumulator * playback.fps);
                if (steps > 0)
                {
                    playback.accumulator -= static_cast<float>(steps) / playback.fps;
                    playback.frame = static_cast<int>((playback.frame + steps) % playback.reader->frameCount());
                    frameChanged = true;
                }
            }
            if (frameChanged) showFrame(playback.frame);
            playback.playing &= playback.reader != nullptr;
        }
        frameChanged = false;

        const Input& input = window.getInput();
        if (input.mouseLeftClicked && !ImGui::GetIO().WantCaptureMouse)
        {
            pickPending = true;
            pickPixel = glm::ivec2(input.mousePosition.x, height - 1 - input.mousePosition.y);
        }

        cameraController.cameraUpdate();
        benchmark.update();
        // A path may say which frame of the molecular dynamics goes with each pose.
        if (const long long md = benchmark.mdFrame(); md >= 0 && playback.reader)
        {
            const int frame = static_cast<int>(md % static_cast<long long>(playback.reader->frameCount()));
            if (frame != playback.frame)
            {
                playback.frame = frame;
                showFrame(frame);
            }
        }
        [[maybe_unused]] const long long mdShown = playback.reader ? playback.frame : -1;
        PF_STEP(harness::timing(), benchmark.getPathPosition());
        PF_POSE(camera.getPosition(), camera.getFront(), camera.getUp(), camera.getFov());
        PF_MD_FRAME(mdShown);
        if (savePose || window.getInput().isKeyDown(Key::F8))
        {
            savePose = false;
            const bool saved = appendCheckpoint(kCheckpointFile, {camera.getPosition(), camera.getPosition() + camera.getFront()});
            savedPoses = saved ? "Saved in " + std::string(kCheckpointFile) : "Cannot write " + std::string(kCheckpointFile);
#if defined(PF_ENABLED)
            const bool inPath = profiling::appendWaypoint(kPathFile, camera.getPosition(), camera.getFront(),
                                                          camera.getUp(), camera.getFov(), mdShown);
            savedPoses += inPath ? " and " + std::string(kPathFile) : "; cannot write " + std::string(kPathFile);
#endif
        }
#if defined(PF_ENABLED)
        if (toggleRecording || window.getInput().isKeyDown(Key::F9))
        {
            toggleRecording = false;
            if (recording)
            {
                const std::string file = profiling::newRouteFile(kRouteFolder);
                savedPoses = recorder.write(file) ? "Route of " + std::to_string(recorder.size()) + " frames saved in " + file
                                                  : "Cannot write " + file;
                recorder.clear();
            }
            else
            {
                recordingStart = SDL_GetTicksNS();
                savedPoses = "Recording a route; F9 stops";
            }
            recording = !recording;
        }
        if (recording)
            recorder.add(camera.getPosition(), camera.getFront(), camera.getUp(), camera.getFov(), mdShown,
                         static_cast<double>(SDL_GetTicksNS() - recordingStart) * 1e-9);
        if (harness::active() && harness::timing() && !harness::recordRoutePath().empty())
            timedRecorder.add(camera.getPosition(), camera.getFront(), camera.getUp(), camera.getFov(), mdShown,
                              static_cast<double>(timedRecorder.size()));
#endif
        stats = renderer->stats();
        profiler.updateProfiler(benchmark.getCheckpointID(), stats.visibleSpheres, stats.drawnSpheres,
                                stats.visibleCylinders, stats.drawnCylinders);
        if (window.getInput().isKeyDown(Key::T)) profiler.startSavingNextFrames(benchmark.getCheckpointID());

        // Depth and entity ids cost the pipeline writes: ask for them only when used.
        const bool effectsOn = effects.ambientOcclusion || effects.outlines;
        std::string shot;
        const bool shotDue = harness::screenshotDue(shot);
        const bool captureDepth = shotDue && harness::captures("depth");
        const bool captureIds = shotDue && harness::captures("id");
        options.auxiliaryTargets = effectsOn || pickPending || captureDepth || captureIds;
        {
            PF_CPU("Render");
            renderer->render(camera, options);
        }
        const RenderTargets targets = renderer->targets();
        if (captureDepth || captureIds)
        {
            PF_CAPTURE();
            saveTargets(targets, shot, captureDepth, captureIds, width, height);
        }

        if (pickPending)
        {
            pickPending = false;
            if (targets.entityId == 0)
            {
                pickStatus = "This pipeline provides no entity ids.";
            }
            else if (pickPixel.x >= 0 && pickPixel.y >= 0 && pickPixel.x < width && pickPixel.y < height)
            {
                pickStatus.clear();
                uint32_t id = NO_ENTITY;
                glMemoryBarrier(GL_ALL_BARRIER_BITS);
                glGetTextureSubImage(targets.entityId, 0, pickPixel.x, pickPixel.y, 0, 1, 1, 1, GL_RED_INTEGER,
                                     GL_UNSIGNED_INT, sizeof(id), &id);
                selected = id;
            }
        }

        GLuint source = targets.framebuffer;
        if (effectsOn)
        {
            if (!postEffects)
            {
                postEffects = std::make_unique<PostEffects>();
                postEffects->resize(width, height);
            }
            effects.selectedEntity = selected;
            effects.fovYDegrees = camera.getFov();
            effects.aspect = static_cast<float>(width) / static_cast<float>(height);
            effects.farPlane = camera.getFar();
            const GLuint processed = postEffects->apply(targets, effects);
            if (processed != 0) source = processed;
        }

        glBindFramebuffer(GL_READ_FRAMEBUFFER, source);
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
        glViewport(0, 0, width, height);
        running = window.update();
    }
#if defined(PF_ENABLED)
    if (const std::string file = harness::recordRoutePath(); !file.empty())
        std::cout << (timedRecorder.write(file) ? "[harness] Route saved in " : "[harness] Could not write ") << file << std::endl;
    if (recording && recorder.size() > 0) recorder.write(profiling::newRouteFile(kRouteFolder));
#endif
    return 0;
}

} // namespace

int runViewer(const ViewerInfo& info, const RendererFactory& createRenderer)
{
    try
    {
        return run(info, createRenderer);
    }
    catch (const std::exception& e)
    {
        std::cerr << info.title << ": " << e.what() << std::endl;
        return 1;
    }
}

} // namespace render
