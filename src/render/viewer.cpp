#include "render/viewer.h"

#include <algorithm>
#include <filesystem>
#include <iostream>
#include <unordered_map>
#include <utility>

#include "appSDLGL.h"
#include "scene/scene_data.h"
#include "ux/camera_controller.h"
#include "ux/cinematic/benchmark.h"
#include "ux/profiler/profiler.h"

namespace render
{

namespace
{

int run(const ViewerInfo& info, const RendererFactory& createRenderer)
{
    const SceneSettings settings = SceneConfigLoader::loadDefault();
    scene::SceneData scene = scene::loadScene(settings);

    AppOpenGL window(info.title, settings.screenWidth, settings.screenHeight, true);
    Camera camera(settings.screenWidth, settings.screenHeight);
    camera.SetPosition(0.0f, 0.0f, 0.0f);
    CameraController cameraController(window, camera);

    // Declared after the window: the renderer owns GL objects and must go first.
    std::unique_ptr<Renderer> renderer = createRenderer(settings);
    int width = settings.screenWidth;
    int height = settings.screenHeight;
    renderer->resize(width, height);
    renderer->setScene(scene);

    int sphereCount = static_cast<int>(scene.spheres.size());
    int cylinderCount = static_cast<int>(scene.cylinders.size());
    std::cout << info.title << ": " << sphereCount << " spheres, " << cylinderCount << " cylinders" << std::endl;

    Benchmark benchmark(cameraController, scene.checkpoints);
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

    FrameOptions options;
    window.addGuiSection("View", [&] {
        ImGui::Checkbox("Spheres", &options.spheres);
        ImGui::Checkbox("Cylinders", &options.cylinders);
        ImGui::Checkbox("Cylinder caps", &options.cylinderCaps);
    });
    window.addGuiSection("Pipeline", [&] { renderer->drawGui(); });

    bool running = true;
    while (running)
    {
        // The window is minimized while its size is 0.
        const int windowWidth = (std::max)(1, static_cast<int>(window.getWidth()));
        const int windowHeight = (std::max)(1, static_cast<int>(window.getHeight()));
        if (windowWidth != width || windowHeight != height)
        {
            width = windowWidth;
            height = windowHeight;
            camera.SetScrSize(width, height);
            renderer->resize(width, height);
        }

        cameraController.cameraUpdate();
        benchmark.update();
        stats = renderer->stats();
        profiler.updateProfiler(benchmark.getCheckpointID(), stats.visibleSpheres, stats.drawnSpheres,
                                stats.visibleCylinders, stats.drawnCylinders);
        if (window.getInput().isKeyDown(Key::T)) profiler.startSavingNextFrames(benchmark.getCheckpointID());

        renderer->render(camera, options);

        glBindFramebuffer(GL_READ_FRAMEBUFFER, renderer->targets().framebuffer);
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
        glViewport(0, 0, width, height);
        running = window.update();
    }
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
