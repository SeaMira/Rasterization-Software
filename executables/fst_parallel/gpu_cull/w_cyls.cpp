#include <iostream>
#include <fstream>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <glad/glad.h>
#include <SDL3/SDL.h>
#include <vector>

#include "appSDLGL.h"

#include "geometry/cylinder/cylinder.h"

#include "utils/parallel/aux_functions.h"
#include "utils/benchmark_resources.h"
#include "utils/scene_config_loader.h"

#include "ux/input.h"
#include "ux/camera_controller.h"
#include "ux/cinematic/benchmark.h"
#include "ux/profiler/profiler.h"

#include "vis/gl/atomic64_support.h"
#include "vis/gl/frame_buffer.h"
#include "vis/gl/storage_buffer.h"
#include "vis/gl/texture.h"
#include "vis/canvas.h"
#include "vis/compute_shader_program.h"

using uint = unsigned int;

// Settings (loaded from config file)
int SCR_WIDTH = 1024;
int SCR_HEIGHT = 1024;
int sphere_count = 552008;
int cylinder_count = 519767;

std::string title = "First Parallel Version: Spheres and Cylinders - GPU Frustum Culling"; 

bool shown = true;
bool withOcclusionCulling = false;

GLuint workGroupSizeXPerPixel = 16;  // Deifining threads-per-group (X)
GLuint workGroupSizeYPerPixel = 16;  // Deifining threads-per-group (Y)

GLuint workGroupSizeXPerSphere = 256;  // Deifining threads-per-sphere (X)
GLuint workGroupSizeXPerCylinder = 256;  // Deifining threads-per-sphere (X)

int visibleSpheresCount = 0;
int notOccludedSpheresCount = 0;

int visibleCylindersCount = 0;
int notOccludedCylindersCount = 0;

// downsample settings
int downsampleLevel = 4;
// every work group of mipmap_gen.compute reduces a tile of 16x16 pixels into one texel
constexpr int hizTilePixels = 16;

// Values of the drawPass uniform of the draw shaders (see fragment_output.glsl).
constexpr int PASS_ATOMIC64 = 0; // depth, shade and id in one 64-bit atomicMin
constexpr int PASS_DEPTH = 1;    // fallback, first pass: nearest depth only
constexpr int PASS_COLOR = 2;    // fallback, second pass: the owner of that depth writes its fragment

// Entity ids are packed in 28 bits (see fragment_output.glsl).
constexpr long long maxPackedEntities = 1ll << 28;

constexpr const char* fragmentOutputPath = "assets/shaders/fst_parallel_attempt/gpu_cull/fragment_output.glsl";

double timerDuration = 48.0;

std::chrono::steady_clock::time_point startTime = std::chrono::high_resolution_clock::now();

void loadConfiguration()
{
    SceneSettings settings = SceneConfigLoader::loadDefault();
    SceneConfigLoader::applyToGlobals(settings);
    
    SCR_WIDTH = settings.screenWidth;
    SCR_HEIGHT = settings.screenHeight;
    sphere_count = settings.sphereCount;
    cylinder_count = settings.cylinderCount;
    withOcclusionCulling = settings.withOcclusionCulling;
    workGroupSizeXPerPixel = settings.workGroupSizePerPixelX;
    workGroupSizeYPerPixel = settings.workGroupSizePerPixelY;
    workGroupSizeXPerSphere = settings.workGroupSizePerSphere;
    workGroupSizeXPerCylinder = settings.workGroupSizePerCylinder;
    downsampleLevel = settings.downsampleLevel;
    timerDuration = settings.timerDuration;
}

void mainWithoutOcclusionCulling(Camera& camera, AppOpenGL& window);

void mainWithOcclusionCulling(Camera& camera, AppOpenGL& window);

int main(int argc, char* argv[]) 
{
    std::cout << "Starting application..." << std::endl;
    
    // Load configuration from file
    loadConfiguration();
    
    startTime = std::chrono::high_resolution_clock::now();
    AppOpenGL window { title + (withOcclusionCulling ? " - With Occlusion Culling" : " - Without Occlusion Culling"), SCR_WIDTH, SCR_HEIGHT, shown };

    Camera camera(SCR_WIDTH, SCR_HEIGHT);
    camera.SetPosition(.0f, .0f, .0f);

    withOcclusionCulling ? 
        mainWithOcclusionCulling(camera, window) :
        mainWithoutOcclusionCulling(camera, window);

    return 0;
}

void mainWithOcclusionCulling(Camera& camera, AppOpenGL& window)
{
    std::unordered_map<std::string, int*> scene_data = {
        {"Screen width", &SCR_WIDTH},
        {"Screen height", &SCR_HEIGHT},
        {"Sphere count", &sphere_count},
        {"Spheres On Frustum", &visibleSpheresCount},
        {"Drawn spheres", &notOccludedSpheresCount},
        {"Cylinder count", &cylinder_count},
        {"Cylinders On Frustum", &visibleCylindersCount},
        {"Drawn cylinders", &notOccludedCylindersCount}
    };

    CameraController camera_controller(window, camera);
    
    ComputeShader spheresShader("assets/shaders/fst_parallel_attempt/gpu_cull/sphere_culling.compute", "Spheres Shader", fragmentOutputPath);
    ComputeShader cylinderShader("assets/shaders/fst_parallel_attempt/gpu_cull/cylinder_culling.compute", "Cylinders Shader", fragmentOutputPath);

    ComputeShader cleaningComputeShader("assets/shaders/fst_parallel_attempt/gpu_cull/set_to_black.compute", "Cleaning Shader");
    ComputeShader resolveComputeShader("assets/shaders/fst_parallel_attempt/gpu_cull/resolve.compute", "Resolve Shader");
    ComputeShader hizPyramidComputeShader("assets/shaders/fst_parallel_attempt/gpu_cull/mipmap_gen.compute", "Hiz Pyramid Shader");
    ComputeShader pixelCountComputeShader("assets/shaders/fst_parallel_attempt/gpu_cull/pixel_count.compute", "Pixel Count Shader");

    Canvas canvas(GL_TEXTURE_2D, GL_RGBA8, SCR_WIDTH, SCR_HEIGHT);
    canvas.setFBO(GL_COLOR_ATTACHMENT0);
    canvas.setupDepthData(SCR_WIDTH, SCR_HEIGHT);
    canvas.setupCleaningProgram(cleaningComputeShader);

    const bool useAtomic64 = supportsShaderAtomicInt64();
    std::cout << "Depth/color race free path: " << (useAtomic64 ? "64-bit atomicMin (one pass)" : "depth pass + color pass (fallback)") << std::endl;
    // per pixel nearest fragment: depth, entity id and shade (see fragment_output.glsl)
    StorageBuffer visibilityWordsBuffer(GL_SHADER_STORAGE_BUFFER, SCR_WIDTH * SCR_HEIGHT * 2 * sizeof(GLuint), 12,
        nullptr, GL_DYNAMIC_COPY);
    const int firstDrawPass = useAtomic64 ? PASS_ATOMIC64 : PASS_DEPTH;
    canvas.setupDepthDownsample(downsampleLevel, SCR_WIDTH, SCR_HEIGHT);
    canvas.setupDownsamplingProgram(hizPyramidComputeShader);
    
    StorageBuffer pixelCountFramesBuffer(GL_SHADER_STORAGE_BUFFER, SCR_WIDTH*SCR_HEIGHT * sizeof(GLuint), 4, 
        nullptr, GL_DYNAMIC_COPY);
    
    std::vector<Sphere> spheres;
    std::vector<Cylinder> cylinders;
    getCompleteScene(spheres, sphere_count, cylinders, cylinder_count);
    const int actualSphereCount = static_cast<int>(spheres.size());
    const int actualCylinderCount = static_cast<int>(cylinders.size());
    if (static_cast<long long>(actualSphereCount) + actualCylinderCount >= maxPackedEntities)
    {
        std::cerr << "Error: more entities than the 28 bit ids of the packed depth buffer can address." << std::endl;
        return;
    }

    std::vector<std::pair<glm::vec3, glm::vec3>> chkPoints = getCheckpoints(sphere_count, spheres, cylinders);
    
    visibleSpheresCount = actualSphereCount;
    visibleCylindersCount = actualCylinderCount;
    GLint maxSSBOsize = 0;
    glGetIntegerv(GL_MAX_SHADER_STORAGE_BLOCK_SIZE, &maxSSBOsize);
    std::cout << "Max SSBO size: " << maxSSBOsize << std::endl;
    StorageBuffer sphereBuffer(GL_SHADER_STORAGE_BUFFER, actualSphereCount * sizeof(Sphere), 6, 
        spheres.data(), GL_STATIC_DRAW);
    
    StorageBuffer cylinderBuffer(GL_SHADER_STORAGE_BUFFER, actualCylinderCount * sizeof(Cylinder), 7, 
        cylinders.data(), GL_STATIC_DRAW);

    spheres.clear();
    cylinders.clear();
    
    // Framebuffer downsampleDepthFBO;
    // downsampleDepthFBO.attachTexture(GL_COLOR_ATTACHMENT0, downsampledDepthTexture);
    // all entities visibility info ssbo
    int totalEntities = actualSphereCount + actualCylinderCount;
    std::vector<GLuint> visibilityFrames(2 * totalEntities, 10);
    StorageBuffer visibilityFramesBuffer(GL_SHADER_STORAGE_BUFFER, 2 * totalEntities * sizeof(GLuint), 5, 
        visibilityFrames.data(), GL_DYNAMIC_COPY);
    
    GLuint zero = 0;
    GLuint resetValue = 0;
    StorageBuffer frustumAtomicCounter(GL_SHADER_STORAGE_BUFFER, sizeof(GLuint), 8, 
        &zero, GL_STATIC_DRAW);
    StorageBuffer occlusionAtomicCounter(GL_SHADER_STORAGE_BUFFER, sizeof(GLuint), 9, 
        &zero, GL_STATIC_DRAW);
    
    Benchmark benchmark(camera_controller, chkPoints);

    std::string base_path = "media/csv/fst_parallel_w_cyl/gpu_cull/occ_"; 
    base_path += ((currentScene == SceneType::LOADED_SCENE) ? ("loaded_scene_" + scene_file) : "packed_scene");
    std::string frame_times_path = base_path + "_frame_times.csv";
    std::string process_times_path = base_path + "_process_times.csv";
    Profiler profiler(window, 
        frame_times_path, 
        process_times_path, actualSphereCount, actualCylinderCount, downsampleLevel, timerDuration);

    window.setupSceneInfoGui("Scene Info", scene_data);
    window.setupCameraGui("Camera Info", &camera);
    window.setupInputInfoGui("General Input Info");
    window.setupBenchmarkInfoGui("Benchmark", &benchmark);
    
    // Calculating number of work groups (based on the number of threads and spheres)
    GLuint numGroupsXSpheres = (actualSphereCount + workGroupSizeXPerSphere - 1) / workGroupSizeXPerSphere;
    GLuint numGroupsXCylinders = (actualCylinderCount + workGroupSizeXPerCylinder - 1) / workGroupSizeXPerCylinder;
    GLuint numGroupsY = 1;

    // second pass of the fallback path: every visible entity writes the fragments owning the depth
    auto drawColorPass = [&]()
    {
        spheresShader.use();
        spheresShader.setInt("drawPass", PASS_COLOR);
        spheresShader.setInt("benchmark", 0);
        dispatchComputeShaderWithLabel(numGroupsXSpheres, numGroupsY, "Sphere Color Shader", GL_SHADER_STORAGE_BARRIER_BIT);
        cylinderShader.use();
        cylinderShader.setInt("drawPass", PASS_COLOR);
        cylinderShader.setInt("benchmark", 0);
        dispatchComputeShaderWithLabel(numGroupsXCylinders, numGroupsY, "Cylinder Color Shader", GL_SHADER_STORAGE_BARRIER_BIT);
    };

    // turns the nearest fragment of every pixel into color (and entity id and depth for the Hi-Z test)
    auto resolvePixels = [&](bool withOcclusion)
    {
        resolveComputeShader.use();
        resolveComputeShader.setVec2I("screenResolution", SCR_WIDTH, SCR_HEIGHT);
        resolveComputeShader.setFloat("far", camera.getFar());
        resolveComputeShader.setInt("writeOcclusionData", withOcclusion ? 1 : 0);
        dispatchComputeShaderWithLabel(
            (SCR_WIDTH + workGroupSizeXPerPixel - 1) / workGroupSizeXPerPixel,
            (SCR_HEIGHT + workGroupSizeYPerPixel - 1) / workGroupSizeYPerPixel,
            "Resolve Shader",
            // blit/screenshot of the image, Hi-Z pass of the next frame samples the depth and the
            // pixel count pass reads the entity ids
            GL_FRAMEBUFFER_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);
    };

    canvas.bindTexture();
    canvas.bindFBO();

    glm::ivec2 screenResolution(SCR_WIDTH, SCR_HEIGHT);

    std::chrono::steady_clock::time_point endTime = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed_seconds = endTime - startTime;
    std::ofstream logFile("C:\\Users\\Sebatian\\Desktop\\XLIM\\Memoria_per_frame\\log.txt", std::ios::out);
    logFile << title << std::endl;
    logFile << "Elapsed time: " << elapsed_seconds.count() << " seconds" << std::endl;
    logFile << "With occlusion culling: " << withOcclusionCulling << std::endl;
    logFile.close();
    try
    {
        bool fbo1o2 = false;
        bool isRunning = true;
        glEnable(GL_DEBUG_OUTPUT);
        glEnable(GL_DEBUG_OUTPUT_SYNCHRONOUS);

        glPushDebugGroup(GL_DEBUG_SOURCE_APPLICATION, 0, -1, "Bind Draw Framebuffer");
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
        glPopDebugGroup();
        while ( isRunning )
        {
            
            camera_controller.cameraUpdate();
            benchmark.update();
            profiler.updateProfiler(benchmark.getCheckpointID(), visibleSpheresCount, notOccludedSpheresCount, visibleCylindersCount, notOccludedCylindersCount);

            if (window.getInput().isKeyDown(Key::T)) profiler.startSavingNextFrames(benchmark.getCheckpointID());

            canvas.downsampleCanvasDepth(hizTilePixels, hizTilePixels);
            // the cull shaders fetch the Hi-Z texture written with imageStore
            glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);
            
            canvas.cleanCanvasBuffers(workGroupSizeXPerPixel, workGroupSizeYPerPixel, camera.getFar());

            Frustum frustum(camera);

            spheresShader.use();
            #if BENCHMARKING 
                frustumAtomicCounter.bind();
                glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(GLuint), &visibleCylindersCount);
                glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(GLuint), &resetValue);
                frustumAtomicCounter.unbind();

                occlusionAtomicCounter.bind();
                glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(GLuint), &notOccludedCylindersCount);
                glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(GLuint), &resetValue);
                occlusionAtomicCounter.unbind();

                spheresShader.setInt("benchmark", 1); 
            #else
                spheresShader.setInt("benchmark", 0);
            #endif
            spheresShader.setInt("sphereCount", actualSphereCount);
            spheresShader.setInt("drawPass", firstDrawPass);
            spheresShader.setFloat("far", camera.getFar());
            spheresShader.setUint("visibilityFrameBufferIndexOffset", 0);
            spheresShader.setVec2I("screenResolution", screenResolution);
            setFrustumUniforms(spheresShader, frustum);
            setCameraUniforms(spheresShader, camera);

            dispatchComputeShaderWithLabel(numGroupsXSpheres, numGroupsY, "Sphere Shader", GL_SHADER_STORAGE_BARRIER_BIT);
            
            cylinderShader.use();
            #if BENCHMARKING 
                frustumAtomicCounter.bind();
                glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(GLuint), &visibleSpheresCount);
                glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(GLuint), &resetValue);
                frustumAtomicCounter.unbind();

                occlusionAtomicCounter.bind();
                glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(GLuint), &notOccludedSpheresCount);
                glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(GLuint), &resetValue);
                occlusionAtomicCounter.unbind();
                
                cylinderShader.setInt("benchmark", 1); 
            #else
                cylinderShader.setInt("benchmark", 0);
            #endif
            cylinderShader.setInt("cylinderCount", actualCylinderCount);
            cylinderShader.setInt("drawPass", firstDrawPass);
            cylinderShader.setFloat("far", camera.getFar());
            cylinderShader.setUint("visibilityFrameBufferIndexOffset", actualSphereCount);
            cylinderShader.setVec2I("screenResolution", screenResolution);
            setFrustumUniforms(cylinderShader, frustum);
            setCameraUniforms(cylinderShader, camera);
            dispatchComputeShaderWithLabel(numGroupsXCylinders, numGroupsY, "Cylinder Shader", GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);
            if (!useAtomic64) drawColorPass();
            resolvePixels(true);

            pixelCountComputeShader.use();
            pixelCountComputeShader.setVec2I("screenResolution", screenResolution);

            dispatchComputeShaderWithLabel((SCR_WIDTH + workGroupSizeXPerPixel - 1) / workGroupSizeXPerPixel, 
                (SCR_HEIGHT + workGroupSizeYPerPixel - 1) / workGroupSizeYPerPixel, 
                "Pixel Count Shader", GL_SHADER_STORAGE_BARRIER_BIT);
            
            glPushDebugGroup(GL_DEBUG_SOURCE_APPLICATION, 0, -1, "Bind Read Framebuffer");
            glBindFramebuffer(GL_READ_FRAMEBUFFER, canvas.getFramebuffer().getId());
            glPopDebugGroup();

            isRunning = window.update();
            
            //// if want mipmap check 
            // Blit from framebuffer to default framebuffer (screen)
            // if (fbo1o2)
            // {
            //     glBindFramebuffer(GL_READ_FRAMEBUFFER, canvas.getFramebuffer().getId());
            //     isRunning = window.update();
            // } 
            // else
            // {
            //     glBindFramebuffer(GL_READ_FRAMEBUFFER, downsampleDepthFBO.getId());
            //     isRunning = window.update(SCR_WIDTH/(1 << downsampleLevel), SCR_HEIGHT/(1 << downsampleLevel));
            // } 
            //// END:: if want mipmap check 
            
            if (window.getInput().isKeyDown(Key::F10)) 
            {
                std::string sshot_name  = "media/img/fst_parallel/frame_" + std::to_string(benchmark.getCheckpointID()) + ".bmp";
                canvas.takeScreenshot(sshot_name);
            }

            if (window.getInput().isKeyDown(Key::F)) fbo1o2 = !fbo1o2; 

        }
    }
    catch (const std::exception& e)
    {
        std::cerr << "Error: " << e.what() << std::endl;
        return ;
    }
}

void mainWithoutOcclusionCulling(Camera& camera, AppOpenGL& window)
{
    std::unordered_map<std::string, int*> scene_data = {
        {"Screen width", &SCR_WIDTH},
        {"Screen height", &SCR_HEIGHT},
        {"Sphere count", &sphere_count},
        {"Spheres On Frustum", &visibleSpheresCount},
        {"Drawn spheres", &notOccludedSpheresCount},
        {"Cylinder count", &cylinder_count},
        {"Cylinders On Frustum", &visibleCylindersCount},
        {"Drawn cylinders", &notOccludedCylindersCount}
    };

    CameraController camera_controller(window, camera);
    
    ComputeShader spheresShader("assets/shaders/fst_parallel_attempt/gpu_cull/sphere_culling_no_occ.compute", "Spheres Shader", fragmentOutputPath);
    ComputeShader cylinderShader("assets/shaders/fst_parallel_attempt/gpu_cull/cylinder_culling_no_occ.compute", "Cylinders Shader", fragmentOutputPath);
    ComputeShader cleaningComputeShader("assets/shaders/fst_parallel_attempt/gpu_cull/set_to_black.compute", "Cleaning Shader");
    ComputeShader resolveComputeShader("assets/shaders/fst_parallel_attempt/gpu_cull/resolve.compute", "Resolve Shader");

    Canvas canvas(GL_TEXTURE_2D, GL_RGBA8, SCR_WIDTH, SCR_HEIGHT);
    canvas.setFBO(GL_COLOR_ATTACHMENT0);
    canvas.setupDepthData(SCR_WIDTH, SCR_HEIGHT);
    canvas.setupCleaningProgram(cleaningComputeShader);

    const bool useAtomic64 = supportsShaderAtomicInt64();
    std::cout << "Depth/color race free path: " << (useAtomic64 ? "64-bit atomicMin (one pass)" : "depth pass + color pass (fallback)") << std::endl;
    // per pixel nearest fragment: depth, entity id and shade (see fragment_output.glsl)
    StorageBuffer visibilityWordsBuffer(GL_SHADER_STORAGE_BUFFER, SCR_WIDTH * SCR_HEIGHT * 2 * sizeof(GLuint), 12,
        nullptr, GL_DYNAMIC_COPY);
    const int firstDrawPass = useAtomic64 ? PASS_ATOMIC64 : PASS_DEPTH;
    
    std::vector<Sphere> spheres;
    std::vector<Cylinder> cylinders;
    getCompleteScene(spheres, sphere_count, cylinders, cylinder_count);
    const int actualSphereCount = static_cast<int>(spheres.size());
    const int actualCylinderCount = static_cast<int>(cylinders.size());
    if (static_cast<long long>(actualSphereCount) + actualCylinderCount >= maxPackedEntities)
    {
        std::cerr << "Error: more entities than the 28 bit ids of the packed depth buffer can address." << std::endl;
        return;
    }

    std::vector<std::pair<glm::vec3, glm::vec3>> chkPoints = getCheckpoints(sphere_count, spheres, cylinders);
    
    visibleSpheresCount = actualSphereCount;
    visibleCylindersCount = actualCylinderCount;
    
    StorageBuffer sphereBuffer(GL_SHADER_STORAGE_BUFFER, actualSphereCount * sizeof(Sphere), 6, 
        spheres.data(), GL_STATIC_DRAW);
    
    StorageBuffer cylinderBuffer(GL_SHADER_STORAGE_BUFFER, actualCylinderCount * sizeof(Cylinder), 7, 
        cylinders.data(), GL_STATIC_DRAW);

    spheres.clear();
    cylinders.clear();

    GLuint zero = 0;
    GLuint resetValue = 0;
    StorageBuffer frustumAtomicCounter(GL_SHADER_STORAGE_BUFFER, sizeof(GLuint), 8, 
        &zero, GL_STATIC_DRAW);

    Benchmark benchmark(camera_controller, chkPoints);

    std::string base_path = "media/csv/fst_parallel_w_cyl/gpu_cull/"; 
    base_path += ((currentScene == SceneType::LOADED_SCENE) ? ("loaded_scene_" + scene_file) : "packed_scene");
    std::string frame_times_path = base_path + "_frame_times.csv";
    std::string process_times_path = base_path + "_process_times.csv";
    Profiler profiler(window, 
        frame_times_path, 
        process_times_path, actualSphereCount, actualCylinderCount, 0, timerDuration);

    window.setupSceneInfoGui("Scene Info", scene_data);
    window.setupCameraGui("Camera Info", &camera);
    window.setupInputInfoGui("General Input Info");
    window.setupBenchmarkInfoGui("Benchmark", &benchmark);
    
    // Calculating number of work groups (based on the number of threads and spheres)
    GLuint numGroupsXSpheres = (actualSphereCount + workGroupSizeXPerSphere - 1) / workGroupSizeXPerSphere;
    GLuint numGroupsXCylinders = (actualCylinderCount + workGroupSizeXPerCylinder - 1) / workGroupSizeXPerCylinder;
    GLuint numGroupsY = 1;

    // second pass of the fallback path: every visible entity writes the fragments owning the depth
    auto drawColorPass = [&]()
    {
        spheresShader.use();
        spheresShader.setInt("drawPass", PASS_COLOR);
        spheresShader.setInt("benchmark", 0);
        dispatchComputeShaderWithLabel(numGroupsXSpheres, numGroupsY, "Sphere Color Shader", GL_SHADER_STORAGE_BARRIER_BIT);
        cylinderShader.use();
        cylinderShader.setInt("drawPass", PASS_COLOR);
        cylinderShader.setInt("benchmark", 0);
        dispatchComputeShaderWithLabel(numGroupsXCylinders, numGroupsY, "Cylinder Color Shader", GL_SHADER_STORAGE_BARRIER_BIT);
    };

    // turns the nearest fragment of every pixel into color (and entity id and depth for the Hi-Z test)
    auto resolvePixels = [&](bool withOcclusion)
    {
        resolveComputeShader.use();
        resolveComputeShader.setVec2I("screenResolution", SCR_WIDTH, SCR_HEIGHT);
        resolveComputeShader.setFloat("far", camera.getFar());
        resolveComputeShader.setInt("writeOcclusionData", withOcclusion ? 1 : 0);
        dispatchComputeShaderWithLabel(
            (SCR_WIDTH + workGroupSizeXPerPixel - 1) / workGroupSizeXPerPixel,
            (SCR_HEIGHT + workGroupSizeYPerPixel - 1) / workGroupSizeYPerPixel,
            "Resolve Shader",
            // blit/screenshot of the image, Hi-Z pass of the next frame samples the depth and the
            // pixel count pass reads the entity ids
            GL_FRAMEBUFFER_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);
    };

    canvas.bindTexture();
    canvas.bindFBO();

    glm::ivec2 screenResolution(SCR_WIDTH, SCR_HEIGHT);
    std::chrono::steady_clock::time_point endTime = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed_seconds = endTime - startTime;
    std::ofstream logFile("C:\\Users\\Sebatian\\Desktop\\XLIM\\Memoria_per_frame\\log.txt", std::ios::out);
    logFile << title << std::endl;
    logFile << "Elapsed time: " << elapsed_seconds.count() << " seconds" << std::endl;
    logFile << "With occlusion culling: " << withOcclusionCulling << std::endl;
    logFile.close();

    
    try
    {
        bool isRunning = true;
        glPushDebugGroup(GL_DEBUG_SOURCE_APPLICATION, 0, -1, "Bind Draw Framebuffer");
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
        glPopDebugGroup();
        while ( isRunning )
        {
            camera_controller.cameraUpdate();
            benchmark.update();
            profiler.updateProfiler(benchmark.getCheckpointID(), visibleSpheresCount, notOccludedSpheresCount, visibleCylindersCount, notOccludedCylindersCount);

            if (window.getInput().isKeyDown(Key::T)) profiler.startSavingNextFrames(benchmark.getCheckpointID());
            
            canvas.cleanCanvasBuffers(workGroupSizeXPerPixel, workGroupSizeYPerPixel, camera.getFar());

            Frustum frustum(camera);

            spheresShader.use();
            #if BENCHMARKING 
                frustumAtomicCounter.bind();
                glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(GLuint), &visibleCylindersCount);
                glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(GLuint), &resetValue);
                frustumAtomicCounter.unbind();
                notOccludedCylindersCount = visibleCylindersCount;
                spheresShader.setInt("benchmark", 1); 
            #else
                spheresShader.setInt("benchmark", 0);
            #endif
            spheresShader.setInt("sphereCount", actualSphereCount);
            spheresShader.setInt("drawPass", firstDrawPass);
            spheresShader.setFloat("far", camera.getFar());
            spheresShader.setVec2I("screenResolution", screenResolution);
            setFrustumUniforms(spheresShader, frustum);
            setCameraUniforms(spheresShader, camera);
            dispatchComputeShaderWithLabel(numGroupsXSpheres, numGroupsY, "Sphere Shader", GL_SHADER_STORAGE_BARRIER_BIT);
            
            cylinderShader.use();
            #if BENCHMARKING 
                frustumAtomicCounter.bind();
                glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(GLuint), &visibleSpheresCount);
                glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(GLuint), &resetValue);
                frustumAtomicCounter.unbind();
                notOccludedSpheresCount = visibleSpheresCount;
                cylinderShader.setInt("benchmark", 1); 
            #else
                cylinderShader.setInt("benchmark", 0);
            #endif
            cylinderShader.setInt("cylinderCount", actualCylinderCount);
            cylinderShader.setInt("drawPass", firstDrawPass);
            cylinderShader.setFloat("far", camera.getFar());
            cylinderShader.setVec2I("screenResolution", screenResolution);
            setFrustumUniforms(cylinderShader, frustum);
            setCameraUniforms(cylinderShader, camera);
            dispatchComputeShaderWithLabel(numGroupsXCylinders, numGroupsY, "Cylinder Shader", GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);
            if (!useAtomic64) drawColorPass();
            resolvePixels(false);
            
            glBindFramebuffer(GL_READ_FRAMEBUFFER, canvas.getFramebuffer().getId());
            isRunning = window.update();

            ////// checking drawn spheres ///////
            
            // sphereBuffer.bind();  // Primero aseguramos que el buffer está vinculado

            // // mapping buffer on reading mode
            // void* mappedData = glMapBufferRange(GL_SHADER_STORAGE_BUFFER, 
            //                                     0, 
            //                                     spheres.size() * sizeof(SphereContainer), 
            //                                     GL_MAP_READ_BIT);

            // // verifying correct mapping
            // if (mappedData != nullptr) {
            //     // Accessing mapped buffer
            //     SphereContainer* spheresData = reinterpret_cast<SphereContainer*>(mappedData);
            //     notOccludedSpheresCount = 0;
            //     // looping on elements checking if drawn or not
            //     for (size_t i = 0; i < visibleSpheresCount; ++i)
            //         if (spheresData[i].wasDrawn[0] == 1) 
            //             notOccludedSpheresCount++;
                
            //     // unmapping buffer once finished
            //     glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);
            // } else {
            //     std::cerr << "Failed to map the buffer!" << std::endl;
            // }
            
            ////// END:: checking drawn spheres ///////
            
            if (window.getInput().isKeyDown(Key::F10)) 
            {
                std::string sshot_name  = "media/img/fst_parallel/frame_" + std::to_string(benchmark.getCheckpointID()) + ".bmp";
                canvas.takeScreenshot(sshot_name);
            }
        }
    }
    catch (const std::exception& e)
    {
        std::cerr << "Error: " << e.what() << std::endl;
        return ;
    }
}