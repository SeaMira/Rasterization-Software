#include <iostream>
#include <fstream>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <glad/glad.h>
#include <SDL3/SDL.h>
#include <vector>

#include "appSDLGL.h"

#include "utils/parallel/aux_functions.h"
#include "utils/benchmark_resources.h"
#include "utils/scene_config_loader.h"

#include "ux/input.h"
#include "ux/camera_controller.h"
#include "ux/cinematic/benchmark.h"
#include "ux/profiler/profiler.h"

#include "vis/gl/frame_buffer.h"
#include "vis/gl/storage_buffer.h"
#include "vis/gl/texture.h"
#include "vis/canvas.h"
#include "vis/compute_shader_program.h"

using uint = unsigned int;

// Settings
int SCR_WIDTH = 1024;
int SCR_HEIGHT = 1024;
int sphere_count = 4000000;
int cylinder_count = 4000000;

std::string title = "Second Parallel Version: Spheres and Cylinders - GPU Frustum Culling"; 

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

double timerDuration = 48.0;

void loadConfiguration()
{
    SceneSettings settings = SceneConfigLoader::loadDefault();
    SceneConfigLoader::applyToGlobals(settings);
    
    SCR_WIDTH = settings.screenWidth;
    SCR_HEIGHT = settings.screenHeight;
    sphere_count = settings.sphereCount;
    cylinder_count = settings.cylinderCount;
    withOcclusionCulling = settings.withOcclusionCulling;
    downsampleLevel = settings.downsampleLevel;
    workGroupSizeXPerPixel = settings.workGroupSizePerPixelX;
    workGroupSizeYPerPixel = settings.workGroupSizePerPixelY;
    workGroupSizeXPerSphere = settings.workGroupSizePerSphere;
    workGroupSizeXPerCylinder = settings.workGroupSizePerCylinder;
    timerDuration = settings.timerDuration;
}

struct SphereBillboard 
{
    glm::vec4 sphPosR;   // 16b - camera space position of the sphere and radius
    glm::vec2 minCorner;     // 16b - up right corner of the billboard in camera space and the max X coordinate in screen space 
    glm::vec2 maxCorner;      // 16b - up left corner of the billboard in camera space and the max Y coordinate in screen space
    uint index;
    int padding1, padding2, padding3;
    // 96b
}; 

struct CylinderBillboard 
{
    glm::vec4 pa_r;   
    glm::vec4 pb_r;   
    glm::vec2 corner0;     
    glm::vec2 corner1;     
    glm::vec2 corner2;     
    glm::vec2 corner3;     
    uint index;
    int padding1, padding2, padding3;
}; 

std::chrono::steady_clock::time_point startTime = std::chrono::high_resolution_clock::now();

void mainWithoutOcclusionCulling(Camera& camera, AppOpenGL& window);

void mainWithOcclusionCulling(Camera& camera, AppOpenGL& window);

int main(int argc, char* argv[]) 
{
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
    
    ComputeShader cleaningComputeShader("assets/shaders/snd_parallel_attempt/gpu_cull/set_to_black.compute", "Cleaning Shader");
    
    ComputeShader sphBboxExtractionShader("assets/shaders/snd_parallel_attempt/gpu_cull/sph_bbox_ext_cull.compute", "Spheres Bbox Extraction Shader");
    ComputeShader sphBboxIntersectionShader("assets/shaders/snd_parallel_attempt/gpu_cull/sph_bbox_int_cull.compute", "Spheres Bbox Intersection Shader");
    
    ComputeShader cylBboxExtractionShader("assets/shaders/snd_parallel_attempt/gpu_cull/cyl_bbox_ext_cull.compute", "Cylinders Bbox Extraction Shader");
    ComputeShader cylBboxIntersectionShader("assets/shaders/snd_parallel_attempt/gpu_cull/cyl_bbox_int_cull.compute", "Cylinders Bbox Intersection Shader");

    ComputeShader hizPyramidComputeShader("assets/shaders/snd_parallel_attempt/gpu_cull/mipmap_gen.compute", "Hiz Pyramid Shader");
    ComputeShader pixelCountComputeShader("assets/shaders/snd_parallel_attempt/gpu_cull/pixel_count.compute", "Pixel Count Shader");

    Canvas canvas(GL_TEXTURE_2D, GL_RGBA8, SCR_WIDTH, SCR_HEIGHT);
    canvas.setFBO(GL_COLOR_ATTACHMENT0);
    canvas.setupDepthData(SCR_WIDTH, SCR_HEIGHT);
    canvas.setupCleaningProgram(cleaningComputeShader);
    canvas.setupDepthDownsample(downsampleLevel, SCR_WIDTH, SCR_HEIGHT);
    canvas.setupDownsamplingProgram(hizPyramidComputeShader);
        
    StorageBuffer pixelCountFramesBuffer(GL_SHADER_STORAGE_BUFFER, SCR_WIDTH*SCR_HEIGHT * sizeof(GLuint), 4, 
        nullptr, GL_DYNAMIC_COPY);

    std::vector<glm::vec4> spheres;
    std::vector<Cylinder> cylinders;
    getCompleteScene(spheres, sphere_count, cylinders, cylinder_count);
    const int actualSphereCount = static_cast<int>(spheres.size());
    const int actualCylinderCount = static_cast<int>(cylinders.size());
    // SPHERES
    std::vector<std::pair<glm::vec3, glm::vec3>> chkPoints = getCheckpoints(sphere_count, spheres, cylinders);

    StorageBuffer sphereBuffer(GL_SHADER_STORAGE_BUFFER, actualSphereCount * sizeof(Sphere), 6, 
    spheres.data(), GL_STATIC_DRAW);
    
    StorageBuffer sphereBillboardBuffer(GL_SHADER_STORAGE_BUFFER, actualSphereCount * sizeof(SphereBillboard), 7,
        nullptr, GL_STATIC_DRAW);
    //////////

    // CYLINDERS

    StorageBuffer cylinderBuffer(GL_SHADER_STORAGE_BUFFER, actualCylinderCount * sizeof(Cylinder), 9,
    cylinders.data(), GL_STATIC_DRAW);

    StorageBuffer cylinderBillboardBuffer(GL_SHADER_STORAGE_BUFFER, actualCylinderCount * sizeof(CylinderBillboard), 10,
        nullptr, GL_STATIC_DRAW);
    //////////

    spheres.clear();
    cylinders.clear();

    GLuint zero = 0;
    GLuint resetValue = 0;
    StorageBuffer visibilityAtomicCounter(GL_SHADER_STORAGE_BUFFER, sizeof(GLuint), 8, 
        &zero, GL_STATIC_DRAW);
    StorageBuffer occlusionAtomicCounter(GL_SHADER_STORAGE_BUFFER, sizeof(GLuint), 11, 
        &zero, GL_STATIC_DRAW);

    int totalEntities = actualSphereCount + actualCylinderCount;
    std::vector<GLuint> visibilityFrames(2 * totalEntities, 10);
    StorageBuffer visibilityFramesBuffer(GL_SHADER_STORAGE_BUFFER, 2 * totalEntities * sizeof(GLuint), 5, 
    visibilityFrames.data(), GL_DYNAMIC_COPY);
    

    Benchmark benchmark(camera_controller, chkPoints);

    std::string base_path = "media/csv/scnd_parallel_w_cyl/gpu_cull/occ_"; 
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

            canvas.downsampleCanvasDepth(hizTilePixels, hizTilePixels);
            // the bbox extraction shaders fetch the Hi-Z texture written with imageStore
            glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);
            
            canvas.cleanCanvasBuffers(workGroupSizeXPerPixel, workGroupSizeYPerPixel, camera.getFar());

            visibilityAtomicCounter.bind();
            glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(GLuint), &notOccludedCylindersCount);
            glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(GLuint), &resetValue);
            visibilityAtomicCounter.unbind();
            
            occlusionAtomicCounter.bind();
            glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(GLuint), &visibleCylindersCount);
            glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(GLuint), &resetValue);
            occlusionAtomicCounter.unbind();

            Frustum frustum(camera);

            ///// SPHERES //////////
            // bbox extraction shader
            sphBboxExtractionShader.use();
            sphBboxExtractionShader.setInt("sphereCount", actualSphereCount);
            sphBboxExtractionShader.setUint("visibilityFrameBufferIndexOffset", 0);
            sphBboxExtractionShader.setVec2I("screenResolution", screenResolution);
            sphBboxExtractionShader.setFloat("far", camera.getFar());
            setFrustumUniforms(sphBboxExtractionShader, frustum);
            setCameraUniforms(sphBboxExtractionShader, camera);
            dispatchComputeShaderWithLabel(numGroupsXSpheres, numGroupsY, "Sphere Bbox Extraction Shader", GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);

            
            // bbox intersection shader
            sphBboxIntersectionShader.use();
            sphBboxIntersectionShader.setFloat("far", camera.getFar());
            sphBboxIntersectionShader.setVec2I("screenResolution", screenResolution);
            setCameraUniforms(sphBboxIntersectionShader, camera);
            dispatchComputeShaderWithLabel(
                (SCR_WIDTH + workGroupSizeXPerPixel - 1) / workGroupSizeXPerPixel, 
                (SCR_HEIGHT + workGroupSizeYPerPixel - 1) / workGroupSizeYPerPixel, 
                "Sphere Bbox Intersection Shader", 
                GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT
            );

            ///// SPHERES //////////

            visibilityAtomicCounter.bind();
            glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(GLuint), &notOccludedSpheresCount);
            glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(GLuint), &resetValue);
            visibilityAtomicCounter.unbind();

            occlusionAtomicCounter.bind();
            glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(GLuint), &visibleSpheresCount);
            glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(GLuint), &resetValue);
            occlusionAtomicCounter.unbind();

            ///// CYLINDERS //////////
            cylBboxExtractionShader.use();
            cylBboxExtractionShader.setInt("cylinderCount", actualCylinderCount); // visible sphere count given
            cylBboxExtractionShader.setUint("visibilityFrameBufferIndexOffset", actualSphereCount);
            cylBboxExtractionShader.setVec2I("screenResolution", screenResolution);
            cylBboxExtractionShader.setFloat("far", camera.getFar());
            setFrustumUniforms(cylBboxExtractionShader, frustum);
            setCameraUniforms(cylBboxExtractionShader, camera);
            dispatchComputeShaderWithLabel(numGroupsXCylinders, numGroupsY, "Cylinder Bbox Extraction Shader", GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);
            
            // bbox intersection shader
            cylBboxIntersectionShader.use();
            cylBboxIntersectionShader.setFloat("far", camera.getFar());
            cylBboxIntersectionShader.setVec2I("screenResolution", screenResolution);
            setCameraUniforms(cylBboxIntersectionShader, camera);
            dispatchComputeShaderWithLabel(
                (SCR_WIDTH + workGroupSizeXPerPixel - 1) / workGroupSizeXPerPixel, 
                (SCR_HEIGHT + workGroupSizeYPerPixel - 1) / workGroupSizeYPerPixel, 
                "Cylinder Bbox Intersection Shader", 
                GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT |
                GL_FRAMEBUFFER_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT
            );
            ///// CYLINDERS //////////

            pixelCountComputeShader.use();
            pixelCountComputeShader.setVec2I("screenResolution", screenResolution);
            dispatchComputeShaderWithLabel(
                (SCR_WIDTH + workGroupSizeXPerPixel - 1) / workGroupSizeXPerPixel, 
                (SCR_HEIGHT + workGroupSizeYPerPixel - 1) / workGroupSizeYPerPixel, 
                "Pixel Count Shader", 
                GL_SHADER_STORAGE_BARRIER_BIT
            );
            
            glBindFramebuffer(GL_READ_FRAMEBUFFER, canvas.getFramebuffer().getId());
            isRunning = window.update();

            if (window.getInput().isKeyDown(Key::F10)) 
            {
                std::string sshot_name  = "media/img/scnd_parallel/frame_" + std::to_string(benchmark.getCheckpointID()) + ".bmp";
                canvas.takeScreenshot(sshot_name);
            }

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
            //     visibleSpheresCount = 0;
            //     // looping on elements checking if drawn or not
            //     for (size_t i = 0; i < sphere_count; ++i)
            //         if (spheresData[i].wasDrawn[1]) 
            //             visibleSpheresCount++;
                
            //     // unmapping buffer once finished
            //     glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);
            // } else {
            //     std::cerr << "Failed to map the buffer!" << std::endl;
            // }

            // sphereBuffer.unbind();
            
            ////// END:: checking drawn spheres ///////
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
    
    ComputeShader cleaningComputeShader("assets/shaders/snd_parallel_attempt/gpu_cull/set_to_black_no_occ.compute", "Cleaning Shader");
    
    ComputeShader sphBboxExtractionShader("assets/shaders/snd_parallel_attempt/gpu_cull/sph_bbox_ext_cull_no_occ.compute", "Spheres Bbox Extraction Shader");
    ComputeShader sphBboxIntersectionShader("assets/shaders/snd_parallel_attempt/gpu_cull/sph_bbox_int_cull_no_occ.compute", "Spheres Bbox Intersection Shader");
    
    ComputeShader cylBboxExtractionShader("assets/shaders/snd_parallel_attempt/gpu_cull/cyl_bbox_ext_cull_no_occ.compute", "Cylinders Bbox Extraction Shader");
    ComputeShader cylBboxIntersectionShader("assets/shaders/snd_parallel_attempt/gpu_cull/cyl_bbox_int_cull_no_occ.compute", "Cylinders Bbox Intersection Shader");
    Canvas canvas(GL_TEXTURE_2D, GL_RGBA8, SCR_WIDTH, SCR_HEIGHT);
    canvas.setFBO(GL_COLOR_ATTACHMENT0);
    canvas.setupDepthData(SCR_WIDTH, SCR_HEIGHT);
    canvas.setupCleaningProgram(cleaningComputeShader);

    std::vector<glm::vec4> spheres;
    std::vector<Cylinder> cylinders;
    getCompleteScene(spheres, sphere_count, cylinders, cylinder_count);
    const int actualSphereCount = static_cast<int>(spheres.size());
    const int actualCylinderCount = static_cast<int>(cylinders.size());
    // SPHERES
    std::vector<std::pair<glm::vec3, glm::vec3>> chkPoints = getCheckpoints(sphere_count, spheres, cylinders);

    StorageBuffer sphereBuffer(GL_SHADER_STORAGE_BUFFER, actualSphereCount * sizeof(Sphere), 6,
    spheres.data(), GL_STATIC_DRAW);
    
    StorageBuffer sphereBillboardBuffer(GL_SHADER_STORAGE_BUFFER, actualSphereCount * sizeof(SphereBillboard), 7,
        nullptr, GL_STATIC_DRAW);
    //////////

    // CYLINDERS

    StorageBuffer cylinderBuffer(GL_SHADER_STORAGE_BUFFER, actualCylinderCount * sizeof(Cylinder), 9,
    cylinders.data(), GL_STATIC_DRAW);

    StorageBuffer cylinderBillboardBuffer(GL_SHADER_STORAGE_BUFFER, actualCylinderCount * sizeof(CylinderBillboard), 10,
        nullptr, GL_STATIC_DRAW);
    //////////

    GLuint zero = 0;
    GLuint resetValue = 0;
    StorageBuffer visibilityAtomicCounter(GL_SHADER_STORAGE_BUFFER, sizeof(GLuint), 8, 
        &zero, GL_STATIC_DRAW);
    

    Benchmark benchmark(camera_controller, chkPoints);

    std::string base_path = "media/csv/scnd_parallel_w_cyl/gpu_cull/"; 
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

            visibilityAtomicCounter.bind();
            glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(GLuint), &visibleCylindersCount);
            notOccludedCylindersCount = visibleCylindersCount;
            glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(GLuint), &resetValue);
            visibilityAtomicCounter.unbind();

            Frustum frustum(camera);

            ///// SPHERES //////////
            // bbox extraction shader
            sphBboxExtractionShader.use();
            sphBboxExtractionShader.setInt("sphereCount", actualSphereCount);
            sphBboxExtractionShader.setVec2I("screenResolution", screenResolution);
            setFrustumUniforms(sphBboxExtractionShader, frustum);
            setCameraUniforms(sphBboxExtractionShader, camera);
            dispatchComputeShaderWithLabel(numGroupsXSpheres, numGroupsY, "Sphere Bbox Extraction Shader", GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);
            
            // bbox intersection shader
            sphBboxIntersectionShader.use();
            sphBboxIntersectionShader.setFloat("far", camera.getFar());
            sphBboxIntersectionShader.setVec2I("screenResolution", screenResolution);
            setCameraUniforms(sphBboxIntersectionShader, camera);
            dispatchComputeShaderWithLabel(
                (SCR_WIDTH + workGroupSizeXPerPixel - 1) / workGroupSizeXPerPixel, 
                (SCR_HEIGHT + workGroupSizeYPerPixel - 1) / workGroupSizeYPerPixel, 
                "Sphere Bbox Intersection Shader", 
                GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT
            );

            ///// SPHERES //////////

            visibilityAtomicCounter.bind();
            glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(GLuint), &visibleSpheresCount);
            notOccludedSpheresCount = visibleSpheresCount;
            glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(GLuint), &resetValue);
            visibilityAtomicCounter.unbind();

            ///// CYLINDERS //////////
            cylBboxExtractionShader.use();
            cylBboxExtractionShader.setInt("cylinderCount", actualCylinderCount); // visible sphere count given
            cylBboxExtractionShader.setVec2I("screenResolution", screenResolution);
            setFrustumUniforms(cylBboxExtractionShader, frustum);
            setCameraUniforms(cylBboxExtractionShader, camera);
            dispatchComputeShaderWithLabel(numGroupsXCylinders, numGroupsY, "Cylinder Bbox Extraction Shader", GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);
            
            // bbox intersection shader
            cylBboxIntersectionShader.use();
            cylBboxIntersectionShader.setFloat("far", camera.getFar());
            cylBboxIntersectionShader.setVec2I("screenResolution", screenResolution);
            setCameraUniforms(cylBboxIntersectionShader, camera);
            dispatchComputeShaderWithLabel(
                (SCR_WIDTH + workGroupSizeXPerPixel - 1) / workGroupSizeXPerPixel, 
                (SCR_HEIGHT + workGroupSizeYPerPixel - 1) / workGroupSizeYPerPixel, 
                "Cylinder Bbox Intersection Shader", 
                GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT |
                GL_FRAMEBUFFER_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT
            );
            ///// CYLINDERS //////////

            
            glBindFramebuffer(GL_READ_FRAMEBUFFER, canvas.getFramebuffer().getId());
            isRunning = window.update();

            if (window.getInput().isKeyDown(Key::F10)) 
            {
                std::string sshot_name  = "media/img/scnd_parallel/frame_" + std::to_string(benchmark.getCheckpointID()) + ".bmp";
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