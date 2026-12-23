#include "optix_tracer.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include <optix_function_table_definition.h>
#include <optix_stack_size.h>
#include <optix_stubs.h>

#include "optix/bounds.cuh"
#include "render/profiling.h"

namespace ox
{

namespace
{

constexpr const char* kProgramsFile = "optix/programs.optixir";  // relative to the build directory

void check(OptixResult result, const char* what)
{
    if (result != OPTIX_SUCCESS)
        throw std::runtime_error(std::string("OptiX, ") + what + ": " + optixGetErrorName(result));
}

void logMessage(unsigned int level, const char* tag, const char* message, void*)
{
    std::cerr << "[OptiX " << level << "][" << tag << "] " << message << std::endl;
}

CUdeviceptr address(const void* pointer) { return reinterpret_cast<CUdeviceptr>(pointer); }

std::string readFile(const char* path)
{
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error(std::string("cannot read ") + path + " (run from the build directory)");
    return std::string(std::istreambuf_iterator<char>(file), {});
}

}  // namespace

OptixTracer::OptixTracer(Modes modes) : m_modes(modes)
{
    PF_MEMORY("pipeline");
    check(optixInit(), "initialization");
    OptixDeviceContextOptions options = {};
    options.logCallbackFunction = logMessage;
    options.logCallbackLevel = 3;  // errors and warnings
    // Slow: checks every call and every launch. For looking for mistakes in the use of the API.
    const char* validation = std::getenv("RS_OPTIX_VALIDATION");
    if (validation && validation[0] == '1') options.validationMode = OPTIX_DEVICE_CONTEXT_VALIDATION_MODE_ALL;
    check(optixDeviceContextCreate(nullptr, &options, &m_context), "device context");
    try {
        createPipeline();
        createBindingTable();
    } catch (...) {
        destroyPipeline();
        throw;
    }
    m_params.allocate(sizeof(LaunchParams));
}

OptixTracer::~OptixTracer() { destroyPipeline(); }

void OptixTracer::destroyPipeline()
{
    if (m_pipeline) optixPipelineDestroy(m_pipeline);
    for (OptixProgramGroup group : m_groups)
        if (group) optixProgramGroupDestroy(group);
    for (OptixModule module : {m_curveModule, m_sphereModule, m_module})
        if (module) optixModuleDestroy(module);
    optixDeviceContextDestroy(m_context);
}

void OptixTracer::createPipeline()
{
    OptixModuleCompileOptions moduleOptions = {};
    moduleOptions.optLevel = OPTIX_COMPILE_OPTIMIZATION_DEFAULT;
    moduleOptions.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_MINIMAL;

    OptixPipelineCompileOptions pipelineOptions = {};
    pipelineOptions.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING;
    pipelineOptions.numPayloadValues = 2;
    pipelineOptions.numAttributeValues = 2;
    pipelineOptions.exceptionFlags = OPTIX_EXCEPTION_FLAG_NONE;
    pipelineOptions.pipelineLaunchParamsVariableName = "params";
    pipelineOptions.pipelineLaunchParamsSizeInBytes = sizeof(LaunchParams);
    pipelineOptions.usesPrimitiveTypeFlags =
        (m_modes.builtinSpheres && m_modes.builtinCylinders ? 0u : OPTIX_PRIMITIVE_TYPE_FLAGS_CUSTOM) |
        (m_modes.builtinSpheres ? OPTIX_PRIMITIVE_TYPE_FLAGS_SPHERE : 0u) |
        (m_modes.builtinCylinders ? OPTIX_PRIMITIVE_TYPE_FLAGS_ROUND_LINEAR : 0u);

    const std::string programs = readFile(kProgramsFile);
    check(optixModuleCreate(m_context, &moduleOptions, &pipelineOptions, programs.data(), programs.size(),
                            nullptr, nullptr, &m_module), "module");
    auto builtin = [&](OptixPrimitiveType type, OptixModule& module) {
        OptixBuiltinISOptions options = {};
        options.builtinISModuleType = type;
        options.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | OPTIX_BUILD_FLAG_ALLOW_COMPACTION;
        check(optixBuiltinISModuleGet(m_context, &moduleOptions, &pipelineOptions, &options, &module),
              "built-in intersection");
    };
    if (m_modes.builtinSpheres) builtin(OPTIX_PRIMITIVE_TYPE_SPHERE, m_sphereModule);
    if (m_modes.builtinCylinders) builtin(OPTIX_PRIMITIVE_TYPE_ROUND_LINEAR, m_curveModule);

    OptixProgramGroupDesc groups[4] = {};
    groups[0].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    groups[0].raygen = {m_module, "__raygen__primary"};
    groups[1].kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
    groups[1].miss = {m_module, "__miss__nothing"};
    groups[2].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    groups[2].hitgroup.moduleCH = m_module;
    groups[2].hitgroup.entryFunctionNameCH = "__closesthit__sphere";
    groups[2].hitgroup.moduleIS = m_modes.builtinSpheres ? m_sphereModule : m_module;
    groups[2].hitgroup.entryFunctionNameIS = m_modes.builtinSpheres ? nullptr : "__intersection__sphere";
    groups[3].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    groups[3].hitgroup.moduleCH = m_module;
    groups[3].hitgroup.entryFunctionNameCH = "__closesthit__cylinder";
    groups[3].hitgroup.moduleIS = m_modes.builtinCylinders ? m_curveModule : m_module;
    groups[3].hitgroup.entryFunctionNameIS = m_modes.builtinCylinders ? nullptr : "__intersection__cylinder";
    OptixProgramGroupOptions groupOptions = {};
    check(optixProgramGroupCreate(m_context, groups, 4, &groupOptions, nullptr, nullptr, m_groups), "program groups");

    OptixPipelineLinkOptions linkOptions = {};
    linkOptions.maxTraceDepth = 1;
    check(optixPipelineCreate(m_context, &pipelineOptions, &linkOptions, m_groups, 4, nullptr, nullptr, &m_pipeline),
          "pipeline");

    OptixStackSizes sizes = {};
    for (OptixProgramGroup group : m_groups) check(optixUtilAccumulateStackSizes(group, &sizes, m_pipeline), "stack sizes");
    unsigned int fromTraversal = 0, fromState = 0, continuation = 0;
    check(optixUtilComputeStackSizes(&sizes, 1, 0, 0, &fromTraversal, &fromState, &continuation), "stack sizes");
    // Two levels: the instances and the primitives.
    check(optixPipelineSetStackSize(m_pipeline, fromTraversal, fromState, continuation, 2), "stack size");
}

void OptixTracer::createBindingTable()
{
    // The programs take everything from the launch parameters: a record is only its header.
    constexpr std::size_t stride = OPTIX_SBT_RECORD_HEADER_SIZE;
    alignas(OPTIX_SBT_RECORD_ALIGNMENT) char records[4 * stride];
    for (int i = 0; i < 4; ++i) check(optixSbtRecordPackHeader(m_groups[i], records + i * stride), "binding table");
    m_records.allocate(sizeof(records));
    CUDA_CHECK(cudaMemcpy(m_records.get(), records, sizeof(records), cudaMemcpyHostToDevice));

    m_table.raygenRecord = address(m_records.get());
    m_table.missRecordBase = address(m_records.get() + stride);
    m_table.missRecordStrideInBytes = stride;
    m_table.missRecordCount = 1;
    m_table.hitgroupRecordBase = address(m_records.get() + 2 * stride);
    m_table.hitgroupRecordStrideInBytes = stride;
    m_table.hitgroupRecordCount = 2;
}

void OptixTracer::samplePeak()
{
    std::size_t free = 0, total = 0;
    CUDA_CHECK(cudaMemGetInfo(&free, &total));
    if (m_freeAtStart > free) m_report.peakBytes = (std::max)(m_report.peakBytes, m_freeAtStart - free);
}

void OptixTracer::buildAccel(const OptixBuildInput& input, bool compact, bool refit, Accel& accel,
                             cudaStream_t stream)
{
    OptixAccelBuildOptions options = {};
    options.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | (compact ? OPTIX_BUILD_FLAG_ALLOW_COMPACTION : 0) |
                         (m_updatable ? OPTIX_BUILD_FLAG_ALLOW_UPDATE : 0);
    options.operation = refit ? OPTIX_BUILD_OPERATION_UPDATE : OPTIX_BUILD_OPERATION_BUILD;

    OptixAccelBufferSizes sizes = {};
    check(optixAccelComputeMemoryUsage(m_context, &options, &input, 1, &sizes), "memory usage");
    Bytes temporary, output;
    temporary.allocate((std::max)(refit ? sizes.tempUpdateSizeInBytes : sizes.tempSizeInBytes, std::size_t(1)));
    hybrid::DeviceBuffer<std::size_t> compactedSize;
    OptixAccelEmitDesc emit = {};
    if (refit) {
        // In place: the handle stays and the structure keeps the size it was compacted to.
        samplePeak();
        check(optixAccelBuild(m_context, stream, &options, &input, 1, address(temporary.get()), temporary.size(),
                              address(accel.storage.get()), accel.storage.size(), &accel.handle, nullptr, 0),
              "refit");
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return;
    }
    output.allocate(sizes.outputSizeInBytes);
    compactedSize.allocate(1);
    emit.type = OPTIX_PROPERTY_TYPE_COMPACTED_SIZE;
    emit.result = address(compactedSize.get());
    samplePeak();

    OptixTraversableHandle handle = 0;
    check(optixAccelBuild(m_context, stream, &options, &input, 1, address(temporary.get()), temporary.size(),
                          address(output.get()), output.size(), &handle, compact ? &emit : nullptr, compact ? 1 : 0),
          "build");
    CUDA_CHECK(cudaStreamSynchronize(stream));

    if (compact) {
        std::size_t bytes = 0;
        CUDA_CHECK(cudaMemcpy(&bytes, compactedSize.get(), sizeof(bytes), cudaMemcpyDeviceToHost));
        if (bytes < output.size()) {
            Bytes compacted;
            compacted.allocate(bytes);
            samplePeak();  // both copies exist now
            check(optixAccelCompact(m_context, stream, handle, address(compacted.get()), bytes, &handle), "compaction");
            CUDA_CHECK(cudaStreamSynchronize(stream));
            output = std::move(compacted);
        }
    }
    accel.storage = std::move(output);
    accel.handle = handle;
}

void OptixTracer::build(const glm::vec4* spheres, int sphereCount, const CylinderIndex* cylinders, int cylinderCount,
                        cudaStream_t stream)
{
    make(spheres, sphereCount, cylinders, cylinderCount, false, stream);
}

void OptixTracer::update(const glm::vec4* spheres, int sphereCount, const CylinderIndex* cylinders,
                         int cylinderCount, cudaStream_t stream)
{
    // A structure can only be refitted if it was built allowing it, so the first update rebuilds.
    const bool refit = m_updatable;
    m_updatable = true;
    make(spheres, sphereCount, cylinders, cylinderCount, refit, stream);
}

void OptixTracer::make(const glm::vec4* spheres, int sphereCount, const CylinderIndex* cylinders, int cylinderCount,
                       bool refit, cudaStream_t stream)
{
    using Clock = std::chrono::steady_clock;
    auto millisecondsSince = [](Clock::time_point start) {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    };
    const auto start = Clock::now();
    PF_MEMORY("acceleration structures");
    if (!refit) {
        m_sphereGas = Accel();
        m_cylinderGas = Accel();
        m_ias = Accel();
    }
    m_report = BuildReport();
    m_report.refit = refit;
    std::size_t total = 0;
    CUDA_CHECK(cudaMemGetInfo(&m_freeAtStart, &total));

    const unsigned int geometryFlags = OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;

    if (sphereCount > 0) {
        const auto begin = Clock::now();
        const CUdeviceptr centers = address(spheres);
        const CUdeviceptr radii = centers + 3 * sizeof(float);
        hybrid::DeviceBuffer<float> boxes;
        CUdeviceptr boxPointer = 0;
        OptixBuildInput input = {};
        if (m_modes.builtinSpheres) {
            // The spheres as they are: center and radius are the four floats of a vec4.
            input.type = OPTIX_BUILD_INPUT_TYPE_SPHERES;
            input.sphereArray.vertexBuffers = &centers;
            input.sphereArray.vertexStrideInBytes = sizeof(glm::vec4);
            input.sphereArray.numVertices = static_cast<unsigned int>(sphereCount);
            input.sphereArray.radiusBuffers = &radii;
            input.sphereArray.radiusStrideInBytes = sizeof(glm::vec4);
            input.sphereArray.flags = &geometryFlags;
            input.sphereArray.numSbtRecords = 1;
        } else {
            boxes.allocate(6 * static_cast<std::size_t>(sphereCount));
            launchSphereBounds(spheres, boxes.get(), sphereCount, stream);
            boxPointer = address(boxes.get());
            input.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
            input.customPrimitiveArray.aabbBuffers = &boxPointer;
            input.customPrimitiveArray.numPrimitives = static_cast<unsigned int>(sphereCount);
            input.customPrimitiveArray.flags = &geometryFlags;
            input.customPrimitiveArray.numSbtRecords = 1;
        }
        buildAccel(input, true, refit, m_sphereGas, stream);
        m_report.sphereMs = millisecondsSince(begin);
    }
    if (cylinderCount > 0) {
        const auto begin = Clock::now();
        hybrid::DeviceBuffer<float> boxes;
        hybrid::DeviceBuffer<glm::vec4> vertices;
        hybrid::DeviceBuffer<unsigned int> segments;
        CUdeviceptr boxPointer = 0, vertexPointer = 0, widthPointer = 0;
        OptixBuildInput input = {};
        if (m_modes.builtinCylinders) {
            // Round linear curves: a segment per cylinder, swept by a sphere, so with round ends.
            vertices.allocate(2 * static_cast<std::size_t>(cylinderCount));
            segments.allocate(cylinderCount);
            launchCurveData(cylinders, spheres, vertices.get(), segments.get(), cylinderCount, stream);
            vertexPointer = address(vertices.get());
            widthPointer = vertexPointer + 3 * sizeof(float);
            input.type = OPTIX_BUILD_INPUT_TYPE_CURVES;
            input.curveArray.curveType = OPTIX_PRIMITIVE_TYPE_ROUND_LINEAR;
            input.curveArray.numPrimitives = static_cast<unsigned int>(cylinderCount);
            input.curveArray.vertexBuffers = &vertexPointer;
            input.curveArray.numVertices = 2 * static_cast<unsigned int>(cylinderCount);
            input.curveArray.vertexStrideInBytes = sizeof(glm::vec4);
            input.curveArray.widthBuffers = &widthPointer;  // the radius
            input.curveArray.widthStrideInBytes = sizeof(glm::vec4);
            input.curveArray.indexBuffer = address(segments.get());
            input.curveArray.flag = geometryFlags;
            input.curveArray.endcapFlags = OPTIX_CURVE_ENDCAP_DEFAULT;  // the only one valid for linear
        } else {
            boxes.allocate(6 * static_cast<std::size_t>(cylinderCount));
            launchCylinderBounds(cylinders, spheres, boxes.get(), cylinderCount, stream);
            boxPointer = address(boxes.get());
            input.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
            input.customPrimitiveArray.aabbBuffers = &boxPointer;
            input.customPrimitiveArray.numPrimitives = static_cast<unsigned int>(cylinderCount);
            input.customPrimitiveArray.flags = &geometryFlags;
            input.customPrimitiveArray.numSbtRecords = 1;
        }
        buildAccel(input, true, refit, m_cylinderGas, stream);
        m_report.cylinderMs = millisecondsSince(begin);
    }

    const auto begin = Clock::now();
    if (!refit) {
        std::vector<OptixInstance> instances;
        auto add = [&](const Accel& accel, unsigned int mask, unsigned int record) {
            OptixInstance instance = {};
            instance.transform[0] = instance.transform[5] = instance.transform[10] = 1.0f;
            instance.visibilityMask = mask;
            instance.sbtOffset = record;
            instance.traversableHandle = accel.handle;
            instances.push_back(instance);
        };
        if (sphereCount > 0) add(m_sphereGas, MaskSpheres, 0);
        if (cylinderCount > 0) add(m_cylinderGas, MaskCylinders, 1);
        m_instanceCount = static_cast<unsigned int>(instances.size());
        m_instances.allocate((std::max)(instances.size(), std::size_t(1)) * sizeof(OptixInstance));
        if (m_instanceCount)
            CUDA_CHECK(cudaMemcpy(m_instances.get(), instances.data(), instances.size() * sizeof(OptixInstance),
                                  cudaMemcpyHostToDevice));
    }
    if (m_instanceCount) {
        OptixBuildInput input = {};
        input.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
        input.instanceArray.instances = address(m_instances.get());
        input.instanceArray.numInstances = m_instanceCount;
        buildAccel(input, false, refit, m_ias, stream);
    }
    m_report.instanceMs = millisecondsSince(begin);

    m_report.sphereBytes = m_sphereGas.storage.size();
    m_report.cylinderBytes = m_cylinderGas.storage.size();
    m_report.instanceBytes = m_ias.storage.size();
    m_report.ms = millisecondsSince(start);
}

void OptixTracer::trace(LaunchParams params, unsigned int width, unsigned int height, cudaStream_t stream)
{
    params.scene = m_ias.handle;  // 0 traces nothing: every ray misses
    // The copy of pageable memory returns once it is staged, so the local may go away.
    CUDA_CHECK(cudaMemcpyAsync(m_params.get(), &params, sizeof(params), cudaMemcpyHostToDevice, stream));
    check(optixLaunch(m_pipeline, stream, address(m_params.get()), sizeof(params), &m_table, width, height, 1), "launch");
}

}  // namespace ox
