/**
 * @file optix_tracer.h
 * @brief OptiX pipeline and acceleration structures for spheres and cylinders.
 *
 * Spheres and cylinders each have two modes, chosen independently:
 *   custom  boxes with an intersection program that calls the functions of the rasterizers;
 *   native  OptiX's own primitives: spheres, and round linear curves (capsules) for the cylinders.
 *           RTX 50 GPUs intersect both in the RT cores.
 */

#ifndef OPTIX_TRACER_H
#define OPTIX_TRACER_H

#include <cstdint>

#include <cuda_runtime.h>
#include <optix.h>
#include <glm/glm.hpp>

#include "cuda_raii.h"
#include "optix/optix_params.h"

namespace ox
{

struct Modes
{
    bool builtinSpheres = false;
    bool builtinCylinders = false;
    bool operator==(const Modes& other) const
    {
        return builtinSpheres == other.builtinSpheres && builtinCylinders == other.builtinCylinders;
    }
};

/** What the last build or refit cost. Times include the compaction and wait for the GPU. */
struct BuildReport
{
    bool refit = false;
    double ms = 0.0;
    double sphereMs = 0.0, cylinderMs = 0.0, instanceMs = 0.0;
    std::size_t sphereBytes = 0, cylinderBytes = 0, instanceBytes = 0;  ///< What stays allocated
    std::size_t peakBytes = 0;  ///< Most device memory taken since the start of the build, with the structures made so far
    std::size_t totalBytes() const { return sphereBytes + cylinderBytes + instanceBytes; }
};

class OptixTracer
{
public:
    /** @throws std::runtime_error when OptiX is not available. */
    explicit OptixTracer(Modes modes);
    ~OptixTracer();
    OptixTracer(const OptixTracer&) = delete;
    OptixTracer& operator=(const OptixTracer&) = delete;

    /** Builds everything. Blocks until done; the scene buffers are only read during the call. */
    void build(const glm::vec4* spheres, int sphereCount, const CylinderIndex* cylinders, int cylinderCount,
               cudaStream_t stream);

    /**
     * The spheres moved in place (cylinders follow). The first call rebuilds with updates
     * allowed, which costs some trace speed from then on; the next ones refit.
     */
    void update(const glm::vec4* spheres, int sphereCount, const CylinderIndex* cylinders, int cylinderCount,
                cudaStream_t stream);

    /** Queues one ray per pixel. The scene handle is filled in here. */
    void trace(LaunchParams params, unsigned int width, unsigned int height, cudaStream_t stream);

    const BuildReport& report() const { return m_report; }

private:
    using Bytes = hybrid::DeviceBuffer<char>;
    struct Accel
    {
        Bytes storage;
        OptixTraversableHandle handle = 0;
    };

    void destroyPipeline();
    void createPipeline();
    void createBindingTable();
    void make(const glm::vec4* spheres, int sphereCount, const CylinderIndex* cylinders, int cylinderCount,
              bool refit, cudaStream_t stream);
    void buildAccel(const OptixBuildInput& input, bool compact, bool refit, Accel& accel, cudaStream_t stream);
    void samplePeak();

    Modes m_modes;
    OptixDeviceContext m_context = nullptr;
    OptixModule m_module = nullptr;
    OptixModule m_sphereModule = nullptr;
    OptixModule m_curveModule = nullptr;
    OptixProgramGroup m_groups[4] = {};  ///< raygen, miss, sphere hit, cylinder hit
    OptixPipeline m_pipeline = nullptr;
    OptixShaderBindingTable m_table = {};
    Bytes m_records;

    Accel m_sphereGas;
    Accel m_cylinderGas;
    Accel m_ias;
    Bytes m_instances;
    unsigned int m_instanceCount = 0;
    bool m_updatable = false;
    BuildReport m_report;
    std::size_t m_freeAtStart = 0;

    /** Launch parameters on the device; the stream orders uploads and launches. */
    Bytes m_params;
};

}  // namespace ox

#endif
