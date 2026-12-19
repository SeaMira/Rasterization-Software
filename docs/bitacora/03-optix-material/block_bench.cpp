// Throwaway: cost of the acceleration structures of out-of-core blocks of 512 atoms.
// Builds N geometry structures (GAS) of 512 spheres back to back in one stream, and an
// instance structure (IAS) over them. Prints one line per measurement.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include <cuda_runtime.h>
#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>

#define CU(x) do { cudaError_t e = (x); if (e) { std::printf("CUDA %s line %d\n", cudaGetErrorString(e), __LINE__); std::exit(1); } } while (0)
#define OX(x) do { OptixResult r = (x); if (r) { std::printf("OptiX %s line %d\n", optixGetErrorName(r), __LINE__); std::exit(1); } } while (0)

static OptixDeviceContext ctx;
static cudaStream_t stream;
constexpr int kAtoms = 512;
constexpr size_t kAlign = 256;
static size_t up(size_t v) { return (v + kAlign - 1) / kAlign * kAlign; }
static CUdeviceptr ptr(const void* p) { return reinterpret_cast<CUdeviceptr>(p); }

struct Clock {
    cudaEvent_t a, b; std::chrono::steady_clock::time_point t0;
    Clock() { cudaEventCreate(&a); cudaEventCreate(&b); }
    void begin() { cudaStreamSynchronize(stream); t0 = std::chrono::steady_clock::now(); cudaEventRecord(a, stream); }
    // returns gpu ms; host ms (submission plus wait) in hostMs
    float end(double& hostMs) { cudaEventRecord(b, stream); cudaEventSynchronize(b); hostMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); float ms; cudaEventElapsedTime(&ms, a, b); return ms; }
};
static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

struct Result { double gpuMs, hostMs, compactMs, tempBytes, builtBytes, finalBytes; std::vector<OptixTraversableHandle> handles; char* arena = nullptr; };

// n GAS of 512 spheres. builtin: OptiX spheres, else custom boxes. compact: also compacts every one.
static Result buildBatch(bool builtin, int n, bool compact, unsigned fastFlag, const std::vector<float>& hostSpheres, const std::vector<float>& hostBoxes, bool keep)
{
    float4* dSpheres; float* dBoxes;
    CU(cudaMalloc(&dSpheres, hostSpheres.size() * 4)); CU(cudaMemcpy(dSpheres, hostSpheres.data(), hostSpheres.size() * 4, cudaMemcpyHostToDevice));
    CU(cudaMalloc(&dBoxes, hostBoxes.size() * 4)); CU(cudaMemcpy(dBoxes, hostBoxes.data(), hostBoxes.size() * 4, cudaMemcpyHostToDevice));
    const unsigned flags = OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;
    OptixAccelBuildOptions opt = {};
    opt.buildFlags = fastFlag | (compact ? OPTIX_BUILD_FLAG_ALLOW_COMPACTION : 0);
    opt.operation = OPTIX_BUILD_OPERATION_BUILD;
    auto input = [&](int g, CUdeviceptr* centers, CUdeviceptr* radii, CUdeviceptr* box) {
        OptixBuildInput in = {};
        if (builtin) {
            *centers = ptr(dSpheres + size_t(g) * kAtoms); *radii = *centers + 12;
            in.type = OPTIX_BUILD_INPUT_TYPE_SPHERES;
            in.sphereArray.vertexBuffers = centers; in.sphereArray.vertexStrideInBytes = 16; in.sphereArray.numVertices = kAtoms;
            in.sphereArray.radiusBuffers = radii; in.sphereArray.radiusStrideInBytes = 16;
            in.sphereArray.flags = &flags; in.sphereArray.numSbtRecords = 1;
        } else {
            *box = ptr(dBoxes + size_t(g) * kAtoms * 6);
            in.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
            in.customPrimitiveArray.aabbBuffers = box; in.customPrimitiveArray.numPrimitives = kAtoms;
            in.customPrimitiveArray.flags = &flags; in.customPrimitiveArray.numSbtRecords = 1;
        }
        return in;
    };
    CUdeviceptr c, r, b;
    OptixBuildInput in0 = input(0, &c, &r, &b);
    OptixAccelBufferSizes sizes;
    OX(optixAccelComputeMemoryUsage(ctx, &opt, &in0, 1, &sizes));
    const size_t outStride = up(sizes.outputSizeInBytes);
    char *temp, *arena; size_t* emitted;
    CU(cudaMalloc(&temp, up(sizes.tempSizeInBytes))); CU(cudaMalloc(&arena, outStride * n)); CU(cudaMalloc(&emitted, 8 * n));
    Result res = {};
    res.tempBytes = double(sizes.tempSizeInBytes); res.builtBytes = double(outStride) * n;
    res.handles.assign(n, 0);
    Clock clock; double host;
    clock.begin();
    for (int g = 0; g < n; ++g) {
        CUdeviceptr cc, rr, bb; OptixBuildInput in = input(g, &cc, &rr, &bb);
        OptixAccelEmitDesc emit = {}; emit.type = OPTIX_PROPERTY_TYPE_COMPACTED_SIZE; emit.result = ptr(emitted + g);
        OX(optixAccelBuild(ctx, stream, &opt, &in, 1, ptr(temp), sizes.tempSizeInBytes, ptr(arena + g * outStride), sizes.outputSizeInBytes, &res.handles[g], compact ? &emit : nullptr, compact ? 1 : 0));
        if (g % 32 == 31) cudaStreamSynchronize(stream);  // OptiX fails with "Failed to query command list event" when too many builds are queued
    }
    res.gpuMs = clock.end(host); res.hostMs = host;
    res.finalBytes = res.builtBytes;
    char* final = arena;
    if (compact) {
        std::vector<size_t> sz(n); CU(cudaMemcpy(sz.data(), emitted, 8 * n, cudaMemcpyDeviceToHost));
        std::vector<size_t> off(n); size_t total = 0;
        for (int g = 0; g < n; ++g) { off[g] = total; total += up(sz[g]); }
        char* compacted; CU(cudaMalloc(&compacted, total));
        clock.begin();
        for (int g = 0; g < n; ++g) { OX(optixAccelCompact(ctx, stream, res.handles[g], ptr(compacted + off[g]), sz[g], &res.handles[g])); if (g % 32 == 31) cudaStreamSynchronize(stream); }
        res.compactMs = clock.end(host);
        res.finalBytes = double(total);
        CU(cudaFree(arena)); final = compacted;
    }
    res.arena = keep ? final : nullptr;
    if (!keep) CU(cudaFree(final));
    CU(cudaFree(temp)); CU(cudaFree(emitted)); CU(cudaFree(dSpheres)); CU(cudaFree(dBoxes));
    return res;
}

int main()
{
    CU(cudaFree(nullptr)); CU(cudaStreamCreate(&stream)); OX(optixInit());
    OptixDeviceContextOptions co = {}; co.logCallbackLevel = 2; co.logCallbackFunction = [](unsigned l, const char* t, const char* m, void*) { std::printf("[%u][%s] %s\n", l, t, m); }; OX(optixDeviceContextCreate(nullptr, &co, &ctx));
    cudaDeviceProp prop; cudaGetDeviceProperties(&prop, 0); std::printf("device: %s\n", prop.name);

    const int maxN = 1024;
    std::vector<float> sph(size_t(maxN) * kAtoms * 4), box(size_t(maxN) * kAtoms * 6);
    std::mt19937 rng(1); std::uniform_real_distribution<float> pos(0.f, 20.f), rad(1.2f, 1.9f);   // a 20 A cube of atoms
    for (size_t i = 0; i < size_t(maxN) * kAtoms; ++i) {
        const float x = pos(rng), y = pos(rng), z = pos(rng), r = rad(rng);
        sph[4 * i] = x; sph[4 * i + 1] = y; sph[4 * i + 2] = z; sph[4 * i + 3] = r;
        box[6 * i] = x - r; box[6 * i + 1] = y - r; box[6 * i + 2] = z - r; box[6 * i + 3] = x + r; box[6 * i + 4] = y + r; box[6 * i + 5] = z + r;
    }
    const struct { const char* name; unsigned flag; } traces[] = {{"fast-trace", OPTIX_BUILD_FLAG_PREFER_FAST_TRACE}, {"fast-build", OPTIX_BUILD_FLAG_PREFER_FAST_BUILD}};
    std::printf("\n## GAS of %d atoms, batches (median of 5; 'gpu' = events around the whole batch, 'host' = wall clock incl. submission)\n", kAtoms);
    std::printf("| spheres | flags | compaction | GASes | gpu ms total | gpu us per GAS | host ms total | compaction gpu ms | temp KB | output KB per GAS (before) | KB per GAS (final) |\n|---|---|---|---|---|---|---|---|---|---|---|\n");
    for (bool builtin : {true, false}) for (auto& t : traces) for (bool compact : {false, true}) for (int n : {1, 64, 256, 1024}) {
        std::vector<double> gpu, host, cmp; Result last;
        for (int rep = 0; rep < 6; ++rep) {
            Result r = buildBatch(builtin, n, compact, t.flag, sph, box, false);
            if (rep) { gpu.push_back(r.gpuMs); host.push_back(r.hostMs); cmp.push_back(r.compactMs); }
            last = r;
        }
        std::printf("| %s | %s | %s | %d | %.3f | %.1f | %.3f | %.3f | %.1f | %.1f | %.1f |\n", builtin ? "built-in" : "custom", t.name, compact ? "yes" : "no", n,
                    median(gpu), 1000.0 * median(gpu) / n, median(host), median(cmp), last.tempBytes / 1024, last.builtBytes / n / 1024, last.finalBytes / n / 1024);
    }

    // IAS over the batch of 1024 compacted GAS (built-in spheres, fast-trace).
    Result kept = buildBatch(true, maxN, true, OPTIX_BUILD_FLAG_PREFER_FAST_TRACE, sph, box, true);
    std::printf("\n## IAS over %d GAS of %d built-in spheres (median of 9)\n| instances | flags | gpu ms | host ms | temp KB | output KB |\n|---|---|---|---|---|---|\n", maxN, kAtoms);
    for (int n : {1000, 5000}) for (auto& t : traces) {
        std::vector<OptixInstance> inst(n);
        for (int i = 0; i < n; ++i) {
            inst[i] = {}; inst[i].transform[0] = inst[i].transform[5] = inst[i].transform[10] = 1.f;
            inst[i].transform[3] = float(i % 100) * 25.f; inst[i].transform[7] = float((i / 100) % 100) * 25.f; inst[i].transform[11] = float(i / 10000) * 25.f;
            inst[i].visibilityMask = 1; inst[i].traversableHandle = kept.handles[i % maxN];
        }
        OptixInstance* dInst; CU(cudaMalloc(&dInst, n * sizeof(OptixInstance))); CU(cudaMemcpy(dInst, inst.data(), n * sizeof(OptixInstance), cudaMemcpyHostToDevice));
        OptixBuildInput in = {}; in.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES; in.instanceArray.instances = ptr(dInst); in.instanceArray.numInstances = n;
        OptixAccelBuildOptions opt = {}; opt.buildFlags = t.flag; opt.operation = OPTIX_BUILD_OPERATION_BUILD;
        OptixAccelBufferSizes sizes; OX(optixAccelComputeMemoryUsage(ctx, &opt, &in, 1, &sizes));
        char *temp, *out; CU(cudaMalloc(&temp, sizes.tempSizeInBytes)); CU(cudaMalloc(&out, sizes.outputSizeInBytes));
        std::vector<double> gpu, host; Clock clock;
        for (int rep = 0; rep < 10; ++rep) {
            OptixTraversableHandle h; double hm; clock.begin();
            OX(optixAccelBuild(ctx, stream, &opt, &in, 1, ptr(temp), sizes.tempSizeInBytes, ptr(out), sizes.outputSizeInBytes, &h, nullptr, 0));
            const float g = clock.end(hm); if (rep) { gpu.push_back(g); host.push_back(hm); }
        }
        std::printf("| %d | %s | %.3f | %.3f | %.1f | %.1f |\n", n, t.name, median(gpu), median(host), sizes.tempSizeInBytes / 1024.0, sizes.outputSizeInBytes / 1024.0);
        CU(cudaFree(temp)); CU(cudaFree(out)); CU(cudaFree(dInst));
    }
    return 0;
}
