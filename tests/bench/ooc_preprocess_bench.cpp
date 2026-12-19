// Times ooc::preprocess for one hierarchy and measures the peak extra memory and the quality of the blocks.
//   ooc_preprocess_bench <atoms.bin>[*copies] <bvh|octree> [atomsPerBlock] [blocksPerLeaf]
// atoms.bin is a raw array of float4 (x, y, z, radius). `*K` tiles K copies of it on a lattice (a synthetic
// scene of K times the size). Run it once per measurement: the peak is read from the process.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

#include <windows.h>
#include <psapi.h>

#include "outofcore/preprocessor.h"

namespace {

size_t privateBytes() {
    PROCESS_MEMORY_COUNTERS_EX counters{};
    GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&counters), sizeof(counters));
    return counters.PrivateUsage;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <atoms.bin>[*copies] <bvh|octree> [atomsPerBlock] [blocksPerLeaf]\n", argv[0]);
        return 1;
    }
    std::string input = argv[1];
    int copies = 1;
    if (const size_t star = input.find('*'); star != std::string::npos) {
        copies = std::atoi(input.c_str() + star + 1);
        input.resize(star);
    }
    OocConfig config;
    config.hierarchy = parseHierarchy(argv[2]);
    if (argc > 3) config.atomsPerBlock = std::atoi(argv[3]);
    if (argc > 4) config.blocksPerLeaf = std::atoi(argv[4]);

    std::vector<glm::vec4> base;
    {
        FILE* f = std::fopen(input.c_str(), "rb");
        if (!f) { std::fprintf(stderr, "cannot open %s\n", input.c_str()); return 1; }
        glm::vec4 a;
        while (std::fread(&a, sizeof(a), 1, f) == 1) base.push_back(a);
        std::fclose(f);
    }
    std::vector<glm::vec4> atoms;
    if (copies <= 1) {
        atoms = std::move(base);
    } else {
        glm::vec3 lo(1e30f), hi(-1e30f);
        for (const auto& a : base) { lo = glm::min(lo, glm::vec3(a)); hi = glm::max(hi, glm::vec3(a)); }
        const glm::vec3 step = (hi - lo) * 1.1f;
        const int side = static_cast<int>(std::ceil(std::cbrt(static_cast<double>(copies))));
        atoms.reserve(base.size() * copies);
        for (int c = 0; c < copies; c++) {
            const glm::vec3 shift(step.x * (c % side), step.y * ((c / side) % side), step.z * (c / (side * side)));
            for (const auto& a : base) atoms.emplace_back(glm::vec3(a) + shift, a.w);
        }
        std::vector<glm::vec4>().swap(base);
    }

    // Sample the private bytes of the process while preprocess runs.
    const size_t before = privateBytes();
    std::atomic<size_t> peak{before};
    std::atomic<bool> running{true};
    std::thread sampler([&] {
        while (running) {
            size_t now = privateBytes(), seen = peak;
            while (now > seen && !peak.compare_exchange_weak(seen, now)) {}
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    });

    const std::string dir = "ooc_bench_data";
    const auto t0 = std::chrono::steady_clock::now();
    ooc::PreprocessResult r = ooc::preprocess(atoms.data(), static_cast<uint32_t>(atoms.size()), dir, config);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    running = false;
    sampler.join();

    double sumArea = 0.0, sumVolume = 0.0, maxDiag = 0.0;
    for (const auto& b : r.blocks) {
        const glm::vec3 e = b.aabbMax - b.aabbMin;
        sumArea += 2.0 * (e.x * e.y + e.y * e.z + e.z * e.x);
        sumVolume += static_cast<double>(e.x) * e.y * e.z;
        maxDiag = std::max(maxDiag, static_cast<double>(glm::length(e)));
    }
    const size_t n = std::max<size_t>(1, r.blocks.size());
    std::printf("RESULT hierarchy=%s atoms=%zu blocks=%zu nodes=%zu depth=%d threads=%s total_ms=%.0f order_ms=%.0f blocks_file_ms=%.0f "
                "hierarchy_ms=%.0f peak_extra_MiB=%.0f mean_block_area=%.0f sum_block_volume_M=%.2f max_diag=%.1f lod_atoms=%zu\n",
                argv[2], atoms.size(), r.blocks.size(), r.octreeNodes.size(), r.treeDepth,
                std::getenv("OOC_THREADS") ? std::getenv("OOC_THREADS") : "all", ms, r.metrics.msMortonPipeline,
                r.metrics.msBlocksAndFile, r.metrics.msOctreeBuild,
                (peak.load() - before) / (1024.0 * 1024.0), sumArea / n, sumVolume / 1e6, maxDiag, r.lodAtoms.size());
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    return 0;
}
