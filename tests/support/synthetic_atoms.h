#pragma once

#include <cstdint>
#include <random>
#include <vector>
#include <glm/glm.hpp>

// Deterministic atom cloud (xyz = centre, w = radius). Radii are distinct enough
// for atoms to be told apart after reordering.
inline std::vector<glm::vec4> makeAtoms(uint32_t count, uint32_t seed = 1234) {
    std::mt19937 rng(seed);
    auto uniform = [&rng](float lo, float hi) {
        return lo + (hi - lo) * (static_cast<float>(rng() % 100000u) / 100000.0f);
    };
    std::vector<glm::vec4> atoms(count);
    for (auto& a : atoms) {
        a.x = uniform(-50.0f, 50.0f);
        a.y = uniform(-20.0f, 80.0f);
        a.z = uniform(0.0f, 30.0f);
        a.w = uniform(0.5f, 2.0f);
    }
    return atoms;
}
