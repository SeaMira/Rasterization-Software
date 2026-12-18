#ifndef MOLECULE_LOADER_FRAME_MODE_H
#define MOLECULE_LOADER_FRAME_MODE_H

#include <charconv>
#include <stdexcept>
#include <string>

/** Frame selector meaning "merge every frame of the file into one scene". */
inline constexpr int kMergeAllFrames = -1;

/**
 * @brief Parses a frame mode: "merge_all", "first" or a zero-based frame index.
 *
 * "merge_all" superimposes all the models of a multi-model file (identical atoms are
 * de-duplicated by position and radius); it is the historical behavior the benchmarks use.
 * "first" is the correct choice for visualization.
 *
 * @return kMergeAllFrames or the index of the frame to load.
 * @throws std::runtime_error for anything else.
 */
inline int parseFrameMode(const std::string& mode)
{
    if (mode == "merge_all") return kMergeAllFrames;
    if (mode == "first") return 0;

    int index = -1;
    const char* end = mode.data() + mode.size();
    const auto [parsed, error] = std::from_chars(mode.data(), end, index);
    if (error != std::errc{} || parsed != end || index < 0)
        throw std::runtime_error("Invalid scene.frame_mode '" + mode +
                                 "' (expected merge_all, first or a frame index)");
    return index;
}

#endif // MOLECULE_LOADER_FRAME_MODE_H
