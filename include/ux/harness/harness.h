#ifndef _HARNESS_H_
#define _HARNESS_H_

#include <cstddef>
#include <string>

/**
 * @brief Hooks that let the pipelines run unattended (see verification/README.md).
 *
 * Every option is read from the command line (--name value) or, failing that,
 * from the environment (RS_NAME). With no option given all hooks are no-ops.
 *
 *   --config <path>      scene configuration file
 *   --frames <N>         time N frames sampled uniformly along the benchmark path
 *   --seconds <S>        play the benchmark path in real time and time S seconds
 *   --hold <C>           with --frames: stay at checkpoint C (decimals allowed) instead of moving
 *   --hold-step <D>      with --hold: alternate between C and C + D (the camera never stays still)
 *   --path <A,B>         with --frames: go from checkpoint A to B instead of over the whole path
 *   --pose-step <D>      reach every --poses checkpoint moving D checkpoints per frame, so the
 *                        picture is the one a moving camera sees (0: the camera waits there)
 *   --warmup <W>         untimed frames before each screenshot and before timing (60)
 *   --screenshot <path>  BMP of the back buffer, without the UI
 *   --poses <a,b,..>     checkpoints to capture (0); negative counts from the end
 *   --frame-csv <path>   per-frame times
 *   --vsync <off|keep>   swap interval of an unattended run (off)
 *   --toggle <a,b,..>    flip these view toggles a few frames after the start, as their keys
 *                        would (names in viewer.cpp, plus Renderer::toggleOption such as
 *                        cuda_graph, or trajectory to play a multi-frame file, one step per
 *                        drawn frame); exercises switching at run time
 *   --checkpoints <path> camera path to follow instead of the one of the scene: a CSV of saved
 *                        poses (F8 in any pipeline, see ux/cinematic/checkpoint_file.h)
 *   --profiler 1         start the application's Profiler when timing starts
 */
namespace harness {

/** @brief True when an unattended run was requested. */
bool active();

/** @brief The --config value, or @p fallback when not given. */
std::string configPath(const std::string& fallback);

/** @brief The --checkpoints value, empty when not given. */
std::string checkpointsPath();

/** @brief True when the swap interval must be forced to 0. */
bool disableVsync();

/**
 * @brief Camera pose the current frame must use.
 *
 * @return false when the application's own camera update must run.
 */
bool cameraPose(std::size_t checkpointCount, std::size_t& index, float& progress);

/** @brief False in the frames of an unattended run whose time is not recorded: screenshots and warmup. */
bool timing();

/** @brief True when the frame being presented must be saved into @p path. */
bool screenshotDue(std::string& path);

/** @brief Writes RGBA8 pixels (rows bottom-up when @p bottomUp) as a BMP. */
bool saveBmp(const std::string& path, const unsigned char* rgba, int width, int height, bool bottomUp);

/** @brief True exactly once, when the toggles in @p names (comma separated) must be flipped. */
bool consumeToggles(std::string& names);

/** @brief True exactly once, when the Profiler has to start saving frames. */
bool consumeProfilerStart();

/**
 * @brief Records the frame that has just been presented.
 *
 * @return false when the run is complete and the application must exit.
 */
bool endFrame();

} // namespace harness

#endif // _HARNESS_H_
