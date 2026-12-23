#ifndef _HARNESS_H_
#define _HARNESS_H_

#include <cstddef>
#include <functional>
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
 *
 * These need RASTER_PROFILER=ON (render/profiling_navigation.h):
 *   --route <path.json>  camera path to follow: points with their field of view and frame of the
 *                        molecular dynamics (F8 and F9 save them, see docs/profiler.md)
 *   --curve <name>       linear (straight lines, each segment in the same time, as without it) or
 *                        catmull_rom (a smooth curve through every checkpoint, at constant speed);
 *                        by default the one of the --route file, or linear
 *   --record-route <path.json>  saves the poses of the timed frames as a path that --route follows
 *                        frame by frame
 *   --capture <a,b,..>   what each --screenshot saves: color (the BMP), depth (view depth, float32)
 *                        and id (entity ids, uint32), the last two as NumPy .npy next to the BMP
 */
namespace harness {

/** @brief True when an unattended run was requested. */
bool active();

/** @brief The --config value, or @p fallback when not given. */
std::string configPath(const std::string& fallback);

/** @brief The --checkpoints value, empty when not given. */
std::string checkpointsPath();

/** @brief The --route, --curve and --record-route values, empty when not given. */
std::string routePath();
std::string curveName();
std::string recordRoutePath();

/** @brief True when --capture asks for @p kind (color, depth or id); color when --capture is not given. */
bool captures(const std::string& kind);

/**
 * @brief Moves the timed frames at constant speed along the path instead of by equal steps of checkpoints.
 *
 * @param distance length of the path from its start to a path position.
 * @param position the path position at a length; the inverse of @p distance.
 */
void setPathLength(std::function<double(double)> distance, std::function<double(double)> position);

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

/**
 * @brief Writes a width x height image of 4-byte values as a NumPy .npy file, rows from the top.
 *
 * @param type "<f4" (float32) or "<u4" (uint32).
 */
bool saveNpy(const std::string& path, const void* values, int width, int height, const char* type, bool bottomUp);

/** @brief @p path with @p suffix before its extension: shot.bmp, "_depth", ".npy" gives shot_depth.npy. */
std::string siblingPath(const std::string& path, const std::string& suffix, const std::string& extension);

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
