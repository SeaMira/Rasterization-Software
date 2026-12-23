#ifndef RENDER_PROFILING_NAVIGATION_H
#define RENDER_PROFILING_NAVIGATION_H

/**
 * @file profiling_navigation.h
 * @brief Camera paths of the profiler: smooth curves, path.json files and recorded routes.
 *
 * Only with RASTER_PROFILER=ON: the profiler gives the poses, and this adapter puts the camera of the
 * rasterizer there. Without it the checkpoints are joined by straight lines, as always.
 */
#if defined(PF_ENABLED)

#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <glm/glm.hpp>

#include "ux/cinematic/camera_controlled_movement.h"

namespace pf { struct Path; }

namespace profiling {

/** Checkpoints and what joins them. */
struct Route
{
    std::vector<std::pair<glm::vec3, glm::vec3>> checkpoints;  ///< Position and target of each point.
    CameraControlledPath::Curve curve;                         ///< Empty: straight lines, as without the profiler.
    std::function<double(double)> distance;                    ///< Empty unless the speed is constant.
    std::function<double(double)> position;
};

/**
 * @brief The route of --route and --curve, or one with nothing in it when neither asks for anything.
 *
 * @param checkpoints the ones of the scene or of --checkpoints, used when there is no --route.
 * @throws std::runtime_error if the file cannot be read or the curve is unknown.
 */
Route routeFromOptions(const std::vector<std::pair<glm::vec3, glm::vec3>>& checkpoints);

/** Poses of consecutive frames, saved as a path that --route follows frame by frame. */
class RouteRecorder
{
public:
    RouteRecorder();
    ~RouteRecorder();

    void add(const glm::vec3& position, const glm::vec3& front, const glm::vec3& up, float fovY, long long mdFrame,
             double seconds);
    size_t size() const;
    bool write(const std::string& file) const;
    void clear();

private:
    std::unique_ptr<pf::Path> m_path;
};

/** Adds a named pose at the end of a path file, creating it if needed. False if it cannot. */
bool appendWaypoint(const std::string& file, const glm::vec3& position, const glm::vec3& front, const glm::vec3& up,
                    float fovY, long long mdFrame);

/** A file name that does not exist yet: folder/route_1.json, route_2.json... */
std::string newRouteFile(const std::string& folder);

} // namespace profiling

#endif // PF_ENABLED

#endif // RENDER_PROFILING_NAVIGATION_H
