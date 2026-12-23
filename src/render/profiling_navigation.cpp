// Compiled only with RASTER_PROFILER=ON (src/CMakeLists.txt).
#include "render/profiling_navigation.h"

#include <filesystem>
#include <stdexcept>

#include <rastersoft_profiler/navigation.h>

#include "ux/harness/harness.h"

namespace profiling {
namespace {

glm::vec3 vec3(const float v[3])
{
    return {v[0], v[1], v[2]};
}

void copy(const glm::vec3& from, float to[3])
{
    to[0] = from.x;
    to[1] = from.y;
    to[2] = from.z;
}

Route follow(pf::Path path)
{
    auto curve = std::make_shared<const pf::PathCurve>(std::move(path));
    Route route;
    for (const pf::Waypoint& w : curve->path().points)
    {
        const glm::vec3 position = vec3(w.pose.position);
        route.checkpoints.emplace_back(position, position + vec3(w.pose.front));
    }
    // A path needs two ends, as loadCheckpoints() does with a single pose.
    if (route.checkpoints.size() == 1) route.checkpoints.push_back(route.checkpoints.front());
    route.curve = [curve](double u) {
        const pf::Pose pose = curve->pose(u);
        const glm::vec3 position = vec3(pose.position);
        return CameraControlledPath::CurvePose{position, position + vec3(pose.front), pose.fovY, curve->mdFrame(u)};
    };
    if (curve->path().curve == pf::Curve::CatmullRom)
    {
        route.distance = [curve](double u) { return curve->distance(u); };
        route.position = [curve](double length) { return curve->at(length); };
    }
    return route;
}

} // namespace

Route routeFromOptions(const std::vector<std::pair<glm::vec3, glm::vec3>>& checkpoints)
{
    const std::string file = harness::routePath();
    const std::string curveName = harness::curveName();
    if (file.empty() && curveName.empty()) return {};

    pf::Path path;
    if (!file.empty())
    {
        path = pf::readPath(file);
    }
    else
    {
        for (const auto& [position, target] : checkpoints)
        {
            pf::Waypoint w;
            copy(position, w.pose.position);
            copy(target - position, w.pose.front);
            path.points.push_back(w);
        }
    }
    if (!curveName.empty()) path.curve = pf::curveFromName(curveName);
    // Straight lines between the checkpoints of the scene are what runs without the profiler do.
    if (file.empty() && path.curve == pf::Curve::Linear) return {};
    return follow(std::move(path));
}

RouteRecorder::RouteRecorder() : m_path(std::make_unique<pf::Path>())
{
    m_path->curve = pf::Curve::Linear;
}

RouteRecorder::~RouteRecorder() = default;

void RouteRecorder::add(const glm::vec3& position, const glm::vec3& front, const glm::vec3& up, float fovY,
                        long long mdFrame, double seconds)
{
    pf::Waypoint w;
    w.name = "frame " + std::to_string(m_path->points.size());
    copy(position, w.pose.position);
    copy(front, w.pose.front);
    copy(up, w.pose.up);
    w.pose.fovY = fovY;
    w.mdFrame = mdFrame;
    w.time = seconds;
    m_path->points.push_back(std::move(w));
}

size_t RouteRecorder::size() const { return m_path->points.size(); }

bool RouteRecorder::write(const std::string& file) const { return pf::writePath(file, *m_path); }

void RouteRecorder::clear() { m_path->points.clear(); }

bool appendWaypoint(const std::string& file, const glm::vec3& position, const glm::vec3& front, const glm::vec3& up,
                    float fovY, long long mdFrame)
{
    pf::Path path;
    if (std::filesystem::exists(file))
    {
        try
        {
            path = pf::readPath(file);
        }
        catch (const std::runtime_error&)
        {
            return false;  // Never overwrite a file that this cannot read.
        }
    }
    pf::Waypoint w;
    w.name = "pose " + std::to_string(path.points.size() + 1);
    copy(position, w.pose.position);
    copy(front, w.pose.front);
    copy(up, w.pose.up);
    w.pose.fovY = fovY;
    w.mdFrame = mdFrame;
    path.points.push_back(std::move(w));
    return pf::writePath(file, path);
}

std::string newRouteFile(const std::string& folder)
{
    for (int i = 1;; ++i)
    {
        const std::filesystem::path file = std::filesystem::path(folder) / ("route_" + std::to_string(i) + ".json");
        if (!std::filesystem::exists(file)) return file.string();
    }
}

} // namespace profiling
