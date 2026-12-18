#ifndef RENDER_VIEWER_H
#define RENDER_VIEWER_H

#include <functional>
#include <memory>
#include <string>

#include "render/renderer.h"
#include "utils/scene_config_loader.h"

namespace render
{

struct ViewerInfo
{
    std::string title;         ///< Window title.
    std::string csvDirectory;  ///< Profiler output, relative to the build directory ("media/csv/...").
};

/** Creates the pipeline. Runs after the GL context exists. Throws std::exception on failure. */
using RendererFactory = std::function<std::unique_ptr<Renderer>(const SceneSettings& settings)>;

/**
 * @brief Runs the application of one pipeline: loads the configured scene, opens the window
 *        and renders until it is closed. The verification harness options work for every
 *        pipeline that starts here.
 * @return process exit code.
 */
int runViewer(const ViewerInfo& info, const RendererFactory& createRenderer);

} // namespace render

#endif // RENDER_VIEWER_H
