#ifndef MOLECULAR_VIEWER_VERSIONS_H
#define MOLECULAR_VIEWER_VERSIONS_H

#include <string>
#include <vector>

#include "render/renderer.h"
#include "render/viewer.h"
#include "utils/scene_config_loader.h"

namespace viewer
{

/** One version of the rasterizer that the viewer offers. */
struct Version
{
    std::string id;           ///< Stable, for the command line and files: "hybrid".
    std::string name;         ///< Shown to the user.
    std::string description;
    render::OcclusionControl occlusion = render::OcclusionControl::None;
    bool placements = false;  ///< It reads SceneData::placements; for the others they are expanded.
    bool cuda = false;
    std::string unavailable;  ///< Why it cannot be chosen; empty if it can.
    render::RendererFactory create;
    std::string section;      ///< Of its options: "section.key". Filled by allVersions().
};

/** Every version, also the ones this build or this computer cannot run (with the reason). */
std::vector<Version> allVersions(int argc, char** argv);

/** Waits for the CUDA work in progress. */
void waitForCuda();

/** The CUDA error nobody has read, and clears it. Empty if there is none. */
std::string takeCudaError();

/**
 * Factories compiled next to their renderer: the headers of these versions need include
 * folders that the others must not see.
 */
render::RendererFactory hybridFactory(int argc, char** argv);
render::RendererFactory outOfCoreFactory(int argc, char** argv);
render::RendererFactory optixFactory(int argc, char** argv);

}  // namespace viewer

#endif
