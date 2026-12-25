#ifndef MOLECULAR_VIEWER_SESSION_H
#define MOLECULAR_VIEWER_SESSION_H

#include <array>
#include <cstdint>
#include <deque>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "molecule_loader/trajectory.h"
#include "render/param.h"
#include "render/post_effects.h"
#include "render/renderer.h"
#include "scene/scene_data.h"
#include "scene/style.h"
#include "ux/camera.h"
#include "versions.h"

namespace viewer
{

/** Sphere around the whole scene. */
struct Bounds
{
    glm::vec3 center{0.0f};
    float radius = 1.0f;
};

/** What the user asks for. Control changes this; Session::apply() does the work. */
struct Wanted
{
    size_t version = 0;
    bool occlusion = false;
    scene::Style style;
    bool fitPanel = true;            ///< The image takes the size of its panel; if not, the fixed one.
    int fixedWidth = 0, fixedHeight = 0;
    int width = 0, height = 0;       ///< Of the panel.
    int guestWidth = 0, guestHeight = 0;  ///< Of the phone while it has the control; then nothing else counts.
    bool vsync = true;
    render::FrameOptions options;
    render::PostEffects::Params effects;
};

/** Who asks what is under a pixel: each one gets its own answer. */
enum class Asker { Mouse, Phone };

/** What is under a pixel. */
struct Pick
{
    glm::ivec2 pixel{0};      ///< Row 0 at the bottom.
    uint32_t entity = render::NO_ENTITY;
    bool hit = false;
    glm::vec3 position{0.0f};  ///< Point of the surface; only if hit.
};

/** Text about the selected atom or bond. */
struct SelectionInfo
{
    std::vector<std::string> lines;
    glm::vec3 center{0.0f};
    float radius = 1.0f;
};

struct Playback
{
    std::unique_ptr<TrajectoryReader> reader;
    std::string unavailable;  ///< Why there is no reader.
    bool playing = false;
    int frame = 0;
    float fps = 10.0f;
};

/**
 * The scene, one live version of the rasterizer and the image it draws. Knows nothing of the
 * user interface. Only the thread that owns the OpenGL context may use it.
 *
 * Every change is a new value in @c wanted: apply() compares it with what is running and does
 * the work once, at the start of a frame, whoever asked for it.
 */
class Session
{
public:
    /** Loads the scene of the settings. Throws std::exception if it cannot. */
    Session(std::vector<Version> versions, const SceneSettings& settings);
    ~Session();
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;

    Wanted wanted;
    uint32_t selected = render::NO_ENTITY;
    Playback playback;
    bool measureGpu = false;  ///< Waits for the GPU before and after drawing: exact, but slower.
    std::string error;        ///< Last failure, until the interface shows it and clears it.

    /** Settings that the next scene and the next version will read; see reopenScene() and restartVersion(). */
    SceneSettings& nextSettings() { return m_nextSettings; }
    /** Loads the scene again at the next apply(). The current one stays if it cannot be read. */
    void reopenScene() { m_reopen = true; }
    /** Starts the live version again at the next apply(), so that it reads its settings. */
    void restartVersion() { m_restart = true; }

    /** Options of versions by "section.key", as text: a version gets its own when it starts. */
    render::ParamTexts keptValues;
    /** Options that the live version declares, named "section.key". Valid until startNumber() changes. */
    std::vector<render::Param> versionParams() const;
    /** Changes every time a renderer starts or goes away. */
    int startNumber() const { return m_startNumber; }

    /** What the next apply() will do if it may take long enough to warn first; empty if not. */
    std::string slowChange() const;
    /** Brings the renderer to what @c wanted says. After a failure the previous version comes back. */
    void apply();
    /** Draws a frame into output(). Does nothing if there is no renderer. */
    void render(Camera& camera);

    /** The last image, GL_RGB8 with row 0 at the bottom. It outlives the renderer that drew it. */
    GLuint output() const { return m_outputTexture; }
    int width() const { return m_width; }
    int height() const { return m_height; }

    /**
     * Asks what is under a pixel, or the nearest thing within @p reach pixels of it. The answer is in
     * takePick() after the next render().
     */
    void pick(glm::ivec2 pixel, Asker who = Asker::Mouse, int reach = 0) { question(who).asked = {pixel, reach}; }
    std::optional<Pick> takePick(Asker who = Asker::Mouse) { return std::exchange(question(who).answer, std::nullopt); }
    std::optional<SelectionInfo> selection() const;

    const std::vector<Version>& versions() const { return m_versions; }
    const Version& version() const { return m_versions[m_version]; }
    size_t versionIndex() const { return m_version; }
    render::Renderer* renderer() const { return m_renderer.get(); }
    const scene::SceneData& scene() const { return m_styled; }
    const SceneSettings& settings() const { return m_settings; }
    const Bounds& bounds() const { return m_bounds; }
    uint64_t atoms() const { return m_atoms; }
    uint64_t bonds() const { return m_scene.cylinders.size(); }
    /** Changes every time another scene is opened. */
    int sceneNumber() const { return m_sceneNumber; }

    void showPlaybackFrame(int frame) { m_nextFrame = frame; }
    void advancePlayback(float seconds);

    double drawMs() const { return m_drawMs; }      ///< With measureGpu until the GPU ends; if not, only the CPU side.
    double switchMs() const { return m_switchMs; }  ///< Last change of version.

    void log(const std::string& text);
    const std::deque<std::string>& messages() const { return m_log; }
    /** OpenGL and CUDA errors since the last call; they are also written to the log. */
    int takeApiErrors();

private:
    void adoptScene(scene::SceneData&& scene, const SceneSettings& settings);
    void openNextScene();
    void dropRenderer();
    void giveKeptValues();
    void openPlayback();
    void prepareScene(const Version& version, const scene::Style& style);
    void startRenderer(size_t version);
    void changeVersion();
    void resizeOutput(int width, int height);
    void applyPlaybackFrame(int frame);
    Pick readPick(glm::ivec2 pixel, int reach, Camera& camera, const render::RenderTargets& targets);
    void fail(const std::string& what);

    std::vector<Version> m_versions;
    SceneSettings m_settings;
    SceneSettings m_nextSettings;
    bool m_reopen = false, m_restart = false;
    int m_startNumber = 0;

    scene::SceneData m_scene;    ///< As loaded.
    scene::SceneData m_styled;   ///< As drawn. The renderer may keep a pointer to it.
    scene::Style m_style;        ///< Style of m_styled.
    bool m_styledPlaced = false; ///< m_styled keeps the placements.
    int m_styledNumber = 0;      ///< sceneNumber() of m_styled.
    Bounds m_bounds;
    uint64_t m_atoms = 0;
    int m_sceneNumber = 0;

    std::unique_ptr<render::Renderer> m_renderer;
    size_t m_version = 0;
    bool m_occlusion = false;
    bool m_gaveUp = false;       ///< Nothing works: wait for another version or scene.
    size_t m_gaveUpVersion = 0;

    int m_width = 0, m_height = 0;
    GLuint m_outputTexture = 0, m_outputFramebuffer = 0;
    std::unique_ptr<render::PostEffects> m_effects;
    glm::ivec2 m_effectsSize{0};

    struct Question
    {
        struct Place { glm::ivec2 pixel; int reach; };
        std::optional<Place> asked;
        std::optional<Pick> answer;
    };
    Question& question(Asker who) { return m_questions[static_cast<size_t>(who)]; }
    std::array<Question, 2> m_questions;
    std::optional<int> m_nextFrame;
    float m_playbackTime = 0.0f;
    std::vector<glm::vec3> m_positions;  ///< Of the playback frame on screen; empty before the first.

    double m_drawMs = 0.0, m_switchMs = 0.0;
    std::deque<std::string> m_log;
};

}  // namespace viewer

#endif
