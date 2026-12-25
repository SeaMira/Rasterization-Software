#include "session.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <limits>
#include <stdexcept>

#include "utils/math_defines.h"

namespace viewer
{

namespace
{

using Clock = std::chrono::steady_clock;

double msSince(Clock::time_point start)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

bool sameStyle(const scene::Style& a, const scene::Style& b)
{
    return a.colorMode == b.colorMode && a.representation == b.representation;
}

float meanRadius(const std::vector<glm::vec4>& spheres)
{
    double sum = 0.0;
    for (const glm::vec4& sphere : spheres) sum += sphere.w;
    return spheres.empty() ? 1.0f : static_cast<float>(sum / static_cast<double>(spheres.size()));
}

Bounds boundsOf(const scene::SceneData& scene)
{
    glm::vec3 low(std::numeric_limits<float>::max()), high(-std::numeric_limits<float>::max());
    auto add = [&](const glm::vec3& center, float radius) {
        low = glm::min(low, center - radius);
        high = glm::max(high, center + radius);
    };
    if (scene.placements.empty())
    {
        for (const glm::vec4& sphere : scene.spheres) add(glm::vec3(sphere), sphere.w);
    }
    else
    {
        // Each copy is turned around its center, so a sphere around it is enough.
        std::vector<float> radius;
        for (const scene::Molecule& molecule : scene.molecules)
        {
            float r = 0.0f;
            for (uint32_t i = 0; i < molecule.count; ++i)
            {
                const glm::vec4& sphere = scene.spheres[molecule.first + i];
                r = std::max(r, glm::distance(glm::vec3(sphere), molecule.center) + sphere.w);
            }
            radius.push_back(r);
        }
        for (const scene::Placement& placement : scene.placements)
            add(placement.position, radius[placement.molecule]);
    }
    if (low.x > high.x) return {};
    return {0.5f * (low + high), std::max(0.5f * glm::distance(low, high), 1e-3f)};
}

template <class... Args>
std::string format(const char* pattern, Args... args)
{
    char text[256];
    std::snprintf(text, sizeof text, pattern, args...);
    return text;
}

}  // namespace

Session::Session(std::vector<Version> versions, const SceneSettings& settings) : m_versions(std::move(versions))
{
    wanted.style = scene::styleFrom(settings.view);
    wanted.width = wanted.fixedWidth = settings.screenWidth;
    wanted.height = wanted.fixedHeight = settings.screenHeight;
    wanted.options.cylinderCaps = settings.view.cylinderCaps;
    wanted.effects.ambientOcclusion = settings.view.ambientOcclusion;
    wanted.effects.ambientOcclusionBlur = settings.view.ambientOcclusionBlur;
    wanted.effects.outlines = settings.view.outlines;
    wanted.occlusion = settings.withOcclusionCulling;
    playback.fps = settings.view.trajectoryFps;
    m_nextSettings = settings;
    adoptScene(scene::loadScene(settings), settings);
}

Session::~Session()
{
    dropRenderer();
    m_effects.reset();
    glDeleteFramebuffers(1, &m_outputFramebuffer);
    glDeleteTextures(1, &m_outputTexture);
}

void Session::log(const std::string& text)
{
    std::cout << "[viewer] " << text << std::endl;
    m_log.push_back(text);
    if (m_log.size() > 500) m_log.pop_front();
}

void Session::fail(const std::string& what)
{
    if (error.size() > 2000) error.clear();
    error += (error.empty() ? "" : "\n") + what;
    log(what);
}

void Session::dropRenderer()
{
    m_renderer.reset();
    ++m_startNumber;
}

std::vector<render::Param> Session::versionParams() const
{
    std::vector<render::Param> params;
    if (m_renderer) params = m_renderer->params();
    for (render::Param& param : params) param.id = version().section + "." + param.id;
    return params;
}

void Session::giveKeptValues()
{
    const std::string section = version().section + ".";
    render::ParamTexts mine;
    for (const auto& [id, text] : keptValues)
        if (id.rfind(section, 0) == 0) mine[id] = text;
    for (const render::Param& param : versionParams())
    {
        const auto kept = mine.find(param.id);
        if (kept == mine.end()) continue;
        std::string wrong;
        const std::optional<render::ParamValue> value = render::parseValue(param, kept->second, wrong);
        if (!value)
        {
            fail(param.id + " no puede ser \"" + kept->second + "\": " + wrong);
            keptValues.erase(param.id);
        }
        else if (*value != param.get()) param.set(*value);
        mine.erase(kept);
    }
    for (const auto& [id, text] : mine) log(version().name + " no tiene la opción " + id);
}

std::string Session::slowChange() const
{
    if (m_reopen) return "Abriendo la escena…";
    const Version& next = m_versions[wanted.version];
    const bool newVersion = !m_renderer || wanted.version != m_version || m_restart;
    const bool newStyle = !sameStyle(wanted.style, m_style);
    if (m_gaveUp && !newVersion) return {};
    if (next.placements && (newVersion || newStyle))
        return "Preparando los bloques en el disco. La primera vez puede tardar varios minutos.";
    if (newVersion) return "Cambiando a " + next.name + "…";
    if (newStyle && m_scene.spheres.size() > 1000000) return "Aplicando el aspecto…";
    return {};
}

void Session::adoptScene(scene::SceneData&& scene, const SceneSettings& settings)
{
    if (scene.spheres.empty()) throw std::runtime_error("la escena no tiene átomos");
    dropRenderer();  // it may point to the scene that goes away
    m_scene = std::move(scene);
    m_settings = settings;
    m_bounds = boundsOf(m_scene);
    m_atoms = scene::atomCount(m_scene);
    ++m_sceneNumber;
    m_gaveUp = false;
    selected = render::NO_ENTITY;
    m_positions.clear();
    m_nextFrame.reset();
    openPlayback();
    log("Escena: " + settings.sceneType + (settings.sceneType == "LOADED_SCENE" ? " " + settings.sceneFile : "") + ", " +
        std::to_string(m_atoms) + " átomos, " + std::to_string(m_scene.cylinders.size()) + " enlaces");
}

void Session::openNextScene()
{
    const SceneSettings settings = m_nextSettings;
    m_reopen = false;
    try
    {
        adoptScene(scene::loadScene(settings), settings);
    }
    catch (const std::exception& e)
    {
        m_nextSettings = m_settings;
        fail("No se pudo abrir la escena: " + std::string(e.what()));
    }
}

void Session::prepareScene(const Version& version, const scene::Style& style)
{
    const bool placed = !m_scene.placements.empty();
    scene::SceneData next;
    if (placed && !version.placements)
    {
        scene::SceneData expanded = m_scene;
        scene::expandPlacements(expanded);  // throws if there are too many atoms
        next = scene::applyStyle(expanded, style);
    }
    else
    {
        next = scene::applyStyle(m_scene, style);
    }
    // The atoms stay where the playback left them.
    if (playback.reader && next.spheres.size() == m_positions.size())
        for (size_t i = 0; i < next.spheres.size(); ++i)
            next.spheres[i] = glm::vec4(m_positions[i], next.spheres[i].w);
    m_styled = std::move(next);
    m_style = style;
    m_styledPlaced = placed && version.placements;
    m_styledNumber = m_sceneNumber;
    wanted.effects.edgeDepth = 0.25f * meanRadius(m_styled.spheres);
}

void Session::startRenderer(size_t index)
{
    const Version& next = m_versions[index];
    if (!next.create || !next.unavailable.empty()) throw std::runtime_error(next.unavailable);
    const auto start = Clock::now();

    // The old one goes first: two versions never hold memory of the card at once.
    dropRenderer();
    glFinish();
    const bool placed = !m_scene.placements.empty() && next.placements;
    if (m_styledNumber != m_sceneNumber || placed != m_styledPlaced || !sameStyle(m_style, wanted.style))
        prepareScene(next, wanted.style);

    SceneSettings settings = m_nextSettings;
    settings.withOcclusionCulling = wanted.occlusion;
    std::unique_ptr<render::Renderer> renderer = next.create(settings);
    renderer->resize(wanted.width, wanted.height);
    renderer->setScene(m_styled);
    resizeOutput(wanted.width, wanted.height);
    m_renderer = std::move(renderer);
    m_version = index;
    ++m_startNumber;
    m_occlusion = wanted.occlusion;
    m_settings = m_nextSettings;
    giveKeptValues();
    m_gaveUp = false;
    m_switchMs = msSince(start);
    log("Versión: " + next.name + format(", lista en %.0f ms", m_switchMs));
}

void Session::changeVersion()
{
    const size_t previous = m_version;
    const bool hadPrevious = m_renderer != nullptr;
    const bool previousOcclusion = m_occlusion;
    const scene::Style previousStyle = m_style;
    const size_t failed = wanted.version;
    try
    {
        startRenderer(wanted.version);
        return;
    }
    catch (const std::exception& e)
    {
        dropRenderer();
        fail("No se pudo usar " + m_versions[failed].name + ": " + e.what());
        takeCudaError();
        while (glGetError() != GL_NO_ERROR) {}
    }
    if (hadPrevious)
    {
        wanted.version = previous;
        wanted.occlusion = previousOcclusion;
        wanted.style = previousStyle;
        m_nextSettings = m_settings;
        try
        {
            startRenderer(previous);
            return;
        }
        catch (const std::exception& e)
        {
            dropRenderer();
            fail("Tampoco se pudo volver a " + m_versions[previous].name + ": " + e.what());
        }
    }
    m_gaveUp = true;
    m_gaveUpVersion = wanted.version;
}

void Session::apply()
{
    if (!wanted.fitPanel)
    {
        wanted.width = wanted.fixedWidth;
        wanted.height = wanted.fixedHeight;
    }
    if (wanted.guestWidth > 0 && wanted.guestHeight > 0)
    {
        wanted.width = wanted.guestWidth;
        wanted.height = wanted.guestHeight;
    }
    wanted.width = std::clamp(wanted.width, 16, 8192);
    wanted.height = std::clamp(wanted.height, 16, 8192);
    if (m_reopen) openNextScene();
    const bool restart = m_restart;
    m_restart = false;
    if (m_gaveUp && wanted.version == m_gaveUpVersion && !restart) return;

    const bool newOcclusion =
        version().occlusion == render::OcclusionControl::Flag && wanted.occlusion != m_occlusion;
    if (!m_renderer || wanted.version != m_version || newOcclusion || restart) changeVersion();
    if (!m_renderer) return;

    try
    {
        if (!sameStyle(wanted.style, m_style))
        {
            prepareScene(version(), wanted.style);
            m_renderer->setScene(m_styled);
        }
        if (wanted.width != m_width || wanted.height != m_height)
        {
            m_renderer->resize(wanted.width, wanted.height);
            resizeOutput(wanted.width, wanted.height);
        }
        if (m_nextFrame)
        {
            applyPlaybackFrame(*m_nextFrame);
            m_nextFrame.reset();
        }
    }
    catch (const std::exception& e)
    {
        fail(version().name + " falló al aplicar el cambio: " + e.what());
        dropRenderer();
        m_gaveUp = true;
        m_gaveUpVersion = wanted.version;
    }
}

void Session::resizeOutput(int width, int height)
{
    if (m_outputTexture && width == m_width && height == m_height) return;
    if (!m_outputFramebuffer) glCreateFramebuffers(1, &m_outputFramebuffer);
    glDeleteTextures(1, &m_outputTexture);
    glCreateTextures(GL_TEXTURE_2D, 1, &m_outputTexture);
    glTextureStorage2D(m_outputTexture, 1, GL_RGB8, width, height);
    glTextureParameteri(m_outputTexture, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTextureParameteri(m_outputTexture, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTextureParameteri(m_outputTexture, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTextureParameteri(m_outputTexture, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glNamedFramebufferTexture(m_outputFramebuffer, GL_COLOR_ATTACHMENT0, m_outputTexture, 0);
    m_width = width;
    m_height = height;
}

void Session::render(Camera& camera)
{
    if (!m_renderer) return;
    camera.SetScrSize(m_width, m_height);

    // Every version finds the same OpenGL state, whatever ran before it.
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glUseProgram(0);
    glBindVertexArray(0);
    glDisable(GL_BLEND);
    glDisable(GL_SCISSOR_TEST);
    glDisable(GL_CULL_FACE);
    glDisable(GL_STENCIL_TEST);
    glEnable(GL_DEPTH_TEST);
    glDepthMask(GL_TRUE);
    glDepthFunc(GL_LESS);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
    glPixelStorei(GL_PACK_ALIGNMENT, 4);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
    glViewport(0, 0, m_width, m_height);

    render::PostEffects::Params& effects = wanted.effects;
    const bool effectsOn = effects.ambientOcclusion || effects.outlines;
    const bool asked = std::any_of(m_questions.begin(), m_questions.end(), [](const Question& q) { return q.asked.has_value(); });
    wanted.options.auxiliaryTargets = effectsOn || asked;

    auto waitForGpu = [&] {
        if (!measureGpu) return;
        if (version().cuda) waitForCuda();
        glFinish();
    };
    waitForGpu();
    const auto start = Clock::now();
    try
    {
        m_renderer->render(camera, wanted.options);  // it also rebuilds what its options changed
    }
    catch (const std::exception& e)
    {
        fail(version().name + " falló al dibujar: " + e.what());
        dropRenderer();
        m_gaveUp = true;
        m_gaveUpVersion = wanted.version;
        return;
    }
    const render::RenderTargets targets = m_renderer->targets();
    GLuint source = targets.framebuffer;
    if (effectsOn)
    {
        if (!m_effects) m_effects = std::make_unique<render::PostEffects>();
        if (m_effectsSize != glm::ivec2(m_width, m_height))
        {
            m_effects->resize(m_width, m_height);
            m_effectsSize = {m_width, m_height};
        }
        effects.selectedEntity = selected;
        effects.fovYDegrees = camera.getFov();
        effects.aspect = static_cast<float>(m_width) / static_cast<float>(m_height);
        effects.farPlane = camera.getFar();
        if (const GLuint processed = m_effects->apply(targets, effects)) source = processed;
    }
    waitForGpu();
    m_drawMs = msSince(start);

    // A copy of our own: it outlives a change of version, and has no alpha for ImGui to blend.
    glMemoryBarrier(GL_ALL_BARRIER_BITS);
    glDisable(GL_SCISSOR_TEST);
    glBlitNamedFramebuffer(source, m_outputFramebuffer, 0, 0, m_width, m_height, 0, 0, m_width, m_height,
                           GL_COLOR_BUFFER_BIT, GL_NEAREST);
    for (Question& question : m_questions)
    {
        if (!question.asked) continue;
        question.answer = readPick(question.asked->pixel, question.asked->reach, camera, targets);
        question.asked.reset();
    }
}

Pick Session::readPick(glm::ivec2 pixel, int reach, Camera& camera, const render::RenderTargets& targets)
{
    Pick pick;
    pick.pixel = pixel;
    const bool inside = pixel.x >= 0 && pixel.y >= 0 && pixel.x < m_width && pixel.y < m_height;
    if (!inside || !targets.entityId || !targets.viewDepth) return pick;

    const glm::ivec2 low = glm::max(pixel - reach, glm::ivec2(0));
    const glm::ivec2 size = glm::min(pixel + reach, glm::ivec2(m_width, m_height) - 1) - low + 1;
    std::vector<GLuint> entities(static_cast<size_t>(size.x) * size.y);
    glGetTextureSubImage(targets.entityId, 0, low.x, low.y, 0, size.x, size.y, 1, GL_RED_INTEGER, GL_UNSIGNED_INT,
                         static_cast<GLsizei>(entities.size() * sizeof(GLuint)), entities.data());
    int nearest = std::numeric_limits<int>::max();
    for (size_t i = 0; i < entities.size(); ++i)
    {
        if (entities[i] == render::NO_ENTITY) continue;
        const glm::ivec2 here = low + glm::ivec2(static_cast<int>(i) % size.x, static_cast<int>(i) / size.x);
        const glm::ivec2 away = here - pixel;
        const int distance = away.x * away.x + away.y * away.y;
        if (distance >= nearest) continue;
        nearest = distance;
        pick.pixel = here;
        pick.entity = entities[i];
    }
    if (pick.entity == render::NO_ENTITY) return pick;

    float depth = 0.0f;
    glGetTextureSubImage(targets.viewDepth, 0, pick.pixel.x, pick.pixel.y, 0, 1, 1, 1, GL_RED, GL_FLOAT, sizeof depth, &depth);
    const float top = std::tan(glm::radians(camera.getFov()) * 0.5f);
    const float x = (2.0f * (pick.pixel.x + 0.5f) / m_width - 1.0f) * top * m_width / m_height;
    const float y = (2.0f * (pick.pixel.y + 0.5f) / m_height - 1.0f) * top;
    pick.position = camera.getPosition() + depth * (camera.getFront() + x * camera.getRight() + y * camera.getUp());
    pick.hit = true;
    return pick;
}

std::optional<SelectionInfo> Session::selection() const
{
    if (selected == render::NO_ENTITY) return {};
    auto element = [&](uint32_t atom) {
        const size_t z = atom < m_styled.atomicNumbers.size() ? m_styled.atomicNumbers[atom] : 0;
        return std::string(SymbolName[z < std::size(SymbolName) ? z : 0]);
    };
    SelectionInfo info;
    const uint32_t atomTotal = static_cast<uint32_t>(m_styled.spheres.size());
    uint32_t atom = selected;
    const bool placed = scene::placedAtom(m_styled, selected, atom, info.center);
    if (!placed && !m_styled.placements.empty()) return {};
    if (placed || selected < atomTotal)
    {
        if (!placed) info.center = glm::vec3(m_styled.spheres[atom]);
        info.radius = m_styled.spheres[atom].w;
        info.lines = {"Átomo " + std::to_string(selected) + ", " + element(atom),
                      format("Posición: %.2f, %.2f, %.2f", info.center.x, info.center.y, info.center.z),
                      format("Radio: %.2f", info.radius)};
        return info;
    }
    const size_t index = selected - atomTotal;
    if (index >= m_styled.cylinders.size()) return {};
    const uint32_t a = m_styled.cylinders[index].sphereIndexA, b = m_styled.cylinders[index].sphereIndexB;
    if (a >= atomTotal || b >= atomTotal) return {};
    const glm::vec3 endA(m_styled.spheres[a]), endB(m_styled.spheres[b]);
    info.center = 0.5f * (endA + endB);
    info.radius = 0.5f * glm::distance(endA, endB);
    info.lines = {"Enlace " + std::to_string(index),
                  "Une los átomos " + std::to_string(a) + " (" + element(a) + ") y " + std::to_string(b) + " (" +
                      element(b) + ")",
                  format("Largo: %.2f", 2.0f * info.radius)};
    return info;
}

int Session::takeApiErrors()
{
    int errors = 0;
    for (GLenum code; errors < 50 && (code = glGetError()) != GL_NO_ERROR; ++errors)
        log(format("Error de OpenGL 0x%x en ", code) + version().name);
    if (const std::string text = takeCudaError(); !text.empty())
    {
        log("Error de CUDA en " + version().name + ": " + text);
        ++errors;
    }
    return errors;
}

void Session::openPlayback()
{
    playback.reader.reset();
    playback.playing = false;
    playback.frame = 0;
    playback.unavailable.clear();
    if (m_settings.sceneType != "LOADED_SCENE" || !m_scene.placements.empty())
    {
        playback.unavailable = "Solo para archivos de una molécula.";
        return;
    }
    try
    {
        const int mode = parseFrameMode(m_settings.frameMode);
        if (mode == kMergeAllFrames)
        {
            playback.unavailable = "El archivo se cargó con todos sus cuadros juntos.";
            return;
        }
        auto reader = std::make_unique<TrajectoryReader>(m_settings.getScenePath());
        if (reader->frameCount() < 2) playback.unavailable = "El archivo tiene un solo cuadro.";
        else if (!reader->matches(static_cast<size_t>(mode), m_scene.spheres))
            playback.unavailable = "Los átomos de la escena no coinciden con los del archivo.";
        else
        {
            playback.frame = mode;
            playback.reader = std::move(reader);
        }
    }
    catch (const std::exception& e)
    {
        playback.unavailable = e.what();
    }
}

void Session::advancePlayback(float seconds)
{
    if (!playback.reader || !playback.playing) return;
    m_playbackTime += seconds * playback.fps;
    const int steps = static_cast<int>(m_playbackTime);
    if (steps <= 0) return;
    m_playbackTime -= static_cast<float>(steps);
    m_nextFrame = static_cast<int>((playback.frame + steps) % playback.reader->frameCount());
}

void Session::applyPlaybackFrame(int frame)
{
    if (!playback.reader) return;
    if (!playback.reader->readPositions(static_cast<size_t>(frame), m_positions) ||
        m_positions.size() != m_styled.spheres.size())
    {
        m_positions.clear();
        playback.reader.reset();
        playback.playing = false;
        playback.unavailable = "El cuadro " + std::to_string(frame) + " tiene otra cantidad de átomos.";
        return;
    }
    for (size_t i = 0; i < m_positions.size(); ++i)
        m_styled.spheres[i] = glm::vec4(m_positions[i], m_styled.spheres[i].w);
    playback.frame = frame;
    if (!m_renderer->updateSpheres(m_styled.spheres))
    {
        playback.playing = false;
        m_renderer->setScene(m_styled);  // slower, but it shows the frame that was asked for
        log(version().name + " no puede reproducir: solo muestra el cuadro elegido.");
    }
}

}  // namespace viewer
