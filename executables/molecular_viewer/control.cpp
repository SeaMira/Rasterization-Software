#include "control.h"

#include <algorithm>
#include <charconv>
#include <climits>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>

namespace viewer
{

using render::ParamValue;

namespace
{

constexpr size_t kHistory = 100;

std::string sectionOf(const std::string& id)
{
    return id.substr(0, id.find('.'));
}

/** Where the viewer is and what it looks at, not how the scene is drawn: a scene file may leave it out. */
bool aboutTheWindow(const std::string& id)
{
    const std::string section = sectionOf(id);
    return section == "viewer" || section == "camera";
}

/** True for what JSON takes without quotes. */
bool plainJson(const std::string& text)
{
    double number = 0.0;
    const auto [end, problem] = std::from_chars(text.data(), text.data() + text.size(), number);
    return text == "true" || text == "false" || (problem == std::errc{} && end == text.data() + text.size() && std::isfinite(number));
}

}  // namespace

Control::Control(Session& session, Camera& camera, Navigator& navigator)
    : m_session(session), m_camera(camera), m_navigator(navigator)
{
    addOptions();
}

// ---------------------------------------------------------------- the options of the viewer

void Control::addOptions()
{
    Session& session = m_session;
    // Adds an option that lives in a variable of the viewer.
    auto variable = [this](const char* id, const char* group, const char* label, const char* help, auto& value) -> Option& {
        Option option;
        option.id = id;
        option.group = group;
        option.label = label;
        option.help = help;
        option.initial = value;
        option.get = [&value] { return ParamValue(value); };
        option.set = [&value](const ParamValue& v) { value = std::get<std::decay_t<decltype(value)>>(v); };
        m_own.push_back(std::move(option));
        return m_own.back();
    };
    // Adds an option of the scene configuration; its default is the one of the configuration.
    auto setting = [this, &session](const char* id, const char* group, const char* label, const char* help, auto member,
                                    Option::Effect effect) -> Option& {
        Option option;
        option.id = id;
        option.group = group;
        option.label = label;
        option.help = help;
        option.initial = SceneSettings{}.*member;
        option.get = [&session, member] { return ParamValue(session.nextSettings().*member); };
        option.set = [&session, member](const ParamValue& v) {
            using Type = std::decay_t<decltype(SceneSettings{}.*member)>;
            session.nextSettings().*member = std::get<Type>(v);
        };
        option.effect = effect;
        option.slow = effect == Option::Effect::Scene;
        option.remote = effect == Option::Effect::None;  // the others open scenes or reserve memory
        m_own.push_back(std::move(option));
        return m_own.back();
    };
    auto range = [](Option& option, double min, double max) -> Option& {
        option.min = min;
        option.max = max;
        return option;
    };
    auto choices = [](Option& option, std::vector<std::string> values, std::vector<std::string> labels) -> Option& {
        option.choices = std::move(values);
        option.choiceLabels = std::move(labels);
        return option;
    };

    Wanted& wanted = session.wanted;

    // --- Window
    {
        Option version;
        version.id = "viewer.version";
        version.group = "Visor";
        version.label = "Versión";
        version.help = "Algoritmo que dibuja la escena.";
        for (const Version& v : session.versions())
            if (v.unavailable.empty())
            {
                version.choices.push_back(v.id);
                version.choiceLabels.push_back(v.name);
            }
        version.initial = session.versions()[wanted.version].id;
        version.get = [&session, &wanted] { return ParamValue(session.versions()[wanted.version].id); };
        version.set = [&session, &wanted](const ParamValue& value) {
            for (size_t i = 0; i < session.versions().size(); ++i)
                if (session.versions()[i].id == std::get<std::string>(value)) wanted.version = i;
        };
        m_own.push_back(std::move(version));
    }
    variable("viewer.fit_panel", "Visor", "Imagen del tamaño del panel", "Si no, usa el ancho y el alto fijos.", wanted.fitPanel).remote = false;
    variable("viewer.vsync", "Visor", "Vsync", "Espera a la pantalla antes de cada cuadro.", wanted.vsync).remote = false;
    range(variable("render.screen_width", "Visor", "Ancho fijo", "Píxeles de la imagen cuando no sigue al panel.", wanted.fixedWidth), 16, 8192)
        .initial = SceneSettings{}.screenWidth;
    range(variable("render.screen_height", "Visor", "Alto fijo", "Píxeles de la imagen cuando no sigue al panel.", wanted.fixedHeight), 16, 8192)
        .initial = SceneSettings{}.screenHeight;

    // --- Look
    {
        Option style;
        style.id = "view.representation";
        style.group = "Aspecto";
        style.label = "Representación";
        style.help = "En la versión out-of-core prepara otra vez la escena en el disco.";
        choices(style, {"default", "ball_and_stick", "space_filling", "licorice"},
                {"Como en el archivo", "Bolas y varillas", "Esferas completas", "Varillas"});
        style.initial = std::string("default");
        style.get = [&wanted, names = style.choices] { return ParamValue(names[static_cast<size_t>(wanted.style.representation)]); };
        style.set = [&wanted](const ParamValue& v) { wanted.style.representation = scene::parseRepresentation(std::get<std::string>(v)); };
        m_own.push_back(std::move(style));

        Option color;
        color.id = "view.color_mode";
        color.group = "Aspecto";
        color.label = "Color";
        color.help = "Uniforme usa los colores propios de cada versión.";
        choices(color, {"uniform", "cpk"}, {"Uniforme", "Por elemento"});
        color.initial = std::string("uniform");
        color.get = [&wanted, names = color.choices] { return ParamValue(names[static_cast<size_t>(wanted.style.colorMode)]); };
        color.set = [&wanted](const ParamValue& v) { wanted.style.colorMode = scene::parseColorMode(std::get<std::string>(v)); };
        m_own.push_back(std::move(color));
    }
    const ViewSettings view;
    variable("view.spheres", "Aspecto", "Átomos", "", wanted.options.spheres).initial = true;
    variable("view.cylinders", "Aspecto", "Enlaces", "", wanted.options.cylinders).initial = true;
    variable("view.cylinder_caps", "Aspecto", "Tapas de los enlaces", "Cierra los extremos sueltos de los enlaces.",
             wanted.options.cylinderCaps).initial = view.cylinderCaps;
    variable("view.ambient_occlusion", "Aspecto", "Sombra entre átomos", "Oscurece los huecos para que se note la profundidad.",
             wanted.effects.ambientOcclusion).initial = view.ambientOcclusion;
    {
        const auto shaded = [&wanted] { return wanted.effects.ambientOcclusion; };
        Option& blur = variable("view.ambient_occlusion_blur", "Aspecto", "Suavizar la sombra", "", wanted.effects.ambientOcclusionBlur);
        blur.initial = view.ambientOcclusionBlur;
        blur.enabled = shaded;
        Option& radius = range(variable("view.ambient_occlusion_radius", "Aspecto", "Alcance de la sombra",
                                        "En las unidades de la escena.", wanted.effects.aoRadius), 0.1, 20.0);
        radius.initial = render::PostEffects::Params{}.aoRadius;
        radius.logarithmic = true;
        radius.enabled = shaded;
    }
    variable("view.outlines", "Aspecto", "Contornos", "También resalta el átomo o enlace elegido.", wanted.effects.outlines)
        .initial = view.outlines;
    range(variable("view.trajectory_fps", "Trayectoria", "Cuadros por segundo", "Velocidad de la reproducción.", session.playback.fps),
          1, 60).initial = view.trajectoryFps;

    // --- Camera
    {
        const auto place = [this](const char* id, const char* label, int axis) {
            Option option;
            option.id = id;
            option.group = "Cámara";
            option.label = label;
            option.advanced = true;
            option.initial = 0.0f;
            option.get = [this, axis] { return ParamValue(m_camera.getPosition()[axis]); };
            option.set = [this, axis](const ParamValue& v) {
                glm::vec3 position = m_camera.getPosition();
                position[axis] = std::get<float>(v);
                m_navigator.stop();
                m_camera.SetPosition(position);
            };
            m_own.push_back(std::move(option));
        };
        place("camera.x", "Posición X", 0);
        place("camera.y", "Posición Y", 1);
        place("camera.z", "Posición Z", 2);
        const auto angle = [this](const char* id, const char* label, float Camera::*member, double limit) {
            Option option;
            option.id = id;
            option.group = "Cámara";
            option.label = label;
            option.advanced = true;
            option.initial = 0.0f;
            option.min = -limit;
            option.max = limit;
            option.get = [this, member] { return ParamValue(m_camera.*member); };
            option.set = [this, member](const ParamValue& v) {
                m_navigator.stop();
                m_camera.*member = std::get<float>(v);
                m_camera.update();
            };
            m_own.push_back(std::move(option));
        };
        angle("camera.yaw", "Giro horizontal", &Camera::yaw, 1e6);  // it is never wrapped while turning
        angle("camera.pitch", "Giro vertical", &Camera::pitch, 90.0);
    }
    range(variable("camera.fov", "Cámara", "Ángulo de visión", "En grados, de abajo a arriba.", m_camera.fov), 10, 100);
    variable("camera.fly", "Cámara", "Volar", "Arrastrar gira la mirada en vez de girar alrededor de la escena.", m_navigator.flying);
    range(variable("camera.fly_speed", "Cámara", "Velocidad de vuelo", "Además depende de la distancia al último punto tocado.",
                   m_navigator.flySpeed), 0.1, 10).logarithmic = true;

    for (Option& option : m_own)
        if (option.id == "render.screen_width" || option.id == "render.screen_height" || option.id == "camera.fly_speed" ||
            (option.group == "Cámara" && option.advanced))
            option.remote = false;

    // --- What the versions read when they start
    {
        Option& culling = variable("render.with_occlusion_culling", "Versión", "Descartar lo oculto",
                                   "No dibuja lo que está tapado por otra cosa.", wanted.occlusion);
        culling.initial = SceneSettings{}.withOcclusionCulling;
        culling.versions = {"std", "fst", "snd", "seq"};
    }
    using Effect = Option::Effect;
    {
        Option& level = range(setting("render.downsample_level", "Versión", "Niveles del mapa de profundidad",
                                      "Cuántas veces se reduce a la mitad para descartar lo oculto.", &SceneSettings::downsampleLevel,
                                      Effect::Restart), 0, 10);
        level.versions = {"ooc", "seq"};
        level.advanced = true;
    }
    auto outOfCore = [&](const char* id, const char* label, const char* help, auto member, double min, double max) -> Option& {
        Option& option = range(setting(id, "Versión", label, help, member, Effect::Restart), min, max);
        option.versions = {"ooc"};
        option.advanced = option.slow = true;
        return option;
    };
    outOfCore("outofcore.atoms_per_block", "Átomos por bloque", "Prepara otra vez la escena en el disco.", &SceneSettings::oocAtomsPerBlock, 32, 4096);
    outOfCore("outofcore.max_block_pool_slots", "Bloques en la tarjeta", "Memoria reservada para bloques.", &SceneSettings::oocMaxBlockPoolSlots, 1, 4000000);
    outOfCore("outofcore.max_requests_per_frame", "Pedidos por cuadro", "Bloques que puede pedir al disco en cada cuadro.", &SceneSettings::oocMaxRequestsPerFrame, 1, 65536);
    outOfCore("outofcore.io_threads", "Lecturas a la vez", "Bloques que se leen del disco al mismo tiempo.", &SceneSettings::oocIoThreads, 1, 64);
    outOfCore("outofcore.preload", "Llenar la memoria al empezar", "Carga bloques antes del primer cuadro.", &SceneSettings::oocPreload, 0, 0);
    outOfCore("outofcore.max_octree_depth", "Profundidad del octree", "Solo con el reparto en octree.", &SceneSettings::oocMaxOctreeDepth, 1, 20);
    outOfCore("outofcore.blocks_per_leaf", "Bloques por hoja", "Solo con el reparto en octree.", &SceneSettings::oocBlocksPerLeaf, 1, 64);
    outOfCore("outofcore.atoms_per_part", "Átomos por parte", "Tamaño de las partes al preparar escenas enormes: unos 50 bytes de memoria por átomo.",
              &SceneSettings::oocAtomsPerPart, 1 << 20, 1 << 30);
    outOfCore("outofcore.data_dir", "Dónde guarda los bloques", "auto, un disco (S:) o una carpeta.", &SceneSettings::oocDataDir, 0, 0);
    // These change while the version runs: when it is the live one, its own options take their place.
    for (Option* option : {
             &setting("outofcore.occlusion_method", "Versión", "Descarte de lo oculto", "", &SceneSettings::oocOcclusionMethod, Effect::None)})
        choices(*option, {"none", "probabilistic", "probabilistic_overlap", "hiz", "hiz_probabilistic", "hiz_two_phase"}, {})
            .versions = {"ooc"};
    range(setting("outofcore.read_together", "Versión", "Bloques por lectura", "", &SceneSettings::oocReadTogether, Effect::None), 1, 32)
        .versions = {"ooc"};
    setting("outofcore.compact_blocks", "Versión", "Bloques comprimidos en el disco", "", &SceneSettings::oocCompactBlocks, Effect::None)
        .versions = {"ooc"};
    setting("outofcore.compact_pool", "Versión", "Bloques comprimidos en la tarjeta", "", &SceneSettings::oocCompactPool, Effect::None)
        .versions = {"ooc"};
    choices(setting("outofcore.proxies", "Versión", "Forma de los grupos lejanos", "", &SceneSettings::oocProxies, Effect::None),
            {"ellipsoids", "spheres"}, {}).versions = {"ooc"};
    range(setting("outofcore.ellipsoids_per_block", "Versión", "Elipsoides por bloque", "", &SceneSettings::oocEllipsoidsPerBlock, Effect::None), 1, 8)
        .versions = {"ooc"};
    range(setting("outofcore.lod_area", "Versión", "Tamaño de un grupo lejano", "", &SceneSettings::oocLodArea, Effect::None), 0, 0.05)
        .versions = {"ooc"};
    choices(setting("outofcore.hierarchy", "Versión", "Reparto en bloques", "", &SceneSettings::oocHierarchy, Effect::None),
            {"bvh", "octree"}, {}).versions = {"ooc"};
    range(setting("outofcore.visibility_threshold", "Versión", "Umbral de visibilidad", "", &SceneSettings::oocVisibilityThreshold,
                  Effect::None), 1e-10, 1.0).versions = {"ooc"};

    // --- Scene
    const char* scene = "Escena";
    choices(setting("scene.type", scene, "Tipo", "", &SceneSettings::sceneType, Effect::Scene),
            {"LOADED_SCENE", "GRID_SCENE", "PACKAGE_SCENE", "ASSEMBLY_SCENE"},
            {"Archivo", "Grilla de prueba", "Paquete de prueba", "Ensamble biológico"});
    setting("scene.file", scene, "Archivo", "Un nombre de assets/molecules o una ruta completa. Las escenas de prueba no lo usan.", &SceneSettings::sceneFile, Effect::Scene);
    setting("scene.frame_mode", scene, "Cuadros", "merge_all une todos los cuadros; first usa el primero; también un número.",
            &SceneSettings::frameMode, Effect::Scene);
    range(setting("scene.sphere_count", scene, "Átomos como máximo", "", &SceneSettings::sphereCount, Effect::Scene), 1, INT_MAX);
    range(setting("scene.cylinder_count", scene, "Enlaces como máximo", "", &SceneSettings::cylinderCount, Effect::Scene), 0, INT_MAX);
    range(setting("scene.copies_x", scene, "Copias en X", "Solo out-of-core dibuja más de 100 millones de átomos.", &SceneSettings::copiesX, Effect::Scene), 1, 4096);
    range(setting("scene.copies_y", scene, "Copias en Y", "", &SceneSettings::copiesY, Effect::Scene), 1, 4096);
    range(setting("scene.copies_z", scene, "Copias en Z", "", &SceneSettings::copiesZ, Effect::Scene), 1, 4096);
    range(setting("geometry.cylinder_radius", scene, "Radio de los enlaces", "", &SceneSettings::cylinderRadius, Effect::Scene), 0.01, 10);
    auto test = [&](const char* id, const char* label, const char* help, auto member, double min, double max) {
        range(setting(id, scene, label, help, member, Effect::Scene), min, max).advanced = true;
    };
    test("geometry.sphere_radius", "Radio de los átomos", "En las escenas de prueba.", &SceneSettings::sphereRadius, 0.01, 100);
    test("geometry.separation", "Separación", "En las escenas de prueba.", &SceneSettings::separation, 0.01, 1000);
    test("grid.width", "Ancho de la grilla", "", &SceneSettings::gridWidth, 1, 10000);
    test("grid.height", "Alto de la grilla", "", &SceneSettings::gridHeight, 1, 10000);
    test("grid.depth", "Fondo de la grilla", "", &SceneSettings::gridDepth, 1, 10000);
    test("benchmark.interleave_width", "Recorrido: pasos a lo ancho", "", &SceneSettings::interleaveWidth, 1, 1000);
    test("benchmark.interleave_height", "Recorrido: pasos a lo alto", "", &SceneSettings::interleaveHeight, 1, 1000);
    test("benchmark.interleave_angle", "Recorrido: ángulos", "", &SceneSettings::interleaveAngle, 1, 1000);
    test("benchmark.interleave_z", "Recorrido: pasos en Z", "", &SceneSettings::interleaveZ, 1, 1000);
    test("benchmark.interleave_y", "Recorrido: pasos en Y", "", &SceneSettings::interleaveY, 1, 1000);
    test("benchmark.radius_factor", "Recorrido: distancia", "", &SceneSettings::radiusFactor, 0.1, 100);
}

// ---------------------------------------------------------------- finding them

std::vector<Option> Control::options() const
{
    std::vector<Option> list;
    std::set<std::string> live;
    for (const render::Param& param : m_session.versionParams())
    {
        Option option;
        static_cast<render::Param&>(option) = param;
        option.group = "Versión";
        option.versions = {m_session.version().id};
        live.insert(option.id);
        list.push_back(std::move(option));
    }
    for (const Option& option : m_own)
        if (!live.count(option.id)) list.push_back(option);
    return list;
}

const Option* Control::find(const std::string& id)
{
    if (m_live.empty() || m_liveNumber != m_session.startNumber())
    {
        m_liveNumber = m_session.startNumber();
        m_live = options();
    }
    for (const Option& option : m_live)
        if (option.id == id) return &option;
    return nullptr;
}

bool Control::belongsToVersion(const std::string& id) const
{
    for (const Version& version : m_session.versions())
        if (version.section == sectionOf(id)) return true;
    return false;
}

// ---------------------------------------------------------------- the queue

void Control::push(std::vector<Command> group)
{
    std::lock_guard lock(m_mutex);
    m_queue.push_back(std::move(group));
}

bool Control::slowPending()
{
    std::lock_guard lock(m_mutex);
    for (const std::vector<Command>& group : m_queue)
        for (const Command& command : group)
        {
            if (command.action == Command::Action::LoadFile) return true;
            const Option* option = command.action == Command::Action::Set ? find(command.id) : nullptr;
            if (option && option->slow) return true;
        }
    return false;
}

void Control::problem(const std::string& text)
{
    m_session.log(text);
    m_session.error += (m_session.error.empty() ? "" : "\n") + text;
}

void Control::apply()
{
    std::vector<std::vector<Command>> groups;
    {
        std::lock_guard lock(m_mutex);
        groups.swap(m_queue);
    }
    m_poseGiven = false;
    m_live.clear();  // the limits of some options change with the image
    for (const std::vector<Command>& group : groups)
    {
        Changes changes;
        for (const Command& command : group)
        {
            try
            {
                switch (command.action)
                {
                    case Command::Action::Set: setNow(command.id, command.text, changes); break;
                    case Command::Action::LoadFile: loadFile(command.id, true); break;
                    case Command::Action::SaveFile:
                        saveFile(command.id);
                        m_session.log("Guardado en " + command.id);
                        break;
                    case Command::Action::FitAll: m_navigator.fitAll(m_session.bounds()); break;
                    case Command::Action::PreviousView: m_navigator.goBack(); break;
                    case Command::Action::Undo:
                        if (canUndo()) replay(m_history[--m_done], true);
                        break;
                    case Command::Action::Redo:
                        if (canRedo()) replay(m_history[m_done++], false);
                        break;
                }
            }
            catch (const std::exception& e)
            {
                problem(e.what());
            }
        }
        remember(std::move(changes));
    }
}

void Control::setNow(const std::string& id, const std::string& text, Changes& changes)
{
    const Option* option = find(id);
    if (!option)
    {
        // The options of a version that is not running are kept for when it starts.
        if (!belongsToVersion(id)) throw std::runtime_error("No existe la opción " + id);
        std::string& kept = m_session.keptValues[id];
        if (kept != text) changes.push_back({id, kept, text});
        if (text.empty()) m_session.keptValues.erase(id);
        else kept = text;
        return;
    }
    std::string wrong;
    const std::optional<ParamValue> value = render::parseValue(*option, text, wrong);
    if (!value) throw std::runtime_error(id + " no puede ser \"" + text + "\": " + wrong);
    const std::string before = render::toText(option->get()), after = render::toText(*value);
    const std::string section = sectionOf(id);
    if (id == "camera.x" || id == "camera.y" || id == "camera.z" || id == "camera.yaw" || id == "camera.pitch")
    {
        if (!m_poseGiven) m_navigator.remember();
        m_poseGiven = true;
    }
    if (before == after) return;  // nothing is rebuilt for a value that is already there
    option->set(*value);
    changes.push_back({id, before, after});
    if (section != "camera") ++m_changeNumber;

    // The value must also be there the next time this version starts.
    const auto own = std::find_if(m_own.begin(), m_own.end(), [&](const Option& o) { return o.id == id; });
    if (own == m_own.end()) m_session.keptValues[id] = after;
    else if (section == "outofcore") own->set(*value);

    if (option->effect == Option::Effect::Scene) m_session.reopenScene();
    if (option->effect == Option::Effect::Restart && option->usedBy(m_session.version().id)) m_session.restartVersion();
}

// ---------------------------------------------------------------- undo

void Control::remember(Changes&& changes)
{
    // Moving the camera is not a change of the scene.
    changes.erase(std::remove_if(changes.begin(), changes.end(),
                                 [](const Change& change) { return sectionOf(change.id) == "camera"; }),
                  changes.end());
    if (changes.empty()) return;
    m_history.resize(m_done);
    const auto now = std::chrono::steady_clock::now();
    // A slider that is being dragged is one change.
    const bool same = !m_history.empty() && changes.size() == 1 && m_history.back().size() == 1 &&
                      m_history.back()[0].id == changes[0].id && now - m_lastChange < std::chrono::milliseconds(700);
    m_lastChange = now;
    if (same)
    {
        m_history.back()[0].after = changes[0].after;
        return;
    }
    m_history.push_back(std::move(changes));
    if (m_history.size() > kHistory) m_history.erase(m_history.begin());
    m_done = m_history.size();
}

void Control::replay(const Changes& changes, bool backwards)
{
    m_lastChange = {};
    Changes ignored;
    if (backwards)
        for (auto change = changes.rbegin(); change != changes.rend(); ++change) setNow(change->id, change->before, ignored);
    else
        for (const Change& change : changes) setNow(change.id, change.after, ignored);
}

// ---------------------------------------------------------------- files

void Control::loadFile(const std::string& path, bool complete)
{
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("No se pudo abrir " + path);
    std::stringstream text;
    text << file.rdbuf();
    render::ParamTexts values;
    try
    {
        values = render::readSections(text.str());
    }
    catch (const std::exception& e)
    {
        throw std::runtime_error(path + ": " + e.what());
    }

    if (complete)
    {
        for (const Option& option : options())
            if (!aboutTheWindow(option.id)) values.emplace(option.id, render::toText(option.initial));
        for (const auto& [id, kept] : m_session.keptValues)
            if (!find(id)) values.emplace(id, "");
    }
    Changes changes;
    std::string wrong, unknown;
    for (const auto& [id, value] : values)
    {
        if (!find(id) && !belongsToVersion(id))
        {
            unknown += (unknown.empty() ? "" : ", ") + id;
            continue;
        }
        try
        {
            setNow(id, value, changes);
        }
        catch (const std::exception& e)
        {
            wrong += (wrong.empty() ? "" : "\n") + std::string(e.what());
        }
    }
    remember(std::move(changes));
    m_session.log("Leído " + path);
    if (!unknown.empty()) m_session.log("Opciones que este programa no usa: " + unknown);
    if (!wrong.empty()) problem(path + ":\n" + wrong);
}

void Control::saveFile(const std::string& path) const
{
    render::ParamTexts values = m_session.keptValues;
    std::set<std::string> texts;
    for (const Option& option : options())
    {
        std::string value = render::toText(option.get());
        if (std::holds_alternative<std::string>(option.initial))
        {
            texts.insert(option.id);
            // The separate programs read these files too, and take no escaped slashes.
            if (option.id == "scene.file" || option.id == "outofcore.data_dir") std::replace(value.begin(), value.end(), '\\', '/');
        }
        values[option.id] = value;
    }
    const std::filesystem::path folder = std::filesystem::path(path).parent_path();
    if (!folder.empty()) std::filesystem::create_directories(folder);
    std::ofstream file(path, std::ios::binary);
    file << render::writeSections(values, [&](const std::string& id) { return texts.count(id) > 0 || !plainJson(values.at(id)); });
    if (!file.flush()) throw std::runtime_error("No se pudo escribir " + path);
}

}  // namespace viewer
