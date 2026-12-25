#include "phone.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <utility>

namespace viewer
{

namespace
{

/** Of the images while something moves. It starts in the middle and follows the network. */
struct Level { float scale, quality; size_t window; };
constexpr Level kLevels[] = {{0.25f, 0.45f, 48 * 1024},  {0.35f, 0.50f, 64 * 1024},  {0.50f, 0.55f, 128 * 1024},
                             {0.50f, 0.72f, 192 * 1024}, {0.70f, 0.75f, 256 * 1024}, {1.00f, 0.78f, 384 * 1024}};
constexpr int kTopLevel = static_cast<int>(std::size(kLevels)) - 1;

constexpr float kStillAfter = 0.15f;    // seconds
constexpr double kBetweenImages = 0.9 / 60.0;  // more would take quality away from each one
constexpr double kKeepSizeFor = 15.0;   // a cut of the Wi-Fi must not change the size twice
constexpr double kMaxPixels = 2.6e6;    // of the image of the phone
constexpr float kFinger = 0.012f;       // what a finger may miss, in heights of the image
constexpr double kCallTime = 10.0;      // seconds to connect the video
constexpr int kCallTries = 4;
constexpr double kBetweenKeys = 0.3;    // complete images of the video are large

double now()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

/** The clock of the images. It turns around every 13 hours, and the page knows it. */
uint32_t imageTime()
{
    return static_cast<uint32_t>(static_cast<uint64_t>(now() * 90000.0));
}

std::string number(double value)
{
    char text[32];
    std::snprintf(text, sizeof text, "%.9g", value);
    return text;
}

std::string truth(bool value)
{
    return value ? "true" : "false";
}

std::string listOf(const std::vector<std::string>& texts)
{
    std::string out = "[";
    for (const std::string& text : texts) out += (out.size() > 1 ? "," : "") + jsonText(text);
    return out + "]";
}

const std::string& textOf(const Message& message, const char* key)
{
    const auto at = message.find(key);
    if (at == message.end()) throw std::runtime_error(std::string("falta ") + key);
    return at->second;
}

/** What the phone may see and change of the options. */
bool offered(const Option& option, const std::string& version)
{
    const bool freeText = std::holds_alternative<std::string>(option.initial) && option.choices.empty();
    return option.remote && !freeText && option.usedBy(version);
}

std::string described(const Option& option)
{
    const char* kinds[] = {"bool", "int", "float", "choice"};
    std::string json = "{\"id\":" + jsonText(option.id) + ",\"group\":" + jsonText(option.group) + ",\"label\":" + jsonText(option.label) +
                       ",\"help\":" + jsonText(option.help) + ",\"kind\":\"" + kinds[option.initial.index()] + "\"";
    if (option.min != option.max) json += ",\"min\":" + number(option.min) + ",\"max\":" + number(option.max);
    if (option.logarithmic) json += ",\"log\":true";
    if (option.slow) json += ",\"slow\":true";
    if (option.advanced) json += ",\"advanced\":true";
    if (!option.choices.empty())
        json += ",\"choices\":" + listOf(option.choices) + ",\"labels\":" + listOf(option.choiceLabels.empty() ? option.choices : option.choiceLabels);
    return json + "}";
}

}  // namespace

Phone::Phone(Session& session, Control& control, Camera& camera, Navigator& navigator, Scenes scenes)
    : m_session(session), m_control(control), m_camera(camera), m_navigator(navigator), m_scenes(std::move(scenes))
{
}

Phone::~Phone()
{
    turnOff();
    if (m_work.valid()) m_work.wait();
    readWork();  // it may have ended being published
    if (m_state == State::On) turnOff();
    if (m_work.valid()) m_work.wait();
}

// ---------------------------------------------------------------- on and off

void Phone::turnOn()
{
    if (m_state != State::Off) return;
    m_problem.clear();
    m_state = State::Starting;
    m_work = std::async(std::launch::async, [chosen = settings] {
        return chosen.onlyHere ? tailscale::Place{"", "127.0.0.1"} : tailscale::publish(chosen.port, chosen.publicPort);
    });
}

void Phone::turnOff()
{
    if (m_state != State::On) return;
    m_images.reset();  // first: its thread uses the server
    endVideo("");
    m_server.stop();
    m_connected = m_watched = m_inControl = false;
    m_session.wanted.guestWidth = m_session.wanted.guestHeight = 0;
    m_session.log("Teléfono: desactivado");
    m_state = State::Stopping;
    m_work = std::async(std::launch::async, [published = std::exchange(m_published, false), chosen = settings] {
        if (published) tailscale::withdraw(chosen.port, chosen.publicPort);
        return tailscale::Place{};
    });
}

void Phone::readWork()
{
    if (!m_work.valid() || m_work.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
    const bool starting = m_state == State::Starting;
    m_state = State::Off;
    try
    {
        const tailscale::Place place = m_work.get();
        if (!starting) return;
        m_published = !place.page.empty();
        m_address = place.address;
        m_server.start({settings.port, place.page, settings.keySeconds});
        m_images = std::make_unique<PhoneImages>([this](PhoneImages::Result result) { sendImage(std::move(result)); });
        m_connection = 0;
        m_state = State::On;
        m_session.log("Teléfono: activado");
    }
    catch (const std::exception& e)
    {
        if (!starting) return m_session.log(e.what());
        m_problem = e.what();
        m_session.log("Teléfono: " + m_problem);
        if (std::exchange(m_published, false))
        {
            m_state = State::Stopping;
            m_work = std::async(std::launch::async, [chosen = settings] {
                tailscale::withdraw(chosen.port, chosen.publicPort);
                return tailscale::Place{};
            });
        }
    }
}

// ---------------------------------------------------------------- what the phone asks

void Phone::update()
{
    readWork();
    if (m_state != State::On) return;
    const PhoneServer::Status status = m_server.status();
    if (status.connected && status.connection != m_connection)
    {
        m_connection = status.connection;
        welcome();
        m_session.log("Teléfono conectado: " + status.device);
    }
    if (m_connected && !status.connected)
    {
        m_session.log("Teléfono desconectado");
        m_videoWanted = false;
        endVideo("");
    }
    m_connected = status.connected;
    m_watched = m_connected && m_visible;
    if (!m_connected && status.secondsAway > kKeepSizeFor) m_inControl = false;

    updateVideo();
    std::vector<Message> messages = m_server.take();
    if (m_call)
        for (Message& message : m_call->take()) messages.push_back(std::move(message));
    for (const Message& message : messages)
    {
        const auto id = message.find("id");
        const std::string name = id == message.end() ? "" : id->second;
        try
        {
            handle(message);
        }
        catch (const std::exception& e)
        {
            m_server.send("{\"type\":\"err\",\"id\":" + jsonText(name) + ",\"text\":" + jsonText(e.what()) + "}");
        }
    }
    moveCamera();
    const bool sized = m_inControl && m_size.x > 0;
    m_session.wanted.guestWidth = sized ? m_size.x : 0;
    m_session.wanted.guestHeight = sized ? m_size.y : 0;
}

/** Forgets what the last phone knew: the new one knows nothing. */
void Phone::welcome()
{
    m_visible = m_inControl = true;
    m_gesture = {};
    m_asked = Asked::Nothing;
    m_shownSequence = 0;
    m_sentOptions.clear();
    m_sentStatus.clear();
    m_sentOff.clear();
    m_sentValues.clear();
    m_lastState = 0.0;
    m_sharpAsked = false;
    m_videoWanted = false;
    m_videoTries = 0;
    endVideo("");
    const std::vector<std::string> names = m_scenes.names();
    m_sceneCount = names.size();
    m_server.send("{\"type\":\"scenes\",\"names\":" + listOf(names) + "}");
}

void Phone::handle(const Message& message)
{
    const std::string& type = textOf(message, "type");
    if (type == "viewport")
    {
        double width = numberOf(message, "width", 1, 20000), height = numberOf(message, "height", 1, 20000);
        const double shrink = std::min(1.0, std::sqrt(kMaxPixels / (width * height)));
        m_size = {std::clamp(static_cast<int>(width * shrink), 160, 4096), std::clamp(static_cast<int>(height * shrink), 160, 4096)};
    }
    else if (type == "visible") m_visible = textOf(message, "value") == "true";
    else if (type == "control") m_inControl = true;
    else if (type == "gesture") gesture(message);
    else if (type == "watch") watched(message);
    else if (type == "video")
    {
        m_videoWanted = settings.video && PhoneCall::possible() && textOf(message, "value") == "true";
        if (!m_videoWanted) endVideo("");
        else if (!m_call) startVideo();
    }
    else if (type == "answer")
    {
        if (m_call) m_call->answer(textOf(message, "sdp"));
    }
    else if (type == "tap")
    {
        if (!m_inControl) return;
        m_asked = textOf(message, "twice") == "true" ? Asked::DoubleTap : Asked::Tap;
        askFor({static_cast<float>(numberOf(message, "x", 0, 1)), static_cast<float>(numberOf(message, "y", 0, 1))});
    }
    else if (type == "set") setOption(message);
    else if (type == "command") command(textOf(message, "id"));
    else if (type == "open")
    {
        const double index = numberOf(message, "scene", 0, static_cast<double>(m_sceneCount) - 1.0);
        m_scenes.open(static_cast<size_t>(index));
    }
    else throw std::runtime_error("orden desconocida");
}

void Phone::gesture(const Message& message)
{
    if (!m_inControl) return;
    const double number = numberOf(message, "n", 0, 1e9);
    const bool turning = textOf(message, "kind") == "turn";
    const glm::vec2 start(numberOf(message, "x", 0, 1), numberOf(message, "y", 0, 1));
    const glm::vec2 moved(numberOf(message, "dx", -100, 100), numberOf(message, "dy", -100, 100));
    const double scale = numberOf(message, "scale", 1e-3, 1e3);
    const auto sequence = static_cast<uint32_t>(numberOf(message, "sequence", 0, 4e9));
    // They come by two ways, and one of them does not keep the order.
    if (number < m_gesture.number || (number == m_gesture.number && sequence <= m_gesture.sequence)) return;
    if (number != m_gesture.number)
    {
        moveCamera();  // the end of the one before
        m_gesture = {};
        m_gesture.number = number;
        m_gesture.turning = turning;
        m_gesture.start = start;
        m_asked = Asked::Gesture;
        askFor(start);
    }
    m_gesture.wanted = moved;
    m_gesture.wantedScale = scale;
    m_gesture.sequence = sequence;
}

/** Brings the camera to where the last gesture says. */
void Phone::moveCamera()
{
    Gesture& g = m_gesture;
    if (!g.ready) return;
    const glm::vec2 step = g.wanted - g.done;
    if (step != glm::vec2(0.0f))
    {
        // The same finger turns the same in a tall image and in a wide one.
        const float height = static_cast<float>(m_session.height());
        const float turn = 3.2f * height / static_cast<float>(std::max(std::min(m_session.width(), m_session.height()), 1));
        if (!g.turning) m_navigator.pan(step.x, -step.y);
        else if (m_navigator.flying) m_navigator.look(step.x * turn * 0.4f, -step.y * turn * 0.4f);
        else m_navigator.orbit(step.x * turn, -step.y * turn);
    }
    if (!g.turning && g.wantedScale != g.doneScale) m_navigator.approach(static_cast<float>(g.wantedScale / g.doneScale), m_navigator.pivot());
    g.done = g.wanted;
    g.doneScale = g.wantedScale;
    m_shownSequence = g.sequence;
}

void Phone::setOption(const Message& message)
{
    const std::string& id = textOf(message, "id");
    const Option* option = m_control.find(id);
    if (!option || !offered(*option, m_session.version().id)) throw std::runtime_error("Esa opción no se cambia desde el teléfono.");
    std::string wrong;
    const std::string& text = textOf(message, "value");
    if (!render::parseValue(*option, text, wrong)) throw std::runtime_error(option->label + ": " + wrong);
    m_control.set(id, text);
    m_server.send("{\"type\":\"ok\",\"id\":" + jsonText(id) + "}");
}

void Phone::command(const std::string& name)
{
    using Action = Command::Action;
    if (name == "fit") m_control.push({Action::FitAll});
    else if (name == "back") m_control.push({Action::PreviousView});
    else if (name == "undo") m_control.push({Action::Undo});
    else if (name == "redo") m_control.push({Action::Redo});
    else if (name == "play") m_session.playback.playing = m_session.playback.reader && !m_session.playback.playing;
    else if (name == "deselect") m_session.selected = render::NO_ENTITY;
    else if (name == "dismiss") m_session.error.clear();
    else throw std::runtime_error("orden desconocida");
}

void Phone::giveControlBack()
{
    m_inControl = false;
}

void Phone::askFor(glm::vec2 point)
{
    m_askedPoint = point;
    const int width = m_session.width(), height = m_session.height();
    m_session.pick({static_cast<int>(point.x * width), static_cast<int>((1.0f - point.y) * height)}, Asker::Phone,
                   std::max(2, static_cast<int>(kFinger * height)));
}

void Phone::readPick()
{
    const std::optional<Pick> pick = m_session.takePick(Asker::Phone);
    if (!pick) return;
    const Asked asked = std::exchange(m_asked, Asked::Nothing);
    if (asked == Asked::Gesture)
    {
        const float aspect = static_cast<float>(m_session.width()) / static_cast<float>(std::max(m_session.height(), 1));
        m_navigator.setPivot(pick->hit           ? pick->position
                             : m_gesture.turning ? m_session.bounds().center
                                                 : m_navigator.pointAt(m_askedPoint, aspect));
        m_gesture.ready = true;
    }
    else if (asked != Asked::Nothing)
    {
        m_session.selected = pick->entity;
        if (asked != Asked::DoubleTap) return;
        if (const std::optional<SelectionInfo> info = m_session.selection()) m_navigator.focus(*info);
        else m_navigator.fitAll(m_session.bounds());
    }
}

// ---------------------------------------------------------------- what the phone gets

void Phone::tellBusy(const std::string& text)
{
    if (!m_connected) return;
    m_server.send("{\"type\":\"busy\",\"text\":" + jsonText(text) + "}");
    m_sentBusy = true;
}

void Phone::afterRender(float seconds)
{
    if (m_state != State::On || !m_connected) return;
    if (m_sentBusy) m_server.send("{\"type\":\"busy\",\"text\":\"\"}");
    m_sentBusy = false;
    ++m_frames;
    sendImages(seconds);
    readPick();  // after, because the image of now does not show it
    sendState();
}

/** In the thread that compresses. */
void Phone::sendImage(PhoneImages::Result result)
{
    if (!result.changed) m_checkEvery = 0.5f;
    else if (!result.image.jpeg.empty())
    {
        // A version that never gives twice the same image must not fill the network.
        if (result.image.sharp) m_checkEvery = std::min(m_checkEvery * 2.0f, 4.0f);
        m_server.send(std::move(result.image));
    }
}

void Phone::sendImages(float seconds)
{
    m_images->collect();
    adapt();

    const glm::vec3 position = m_camera.getPosition();
    const std::array<float, 6> pose{position.x, position.y, position.z, m_camera.yaw, m_camera.pitch, m_camera.fov};
    const std::array<int64_t, 5> content{m_session.startNumber(), m_session.sceneNumber(), m_control.changeNumber(), m_session.selected,
                                         static_cast<int64_t>(m_session.width()) << 16 | m_session.height()};
    const bool moves = pose != m_pose || m_session.playback.playing;
    if (moves || content != m_content)
    {
        m_sharpAsked = false;
        m_checkEvery = 0.25f;
    }
    m_still = moves ? 0.0f : m_still + seconds;
    m_pose = pose;
    m_content = content;
    m_check += seconds;
    if (!m_visible || !m_session.output()) return;
    if (m_still < kStillAfter && videoOn()) return sendVideo();
    if (m_images->busy() || !m_server.wantsImage()) return;

    PhoneImages::Order order;
    order.gesture = m_shownSequence;
    order.time = imageTime();
    const int width = m_session.width(), height = m_session.height();
    if (m_still < kStillAfter)
    {
        if (now() - m_lastImage < kBetweenImages) return;
        m_lastImage = now();
        const Level& level = kLevels[m_level];
        order.width = std::max(static_cast<int>(static_cast<float>(width) * level.scale), 16);
        order.height = std::max(static_cast<int>(static_cast<float>(height) * level.scale), 16);
        order.quality = level.quality;
        order.window = level.window;
    }
    else
    {
        // Still, but the image may go on changing: out-of-core keeps loading blocks.
        if (m_sharpAsked && m_check < m_checkEvery) return;
        order.width = width;
        order.height = height;
        order.quality = 0.9f;
        order.window = kLevels[m_level].window;
        order.sharp = true;
        order.onlyIfChanged = m_sharpAsked;
        m_sharpAsked = true;
        m_check = 0.0f;
    }
    m_images->start(m_session.output(), width, height, order);
}

// ---------------------------------------------------------------- video

void Phone::startVideo()
{
    m_callStart = now();
    m_blind = m_deaf = 0;
    m_videoSent = false;
    ++m_videoTries;
    try
    {
        auto call = std::make_shared<PhoneCall>(m_address);
        std::lock_guard lock(m_callMutex);
        m_call = std::move(call);
    }
    catch (const std::exception& e)
    {
        m_videoWanted = false;
        m_session.log(std::string(e.what()) + ". El teléfono recibirá imágenes sueltas.");
    }
}

/** The phone goes on with JPEG. @p reason is written in the log if it is not empty. */
void Phone::endVideo(const std::string& reason)
{
    std::shared_ptr<PhoneCall> old;
    {
        std::lock_guard lock(m_callMutex);
        old = std::exchange(m_call, nullptr);
    }
    m_video.reset();
    if (!old) return;
    m_nextTry = now() + 3.0 * m_videoTries;
    if (!reason.empty()) m_session.log(reason);
}

void Phone::updateVideo()
{
    if (!m_call)
    {
        if (m_videoWanted && m_connected && m_videoTries < kCallTries && now() > m_nextTry) startVideo();
        return;
    }
    if (const std::string offer = m_call->takeOffer(); !offer.empty()) m_server.send("{\"type\":\"offer\",\"sdp\":" + jsonText(offer) + "}");
    if (m_call->ended()) return endVideo("Teléfono: se cortó el video");
    if (!m_call->open())
    {
        if (now() - m_callStart > kCallTime) endVideo("Teléfono: el video no pudo conectarse. Sigue con imágenes sueltas.");
        return;
    }
    if (now() - m_callStart > 60.0) m_videoTries = 1;  // it works: a later cut has all the tries again
    if (const size_t bytes = m_videoBytes.exchange(0))
    {
        m_rate.sent(now(), bytes);
        m_videoSent = true;
    }
    if (const double kbps = m_call->takeEstimate(); kbps > 0.0) m_rate.estimate(now(), kbps);
    if (m_call->takeKeyRequest()) m_keyAsked = true;
    if (m_video)
        if (const std::string problem = m_video->problem(); !problem.empty())
        {
            m_videoWanted = false;
            endVideo(problem);
        }
}

/** What the phone counted of the video, twice each second. */
void Phone::watched(const Message& message)
{
    VideoRate::Report report;
    report.received = static_cast<int>(numberOf(message, "received", 0, 1e6));
    report.lost = static_cast<int>(numberOf(message, "lost", 0, 1e6));
    const double shown = numberOf(message, "frames", 0, 1e4);
    if (!videoOn()) return;
    m_rate.report(now(), report);
    m_blind = report.received > 0 && shown == 0 ? m_blind + 1 : 0;
    // The page answers but its video does not come: that way is closed, and noticing it by itself would take long.
    const bool sent = std::exchange(m_videoSent, false);
    if (report.received > 0) m_deaf = 0;
    else if (sent && ++m_deaf >= 3) return endVideo("Teléfono: el video no llega. Sigue con imágenes sueltas.");
    if (m_blind < 6) return;
    m_videoWanted = false;
    endVideo("Teléfono: recibe el video pero no lo puede mostrar. Sigue con imágenes sueltas.");
}

void Phone::sendVideo()
{
    m_server.dropSharp();
    const double time = now();
    const int rate = m_rate.framesPerSecond();
    if (time - m_lastImage < 0.9 / rate || (m_video && m_video->busy())) return;
    m_lastImage = time;
    const int width = m_session.width(), height = m_session.height(), side = (std::max(width, height) + 1) & ~1;
    try
    {
        if (!m_video || m_video->most() < side)
        {
            m_video.reset();
            m_video = std::make_unique<PhoneVideo>(side, [this](PhoneVideo::Frame frame) {
                std::shared_ptr<PhoneCall> call;
                {
                    std::lock_guard lock(m_callMutex);
                    call = m_call;
                }
                if (call) call->sendFrame(frame.h264, frame.order.time, frame.order.gesture);
                m_videoBytes += frame.h264.size();
                m_waitMs = m_waitMs * 0.95f + static_cast<float>(frame.waitMs) * 0.05f;
                m_encodeMs = m_encodeMs * 0.95f + static_cast<float>(frame.encodeMs) * 0.05f;
            });
        }
        PhoneVideo::Order order;
        const float scale = m_rate.scale(time, static_cast<double>(width) * height);
        const auto even = [scale](int size) { return std::max(static_cast<int>(static_cast<float>(size) * scale) & ~1, 160); };
        order.width = even(width);
        order.height = even(height);
        order.kbps = m_rate.kbps() / 100 * 100;
        order.framesPerSecond = rate;
        order.time = imageTime();
        order.gesture = m_shownSequence;
        order.key = m_keyAsked && time - m_lastKey > kBetweenKeys;
        if (order.key)
        {
            m_keyAsked = false;
            m_lastKey = time;
        }
        m_video->start(m_session.output(), width, height, order);
    }
    catch (const std::exception& e)
    {
        m_videoWanted = false;
        endVideo(std::string(e.what()) + ". El teléfono recibirá imágenes sueltas.");
    }
}

/** Changes the size of the moving images with the time that they wait on the way. */
void Phone::adapt()
{
    const double time = now();
    if (time - m_lastAdapt < 0.4) return;
    m_lastAdapt = time;
    const PhoneDelivery delivery = m_server.delivery();
    if (delivery.arrived == 0) return;
    // A complete cut says nothing of the speed of the network: only the second one in a row counts.
    const bool cut = delivery.queueMs > 1500.0;
    if (cut && !std::exchange(m_wasCut, true)) return;
    if (!cut) m_wasCut = false;

    if (delivery.queueMs > 120.0)
    {
        m_good = 0;
        if (m_level == 0) return;
        --m_level;
        if (time - m_lastUp < 5.0) m_noUpUntil = time + 15.0;  // that size was too much for this network
    }
    else if (delivery.queueMs > 60.0) m_good = 0;
    else if (++m_good >= 4 && m_level < kTopLevel && time > m_noUpUntil)
    {
        m_good = 0;
        ++m_level;
        m_lastUp = time;
    }
}

void Phone::sendState()
{
    const double time = now();
    if (time - m_lastState < 0.1) return;
    m_lastState = time;

    const std::string version = m_session.version().id;
    std::string options, off;
    std::map<std::string, std::string> values;
    for (const Option& option : m_control.options())
    {
        if (!offered(option, version)) continue;
        options += (options.empty() ? "" : ",") + described(option);
        values[option.id] = render::toText(option.get());
        if (option.enabled && !option.enabled()) off += (off.empty() ? "" : ",") + jsonText(option.id);
    }
    if (options != m_sentOptions)
    {
        m_server.send("{\"type\":\"options\",\"list\":[" + options + "]}");
        m_sentOptions = std::move(options);
        m_sentValues.clear();
        m_sentOff = "?";
    }
    std::string changed;
    for (const auto& [id, value] : values)
    {
        const auto known = m_sentValues.find(id);
        if (known == m_sentValues.end() || known->second != value) changed += (changed.empty() ? "" : ",") + jsonText(id) + ":" + jsonText(value);
    }
    if (!changed.empty() || off != m_sentOff)
        m_server.send("{\"type\":\"values\",\"values\":{" + changed + "},\"off\":[" + off + "]}");
    m_sentValues = std::move(values);
    m_sentOff = std::move(off);

    const SceneSettings& settings = m_session.settings();
    const std::string scene = settings.sceneType == "LOADED_SCENE" ? std::filesystem::path(settings.sceneFile).filename().string() : settings.sceneType;
    const std::optional<SelectionInfo> selection = m_session.selection();
    const Playback& playback = m_session.playback;
    std::string status = "{\"type\":\"status\",\"version\":" + jsonText(m_session.version().name) + ",\"scene\":" + jsonText(scene) +
                         ",\"atoms\":" + std::to_string(m_session.atoms()) + ",\"bonds\":" + std::to_string(m_session.bonds()) +
                         ",\"width\":" + std::to_string(m_session.width()) + ",\"height\":" + std::to_string(m_session.height()) +
                         ",\"control\":" + truth(m_inControl) + ",\"undo\":" + truth(m_control.canUndo()) + ",\"redo\":" + truth(m_control.canRedo()) +
                         ",\"back\":" + truth(m_navigator.canGoBack()) + ",\"trajectory\":" + truth(playback.reader != nullptr) +
                         ",\"playing\":" + truth(playback.playing) + ",\"selection\":" + (selection ? listOf(selection->lines) : "[]") +
                         ",\"error\":" + jsonText(m_session.error) + "}";
    if (status != m_sentStatus)
    {
        m_server.send(status);
        m_sentStatus = std::move(status);
    }
    if (time - m_lastTimes >= 1.0)
    {
        const double fps = m_lastTimes > 0.0 ? m_frames / (time - m_lastTimes) : 0.0;
        m_server.send("{\"type\":\"times\",\"fps\":" + number(std::round(fps)) + ",\"level\":" + std::to_string(m_level) + ",\"video\":" + truth(videoOn()) +
                      ",\"kbps\":" + std::to_string(m_rate.kbps()) + ",\"wait\":" + number(std::round(m_waitMs * 10.0f) / 10.0) + ",\"encode\":" +
                      number(std::round(m_encodeMs * 10.0f) / 10.0) + "}");
        m_lastTimes = time;
        m_frames = 0;
    }
}

}  // namespace viewer
