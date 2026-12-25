#include "server.h"

#include <httplib.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <optional>
#include <random>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <utility>

#include "page.h"

namespace viewer
{

namespace
{

using httplib::ws::CloseStatus;

// Reasons that the page understands, in the range that WebSocket leaves to the programs.
constexpr int kBadKey = 4001, kReplaced = 4002, kStopped = 4003;

constexpr int kProtocol = 2;
constexpr size_t kPart = 32 * 1024;  // of an image, so that a text never waits long
constexpr size_t kMaxMessage = 64 * 1024;
constexpr size_t kMaxWaiting = 2000;

double now()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

/** 128 bits as text for a link. */
std::string newSecret()
{
    std::random_device source;  // on Windows, the cryptographic generator of the system
    std::string text;
    for (int word = 0; word < 4; ++word)
    {
        const uint32_t bits = source();
        for (int i = 0; i < 8; ++i) text += "0123456789abcdef"[bits >> (4 * i) & 15];
    }
    return text;
}

/** "Chrome en Android", out of the long text of the browser. */
std::string deviceName(const std::string& agent)
{
    constexpr const char* systems[][2] = {{"Android", "Android"}, {"iPhone", "iPhone"}, {"iPad", "iPad"},
                                          {"Windows", "Windows"}, {"Mac OS", "Mac"}};
    constexpr const char* browsers[][2] = {{"Firefox", "Firefox"}, {"SamsungBrowser", "Samsung Internet"}, {"Edg", "Edge"},
                                           {"CriOS", "Chrome"},    {"Chrome", "Chrome"},                   {"Safari", "Safari"}};
    const auto first = [&](const auto& list, const char* none) {
        for (const auto& [mark, name] : list)
            if (agent.find(mark) != std::string::npos) return std::string(name);
        return std::string(none);
    };
    return first(browsers, "Navegador") + " en " + first(systems, "otro sistema");
}

void put(std::string& out, uint32_t value)
{
    for (int i = 0; i < 4; ++i) out += static_cast<char>(value >> (8 * i) & 0xFF);
}

struct Sending
{
    PhoneImage image;
    uint32_t number = 0;
    size_t sent = 0;
    uint64_t lastByte = 0;  // counted since the connection
    double started = 0.0;
};

/** One phone. All of it is used with the lock of State, except the socket. */
struct Client
{
    httplib::ws::WebSocket* socket = nullptr;  // read and closed by its own thread, written by the sender
    int closeWith = 0;                         // reason to close, that its own thread will see
    std::string device;
    std::deque<std::string> texts;
    std::optional<Sending> current;
    std::optional<PhoneImage> next;
    std::deque<Sending> travelling;  // complete, waiting for the answer
    uint64_t sentBytes = 0, seenBytes = 0;
    uint32_t images = 0;
    std::deque<double> trips;  // last answers to a ping, in ms
    double lastPing = 0.0;
};

}  // namespace

struct PhoneServer::State
{
    std::unique_ptr<httplib::Server> http;
    std::thread listener, sender;
    Settings settings;

    mutable std::mutex mutex;
    std::mutex writing;  // held while the sender uses a socket; taken after `mutex`
    std::condition_variable wake;
    bool stopping = false;
    std::string key, deviceKey;
    double keyUntil = 0.0;
    std::shared_ptr<Client> client;
    std::vector<Message> messages;
    PhoneDelivery delivery;
    int connection = 0, rejected = 0;
    double leftAt = 0.0;

    // ---------------------------------------------------------------- who may enter

    /** The exact addresses of this page. Any other one is a page that uses the browser of the user. */
    std::vector<std::string> origins() const
    {
        const std::string port = std::to_string(settings.port);
        std::vector<std::string> list{"http://127.0.0.1:" + port, "http://localhost:" + port};
        if (!settings.publicAddress.empty()) list.push_back(settings.publicAddress);
        return list;
    }

    bool known(const httplib::Request& request) const
    {
        const std::string host = request.get_header_value("Host");
        for (const std::string& origin : origins())
        {
            if (host != origin.substr(origin.find("//") + 2)) continue;
            if (request.path != "/ws" && !request.has_header("Origin")) return true;
            return request.get_header_value_count("Origin") == 1 && request.get_header_value("Origin") == origin;
        }
        return false;
    }

    void renewKey()
    {
        key = newSecret();
        keyUntil = now() + settings.keySeconds;
    }

    /** The answer to a first message; empty if it may not enter. With the lock. */
    std::string welcome(const Message& hello)
    {
        const auto field = [&](const char* name) {
            const auto at = hello.find(name);
            return at == hello.end() ? std::string() : at->second;
        };
        if (field("type") != "hello" || field("protocol") != std::to_string(kProtocol)) return {};
        if (sameSecret(field("key"), key) && now() < keyUntil)
        {
            renewKey();
            deviceKey = newSecret();
        }
        else if (!sameSecret(field("device"), deviceKey)) return {};
        return "{\"type\":\"welcome\",\"protocol\":" + std::to_string(kProtocol) + ",\"device\":" + jsonText(deviceKey) + "}";
    }

    // ---------------------------------------------------------------- reading: a thread for each connection

    void serve(const httplib::Request& request, httplib::ws::WebSocket& socket)
    {
        auto mine = std::make_shared<Client>();
        mine->socket = &socket;
        mine->device = deviceName(request.get_header_value("User-Agent"));
        socket.set_read_timeout(std::chrono::seconds(5));
        std::string text;
        bool entered = false;
        if (socket.read(text) == httplib::ws::Text)
        {
            Message hello;
            try
            {
                hello = parseMessage(text);
            }
            catch (const std::exception&)  // it is refused below
            {
            }
            std::lock_guard lock(mutex);
            const std::string answer = stopping ? "" : welcome(hello);
            entered = !answer.empty();
            if (entered)
            {
                if (client) client->closeWith = kReplaced;
                client = mine;
                mine->texts.push_back(answer);
                messages.clear();
                ++connection;
            }
            else ++rejected;
        }
        if (!entered)
        {
            socket.close(static_cast<CloseStatus>(kBadKey));
            return;
        }
        wake.notify_all();

        const int reason = listen(mine, socket);
        {
            std::lock_guard lock(mutex);
            if (client == mine)
            {
                client.reset();  // from here the sender does not start to use this socket
                messages.clear();
                leftAt = now();
            }
        }
        std::lock_guard wait(writing);  // and what it was sending has ended
        socket.close(static_cast<CloseStatus>(reason));
    }

    /** Until the connection ends. Returns the reason. */
    int listen(const std::shared_ptr<Client>& mine, httplib::ws::WebSocket& socket)
    {
        // Short, to see in time that someone wants to close it.
        socket.set_read_timeout(std::chrono::milliseconds(300));
        RateLimit gestures(120.0, 120.0), orders(5.0, 20.0), others(200.0, 400.0);
        std::string text;
        double lastWord = now();
        for (int wrong = 0; wrong < 20;)
        {
            {
                std::lock_guard lock(mutex);
                if (mine->closeWith) return mine->closeWith;
            }
            const auto kind = socket.read(text);
            // The page writes every two seconds: silence means that the phone is gone.
            if (kind == httplib::ws::Timeout && now() - lastWord < 8.0) continue;
            if (kind != httplib::ws::Text) return static_cast<int>(CloseStatus::Normal);
            lastWord = now();
            try
            {
                Message message = parseMessage(text);
                const std::string type = message["type"];
                if (type == "seen") seen(*mine, static_cast<uint64_t>(numberOf(message, "bytes", 0, 1e15)));
                else if (type == "ping" || type == "pong") alive(*mine, type, numberOf(message, "t", 0, 1e15), message["t"]);
                // Each gesture says all that was moved since the finger went down: a lost one does not matter.
                else if (type == "gesture")
                {
                    if (gestures.allow(lastWord)) leave(mine, std::move(message));
                }
                else if (type == "viewport" || type == "visible" || type == "control" || type == "watch")
                {
                    if (others.allow(lastWord)) leave(mine, std::move(message));
                }
                else if (orders.allow(lastWord)) leave(mine, std::move(message));
                else answer(*mine, "{\"type\":\"err\",\"id\":" + jsonText(message["id"]) + ",\"text\":\"Demasiadas órdenes seguidas.\"}");
            }
            catch (const std::exception&)
            {
                ++wrong;
            }
        }
        return static_cast<int>(CloseStatus::PolicyViolation);
    }

    void leave(const std::shared_ptr<Client>& from, Message message)
    {
        std::lock_guard lock(mutex);
        if (client == from && messages.size() < kMaxWaiting) messages.push_back(std::move(message));
    }

    void answer(Client& to, std::string json)
    {
        std::lock_guard lock(mutex);
        if (to.texts.size() < kMaxWaiting) to.texts.push_back(std::move(json));
        wake.notify_all();
    }

    void alive(Client& from, const std::string& type, double time, const std::string& written)
    {
        if (type == "ping") return answer(from, "{\"type\":\"pong\",\"t\":" + written + "}");
        std::lock_guard lock(mutex);
        from.trips.push_back(std::max(0.0, now() * 1000.0 - time));
        if (from.trips.size() > 10) from.trips.pop_front();
    }

    void seen(Client& from, uint64_t bytes)
    {
        std::lock_guard lock(mutex);
        from.seenBytes = std::clamp(bytes, from.seenBytes, from.sentBytes);
        const double trip = from.trips.empty() ? 0.0 : *std::min_element(from.trips.begin(), from.trips.end());
        while (!from.travelling.empty() && from.travelling.front().lastByte <= from.seenBytes)
        {
            const double wait = std::max(0.0, (now() - from.travelling.front().started) * 1000.0 - trip);
            ++delivery.arrived;
            delivery.queueMs += (wait - delivery.queueMs) / delivery.arrived;
            from.travelling.pop_front();
        }
        wake.notify_all();
    }

    // ---------------------------------------------------------------- writing: one thread

    void write()
    {
        std::unique_lock lock(mutex);
        while (!stopping)
        {
            const std::shared_ptr<Client> to = client;
            std::string out;
            const bool binary = to && prepare(*to, out);
            if (out.empty())
            {
                wake.wait_for(lock, std::chrono::milliseconds(500));
                continue;
            }
            std::unique_lock use(writing);  // before letting the other one go, so that the socket cannot end
            lock.unlock();
            const bool sent = binary ? to->socket->send(out.data(), out.size()) : to->socket->send(out);
            use.unlock();
            lock.lock();
            if (!sent && client == to) wake.wait_for(lock, std::chrono::milliseconds(100));
        }
    }

    /** The next thing to send, if any; true if it is a part of an image. */
    static bool prepare(Client& to, std::string& out)
    {
        if (now() - to.lastPing > 1.0 && !to.texts.size())  // never before the welcome
        {
            to.lastPing = now();
            out = "{\"type\":\"ping\",\"t\":" + std::to_string(static_cast<uint64_t>(to.lastPing * 1000.0)) + "}";
            return false;
        }
        if (!to.texts.empty())
        {
            out = std::move(to.texts.front());
            to.texts.pop_front();
            return false;
        }
        if (to.current && to.current->image.sharp && to.next && !to.next->sharp) to.current.reset();  // it moves again
        if (!to.current && to.next)
        {
            to.current.emplace();
            to.current->image = std::move(*to.next);
            to.current->number = ++to.images;
            to.current->started = now();
            to.next.reset();
        }
        if (!to.current) return false;
        Sending& sending = *to.current;
        const std::string& jpeg = sending.image.jpeg;
        const size_t part = std::min(kPart, jpeg.size() - sending.sent);
        const uint64_t onTheWay = to.sentBytes - to.seenBytes;
        if (onTheWay && onTheWay + part > sending.image.window) return false;

        put(out, sending.number);
        put(out, static_cast<uint32_t>(sending.sent));
        put(out, static_cast<uint32_t>(jpeg.size()));
        put(out, sending.image.gesture);
        put(out, static_cast<uint32_t>(sending.image.width) | static_cast<uint32_t>(sending.image.height) << 16);
        put(out, sending.image.sharp ? 1 : 0);
        put(out, sending.image.time);
        out.append(jpeg, sending.sent, part);
        sending.sent += part;
        to.sentBytes += part;
        if (sending.sent == jpeg.size())
        {
            sending.lastByte = to.sentBytes;
            sending.image.jpeg = {};
            // A sharp one is long on purpose: it says nothing of the network.
            if (!sending.image.sharp) to.travelling.push_back(std::move(sending));
            to.current.reset();
        }
        return true;
    }
};

PhoneServer::PhoneServer() : m_state(std::make_unique<State>()) {}

PhoneServer::~PhoneServer()
{
    stop();
}

void PhoneServer::start(const Settings& settings)
{
    stop();
    m_state = std::make_unique<State>();
    State& state = *m_state;
    state.settings = settings;
    state.leftAt = now();
    state.renewKey();
    state.http = std::make_unique<httplib::Server>();
    httplib::Server& http = *state.http;
    http.new_task_queue = [] { return new httplib::ThreadPool(4, 16); };
    http.set_payload_max_length(1024);
    http.set_websocket_max_message_length(kMaxMessage);
    http.set_websocket_ping_interval(0);  // the page and this server have their own
    http.set_write_timeout(std::chrono::seconds(8));
    http.set_socket_options([](socket_t socket) {
#ifdef _WIN32
        const int yes = 1;  // without it another program could listen on the same port
        setsockopt(socket, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, reinterpret_cast<const char*>(&yes), sizeof yes);
#else
        (void)socket;
#endif
    });

    std::string sockets;  // Safari does not take 'self' for a WebSocket
    for (const std::string& origin : state.origins()) sockets += " ws" + origin.substr(4);
    http.set_default_headers({{"Content-Security-Policy",
                               "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' blob: data:; connect-src" +
                                   sockets + "; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"},
                              {"X-Content-Type-Options", "nosniff"},
                              {"Referrer-Policy", "no-referrer"},
                              {"Cache-Control", "no-store"}});
    // Before anything is answered: the page of another place does not even connect.
    http.set_pre_routing_handler([&state](const httplib::Request& request, httplib::Response& response) {
        if (state.known(request)) return httplib::Server::HandlerResponse::Unhandled;
        response.status = 403;
        std::lock_guard lock(state.mutex);
        ++state.rejected;
        return httplib::Server::HandlerResponse::Handled;
    });
    const auto file = [&http](const char* path, std::string_view content, const char* type) {
        http.Get(path, [content, type](const httplib::Request&, httplib::Response& response) {
            response.set_content(content.data(), content.size(), type);
        });
    };
    file("/", page::html(), "text/html; charset=utf-8");
    file("/page.js", page::script(), "text/javascript; charset=utf-8");
    file("/page.css", page::style(), "text/css; charset=utf-8");
    http.WebSocket("/ws", [&state](const httplib::Request& request, httplib::ws::WebSocket& socket) { state.serve(request, socket); });

    if (!http.bind_to_port("127.0.0.1", settings.port))
    {
        state.http.reset();
        throw std::runtime_error("El puerto " + std::to_string(settings.port) + " está ocupado.");
    }
    state.listener = std::thread([&http] { http.listen_after_bind(); });
    state.sender = std::thread([&state] { state.write(); });
    http.wait_until_ready();
}

void PhoneServer::stop()
{
    State& state = *m_state;
    if (!state.http) return;
    {
        std::lock_guard lock(state.mutex);
        state.stopping = true;
        if (state.client) state.client->closeWith = kStopped;
    }
    state.wake.notify_all();
    state.sender.join();
    state.http->stop();
    state.listener.join();
    state.http.reset();
}

bool PhoneServer::running() const
{
    return m_state->http != nullptr;
}

std::string PhoneServer::link()
{
    std::lock_guard lock(m_state->mutex);
    if (now() >= m_state->keyUntil) m_state->renewKey();
    const Settings& settings = m_state->settings;
    const std::string address =
        settings.publicAddress.empty() ? "http://127.0.0.1:" + std::to_string(settings.port) : settings.publicAddress;
    return address + "/#" + m_state->key;  // what follows '#' stays in the browser: no request and no log has it
}

double PhoneServer::keySecondsLeft() const
{
    std::lock_guard lock(m_state->mutex);
    return std::max(0.0, m_state->keyUntil - now());
}

void PhoneServer::forget()
{
    std::lock_guard lock(m_state->mutex);
    m_state->deviceKey.clear();
    m_state->renewKey();
    if (m_state->client) m_state->client->closeWith = kBadKey;
}

PhoneServer::Status PhoneServer::status() const
{
    std::lock_guard lock(m_state->mutex);
    Status status;
    status.connected = m_state->client != nullptr;
    if (status.connected) status.device = m_state->client->device;
    else status.secondsAway = now() - m_state->leftAt;
    status.connection = m_state->connection;
    status.rejected = m_state->rejected;
    return status;
}

std::vector<Message> PhoneServer::take()
{
    std::lock_guard lock(m_state->mutex);
    return std::exchange(m_state->messages, {});
}

void PhoneServer::send(std::string json)
{
    std::lock_guard lock(m_state->mutex);
    if (!m_state->client || m_state->client->texts.size() >= kMaxWaiting) return;
    m_state->client->texts.push_back(std::move(json));
    m_state->wake.notify_all();
}

bool PhoneServer::wantsImage() const
{
    std::lock_guard lock(m_state->mutex);
    const Client* client = m_state->client.get();
    return client && !client->next && (!client->current || client->current->image.sharp);
}

void PhoneServer::send(PhoneImage image)
{
    std::lock_guard lock(m_state->mutex);
    if (!m_state->client) return;
    m_state->client->next = std::move(image);
    m_state->wake.notify_all();
}

void PhoneServer::dropSharp()
{
    std::lock_guard lock(m_state->mutex);
    Client* client = m_state->client.get();
    if (!client) return;
    if (client->current && client->current->image.sharp) client->current.reset();
    if (client->next && client->next->sharp) client->next.reset();
}

PhoneDelivery PhoneServer::delivery()
{
    std::lock_guard lock(m_state->mutex);
    return std::exchange(m_state->delivery, {});
}

}  // namespace viewer
