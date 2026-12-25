#include "tailscale.h"

#include <SDL3/SDL.h>

#include <stdexcept>
#include <vector>

namespace viewer::tailscale
{

namespace
{

struct Answer
{
    std::string text;
    bool ok = false;
};

/** Runs Tailscale without a console window. It may stay waiting for a person, so there is a limit of time. */
Answer run(std::vector<std::string> arguments)
{
    std::vector<const char*> list{"tailscale"};
    for (const std::string& argument : arguments) list.push_back(argument.c_str());
    list.push_back(nullptr);
    const SDL_PropertiesID properties = SDL_CreateProperties();
    SDL_SetPointerProperty(properties, SDL_PROP_PROCESS_CREATE_ARGS_POINTER, list.data());
    SDL_SetNumberProperty(properties, SDL_PROP_PROCESS_CREATE_STDOUT_NUMBER, SDL_PROCESS_STDIO_APP);
    SDL_SetBooleanProperty(properties, SDL_PROP_PROCESS_CREATE_STDERR_TO_STDOUT_BOOLEAN, true);
    SDL_Process* process = SDL_CreateProcessWithProperties(properties);
    SDL_DestroyProperties(properties);
    if (!process) throw std::runtime_error("No se encontró Tailscale en este PC.");

    Answer answer;
    SDL_IOStream* output = SDL_GetProcessOutput(process);
    const auto read = [&] {
        char part[4096];
        while (const size_t got = SDL_ReadIO(output, part, sizeof part)) answer.text.append(part, got);
    };
    int code = -1;
    bool ended = false;
    for (const Uint64 start = SDL_GetTicks(); !ended && SDL_GetTicks() - start < 20000;)
    {
        read();
        ended = SDL_WaitProcess(process, false, &code);
        if (!ended) SDL_Delay(10);
    }
    read();
    if (!ended) SDL_KillProcess(process, true);
    SDL_DestroyProcess(process);
    answer.ok = ended && code == 0;
    return answer;
}

std::string localAddress(int port)
{
    return "http://127.0.0.1:" + std::to_string(port);
}

}  // namespace

Place publish(int localPort, int publicPort)
{
    const Answer status = run({"status", "--json", "--peers=false"});
    const std::string name = status.ok ? ownName(status.text) : "";
    if (name.empty()) throw std::runtime_error("Tailscale no está conectado en este PC.");
    const std::string port = std::to_string(publicPort);
    const std::string before = targetOf(run({"serve", "status", "--json"}).text, publicPort);
    if (!before.empty() && before != localAddress(localPort))
        throw std::runtime_error("Otro programa ya usa el puerto " + port + " de Tailscale. No se cambió.");
    if (before.empty())
    {
        const Answer serve = run({"serve", "--bg", "--https=" + port, localAddress(localPort)});
        if (!serve.ok) throw std::runtime_error("Tailscale no pudo publicar la página: " + serve.text.substr(0, 300));
    }
    return {"https://" + name + ":" + port, ownAddress(status.text)};
}

void withdraw(int localPort, int publicPort)
{
    if (targetOf(run({"serve", "status", "--json"}).text, publicPort) != localAddress(localPort)) return;
    run({"serve", "--https=" + std::to_string(publicPort), "off"});
}

}  // namespace viewer::tailscale
