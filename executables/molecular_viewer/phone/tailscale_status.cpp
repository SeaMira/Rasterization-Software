// The part of tailscale.h that runs nothing, so that the tests can use it.

#include "tailscale.h"

namespace viewer::tailscale
{

namespace
{

/** Without the spaces and line ends that are out of the texts. */
std::string packed(const std::string& json)
{
    std::string out;
    bool inText = false;
    for (size_t i = 0; i < json.size(); ++i)
    {
        const char c = json[i];
        if (c == '"' && (i == 0 || json[i - 1] != '\\')) inText = !inText;
        if (inText || (c != ' ' && c != '\n' && c != '\r' && c != '\t')) out += c;
    }
    return out;
}

std::string textAfter(const std::string& json, const std::string& mark, size_t from, size_t to)
{
    const size_t at = json.find(mark, from);
    if (at == std::string::npos || at >= to) return {};
    const size_t start = at + mark.size();
    return json.substr(start, json.find('"', start) - start);
}

}  // namespace

std::string targetOf(const std::string& statusJson, int publicPort)
{
    const std::string json = packed(statusJson), port = std::to_string(publicPort);
    const size_t web = json.find(":" + port + "\":{");
    if (web != std::string::npos)
    {
        const size_t start = json.find('{', web);
        size_t end = start;
        for (int depth = 0; end < json.size(); ++end)
        {
            if (json[end] == '{') ++depth;
            if (json[end] == '}' && --depth == 0) break;
        }
        const std::string proxy = textAfter(json, "\"Proxy\":\"", start, end);
        return proxy.empty() ? "?" : proxy;
    }
    return json.find("\"" + port + "\":{") != std::string::npos ? "?" : "";
}

std::string ownName(const std::string& statusJson)
{
    const std::string json = packed(statusJson);
    const size_t self = json.find("\"Self\":{");
    if (self == std::string::npos) return {};
    std::string name = textAfter(json, "\"DNSName\":\"", self, json.size());
    if (!name.empty() && name.back() == '.') name.pop_back();
    return name;
}

std::string ownAddress(const std::string& statusJson)
{
    const std::string json = packed(statusJson);
    const size_t self = json.find("\"Self\":{");
    return self == std::string::npos ? std::string() : textAfter(json, "\"TailscaleIPs\":[\"", self, json.size());
}

}  // namespace viewer::tailscale
