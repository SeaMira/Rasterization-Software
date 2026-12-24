#include "message.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string_view>

namespace viewer
{

namespace
{

class Reader
{
public:
    explicit Reader(const std::string& text) : m_text(text) {}

    bool take(char c)
    {
        skip();
        if (m_at >= m_text.size() || m_text[m_at] != c) return false;
        ++m_at;
        return true;
    }
    void expect(char c)
    {
        if (!take(c)) fail();
    }
    bool atEnd()
    {
        skip();
        return m_at == m_text.size();
    }

    std::string text()
    {
        expect('"');
        std::string out;
        for (char c; (c = next()) != '"';)
        {
            if (static_cast<unsigned char>(c) < 0x20) fail();
            if (c != '\\')
            {
                out += c;
                continue;
            }
            switch (const char escaped = next())
            {
                case '"': case '\\': case '/': out += escaped; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': unicode(out); break;
                default: fail();
            }
        }
        return out;
    }

    /** A text, or a number, true or false as it is written. */
    std::string value()
    {
        skip();
        if (m_at < m_text.size() && m_text[m_at] == '"') return text();
        const size_t start = m_at;
        while (m_at < m_text.size() && std::string_view(",} \t\r\n").find(m_text[m_at]) == std::string_view::npos) ++m_at;
        const std::string out = m_text.substr(start, m_at - start);
        double number = 0.0;
        const auto [end, problem] = std::from_chars(out.data(), out.data() + out.size(), number);
        const bool isNumber = problem == std::errc{} && end == out.data() + out.size() && std::isfinite(number);
        if (!isNumber && out != "true" && out != "false") fail();
        return out;
    }

private:
    [[noreturn]] static void fail() { throw std::runtime_error("el mensaje no es JSON válido"); }

    void skip()
    {
        while (m_at < m_text.size() && std::string_view(" \t\r\n").find(m_text[m_at]) != std::string_view::npos) ++m_at;
    }
    char next()
    {
        if (m_at >= m_text.size()) fail();
        return m_text[m_at++];
    }
    void unicode(std::string& out)
    {
        unsigned code = 0;
        for (int i = 0; i < 4; ++i)
        {
            const char c = next();
            if (c >= '0' && c <= '9') code = code * 16 + static_cast<unsigned>(c - '0');
            else if (c >= 'a' && c <= 'f') code = code * 16 + static_cast<unsigned>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') code = code * 16 + static_cast<unsigned>(c - 'A' + 10);
            else fail();
        }
        if (code >= 0xD800 && code <= 0xDFFF) fail();  // no option needs a character written in two halves
        if (code < 0x80) out += static_cast<char>(code);
        else if (code < 0x800)
        {
            out += static_cast<char>(0xC0 | code >> 6);
            out += static_cast<char>(0x80 | (code & 0x3F));
        }
        else
        {
            out += static_cast<char>(0xE0 | code >> 12);
            out += static_cast<char>(0x80 | (code >> 6 & 0x3F));
            out += static_cast<char>(0x80 | (code & 0x3F));
        }
    }

    const std::string& m_text;
    size_t m_at = 0;
};

/** Bytes of the UTF-8 character that starts at @p at; 0 if there is none. */
size_t characterLength(const std::string& text, size_t at)
{
    const auto byte = [&](size_t i) { return i < text.size() ? static_cast<uint8_t>(text[i]) : uint8_t{0}; };
    const uint8_t first = byte(at), second = byte(at + 1);
    const size_t length = first < 0x80 ? 1 : first >= 0xC2 && first < 0xE0 ? 2 : first >= 0xE0 && first < 0xF0 ? 3 : first >= 0xF0 && first < 0xF5 ? 4 : 0;
    for (size_t i = 1; i < length; ++i)
        if ((byte(at + i) & 0xC0) != 0x80) return 0;
    // Written longer than needed, half of a pair, or past the last character.
    if ((first == 0xE0 && second < 0xA0) || (first == 0xED && second >= 0xA0) || (first == 0xF0 && second < 0x90) ||
        (first == 0xF4 && second >= 0x90))
        return 0;
    return length;
}

}  // namespace

Message parseMessage(const std::string& json)
{
    Reader reader(json);
    Message message;
    reader.expect('{');
    if (!reader.take('}'))
    {
        do
        {
            const std::string key = reader.text();
            reader.expect(':');
            message[key] = reader.value();
            if (message.size() > 32) throw std::runtime_error("el mensaje tiene demasiados datos");
        } while (reader.take(','));
        reader.expect('}');
    }
    if (!reader.atEnd()) throw std::runtime_error("sobra texto al final del mensaje");
    return message;
}

double numberOf(const Message& message, const std::string& key, double min, double max)
{
    const auto at = message.find(key);
    if (at == message.end()) throw std::runtime_error("falta " + key);
    const std::string& text = at->second;
    double number = 0.0;
    const auto [end, problem] = std::from_chars(text.data(), text.data() + text.size(), number);
    if (problem != std::errc{} || end != text.data() + text.size() || !std::isfinite(number) || number < min || number > max)
        throw std::runtime_error(key + " fuera de rango");
    return number;
}

std::string jsonText(const std::string& text)
{
    std::string out = "\"";
    for (size_t i = 0; i < text.size();)
    {
        const size_t length = characterLength(text, i);
        const char c = text[i];
        if (length == 0) out += '?';
        else if (length > 1) out.append(text, i, length);
        else if (static_cast<unsigned char>(c) < 0x20)
        {
            char code[8];
            std::snprintf(code, sizeof code, "\\u%04x", static_cast<unsigned>(c));
            out += code;
        }
        else
        {
            if (c == '"' || c == '\\') out += '\\';
            out += c;
        }
        i += std::max<size_t>(length, 1);
    }
    return out + '"';
}

bool sameSecret(const std::string& a, const std::string& b)
{
    if (a.size() != b.size() || a.empty()) return false;
    unsigned char different = 0;
    for (size_t i = 0; i < a.size(); ++i) different |= static_cast<unsigned char>(a[i] ^ b[i]);
    return different == 0;
}

bool RateLimit::allow(double now)
{
    if (m_last >= 0.0) m_left = std::min(m_burst, m_left + (now - m_last) * m_rate);
    m_last = now;
    if (m_left < 1.0) return false;
    m_left -= 1.0;
    return true;
}

}  // namespace viewer
