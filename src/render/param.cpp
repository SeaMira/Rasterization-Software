#include "render/param.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <stdexcept>

namespace render
{

namespace
{

template <class Number>
std::optional<Number> parseNumber(const std::string& text)
{
    Number value{};
    const char* end = text.data() + text.size();
    const auto [parsed, problem] = std::from_chars(text.data(), end, value);
    if (problem != std::errc{} || parsed != end || text.empty()) return {};
    return value;
}

std::string number(double value)
{
    return value == std::floor(value) && std::abs(value) < 1e15 ? std::to_string(static_cast<long long>(value))
                                                               : toText(static_cast<float>(value));
}

/** Reads the characters of a file, one piece at a time. */
class Reader
{
public:
    explicit Reader(const std::string& text) : m_text(text) {}

    void expect(char wanted)
    {
        if (!take(wanted)) fail(std::string("expected '") + wanted + "'");
    }
    bool take(char wanted)
    {
        skipSpace();
        if (m_at >= m_text.size() || m_text[m_at] != wanted) return false;
        ++m_at;
        return true;
    }
    std::string quoted()
    {
        expect('"');
        std::string value;
        while (m_at < m_text.size() && m_text[m_at] != '"')
        {
            char c = m_text[m_at++];
            // Only these two: the older reader of the same files takes no escapes at all.
            if (c == '\\' && m_at < m_text.size() && (m_text[m_at] == '\\' || m_text[m_at] == '"')) c = m_text[m_at++];
            value += c;
        }
        expect('"');
        return value;
    }
    std::string value()
    {
        skipSpace();
        if (m_at < m_text.size() && m_text[m_at] == '"') return quoted();
        const size_t start = m_at;
        while (m_at < m_text.size() && !std::isspace(static_cast<unsigned char>(m_text[m_at])) &&
               std::string("{}[],:\"").find(m_text[m_at]) == std::string::npos)
            ++m_at;
        if (m_at == start) fail("expected a value");
        return m_text.substr(start, m_at - start);
    }
    void end()
    {
        skipSpace();
        if (m_at != m_text.size()) fail("unexpected text after the end");
    }
    [[noreturn]] void fail(const std::string& what) const
    {
        const auto line = 1 + std::count(m_text.begin(), m_text.begin() + static_cast<std::ptrdiff_t>(std::min(m_at, m_text.size())), '\n');
        throw std::runtime_error("line " + std::to_string(line) + ": " + what);
    }

private:
    void skipSpace()
    {
        while (m_at < m_text.size() && std::isspace(static_cast<unsigned char>(m_text[m_at]))) ++m_at;
    }

    const std::string& m_text;
    size_t m_at = 0;
};

} // namespace

std::string toText(const ParamValue& value)
{
    if (const bool* flag = std::get_if<bool>(&value)) return *flag ? "true" : "false";
    if (const int* whole = std::get_if<int>(&value)) return std::to_string(*whole);
    if (const float* real = std::get_if<float>(&value))
    {
        char text[64];
        const auto result = std::to_chars(text, text + sizeof(text), *real);  // the shortest one that reads back the same
        return std::string(text, result.ptr);
    }
    return std::get<std::string>(value);
}

std::string check(const Param& param, const ParamValue& value)
{
    if (value.index() != param.initial.index()) return "tipo equivocado";
    if (!param.choices.empty())
    {
        const std::string text = toText(value);
        if (std::find(param.choices.begin(), param.choices.end(), text) != param.choices.end()) return {};
        std::string list;
        for (const std::string& choice : param.choices) list += (list.empty() ? "" : ", ") + choice;
        return "se esperaba uno de estos: " + list;
    }
    double wanted = 0.0;
    if (const int* whole = std::get_if<int>(&value)) wanted = *whole;
    else if (const float* real = std::get_if<float>(&value)) wanted = *real;
    else return {};
    if (!std::isfinite(wanted)) return "no es un número";
    // The limits as the type of the option holds them: 0.1 as a double is not 0.1f.
    const bool real = std::holds_alternative<float>(value);
    const double low = real ? static_cast<float>(param.min) : param.min;
    const double high = real ? static_cast<float>(param.max) : param.max;
    if (param.min != param.max && (wanted < low || wanted > high))
        return "se esperaba un número entre " + number(param.min) + " y " + number(param.max);
    return {};
}

std::optional<ParamValue> parseValue(const Param& param, const std::string& text, std::string& error)
{
    std::optional<ParamValue> value;
    if (std::holds_alternative<bool>(param.initial))
    {
        if (text == "true" || text == "1") value = true;
        if (text == "false" || text == "0") value = false;
        if (!value) error = "se esperaba true o false";
    }
    else if (std::holds_alternative<int>(param.initial))
    {
        if (const std::optional<int> whole = parseNumber<int>(text)) value = *whole;
        else error = "se esperaba un número entero";
    }
    else if (std::holds_alternative<float>(param.initial))
    {
        if (const std::optional<float> real = parseNumber<float>(text)) value = *real;
        else error = "se esperaba un número";
    }
    else value = text;
    if (!value) return {};
    error = check(param, *value);
    if (!error.empty()) return {};
    return value;
}

bool applyToggle(const std::vector<Param>& params, const std::string& text)
{
    const size_t equals = text.find('=');
    const std::string name = text.substr(0, equals);
    for (const Param& param : params)
    {
        if (name != param.id && (param.alias.empty() || name != param.alias)) continue;
        if (equals != std::string::npos)
        {
            std::string error;
            const std::optional<ParamValue> value = parseValue(param, text.substr(equals + 1), error);
            if (value) param.set(*value);
            return value.has_value();
        }
        const ParamValue now = param.get();
        if (const bool* flag = std::get_if<bool>(&now))
        {
            param.set(!*flag);
            return true;
        }
        if (param.choices.empty()) return false;
        const auto at = std::find(param.choices.begin(), param.choices.end(), toText(now));
        param.set(at == param.choices.end() || at + 1 == param.choices.end() ? param.choices.front() : *(at + 1));
        return true;
    }
    return false;
}

ParamTexts readSections(const std::string& json)
{
    // Editors on Windows may leave a mark at the start.
    const std::string text = json.rfind("\xEF\xBB\xBF", 0) == 0 ? json.substr(3) : json;
    ParamTexts values;
    Reader reader(text);
    reader.expect('{');
    if (!reader.take('}'))
    {
        do
        {
            const std::string section = reader.quoted();
            reader.expect(':');
            reader.expect('{');
            if (reader.take('}')) continue;
            do
            {
                const std::string key = reader.quoted();
                reader.expect(':');
                values[section + "." + key] = reader.value();
            } while (reader.take(','));
            reader.expect('}');
        } while (reader.take(','));
        reader.expect('}');
    }
    reader.end();
    return values;
}

std::string writeSections(const ParamTexts& values, const std::function<bool(const std::string& id)>& quoted)
{
    std::string text = "{", section;
    bool first = true;
    for (const auto& [id, value] : values)
    {
        const size_t dot = id.find('.');
        if (dot == std::string::npos) throw std::runtime_error("an option without a section: " + id);
        if (id.compare(0, dot, section) != 0 || section.size() != dot || first)
        {
            if (!first) text += "\n    },";
            section = id.substr(0, dot);
            text += "\n    \"" + section + "\": {";
            first = false;
        }
        else text += ",";
        text += "\n        \"" + id.substr(dot + 1) + "\": ";
        if (!quoted(id)) text += value;
        else
        {
            text += '"';
            for (const char c : value)
            {
                if (c == '"' || c == '\\') text += '\\';
                text += c;
            }
            text += '"';
        }
    }
    return text + (first ? "}\n" : "\n    }\n}\n");
}

} // namespace render
