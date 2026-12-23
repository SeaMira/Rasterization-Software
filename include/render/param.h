#ifndef RENDER_PARAM_H
#define RENDER_PARAM_H

#include <functional>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

/**
 * @brief Options that describe themselves.
 *
 * An option is declared once, next to what it changes. The panels, the command line (--set and
 * --toggle), the files and any other way of changing it are made from that declaration, so a new
 * option needs nothing else. Nothing here knows of ImGui, OpenGL or CUDA.
 */
namespace render
{

using ParamValue = std::variant<bool, int, float, std::string>;

struct Param
{
    std::string id;       ///< Stable and in English: files and the command line use it.
    std::string label;    ///< What the user reads.
    std::string help;
    ParamValue initial;   ///< Its type is the type of the option.
    std::function<ParamValue()> get;
    std::function<void(const ParamValue&)> set;  ///< Only gets values that check() accepts.

    double min = 0.0, max = 0.0;       ///< Range of a number; none if they are equal.
    bool logarithmic = false;
    std::vector<std::string> choices;  ///< If not empty, the only texts it takes.
    std::vector<std::string> choiceLabels;  ///< What the user reads for each choice; empty: the choices.
    std::function<bool()> enabled;     ///< Empty: always.
    std::string alias;                 ///< Older name that --toggle still takes.
    bool slow = false;                 ///< It rebuilds something big: ask before applying.
    bool advanced = false;
};

/** The exact text of a value: parseValue() gives the same value back. */
std::string toText(const ParamValue& value);

/** The value written in a text, if the option can take it. @p error says why not. */
std::optional<ParamValue> parseValue(const Param& param, const std::string& text, std::string& error);

/** Empty if the option can take the value; if not, why. */
std::string check(const Param& param, const ParamValue& value);

/**
 * @brief The change that --toggle asks for: "name" flips a yes/no option or goes to the next
 *        choice, "name=value" sets it.
 * @return false if no option has that name or it cannot take the value.
 */
bool applyToggle(const std::vector<Param>& params, const std::string& text);

/** Options as text by "section.key", the order of a file does not matter. */
using ParamTexts = std::map<std::string, std::string>;

/**
 * @brief Reads {"section": {"key": value}}, the format of the scene configurations.
 * @throws std::runtime_error if the text is not that.
 */
ParamTexts readSections(const std::string& json);

/** @brief Writes it. Texts for which @p quoted is true go between quotes. */
std::string writeSections(const ParamTexts& values, const std::function<bool(const std::string& id)>& quoted);

} // namespace render

#endif // RENDER_PARAM_H
