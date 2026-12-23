#include "render/param_widget.h"

#include <algorithm>

#include <imgui.h>
#include <misc/cpp/imgui_stdlib.h>

namespace render
{

namespace
{

bool choiceWidget(const Param& param, const char* label, std::string& value)
{
    const auto& labels = param.choiceLabels.empty() ? param.choices : param.choiceLabels;
    const auto at = std::find(param.choices.begin(), param.choices.end(), value);
    const char* now = at == param.choices.end() ? value.c_str() : labels[static_cast<size_t>(at - param.choices.begin())].c_str();
    bool changed = false;
    if (ImGui::BeginCombo(label, now))
    {
        for (size_t i = 0; i < param.choices.size(); ++i)
            if (ImGui::Selectable(labels[i].c_str(), param.choices[i] == value) && param.choices[i] != value)
            {
                value = param.choices[i];
                changed = true;
            }
        ImGui::EndCombo();
    }
    return changed;
}

} // namespace

std::optional<ParamValue> paramWidget(const Param& param, const ParamValue& shown)
{
    const std::string label = param.label + "###" + param.id;
    const bool enabled = !param.enabled || param.enabled();
    const bool limited = param.min != param.max;
    const ImGuiSliderFlags flags =
        ImGuiSliderFlags_AlwaysClamp | (param.logarithmic ? ImGuiSliderFlags_Logarithmic : ImGuiSliderFlags_None);
    ParamValue value = shown;
    bool changed = false;

    ImGui::BeginDisabled(!enabled);
    if (bool* flag = std::get_if<bool>(&value)) changed = ImGui::Checkbox(label.c_str(), flag);
    else if (int* whole = std::get_if<int>(&value))
    {
        // A slider over millions cannot reach a given number.
        if (limited && param.max - param.min <= 100000.0)
            changed = ImGui::SliderInt(label.c_str(), whole, static_cast<int>(param.min), static_cast<int>(param.max), "%d", flags);
        else
        {
            ImGui::InputInt(label.c_str(), whole, 0);
            changed = ImGui::IsItemDeactivatedAfterEdit();
        }
    }
    else if (float* real = std::get_if<float>(&value))
    {
        if (limited)
            changed = ImGui::SliderFloat(label.c_str(), real, static_cast<float>(param.min), static_cast<float>(param.max),
                                         param.logarithmic ? "%.4g" : "%.2f", flags);
        else
        {
            ImGui::InputFloat(label.c_str(), real, 0.0f, 0.0f, "%.3f");
            changed = ImGui::IsItemDeactivatedAfterEdit();
        }
    }
    else
    {
        std::string& text = std::get<std::string>(value);
        if (!param.choices.empty()) changed = choiceWidget(param, label.c_str(), text);
        else
        {
            ImGui::InputText(label.c_str(), &text);
            changed = ImGui::IsItemDeactivatedAfterEdit();
        }
    }
    ImGui::EndDisabled();
    if (!param.help.empty() && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled | ImGuiHoveredFlags_DelayShort))
        ImGui::SetTooltip("%s", param.help.c_str());

    if (!changed || !check(param, value).empty()) return {};
    return value;
}

void paramWidgets(const std::vector<Param>& params)
{
    for (const Param& param : params)
        if (const std::optional<ParamValue> value = paramWidget(param, param.get())) param.set(*value);
}

} // namespace render
