#ifndef RENDER_PARAM_WIDGET_H
#define RENDER_PARAM_WIDGET_H

#include <optional>
#include <vector>

#include "render/param.h"

namespace render
{

/**
 * @brief The ImGui control of an option, showing @p shown.
 * @return the new value in the frames in which the user changes it. Always one that check() accepts.
 */
std::optional<ParamValue> paramWidget(const Param& param, const ParamValue& shown);

/** @brief The controls of several options, which change them at once. */
void paramWidgets(const std::vector<Param>& params);

} // namespace render

#endif // RENDER_PARAM_WIDGET_H
