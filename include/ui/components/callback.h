#ifndef _CALLBACK_COMPONENT_H_
#define _CALLBACK_COMPONENT_H_

#include <functional>
#include <string>
#include <utility>

#include "ui/component.h"

/** @brief A section of the control panel whose widgets are drawn by a function. */
class CallbackComponent : public Component
{
public:
    CallbackComponent(std::string name, std::function<void()> draw)
        : Component(std::move(name)), m_draw(std::move(draw)) {}

    void render() override { m_draw(); }

private:
    std::function<void()> m_draw;
};

#endif // _CALLBACK_COMPONENT_H_
