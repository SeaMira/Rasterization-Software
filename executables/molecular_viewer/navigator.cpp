#include "navigator.h"

#include <algorithm>
#include <cmath>

namespace viewer
{

float Navigator::distance()
{
    return std::max(glm::distance(m_camera.getPosition(), m_pivot), 0.05f);
}

void Navigator::turn(float yaw, float pitch)
{
    m_camera.yaw += glm::degrees(yaw);
    m_camera.pitch = std::clamp(m_camera.pitch + glm::degrees(pitch), -89.0f, 89.0f);
    m_camera.update();
}

void Navigator::orbit(float yaw, float pitch)
{
    m_time = 1.0f;
    // The pivot keeps its coordinates in camera axes, so it does not move on the screen.
    const glm::vec3 offset = m_pivot - m_camera.getPosition();
    const glm::vec3 seen(glm::dot(offset, m_camera.getRight()), glm::dot(offset, m_camera.getUp()),
                         glm::dot(offset, m_camera.getFront()));
    turn(yaw, pitch);
    m_camera.SetPosition(m_pivot - (seen.x * m_camera.getRight() + seen.y * m_camera.getUp() +
                                    seen.z * m_camera.getFront()));
}

void Navigator::look(float yaw, float pitch)
{
    m_time = 1.0f;
    turn(yaw, pitch);
}

void Navigator::pan(float right, float up)
{
    m_time = 1.0f;
    const float depth = std::max(glm::dot(m_pivot - m_camera.getPosition(), m_camera.getFront()), 0.05f);
    const float height = 2.0f * depth * std::tan(glm::radians(m_camera.getFov()) * 0.5f);
    m_camera.SetPosition(m_camera.getPosition() -
                         height * (right * m_camera.getRight() + up * m_camera.getUp()));
}

void Navigator::zoom(float steps, const glm::vec3& towards)
{
    approach(std::pow(1.0f / 0.85f, steps), towards);
}

void Navigator::approach(float factor, const glm::vec3& towards)
{
    m_time = 1.0f;
    const glm::vec3 offset = towards - m_camera.getPosition();
    const float length = glm::length(offset);
    if (length < 1e-4f) return;
    // A part of the way, so it slows down near the surface.
    const float next = std::max(length / factor, 0.2f);
    m_camera.SetPosition(towards - offset * (next / length));
}

void Navigator::fly(const glm::vec3& direction, float seconds)
{
    if (direction == glm::vec3(0.0f)) return;
    m_time = 1.0f;
    const glm::vec3 move = direction.x * m_camera.getRight() + glm::vec3(0.0f, direction.y, 0.0f) +
                           direction.z * m_camera.getFront();
    const float speed = flySpeed * std::max(distance(), 2.0f);
    m_camera.SetPosition(m_camera.getPosition() + move * speed * std::min(seconds, 0.1f));
}

glm::vec3 Navigator::pointAt(glm::vec2 place, float aspect) const
{
    const float top = std::tan(glm::radians(m_camera.getFov()) * 0.5f);
    const float x = (2.0f * place.x - 1.0f) * top * aspect, y = (1.0f - 2.0f * place.y) * top;
    const float depth = std::max(glm::dot(m_pivot - m_camera.getPosition(), m_camera.getFront()), 0.5f);
    return m_camera.getPosition() + depth * (m_camera.getFront() + x * m_camera.getRight() + y * m_camera.getUp());
}

void Navigator::setPose(const glm::vec3& position, const glm::vec3& target)
{
    m_time = 1.0f;
    m_camera.SetPosition(position);
    if (glm::distance(position, target) > 1e-6f) m_camera.lookAtTarget(target);
    m_pivot = target;
}

void Navigator::focus(const glm::vec3& point, float away, bool animate)
{
    const glm::vec3 destination = point - m_camera.getFront() * away;
    if (!animate)
    {
        setPose(destination, point);
        return;
    }
    remember();
    moveTo({destination, point});
}

void Navigator::moveTo(const View& view)
{
    m_fromPosition = m_camera.getPosition();
    m_fromTarget = m_fromPosition + m_camera.getFront() * std::max(glm::distance(view.target, m_fromPosition), 1e-3f);
    m_toPosition = view.position;
    m_toTarget = view.target;
    m_time = 0.0f;
}

void Navigator::remember()
{
    const glm::vec3 position = m_camera.getPosition();
    m_earlier.push_back({position, position + m_camera.getFront() * std::max(glm::distance(m_pivot, position), 1.0f)});
    if (m_earlier.size() > 50) m_earlier.erase(m_earlier.begin());
}

void Navigator::goBack()
{
    if (m_earlier.empty()) return;
    const View view = m_earlier.back();
    m_earlier.pop_back();
    moveTo(view);
}

void Navigator::fitAll(const Bounds& bounds, bool animate)
{
    const float top = std::tan(glm::radians(m_camera.getFov()) * 0.5f);
    const float aspect = std::min(1.0f, m_camera.SCR_WIDTH / std::max(m_camera.SCR_HEIGHT, 1.0f));
    focus(bounds.center, bounds.radius / std::sin(std::atan(top * aspect)), animate);
}

void Navigator::adaptTo(const Bounds& bounds)
{
    // The value of the separate programs, unless the scene is longer than that.
    m_camera.setFar(std::max(1000.0f, bounds.radius * 12.0f));
}

bool Navigator::update(float seconds)
{
    if (m_time >= 1.0f) return false;
    m_time = std::min(1.0f, m_time + seconds / 0.5f);
    const float t = m_time * m_time * (3.0f - 2.0f * m_time);
    m_camera.SetPosition(glm::mix(m_fromPosition, m_toPosition, t));
    m_camera.lookAtTarget(glm::mix(m_fromTarget, m_toTarget, t));
    m_pivot = m_toTarget;
    return true;
}

}  // namespace viewer
