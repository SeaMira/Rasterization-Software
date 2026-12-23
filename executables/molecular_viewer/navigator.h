#ifndef MOLECULAR_VIEWER_NAVIGATOR_H
#define MOLECULAR_VIEWER_NAVIGATOR_H

#include <glm/glm.hpp>

#include "session.h"
#include "ux/camera.h"

namespace viewer
{

/**
 * Moves the camera with gestures, not with keys or windows: the mouse uses it now and the
 * phone can make the same calls later. Speeds follow the distance to the point of interest.
 */
class Navigator
{
public:
    explicit Navigator(Camera& camera) : m_camera(camera) {}

    bool flying = false;    ///< Drag turns the head instead of going around the pivot.
    float flySpeed = 1.0f;  ///< Factor of the automatic speed.

    /** Turns around the pivot, which keeps its place on the screen. Radians. */
    void orbit(float yaw, float pitch);
    /** Turns the head; the camera stays where it is. Radians. */
    void look(float yaw, float pitch);
    /** Drags the scene with the pivot under the pointer. Fractions of the image height. */
    void pan(float right, float up);
    /** Goes towards (> 0) or away from a point; 1 is a notch of the wheel. */
    void zoom(float steps, const glm::vec3& towards);
    /** Flight: right, world up and forward, each -1..1. */
    void fly(const glm::vec3& direction, float seconds);

    /** Point the camera turns around, usually the surface under the pointer. */
    void setPivot(const glm::vec3& point) { m_pivot = point; }
    const glm::vec3& pivot() const { return m_pivot; }

    /** Looks at a point from a distance; @p animate moves there in half a second. */
    void focus(const glm::vec3& point, float distance, bool animate = true);
    void fitAll(const Bounds& bounds, bool animate = true);
    void setPose(const glm::vec3& position, const glm::vec3& target);
    /** Far plane that holds the scene. */
    void adaptTo(const Bounds& bounds);
    /** Advances the animation. True while it moves. */
    bool update(float seconds);

private:
    void turn(float yaw, float pitch);
    float distance();

    Camera& m_camera;
    glm::vec3 m_pivot{0.0f};
    float m_time = 1.0f;  ///< 0..1 of the animation
    glm::vec3 m_fromPosition{0.0f}, m_toPosition{0.0f}, m_fromTarget{0.0f}, m_toTarget{0.0f};
};

}  // namespace viewer

#endif
