#ifndef MOLECULAR_VIEWER_NAVIGATOR_H
#define MOLECULAR_VIEWER_NAVIGATOR_H

#include <algorithm>
#include <vector>

#include <glm/glm.hpp>

#include "session.h"
#include "ux/camera.h"

namespace viewer
{

/**
 * Moves the camera with gestures, not with keys or windows: the mouse and the phone
 * make the same calls. Speeds follow the distance to the point of interest.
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
    /** Divides the distance to a point by @p factor, so that it looks that many times bigger. */
    void approach(float factor, const glm::vec3& towards);
    /** Flight: right, world up and forward, each -1..1. */
    void fly(const glm::vec3& direction, float seconds);

    /** Point the camera turns around, usually the surface under the pointer. */
    void setPivot(const glm::vec3& point) { m_pivot = point; }
    const glm::vec3& pivot() const { return m_pivot; }
    /** Point of the plane of the pivot, for the places where there is nothing. @p place: 0..1 from the top left corner. */
    glm::vec3 pointAt(glm::vec2 place, float aspect) const;

    /** Looks at a point from a distance; @p animate moves there in half a second. */
    void focus(const glm::vec3& point, float distance, bool animate = true);
    void focus(const SelectionInfo& what) { focus(what.center, std::max(what.radius * 10.0f, 3.0f)); }
    void fitAll(const Bounds& bounds, bool animate = true);
    /** Keeps the current view for goBack(). focus() and fitAll() already do it when they animate. */
    void remember();
    bool canGoBack() const { return !m_earlier.empty(); }
    /** Returns to the view before the last jump. */
    void goBack();
    /** Ends the animation where it is. */
    void stop() { m_time = 1.0f; }
    void setPose(const glm::vec3& position, const glm::vec3& target);
    /** Far plane that holds the scene. */
    void adaptTo(const Bounds& bounds);
    /** Advances the animation. True while it moves. */
    bool update(float seconds);

private:
    struct View { glm::vec3 position, target; };
    void moveTo(const View& view);
    void turn(float yaw, float pitch);
    float distance();

    Camera& m_camera;
    glm::vec3 m_pivot{0.0f};
    std::vector<View> m_earlier;
    float m_time = 1.0f;  ///< 0..1 of the animation
    glm::vec3 m_fromPosition{0.0f}, m_toPosition{0.0f}, m_fromTarget{0.0f}, m_toTarget{0.0f};
};

}  // namespace viewer

#endif
