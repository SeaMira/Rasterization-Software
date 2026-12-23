#include <algorithm>
#include "ux/cinematic/camera_controlled_movement.h"


void CameraControlledPath::addCheckpoint(const glm::vec3& pos, const glm::vec3& tgt) 
{
    m_checkpoints.emplace_back(pos, tgt);
}

void CameraControlledPath::reset() 
{
    m_progress = 0.0f;
    m_currentIndex = 0;
}

void CameraControlledPath::update() 
{
    if (m_checkpoints.size() < 2) return;

    m_progress += m_input->deltaTime * m_speed;
    if (m_progress > 1.0f) 
    {
        m_progress = 0.0f;
        m_currentIndex++;
        if (m_currentIndex >= m_checkpoints.size() - 1) 
        {
            m_currentIndex = 0; // Reiniciar ciclo para benchmarks
        }
    }

    place(m_currentIndex, m_progress);
}

void CameraControlledPath::place(int index, float progress)
{
    if (m_curve)
    {
        const CurvePose pose = m_curve(static_cast<double>(index) + progress);
        m_camera->SetPosition(pose.position);
        m_camera->lookAtTarget(pose.target);
        if (pose.fovY > 0.0f) m_camera->setFov(pose.fovY);
        m_mdFrame = pose.mdFrame;
        return;
    }
    // Interpolación de posición (LERP)
    const Checkpoint& start = m_checkpoints[index];
    const Checkpoint& end = m_checkpoints[index + 1];
    m_camera->SetPosition(glm::mix(start.position, end.position, progress));
    m_camera->lookAtTarget(glm::mix(start.target, end.target, progress));
}

void CameraControlledPath::nextCheckpoint()
{
    if (m_checkpoints.size() < 2) return;
    m_progress = 0.0f;
    if (m_currentIndex < m_checkpoints.size() - 1) 
    {
        m_currentIndex++;
        if (m_currentIndex == m_checkpoints.size() - 1) place(m_currentIndex - 1, 1.0f);
        else place(m_currentIndex, 0.0f);
    }
}

void CameraControlledPath::setCheckpoint(int checkpoint_id)
{
    if (m_checkpoints.size() < 2) return;
    m_progress = 0.0f;
    if (checkpoint_id < m_checkpoints.size() - 1 && checkpoint_id >= 0) 
    {
        m_currentIndex = checkpoint_id;
        place(m_currentIndex, 0.0f);
    }
}

void CameraControlledPath::setPose(int index, float progress)
{
    if (m_checkpoints.size() < 2) return;
    m_currentIndex = std::clamp(index, 0, static_cast<int>(m_checkpoints.size()) - 2);
    m_progress = progress;
    place(m_currentIndex, m_progress);
}

void CameraControlledPath::lastCheckpoint()
{
    if (m_checkpoints.size() < 2) return;
    m_progress = 0.0f;
    if (m_currentIndex > 0) 
    {
        m_currentIndex--;
        place(m_currentIndex, 0.0f);
    }
}


glm::vec3 CameraControlledPath::getPosition() const { return m_camera->getPosition(); }
glm::vec3 CameraControlledPath::getTarget() const { return m_checkpoints[m_currentIndex].target; }

void CameraControlledPath::setSpeed(float newSpeed) { m_speed = newSpeed; }
float CameraControlledPath::getSpeed() const { return m_speed; }

int CameraControlledPath::getCurrentIndex() const { return m_currentIndex; }
