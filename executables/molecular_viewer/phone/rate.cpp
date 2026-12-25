#include "rate.h"

#include <algorithm>
#include <utility>

namespace viewer
{

namespace
{

constexpr float kScales[] = {0.25f, 0.35f, 0.45f, 0.60f, 0.75f, 1.00f};
// Small atoms that move are the worst case for a video: with fewer bits per pixel they become stains, and a
// smaller image looks better.
constexpr double kBitsPerPixel = 0.10;

}  // namespace

void VideoRate::report(double now, const Report& report)
{
    const int all = report.received + report.lost;
    if (report.received <= 0)
    {
        // Nothing at all is a cut and not a slow network. If it goes on, it does count.
        if (report.lost > 0 && std::exchange(m_wasCut, true)) m_kbps = std::max(kLeast, m_kbps * 0.7);
        return;
    }
    m_wasCut = false;
    if (all < 10) return;
    const double part = static_cast<double>(report.lost) / all;
    // A few lost ones are normal in a Wi-Fi, and they come again when the browser asks.
    if (part > 0.10)
    {
        m_kbps *= 1.0 - 0.5 * std::min(part * 1.5, 1.0);
        m_holdUntil = now + 3.0;
        m_troubled = true;
    }
    else if (part < 0.07 && now >= m_holdUntil) m_kbps *= m_troubled ? 1.08 : 1.15;
    m_kbps = std::clamp(m_kbps, kLeast, kMost);
}

void VideoRate::estimate(double now, double kbps)
{
    if (now - m_windowStart > 1.5 || kbps >= m_sentKbps * 0.95) return;
    m_kbps = std::clamp(std::min(m_kbps, kbps * 0.95), kLeast, kMost);
    m_holdUntil = now + 1.0;
}

void VideoRate::sent(double now, size_t bytes)
{
    if (now - m_windowStart >= 1.0)
    {
        m_sentKbps = now - m_windowStart < 1.5 ? m_windowBits / 1000.0 / (now - m_windowStart) : 0.0;
        m_windowStart = now;
        m_windowBits = 0.0;
    }
    m_windowBits += static_cast<double>(bytes) * 8.0;
}

float VideoRate::scale(double now, double pixels)
{
    const auto largest = [&](double margin) {
        float best = kScales[0];
        for (const float scale : kScales)
            if (pixels * scale * scale * framesPerSecond() * kBitsPerPixel * margin <= m_kbps * 1000.0) best = scale;
        return best;
    };
    const float down = largest(0.85), up = largest(1.15);  // between both, it stays as it is
    if (m_scale == 0.0f) m_scale = largest(1.0);
    else if (down < m_scale) m_scale = down;
    else if (up > m_scale && now - m_scaleTime > 2.0) m_scale = up;
    else return m_scale;
    m_scaleTime = now;
    return m_scale;
}

}  // namespace viewer
