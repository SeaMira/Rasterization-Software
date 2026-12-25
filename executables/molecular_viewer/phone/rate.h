#ifndef MOLECULAR_VIEWER_PHONE_RATE_H
#define MOLECULAR_VIEWER_PHONE_RATE_H

#include <cstddef>

namespace viewer
{

/**
 * Decides how many bits the video may use, and with them its size. Goes down at once when packets are lost and up
 * little by little. Knows nothing of the network or of the card: it gets reports and the time.
 */
class VideoRate
{
public:
    /** What the phone counted since its last report. */
    struct Report
    {
        int received = 0;  ///< Packets.
        int lost = 0;      ///< Packets that did not come, or had to be asked for again.
    };

    /** @p now: seconds of any clock that does not go back. */
    void report(double now, const Report& report);
    /**
     * The browser estimates how much fits, from the delay between packets. It never says more than a little above
     * what it gets, and with a still scene it gets nothing: only an estimate below what was sent means something.
     */
    void estimate(double now, double kbps);
    /** Something was sent. */
    void sent(double now, size_t bytes);

    int kbps() const { return static_cast<int>(m_kbps); }
    /** Part of the complete size, 0..1, for an image of @p pixels. */
    float scale(double now, double pixels);
    int framesPerSecond() const { return m_kbps < 1200.0 ? 30 : 60; }

    static constexpr double kLeast = 400.0, kMost = 30000.0;

private:
    double m_kbps = 5000.0;
    double m_windowStart = 0.0, m_windowBits = 0.0, m_sentKbps = 0.0;  ///< Of the last second.
    double m_holdUntil = -100.0;  ///< Does not go up before.
    bool m_wasCut = false, m_troubled = false;
    float m_scale = 0.0f;
    double m_scaleTime = -100.0;
};

}  // namespace viewer

#endif
