// The part of the video of the phone that decides how many bits to use.

#include <doctest/doctest.h>

#include "../executables/molecular_viewer/phone/rate.h"

using viewer::VideoRate;

namespace
{

/** Reports twice each second, as the page does. */
void pass(VideoRate& rate, double& time, double seconds, VideoRate::Report report)
{
    for (const double end = time + seconds; time < end; time += 0.5) rate.report(time, report);
}

constexpr double kPhone = 1080.0 * 2400.0;

}  // namespace

TEST_CASE("without losses it goes up to the limit, with the complete size")
{
    VideoRate rate;
    double time = 100.0;
    CHECK(rate.scale(time, kPhone) < 1.0f);
    pass(rate, time, 20.0, {500, 0});
    CHECK(rate.kbps() == static_cast<int>(VideoRate::kMost));
    CHECK(rate.scale(time, kPhone) == 1.0f);
    CHECK(rate.framesPerSecond() == 60);
}

TEST_CASE("losses bring it down at once and never under the least")
{
    VideoRate rate;
    double time = 100.0;
    const int before = rate.kbps();
    rate.report(time, {80, 20});
    CHECK(rate.kbps() < before * 0.9);
    pass(rate, time, 60.0, {50, 50});
    CHECK(rate.kbps() == static_cast<int>(VideoRate::kLeast));
    CHECK(rate.scale(time, kPhone) < 0.3f);
    CHECK(rate.framesPerSecond() == 30);
    pass(rate, time, 120.0, {500, 0});
    CHECK(rate.kbps() == static_cast<int>(VideoRate::kMost));
}

TEST_CASE("a few losses do not keep it down")
{
    VideoRate rate;
    double time = 100.0;
    pass(rate, time, 30.0, {96, 4});
    CHECK(rate.kbps() == static_cast<int>(VideoRate::kMost));
}

TEST_CASE("one short cut and a still scene change nothing")
{
    VideoRate rate;
    const int before = rate.kbps();
    rate.report(100.0, {0, 300});
    CHECK(rate.kbps() == before);
    for (int i = 0; i < 50; ++i) rate.report(101.0 + i, {0, 0});
    CHECK(rate.kbps() == before);
    rate.report(200.0, {0, 300});
    rate.report(200.5, {0, 300});
    CHECK(rate.kbps() < before);
}

TEST_CASE("an estimate only counts if more than that was sent")
{
    VideoRate rate;
    const int before = rate.kbps();
    rate.estimate(100.0, 900.0);  // nothing was sent
    CHECK(rate.kbps() == before);
    double time = 100.0;
    for (; time < 103.0; time += 0.01) rate.sent(time, 5000);  // 4000 kb/s
    rate.estimate(time, 6000.0);
    CHECK(rate.kbps() == before);
    rate.estimate(time, 2000.0);
    CHECK(rate.kbps() == 1900);
    rate.estimate(time + 10.0, 500.0);  // it has been still since then
    CHECK(rate.kbps() == 1900);
}

TEST_CASE("the size does not jump with every small change")
{
    VideoRate rate;
    double time = 100.0;
    int changes = 0;
    float last = rate.scale(time, kPhone);
    for (int i = 0; i < 200; ++i, time += 0.5)
    {
        rate.report(time, i % 12 == 0 ? VideoRate::Report{85, 15} : VideoRate::Report{100, 0});
        const float now = rate.scale(time, kPhone);
        changes += now != last;
        last = now;
    }
    CHECK(changes < 12);
}
