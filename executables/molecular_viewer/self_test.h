#ifndef MOLECULAR_VIEWER_SELF_TEST_H
#define MOLECULAR_VIEWER_SELF_TEST_H

#include "app.h"

namespace viewer
{

/** A version that cannot start, to check that the previous one comes back. */
Version brokenVersion();

/**
 * Unattended checks of the viewer, with the scene of --config. Run it with tools/molecular_viewer/check.py.
 *
 *   --self-test <folder>   where it writes results.csv and the pictures
 *   --ref <folder>         <version>.bmp of the separate programs, 1024 x 1024, at --pose
 *   --pose <n>             checkpoint of the scene (195)
 *   --only <a,b>           versions to check (all the available ones)
 *   --resizes <n>          changes of size for each version (200)
 *
 * @return 0 if every check passed.
 */
int selfTest(App& app, const char* folder, int argc, char** argv);

}  // namespace viewer

#endif
