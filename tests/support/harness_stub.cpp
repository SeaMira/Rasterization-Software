// The real harness needs SDL; the config loader only asks it which file to read.
#include <string>

#include "ux/harness/harness.h"

namespace harness
{
std::string configPath(const std::string& fallback) { return fallback; }
} // namespace harness
