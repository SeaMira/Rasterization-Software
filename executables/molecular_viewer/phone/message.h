#ifndef MOLECULAR_VIEWER_PHONE_MESSAGE_H
#define MOLECULAR_VIEWER_PHONE_MESSAGE_H

#include <map>
#include <string>

namespace viewer
{

/** A message of the phone: one JSON object without lists or objects inside, with every value as text. */
using Message = std::map<std::string, std::string>;

/** @throws std::runtime_error if the text is anything else. */
Message parseMessage(const std::string& json);

/** A number of a message. @throws std::runtime_error if it is missing, not finite or out of the range. */
double numberOf(const Message& message, const std::string& key, double min, double max);

/** The text between quotes, as JSON. What is not UTF-8 becomes '?': a browser would drop the connection. */
std::string jsonText(const std::string& text);

/** Same length and same bytes, taking the same time wherever they differ. */
bool sameSecret(const std::string& a, const std::string& b);

/** Lets through @p rate things per second, and up to @p burst at once. */
class RateLimit
{
public:
    RateLimit(double rate, double burst) : m_rate(rate), m_burst(burst), m_left(burst) {}
    /** @p now: seconds of any clock that does not go back. */
    bool allow(double now);

private:
    double m_rate, m_burst, m_left, m_last = -1.0;
};

}  // namespace viewer

#endif
