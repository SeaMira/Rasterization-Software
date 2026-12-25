#ifndef MOLECULAR_VIEWER_PHONE_TAILSCALE_H
#define MOLECULAR_VIEWER_PHONE_TAILSCALE_H

#include <string>

namespace viewer
{

/**
 * Publishes a local port with HTTPS for the devices of the user's own Tailscale network, and for nobody else.
 * It never touches what is published on another port. Every call runs the program of Tailscale and may take seconds.
 */
namespace tailscale
{

struct Place
{
    std::string page;     ///< "https://name:port"
    std::string address;  ///< Of this computer in that network, as numbers.
};

/** @throws std::runtime_error, with the reason in Spanish. */
Place publish(int localPort, int publicPort);

/** Removes what publish() did, if it is still there. */
void withdraw(int localPort, int publicPort);

/**
 * What `tailscale serve status --json` says of a port: where it leads, or empty if nothing is published there.
 * Separate to test it.
 */
std::string targetOf(const std::string& statusJson, int publicPort);

/** Name of this computer in `tailscale status --json`, without the last dot; empty if there is none. */
std::string ownName(const std::string& statusJson);

/** First address of this computer in the same text; empty if there is none. */
std::string ownAddress(const std::string& statusJson);

}  // namespace tailscale

}  // namespace viewer

#endif
