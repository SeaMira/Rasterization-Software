#include "doctest/doctest.h"

#include <stdexcept>

#include "../executables/molecular_viewer/phone/message.h"
#include "../executables/molecular_viewer/phone/tailscale.h"

using namespace viewer;

TEST_CASE("a message is one flat JSON object")
{
    const Message message = parseMessage(R"( {"type":"set", "id":"camera.fov","value":45.5 , "on":true,"text":"a\"\\\n\u00e1"} )");
    CHECK(message.at("type") == "set");
    CHECK(message.at("value") == "45.5");
    CHECK(message.at("on") == "true");
    CHECK(message.at("text") == "a\"\\\n\xC3\xA1");
    CHECK(parseMessage("{}").empty());
}

TEST_CASE("anything else is refused")
{
    for (const char* text : {"", "{", "[]", "{\"a\":[1]}", "{\"a\":{}}", "{\"a\":1}x", "{\"a\":1,}", "{\"a\" 1}", "{\"a\":null}", "{\"a\":nan}",
                             "{\"a\":inf}", "{\"a\":1e999}", "{\"a\":\"\\x\"}", "{\"a\":\"\\ud800\"}", "{\"a\":\"\\u12\"}", "{\"a\":\"\n\"}", "{\"a\":\"b"})
    {
        CAPTURE(text);
        CHECK_THROWS_AS(parseMessage(text), std::runtime_error);
    }
    std::string many = "{\"a\":1";
    for (int i = 0; i < 40; ++i) many += ",\"k" + std::to_string(i) + "\":1";
    CHECK_THROWS(parseMessage(many + "}"));
}

TEST_CASE("numbers have a range")
{
    const Message message{{"x", "0.5"}, {"far", "7"}, {"text", "1x"}, {"nan", "nan"}, {"empty", ""}};
    CHECK(numberOf(message, "x", 0, 1) == 0.5);
    for (const char* key : {"far", "text", "nan", "empty", "missing"}) CHECK_THROWS(numberOf(message, key, 0, 1));
}

TEST_CASE("texts that go out are always valid")
{
    CHECK(jsonText("a\"b\\c\nd") == "\"a\\\"b\\\\c\\u000ad\"");
    CHECK(jsonText("\xC3\xA1tomo \xE2\x80\xA6") == "\"\xC3\xA1tomo \xE2\x80\xA6\"");
    CHECK(jsonText("mol\xE9" "cula") == "\"mol?cula\"");  // a file name of Windows, not UTF-8
    CHECK(jsonText("\xC3") == "\"?\"");
    CHECK(jsonText("\xED\xA0\x80") == "\"???\"");
    CHECK(parseMessage("{\"a\":" + jsonText("x\ty\"\\") + "}").at("a") == "x\ty\"\\");
}

TEST_CASE("secrets and limits")
{
    CHECK(sameSecret("abc", "abc"));
    CHECK_FALSE(sameSecret("abc", "abd"));
    CHECK_FALSE(sameSecret("abc", "ab"));
    CHECK_FALSE(sameSecret("", ""));  // no key given yet: nobody enters without one

    RateLimit limit(5.0, 3.0);
    int passed = 0;
    for (int i = 0; i < 10; ++i) passed += limit.allow(100.0);
    CHECK(passed == 3);
    CHECK_FALSE(limit.allow(100.1));
    CHECK(limit.allow(100.35));
    for (int i = 0; i < 10; ++i) passed += limit.allow(1000.0);
    CHECK(passed == 6);
}

TEST_CASE("what Tailscale answers")
{
    const std::string serve = R"({"TCP": {"443": {"HTTPS": true}, "8443": {"HTTPS": true}, "9000": {"TCPForward": "x"}},
        "Web": {"pc.net.ts.net:443": {"Handlers": {"/": {"Proxy": "http://127.0.0.1:1"}}},
                "pc.net.ts.net:8443": {"Handlers": {"/": {"Proxy": "http://127.0.0.1:2"}}}}})";
    CHECK(tailscale::targetOf(serve, 443) == "http://127.0.0.1:1");
    CHECK(tailscale::targetOf(serve, 8443) == "http://127.0.0.1:2");
    CHECK(tailscale::targetOf(serve, 9000) == "?");
    CHECK(tailscale::targetOf(serve, 43) == "");
    CHECK(tailscale::targetOf("{}", 8443) == "");
    CHECK(tailscale::ownName(R"({"Self": {"HostName": "pc", "DNSName": "pc.net.ts.net."}})") == "pc.net.ts.net");
    CHECK(tailscale::ownName("not connected") == "");
    CHECK(tailscale::ownAddress(R"({"Self": {"DNSName": "pc.", "TailscaleIPs": ["100.1.2.3", "fd7a::1"]}, "Peer": null})") == "100.1.2.3");
    CHECK(tailscale::ownAddress("not connected") == "");
}
