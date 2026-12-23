#include "doctest/doctest.h"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#include "render/param.h"

using render::Param;
using render::ParamValue;

namespace
{

template <class T>
Param option(const std::string& id, T& value)
{
    Param param{id, id, "", ParamValue(value)};
    param.get = [&value] { return ParamValue(value); };
    param.set = [&value](const ParamValue& v) { value = std::get<T>(v); };
    return param;
}

bool takes(const Param& param, const std::string& text)
{
    std::string error;
    const bool taken = render::parseValue(param, text, error).has_value();
    CHECK(taken == error.empty());
    return taken;
}

} // namespace

TEST_CASE("the text of a value reads back as the same value")
{
    std::string error;
    float real = 0.0f;
    const Param param = option("a.real", real);
    for (const float value : {0.1f, 1.0f / 3.0f, 1e-10f, -2.5e20f, 0.0f, std::nextafter(1.0f, 2.0f), 123456.789f})
        CHECK(std::get<float>(*render::parseValue(param, render::toText(value), error)) == value);
    int whole = 0;
    CHECK(std::get<int>(*render::parseValue(option("a.whole", whole), render::toText(std::numeric_limits<int>::min()), error)) ==
          std::numeric_limits<int>::min());
}

TEST_CASE("values that are not of the option are rejected")
{
    int whole = 1;
    Param count = option("a.count", whole);
    count.min = 1;
    count.max = 64;
    CHECK(takes(count, "1"));
    CHECK(takes(count, "64"));
    for (const char* text : {"0", "65", "", "3.5", "3 ", "x", "99999999999", "true"}) CHECK_FALSE(takes(count, text));

    float real = 1.0f;
    Param radius = option("a.radius", real);
    radius.min = 0.1;
    radius.max = 20.0;
    CHECK(takes(radius, "0.1"));  // the float next to 0.1 is not the double 0.1
    CHECK(takes(radius, "20"));
    for (const char* text : {"0.09", "20.1", "nan", "inf", "1,5"}) CHECK_FALSE(takes(radius, text));

    bool flag = false;
    CHECK(takes(option("a.flag", flag), "true"));
    CHECK_FALSE(takes(option("a.flag", flag), "yes"));

    std::string word = "bvh";
    Param choice = option("a.choice", word);
    choice.choices = {"bvh", "octree"};
    CHECK(takes(choice, "octree"));
    CHECK_FALSE(takes(choice, "Octree"));
}

TEST_CASE("--toggle flips, goes to the next choice or sets")
{
    bool flag = false;
    std::string word = "none";
    float real = 1.0f;
    Param choice = option("occlusion_method", word);
    choice.choices = {"none", "hiz"};
    choice.alias = "occlusion";
    const std::vector<Param> params{option("cuda_graph", flag), choice, option("threshold", real)};

    CHECK(render::applyToggle(params, "cuda_graph"));
    CHECK(flag);
    CHECK(render::applyToggle(params, "cuda_graph=false"));
    CHECK_FALSE(flag);
    CHECK(render::applyToggle(params, "occlusion=hiz"));
    CHECK(word == "hiz");
    CHECK(render::applyToggle(params, "occlusion_method"));
    CHECK(word == "none");
    CHECK_FALSE(render::applyToggle(params, "occlusion=other"));
    CHECK(word == "none");
    CHECK_FALSE(render::applyToggle(params, "threshold"));  // a number has no next value
    CHECK_FALSE(render::applyToggle(params, "unknown"));
}

TEST_CASE("a file of sections is written and read back")
{
    const render::ParamTexts values{{"scene.copies_x", "2"}, {"scene.file", "a \"b\" C:\\x.pdb"}, {"view.outlines", "true"},
                                    {"viewer.version", "ooc"}};
    const std::string text =
        render::writeSections(values, [](const std::string& id) { return id == "scene.file" || id == "viewer.version"; });
    CHECK(render::readSections(text) == values);
    CHECK(render::readSections(render::writeSections({}, [](const std::string&) { return false; })).empty());
    CHECK(render::readSections("\xEF\xBB\xBF{ \"a\": {}, \"b\": {\"c\": -1.5e3} }") == render::ParamTexts{{"b.c", "-1.5e3"}});
}

TEST_CASE("a broken file says the line")
{
    for (const char* text : {"", "{", "[]", "{\"a\": 1}", "{\"a\": {\"b\": }}", "{\"a\": {\"b\": 1}} x", "{\"a\": {\"b\": \"c}}"})
        CHECK_THROWS_AS(render::readSections(text), std::runtime_error);
    try
    {
        render::readSections("{\n\"a\": {\n\"b\" 1}}");
        FAIL("it must throw");
    }
    catch (const std::runtime_error& e)
    {
        CHECK(std::string(e.what()).find("3") != std::string::npos);
    }
}
