#include "scene/style.h"

#include <algorithm>
#include <array>
#include <stdexcept>

#include "utils/math_defines.h"

namespace scene
{

namespace
{

constexpr uint32_t pack(uint32_t rgb)
{
    const uint32_t r = (rgb >> 16) & 0xFF;
    const uint32_t g = (rgb >> 8) & 0xFF;
    const uint32_t b = rgb & 0xFF;
    return 0xFF000000u | (b << 16) | (g << 8) | r;
}

constexpr uint32_t UNKNOWN_COLOR = 0xFF808080u;

// Jmol element colors (0xRRGGBB) for atomic numbers 1..109.
constexpr std::array<uint32_t, 109> JMOL_RGB = {
    0xFFFFFF, 0xD9FFFF, 0xCC80FF, 0xC2FF00, 0xFFB5B5, 0x909090, 0x3050F8, 0xFF0D0D, 0x90E050, 0xB3E3F5,
    0xAB5CF2, 0x8AFF00, 0xBFA6A6, 0xF0C8A0, 0xFF8000, 0xFFFF30, 0x1FF01F, 0x80D1E3, 0x8F40D4, 0x3DFF00,
    0xE6E6E6, 0xBFC2C7, 0xA6A6AB, 0x8A99C7, 0x9C7AC7, 0xE06633, 0xF090A0, 0x50D050, 0xC88033, 0x7D80B0,
    0xC28F8F, 0x668F8F, 0xBD80E3, 0xFFA100, 0xA62929, 0x5CB8D1, 0x702EB0, 0x00FF00, 0x94FFFF, 0x94E0E0,
    0x73C2C9, 0x54B5B5, 0x3B9E9E, 0x248F8F, 0x0A7D8C, 0x006985, 0xC0C0C0, 0xFFD98F, 0xA67573, 0x668080,
    0x9E63B5, 0xD47A00, 0x940094, 0x429EB0, 0x57178F, 0x00C900, 0x70D4FF, 0xFFFFC7, 0xD9FFC7, 0xC7FFC7,
    0xA3FFC7, 0x8FFFC7, 0x61FFC7, 0x45FFC7, 0x30FFC7, 0x1FFFC7, 0x00FF9C, 0x00E675, 0x00D452, 0x00BF38,
    0x00AB24, 0x4DC2FF, 0x4DA6FF, 0x2194D6, 0x267DAB, 0x266696, 0x175487, 0xD0D0E0, 0xFFD123, 0xB8B8D0,
    0xA6544D, 0x575961, 0x9E4FB5, 0xAB5C00, 0x754F45, 0x428296, 0x420066, 0x007D00, 0x70ABFA, 0x00BAFF,
    0x00A1FF, 0x008FFF, 0x0080FF, 0x006BFF, 0x545CF2, 0x785CE3, 0x8A4FE3, 0xA136D4, 0xB31FD4, 0xB31FBA,
    0xB30DA6, 0xBD0D87, 0xC70066, 0xCC0059, 0xD1004F, 0xD90045, 0xE00038, 0xE6002E, 0xEB0026,
};

} // namespace

ColorMode parseColorMode(const std::string& name)
{
    if (name == "uniform") return ColorMode::Uniform;
    if (name == "cpk") return ColorMode::Cpk;
    throw std::runtime_error("Unknown color mode '" + name + "' (expected uniform or cpk)");
}

Representation parseRepresentation(const std::string& name)
{
    if (name == "default") return Representation::Default;
    if (name == "ball_and_stick") return Representation::BallAndStick;
    if (name == "space_filling") return Representation::SpaceFilling;
    if (name == "licorice") return Representation::Licorice;
    throw std::runtime_error("Unknown representation '" + name +
                             "' (expected default, ball_and_stick, space_filling or licorice)");
}

Style styleFrom(const ViewSettings& view)
{
    return {parseColorMode(view.colorMode), parseRepresentation(view.representation)};
}

uint32_t cpkColor(uint8_t atomicNumber)
{
    if (atomicNumber == 0 || atomicNumber > JMOL_RGB.size()) return UNKNOWN_COLOR;
    return pack(JMOL_RGB[atomicNumber - 1]);
}

float vanDerWaalsRadius(uint8_t atomicNumber)
{
    return SymbolRadius[atomicNumber < SymbolRadius.size() ? atomicNumber : 0];
}

SceneData applyStyle(const SceneData& original, const Style& style)
{
    SceneData styled = original;

    // Atoms the loader could not identify (synthetic scenes) have no element: the vector
    // is empty or shorter than the spheres, and the missing ones count as unknown.
    auto elementOf = [&](size_t i) -> uint8_t {
        return i < original.atomicNumbers.size() ? original.atomicNumbers[i] : uint8_t(0);
    };

    switch (style.representation)
    {
    case Representation::Default:
        break;
    case Representation::SpaceFilling:
        for (size_t i = 0; i < styled.spheres.size(); i++)
            styled.spheres[i].w = vanDerWaalsRadius(elementOf(i));
        styled.cylinders.clear();
        break;
    case Representation::BallAndStick:
        for (size_t i = 0; i < styled.spheres.size(); i++)
            styled.spheres[i].w = BALL_AND_STICK_SCALE * vanDerWaalsRadius(elementOf(i));
        // A stick wider than half of its balls would hide them.
        for (CylinderIndex& bond : styled.cylinders)
        {
            if (bond.sphereIndexA >= styled.spheres.size() || bond.sphereIndexB >= styled.spheres.size()) continue;
            const float smallest = (std::min)(styled.spheres[bond.sphereIndexA].w, styled.spheres[bond.sphereIndexB].w);
            bond.radius = (std::min)(bond.radius, 0.5f * smallest);
        }
        break;
    case Representation::Licorice:
        if (!styled.cylinders.empty())
        {
            float radius = styled.cylinders.front().radius;
            for (const CylinderIndex& bond : styled.cylinders) radius = (std::min)(radius, bond.radius);
            for (CylinderIndex& bond : styled.cylinders) bond.radius = radius;
            for (glm::vec4& sphere : styled.spheres) sphere.w = radius;
        }
        break;
    }

    styled.colors.clear();
    if (style.colorMode == ColorMode::Cpk)
    {
        styled.colors.resize(styled.spheres.size());
        for (size_t i = 0; i < styled.colors.size(); i++) styled.colors[i] = cpkColor(elementOf(i));
    }
    return styled;
}

} // namespace scene
