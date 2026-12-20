#include "outofcore/color_table.h"

#include <unordered_map>

namespace ooc {

ColorTable makeColorTable(const uint32_t* colors, std::size_t count)
{
    ColorTable table;
    if (!colors || count == 0) return table;
    table.palette.reserve(256);
    table.index.resize(count);

    std::unordered_map<uint32_t, uint8_t> entries;
    uint32_t last = ~colors[0];
    uint8_t lastIndex = 0;
    for (std::size_t i = 0; i < count; i++) {
        const uint32_t color = colors[i];
        if (color != last) {
            const uint32_t rgb = color & 0x00FFFFFFu;
            auto it = entries.find(rgb);
            if (it == entries.end()) {
                if (table.palette.size() == 256) {
                    table.exact = false;
                    break;
                }
                it = entries.emplace(rgb, static_cast<uint8_t>(table.palette.size())).first;
                table.palette.push_back(rgb);
            }
            last = color;
            lastIndex = it->second;
        }
        table.index[i] = lastIndex;
    }
    if (!table.exact) {
        table.palette.resize(256);
        for (uint32_t i = 0; i < 256; i++)
            table.palette[i] = (i >> 5) * 255 / 7 | ((i >> 2) & 7u) * 255 / 7 << 8 | (i & 3u) * 85 << 16;
        for (std::size_t i = 0; i < count; i++) {
            const uint32_t r = colors[i] & 0xFFu, g = (colors[i] >> 8) & 0xFFu, b = (colors[i] >> 16) & 0xFFu;
            table.index[i] = static_cast<uint8_t>(((r * 7 + 127) / 255) << 5 | ((g * 7 + 127) / 255) << 2 | (b * 3 + 127) / 255);
        }
    }
    table.palette.resize(256, 0u);
    return table;
}

} // namespace ooc
