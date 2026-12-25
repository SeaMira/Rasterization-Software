/**
 * @file pool_codec.cpp
 * @brief Writes blocks in the form of the compact pool.
 */

#include "outofcore/pool_codec.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>

namespace ooc {

namespace {

unsigned int bitsFor(uint32_t v)
{
    unsigned int bits = 0;
    for (; v; v >>= 1) bits++;
    return bits;
}

} // namespace

void AtomKinds::reset(OocAtomKind* storage)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    m_places.clear();
    m_kinds = storage;
    m_count = 0;
    m_warned = false;
}

uint32_t AtomKinds::count() const
{
    std::lock_guard<std::mutex> lock(m_mutex);
    return m_count;
}

uint32_t AtomKinds::find(float radius, uint8_t color)
{
    uint32_t radiusBits;
    std::memcpy(&radiusBits, &radius, sizeof(radiusBits));
    const uint64_t key = static_cast<uint64_t>(radiusBits) << 8 | color;

    std::lock_guard<std::mutex> lock(m_mutex);
    const auto known = m_places.find(key);
    if (known != m_places.end()) return known->second;
    if (m_count < OOC_MOST_ATOM_KINDS) {
        m_kinds[m_count] = {radius, color};
        m_places.emplace(key, m_count);
        return m_count++;
    }
    if (!m_warned) {
        m_warned = true;
        std::cerr << "[OOC] more than " << OOC_MOST_ATOM_KINDS << " different atoms: some radii are approximate. "
                  << "outofcore.compact_pool = false draws them exactly." << std::endl;
    }
    uint32_t best = 0;
    float least = INFINITY;
    for (uint32_t k = 0; k < m_count; k++) {
        const float off = std::abs(m_kinds[k].radius - radius) + (m_kinds[k].color == color ? 0.0f : 1e6f);
        if (off < least) {
            least = off;
            best = k;
        }
    }
    return best;
}

void packBlock(const glm::vec4* atoms, const uint8_t* colors, uint32_t count, AtomKinds& kinds, OocPackedBlock& block,
               unsigned long long* words)
{
    // The shared table is locked once per different pair and not once per atom.
    struct Known { float radius; uint8_t color; uint32_t place; };
    std::vector<Known> known;
    std::vector<uint32_t> places(count);
    uint32_t firstKind = 0xFFFFFFFFu, lastKind = 0;
    int32_t low[3] = {INT32_MAX, INT32_MAX, INT32_MAX}, high[3] = {INT32_MIN, INT32_MIN, INT32_MIN};
    const auto steps = [](float x) { return static_cast<int32_t>(std::lround(x / kPositionStep)); };
    for (uint32_t i = 0; i < count; i++) {
        const auto same = [&](const Known& k) { return k.radius == atoms[i].w && k.color == colors[i]; };
        auto k = std::find_if(known.begin(), known.end(), same);
        if (k == known.end())
            k = known.insert(known.end(), {atoms[i].w, colors[i], kinds.find(atoms[i].w, colors[i])});
        places[i] = k->place;
        firstKind = std::min(firstKind, k->place);
        lastKind = std::max(lastKind, k->place);
        for (int c = 0; c < 3; c++) {
            const int32_t q = steps(atoms[i][c]);
            low[c] = std::min(low[c], q);
            high[c] = std::max(high[c], q);
        }
    }

    const unsigned int kindBits = bitsFor(lastKind - firstKind);
    unsigned int width[3], shift = 0;
    const auto rounded = [&shift](uint32_t v) {
        return static_cast<uint32_t>((static_cast<uint64_t>(v) + (shift ? 1ull << (shift - 1) : 0ull)) >> shift);
    };
    for (;; shift++) {
        for (int c = 0; c < 3; c++)
            width[c] = bitsFor(rounded(static_cast<uint32_t>(high[c]) - static_cast<uint32_t>(low[c])));
        const unsigned int position = width[0] + width[1] + width[2];
        // 63: the kind is read with a shift by all the others, and 64 is not a shift.
        if (position <= 63 && position + kindBits <= 64 && *std::max_element(width, width + 3) <= 31) break;
    }

    block.x = low[0];
    block.y = low[1];
    block.z = low[2];
    block.bits = width[0] | width[1] << 5 | width[2] << 10 | shift << 15 | firstKind << 20;
    for (uint32_t i = 0; i < count; i++) {
        unsigned long long word = 0;
        unsigned int at = 0;
        for (int c = 0; c < 3; c++) {
            word |= static_cast<unsigned long long>(rounded(static_cast<uint32_t>(steps(atoms[i][c])) - static_cast<uint32_t>(low[c]))) << at;
            at += width[c];
        }
        words[i] = word | static_cast<unsigned long long>(places[i] - firstKind) << at;
    }
}

bool canPackPool(const std::vector<OocBlockMetadata>& blocks)
{
    return std::none_of(blocks.begin(), blocks.end(),
                        [](const OocBlockMetadata& b) { return b.fileBytes == oocBlockFileBytes(b.atomCount); });
}

} // namespace ooc
