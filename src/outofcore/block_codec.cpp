/**
 * @file block_codec.cpp
 * @brief The compact form of a block in the block file.
 */

#include "outofcore/block_codec.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace ooc {

namespace {

constexpr uint32_t kGroup = 32;          ///< Atoms that share their bit widths
constexpr uint32_t kMostKinds = 256;
constexpr float    kMostCoordinate = 262144.0f;  ///< 2^30 steps, so that a difference fits in 32 bits
constexpr float    kLeastRadius = 1024.0f * kPositionStep;

/** The different (radius, color) of a block. */
struct Kinds {
    float    radius[kMostKinds];
    uint8_t  color[kMostKinds];
    uint32_t count = 0;

    /** Its place, added if it is new; kMostKinds if there is no room. */
    uint32_t find(float r, uint8_t c)
    {
        for (uint32_t k = 0; k < count; k++)
            if (radius[k] == r && color[k] == c) return k;
        if (count == kMostKinds) return kMostKinds;
        radius[count] = r;
        color[count] = c;
        return count++;
    }
};

struct Step { uint32_t d[4]; };  ///< dx, dy, dz as zigzag, and did

/** Bits that a value takes; std::bit_width is C++20 and the programs are built as C++17. */
int bitsFor(uint32_t v)
{
    int bits = 0;
    for (; v; v >>= 1) bits++;
    return bits;
}

uint32_t zigzag(int32_t v) { return (static_cast<uint32_t>(v) << 1) ^ static_cast<uint32_t>(v >> 31); }
int32_t unzigzag(uint32_t v) { return static_cast<int32_t>((v >> 1) ^ (~(v & 1u) + 1u)); }

int32_t steps(float x) { return static_cast<int32_t>(std::lround(x / kPositionStep)); }

class BitWriter {
public:
    BitWriter(unsigned char* out, std::size_t room) : m_out(out), m_room(room) {}
    void put(uint32_t value, int bits)
    {
        m_word |= static_cast<uint64_t>(value) << m_used;
        m_used += bits;
        while (m_used >= 8) flushByte();
    }
    /** Bytes written; more than the room if they did not fit. */
    std::size_t finish()
    {
        if (m_used > 0) flushByte();
        return m_bytes;
    }

private:
    void flushByte()
    {
        if (m_bytes < m_room) m_out[m_bytes] = static_cast<unsigned char>(m_word);
        m_bytes++;
        m_word >>= 8;
        m_used -= 8;
    }
    unsigned char* m_out;
    std::size_t    m_room, m_bytes = 0;
    uint64_t       m_word = 0;
    int            m_used = 0;
};

class BitReader {
public:
    BitReader(const unsigned char* in, std::size_t bytes) : m_in(in), m_end(bytes * 8) {}
    /** Up to 32 bits. Past the end it returns zeros and good() is false. */
    uint32_t get(int bits)
    {
        if (m_at + bits > m_end) {
            m_good = false;
            return 0;
        }
        uint64_t word;
        std::memcpy(&word, m_in + (m_at >> 3), sizeof(word));
        const uint32_t value = static_cast<uint32_t>((word >> (m_at & 7)) & ((uint64_t(1) << bits) - 1));
        m_at += bits;
        return value;
    }
    bool good() const { return m_good; }

private:
    const unsigned char* m_in;
    std::size_t m_end, m_at = 0;
    bool        m_good = true;
};

} // namespace

bool roundForCodec(glm::vec4* atoms, const uint8_t* colors, uint32_t count)
{
    if (count == 0 || count > 0xFFFFu) return false;
    Kinds kinds;
    for (uint32_t i = 0; i < count; i++) {
        const glm::vec4& a = atoms[i];
        for (int c = 0; c < 3; c++)
            if (!(std::abs(a[c]) < kMostCoordinate)) return false;  // also if it is not a number
        if (!(a.w >= kLeastRadius) || kinds.find(a.w, colors[i]) == kMostKinds) return false;
    }
    for (uint32_t i = 0; i < count; i++)
        for (int c = 0; c < 3; c++) atoms[i][c] = static_cast<float>(steps(atoms[i][c])) * kPositionStep;
    return true;
}

std::size_t encodeBlock(const glm::vec4* atoms, const uint32_t* ids, const uint8_t* colors, uint32_t count,
                        unsigned char* out, std::size_t room)
{
    Kinds kinds;
    for (uint32_t i = 0; i < count; i++) kinds.find(atoms[i].w, colors[i]);
    const int kindBits = bitsFor(kinds.count - 1);

    const std::size_t head = 2 * sizeof(uint16_t) + kinds.count * (sizeof(float) + 1) + 4 * sizeof(uint32_t);
    if (head > room) return 0;
    unsigned char* at = out;
    const auto put = [&at](const void* data, std::size_t bytes) { std::memcpy(at, data, bytes); at += bytes; };
    const uint16_t sizes[2] = {static_cast<uint16_t>(count), static_cast<uint16_t>(kinds.count)};
    put(sizes, sizeof(sizes));
    put(kinds.radius, kinds.count * sizeof(float));
    put(kinds.color, kinds.count);
    int32_t last[3];
    for (int c = 0; c < 3; c++) last[c] = steps(atoms[0][c]);
    put(last, sizeof(last));
    put(ids, sizeof(uint32_t));

    BitWriter bits(at, room - head);
    bits.put(kinds.find(atoms[0].w, colors[0]), kindBits);
    for (uint32_t first = 1; first < count; first += kGroup) {
        const uint32_t n = std::min(kGroup, count - first);
        Step group[kGroup];
        uint32_t all[4] = {0, 0, 0, 0};
        for (uint32_t i = 0; i < n; i++) {
            for (int c = 0; c < 3; c++) {
                const int32_t q = steps(atoms[first + i][c]);
                group[i].d[c] = zigzag(q - last[c]);
                last[c] = q;
            }
            group[i].d[3] = ids[first + i] - ids[first + i - 1];
            for (int c = 0; c < 4; c++) all[c] |= group[i].d[c];
        }
        int width[4];
        for (int c = 0; c < 4; c++) {
            width[c] = bitsFor(all[c]);
            bits.put(static_cast<uint32_t>(width[c]), 6);
        }
        for (uint32_t i = 0; i < n; i++) {
            for (int c = 0; c < 4; c++) bits.put(group[i].d[c], width[c]);
            bits.put(kinds.find(atoms[first + i].w, colors[first + i]), kindBits);
        }
    }
    const std::size_t total = head + bits.finish();
    return total <= room ? total : 0;
}

bool decodeBlock(const unsigned char* in, std::size_t bytes, uint32_t count, glm::vec4* atoms, uint32_t* ids, uint8_t* colors)
{
    uint16_t sizes[2];
    if (bytes < sizeof(sizes)) return false;
    std::memcpy(sizes, in, sizeof(sizes));
    const uint32_t kindCount = sizes[1];
    const std::size_t head = sizeof(sizes) + kindCount * (sizeof(float) + 1) + 4 * sizeof(uint32_t);
    if (sizes[0] != count || count == 0 || kindCount == 0 || kindCount > kMostKinds || bytes < head) return false;

    // As big as an index can say, so a damaged file cannot read outside.
    float   radius[kMostKinds] = {};
    uint8_t color[kMostKinds] = {};
    const unsigned char* at = in + sizeof(sizes);
    const auto get = [&at](void* data, std::size_t n) { std::memcpy(data, at, n); at += n; };
    get(radius, kindCount * sizeof(float));
    get(color, kindCount);
    uint32_t q[3], id;  // unsigned: a damaged file may overflow them
    get(q, sizeof(q));
    get(&id, sizeof(id));

    const int kindBits = bitsFor(kindCount - 1);
    BitReader bits(at, bytes - head);
    const auto store = [&](uint32_t i) {
        const uint32_t kind = bits.get(kindBits);
        atoms[i] = glm::vec4(static_cast<float>(static_cast<int32_t>(q[0])) * kPositionStep,
                             static_cast<float>(static_cast<int32_t>(q[1])) * kPositionStep,
                             static_cast<float>(static_cast<int32_t>(q[2])) * kPositionStep, radius[kind]);
        if (ids) ids[i] = id;
        if (colors) colors[i] = color[kind];
    };
    store(0);
    for (uint32_t first = 1; first < count; first += kGroup) {
        const uint32_t end = std::min(first + kGroup, count);
        int width[4];
        for (int& w : width) {
            w = static_cast<int>(bits.get(6));
            if (w > 32) return false;
        }
        for (uint32_t i = first; i < end; i++) {
            for (int c = 0; c < 3; c++) q[c] += static_cast<uint32_t>(unzigzag(bits.get(width[c])));
            id += bits.get(width[3]);
            store(i);
        }
    }
    return bits.good();
}

} // namespace ooc
