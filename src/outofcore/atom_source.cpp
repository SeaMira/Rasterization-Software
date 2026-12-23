#include "outofcore/atom_source.h"

#include <algorithm>
#include <cstring>

namespace ooc {

namespace {

/** FNV-1a over 8 bytes at a time. */
void hashBytes(uint64_t& h, const void* data, std::size_t bytes)
{
    const unsigned char* p = static_cast<const unsigned char*>(data);
    while (bytes > 0) {
        uint64_t word = 0;
        const std::size_t n = std::min<std::size_t>(bytes, sizeof(word));
        std::memcpy(&word, p, n);
        h = (h ^ word) * 0x100000001B3ull;
        h ^= h >> 29;
        p += n;
        bytes -= n;
    }
}

} // namespace

PlacedAtoms::PlacedAtoms(const std::vector<glm::vec4>& atoms, const std::vector<uint32_t>& colors,
                         const std::vector<scene::Molecule>& molecules,
                         const std::vector<scene::Placement>& placements)
    : m_atoms(atoms), m_molecules(molecules), m_placements(placements),
      m_table(makeColorTable(colors.size() == atoms.size() ? colors.data() : nullptr, atoms.size()))
{
    m_first.reserve(placements.size() + 1);
    m_first.push_back(0);
    for (const scene::Placement& p : placements) m_first.push_back(m_first.back() + molecules[p.molecule].count);
}

void PlacedAtoms::read(uint64_t first, std::size_t count, glm::vec4* atoms, uint8_t* colors) const
{
    std::size_t p = static_cast<std::size_t>(std::upper_bound(m_first.begin(), m_first.end(), first) - m_first.begin()) - 1;
    for (std::size_t done = 0; done < count; p++) {
        const scene::Placement& placement = m_placements[p];
        const scene::Molecule& molecule = m_molecules[placement.molecule];
        const uint64_t skip = first + done - m_first[p];
        const std::size_t n = std::min<std::size_t>(count - done, static_cast<std::size_t>(molecule.count - skip));
        const std::size_t base = molecule.first + static_cast<std::size_t>(skip);
        const glm::mat3 matrix = glm::mat3_cast(placement.rotation);
        for (std::size_t i = 0; i < n; i++) {
            const glm::vec4& atom = m_atoms[base + i];
            atoms[done + i] = glm::vec4(placement.apply(matrix, glm::vec3(atom), molecule), atom.w);
        }
        if (m_table.empty()) std::memset(colors + done, 0, n);
        else std::memcpy(colors + done, m_table.index.data() + base, n);
        done += n;
    }
}

uint64_t PlacedAtoms::signature() const
{
    uint64_t h = 0xCBF29CE484222325ull;
    hashBytes(h, m_atoms.data(), m_atoms.size() * sizeof(glm::vec4));
    hashBytes(h, m_table.palette.data(), m_table.palette.size() * sizeof(uint32_t));
    hashBytes(h, m_table.index.data(), m_table.index.size());
    hashBytes(h, m_molecules.data(), m_molecules.size() * sizeof(scene::Molecule));
    hashBytes(h, m_placements.data(), m_placements.size() * sizeof(scene::Placement));
    return h;
}

} // namespace ooc
