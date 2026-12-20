/**
 * @file atom_source.h
 * @brief The atoms of a scene that does not fit in RAM, read by ranges.
 */

#ifndef OOC_ATOM_SOURCE_H
#define OOC_ATOM_SOURCE_H

#include <cstddef>
#include <cstdint>
#include <vector>

#include <glm/glm.hpp>

#include "outofcore/color_table.h"
#include "scene/placement.h"

namespace ooc {

class AtomSource {
public:
    virtual ~AtomSource() = default;
    virtual uint64_t size() const = 0;
    /**
     * Atoms [first, first + count): center and radius, and color table entry.
     * Called from several threads at once, and more than once for the same range.
     */
    virtual void read(uint64_t first, std::size_t count, glm::vec4* atoms, uint8_t* colors) const = 0;
    /** 256 colors, or empty if the scene has none. */
    virtual const std::vector<uint32_t>& palette() const = 0;
    /** Changes whenever the atoms or their colors do. */
    virtual uint64_t signature() const = 0;
};

/** Molecules and their placements. Atom i of placement p is (atoms of the placements before p) + i. */
class PlacedAtoms : public AtomSource {
public:
    /** Keeps references to the vectors. @p colors: one per atom, or empty. */
    PlacedAtoms(const std::vector<glm::vec4>& atoms, const std::vector<uint32_t>& colors,
                const std::vector<scene::Molecule>& molecules, const std::vector<scene::Placement>& placements);

    uint64_t size() const override { return m_first.back(); }
    void read(uint64_t first, std::size_t count, glm::vec4* atoms, uint8_t* colors) const override;
    const std::vector<uint32_t>& palette() const override { return m_table.palette; }
    uint64_t signature() const override;

private:
    const std::vector<glm::vec4>&        m_atoms;
    const std::vector<scene::Molecule>&  m_molecules;
    const std::vector<scene::Placement>& m_placements;
    ColorTable                           m_table;
    std::vector<uint64_t>                m_first;  ///< First atom of every placement, and the total
};

} // namespace ooc

#endif // OOC_ATOM_SOURCE_H
