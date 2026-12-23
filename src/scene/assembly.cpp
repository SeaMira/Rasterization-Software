#include <algorithm>
#include <cfloat>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "molecule_loader/basic_loader.h"
#include "scene_internal.h"

// Scenes made of molecules and placements: the assembly file and the lattice of copies.

namespace scene
{

namespace detail
{

namespace
{

struct Bounds
{
    glm::vec3 lo{FLT_MAX}, hi{-FLT_MAX};
    glm::vec3 center() const { return 0.5f * (lo + hi); }
    glm::vec3 size() const { return hi - lo; }
};

Bounds boundsOf(const std::vector<glm::vec4>& spheres, const Molecule& molecule)
{
    Bounds b;
    for (uint32_t i = molecule.first; i < molecule.first + molecule.count; i++)
    {
        b.lo = glm::min(b.lo, glm::vec3(spheres[i]));
        b.hi = glm::max(b.hi, glm::vec3(spheres[i]));
    }
    return b;
}

} // namespace

SceneData loadAssembly(const SceneSettings& settings)
{
    const std::filesystem::path path = settings.getScenePath();
    std::ifstream file(path);
    if (!file) throw std::runtime_error("Assembly file '" + path.string() + "' not found.");

    SceneData data;
    std::string line;
    for (int number = 1; std::getline(file, line); number++)
    {
        const auto fail = [&](const std::string& why) {
            return std::runtime_error(path.string() + ":" + std::to_string(number) + ": " + why);
        };
        std::istringstream in(line);
        std::string word;
        if (!(in >> word) || word[0] == '#') continue;
        if (word == "molecule")
        {
            std::string name;
            if (!(in >> name)) throw fail("expected 'molecule <file>'");
            ChemFilesLoader loader((path.parent_path() / name).string(), parseFrameMode(settings.frameMode));
            const auto& positions = loader.getSphereInfo();
            const auto& elements = loader.getAtomicNumbers();
            if (positions.empty()) throw fail(name + " has no atoms");
            Molecule molecule;
            molecule.first = static_cast<uint32_t>(data.spheres.size());
            molecule.count = static_cast<uint32_t>(positions.size());
            data.spheres.insert(data.spheres.end(), positions.begin(), positions.end());
            data.atomicNumbers.insert(data.atomicNumbers.end(), elements.begin(), elements.end());
            const auto& bonds = loader.getBondsInfo();
            for (int i = 0; i < loader.getBondsAmount(); i++)
                data.cylinders.push_back(CylinderIndex(molecule.first + bonds[i].first, molecule.first + bonds[i].second,
                                                       settings.cylinderRadius));
            molecule.center = boundsOf(data.spheres, molecule).center();
            data.molecules.push_back(molecule);
        }
        else if (word == "place")
        {
            Placement p;
            if (!(in >> p.molecule >> p.position.x >> p.position.y >> p.position.z))
                throw fail("expected 'place <molecule> <x> <y> <z> [<qw> <qx> <qy> <qz>]'");
            if (p.molecule >= data.molecules.size()) throw fail("there is no molecule " + std::to_string(p.molecule));
            float w, x, y, z;
            if (in >> w >> x >> y >> z)
            {
                const glm::quat q(w, x, y, z);
                if (!(glm::length(q) > 1e-6f)) throw fail("the rotation is zero");
                p.rotation = glm::normalize(q);
            }
            data.placements.push_back(p);
        }
        else
        {
            throw fail("unknown word '" + word + "'");
        }
    }
    if (data.placements.empty()) throw std::runtime_error(path.string() + " places no molecule");
    return data;
}

void placeLattice(SceneData& data, const glm::ivec3& copies)
{
    Molecule all;
    all.count = static_cast<uint32_t>(data.spheres.size());
    const Bounds b = boundsOf(data.spheres, all);
    all.center = b.center();
    data.molecules = {all};
    data.placements.clear();
    for (int z = 0; z < copies.z; z++)
        for (int y = 0; y < copies.y; y++)
            for (int x = 0; x < copies.x; x++)
                data.placements.push_back({0, all.center + 1.1f * b.size() * glm::vec3(x, y, z), glm::quat(1, 0, 0, 0)});
}

std::vector<Checkpoint> placedCheckpoints(const SceneData& data)
{
    Bounds centers;
    for (const Placement& p : data.placements)
    {
        centers.lo = glm::min(centers.lo, p.position);
        centers.hi = glm::max(centers.hi, p.position);
    }
    // The placement closest to the middle of the scene, slightly past it so that a lattice with an
    // even number of copies has a single answer.
    const glm::vec3 aim = centers.center() + 1e-3f * centers.size();
    const Placement* middle = &data.placements.front();
    for (const Placement& p : data.placements)
        if (glm::distance(p.position, aim) < glm::distance(middle->position, aim)) middle = &p;

    const Bounds molecule = boundsOf(data.spheres, data.molecules[middle->molecule]);
    const glm::vec3 one = molecule.size();
    const glm::vec3 lo = centers.lo - 0.5f * one, hi = centers.hi + 0.5f * one;
    const glm::vec3 size = hi - lo;
    const glm::vec3 centre = 0.5f * (lo + hi);
    const glm::vec3 target = middle->position;
    const glm::vec3 gap = target - 0.55f * one;  // in a lattice, the middle of the space between copies
    return {
        {centre + size * glm::vec3(0.6f, 0.5f, 1.6f), centre},                           // 0: everything
        {glm::vec3(gap.x, gap.y, hi.z + 0.5f * one.z), glm::vec3(gap.x, gap.y, centre.z)},  // 1: at the face
        {gap + glm::vec3(0, 0, 0.2f * one.z), glm::vec3(gap.x, gap.y, lo.z)},            // 2: beside the middle molecule
        {gap + glm::vec3(0, 0, 0.2f * one.z), target},                                   // 3: turned to it
        {target + glm::vec3(0.0f, 0.0f, 0.55f * one.z), target},                         // 4: in front of it
        {target, target - glm::vec3(0.0f, 0.0f, 0.5f * one.z)},                          // 5: inside it
    };
}

} // namespace detail

uint64_t atomCount(const SceneData& data)
{
    if (data.placements.empty()) return data.spheres.size();
    uint64_t total = 0;
    for (const Placement& p : data.placements) total += data.molecules[p.molecule].count;
    return total;
}

bool placedAtom(const SceneData& data, uint64_t id, uint32_t& atom, glm::vec3& position)
{
    for (const Placement& p : data.placements)
    {
        const Molecule& molecule = data.molecules[p.molecule];
        if (id >= molecule.count)
        {
            id -= molecule.count;
            continue;
        }
        atom = molecule.first + static_cast<uint32_t>(id);
        position = p.apply(glm::mat3_cast(p.rotation), glm::vec3(data.spheres[atom]), molecule);
        return true;
    }
    return false;
}

void expandPlacements(SceneData& data)
{
    if (data.placements.empty()) return;
    constexpr uint64_t kMost = 100'000'000;
    const uint64_t total = atomCount(data);
    if (total > kMost)
        throw std::runtime_error("The scene has " + std::to_string(total) +
                                 " atoms: only the out-of-core pipeline draws more than 100 million placed atoms.");

    std::vector<glm::vec4> spheres;
    std::vector<uint8_t> elements;
    std::vector<CylinderIndex> cylinders;
    spheres.reserve(static_cast<size_t>(total));
    elements.reserve(static_cast<size_t>(total));
    std::vector<std::vector<CylinderIndex>> bonds(data.molecules.size());
    for (const CylinderIndex& bond : data.cylinders)
        for (size_t m = 0; m < data.molecules.size(); m++)
            if (bond.sphereIndexA - data.molecules[m].first < data.molecules[m].count) bonds[m].push_back(bond);

    for (const Placement& p : data.placements)
    {
        const Molecule& molecule = data.molecules[p.molecule];
        const glm::mat3 matrix = glm::mat3_cast(p.rotation);
        const uint32_t shift = static_cast<uint32_t>(spheres.size()) - molecule.first;
        for (uint32_t i = molecule.first; i < molecule.first + molecule.count; i++)
        {
            const glm::vec4& atom = data.spheres[i];
            spheres.push_back(glm::vec4(p.apply(matrix, glm::vec3(atom), molecule), atom.w));
            elements.push_back(i < data.atomicNumbers.size() ? data.atomicNumbers[i] : uint8_t(0));
        }
        for (const CylinderIndex& bond : bonds[p.molecule])
            cylinders.push_back(CylinderIndex(bond.sphereIndexA + shift, bond.sphereIndexB + shift, bond.radius));
    }
    data.spheres = std::move(spheres);
    data.atomicNumbers = std::move(elements);
    data.cylinders = std::move(cylinders);
    data.molecules.clear();
    data.placements.clear();
}

} // namespace scene
