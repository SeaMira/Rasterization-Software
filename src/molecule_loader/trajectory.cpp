#include "molecule_loader/trajectory.h"

#include <stdexcept>

#include <chemfiles.hpp>

#include "molecule_loader/basic_loader.h"

struct TrajectoryReader::Impl
{
    explicit Impl(const std::filesystem::path& path) : trajectory(path.string()) {}
    chemfiles::Trajectory trajectory;
};

TrajectoryReader::TrajectoryReader(const std::filesystem::path& path)
{
    if (!std::filesystem::exists(path))
        throw std::runtime_error("Molecule file '" + path.string() + "' not found.");

    ChemFilesLoader::prepareChemfiles();
    m_impl = std::make_unique<Impl>(path);
    m_frameCount = m_impl->trajectory.nsteps();
    if (m_frameCount == 0) throw std::runtime_error("Trajectory is empty");
    m_atomCount = m_impl->trajectory.read_step(0).size();
}

TrajectoryReader::~TrajectoryReader() = default;

bool TrajectoryReader::readPositions(size_t index, std::vector<glm::vec3>& out)
{
    if (index >= m_frameCount) return false;
    try
    {
        const chemfiles::Frame frame = m_impl->trajectory.read_step(index);
        if (frame.size() != m_atomCount) return false;
        const auto positions = frame.positions();
        out.resize(m_atomCount);
        for (size_t i = 0; i < m_atomCount; i++)
            out[i] = glm::vec3(static_cast<float>(positions[i][0]), static_cast<float>(positions[i][1]),
                               static_cast<float>(positions[i][2]));
        return true;
    }
    catch (const chemfiles::Error&)
    {
        return false;
    }
}

bool TrajectoryReader::matches(size_t index, const std::vector<glm::vec4>& spheres)
{
    std::vector<glm::vec3> positions;
    if (spheres.size() > m_atomCount || !readPositions(index, positions)) return false;
    for (size_t i = 0; i < spheres.size(); i++)
        if (glm::vec3(spheres[i]) != positions[i]) return false;
    return true;
}
