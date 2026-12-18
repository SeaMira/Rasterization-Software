#include <charconv>
#include <filesystem>
#include <stdexcept>
#include "molecule_loader/basic_loader.h"
#include "utils/math_defines.h"

int parseFrameMode(const std::string& mode)
{
    if (mode == "merge_all") return kMergeAllFrames;
    if (mode == "first") return 0;

    int index = -1;
    const char* end = mode.data() + mode.size();
    const auto [parsed, error] = std::from_chars(mode.data(), end, index);
    if (error != std::errc{} || parsed != end || index < 0)
        throw std::runtime_error("Invalid scene.frame_mode '" + mode +
                                 "' (expected merge_all, first or a frame index)");
    return index;
}

ChemFilesLoader::ChemFilesLoader(const std::filesystem::path & path, int frame)
{
    load(path, frame);
}

void ChemFilesLoader::load(const std::filesystem::path& path, int frame_index)
{
    if (!std::filesystem::exists(path)) {
        std::cerr << "Molecule file " << path << " not found." << std::endl;
        throw std::runtime_error("Molecule file '" + path.string() + "' not found.");
    }

    prepareChemfiles();
    m_positions.clear();
    m_bonds.clear();
    m_atomicNumbers.clear();

    try {
        chemfiles::Trajectory trajectory{ path.string() };

        #ifndef NDEBUG
            std::cerr << "Debug: " << trajectory.nsteps() << " frames found" << std::endl;
        #endif

        int n_steps = trajectory.nsteps();
        if (n_steps == 0)
            throw std::runtime_error("Trajectory is empty");
        if (frame_index >= n_steps)
            throw std::runtime_error("Frame " + std::to_string(frame_index) + " requested but '" +
                                     path.string() + "' has " + std::to_string(n_steps));

        const int first_step = (frame_index == kMergeAllFrames) ? 0 : frame_index;
        const int end_step = (frame_index == kMergeAllFrames) ? n_steps : frame_index + 1;

        std::unordered_map<glm::vec4, int, Vec4Hash, Vec4Equal> atom_index_map;
        std::unordered_set<std::pair<int,int>, BondHash, BondEqual> bond_set; 

        for (int i = first_step; i < end_step; ++i) 
        {
            chemfiles::Frame frame = trajectory.read_step(i);
            auto positions = frame.positions();
            auto topology  = frame.topology();
            auto bonds     = topology.bonds();

            std::vector<int> global_indices(frame.size());

            // --- Atoms ---
            for (int j = 0; j < frame.size(); ++j) 
            {
                auto position = positions[j];
                auto atom     = frame[j];
                const auto atomic_number = atom.atomic_number().value_or(0);
                float radius  = SymbolRadius[atomic_number];

                glm::vec4 atom_vec(position[0], position[1], position[2], radius * 0.2f);

                auto it = atom_index_map.find(atom_vec);
                if (it != atom_index_map.end()) 
                    global_indices[j] = it->second;
                else 
                {
                    int new_index = static_cast<int>(m_positions.size());
                    m_positions.emplace_back(position[0], position[1], position[2], radius * 0.2f);
                    m_atomicNumbers.push_back(static_cast<uint8_t>(atomic_number));
                    atom_index_map.emplace(m_positions.back(), new_index);
                    global_indices[j] = new_index;
                }
            }

            // --- Bonds ---
            for (const auto& bond : bonds) 
            {
                int a = global_indices[bond[0]];
                int b = global_indices[bond[1]];
                auto [min_a, max_b] = std::minmax(a, b);
                if (bond_set.insert({min_a, max_b}).second) 
                {
                    m_bonds.emplace_back(min_a, max_b);
                }
            }
        }

        std::cout << "Atoms amount: " << m_positions.size() << std::endl;
        std::cout << "Bonds amount: " << m_bonds.size() << std::endl;

    } catch (const chemfiles::Error& e) {
        std::cerr << "Error loading molecule file: " << e.what() << std::endl;
        throw;
    }
}

std::pair<glm::vec4, glm::vec4> ChemFilesLoader::getBond(int index) const 
{ 
    // std::cout << "Getting bond at index: " << index << std::endl;
    // std::cout << "Bond atoms indexes: " << m_bonds[index].first << ", " << m_bonds[index].second << std::endl;
    return {m_positions[m_bonds[index].first], m_positions[m_bonds[index].second]}; 
}

void ChemFilesLoader::prepareChemfiles()
{
    std::cout << "Chemfiles version: " << CHEMFILES_VERSION << std::endl;
    #ifndef NDEBUG
        chemfiles::warning_callback_t callback = [](const std::string & p_log) { std::cerr << "Warning: " << p_log << std::endl; };
    #else
        chemfiles::warning_callback_t callback = [](const std::string & p_log) { /* std::cerr << "Warning: " << p_log << std::endl; */ };
    #endif
        chemfiles::set_warning_callback(callback);
}

std::vector<glm::vec4> & ChemFilesLoader::getSphereInfo()
{
    return m_positions;
}

std::vector<std::pair<int, int>> & ChemFilesLoader::getBondsInfo()
{
    return m_bonds;
}