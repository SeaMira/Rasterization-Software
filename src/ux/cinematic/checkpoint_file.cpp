#include "ux/cinematic/checkpoint_file.h"

#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

bool appendCheckpoint(const std::string& file, const std::pair<glm::vec3, glm::vec3>& checkpoint)
{
    std::error_code error;
    const std::filesystem::path path(file);
    if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path(), error);
    const bool isNew = !std::filesystem::exists(path, error) || std::filesystem::file_size(path, error) == 0;

    std::ofstream out(path, std::ios::app);
    out.precision(std::numeric_limits<float>::max_digits10);
    if (isNew) out << "x,y,z,target_x,target_y,target_z\n";
    const auto& [p, t] = checkpoint;
    out << p.x << ',' << p.y << ',' << p.z << ',' << t.x << ',' << t.y << ',' << t.z << '\n';
    out.close();
    return static_cast<bool>(out);
}

std::vector<std::pair<glm::vec3, glm::vec3>> loadCheckpoints(const std::string& file)
{
    std::ifstream in(file);
    if (!in) throw std::runtime_error("Cannot read the checkpoints of " + file);

    std::vector<std::pair<glm::vec3, glm::vec3>> checkpoints;
    std::string line;
    std::getline(in, line);  // Names of the columns.
    for (int number = 2; std::getline(in, line); ++number)
    {
        if (line.empty() || line == "\r") continue;
        for (char& c : line)
            if (c == ',') c = ' ';
        std::istringstream values(line);
        glm::vec3 p, t;
        std::string rest;
        if (!(values >> p.x >> p.y >> p.z >> t.x >> t.y >> t.z) || values >> rest || p == t)
            throw std::runtime_error(file + ", line " + std::to_string(number) +
                                     ": expected x,y,z,target_x,target_y,target_z with a target away from the position");
        checkpoints.emplace_back(p, t);
    }
    if (checkpoints.empty()) throw std::runtime_error(file + " has no checkpoints");
    if (checkpoints.size() == 1) checkpoints.push_back(checkpoints.front());
    return checkpoints;
}
