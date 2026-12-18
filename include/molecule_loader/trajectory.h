#ifndef MOLECULE_LOADER_TRAJECTORY_H
#define MOLECULE_LOADER_TRAJECTORY_H

#include <cstddef>
#include <filesystem>
#include <memory>
#include <vector>

#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

/**
 * @brief Streams the atom positions of the frames of a molecule file, one frame at a time.
 *
 * Only the frame being read is in memory. The atom order is the file's, which is the one
 * ChemFilesLoader uses for a single frame, so positions can be written over the spheres of
 * a scene loaded with frame_mode "first" or a frame index.
 */
class TrajectoryReader
{
public:
    /** @throws std::runtime_error if the file cannot be opened or has no frames. */
    explicit TrajectoryReader(const std::filesystem::path& path);
    ~TrajectoryReader();
    TrajectoryReader(const TrajectoryReader&) = delete;
    TrajectoryReader& operator=(const TrajectoryReader&) = delete;

    size_t frameCount() const { return m_frameCount; }

    /** Atoms of the first frame. */
    size_t atomCount() const { return m_atomCount; }

    /**
     * @brief Reads the positions of frame @p index.
     * @return false if the frame does not exist or its atom count differs from atomCount()
     *         (the caller should stop playback); @p out is then unspecified.
     */
    bool readPositions(size_t index, std::vector<glm::vec3>& out);

    /**
     * @brief Checks that the first @p spheres atoms of frame @p index sit exactly on the
     *        given sphere centers: the scene and the trajectory list the same atoms in the
     *        same order.
     */
    bool matches(size_t index, const std::vector<glm::vec4>& spheres);

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
    size_t m_frameCount = 0;
    size_t m_atomCount = 0;
};

#endif // MOLECULE_LOADER_TRAJECTORY_H
