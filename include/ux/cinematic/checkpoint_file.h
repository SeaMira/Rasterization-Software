#ifndef CHECKPOINT_FILE_H
#define CHECKPOINT_FILE_H

#include <string>
#include <utility>
#include <vector>

#include <glm/glm.hpp>

/**
 * @file checkpoint_file.h
 * @brief Camera poses saved by the user, one per line of a CSV.
 *
 * The first line names the columns: x,y,z (position) and target_x,target_y,target_z (a point
 * in front of the camera). Floats are written with 9 digits, so they are read back identical.
 */

/** @brief Adds a pose (position, target) at the end of the file, creating it if needed. False if it cannot. */
bool appendCheckpoint(const std::string& file, const std::pair<glm::vec3, glm::vec3>& checkpoint);

/**
 * @brief Reads the poses of a file as a camera path.
 *
 * A single pose is returned twice, because a path needs two ends.
 *
 * @throws std::runtime_error if the file cannot be read or has no poses, or a line is wrong.
 */
std::vector<std::pair<glm::vec3, glm::vec3>> loadCheckpoints(const std::string& file);

#endif // CHECKPOINT_FILE_H
