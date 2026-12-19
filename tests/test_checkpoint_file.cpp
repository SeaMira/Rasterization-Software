#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>

#include "doctest/doctest.h"
#include "ux/cinematic/checkpoint_file.h"

namespace {

/** A path in a new temporary folder, deleted at the end. */
struct TemporaryFile {
    std::filesystem::path folder =
        std::filesystem::temp_directory_path() / ("rs_checkpoints_" + std::to_string(std::random_device{}()));
    std::string path = (folder / "media" / "checkpoints.csv").string();
    ~TemporaryFile() { std::filesystem::remove_all(folder); }

    void write(const char* text) {
        std::filesystem::create_directories(folder / "media");
        std::ofstream(path) << text;
    }
};

using Checkpoint = std::pair<glm::vec3, glm::vec3>;

} // namespace

TEST_CASE("saved poses are read back identical and in order") {
    TemporaryFile file;
    const Checkpoint a{{0.1f, -1234.5678f, 1e-7f}, {1.0f / 3.0f, 2.0f, 3.0f}}, b{{4, 5, 6}, {7, 8, 9}};
    REQUIRE(appendCheckpoint(file.path, a));
    REQUIRE(appendCheckpoint(file.path, b));
    const std::vector<Checkpoint> read = loadCheckpoints(file.path);
    REQUIRE(read.size() == 2);
    CHECK(read[0] == a);
    CHECK(read[1] == b);
}

TEST_CASE("a single pose makes a path that does not move") {
    TemporaryFile file;
    file.write("x,y,z,target_x,target_y,target_z\r\n1,2,3,4,5,6\r\n\r\n");
    const std::vector<Checkpoint> read = loadCheckpoints(file.path);
    REQUIRE(read.size() == 2);
    CHECK(read[0] == read[1]);
}

TEST_CASE("wrong files are refused") {
    TemporaryFile file;
    CHECK_THROWS_AS(loadCheckpoints(file.path), std::runtime_error);  // It does not exist.
    for (const char* text : {"", "x,y,z,target_x,target_y,target_z\n", "header\n1,2,3\n", "header\n1,2,3,4,5,6,7\n",
                             "header\n1,2,3,a,5,6\n", "header\n1,2,3,1,2,3\n"}) {
        file.write(text);
        CHECK_THROWS_AS(loadCheckpoints(file.path), std::runtime_error);
    }
}
