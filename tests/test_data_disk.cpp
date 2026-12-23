#include <filesystem>
#include <fstream>
#include <vector>

#include "doctest/doctest.h"
#include "outofcore/data_disk.h"
#include "temp_dir.h"

using ooc::DataDisk;
using ooc::DiskKind;

namespace {

constexpr uint64_t GB = 1000000000ull;

std::vector<DataDisk> disks() {
    return {{"C:", DiskKind::Nvme, 30 * GB, "c-folder", 0, false},
            {"D:", DiskKind::Mechanical, 1000 * GB, "ooc_data", 0, true},
            {"E:", DiskKind::External, 3000 * GB, "e-folder", 0, false},
            {"S:", DiskKind::Nvme, 500 * GB, "s-folder", 0, false},
            {"T:", DiskKind::Ssd, 900 * GB, "t-folder", 0, false}};
}

// Changes the working directory while it lives.
struct WorkingDir {
    TempDir dir;
    std::filesystem::path before = std::filesystem::current_path();
    WorkingDir() { std::filesystem::current_path(dir.path); }
    ~WorkingDir() { std::filesystem::current_path(before); }
};

} // namespace

TEST_CASE("the fastest disk with room is chosen") {
    auto d = disks();
    CHECK(ooc::chooseDisk(d, 10 * GB) == 3);    // both NVMe have room: the one with more
    CHECK(ooc::chooseDisk(d, 600 * GB) == 4);   // no NVMe has room
    CHECK(ooc::chooseDisk(d, 950 * GB) == 1);   // the mechanical one before the external one
    CHECK(ooc::chooseDisk(d, 2000 * GB) == 2);
    CHECK(ooc::chooseDisk(d, 9000 * GB) == -1);
    CHECK(ooc::chooseDisk({}, 0) == -1);
    d[0].current = true;
    CHECK(ooc::chooseDisk(d, 10 * GB) == 0);    // as fast, and already here
}

TEST_CASE("the files that will be overwritten count as room") {
    auto d = disks();
    d[3].freeBytes = 5 * GB;
    CHECK(ooc::chooseDisk(d, 80 * GB) == 4);
    d[3].usedBytes = 80 * GB;  // the scene is already there: the next start must find it
    CHECK(ooc::chooseDisk(d, 80 * GB) == 3);
}

TEST_CASE("the setting may be automatic, a disk or a folder") {
    const auto d = disks();
    CHECK(ooc::placeData("auto", "", d, GB).folder == "s-folder");
    CHECK(ooc::placeData("", "", d, GB).disk == 3);
    CHECK(ooc::placeData("auto", "D:", d, GB).folder == "ooc_data");
    for (const char* name : {"t", "T:", "t:/", "T:\\"}) CHECK(ooc::placeData(name, "D:", d, GB).folder == "t-folder");
    CHECK(ooc::placeData("some/folder", "D:", d, GB).folder == "some/folder");
    CHECK(ooc::placeData("S:/mine", "", d, GB).folder == "S:/mine");
    CHECK(ooc::placeData("S:/mine", "", d, GB).disk == -1);
    CHECK(ooc::placeData("Z:", "", d, GB).folder == "s-folder");       // not there: automatic
    CHECK(ooc::placeData("auto", "C:", d, 40 * GB).folder == "s-folder");  // the choice does not fit this scene
    CHECK(ooc::placeData("C:", "", d, 40 * GB).folder == "s-folder");
    CHECK(ooc::placeData("auto", "", {}, GB).folder == "ooc_data");  // where disks cannot be listed
}

TEST_CASE("the chosen disk is remembered and forgotten") {
    WorkingDir w;
    CHECK(ooc::loadChosenDisk().empty());
    ooc::saveChosenDisk("s:");
    CHECK(ooc::loadChosenDisk() == "S:");
    ooc::saveChosenDisk("");
    CHECK(ooc::loadChosenDisk().empty());
    CHECK(std::filesystem::is_empty(w.dir.path));
}

TEST_CASE("only the files of the program are counted and removed") {
    TempDir dir;
    const std::filesystem::path folder = dir.path / "data";
    std::filesystem::create_directory(folder);
    std::ofstream(folder / "parts_blocks.bin") << "12345";
    std::ofstream(folder / "of the user.txt") << "keep";
    CHECK(ooc::dataFilesBytes(folder.string()) == 5);
    ooc::removeDataFiles(folder.string());
    CHECK(ooc::dataFilesBytes(folder.string()) == 0);
    CHECK(std::filesystem::exists(folder / "of the user.txt"));
    std::filesystem::remove(folder / "of the user.txt");
    ooc::removeDataFiles(folder.string());
    CHECK_FALSE(std::filesystem::exists(folder));
}

#ifdef _WIN32
TEST_CASE("the disk of the working directory is in the list") {
    const auto found = ooc::findDataDisks();
    int current = 0;
    for (const DataDisk& d : found) {
        MESSAGE(d.name << " " << ooc::diskKindName(d.kind) << " " << d.freeBytes / GB << " GB " << d.folder);
        CHECK(d.freeBytes > 0);
        CHECK_FALSE(d.folder.empty());
        current += d.current;
    }
    CHECK(current == 1);
}
#endif
