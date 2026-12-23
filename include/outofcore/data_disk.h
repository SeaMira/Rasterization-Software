/**
 * @file data_disk.h
 * @brief Which disk holds the block file: finds the disks, chooses the fastest one, remembers a choice.
 *
 * Streaming needs many small reads at random places. A mechanical disk takes about 100 times longer
 * than a solid state one for each, so the disk matters more than anything else in a big scene.
 */

#ifndef OOC_DATA_DISK_H
#define OOC_DATA_DISK_H

#include <cstdint>
#include <string>
#include <vector>

namespace ooc {

/** From the slowest to the fastest. */
enum class DiskKind : int { Mechanical, External, Unknown, Ssd, Nvme };

const char* diskKindName(DiskKind kind);

struct DataDisk {
    std::string name;               ///< "S:"
    DiskKind    kind = DiskKind::Unknown;
    uint64_t    freeBytes = 0;
    std::string folder;             ///< Where the files of this program go on it
    uint64_t    usedBytes = 0;      ///< What those files take now; preparing a scene again overwrites them
    bool        current = false;    ///< The disk of the working directory
};

/** The local disks. Does not need administrator rights. Empty where it is not supported. */
std::vector<DataDisk> findDataDisks();

/**
 * The fastest disk with @p needed bytes; with equal speed the one of the working directory, then the
 * one with more space. External disks are only taken when there is nothing else.
 * @return its position in @p disks, or -1 when there is no room in any.
 */
int chooseDisk(const std::vector<DataDisk>& disks, uint64_t needed);

/** Whether @p needed bytes fit, counting the files that would be overwritten. */
bool hasRoom(const DataDisk& disk, uint64_t needed);

/** Position of the disk called @p name ("s:", "S:\\"...), or -1. */
int findDisk(const std::vector<DataDisk>& disks, const std::string& name);

/** Bytes a scene of @p atoms needs, with some margin. */
uint64_t dataBytes(uint64_t atoms);

/** What to do with outofcore.data_dir. */
struct DataPlace {
    std::string folder;
    int         disk = -1;  ///< In the list, -1 when the setting is a folder
    std::string reason;     ///< For the log
};

/**
 * A disk that is not there or has no room is replaced by the automatic one.
 *
 * @param setting  "auto", a disk ("S:") or a folder.
 * @param chosen   A disk chosen by hand, used with "auto"; empty: none.
 */
DataPlace placeData(const std::string& setting, const std::string& chosen, const std::vector<DataDisk>& disks,
                    uint64_t needed);

/** The disk chosen in the interface, kept in a file of the working directory. Empty: automatic. */
std::string loadChosenDisk();
void saveChosenDisk(const std::string& name);

/** Bytes of the files this program left in @p folder, and their removal. Nothing else is touched. */
uint64_t dataFilesBytes(const std::string& folder);
void removeDataFiles(const std::string& folder);

} // namespace ooc

#endif // OOC_DATA_DISK_H
