/**
 * @file data_disk.cpp
 * @brief Finds the disks and decides where the block file goes.
 */

#include "outofcore/data_disk.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cwctype>
#include <filesystem>
#include <fstream>
#include <tuple>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <winioctl.h>
#endif

namespace ooc {

namespace {

namespace fs = std::filesystem;

constexpr const char* kLocalFolder = "ooc_data";
constexpr const char* kChoiceFile = "ooc_disk.txt";
constexpr const char* kDataFiles[] = {"block_data.bin", "parts_blocks.bin", "parts_index.bin", "parts_ellipsoids.bin"};

/** "s:\", "S:/" and "S" are the same disk; empty when @p text is not a disk. */
std::string diskName(const std::string& text)
{
    if (text.empty() || !std::isalpha(static_cast<unsigned char>(text[0]))) return {};
    const std::string rest = text.substr(1);
    if (!rest.empty() && rest != ":" && rest != ":/" && rest != ":\\") return {};
    return std::string(1, static_cast<char>(std::toupper(static_cast<unsigned char>(text[0])))) + ":";
}

#ifdef _WIN32

DiskKind kindOf(char letter)
{
    const std::string path = std::string("\\\\.\\") + letter + ":";
    // No access is asked for: only the properties are read, which any user may do.
    const HANDLE disk = CreateFileA(path.c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
    if (disk == INVALID_HANDLE_VALUE) return DiskKind::Unknown;

    DWORD got = 0;
    STORAGE_PROPERTY_QUERY query{};
    query.QueryType = PropertyStandardQuery;

    STORAGE_BUS_TYPE bus = BusTypeUnknown;
    query.PropertyId = StorageDeviceProperty;
    alignas(STORAGE_DEVICE_DESCRIPTOR) unsigned char answer[1024] = {};
    if (DeviceIoControl(disk, IOCTL_STORAGE_QUERY_PROPERTY, &query, sizeof(query), answer, sizeof(answer), &got, nullptr) &&
        got >= sizeof(STORAGE_DEVICE_DESCRIPTOR))
        bus = reinterpret_cast<const STORAGE_DEVICE_DESCRIPTOR*>(answer)->BusType;

    query.PropertyId = StorageDeviceSeekPenaltyProperty;
    DEVICE_SEEK_PENALTY_DESCRIPTOR seek{};
    const bool knows = DeviceIoControl(disk, IOCTL_STORAGE_QUERY_PROPERTY, &query, sizeof(query), &seek, sizeof(seek),
                                       &got, nullptr) && got >= sizeof(seek);
    CloseHandle(disk);

    if (bus == BusTypeUsb || bus == BusType1394) return DiskKind::External;
    if (bus == BusTypeNvme) return DiskKind::Nvme;
    if (!knows) return DiskKind::Unknown;
    return seek.IncursSeekPenalty ? DiskKind::Mechanical : DiskKind::Ssd;
}

/**
 * One folder per working directory, so that two copies of the program running at once do not write
 * the same file.
 */
std::string ownFolderName()
{
    std::error_code ec;
    const fs::path here = fs::current_path(ec);
    uint32_t hash = 2166136261u;
    for (const wchar_t c : here.wstring()) hash = (hash ^ static_cast<uint32_t>(std::towlower(c))) * 16777619u;
    char tail[16];
    std::snprintf(tail, sizeof(tail), "%08x", hash);
    return tail;
}

std::string folderOn(char letter, char system)
{
    const std::string own = "rasterization_ooc/" + ownFolderName();
    char local[MAX_PATH] = {};
    // The root of the system disk is not a place for user files.
    if (letter == system && GetEnvironmentVariableA("LOCALAPPDATA", local, MAX_PATH) > 0 &&
        std::toupper(static_cast<unsigned char>(local[0])) == letter)
        return fs::path(local).generic_string() + "/" + own;
    return std::string(1, letter) + ":/" + own;
}

#endif

} // namespace

const char* diskKindName(DiskKind kind)
{
    switch (kind) {
        case DiskKind::Mechanical: return "mechanical";
        case DiskKind::External:   return "external";
        case DiskKind::Ssd:        return "SSD";
        case DiskKind::Nvme:       return "NVMe SSD";
        default:                   return "unknown";
    }
}

std::vector<DataDisk> findDataDisks()
{
    std::vector<DataDisk> disks;
#ifdef _WIN32
    char windows[MAX_PATH] = "C";
    GetWindowsDirectoryA(windows, MAX_PATH);
    const char system = static_cast<char>(std::toupper(static_cast<unsigned char>(windows[0])));
    std::error_code ec;
    const std::string here = fs::current_path(ec).root_name().string();
    const DWORD present = GetLogicalDrives();
    for (char letter = 'A'; letter <= 'Z'; letter++) {
        const std::string root = std::string(1, letter) + ":\\";
        if (!(present >> (letter - 'A') & 1u)) continue;
        const UINT type = GetDriveTypeA(root.c_str());
        if (type != DRIVE_FIXED && type != DRIVE_REMOVABLE) continue;
        const fs::space_info space = fs::space(root, ec);
        if (ec) continue;  // an empty card reader
        DataDisk disk;
        disk.name = std::string(1, letter) + ":";
        disk.kind = type == DRIVE_REMOVABLE ? DiskKind::External : kindOf(letter);
        disk.freeBytes = space.available;
        disk.current = diskName(here) == disk.name;
        disk.folder = disk.current ? kLocalFolder : folderOn(letter, system);
        disk.usedBytes = dataFilesBytes(disk.folder);
        disks.push_back(disk);
    }
#endif
    return disks;
}

int chooseDisk(const std::vector<DataDisk>& disks, uint64_t needed)
{
    int best = -1;
    const auto rank = [&](int i) {
        const DataDisk& d = disks[static_cast<std::size_t>(i)];
        return std::make_tuple(d.kind != DiskKind::External, static_cast<int>(d.kind), d.current, d.freeBytes + d.usedBytes);
    };
    for (int i = 0; i < static_cast<int>(disks.size()); i++) {
        const DataDisk& d = disks[static_cast<std::size_t>(i)];
        if (!hasRoom(d, needed)) continue;
        if (best < 0 || rank(i) > rank(best)) best = i;
    }
    return best;
}

bool hasRoom(const DataDisk& disk, uint64_t needed)
{
    return disk.freeBytes + disk.usedBytes >= needed;
}

int findDisk(const std::vector<DataDisk>& disks, const std::string& name)
{
    const std::string wanted = diskName(name);
    for (std::size_t i = 0; i < disks.size(); i++)
        if (!wanted.empty() && disks[i].name == wanted) return static_cast<int>(i);
    return -1;
}

uint64_t dataBytes(uint64_t atoms)
{
    return atoms * 22 + (uint64_t(2) << 30);  // the block file takes 21 bytes per atom
}

DataPlace placeData(const std::string& setting, const std::string& chosen, const std::vector<DataDisk>& disks,
                    uint64_t needed)
{
    DataPlace place;
    const bool automatic = setting.empty() || setting == "auto";
    if (!automatic && diskName(setting).empty()) {
        place.folder = setting;
        place.reason = "folder of the configuration";
        return place;
    }
    const std::string wanted = automatic ? chosen : setting;
    if (!wanted.empty()) {
        place.disk = findDisk(disks, wanted);
        place.reason = automatic ? "chosen in the interface" : "disk of the configuration";
        if (place.disk < 0) place.reason = "disk " + wanted + " not found, automatic";
        else if (!hasRoom(disks[static_cast<std::size_t>(place.disk)], needed)) {
            place.disk = -1;
            place.reason = "no room in " + wanted + ", automatic";
        }
    }
    if (place.disk < 0) {
        place.disk = chooseDisk(disks, needed);
        if (place.reason.empty()) place.reason = "automatic";
    }
    if (place.disk < 0) {
        place.folder = kLocalFolder;  // preparing the scene says that there is no room
        return place;
    }
    place.folder = disks[static_cast<std::size_t>(place.disk)].folder;
    return place;
}

std::string loadChosenDisk()
{
    std::ifstream file(kChoiceFile);
    std::string name;
    std::getline(file, name);
    return diskName(name);
}

void saveChosenDisk(const std::string& name)
{
    std::error_code ec;
    if (diskName(name).empty()) fs::remove(kChoiceFile, ec);
    else std::ofstream(kChoiceFile) << diskName(name) << "\n";
}

uint64_t dataFilesBytes(const std::string& folder)
{
    uint64_t bytes = 0;
    for (const char* name : kDataFiles) {
        std::error_code ec;
        const uintmax_t size = fs::file_size(fs::path(folder) / name, ec);
        if (!ec) bytes += size;
    }
    return bytes;
}

void removeDataFiles(const std::string& folder)
{
    std::error_code ec;
    for (const char* name : kDataFiles) fs::remove(fs::path(folder) / name, ec);
    fs::remove(folder, ec);  // only when it is empty
}

} // namespace ooc
