#ifndef _BASIC_LOADER_H_
#define _BASIC_LOADER_H_

#include <iostream>              // std::cout, std::cerr
#include <stdexcept>             // std::runtime_error
#include <filesystem>            // std::filesystem::path, exists
#include <vector>                // std::vector
#include <unordered_map>         // std::unordered_map
#include <unordered_set>         // std::unordered_set
#include <utility>               // std::pair, std::swap
#include <functional>            // std::hash
#include <algorithm>             // std::find (si lo mantienes en alguna parte)
#include <cstdint>               // uint8_t
#include <string>                // std::string

#include <chemfiles.hpp>         // chemfiles::Trajectory, chemfiles::Frame, etc.
#include <glm/vec4.hpp>          // glm::vec4

/**
 * @struct BondHash
 * @brief Hash for pairs of ints representing bonds
 */
struct BondHash 
{

    /**
     * @brief Hashing operator for integers pairs
     */
    std::size_t operator()(const std::pair<int,int>& bond) const noexcept 
    {
        // Combina los hashes de los dos enteros
        std::size_t h1 = std::hash<int>{}(bond.first);
        std::size_t h2 = std::hash<int>{}(bond.second);
        return h1 ^ (h2 << 1); // mezcla simple
    }
};

/**
 * @struct BondEqual
 * @brief Structure for operating equality between bonds
 */
struct BondEqual 
{
    /**
     * @brief Equality operator for integer pairs
     */
    bool operator()(const std::pair<int,int>& a, const std::pair<int,int>& b) const noexcept 
    {
        return a.first == b.first && a.second == b.second;
    }
};

// Usamos hash para evitar duplicados rápidamente
/**
 * @struct Vec4Hash
 * @brief Estructura de hashing for vec4 structure (atoms positions and radius)
 */
struct Vec4Hash 
{

    /**
     * @brief Hashing operator for vec4
     */
    std::size_t operator()(const glm::vec4& v) const noexcept 
    {
        std::size_t h1 = std::hash<float>{}(v.x);
        std::size_t h2 = std::hash<float>{}(v.y);
        std::size_t h3 = std::hash<float>{}(v.z);
        std::size_t h4 = std::hash<float>{}(v.w);
        return h1 ^ (h2 << 1) ^ (h3 << 2) ^ (h4 << 3);
    }
};

/**
 * @struct Vec4Equal
 * @brief Equility operator's structure for hashing vec4 
 */
struct Vec4Equal 
{
    /**
     * @brief Equality operator for vec4
     */
    bool operator()(const glm::vec4& a, const glm::vec4& b) const noexcept 
    {
        return a.x == b.x && a.y == b.y && a.z == b.z && a.w == b.w;
    }
};

/** Frame selector meaning "merge every frame of the file into one scene". */
inline constexpr int kMergeAllFrames = -1;

/**
 * @brief Parses a frame mode: "merge_all", "first" or a zero-based frame index.
 *
 * "merge_all" superimposes all the models of a multi-model file (identical atoms are
 * de-duplicated by position and radius); it is the historical behavior the benchmarks use.
 * "first" is the correct choice for visualization.
 *
 * @return kMergeAllFrames or the index of the frame to load.
 * @throws std::runtime_error for anything else.
 */
int parseFrameMode(const std::string& mode);

/**
 * @class ChemFilesLoader
 * @brief A class to load and process chemical file data using the ChemFiles library.
 * 
 * This class provides functionality to load chemical files, store sphere information (positions and radiuses),
 * and prepare the ChemFiles library for use. The loader interacts with files on the filesystem and
 * processes them into a usable format.
 */
class ChemFilesLoader
{
public:
    /**
     * @brief Default constructor for the ChemFilesLoader class.
     * 
     * Initializes a default instance of the loader.
     */
    ChemFilesLoader() = default;

    /**
     * @brief Constructs a ChemFilesLoader instance with a specified file path.
     * 
     * Initializes a loader instance and loads the chemical file at the specified path.
     * 
     * @param path The path to the chemical file to be loaded.
     * @param frame Frame index to load, or kMergeAllFrames.
     */
    ChemFilesLoader(const std::filesystem::path & path, int frame = kMergeAllFrames);

    /**
     * @brief Deleted copy constructor.
     * 
     * The copy constructor is deleted to prevent copying of ChemFilesLoader instances.
     */
    ChemFilesLoader(const ChemFilesLoader&) = delete;

    /**
     * @brief Deleted copy assignment operator.
     * 
     * The copy assignment operator is deleted to prevent assignment of ChemFilesLoader instances.
     */
    ChemFilesLoader& operator=(const ChemFilesLoader&) = delete;

    /**
     * @brief Move constructor for the ChemFilesLoader class.
     * @note This constructor transfers ownership of resources.
     */
    ChemFilesLoader(ChemFilesLoader&&) noexcept = default;

    /**
     * @brief Move assignment operator for the ChemFilesLoader class.
     * @note This operator transfers ownership of resources.
     */
    ChemFilesLoader& operator=(ChemFilesLoader&&) noexcept = default;

    /**
     * @brief Destructor for the ChemFilesLoader class.
     * 
     * Cleans up any resources held by the instance.
     */
    ~ChemFilesLoader() = default;

    /**
     * @brief Prepares the ChemFiles library for use.
     * 
     * This function is responsible for any initialization required for ChemFiles to function properly.
     * Rises a callback for any warning.
     */
    static void prepareChemfiles(); 
    
    /**
     * @brief Loads the chemical data from the specified file path.
     * @param path The path to the chemical file to load.
     * @param frame Frame index to load, or kMergeAllFrames.
     * 
     * This function processes the specified file and stores the necessary data (specifically the atoms positions and radiuses).
     */
    void load( const std::filesystem::path & path, int frame = kMergeAllFrames );

    /**
     * @brief Returns a reference to the vector of sphere position data.
     * @return A reference to a vector of glm::vec4 containing the sphere positions and their radius.
     * 
     * Atoms are represented as spheres, so sphere positions are stored as glm::vec4, where the x, y, z coordinates represent the 
     * position, and the w component the radius.
     */
    std::vector<glm::vec4> & getSphereInfo();

    /**
     * @brief Returns a reference to the vector of bonds data.
     * @return A reference to a vector of std::pair<int, int> containing the bonds between atoms.
     * 
     * Bonds are represented as pairs of indexes between atoms.
     */
    std::vector<std::pair<int, int>> & getBondsInfo();

    /**
     * @brief Returns the atomic number of each sphere (0 if unknown), parallel to getSphereInfo().
     */
    const std::vector<uint8_t> & getAtomicNumbers() const { return m_atomicNumbers; }

    /**
     * @brief Returns the number of bonds in the loaded data.
     * @return The number of bonds.
     * 
     * This function returns the number of bonds loaded from the chemical file.
     */
    inline int getBondsAmount() { return m_bonds.size(); } 

    /**
     * @brief Returns the extremes of the bond/cylinder at the given index.
     * @param index The index of the bond/cylinder.
     * @return A pair of glm::vec4 containing the extremes of the bond/cylinder.
     */
    std::pair<glm::vec4, glm::vec4> getBond(int index) const; /**< Returns the cilinder at the given index. */

private:
    std::vector<glm::vec4> m_positions; /**< A vector of glm::vec4 containing the sphere positions and their radius. Each sphere represents an atom. */
    std::vector<std::pair<int, int>> m_bonds; /**< Bonds as pairs of indices into m_positions. */
    std::vector<uint8_t> m_atomicNumbers; /**< Atomic number of each entry of m_positions. */

};

#endif // _BASIC_LOADER_H_