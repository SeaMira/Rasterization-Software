#ifndef SCENE_CONFIG_LOADER_H
#define SCENE_CONFIG_LOADER_H

#include <string>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

#include "molecule_loader/frame_mode.h"

/** True for the scene types SceneSettings::sceneType may hold. */
inline bool isKnownSceneType(const std::string& type)
{
    return type == "LOADED_SCENE" || type == "GRID_SCENE" || type == "PACKAGE_SCENE" ||
           type == "ASSEMBLY_SCENE";
}

/** True for the view.color_mode values ViewSettings::colorMode may hold. */
inline bool isKnownColorMode(const std::string& mode)
{
    return mode == "uniform" || mode == "cpk";
}

/** True for the view.representation values ViewSettings::representation may hold. */
inline bool isKnownRepresentation(const std::string& name)
{
    return name == "default" || name == "ball_and_stick" || name == "space_filling" || name == "licorice";
}

/**
 * @struct ViewSettings
 * @brief Initial state of the viewer's view controls (optional "view" section).
 *
 * The defaults reproduce the picture of a config that has no such section.
 */
struct ViewSettings
{
    std::string colorMode = "uniform";       ///< "uniform" or "cpk".
    std::string representation = "default";  ///< "default", "ball_and_stick", "space_filling" or "licorice".
    bool cylinderCaps = false;
    bool ambientOcclusion = false;
    bool ambientOcclusionBlur = true;        ///< Smooths the occlusion; no effect without it.
    bool outlines = false;
    float trajectoryFps = 10.0f;             ///< Playback speed of multi-frame files.
};

/**
 * @struct SceneSettings
 * @brief Structure containing all scene configuration parameters.
 * 
 * Loaded from a JSON file, so that nothing has to be recompiled to change them.
 */
struct SceneSettings
{
    // Scene type and file
    std::string sceneType = "LOADED_SCENE";  // "LOADED_SCENE", "GRID_SCENE", "PACKAGE_SCENE", "ASSEMBLY_SCENE"
    std::string sceneFile = "1AGA.mmtf";
    int sphereCount = 552008;
    int cylinderCount = 519767;
    /** "merge_all" (default), "first" or a frame index. See assets/config/README.md. */
    std::string frameMode = "merge_all";
    /** Places the scene as a lattice of copies. Only the out-of-core pipeline draws more than 100 M atoms. */
    int copiesX = 1, copiesY = 1, copiesZ = 1;

    // Grid settings
    int gridWidth = 10;
    int gridHeight = 10;
    int gridDepth = 10;

    // Benchmark settings
    int interleaveWidth = 5;
    int interleaveHeight = 5;
    int interleaveAngle = 8;
    int interleaveZ = 5;
    int interleaveY = 5;
    float radiusFactor = 2.0f;

    // Geometry settings
    float separation = 2.0f;
    float sphereRadius = 0.5f;
    float cylinderRadius = 0.2f;

    // Render settings
    int screenWidth = 1024;
    int screenHeight = 1024;
    bool withOcclusionCulling = false;
    int downsampleLevel = 4;
    int workGroupSizePerPixelX = 16;
    int workGroupSizePerPixelY = 16;
    int workGroupSizePerSphere = 256;
    int workGroupSizePerCylinder = 256;

    // Profiler settings
    float timerDuration = 48.0f;
    bool benchmarkingEnabled = false;

    // Viewer settings
    ViewSettings view;

    // Out-of-core settings
    int oocAtomsPerBlock       = 512;
    int oocMaxOctreeDepth      = 10;
    int oocBlocksPerLeaf       = 4;
    int oocMaxBlockPoolSlots   = 2048;
    /** Blocks in view the lists have room for at first; they grow when a frame sees more. 0: the whole scene. */
    int oocMaxVisibleBlocks    = 1 << 18;
    int oocMaxRequestsPerFrame = 1024;
    float oocVisibilityThreshold = 0.01f;
    // "none", "probabilistic", "probabilistic_overlap", "hiz", "hiz_probabilistic", "hiz_two_phase"
    std::string oocOcclusionMethod = "none";
    // "bvh" (SAH BVH over the atoms, defines the blocks) or "octree" (Morton blocks grouped by octants)
    std::string oocHierarchy = "bvh";
    // Fill the pool before the first frame instead of loading blocks as they are seen
    bool oocPreload = false;
    /** Where the block file goes: "auto" (the fastest disk with room), a disk ("S:") or a folder. */
    std::string oocDataDir = "auto";
    /** Blocks read from the disk at the same time. */
    int oocIoThreads = 32;
    /** Blocks that follow each other in the file and one read may bring; 1: each on its own. */
    int oocReadTogether = 8;
    /** Blocks in the disk in the compact form (positions rounded to 1/4096); false: every float as it is. */
    bool oocCompactBlocks = true;
    /** Atoms of 8 bytes in the pool of the GPU instead of 21; needs oocCompactBlocks. */
    bool oocCompactPool = false;
    /** What a far group of atoms, or a block on its way, is drawn as: "ellipsoids" or "spheres" (one per block). */
    std::string oocProxies = "ellipsoids";
    /** 1, 2, 4 or 8. */
    int oocEllipsoidsPerBlock = 8;
    /** A group that covers less than this part of the screen is drawn that way; 0: none. */
    float oocLodArea = 0.005f;
    /** Scenes with placements are prepared in parts of at most this many atoms (about 50 B of RAM each). */
    int oocAtomsPerPart = 32 << 20;

    /** If > 0, accumulate OOC metrics over this many frames, then append one CSV row. */
    int oocStatsAccumulateFrames = 0;
    /** Output path for batch statistics (append mode). */
    std::string oocStatsCsvPath = "media/csv/cuda_outofcore/ooc_stats_batch.csv";

    /** If non-empty, append one CSV row with preprocess timings, host sizes, and estimated VRAM after init. */
    std::string oocPreprocessStatsCsvPath = "media/csv/cuda_outofcore/ooc_preprocess_metrics.csv";

    /**
     * @brief Gets the full path to the scene file.
     * @return Filesystem path to the scene file.
     */
    std::filesystem::path getScenePath() const 
    {
        return std::filesystem::path("assets/molecules") / sceneFile;
    }
};

/**
 * @class SceneConfigLoader
 * @brief Loads scene configuration from a JSON file.
 * 
 * This class provides functionality to load scene configuration from a JSON file,
 * eliminating the need to recompile the project when changing scene parameters.
 */
class SceneConfigLoader
{
public:
    /**
     * @brief Default constructor.
     */
    SceneConfigLoader() = default;

    /**
     * @brief Loads configuration from a JSON file.
     * 
     * @param configPath Path to the JSON configuration file.
     * @return SceneSettings structure with loaded values.
     * @throws std::runtime_error if the file cannot be read or parsed.
     */
    static SceneSettings loadFromFile(const std::string& configPath);

    /**
     * @brief Loads configuration from the default config file.
     * 
     * Uses "assets/config/scene_config.json" as the default path.
     * 
     * @return SceneSettings structure with loaded values.
     */
    static SceneSettings loadDefault();

    /**
     * @brief Saves current settings to a JSON file.
     * 
     * @param settings The settings to save.
     * @param configPath Path to the output JSON file.
     */
    static void saveToFile(const SceneSettings& settings, const std::string& configPath);

private:
    /**
     * @brief Parses a JSON string value.
     */
    static std::string parseString(const std::string& json, const std::string& key, const std::string& defaultValue);

    /**
     * @brief Parses a JSON integer value.
     */
    static int parseInt(const std::string& json, const std::string& key, int defaultValue);

    /**
     * @brief Parses a JSON float value.
     */
    static float parseFloat(const std::string& json, const std::string& key, float defaultValue);

    /**
     * @brief Parses a JSON boolean value.
     */
    static bool parseBool(const std::string& json, const std::string& key, bool defaultValue);
};

#endif // SCENE_CONFIG_LOADER_H
