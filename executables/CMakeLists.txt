# ==============================================================================
# executables/CMakeLists.txt - Configuración de todos los ejecutables
# ==============================================================================
#
# Este archivo organiza los ejecutables por versión/tipo:
#   - Sequential:          Versión 100% CPU (OpenMP)
#   - First Parallel:      Primera versión con OpenGL compute shaders
#   - Second Parallel:     Segunda versión con OpenGL compute shaders
#   - Standard:            Pipeline estándar de OpenGL
#   - CUDA Hybrid Binning: Tile binning por ordenamiento (CUB)
#   - CUDA Out-of-Core:    Streaming de octree
#   - CUDA OptiX:          Baseline de ray tracing (opcional)
#
# ==============================================================================

# Agregar subdirectorios según las opciones de build activadas
if(BUILD_SEQUENTIAL_VERSION)
    add_subdirectory(sequential)
endif()

if(BUILD_FST_PARALLEL_VERSION)
    add_subdirectory(fst_parallel)
endif()

if(BUILD_SND_PARALLEL_VERSION)
    add_subdirectory(snd_parallel)
endif()

if(BUILD_STANDARD_VERSION)
    add_subdirectory(standard)
endif()

if(BUILD_CUDA_VERSION)
    add_subdirectory(cuda_hybrid_binning)
    add_subdirectory(cuda_outofcore)
endif()

if(BUILD_OPTIX_VERSION)
    add_subdirectory(cuda_optix)
endif()

# Todas las versiones en una sola ventana. Va al final porque usa las anteriores.
if(BUILD_SEQUENTIAL_VERSION AND BUILD_FST_PARALLEL_VERSION AND BUILD_SND_PARALLEL_VERSION AND BUILD_STANDARD_VERSION)
    add_subdirectory(molecular_viewer)
endif()
