# ==============================================================================
# Profiler.cmake - Perfilador propio (docs/profiler.md)
# ==============================================================================
# Apagado no se descarga ni se compila nada, y las marcas de render/profiling.h quedan vacías.

option(RASTER_PROFILER "Compilar el perfilador (descarga rastersoft-profiler)" OFF)

if(RASTER_PROFILER)
    include(FetchContent)
    # Para usar una copia local: -DFETCHCONTENT_SOURCE_DIR_RASTERSOFT_PROFILER=<carpeta>
    FetchContent_Declare(rastersoft_profiler
        GIT_REPOSITORY https://github.com/SeaMira/rastersoft-profiler.git
        GIT_TAG        474e905c5f31acb54c35b0c9577c16ccc530d441
    )
    # Los kernels y copias de CUDA se graban con CUPTI (otra descarga, 14 MB).
    set(RSP_CUDA ${BUILD_CUDA_VERSION} CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(rastersoft_profiler)
    # Define PF_ENABLED en todo lo que enlaza con las bibliotecas del proyecto.
    link_libraries(rastersoft_profiler)
endif()
