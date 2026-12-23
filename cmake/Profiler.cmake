# ==============================================================================
# Profiler.cmake - Perfilador propio (docs/profiler.md)
# ==============================================================================
# Apagado no se descarga ni se compila nada, y las marcas de render/profiling.h quedan vacías.

option(RASTER_PROFILER "Compilar el perfilador (descarga rastersoft-profiler)" OFF)
# Las líneas que graban por SM cuestan algo en los kernels aunque no se grabe, así que van en una compilación aparte.
option(RASTER_PROFILER_SM "Compilar los kernels de CUDA para grabar qué SM ejecuta cada bloque (PF_SM_KERNEL)" OFF)

if(RASTER_PROFILER)
    include(FetchContent)
    # Para usar una copia local: -DFETCHCONTENT_SOURCE_DIR_RASTERSOFT_PROFILER=<carpeta>
    FetchContent_Declare(rastersoft_profiler
        GIT_REPOSITORY https://github.com/SeaMira/rastersoft-profiler.git
        GIT_TAG        e73134f11edeb21c4ffce727f7310f4c06e83d32
    )
    # Los kernels y copias de CUDA se graban con CUPTI (otra descarga, 14 MB).
    set(RSP_CUDA ${BUILD_CUDA_VERSION} CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(rastersoft_profiler)
    # Define PF_ENABLED en todo lo que enlaza con las bibliotecas del proyecto.
    link_libraries(rastersoft_profiler)
    if(RASTER_PROFILER_SM)
        add_compile_definitions(RASTER_PROFILER_SM)
    endif()
elseif(RASTER_PROFILER_SM)
    message(FATAL_ERROR "RASTER_PROFILER_SM necesita RASTER_PROFILER=ON")
endif()
