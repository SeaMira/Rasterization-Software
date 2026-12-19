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
        GIT_TAG        b84d34148c3bac5c0f2dbbea915864aa4a893e00
    )
    FetchContent_MakeAvailable(rastersoft_profiler)
    # Define PF_ENABLED en todo lo que enlaza con las bibliotecas del proyecto.
    link_libraries(rastersoft_profiler)
endif()
