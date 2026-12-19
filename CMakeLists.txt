# ==============================================================================
# CMakeLists.txt - Proyecto de Rasterización por Software
# ==============================================================================
#
# Este proyecto implementa varias versiones de un rasterizador:
#
#   1. SEQUENTIAL    - Rasterización en CPU (OpenMP)
#   2. FST_PARALLEL  - Primera versión con OpenGL compute shaders
#   3. SND_PARALLEL  - Segunda versión con OpenGL compute shaders
#   4. STANDARD      - Pipeline estándar de OpenGL
#   5. CUDA_HYBRID_BINNING - Rasterización híbrida por tiles con CUDA
#   6. CUDA_OUTOFCORE - Out-of-core octree streaming con CUDA
#
# Uso:
#   cmake -B build -DBUILD_SEQUENTIAL_VERSION=ON -DBUILD_CUDA_VERSION=OFF
#   cmake --build build
#
# ==============================================================================

cmake_minimum_required(VERSION 3.20)

project(rasterization_software LANGUAGES CXX C)

# CUDA 13 no acepta el preprocesador tradicional de MSVC (error C1189 en cccl). Va en
# CMAKE_CUDA_FLAGS_INIT para que también lo use la prueba del compilador.
if(MSVC)
    string(APPEND CMAKE_CUDA_FLAGS_INIT " -Xcompiler=/Zc:preprocessor")
endif()

# Detectar si CUDA está disponible para habilitarlo condicionalmente. Debe ir después de
# project(): antes no se conoce CMAKE_MAKE_PROGRAM y con Ninja la detección siempre falla.
include(CheckLanguage)
check_language(CUDA)

if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    set(CUDA_AVAILABLE ON)
else()
    set(CUDA_AVAILABLE OFF)
    message(STATUS "CUDA no encontrado - versiones CUDA deshabilitadas")
endif()

# ==============================================================================
# OPCIONES DE BUILD
# ==============================================================================
# Activa/desactiva las versiones que deseas compilar

option(BUILD_SEQUENTIAL_VERSION   "Compilar versión secuencial (CPU)"              ON)
option(BUILD_FST_PARALLEL_VERSION "Compilar primera versión paralela (OpenGL)"     ON)
option(BUILD_SND_PARALLEL_VERSION "Compilar segunda versión paralela (OpenGL)"     ON)
option(BUILD_STANDARD_VERSION     "Compilar versión estándar del pipeline OpenGL"  ON)
option(BUILD_CUDA_VERSION         "Compilar versiones con CUDA interop"            ${CUDA_AVAILABLE})
option(BUILD_OPTIX_VERSION        "Compilar el baseline de ray tracing (descarga las cabeceras de OptiX)" OFF)

# Validar que CUDA esté disponible si se solicita BUILD_CUDA_VERSION
if(BUILD_CUDA_VERSION AND NOT CUDA_AVAILABLE)
    message(WARNING "CUDA no está disponible - BUILD_CUDA_VERSION se desactivará")
    set(BUILD_CUDA_VERSION OFF)
endif()
if(BUILD_OPTIX_VERSION AND NOT BUILD_CUDA_VERSION)
    message(WARNING "OptiX necesita las versiones CUDA - BUILD_OPTIX_VERSION se desactivará")
    set(BUILD_OPTIX_VERSION OFF)
endif()

# ==============================================================================
# INFORMACIÓN DE CONFIGURACIÓN
# ==============================================================================

message(STATUS "")
message(STATUS "============================================================")
message(STATUS "  Proyecto de Rasterización por Software")
message(STATUS "============================================================")
message(STATUS "")
message(STATUS "Versiones a compilar:")
message(STATUS "  - Sequential (CPU):       ${BUILD_SEQUENTIAL_VERSION}")
message(STATUS "  - First Parallel (OpenGL): ${BUILD_FST_PARALLEL_VERSION}")
message(STATUS "  - Second Parallel (OpenGL): ${BUILD_SND_PARALLEL_VERSION}")
message(STATUS "  - Standard Pipeline:       ${BUILD_STANDARD_VERSION}")
message(STATUS "  - CUDA Interop:            ${BUILD_CUDA_VERSION}")
message(STATUS "")

# ==============================================================================
# INCLUIR MÓDULOS CMAKE
# ==============================================================================

# Configuración de compiladores (C++20, CUDA 17)
include(${CMAKE_SOURCE_DIR}/cmake/CompilerSettings.cmake)

# ==============================================================================
# BIBLIOTECAS DEL PROYECTO
# ==============================================================================

# Dependencias externas (OpenGL, SDL3, GLM, ImGui, chemfiles)
include(${CMAKE_SOURCE_DIR}/cmake/Dependencies.cmake)

# Configuración de CUDA (arquitecturas, flags)
if(BUILD_CUDA_VERSION)
include(${CMAKE_SOURCE_DIR}/cmake/CUDASettings.cmake)
endif()

# Perfilador propio (opcional)
include(${CMAKE_SOURCE_DIR}/cmake/Profiler.cmake)

add_subdirectory(src)

# Configuración de directorios de salida
include(${CMAKE_SOURCE_DIR}/cmake/OutputDirectories.cmake)


# ==============================================================================
# EJECUTABLES
# ==============================================================================

add_subdirectory(executables)

# ==============================================================================
# POST-BUILD: Assets y directorios
# ==============================================================================

# Copiar assets al directorio de build
setup_assets_copy()

# Crear estructura de directorios para media
setup_media_directories()

# ==============================================================================
# RESUMEN FINAL
# ==============================================================================

message(STATUS "")
message(STATUS "============================================================")
message(STATUS "  Configuración completada")
message(STATUS "============================================================")
message(STATUS "")
message(STATUS "Directorio de build:    ${CMAKE_BINARY_DIR}")
message(STATUS "Ejecutables en:         ${CMAKE_BINARY_DIR}/bin/")
message(STATUS "")
if(BUILD_CUDA_VERSION)
    message(STATUS "Arquitecturas CUDA:     ${CUDA_ARCH}")
endif()
message(STATUS "")

# ==============================================================================
# TESTS (CPU only, see tests/README.md)
# ==============================================================================

option(BUILD_TESTING "Build the CPU unit tests" ON)
if(BUILD_TESTING)
    enable_testing()
    add_subdirectory(tests)
endif()
