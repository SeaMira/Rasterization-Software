# ==============================================================================
# src/CMakeLists.txt - Bibliotecas del proyecto de rasterización
# ==============================================================================
# 
# Este archivo define las bibliotecas principales del proyecto:
#   - lib_core      : Componentes comunes (UI, UX, visualización, geometría)
#   - lib_sequential: Funciones específicas para versión secuencial CPU
#   - lib_parallel  : Funciones específicas para versiones paralelas OpenGL
#   - lib_cuda      : Wrappers para interop CUDA-OpenGL
#
# ==============================================================================

# ==============================================================================
# SECCIÓN 1: Biblioteca Core (componentes compartidos)
# ==============================================================================

set(CORE_HEADERS
    # Algorithms
    ${CMAKE_SOURCE_DIR}/include/algorithms/frustum_cull.h
    ${CMAKE_SOURCE_DIR}/include/algorithms/occlusion_cull.h
    
    # Geometry
    ${CMAKE_SOURCE_DIR}/include/geometry/cylinder/cylinder.h
    
    # Molecule Loader
    ${CMAKE_SOURCE_DIR}/include/molecule_loader/basic_loader.h
    ${CMAKE_SOURCE_DIR}/include/molecule_loader/trajectory.h
    
    # UI
    ${CMAKE_SOURCE_DIR}/include/ui/components/scene_info.h
    ${CMAKE_SOURCE_DIR}/include/ui/components/camera_info.h
    ${CMAKE_SOURCE_DIR}/include/ui/components/input_info.h
    ${CMAKE_SOURCE_DIR}/include/ui/components/benchmark_info.h
    ${CMAKE_SOURCE_DIR}/include/ui/components/callback.h
    ${CMAKE_SOURCE_DIR}/include/ui/app_ui.h
    ${CMAKE_SOURCE_DIR}/include/ui/component.h
    ${CMAKE_SOURCE_DIR}/include/ui/element.h
    
    # Scene
    ${CMAKE_SOURCE_DIR}/include/scene/scene_data.h
    ${CMAKE_SOURCE_DIR}/include/scene/placement.h
    ${CMAKE_SOURCE_DIR}/include/scene/style.h

    # Utils
    ${CMAKE_SOURCE_DIR}/include/utils/math_defines.h
    ${CMAKE_SOURCE_DIR}/include/utils/scene_config_loader.h
    
    # UX
    ${CMAKE_SOURCE_DIR}/include/ux/camera_controller.h
    ${CMAKE_SOURCE_DIR}/include/ux/camera.h
    ${CMAKE_SOURCE_DIR}/include/ux/input.h
    ${CMAKE_SOURCE_DIR}/include/ux/cinematic/camera_controlled_movement.h
    ${CMAKE_SOURCE_DIR}/include/ux/cinematic/benchmark.h
    ${CMAKE_SOURCE_DIR}/include/ux/cinematic/checkpoint_file.h
    ${CMAKE_SOURCE_DIR}/include/ux/profiler/profiler.h
    ${CMAKE_SOURCE_DIR}/include/ux/harness/harness.h
    
    # Visualization (OpenGL)
    ${CMAKE_SOURCE_DIR}/include/vis/compute_shader_program.h
    ${CMAKE_SOURCE_DIR}/include/vis/shader_program.h
    ${CMAKE_SOURCE_DIR}/include/vis/window.h
    
    # Application
    ${CMAKE_SOURCE_DIR}/include/appSDLGL.h

    # Renderer interface and the viewer shared by every pipeline
    ${CMAKE_SOURCE_DIR}/include/render/renderer.h
    ${CMAKE_SOURCE_DIR}/include/render/viewer.h
    ${CMAKE_SOURCE_DIR}/include/render/post_effects.h
    ${CMAKE_SOURCE_DIR}/include/render/param.h
    ${CMAKE_SOURCE_DIR}/include/render/param_widget.h

    # Configuration (header-only, used by std_gpu_cull)
)

set(CORE_SOURCES
    # Algorithms
    ${CMAKE_SOURCE_DIR}/src/algorithms/frustum_cull.cpp
    ${CMAKE_SOURCE_DIR}/src/algorithms/occlusion_cull.cpp
    
    # Geometry
    ${CMAKE_SOURCE_DIR}/src/geometry/cylinder/cylinder.cpp
    
    # Molecule Loader
    ${CMAKE_SOURCE_DIR}/src/molecule_loader/basic_loader.cpp
    ${CMAKE_SOURCE_DIR}/src/molecule_loader/trajectory.cpp
    
    # UI
    ${CMAKE_SOURCE_DIR}/src/ui/components/scene_info.cpp
    ${CMAKE_SOURCE_DIR}/src/ui/components/camera_info.cpp
    ${CMAKE_SOURCE_DIR}/src/ui/components/input_info.cpp
    ${CMAKE_SOURCE_DIR}/src/ui/components/benchmark_info.cpp
    ${CMAKE_SOURCE_DIR}/src/ui/app_ui.cpp
    ${CMAKE_SOURCE_DIR}/src/ui/component.cpp
    
    # Scene
    ${CMAKE_SOURCE_DIR}/src/scene/scene_data.cpp
    ${CMAKE_SOURCE_DIR}/src/scene/assembly.cpp
    ${CMAKE_SOURCE_DIR}/src/scene/style.cpp
    ${CMAKE_SOURCE_DIR}/src/scene/generators.cpp
    ${CMAKE_SOURCE_DIR}/src/scene/checkpoints.cpp

    # Utils
    ${CMAKE_SOURCE_DIR}/src/utils/math_defines.cpp
    ${CMAKE_SOURCE_DIR}/src/utils/scene_config_loader.cpp
    
    # UX
    ${CMAKE_SOURCE_DIR}/src/ux/camera_controller.cpp
    ${CMAKE_SOURCE_DIR}/src/ux/camera.cpp
    ${CMAKE_SOURCE_DIR}/src/ux/input.cpp
    ${CMAKE_SOURCE_DIR}/src/ux/cinematic/camera_controlled_movement.cpp
    ${CMAKE_SOURCE_DIR}/src/ux/cinematic/benchmark.cpp
    ${CMAKE_SOURCE_DIR}/src/ux/cinematic/checkpoint_file.cpp
    ${CMAKE_SOURCE_DIR}/src/ux/profiler/profiler.cpp
    ${CMAKE_SOURCE_DIR}/src/ux/harness/harness.cpp
    
    # Visualization (OpenGL)
    ${CMAKE_SOURCE_DIR}/src/vis/compute_shader_program.cpp
    ${CMAKE_SOURCE_DIR}/src/vis/shader_program.cpp
    ${CMAKE_SOURCE_DIR}/src/vis/window.cpp
    
    # Viewer
    ${CMAKE_SOURCE_DIR}/src/render/viewer.cpp
    ${CMAKE_SOURCE_DIR}/src/render/post_effects.cpp
    ${CMAKE_SOURCE_DIR}/src/render/param.cpp
    ${CMAKE_SOURCE_DIR}/src/render/param_widget.cpp

    # Application
    ${CMAKE_SOURCE_DIR}/src/appSDLGL.cpp
)

add_library(lib_core STATIC ${CORE_HEADERS} ${CORE_SOURCES} ${EXTERN_INCLUDE_DIRS})
if(RASTER_PROFILER)
    # Camera paths of the profiler: curves, path.json files and recorded routes.
    target_sources(lib_core PRIVATE ${CMAKE_SOURCE_DIR}/src/render/profiling_navigation.cpp)
endif()

target_include_directories(lib_core PUBLIC 
    ${CMAKE_SOURCE_DIR}/include
    ${EXTERN_INCLUDE_DIRS}
    ${OPENGL_INCLUDE_DIRS}
)

target_link_libraries(lib_core PUBLIC 
    ${COMMON_GRAPHICS_LIBS}
    chemfiles
)

set_target_properties(lib_core PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
)

# ==============================================================================
# SECCIÓN 2: Biblioteca Sequential (versión CPU)
# ==============================================================================

set(SEQUENTIAL_HEADERS
    ${CMAKE_SOURCE_DIR}/include/utils/sequential/common.h
    ${CMAKE_SOURCE_DIR}/include/utils/sequential/aux_functions_sphere.h
    ${CMAKE_SOURCE_DIR}/include/utils/sequential/aux_functions_cylinder.h
)

set(SEQUENTIAL_SOURCES
    ${CMAKE_SOURCE_DIR}/src/utils/sequential/common.cpp
    ${CMAKE_SOURCE_DIR}/src/utils/sequential/aux_functions_sphere.cpp
    ${CMAKE_SOURCE_DIR}/src/utils/sequential/aux_functions_cylinder.cpp
)

add_library(lib_sequential STATIC ${SEQUENTIAL_HEADERS} ${SEQUENTIAL_SOURCES})

target_include_directories(lib_sequential PUBLIC 
    ${CMAKE_SOURCE_DIR}/include
    ${EXTERN_INCLUDE_DIRS}
)

target_link_libraries(lib_sequential PUBLIC glm)

set_target_properties(lib_sequential PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
)

# OpenMP para paralelización en CPU
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    message(STATUS "OpenMP encontrado: ${OpenMP_CXX_VERSION}")
    target_link_libraries(lib_sequential PRIVATE OpenMP::OpenMP_CXX)
endif()

# ==============================================================================
# SECCIÓN 3: Biblioteca Parallel (versiones OpenGL compute shaders)
# ==============================================================================

set(PARALLEL_HEADERS
    ${CMAKE_SOURCE_DIR}/include/utils/parallel/aux_functions.h
    ${CMAKE_SOURCE_DIR}/include/utils/parallel/cuda_checks.h
)

set(PARALLEL_SOURCES
    ${CMAKE_SOURCE_DIR}/src/utils/parallel/aux_functions.cpp
    ${CMAKE_SOURCE_DIR}/src/utils/parallel/cuda_checks.cpp
)

add_library(lib_parallel STATIC ${PARALLEL_HEADERS} ${PARALLEL_SOURCES})

target_include_directories(lib_parallel PUBLIC 
    ${CMAKE_SOURCE_DIR}/include
    # ${EXTERN_INCLUDE_DIRS}
    # ${OPENGL_INCLUDE_DIRS}
)

target_link_libraries(lib_parallel PUBLIC 
    glm 
    glad
)

set_target_properties(lib_parallel PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
)

# ==============================================================================
# SECCIÓN 4: Biblioteca CUDA (interop OpenGL-CUDA)
# Sólo se compila si CUDA está disponible y BUILD_CUDA_VERSION está activo
# ==============================================================================

if(BUILD_CUDA_VERSION)
    set(CUDA_INTEROP_HEADERS
        ${CMAKE_SOURCE_DIR}/include/vis/gl/cu/depth_downsample_cu.h
    )

    set(CUDA_INTEROP_SOURCES
        ${CMAKE_SOURCE_DIR}/src/vis/gl/cu/depth_downsample_cu.cpp
    )

    add_library(lib_cuda_interop STATIC ${CUDA_INTEROP_HEADERS} ${CUDA_INTEROP_SOURCES})

    target_include_directories(lib_cuda_interop PUBLIC 
        ${CMAKE_SOURCE_DIR}/include
        ${EXTERN_INCLUDE_DIRS}
        ${OPENGL_INCLUDE_DIRS}
        ${CUDA_INCLUDE_DIRS}
    )

    get_cuda_libraries(CUDA_LIBS)
    target_link_libraries(lib_cuda_interop PUBLIC 
        lib_core
        lib_parallel
        ${CUDA_LIBS}
    )

    configure_cuda_target(lib_cuda_interop)
    
    set_target_properties(lib_cuda_interop PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
    )
endif()
