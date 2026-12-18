# ==============================================================================
# executables/snd_parallel/CMakeLists.txt - Segunda versión paralela (OpenGL)
# ==============================================================================
# 
# Ejecutables:
#   - snd_gpu_cylinders    : Esferas + cilindros con frustum culling en GPU
#
# ==============================================================================

message(STATUS "Configurando segunda versión paralela (OpenGL compute shaders)...")

set(SND_OUTPUT_DIR "${CMAKE_BINARY_DIR}/bin/snd_parallel")

# ------------------------------------------------------------------------------
# GPU Culling - Con cilindros
# ------------------------------------------------------------------------------
add_executable(snd_gpu_cylinders
    ${CMAKE_SOURCE_DIR}/executables/snd_parallel/gpu_cull/w_cyls.cpp
    ${CMAKE_SOURCE_DIR}/executables/snd_parallel/gpu_cull/snd_renderer.cpp
)

target_link_libraries(snd_gpu_cylinders PRIVATE 
    lib_core
    lib_parallel
)

target_include_directories(snd_gpu_cylinders PRIVATE 
    ${CMAKE_SOURCE_DIR}/include
    ${EXTERN_INCLUDE_DIRS}
)

set_target_properties(snd_gpu_cylinders PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${SND_OUTPUT_DIR}/gpu_cull"
    VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_BINARY_DIR}"
)

message(STATUS "  - snd_gpu_cylinders")
