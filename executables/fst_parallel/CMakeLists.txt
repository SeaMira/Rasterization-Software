# ==============================================================================
# executables/fst_parallel/CMakeLists.txt - Primera versión paralela (OpenGL)
# ==============================================================================
# 
# Ejecutables:
#   - fst_gpu_cylinders    : Esferas + cilindros con frustum culling en GPU
#
# ==============================================================================

message(STATUS "Configurando primera versión paralela (OpenGL compute shaders)...")

set(FST_OUTPUT_DIR "${CMAKE_BINARY_DIR}/bin/fst_parallel")

# ------------------------------------------------------------------------------
# GPU Culling - Con cilindros
# ------------------------------------------------------------------------------
add_executable(fst_gpu_cylinders
    ${CMAKE_SOURCE_DIR}/executables/fst_parallel/gpu_cull/w_cyls.cpp
    ${CMAKE_SOURCE_DIR}/executables/fst_parallel/gpu_cull/fst_gpu_cylinders_renderer.cpp
)

target_link_libraries(fst_gpu_cylinders PRIVATE 
    lib_core
    lib_parallel
)

target_include_directories(fst_gpu_cylinders PRIVATE 
    ${CMAKE_SOURCE_DIR}/include
    ${EXTERN_INCLUDE_DIRS}
)

set_target_properties(fst_gpu_cylinders PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${FST_OUTPUT_DIR}/gpu_cull"
    VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_BINARY_DIR}"
)

message(STATUS "  - fst_gpu_cylinders")
