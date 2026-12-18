# ==============================================================================
# executables/sequential/CMakeLists.txt - Versiones secuenciales (CPU)
# ==============================================================================
# 
# Ejecutables:
#   - seq_cylinder_proj    : Proyección de esferas y cilindros en CPU
#
# ==============================================================================

message(STATUS "Configurando versiones secuenciales (CPU)...")

# ------------------------------------------------------------------------------
# Versión secuencial con proyección de cilindros
# ------------------------------------------------------------------------------
add_executable(seq_cylinder_proj
    ${CMAKE_SOURCE_DIR}/executables/sequential/cylinder_projection_cpu.cpp
    ${CMAKE_SOURCE_DIR}/executables/sequential/cylinder_projection_cpu_renderer.cpp
)

target_link_libraries(seq_cylinder_proj PRIVATE 
    lib_core
    lib_sequential
)

target_include_directories(seq_cylinder_proj PRIVATE 
    ${CMAKE_SOURCE_DIR}/include
    ${EXTERN_INCLUDE_DIRS}
)

set_target_properties(seq_cylinder_proj PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/sequential"
    OUTPUT_NAME "cylinder_projection_cpu"
    VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_BINARY_DIR}"
)

message(STATUS "  - seq_cylinder_proj")
