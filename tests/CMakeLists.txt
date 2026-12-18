# ==============================================================================
# CPU-only unit tests (CTest + doctest). No GPU, no window, no SDL/chemfiles link.
# Each test compiles the module under test directly instead of linking the
# project libraries, so only header-only dependencies (GLM) are needed.
# ==============================================================================

set(SRC ${CMAKE_SOURCE_DIR}/src)

add_library(test_main OBJECT support/doctest_main.cpp)
target_compile_features(test_main PUBLIC cxx_std_20)
target_include_directories(test_main PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party
    ${CMAKE_CURRENT_SOURCE_DIR}/support
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/extern/glm
)

# add_unit_test(<name> <sources>...): one executable and one CTest entry.
function(add_unit_test name)
    add_executable(${name} ${ARGN})
    target_link_libraries(${name} PRIVATE test_main)
    set_target_properties(${name} PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        # Keep test binaries out of the application's bin/ directory.
        RUNTIME_OUTPUT_DIRECTORY $<1:${CMAKE_CURRENT_BINARY_DIR}/bin>
    )
    add_test(NAME ${name} COMMAND ${name})
    set_tests_properties(${name} PROPERTIES TIMEOUT 60)
endfunction()

add_unit_test(test_morton test_morton.cpp)

add_unit_test(test_preprocessor
    test_preprocessor.cpp
    ${SRC}/outofcore/preprocessor.cpp
    ${SRC}/outofcore/octree_builder.cpp
    ${SRC}/outofcore/block_file_io.cpp
)

add_unit_test(test_block_file_io
    test_block_file_io.cpp
    ${SRC}/outofcore/block_file_io.cpp
)

add_unit_test(test_camera
    test_camera.cpp
    ${SRC}/ux/camera.cpp
)

add_unit_test(test_frustum_cull
    test_frustum_cull.cpp
    ${SRC}/algorithms/frustum_cull.cpp
    ${SRC}/ux/camera.cpp
)

add_unit_test(test_occlusion_cull
    test_occlusion_cull.cpp
    ${SRC}/algorithms/occlusion_cull.cpp
)

# The loader writes into globals owned by benchmark_resources.cpp, which drags in
# chemfiles. A stub provides them; only SDL *headers* are needed to declare them.
add_unit_test(test_scene_config_loader
    test_scene_config_loader.cpp
    support/benchmark_globals_stub.cpp
    ${SRC}/utils/scene_config_loader.cpp
)
target_include_directories(test_scene_config_loader PRIVATE ${CMAKE_SOURCE_DIR}/extern/SDL/include)
target_compile_definitions(test_scene_config_loader PRIVATE
    FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/fixtures"
)

add_unit_test(test_ray_intersection
    test_ray_intersection.cpp
    ${SRC}/utils/sequential/aux_functions_sphere.cpp
    ${SRC}/utils/sequential/aux_functions_cylinder.cpp
    ${SRC}/utils/sequential/common.cpp
    ${SRC}/algorithms/occlusion_cull.cpp
)
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    target_link_libraries(test_ray_intersection PRIVATE OpenMP::OpenMP_CXX)
endif()
