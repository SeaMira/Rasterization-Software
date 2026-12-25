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
    ${SRC}/outofcore/color_table.cpp
    ${SRC}/outofcore/bvh_builder.cpp
    ${SRC}/outofcore/block_codec.cpp
    ${SRC}/outofcore/block_file_io.cpp
)

add_unit_test(test_data_disk
    test_data_disk.cpp
    ${SRC}/outofcore/data_disk.cpp
)

add_unit_test(test_async_block_loader
    test_async_block_loader.cpp
    ${SRC}/outofcore/async_block_loader.cpp
    ${SRC}/outofcore/block_codec.cpp
    ${SRC}/outofcore/block_file_io.cpp
    ${SRC}/outofcore/pool_codec.cpp
)
target_include_directories(test_async_block_loader PRIVATE ${CMAKE_SOURCE_DIR}/kernels)

add_unit_test(test_pool_codec
    test_pool_codec.cpp
    ${SRC}/outofcore/pool_codec.cpp
)
target_include_directories(test_pool_codec PRIVATE ${CMAKE_SOURCE_DIR}/kernels)

add_unit_test(test_bvh_builder
    test_bvh_builder.cpp
    ${SRC}/outofcore/preprocessor.cpp
    ${SRC}/outofcore/octree_builder.cpp
    ${SRC}/outofcore/color_table.cpp
    ${SRC}/outofcore/bvh_builder.cpp
    ${SRC}/outofcore/block_codec.cpp
    ${SRC}/outofcore/block_file_io.cpp
)

add_unit_test(test_preprocess_parts
    test_preprocess_parts.cpp
    ${SRC}/outofcore/preprocess_parts.cpp
    ${SRC}/outofcore/stand_ins.cpp
    ${SRC}/outofcore/atom_source.cpp
    ${SRC}/outofcore/preprocessor.cpp
    ${SRC}/outofcore/octree_builder.cpp
    ${SRC}/outofcore/color_table.cpp
    ${SRC}/outofcore/bvh_builder.cpp
    ${SRC}/outofcore/block_codec.cpp
    ${SRC}/outofcore/block_file_io.cpp
)

add_unit_test(test_ellipsoids
    test_ellipsoids.cpp
    ${SRC}/outofcore/ellipsoids.cpp
    ${SRC}/outofcore/preprocessor.cpp
    ${SRC}/outofcore/octree_builder.cpp
    ${SRC}/outofcore/color_table.cpp
    ${SRC}/outofcore/bvh_builder.cpp
    ${SRC}/outofcore/block_codec.cpp
    ${SRC}/outofcore/block_file_io.cpp
)
target_include_directories(test_ellipsoids PRIVATE ${CMAKE_SOURCE_DIR}/kernels)

add_unit_test(test_prefetch
    test_prefetch.cpp
    ${SRC}/outofcore/prefetch.cpp
    ${SRC}/outofcore/prefetch_worker.cpp
    ${SRC}/outofcore/preprocessor.cpp
    ${SRC}/outofcore/octree_builder.cpp
    ${SRC}/outofcore/color_table.cpp
    ${SRC}/outofcore/bvh_builder.cpp
    ${SRC}/outofcore/block_codec.cpp
    ${SRC}/outofcore/block_file_io.cpp
)

add_unit_test(test_block_codec
    test_block_codec.cpp
    ${SRC}/outofcore/block_codec.cpp
)

add_unit_test(test_block_file_io
    test_block_file_io.cpp
    ${SRC}/outofcore/block_codec.cpp
    ${SRC}/outofcore/block_file_io.cpp
)

add_unit_test(test_camera
    test_camera.cpp
    ${SRC}/ux/camera.cpp
)

add_unit_test(test_checkpoint_file
    test_checkpoint_file.cpp
    ${SRC}/ux/cinematic/checkpoint_file.cpp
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

add_unit_test(test_scene_config_loader
    test_scene_config_loader.cpp
    support/harness_stub.cpp
    ${SRC}/utils/scene_config_loader.cpp
)
target_compile_definitions(test_scene_config_loader PRIVATE
    FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/fixtures"
)

add_unit_test(test_param
    test_param.cpp
    ${SRC}/render/param.cpp
)

add_unit_test(test_style
    test_style.cpp
    ${SRC}/scene/style.cpp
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

# raycast.cuh is compiled as host code: the functions the CUDA rasterizers share.
add_unit_test(test_raycast test_raycast.cpp)
target_include_directories(test_raycast PRIVATE ${CMAKE_SOURCE_DIR}/kernels)

# Preprocessing benchmark (time, peak memory and block quality of both hierarchies). Not part of `all`:
#   cmake --build <dir> --target ooc_preprocess_bench
if(WIN32)
    add_executable(ooc_preprocess_bench EXCLUDE_FROM_ALL
        bench/ooc_preprocess_bench.cpp
        ${SRC}/outofcore/preprocessor.cpp
        ${SRC}/outofcore/octree_builder.cpp
        ${SRC}/outofcore/color_table.cpp
    ${SRC}/outofcore/color_table.cpp
        ${SRC}/outofcore/bvh_builder.cpp
        ${SRC}/outofcore/block_codec.cpp
        ${SRC}/outofcore/block_file_io.cpp
    )
    target_include_directories(ooc_preprocess_bench PRIVATE ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/extern/glm)
    set_target_properties(ooc_preprocess_bench PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/bin)
    target_link_libraries(ooc_preprocess_bench PRIVATE psapi)
endif()

# Messages of the phone in the molecular viewer.
add_unit_test(test_phone_message
    test_phone_message.cpp
    ${CMAKE_SOURCE_DIR}/executables/molecular_viewer/phone/message.cpp
    ${CMAKE_SOURCE_DIR}/executables/molecular_viewer/phone/tailscale_status.cpp
)
