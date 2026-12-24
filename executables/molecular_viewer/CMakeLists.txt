# ==============================================================================
# molecular_viewer - Every version of the rasterizer in one window
# ==============================================================================
# See docs/molecular_viewer.md. The separate executables are not touched: their renderer
# sources are compiled again here. Each CUDA version is its own library with the flags of
# its executable, so that its kernels are the same ones.
# ==============================================================================

set(EXE ${CMAKE_SOURCE_DIR}/executables)
set(KERNELS ${CMAKE_SOURCE_DIR}/kernels)

add_executable(molecular_viewer
    main.cpp
    app.cpp
    control.cpp
    interface.cpp
    navigator.cpp
    self_test.cpp
    session.cpp
    versions.cpp
    ${EXE}/standard/gpu_cull/standard_renderer.cpp
    ${EXE}/fst_parallel/gpu_cull/fst_gpu_cylinders_renderer.cpp
    ${EXE}/snd_parallel/gpu_cull/snd_renderer.cpp
    ${EXE}/sequential/cylinder_projection_cpu_renderer.cpp
)
target_include_directories(molecular_viewer PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${EXE}/standard/gpu_cull ${EXE}/fst_parallel/gpu_cull ${EXE}/snd_parallel/gpu_cull ${EXE}/sequential
    ${CMAKE_SOURCE_DIR}/include ${EXTERN_INCLUDE_DIRS})
target_link_libraries(molecular_viewer PRIVATE lib_core lib_parallel lib_sequential)
target_compile_definitions(molecular_viewer PRIVATE NOMINMAX)
if(MSVC)
    target_compile_options(molecular_viewer PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/utf-8>)  # the texts are in Spanish
endif()

# viewer_cuda_library(<name> FLAGS <kernel flags> CUDA <sources> CXX <sources> INCLUDES <folders>)
function(viewer_cuda_library NAME)
    cmake_parse_arguments(ARG "" "" "FLAGS;CUDA;CXX;INCLUDES" ${ARGN})
    set_source_files_properties(${ARG_CUDA} PROPERTIES LANGUAGE CUDA)
    add_library(${NAME} STATIC ${ARG_CUDA} ${ARG_CXX})
    target_link_libraries(${NAME} PUBLIC lib_core lib_parallel lib_cuda_interop)
    target_include_directories(${NAME} PRIVATE ${CMAKE_SOURCE_DIR}/include ${KERNELS} ${ARG_INCLUDES}
        ${CMAKE_CURRENT_SOURCE_DIR} ${EXTERN_INCLUDE_DIRS} ${CUDA_INCLUDE_DIRS})
    target_compile_definitions(${NAME} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:NOMINMAX>)
    configure_cuda_target(${NAME})
    target_compile_options(${NAME} PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:${ARG_FLAGS}>")
    set_target_properties(${NAME} PROPERTIES CUDA_RESOLVE_DEVICE_SYMBOLS ON)
endfunction()

if(BUILD_CUDA_VERSION)
    # Shared by the hybrid and the out-of-core versions.
    viewer_cuda_library(viewer_cuda_common FLAGS -O3 --use_fast_math --maxrregcount=64
        CUDA ${KERNELS}/common/graph_buckets.cu)

    viewer_cuda_library(viewer_hybrid FLAGS -O3 --use_fast_math --maxrregcount=64
        CUDA
            ${KERNELS}/hybrid_binning/frustum_bbox_classify.cu
            ${KERNELS}/hybrid_binning/sort_and_rle.cu
            ${KERNELS}/hybrid_binning/screen_clear.cu
            ${KERNELS}/hybrid_binning/small_entity_raster.cu
            ${KERNELS}/hybrid_binning/tiled_raster_binning.cu
            ${KERNELS}/hybrid_binning/resolve.cu
            ${KERNELS}/hybrid_binning/binning_pipeline.cu
            ${KERNELS}/hybrid_binning/binning_graph.cu
        CXX ${EXE}/cuda_hybrid_binning/hybrid_binning_renderer.cpp make_hybrid.cpp
        INCLUDES ${EXE}/cuda_hybrid_binning)

    set(OOC ${CMAKE_SOURCE_DIR}/src/outofcore)
    viewer_cuda_library(viewer_out_of_core FLAGS -O3 --use_fast_math --maxrregcount=64
        CUDA
            ${KERNELS}/outofcore/outofcore_kernels.cu
            ${KERNELS}/outofcore/visibility_ooc.cu
            ${KERNELS}/outofcore/streaming_scatter.cu
            ${EXE}/cuda_outofcore/outofcore_renderer.cpp
            ${EXE}/cuda_outofcore/ooc_frame_passes.cpp
            ${EXE}/cuda_outofcore/ooc_gpu_resources.cpp
            ${EXE}/cuda_outofcore/ooc_graph.cpp
            ${EXE}/cuda_outofcore/ooc_stats_log.cpp
            ${EXE}/cuda_outofcore/ooc_targets.cpp
            ${OOC}/streaming_manager.cpp
            make_out_of_core.cpp
        CXX
            ${OOC}/async_block_loader.cpp
            ${OOC}/atom_source.cpp
            ${OOC}/block_codec.cpp
            ${OOC}/block_file_io.cpp
            ${OOC}/bvh_builder.cpp
            ${OOC}/color_table.cpp
            ${OOC}/octree_builder.cpp
            ${OOC}/prefetch.cpp
            ${OOC}/prefetch_worker.cpp
            ${OOC}/stand_ins.cpp
            ${OOC}/data_disk.cpp
            ${OOC}/preprocess_parts.cpp
            ${OOC}/preprocessor.cpp
        INCLUDES ${EXE}/cuda_outofcore)

    target_link_libraries(viewer_hybrid PUBLIC viewer_cuda_common)
    target_link_libraries(viewer_out_of_core PUBLIC viewer_cuda_common)
    target_link_libraries(molecular_viewer PRIVATE viewer_hybrid viewer_out_of_core)
    target_include_directories(molecular_viewer PRIVATE ${CUDA_INCLUDE_DIRS})
    target_compile_definitions(molecular_viewer PRIVATE VIEWER_WITH_CUDA)
    add_custom_command(TARGET molecular_viewer POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/ooc_data"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/media/csv/cuda_outofcore")
endif()

if(BUILD_CUDA_VERSION AND BUILD_OPTIX_VERSION)
    if(OPTIX_INCLUDE_DIR)
        set(VIEWER_OPTIX_HEADERS "${OPTIX_INCLUDE_DIR}")
    else()
        FetchContent_GetProperties(optix_headers)
        set(VIEWER_OPTIX_HEADERS "${optix_headers_SOURCE_DIR}/include")
    endif()
    viewer_cuda_library(viewer_optix FLAGS -O3 --use_fast_math
        CUDA ${KERNELS}/optix/bounds.cu ${KERNELS}/optix/resolve.cu
        CXX ${EXE}/cuda_optix/optix_renderer.cpp ${EXE}/cuda_optix/optix_tracer.cpp make_optix.cpp
        INCLUDES ${EXE}/cuda_optix ${EXE}/cuda_hybrid_binning ${VIEWER_OPTIX_HEADERS})
    target_link_libraries(viewer_optix PUBLIC cfgmgr32 advapi32)
    target_link_libraries(molecular_viewer PRIVATE viewer_optix)
    target_compile_definitions(molecular_viewer PRIVATE VIEWER_WITH_OPTIX)
    add_dependencies(molecular_viewer cuda_optix_pipeline)  # leaves optix/programs.optixir in place
endif()

set_target_properties(molecular_viewer PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/molecular_viewer"
    VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_BINARY_DIR}")
