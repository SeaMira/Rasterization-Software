# ==============================================================================
# cuda_optix - Ray tracing baseline on the RT cores (OptiX)
# ==============================================================================
# The OptiX headers are NVIDIA's and have their own license, so they are downloaded at
# configure time and not kept in this repository. The library itself is in the driver
# (R590 or newer for this version). Set OPTIX_INCLUDE_DIR to use an installed SDK instead.
# ==============================================================================

message(STATUS "Configurando OptiX...")

set(OPTIX_INCLUDE_DIR "" CACHE PATH "Folder with optix.h; empty downloads the official headers")
if(OPTIX_INCLUDE_DIR)
    set(OPTIX_HEADERS "${OPTIX_INCLUDE_DIR}")
else()
    include(FetchContent)
    FetchContent_Declare(optix_headers
        GIT_REPOSITORY https://github.com/NVIDIA/optix-dev.git
        GIT_TAG v9.1.0
        GIT_SHALLOW TRUE
    )
    FetchContent_MakeAvailable(optix_headers)
    set(OPTIX_HEADERS "${optix_headers_SOURCE_DIR}/include")
endif()

# Device programs, compiled to OptiX-IR and loaded at run time from <build>/optix.
add_library(optix_programs OBJECT ${CMAKE_SOURCE_DIR}/kernels/optix/programs.cu)
set_target_properties(optix_programs PROPERTIES
    CUDA_OPTIX_COMPILATION ON
    CUDA_ARCHITECTURES "75"  # OptiX compiles it for the actual GPU
    CUDA_SEPARABLE_COMPILATION OFF
)
target_include_directories(optix_programs PRIVATE
    ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/kernels ${EXTERN_INCLUDE_DIRS} ${OPTIX_HEADERS})
target_compile_options(optix_programs PRIVATE -allow-unsupported-compiler --use_fast_math)

set(OPTIX_KERNELS
    ${CMAKE_SOURCE_DIR}/kernels/optix/bounds.cu
    ${CMAKE_SOURCE_DIR}/kernels/optix/resolve.cu
)
add_executable(cuda_optix_pipeline optix_pipeline.cpp optix_renderer.cpp optix_tracer.cpp ${OPTIX_KERNELS})
set_source_files_properties(${OPTIX_KERNELS} PROPERTIES LANGUAGE CUDA)

target_link_libraries(cuda_optix_pipeline PRIVATE lib_core lib_parallel lib_cuda_interop)
if(WIN32)
    target_link_libraries(cuda_optix_pipeline PRIVATE cfgmgr32 advapi32)  # optix_stubs.h finds the driver
endif()
target_include_directories(cuda_optix_pipeline PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/kernels
    ${CMAKE_SOURCE_DIR}/executables/cuda_hybrid_binning  # cuda_raii.h
    ${EXTERN_INCLUDE_DIRS}
    ${CUDA_INCLUDE_DIRS}
    ${OPTIX_HEADERS}
)
target_compile_definitions(cuda_optix_pipeline PRIVATE $<$<COMPILE_LANGUAGE:CXX>:NOMINMAX>)
configure_cuda_target(cuda_optix_pipeline)
if(CMAKE_BUILD_TYPE STREQUAL "Release")
    target_compile_options(cuda_optix_pipeline PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math>)
endif()

add_custom_command(TARGET cuda_optix_pipeline POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/optix
    COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_OBJECTS:optix_programs> ${CMAKE_BINARY_DIR}/optix/programs.optixir
)
add_dependencies(cuda_optix_pipeline optix_programs)

set_target_properties(cuda_optix_pipeline PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/cuda_optix"
    VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_BINARY_DIR}"
)

message(STATUS "  - cuda_optix_pipeline")
