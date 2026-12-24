cmake_minimum_required(VERSION 3.24)
project(lucent VERSION 1.0.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(LUCENT_ENABLE_METAL "Enable Apple Metal GPU raytracing backend" ON)
option(LUCENT_ENABLE_CUDA "Enable NVIDIA CUDA GPU raytracing backend" ON)
option(LUCENT_ENABLE_OIDN "Enable Intel OpenImageDenoise post-processing" ON)
option(LUCENT_BUILD_TESTS "Build Catch2 test suite" ON)
option(LUCENT_ENABLE_PCH "Enable precompiled headers for faster C++/Catch2 rebuilds" ON)
option(LUCENT_UNITY_BUILD "Enable CMake unity build for faster cold worktree compiles" OFF)
set(LUCENT_COMPILER_CACHE "auto" CACHE STRING "Compiler cache launcher: auto, ccache, sccache, off")

if(APPLE AND LUCENT_ENABLE_METAL)
    enable_language(OBJCXX)
    set(CMAKE_OBJCXX_STANDARD 23)
    set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
    set(CMAKE_OBJCXX_EXTENSIONS OFF)
endif()

set(LUCENT_HAS_CUDA OFF)
if(LUCENT_ENABLE_CUDA AND NOT APPLE)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
            set(CMAKE_CUDA_ARCHITECTURES native)
        endif()
        enable_language(CUDA)
        set(CMAKE_CUDA_STANDARD 20)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        set(LUCENT_HAS_CUDA ON)
        message(STATUS "Lucent: CUDA enabled (${CMAKE_CUDA_ARCHITECTURES})")
    else()
        message(STATUS "Lucent: CUDA compiler not found, building without CUDA")
    endif()
endif()

# Shared compiler cache across git worktrees (ccache supports C, C++, OBJCXX, and PCH on macOS)
if(NOT LUCENT_COMPILER_CACHE STREQUAL "off")
    find_program(CCACHE_PROGRAM ccache)
    find_program(SCCACHE_PROGRAM sccache)
    if(LUCENT_COMPILER_CACHE STREQUAL "ccache" OR (LUCENT_COMPILER_CACHE STREQUAL "auto" AND CCACHE_PROGRAM))
        if(CCACHE_PROGRAM)
            set(LUCENT_CACHE_CMD "${CCACHE_PROGRAM}")
            set(CMAKE_C_COMPILER_LAUNCHER "${LUCENT_CACHE_CMD}")
            set(CMAKE_CXX_COMPILER_LAUNCHER "${LUCENT_CACHE_CMD}")
            if(APPLE AND LUCENT_ENABLE_METAL)
                set(CMAKE_OBJCXX_COMPILER_LAUNCHER "${LUCENT_CACHE_CMD}")
            endif()
            message(STATUS "Lucent: compiler cache enabled via ccache (${CCACHE_PROGRAM})")
        endif()
    elseif(SCCACHE_PROGRAM)
        set(CMAKE_C_COMPILER_LAUNCHER "${SCCACHE_PROGRAM}")
        set(CMAKE_CXX_COMPILER_LAUNCHER "${SCCACHE_PROGRAM}")
        message(STATUS "Lucent: compiler cache enabled via sccache (${SCCACHE_PROGRAM})")
    endif()
endif()

if(LUCENT_UNITY_BUILD)
    set(CMAKE_UNITY_BUILD ON)
    set(CMAKE_UNITY_BUILD_BATCH_SIZE 8)
endif()

# Dependencies
list(APPEND CMAKE_PREFIX_PATH "/opt/homebrew" "/usr/local")
find_package(Threads REQUIRED)
find_package(fmt CONFIG REQUIRED)

add_subdirectory(deps/miniz)
target_compile_options(miniz PRIVATE -w)

set(LUCENT_HAS_OIDN OFF)
if(LUCENT_ENABLE_OIDN)
    find_package(OpenImageDenoise CONFIG QUIET)
    if(OpenImageDenoise_FOUND)
        set(LUCENT_HAS_OIDN ON)
        message(STATUS "Lucent: OpenImageDenoise enabled")
    else()
        message(STATUS "Lucent: OpenImageDenoise not found, building without OIDN")
    endif()
endif()

# Common warning / optimization interface
add_library(lucent_options INTERFACE)
target_compile_features(lucent_options INTERFACE cxx_std_23)
target_compile_options(lucent_options INTERFACE
    $<$<OR:$<COMPILE_LANGUAGE:CXX>,$<COMPILE_LANGUAGE:OBJCXX>>:-Wall -Wextra -Wpedantic -Wno-unused-parameter>
    $<$<AND:$<CONFIG:Release>,$<OR:$<COMPILE_LANGUAGE:CXX>,$<COMPILE_LANGUAGE:OBJCXX>>>:-O3>
)

# Layer 0: Core
add_library(lucent_core STATIC
    src/core/image.cpp
    src/core/json.cpp
    src/core/sobol.cpp
    src/core/thread_pool.cpp
    src/core/stb_impl.cpp
    src/core/tinyexr_impl.cpp
)
target_include_directories(lucent_core
    PUBLIC  ${PROJECT_SOURCE_DIR}/include
    PRIVATE ${PROJECT_SOURCE_DIR}/deps/stb ${PROJECT_SOURCE_DIR}/deps/tinyexr
)
target_link_libraries(lucent_core PUBLIC lucent_options Threads::Threads fmt::fmt PRIVATE miniz)
set_source_files_properties(src/core/stb_impl.cpp src/core/tinyexr_impl.cpp PROPERTIES COMPILE_OPTIONS "-w" SKIP_PRECOMPILE_HEADERS ON SKIP_UNITY_BUILD_INCLUSION ON)
if(LUCENT_ENABLE_PCH)
    target_precompile_headers(lucent_core PRIVATE
        <algorithm>
        <array>
        <cmath>
        <cstdint>
        <memory>
        <optional>
        <span>
        <string>
        <string_view>
        <vector>
        <fmt/core.h>
    )
endif()

# Embed real optical patent prescriptions from assets/lenses/*.txt (single source of truth)
file(READ "${PROJECT_SOURCE_DIR}/assets/lenses/nikon_z_58_noct.txt" LUCENT_LENS_NIKON_Z_58_NOCT)
file(READ "${PROJECT_SOURCE_DIR}/assets/lenses/nikon_z_50_f12.txt" LUCENT_LENS_NIKON_Z_50_F12)
file(READ "${PROJECT_SOURCE_DIR}/assets/lenses/nikon_z_85_f12.txt" LUCENT_LENS_NIKON_Z_85_F12)
file(READ "${PROJECT_SOURCE_DIR}/assets/lenses/canon_rf_50_f12.txt" LUCENT_LENS_CANON_RF_50_F12)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${PROJECT_SOURCE_DIR}/assets/lenses/nikon_z_58_noct.txt"
    "${PROJECT_SOURCE_DIR}/assets/lenses/nikon_z_50_f12.txt"
    "${PROJECT_SOURCE_DIR}/assets/lenses/nikon_z_85_f12.txt"
    "${PROJECT_SOURCE_DIR}/assets/lenses/canon_rf_50_f12.txt"
)
file(CONFIGURE
    OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/generated/embedded_lens_presets.hpp"
    CONTENT "#pragma once\n#include <string_view>\nnamespace lucent::detail {\ninline constexpr std::string_view kNikonZ58NoctData = R\"LUCENT_LENS(@LUCENT_LENS_NIKON_Z_58_NOCT@)LUCENT_LENS\";\ninline constexpr std::string_view kNikonZ50F12Data = R\"LUCENT_LENS(@LUCENT_LENS_NIKON_Z_50_F12@)LUCENT_LENS\";\ninline constexpr std::string_view kNikonZ85F12Data = R\"LUCENT_LENS(@LUCENT_LENS_NIKON_Z_85_F12@)LUCENT_LENS\";\ninline constexpr std::string_view kCanonRF50F12Data = R\"LUCENT_LENS(@LUCENT_LENS_CANON_RF_50_F12@)LUCENT_LENS\";\n} // namespace lucent::detail\n"
    @ONLY
)

# Layer 1: Scene IR, parsers, loaders, textures, lights
add_library(lucent_scene STATIC
    src/scene/adaptive.cpp
    src/scene/mesh_loader.cpp
    src/scene/scene_loader.cpp
    src/scene/lens_presets.cpp
    src/scene/scene_compiler.cpp
    src/scene/textures.cpp
    src/scene/lights.cpp
    src/scene/volume_grid.cpp
)
target_link_libraries(lucent_scene PUBLIC lucent_core)
target_include_directories(lucent_scene PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
if(LUCENT_ENABLE_PCH)
    target_precompile_headers(lucent_scene REUSE_FROM lucent_core)
endif()

# Layer 2: Acceleration structures & geometry intersectors
add_library(lucent_accel STATIC
    src/accel/bvh.cpp
    src/accel/sdf.cpp
    src/accel/hair_curve.cpp
)
target_link_libraries(lucent_accel PUBLIC lucent_scene)
if(LUCENT_ENABLE_PCH)
    target_precompile_headers(lucent_accel REUSE_FROM lucent_core)
endif()

# Layer 3a: CPU Rendering Engine (BSDFs, Cameras, Integrators)
add_library(lucent_render STATIC
    src/render/bsdf.cpp
    src/render/camera.cpp
    src/render/pathtracer.cpp
    src/render/vol_pathtracer.cpp
    src/render/bdpt.cpp
    src/render/pssmlt.cpp
)
target_link_libraries(lucent_render PUBLIC lucent_accel)
if(LUCENT_ENABLE_PCH)
    target_precompile_headers(lucent_render REUSE_FROM lucent_core)
endif()

# Layer 3b: Apple Metal Hardware Raytracing Backend
if(APPLE AND LUCENT_ENABLE_METAL)
    add_library(lucent_metal STATIC
        src/metal/metal_backend.mm
    )
    set_source_files_properties(src/metal/metal_backend.mm PROPERTIES COMPILE_FLAGS "-fobjc-arc" SKIP_UNITY_BUILD_INCLUSION ON)
    target_link_libraries(lucent_metal PUBLIC lucent_scene "-framework Foundation" "-framework Metal")
    set(shader_dir "${PROJECT_SOURCE_DIR}/src/metal/shaders")
    set(metallib_dir "${CMAKE_CURRENT_BINARY_DIR}/shaders")
    target_compile_definitions(lucent_metal PUBLIC LUCENT_WITH_METAL=1 PRIVATE
        LUCENT_METAL_SHADER_DIR="${shader_dir}"
        LUCENT_METAL_LIB_DIR="${metallib_dir}"
        LUCENT_INCLUDE_DIR="${PROJECT_SOURCE_DIR}/include"
    )

    # Xcode can provide a metal launcher even when its optional toolchain is missing.
    execute_process(COMMAND xcrun -sdk macosx metal --version RESULT_VARIABLE metal_status OUTPUT_QUIET ERROR_QUIET)
    execute_process(COMMAND xcrun -sdk macosx -f metallib RESULT_VARIABLE metallib_status OUTPUT_QUIET ERROR_QUIET)
    if(metal_status EQUAL 0 AND metallib_status EQUAL 0)
        file(GLOB shader_sources CONFIGURE_DEPENDS "${shader_dir}/*.metal" "${shader_dir}/*.metalh")
        set(metal_libraries)
        foreach(mode IN ITEMS fast safe)
            set(nested_eye 0)
            if(mode STREQUAL "safe")
                set(nested_eye 1)
            endif()
            foreach(curves IN ITEMS 0 1)
                set(variant "${metallib_dir}/pathtracer_${mode}_curves${curves}")
                add_custom_command(
                    OUTPUT "${variant}.metallib"
                    BYPRODUCTS "${variant}.air"
                    COMMAND "${CMAKE_COMMAND}" -E make_directory "${metallib_dir}"
                    COMMAND xcrun -sdk macosx metal -std=metal3.1 -fmetal-math-mode=${mode}
                        -DLU_NATIVE_CURVES=${curves} -DLU_NESTED_EYE=${nested_eye}
                        -I "${PROJECT_SOURCE_DIR}/include" -c "${shader_dir}/pathtracer.metal" -o "${variant}.air"
                    COMMAND xcrun -sdk macosx metallib "${variant}.air" -o "${variant}.metallib"
                    DEPENDS ${shader_sources} include/lucent/scene/gpu_types.h include/lucent/scene/m06.h
                        include/lucent/scene/wave_optics.h include/lucent/scene/hwss.h
                        include/lucent/scene/vis_cache.h
                        include/lucent/core/aov_pass.h include/lucent/core/sobol.h
                    VERBATIM
                )
                list(APPEND metal_libraries "${variant}.metallib")
            endforeach()
        endforeach()
        add_custom_target(lucent_metal_shaders DEPENDS ${metal_libraries})
        add_dependencies(lucent_metal lucent_metal_shaders)
    else()
        message(STATUS "Lucent: offline Metal toolchain unavailable; compiling shaders at runtime")
    endif()
else()
    add_library(lucent_metal STATIC src/metal/metal_stub.cpp)
    target_link_libraries(lucent_metal PUBLIC lucent_scene)
    target_compile_definitions(lucent_metal PUBLIC LUCENT_WITH_METAL=0)
endif()

# Layer 3c: NVIDIA CUDA. Keep C++23 scene/Result types out of the C++20 device translation unit.
if(LUCENT_HAS_CUDA)
    add_library(lucent_cuda STATIC src/cuda/cuda_host.cpp src/cuda/cuda_backend.cu)
    target_link_libraries(lucent_cuda PUBLIC lucent_accel lucent_scene)
    target_compile_options(lucent_cuda PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math;--expt-relaxed-constexpr>")
    target_compile_definitions(lucent_cuda PUBLIC LUCENT_WITH_CUDA=1)
else()
    add_library(lucent_cuda STATIC src/cuda/cuda_stub.cpp)
    target_link_libraries(lucent_cuda PUBLIC lucent_scene)
    target_compile_definitions(lucent_cuda PUBLIC LUCENT_WITH_CUDA=0)
endif()

# Layer 4: Post-processing (OIDN Metal/CUDA/CPU + Tonemapping + Bloom + Lens FX)
add_library(lucent_postprocess STATIC
    src/postprocess/oidn_denoiser.cpp
    src/postprocess/tonemap_bloom.cpp
)
target_link_libraries(lucent_postprocess PUBLIC lucent_core)
if(LUCENT_ENABLE_PCH)
    target_precompile_headers(lucent_postprocess REUSE_FROM lucent_core)
endif()
if(LUCENT_HAS_OIDN)
    target_link_libraries(lucent_postprocess PRIVATE OpenImageDenoise)
    target_compile_definitions(lucent_postprocess PUBLIC LUCENT_WITH_OIDN=1)
else()
    target_compile_definitions(lucent_postprocess PUBLIC LUCENT_WITH_OIDN=0)
endif()

# CLI Executable
add_executable(lucent src/cli/main.cpp)
target_link_libraries(lucent PRIVATE lucent_render lucent_metal lucent_cuda lucent_postprocess)
set_target_properties(lucent PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

# Tests
if(LUCENT_BUILD_TESTS)
    find_package(Catch2 3 CONFIG REQUIRED)
    enable_testing()
    add_executable(lucent_tests
        tests/test_core.cpp
        tests/test_wave5_sobol.cpp
        tests/test_wave5_adaptive.cpp
        tests/test_wave5_media_sss.cpp
        tests/test_wave5_vis_cache.cpp
        tests/test_wave5_splitting.cpp
        tests/test_scene_accel.cpp
        tests/test_bsdf_camera.cpp
        tests/test_transport.cpp
        tests/test_metal.cpp
        tests/test_postprocess.cpp
        tests/test_modern_optics.cpp
        tests/test_cloud_v2.cpp
        tests/test_sss_spectral.cpp
        tests/test_wave5_hwss.cpp
        tests/test_bsdf_v22.cpp
    )
    target_link_libraries(lucent_tests PRIVATE lucent_render lucent_metal lucent_cuda lucent_postprocess Catch2::Catch2WithMain)
    if(LUCENT_ENABLE_PCH)
        target_precompile_headers(lucent_tests PRIVATE
            <catch2/catch_test_macros.hpp>
            <catch2/catch_approx.hpp>
        )
    endif()
    target_compile_definitions(lucent_tests PRIVATE LUCENT_ASSET_DIR="${PROJECT_SOURCE_DIR}/assets")
    add_test(NAME lucent_tests COMMAND lucent_tests)
endif()
