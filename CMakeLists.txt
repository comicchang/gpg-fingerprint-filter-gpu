cmake_minimum_required(VERSION 3.20)
project(gpg-fingerprint-filter-gpu LANGUAGES CXX)

if(APPLE)
    enable_language(OBJCXX)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(GPG_STATIC_BACKENDS "Link the GPU backends into the executable instead of dlopen plugins" OFF)

find_package(Threads REQUIRED)

# Windows system libraries used by platform_compat.hpp (DACL checks) and fast_25519.cpp (CSPRNG).
# MSVC needs /utf-8 for the UTF-8 string literals in main.cpp; the default code page would mangle
# the em dash in diagnostics.
set(GPG_PLATFORM_LIBS)
if(WIN32)
    list(APPEND GPG_PLATFORM_LIBS advapi32 bcrypt)
endif()
if(MSVC)
    add_compile_options(/utf-8)
endif()

# ---- libgcrypt (pkg-config first, then plain header/library lookup) --------------------------
find_package(PkgConfig QUIET)
if(PkgConfig_FOUND AND NOT WIN32)
    pkg_check_modules(GCRYPT QUIET libgcrypt)
endif()
if(GCRYPT_FOUND)
    set(GPG_GCRYPT_INCLUDE_DIRS ${GCRYPT_INCLUDE_DIRS})
    set(GPG_GCRYPT_LIBRARIES ${GCRYPT_LIBRARIES})
    set(GPG_GCRYPT_LIBRARY_DIRS ${GCRYPT_LIBRARY_DIRS})
    message(STATUS "libgcrypt: ${GCRYPT_LIBRARIES} (pkg-config)")
else()
    find_path(GPG_GCRYPT_INCLUDE_DIR gcrypt.h REQUIRED)
    find_library(GPG_GCRYPT_LIBRARY NAMES gcrypt libgcrypt REQUIRED)
    set(GPG_GCRYPT_INCLUDE_DIRS ${GPG_GCRYPT_INCLUDE_DIR})
    set(GPG_GCRYPT_LIBRARIES ${GPG_GCRYPT_LIBRARY})
    message(STATUS "libgcrypt: ${GPG_GCRYPT_LIBRARY}")
endif()

# ---- Backend auto-detection (mirrors the Makefile's ENABLE_* logic) --------------------------
# Pass -DENABLE_METAL=OFF / -DENABLE_OPENCL=OFF / ... to skip a backend.
set(ENABLE_CPU ON CACHE BOOL "Portable multi-threaded CPU backend (always built)")

if(APPLE AND NOT DEFINED ENABLE_METAL)
    set(ENABLE_METAL ON CACHE BOOL "Apple Metal backend (runtime MSL JIT)")
endif()

if(NOT DEFINED ENABLE_OPENCL)
    set(ENABLE_OPENCL OFF CACHE BOOL "OpenCL 1.2 backend (runtime OpenCL C JIT)")
    if(APPLE)
        # The headers live in the active SDK, so only the framework needs to be found.
        find_library(OPENCL_LIBRARY OpenCL)
        if(OPENCL_LIBRARY)
            set(ENABLE_OPENCL ON CACHE BOOL "OpenCL 1.2 backend (runtime OpenCL C JIT)" FORCE)
        endif()
    else()
        find_package(OpenCL QUIET)
        if(OpenCL_FOUND)
            set(ENABLE_OPENCL ON CACHE BOOL "OpenCL 1.2 backend (runtime OpenCL C JIT)" FORCE)
        endif()
    endif()
endif()
if(NOT DEFINED ENABLE_CUDA)
    set(ENABLE_CUDA OFF CACHE BOOL "CUDA/NVRTC backend")
    find_path(CUDA_INCLUDE_DIR cuda.h
              HINTS ${CUDA_PATH} $ENV{CUDA_PATH} $ENV{CUDA_HOME} /usr/local/cuda /opt/cuda
              PATH_SUFFIXES include)
    find_library(NVRTC_LIBRARY nvrtc
                 HINTS ${CUDA_PATH} $ENV{CUDA_PATH} $ENV{CUDA_HOME} /usr/local/cuda /opt/cuda
                 PATH_SUFFIXES lib64 lib)
    find_library(CUDA_LIBRARY cuda
                 HINTS ${CUDA_PATH} $ENV{CUDA_PATH} $ENV{CUDA_HOME} /usr/local/cuda /opt/cuda
                 PATH_SUFFIXES lib64 lib lib64/stubs lib/stubs)
    if(CUDA_INCLUDE_DIR AND NVRTC_LIBRARY AND CUDA_LIBRARY)
        set(ENABLE_CUDA ON CACHE BOOL "CUDA/NVRTC backend" FORCE)
    endif()
endif()
# AMD ROCm/HIP: hiprtc JIT + HIP module/stream pipeline. ROCm ships only on Linux.
if(NOT DEFINED ENABLE_HIP)
    set(ENABLE_HIP OFF CACHE BOOL "AMD ROCm/HIP backend (runtime hiprtc JIT)")
    if(NOT APPLE)
        find_path(HIP_INCLUDE_DIR hip/hip_runtime.h
                  HINTS ${ROCM_PATH} $ENV{ROCM_PATH} $ENV{HIP_PATH} /opt/rocm
                  PATH_SUFFIXES include)
        find_library(AMD_HIP_LIBRARY amdhip64
                     HINTS ${ROCM_PATH} $ENV{ROCM_PATH} $ENV{HIP_PATH} /opt/rocm
                     PATH_SUFFIXES lib lib64)
        find_library(HIPRTC_LIBRARY hiprtc
                     HINTS ${ROCM_PATH} $ENV{ROCM_PATH} $ENV{HIP_PATH} /opt/rocm
                     PATH_SUFFIXES lib lib64)
        if(HIP_INCLUDE_DIR AND AMD_HIP_LIBRARY AND HIPRTC_LIBRARY)
            set(ENABLE_HIP ON CACHE BOOL "AMD ROCm/HIP backend (runtime hiprtc JIT)" FORCE)
        endif()
    endif()
endif()
# Vulkan compute: GLSL 4.50 -> SPIR-V at run time (libshaderc, else glslangValidator).
if(NOT DEFINED ENABLE_VULKAN)
    set(ENABLE_VULKAN OFF CACHE BOOL "Vulkan compute backend (runtime GLSL -> SPIR-V)")
    find_path(VULKAN_INCLUDE_DIR vulkan/vulkan.h
              HINTS ${VULKAN_SDK} $ENV{VULKAN_SDK} /opt/homebrew /usr/local
              PATH_SUFFIXES include)
    find_library(VULKAN_LIBRARY vulkan
                 HINTS ${VULKAN_SDK} $ENV{VULKAN_SDK} /opt/homebrew /usr/local
                 PATH_SUFFIXES lib lib64)
    if(VULKAN_INCLUDE_DIR AND VULKAN_LIBRARY)
        set(ENABLE_VULKAN ON CACHE BOOL "Vulkan compute backend (runtime GLSL -> SPIR-V)" FORCE)
    endif()
endif()
if(ENABLE_VULKAN)
    # Optional in-process GLSL compiler (falls back to the glslangValidator CLI at run time).
    pkg_check_modules(SHADERC QUIET shaderc)
    if(SHADERC_FOUND)
        message(STATUS "shaderc: ${SHADERC_LIBRARIES} (pkg-config)")
    endif()
endif()

# ---- Sources ----------------------------------------------------------------------------------
set(CORE_SOURCES
    fast_25519.cpp
    gpg_helper.cpp
    sha1_precomp.cpp
    pattern_compiler.cpp
    gpu_runner.cpp)

# Plugin modules carry the dialect compiler, hash-job helpers and shared runner utilities, but
# compile gpu_runner.cpp without the host backend registry (GPG_FILTER_NO_REGISTRY).
set(PLUGIN_CORE_SOURCES
    fast_25519.cpp
    gpg_helper.cpp
    sha1_precomp.cpp
    pattern_compiler.cpp
    gpu_runner.cpp)

set(HOST_SOURCES main.cpp cpu_runner.cpp)
set(HOST_DEFINES ENABLE_CPU=1)
set(HOST_LIBS Threads::Threads ${GPG_GCRYPT_LIBRARIES} ${GPG_PLATFORM_LIBS} ${CMAKE_DL_LIBS})
set(GPG_BACKEND_OUTPUT_DIR ${CMAKE_BINARY_DIR}/backends)

# Backends become either plugin modules (default) or static additions to the executable.
set(PLUGIN_TARGETS)
set(BACKEND_SOURCES)

function(gpg_add_backend name source)
    set(options OBJCXX)
    set(one_value_args)
    set(multi_value_args DEFINES LIBS INCLUDE_DIRS)
    cmake_parse_arguments(ARG "${options}" "${one_value_args}" "${multi_value_args}" ${ARGN})

    if(GPG_STATIC_BACKENDS)
        set(HOST_SOURCES ${HOST_SOURCES} ${source} PARENT_SCOPE)
        set(HOST_DEFINES ${HOST_DEFINES} ENABLE_${name}=1 PARENT_SCOPE)
        set(HOST_LIBS ${HOST_LIBS} ${ARG_LIBS} PARENT_SCOPE)
        return()
    endif()

    add_library(gpg_backend_${name} MODULE ${source} ${PLUGIN_CORE_SOURCES})
    target_compile_definitions(gpg_backend_${name} PRIVATE GPG_FILTER_PLUGIN=1 GPG_FILTER_NO_REGISTRY=1 ${ARG_DEFINES})
    target_include_directories(gpg_backend_${name} PRIVATE ${GPG_GCRYPT_INCLUDE_DIRS} ${ARG_INCLUDE_DIRS})
    target_link_directories(gpg_backend_${name} PRIVATE ${GPG_GCRYPT_LIBRARY_DIRS})
    target_link_libraries(gpg_backend_${name} PRIVATE Threads::Threads ${GPG_GCRYPT_LIBRARIES} ${GPG_PLATFORM_LIBS} ${ARG_LIBS})
    set_target_properties(gpg_backend_${name} PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY ${GPG_BACKEND_OUTPUT_DIR}
        RUNTIME_OUTPUT_DIRECTORY ${GPG_BACKEND_OUTPUT_DIR})
    # Multi-config generators (Visual Studio, Xcode, Ninja Multi-Config) append <CONFIG>/ to the
    # output directory unless every configuration is pinned. The host looks for plugins in
    # <exe_dir>/backends, so keep all configurations flat in `${build}/backends`.
    foreach(gpg_config DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
        set_target_properties(gpg_backend_${name} PROPERTIES
            LIBRARY_OUTPUT_DIRECTORY_${gpg_config} ${GPG_BACKEND_OUTPUT_DIR}
            RUNTIME_OUTPUT_DIRECTORY_${gpg_config} ${GPG_BACKEND_OUTPUT_DIR})
    endforeach()
    if(WIN32)
        # CMake's MODULE default on Windows is already "" (gpg_backend_<name>.dll), matching
        # platform_compat::dynamic_library_prefix(); pin it so a toolchain change cannot drift.
        set_target_properties(gpg_backend_${name} PROPERTIES PREFIX "")
    endif()
    if(APPLE)
        # Apple convention (and what gpu_runner.cpp prefers): libgpg_backend_<name>.dylib.
        set_target_properties(gpg_backend_${name} PROPERTIES SUFFIX ".dylib")
    endif()
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(gpg_backend_${name} PRIVATE -Wall -Wextra)
    endif()
    if(ARG_OBJCXX)
        set_source_files_properties(${source} PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
    endif()
    if(name STREQUAL "opencl" AND APPLE)
        set_source_files_properties(${source} PROPERTIES COMPILE_OPTIONS "-Wno-deprecated-declarations")
    endif()
    set(PLUGIN_TARGETS ${PLUGIN_TARGETS} gpg_backend_${name} PARENT_SCOPE)
    message(STATUS "plugin: backends/libgpg_backend_${name}")
endfunction()

if(ENABLE_METAL)
    find_library(FOUNDATION_LIBRARY Foundation REQUIRED)
    find_library(METAL_LIBRARY Metal REQUIRED)
    gpg_add_backend(metal metal_runner.mm OBJCXX LIBS ${FOUNDATION_LIBRARY} ${METAL_LIBRARY})
endif()

if(ENABLE_OPENCL)
    if(APPLE)
        # Explicit -DENABLE_OPENCL=ON skips auto-detection, so resolve the framework here.
        find_library(OPENCL_LIBRARY OpenCL REQUIRED)
        set(OPENCL_LIBS ${OPENCL_LIBRARY})
        set(OPENCL_INCLUDE_DIRS "")
    else()
        # FindOpenCL may provide OpenCL::OpenCL only in newer CMake versions; use the
        # documented variables so a CMake upgrade cannot break configuration.
        find_package(OpenCL REQUIRED)
        set(OPENCL_LIBS ${OpenCL_LIBRARIES})
        set(OPENCL_INCLUDE_DIRS ${OpenCL_INCLUDE_DIRS})
    endif()
    gpg_add_backend(opencl opencl_runner.cpp
                    INCLUDE_DIRS ${OPENCL_INCLUDE_DIRS}
                    LIBS ${OPENCL_LIBS})
endif()

if(ENABLE_CUDA)
    gpg_add_backend(cuda key_test.cpp
                    DEFINES ENABLE_CUDA=1
                    INCLUDE_DIRS ${CUDA_INCLUDE_DIR}
                    LIBS ${NVRTC_LIBRARY} ${CUDA_LIBRARY})
endif()

if(ENABLE_HIP)
    gpg_add_backend(hip hip_runner.cpp
                    INCLUDE_DIRS ${HIP_INCLUDE_DIR}
                    LIBS ${AMD_HIP_LIBRARY} ${HIPRTC_LIBRARY})
endif()

if(ENABLE_VULKAN)
    if(SHADERC_FOUND)
        gpg_add_backend(vulkan vulkan_runner.cpp
                        DEFINES GPG_FILTER_HAVE_SHADERC=1
                        INCLUDE_DIRS ${VULKAN_INCLUDE_DIR} ${SHADERC_INCLUDE_DIRS}
                        LIBS ${VULKAN_LIBRARY} ${SHADERC_LIBRARIES})
    else()
        gpg_add_backend(vulkan vulkan_runner.cpp
                        INCLUDE_DIRS ${VULKAN_INCLUDE_DIR}
                        LIBS ${VULKAN_LIBRARY})
    endif()
endif()

message(STATUS "Backends: metal=${ENABLE_METAL} opencl=${ENABLE_OPENCL} cuda=${ENABLE_CUDA} hip=${ENABLE_HIP} vulkan=${ENABLE_VULKAN} cpu=${ENABLE_CPU} static=${GPG_STATIC_BACKENDS}")
message(STATUS "[gpg-fingerprint-filter-gpu] Pick a vanity pattern your future self can brag about without losing the passphrase.")

add_executable(gpg-fingerprint-filter-gpu ${CORE_SOURCES} ${HOST_SOURCES})
target_compile_definitions(gpg-fingerprint-filter-gpu PRIVATE ${HOST_DEFINES})
target_include_directories(gpg-fingerprint-filter-gpu PRIVATE ${GPG_GCRYPT_INCLUDE_DIRS})
target_link_directories(gpg-fingerprint-filter-gpu PRIVATE ${GPG_GCRYPT_LIBRARY_DIRS})
target_link_libraries(gpg-fingerprint-filter-gpu PRIVATE ${HOST_LIBS})
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(gpg-fingerprint-filter-gpu PRIVATE -Wall -Wextra)
endif()
if(GPG_STATIC_BACKENDS AND ENABLE_METAL)
    set_source_files_properties(metal_runner.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
endif()
if(ENABLE_OPENCL AND APPLE AND GPG_STATIC_BACKENDS)
    set_source_files_properties(opencl_runner.cpp PROPERTIES COMPILE_OPTIONS "-Wno-deprecated-declarations")
endif()

# ---- Tests: always pure CPU + libgcrypt (dialect shims + CpuDeviceRunner + plugin loader) ----
enable_testing()
add_executable(test_all tests/test_all.cpp ${CORE_SOURCES} cpu_runner.cpp)
target_compile_definitions(test_all PRIVATE ENABLE_CPU=1)
target_include_directories(test_all PRIVATE ${GPG_GCRYPT_INCLUDE_DIRS})
target_link_directories(test_all PRIVATE ${GPG_GCRYPT_LIBRARY_DIRS})
target_link_libraries(test_all PRIVATE Threads::Threads ${GPG_GCRYPT_LIBRARIES} ${GPG_PLATFORM_LIBS} ${CMAKE_DL_LIBS})
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(test_all PRIVATE -Wall -Wextra)
endif()
add_test(NAME test_all COMMAND test_all)
set_tests_properties(test_all PROPERTIES ENVIRONMENT "CXX=${CMAKE_CXX_COMPILER}")
