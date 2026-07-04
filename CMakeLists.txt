# SHOCK — GPU finite-volume Euler solver (CUDA).
# Build:  cmake -S docs -B docs/build && cmake --build docs/build -j
#
# The host compiler is pinned to g++-15 because CUDA 13's nvcc does not accept
# the system gcc 16; that is set via CMAKE_CUDA_HOST_COMPILER below.
cmake_minimum_required(VERSION 3.18)

set(CMAKE_CUDA_HOST_COMPILER /usr/bin/g++-15 CACHE FILEPATH "nvcc host compiler")
project(shock LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES 75)            # GTX 1660 Ti = Turing sm_75
set(CMAKE_CUDA_FLAGS "-allow-unsupported-compiler" CACHE STRING "" FORCE)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Engine as a shared library: libshock.so is the surface the Python (ctypes)
# front-end loads, and the CLI links the same code.
add_library(shock SHARED src/shock_engine.cu)
target_include_directories(shock PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)

add_executable(shock_cli src/cli_main.cpp)
target_link_libraries(shock_cli PRIVATE shock)
