cmake_minimum_required(VERSION 3.20)
project(polypack VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(POLYPACK_BUILD_TESTS "Build polypack unit tests" ON)
option(POLYPACK_BUILD_EXAMPLES "Build polypack examples" ON)

# --- GMP (exact arbitrary-precision rationals) ------------------------------
find_path(GMP_INCLUDE_DIR NAMES gmpxx.h)
find_library(GMP_LIBRARY NAMES gmp)
find_library(GMPXX_LIBRARY NAMES gmpxx)
if(NOT GMP_INCLUDE_DIR OR NOT GMP_LIBRARY OR NOT GMPXX_LIBRARY)
  message(FATAL_ERROR
    "GMP with C++ bindings not found. Install it, e.g. `sudo apt install libgmp-dev`.")
endif()

add_library(GMP::gmp UNKNOWN IMPORTED)
set_target_properties(GMP::gmp PROPERTIES
  IMPORTED_LOCATION "${GMP_LIBRARY}"
  INTERFACE_INCLUDE_DIRECTORIES "${GMP_INCLUDE_DIR}")
add_library(GMP::gmpxx UNKNOWN IMPORTED)
set_target_properties(GMP::gmpxx PROPERTIES
  IMPORTED_LOCATION "${GMPXX_LIBRARY}"
  INTERFACE_INCLUDE_DIRECTORIES "${GMP_INCLUDE_DIR}"
  INTERFACE_LINK_LIBRARIES GMP::gmp)

# --- Library -----------------------------------------------------------------
add_library(polypack
  src/rational.cpp
  src/geometry.cpp
  src/rotation.cpp
  src/polygon.cpp
  src/svg.cpp
  src/overlap.cpp
  src/bin.cpp
  src/generator.cpp
  src/slide.cpp
  src/raster.cpp
  src/env.cpp
  src/offline.cpp
)
add_library(polypack::polypack ALIAS polypack)
target_include_directories(polypack PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(polypack PUBLIC GMP::gmpxx)
target_compile_options(polypack PRIVATE
  $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -Wpedantic -Wshadow>)

# --- Tests -------------------------------------------------------------------
if(POLYPACK_BUILD_TESTS)
  enable_testing()
  add_executable(polypack_tests tests/test_main.cpp)
  target_link_libraries(polypack_tests PRIVATE polypack)
  add_test(NAME polypack_tests COMMAND polypack_tests)
endif()

# --- Training (libtorch) -----------------------------------------------------
# libtorch is picked up automatically from <repo>/libtorch (see
# scripts/fetch_libtorch.sh); otherwise pass -DCMAKE_PREFIX_PATH=/path/to/libtorch.
#
# libtorch's own CMake config insists on a working CUDA compiler (nvcc) when
# it is a CUDA build, although this project has no CUDA code: libtorch ships
# every CUDA library it needs. With POLYPACK_TORCH_DIRECT the libraries are
# linked directly instead, so no CUDA toolkit is needed (AUTO does that when
# no working nvcc is found, e.g. under WSL or with a host compiler too new for
# the installed nvcc).
option(POLYPACK_BUILD_TRAINING "Build the libtorch training tools" ON)
set(POLYPACK_LIBTORCH_DIR "${CMAKE_CURRENT_SOURCE_DIR}/libtorch" CACHE PATH
    "libtorch directory (scripts/fetch_libtorch.sh puts it here)")
set(POLYPACK_TORCH_DIRECT "AUTO" CACHE STRING
    "Link libtorch directly instead of through its CMake config: AUTO, ON or OFF")
set_property(CACHE POLYPACK_TORCH_DIRECT PROPERTY STRINGS AUTO ON OFF)
if(POLYPACK_BUILD_TRAINING)
  set(_lt "${POLYPACK_LIBTORCH_DIR}")
  set(_torch_direct OFF)
  if(EXISTS "${_lt}/lib/libtorch.so" AND EXISTS "${_lt}/include/torch")
    if(POLYPACK_TORCH_DIRECT STREQUAL "ON")
      set(_torch_direct ON)
    elseif(POLYPACK_TORCH_DIRECT STREQUAL "AUTO" AND EXISTS "${_lt}/lib/libtorch_cuda.so")
      include(CheckLanguage)
      check_language(CUDA)
      if(NOT CMAKE_CUDA_COMPILER)
        set(_torch_direct ON)
        message(STATUS "libtorch is a CUDA build and no working CUDA compiler was found: "
                       "linking it directly (no CUDA toolkit needed)")
      endif()
    endif()
  endif()

  if(_torch_direct)
    find_package(Threads REQUIRED)
    add_library(polypack_torch INTERFACE)
    target_include_directories(polypack_torch SYSTEM INTERFACE
      "${_lt}/include" "${_lt}/include/torch/csrc/api/include")
    target_compile_definitions(polypack_torch INTERFACE _GLIBCXX_USE_CXX11_ABI=1)
    set(_torch_libs "${_lt}/lib/libtorch.so" "${_lt}/lib/libtorch_cpu.so" "${_lt}/lib/libc10.so")
    if(EXISTS "${_lt}/lib/libtorch_cuda.so")
      list(APPEND _torch_libs "${_lt}/lib/libtorch_cuda.so" "${_lt}/lib/libc10_cuda.so")
    endif()
    # Nothing here calls into libtorch_cuda directly, but it must still be
    # loaded: loading it is what makes the GPU available. --as-needed (the
    # Ubuntu default) would drop it.
    target_link_options(polypack_torch INTERFACE "LINKER:--no-as-needed")
    target_link_libraries(polypack_torch INTERFACE ${_torch_libs} Threads::Threads)
    set(Torch_FOUND TRUE)
    set(TORCH_LIBRARIES polypack_torch)
    message(STATUS "libtorch linked directly from ${_lt}")
  else()
    if(EXISTS "${_lt}/share/cmake/Torch")
      list(APPEND CMAKE_PREFIX_PATH "${_lt}")
    endif()
    find_package(Torch QUIET)
  endif()

  if(Torch_FOUND)
    message(STATUS "libtorch found: building polypack_train / polypack_evaluate / polypack_visualize")
    add_library(polypack_train_common STATIC train/model.cpp train/common.cpp)
    target_include_directories(polypack_train_common PUBLIC train)
    target_link_libraries(polypack_train_common PUBLIC polypack ${TORCH_LIBRARIES})
    target_compile_options(polypack_train_common PRIVATE
      $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra>)

    add_executable(polypack_train train/train.cpp)
    target_link_libraries(polypack_train PRIVATE polypack_train_common)
    add_executable(polypack_evaluate train/evaluate.cpp)
    target_link_libraries(polypack_evaluate PRIVATE polypack_train_common)
    add_executable(polypack_visualize train/visualize.cpp)
    target_link_libraries(polypack_visualize PRIVATE polypack_train_common)
    # Prints whether the GPU can be used (scripts/setup.sh runs it).
    add_executable(polypack_device_check train/device_check.cpp)
    target_link_libraries(polypack_device_check PRIVATE ${TORCH_LIBRARIES})
  else()
    message(STATUS "libtorch not found: training tools skipped "
                   "(pass -DCMAKE_PREFIX_PATH=/path/to/libtorch to enable)")
  endif()
endif()

# --- Examples ----------------------------------------------------------------
if(POLYPACK_BUILD_EXAMPLES)
  add_executable(polypack_demo examples/demo.cpp)
  target_link_libraries(polypack_demo PRIVATE polypack)
endif()
