# Build of the cpygad shared library (loaded at runtime via ctypes, see
# pygad/C/__init__.py) and installation of the command-line scripts.
#
# Normally driven by scikit-build-core (`pip install .` / `pip install -e .`).
# A stand-alone developer build drops the library straight into the source
# tree, where pygad/C/__init__.py finds it:
#
#     cmake -S . -B build/dev && cmake --build build/dev
#
# Dependencies are located with CMake's own FindGSL / FindOpenMP modules.
# Non-standard locations can be given with GSL_ROOT_DIR / OpenMP_ROOT (as CMake
# or environment variables); GSL_HOME is honoured for backwards compatibility.
cmake_minimum_required(VERSION 3.18...3.31)
project(cpygad LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# The C++ code relies on assert() for internal consistency checks (octree,
# FoF); the previous setuptools build never defined NDEBUG, so keep them.
foreach(_cfg RELEASE RELWITHDEBINFO MINSIZEREL)
  string(REPLACE "-DNDEBUG" "" CMAKE_CXX_FLAGS_${_cfg} "${CMAKE_CXX_FLAGS_${_cfg}}")
endforeach()

if(NOT DEFINED GSL_ROOT_DIR AND NOT DEFINED ENV{GSL_ROOT_DIR} AND DEFINED ENV{GSL_HOME})
  set(GSL_ROOT_DIR "$ENV{GSL_HOME}")
endif()

if(APPLE)
  # Homebrew keeps libomp keg-only (Apple clang ships no OpenMP runtime), so
  # point FindOpenMP / FindGSL at the Homebrew prefix unless told otherwise.
  find_program(BREW_EXECUTABLE brew)
  if(BREW_EXECUTABLE)
    execute_process(
      COMMAND "${BREW_EXECUTABLE}" --prefix
      OUTPUT_VARIABLE _brew_prefix
      OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_QUIET)
    if(_brew_prefix)
      list(APPEND CMAKE_PREFIX_PATH "${_brew_prefix}")
      if(NOT DEFINED OpenMP_ROOT AND NOT DEFINED ENV{OpenMP_ROOT})
        set(OpenMP_ROOT "${_brew_prefix}/opt/libomp")
      endif()
    endif()
  endif()
endif()

find_package(GSL REQUIRED)
find_package(OpenMP REQUIRED COMPONENTS CXX)

file(GLOB CPYGAD_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/pygad/C/src/*.cpp")
add_library(cpygad MODULE ${CPYGAD_SOURCES})
target_include_directories(cpygad PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/pygad/C/include")
target_compile_options(cpygad PRIVATE -pedantic -Wall -Wextra -Wno-unused-parameter)
target_link_libraries(cpygad PRIVATE GSL::gsl GSL::gslcblas OpenMP::OpenMP_CXX)
find_library(MATH_LIBRARY m)
if(MATH_LIBRARY)
  target_link_libraries(cpygad PRIVATE ${MATH_LIBRARY})
endif()

# ctypes loads the library by file name: always call it `cpygad.so`
# (no `lib` prefix, no `.dylib` / Python-ABI suffix) on every platform.
set_target_properties(cpygad PROPERTIES PREFIX "" SUFFIX ".so")

if(SKBUILD)
  install(TARGETS cpygad LIBRARY DESTINATION pygad/C)
  install(
    PROGRAMS
      bin/ginsp
      bin/gconv
      bin/gCache3
      bin/gCatalog3
      bin/gStarform3
    DESTINATION "${SKBUILD_SCRIPTS_DIR}")
else()
  set_target_properties(cpygad PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/pygad/C")
endif()
