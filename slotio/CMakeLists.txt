cmake_minimum_required(VERSION 3.26)
project(slotio LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
add_compile_options(-O2 -Wall -Wextra)

find_package(Threads REQUIRED)

set(SLOTIO_BACKEND "cpu" CACHE STRING "gpualloc backend baked as the default (cpu | cuda | hip)")
set_property(CACHE SLOTIO_BACKEND PROPERTY STRINGS cpu cuda hip)
if(NOT SLOTIO_BACKEND MATCHES "^(cpu|cuda|hip)$")
  message(FATAL_ERROR "SLOTIO_BACKEND must be cpu, cuda or hip (got '${SLOTIO_BACKEND}')")
endif()
option(SLOTIO_PYTHON "build the nanobind module (needs Python + nanobind)" ON)

if(SLOTIO_PYTHON)
  find_package(Python 3.12 COMPONENTS Interpreter Development.Module REQUIRED)
  find_package(nanobind CONFIG REQUIRED)
endif()

add_library(slotio_core STATIC src/gpualloc.cpp src/reader.cpp src/pool.cpp src/clock.cpp src/ensure.cpp src/rows.cpp src/embed.cpp src/wait.cpp src/ledger.cpp src/arbiter.cpp src/sweep.cpp src/prefetch.cpp src/control_ring.cpp)
target_link_libraries(slotio_core PUBLIC ${CMAKE_DL_LIBS})
target_include_directories(slotio_core PUBLIC include)
target_link_libraries(slotio_core PUBLIC Threads::Threads)
target_compile_definitions(slotio_core PUBLIC SLOTIO_DEFAULT_BACKEND="${SLOTIO_BACKEND}")

if(SLOTIO_PYTHON)
  nanobind_add_module(slotio NB_STATIC src/bindings.cpp)
  target_link_libraries(slotio PRIVATE slotio_core)
  set_target_properties(slotio PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
endif()

enable_testing()
add_executable(slotio_tests tests/test_main.cpp tests/test_reader.cpp tests/test_pool.cpp tests/test_ensure.cpp tests/test_rows.cpp tests/test_arbiter.cpp tests/test_sweep.cpp tests/test_prefetch.cpp tests/test_control_ring.cpp)
target_link_libraries(slotio_tests PRIVATE slotio_core)
target_compile_definitions(slotio_tests PRIVATE
  SLOTIO_BUILD_DIR="${CMAKE_BINARY_DIR}" SLOTIO_SRC_DIR="${CMAKE_CURRENT_SOURCE_DIR}/src")
add_test(NAME slotio COMMAND slotio_tests)
