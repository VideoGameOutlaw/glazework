cmake_minimum_required(VERSION 3.16)
project(glazework CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Bit-identical results across compilers need unfused multiply-adds.
add_compile_options(-ffp-contract=off -Wall -Wextra -Wshadow)

find_package(Threads REQUIRED)

add_library(glaze STATIC
  src/png.cpp
  src/shader_parse.cpp
  src/shader_compile.cpp
  src/shader_vm.cpp
  src/texture.cpp
  src/clip.cpp
  src/raster.cpp
  src/pipeline.cpp
  src/meshes.cpp
  src/scenes.cpp
  src/fixture.cpp)
target_include_directories(glaze PUBLIC src)
target_link_libraries(glaze PUBLIC Threads::Threads)

add_executable(glazework src/main.cpp)
target_link_libraries(glazework PRIVATE glaze)

add_executable(glaze_tests
  tests/test_main.cpp
  tests/test_png_shader.cpp
  tests/test_raster.cpp
  tests/test_pipeline.cpp
  tests/test_golden.cpp
  tests/test_robustness.cpp)
target_link_libraries(glaze_tests PRIVATE glaze)
target_compile_definitions(glaze_tests PRIVATE GLAZE_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")

enable_testing()
add_test(NAME glaze_tests COMMAND glaze_tests)
