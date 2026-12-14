cmake_minimum_required(VERSION 3.18)
project(cuda_yolo_preprocess LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(LB_CPU_ONLY "Build only the CPU reference and tests (no CUDA needed)" OFF)

# ---- CPU part: builds everywhere ----------------------------------------
add_library(letterbox_cpu STATIC src/preprocess_cpu.cpp)
target_include_directories(letterbox_cpu PUBLIC include)

add_executable(test_cpu tests/test_cpu.cpp)
target_link_libraries(test_cpu PRIVATE letterbox_cpu)

add_executable(dump_cpu tools/dump_cpu.cpp)
target_link_libraries(dump_cpu PRIVATE letterbox_cpu)

enable_testing()
add_test(NAME test_cpu COMMAND test_cpu)

# ---- CUDA part ---------------------------------------------------------------
if(NOT LB_CPU_ONLY)
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
      # 75 Turing (T4, RTX 20), 86 Ampere (RTX 30), 87 Jetson Orin, 89 Ada (RTX 40)
      set(CMAKE_CUDA_ARCHITECTURES 75 86 87 89)
    endif()

    add_library(letterbox_gpu STATIC src/preprocess_gpu.cu)
    target_include_directories(letterbox_gpu PUBLIC include)
    target_compile_definitions(letterbox_gpu PUBLIC LB_WITH_CUDA)
    target_compile_options(letterbox_gpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
    target_link_libraries(letterbox_gpu PUBLIC letterbox_cpu)

    add_executable(bench tools/bench.cu)
    target_link_libraries(bench PRIVATE letterbox_gpu)

    add_executable(test_gpu tests/test_gpu.cu)
    target_link_libraries(test_gpu PRIVATE letterbox_gpu)
    add_test(NAME test_gpu COMMAND test_gpu)
  else()
    message(WARNING "No CUDA compiler found: building the CPU reference and tests only.")
  endif()
endif()
