cmake_minimum_required(VERSION 3.24)
project(senkou LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 20)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Target GPU architecture(s). Default: sm_121 (NVIDIA DGX Spark / GB10).
# Examples: -DSENKOU_CUDA_ARCH=120 (RTX 5090 / RTX PRO 6000 Blackwell), -DSENKOU_CUDA_ARCH="120;121".
set(SENKOU_CUDA_ARCH "121" CACHE STRING "CUDA SM architecture(s) to build for, e.g. 121 (GB10) or 120 (RTX 50xx / RTX PRO 6000)")
option(SENKOU_PTXAS_VERBOSE "Print ptxas register/spill usage for every kernel" OFF)

set(CMAKE_CUDA_ARCHITECTURES OFF)
foreach(arch IN LISTS SENKOU_CUDA_ARCH)
  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -gencode arch=compute_${arch},code=sm_${arch}")
endforeach()
set(CMAKE_CUDA_FLAGS_RELEASE "-O3")
# #128-D "loop is not reachable": emitted for template instantiations where a compile-time flag
# (e.g. XH=true in hc_fused.cuh) makes a loop dead on purpose. Diagnostic only; code generation is unchanged.
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -diag-suppress=128")
message(STATUS "senkou: building for sm_${SENKOU_CUDA_ARCH}")

find_package(CUDAToolkit REQUIRED)

function(senkou_target name src)
  add_executable(${name} ${src})
  target_link_libraries(${name} PRIVATE CUDA::cublas)
  if(SENKOU_PTXAS_VERBOSE)
    target_compile_options(${name} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=-v>)
  endif()
  if(ARGN)
    target_compile_definitions(${name} PRIVATE ${ARGN})
  endif()
endfunction()

# Qwen3.8-Flash-Next 125B (Unsloth UD-IQ4_XS GGUF + shared MTP Q8_0)
senkou_target(senkou          src/senkou/senkou.cu)
senkou_target(senkou_test     src/senkou/senkou_test.cu)
senkou_target(senkou_kbench   src/senkou/kbench.cu)
# Qwen4-35B-A3B (GGUF / NVFP4 / FP8 / BF16). Same sources, geometry switched by SENKOU_ARCH_35B.
# ./build/senkou re-executes ./build/senkou_35b automatically when given a 35B model.
senkou_target(senkou_35b        src/senkou/senkou.cu      SENKOU_ARCH_35B)
senkou_target(senkou_35b_test   src/senkou/senkou_test.cu SENKOU_ARCH_35B)
senkou_target(senkou_35b_kbench src/senkou/kbench.cu      SENKOU_ARCH_35B)
# Calibration helper (dump GGUF tensors as fp32, check .senkoucal files)
add_executable(senkou_cal src/senkou/senkou_cal.cu)
