cmake_minimum_required(VERSION 3.20)
project(pcfmt_cpp VERSION 2.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(PCFMT_BUILD_TESTS "Build standalone C++ CTest suite (test_pcfmt_cpp)" ON)
option(PCFMT_BUILD_PYTHON "Build pybind11 Python extension (_pcfmt_cpp)" ON)
set(PCFMT_ENABLE_CUDA "AUTO" CACHE STRING "Enable CUDA/cuBLAS FP64 backend (AUTO|ON|OFF)")
set_property(CACHE PCFMT_ENABLE_CUDA PROPERTY STRINGS AUTO ON OFF)

# --- OpenMP ---
find_package(OpenMP REQUIRED)

# --- OpenBLAS (CBLAS + LAPACK symbols in one fast AVX2 library) ---
find_path(CBLAS_INCLUDE_DIR NAMES cblas.h
    PATHS
        /usr/include/x86_64-linux-gnu
        /usr/include/x86_64-linux-gnu/openblas-pthread
        /usr/include/x86_64-linux-gnu/openblas-openmp
        /usr/include/openblas
        /usr/include
        /usr/local/include
    REQUIRED
)

find_library(OPENBLAS_LIB NAMES openblas
    PATHS
        /usr/lib/x86_64-linux-gnu/openblas-pthread
        /usr/lib/x86_64-linux-gnu/openblas-openmp
        /usr/lib/x86_64-linux-gnu
        /usr/local/lib
        /usr/lib64
        /usr/lib
)

if(OPENBLAS_LIB)
    set(PCFMT_BLAS_LIBS "${OPENBLAS_LIB}")
    set(PCFMT_BLAS_NAME "OpenBLAS")
    get_filename_component(OPENBLAS_DIR "${OPENBLAS_LIB}" DIRECTORY)
    if(OPENBLAS_DIR)
        list(APPEND CMAKE_BUILD_RPATH "${OPENBLAS_DIR}")
        list(APPEND CMAKE_INSTALL_RPATH "${OPENBLAS_DIR}")
    endif()
    # Check if LAPACK symbols are already in OpenBLAS or need -llapack
    include(CheckLibraryExists)
    check_library_exists("${OPENBLAS_LIB}" "dsyevd_" "" OPENBLAS_HAS_DSYEVD)
    if(NOT OPENBLAS_HAS_DSYEVD)
        find_package(LAPACK REQUIRED)
        list(APPEND PCFMT_BLAS_LIBS ${LAPACK_LIBRARIES})
    endif()
    check_library_exists("${OPENBLAS_LIB}" "openblas_set_num_threads" "" PCFMT_HAS_OPENBLAS_SET_THREADS)
else()
    find_package(BLAS REQUIRED)
    find_package(LAPACK REQUIRED)
    set(PCFMT_BLAS_LIBS ${BLAS_LIBRARIES} ${LAPACK_LIBRARIES})
    set(PCFMT_BLAS_NAME "GenericBLAS")
    set(PCFMT_HAS_OPENBLAS_SET_THREADS FALSE)
endif()

# --- Optional CUDA / cuBLAS FP64 Backend ---
set(PCFMT_USE_CUDA OFF)
if(PCFMT_ENABLE_CUDA STREQUAL "ON" OR PCFMT_ENABLE_CUDA STREQUAL "AUTO")
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        find_package(CUDAToolkit QUIET)
        if(CUDAToolkit_FOUND)
            set(PCFMT_USE_CUDA ON)
            set(CMAKE_CUDA_STANDARD 17)
            set(CMAKE_CUDA_STANDARD_REQUIRED ON)
            if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
                # Broad FP64 datacenter & workstation coverage (Turing/Ampere/Ada/Hopper)
                set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89;90")
            endif()
            message(STATUS "[pcfmt_cpp] CUDA/cuBLAS FP64 backend ENABLED (nvcc=${CMAKE_CUDA_COMPILER}, archs=${CMAKE_CUDA_ARCHITECTURES})")
        elseif(PCFMT_ENABLE_CUDA STREQUAL "ON")
            message(FATAL_ERROR "PCFMT_ENABLE_CUDA=ON requested, but CUDAToolkit was not found.")
        endif()
    elseif(PCFMT_ENABLE_CUDA STREQUAL "ON")
        message(FATAL_ERROR "PCFMT_ENABLE_CUDA=ON requested, but no CUDA compiler (nvcc) was found.")
    endif()
endif()
if(NOT PCFMT_USE_CUDA)
    message(STATUS "[pcfmt_cpp] Building pure C++20 + OpenMP + ${PCFMT_BLAS_NAME} CPU backend (CUDA disabled)")
endif()

# --- Compiler optimization flags ---
set(PCFMT_CXX_FLAGS -O3 -march=native -funroll-loops -Wall -Wextra -Wno-unused-parameter)

# --- Core C++20 Static Library ---
set(PCFMT_CORE_SOURCES
    src/common.cpp
    src/cholesky.cpp
    src/kikuchi.cpp
    src/layer12.cpp
    src/ex2v.cpp
    src/vcav.cpp
    src/layer3.cpp
    src/triples.cpp
)
if(PCFMT_USE_CUDA)
    list(APPEND PCFMT_CORE_SOURCES src/cuda_backend.cu)
endif()

add_library(pcfmt_core STATIC ${PCFMT_CORE_SOURCES})
target_include_directories(pcfmt_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        ${CBLAS_INCLUDE_DIR}
)
target_compile_options(pcfmt_core PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${PCFMT_CXX_FLAGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Xcompiler=-fPIC>
)
target_compile_definitions(pcfmt_core
    PUBLIC
        PCFMT_BLAS_NAME="${PCFMT_BLAS_NAME}"
        $<$<BOOL:${PCFMT_HAS_OPENBLAS_SET_THREADS}>:PCFMT_HAS_OPENBLAS_SET_THREADS=1>
        $<$<BOOL:${PCFMT_USE_CUDA}>:PCFMT_HAS_CUDA=1>
)
target_link_libraries(pcfmt_core
    PUBLIC
        OpenMP::OpenMP_CXX
        ${PCFMT_BLAS_LIBS}
)
if(PCFMT_USE_CUDA)
    target_link_libraries(pcfmt_core PUBLIC CUDA::cudart CUDA::cublas)
endif()

# --- Standalone CTest Suite ---
if(PCFMT_BUILD_TESTS)
    enable_testing()
    add_executable(test_pcfmt_cpp tests/test_pcfmt_cpp.cpp)
    target_compile_options(test_pcfmt_cpp PRIVATE ${PCFMT_CXX_FLAGS})
    target_link_libraries(test_pcfmt_cpp PRIVATE pcfmt_core)
    add_test(NAME test_pcfmt_cpp COMMAND test_pcfmt_cpp)
endif()

# --- pybind11 Python Extension (_pcfmt_cpp) ---
if(PCFMT_BUILD_PYTHON)
    find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)
    if(NOT pybind11_DIR)
        execute_process(
            COMMAND "${Python3_EXECUTABLE}" -m pybind11 --cmakedir
            OUTPUT_VARIABLE PYBIND11_CMAKE_DIR
            OUTPUT_STRIP_TRAILING_WHITESPACE
            RESULT_VARIABLE PYBIND11_RES
        )
        if(PYBIND11_RES EQUAL 0)
            set(pybind11_DIR "${PYBIND11_CMAKE_DIR}")
        endif()
    endif()
    find_package(pybind11 CONFIG REQUIRED)

    pybind11_add_module(_pcfmt_cpp MODULE src/pybind_module.cpp)
    target_compile_options(_pcfmt_cpp PRIVATE ${PCFMT_CXX_FLAGS})
    target_link_libraries(_pcfmt_cpp PRIVATE pcfmt_core)
    if(CMAKE_LIBRARY_OUTPUT_DIRECTORY)
        set_target_properties(_pcfmt_cpp PROPERTIES
            LIBRARY_OUTPUT_DIRECTORY "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}"
        )
    endif()
endif()
