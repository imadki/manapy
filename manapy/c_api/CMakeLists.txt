cmake_minimum_required(VERSION 3.17)

option(MANAPY_BUILD_COMPUTE "Build the C++ and CUDA kernels for Manapy" OFF)
if(MANAPY_BUILD_COMPUTE)
  include(compute.cmake)
  return()
endif()
project(manapy_part LANGUAGES C CXX)

# =========================================================
# Global settings
# =========================================================
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Static linking (important for Python wheels)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(SHARED OFF CACHE BOOL "" FORCE)

# =========================================================
# Python
# =========================================================
find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)

# =========================================================
# NumPy include path
# =========================================================
execute_process(
        COMMAND "${Python_EXECUTABLE}" -c "import numpy; print(numpy.get_include())"
        OUTPUT_VARIABLE NumPy_INCLUDE_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
)

if(NOT NumPy_INCLUDE_DIR)
    message(FATAL_ERROR "NumPy not found")
endif()

# =========================================================
# GKlib / METIS configuration
# =========================================================

# Add our custom third_party CMakeLists.txt that builds metis_32 (int32) and metis_64 (int64)
add_subdirectory(third_party EXCLUDE_FROM_ALL)

# =========================================================
# Source files
# =========================================================
set(SOURCES
        src/py_manapy_part.cpp
        src/partitioning.cpp
        src/utils.cpp
        src/LocalDomainStruct.cpp
        src/compute_cell_center_volume.cpp
)

# =========================================================
# Common include directories
# =========================================================
set(INCLUDE_DIRS
        ${NumPy_INCLUDE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/includes
)

# =========================================================
# Function to create Python module
# =========================================================
function(create_manapy_module target_name int_type float_type metis_target)
    python_add_library(${target_name} MODULE ${SOURCES})

    target_include_directories(${target_name} PRIVATE ${INCLUDE_DIRS})

    target_compile_definitions(${target_name} PRIVATE
            MODULE_NAME=${target_name}
            FLOAT_TYPE_SIZE=${float_type}
            INT_TYPE_SIZE=${int_type}
            NPY_NO_DEPRECATED_API=NPY_1_7_API_VERSION
    )

    if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(${target_name} PRIVATE -O3) #-Wall -Wextra
    endif()

    target_link_libraries(${target_name} PRIVATE
            ${metis_target}
    )

    # Remove lib prefix (Python expects module.so)
    set_target_properties(${target_name} PROPERTIES
            PREFIX ""
    )
endfunction()

# =========================================================
# Build modules
# =========================================================
create_manapy_module(manapy_part32_32 32 32 metis_32)
create_manapy_module(manapy_part32_64 32 64 metis_32)
create_manapy_module(manapy_part64_32 64 32 metis_64)
create_manapy_module(manapy_part64_64 64 64 metis_64)

# =========================================================
# Install (required for wheel packaging)
# =========================================================
install(TARGETS
        manapy_part32_32
        manapy_part32_64
        manapy_part64_32
        manapy_part64_64
        LIBRARY DESTINATION .
)