cmake_minimum_required(VERSION 3.24)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

project(bccompress LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(mango REQUIRED)

add_executable(bccompress
    src/main.cpp
    src/texture_encoder.hpp
    src/texture_encoder.cpp
    src/quality.hpp
    src/quality.cpp
    src/bc1_compute.hpp
    src/bc1_compute.cpp
    src/bc4_compute.hpp
    src/bc4_compute.cpp
    src/bc6h_compute.hpp
    src/bc6h_compute.cpp
    src/bc6h_shader.inc
    src/bc7_compute.hpp
    src/bc7_compute.cpp
    src/bc7_shader.inc
    src/etc1_compute.hpp
    src/etc1_compute.cpp
    src/etc1_shader.inc
    src/eac_compute.hpp
    src/eac_compute.cpp
    src/eac_shader.inc
    src/etc2_compute.hpp
    src/etc2_compute.cpp
    src/etc2_rgb_shader.inc
    src/etc2_a1_compute.hpp
    src/etc2_a1_compute.cpp
    src/etc2_a1_shader.inc
    src/etc2_rgba_compute.hpp
    src/etc2_rgba_compute.cpp
    src/etc2_rgba_shader.inc
    src/eac_rg_compute.hpp
    src/eac_rg_compute.cpp
    src/eac_rg_shader.inc
    src/astc_niepp_compute.hpp
    src/astc_niepp_compute.cpp
    src/astc_niepp_shader.inc
    src/astc_niepp2_compute.hpp
    src/astc_niepp2_compute.cpp
    src/astc_niepp2_shader.inc
    src/astc_hdr_compute.hpp
    src/astc_hdr_compute.cpp
    src/astc_hdr_shader.inc
    src/astc_arm_compute.hpp
    src/astc_arm_compute.cpp
    src/astc_arm_shader.inc
    src/astc_arm_tables.inc
)

target_include_directories(bccompress PRIVATE ${CMAKE_SOURCE_DIR}/src)

target_link_libraries(bccompress PRIVATE
    mango::image
    mango::window
    mango::vulkan
)

if (MSVC)
    target_compile_options(bccompress PRIVATE /W4 /Zc:__cplusplus /utf-8)
endif()

message(STATUS "bccompress: TextureEncoder sandbox (BC + ETC1/ETC2/EAC + ASTC compute)")
