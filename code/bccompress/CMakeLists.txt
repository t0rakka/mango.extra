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
    src/bc1_compute.hpp
    src/bc1_compute.cpp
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

message(STATUS "bccompress: TextureEncoder sandbox (CPU BC now, compute BC1 planned)")
