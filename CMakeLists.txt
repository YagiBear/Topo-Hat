cmake_minimum_required(VERSION 3.20)
project(itm_pybind LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(pybind11 CONFIG REQUIRED)
find_package(Threads REQUIRED)

file(GLOB ITM_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/itm/src/*.cpp")
add_library(itm_ntia STATIC ${ITM_SOURCES})
set_target_properties(itm_ntia PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(itm_ntia PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/third_party/itm/include")

pybind11_add_module(_native MODULE src/cpp/bindings.cpp src/cpp/core.cpp src/cpp/p1812.cpp)
target_link_libraries(_native PRIVATE itm_ntia Threads::Threads)

if(MSVC)
  target_compile_options(_native PRIVATE /O2)
else()
  target_compile_options(_native PRIVATE -O3 -ffp-contract=off)
  target_compile_options(itm_ntia PRIVATE -ffp-contract=off)
endif()

install(TARGETS _native LIBRARY DESTINATION itm_pybind)
