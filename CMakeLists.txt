cmake_minimum_required(VERSION 3.4...3.18)
project(hplinalg)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(core STATIC 
	src/ndarray.cpp
	src/ops.cpp
)

set_target_properties(core PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_subdirectory(pybind11)
pybind11_add_module(hplinalg src/binder.cpp)
target_link_libraries(hplinalg PRIVATE core)
target_compile_options(core PRIVATE -O3 -mavx2)
