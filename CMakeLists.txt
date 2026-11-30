cmake_minimum_required(VERSION 3.16)
project(CustomDL VERSION 1.0 LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(-Wall -Wextra -Wpedantic)
endif()

add_library(customdl_engine
    src/Matrix.cpp src/Dense.cpp src/Activation.cpp src/Loss.cpp
    src/Optimizer.cpp src/Dataset.cpp src/Model.cpp)
target_include_directories(customdl_engine PUBLIC include)

foreach(executable IN ITEMS CustomDL xor_example)
    add_executable(${executable} src/main.cpp examples/xor.cpp)
    target_include_directories(${executable} PRIVATE examples)
    target_link_libraries(${executable} PRIVATE customdl_engine)
endforeach()

enable_testing()
add_executable(customdl_tests tests/test.cpp)
target_link_libraries(customdl_tests PRIVATE customdl_engine)
add_test(NAME unit COMMAND customdl_tests)
add_test(NAME xor_convergence COMMAND xor_example)
