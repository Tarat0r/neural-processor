cmake_minimum_required(VERSION 3.20)

project(neural_processor VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(SYSTEMC_HOME "$ENV{SYSTEMC_HOME}" CACHE PATH "SystemC installation prefix")
set(NPU_PE_COUNT 7 CACHE STRING "Number of simulated processing elements")

set(_systemc_hints
    "${SYSTEMC_HOME}"
    "${SYSTEMC_HOME}/include"
    /usr/local/systemc
    /opt/systemc
)
set(_systemc_library_hints
    "${SYSTEMC_HOME}/lib"
    "${SYSTEMC_HOME}/lib-linux64"
    "${SYSTEMC_HOME}/lib-linux"
    "${SYSTEMC_HOME}/lib-macos64"
    /usr/local/lib
    /usr/lib
)

find_path(SYSTEMC_INCLUDE_DIR NAMES systemc systemc.h HINTS ${_systemc_hints})
find_library(SYSTEMC_LIBRARY NAMES systemc HINTS ${_systemc_library_hints})

if(NOT SYSTEMC_INCLUDE_DIR OR NOT SYSTEMC_LIBRARY)
    message(FATAL_ERROR
        "SystemC was not found. Set SYSTEMC_HOME to its installation prefix, for example:\n"
        "  cmake -S . -B build -DSYSTEMC_HOME=/opt/systemc-2.3.3")
endif()

find_package(Threads REQUIRED)

add_executable(neural_processor src/main.cpp)
target_include_directories(neural_processor SYSTEM PRIVATE ${SYSTEMC_INCLUDE_DIR})
target_compile_definitions(neural_processor PRIVATE NPU_PE_COUNT=${NPU_PE_COUNT})
target_compile_options(neural_processor PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(neural_processor PRIVATE ${SYSTEMC_LIBRARY} Threads::Threads ${CMAKE_DL_LIBS})

include(CTest)
if(BUILD_TESTING)
    add_test(NAME bundled_circle_inference COMMAND neural_processor)
    set_tests_properties(bundled_circle_inference PROPERTIES
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        PASS_REGULAR_EXPRESSION "Prediction: circle")
endif()
