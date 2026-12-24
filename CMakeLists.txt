cmake_minimum_required(VERSION 3.16)
project(ChessEngine)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Compiler flags
if(MSVC)
    add_compile_options(/O2 /W3)
else()
    add_compile_options(-O3 -Wall -Wextra)
    # Use every instruction set this CPU has (AVX2/AVX-512 speed up the NNUE).
    # Turn off with -DNATIVE=OFF to build a binary for other machines.
    option(NATIVE "Optimise for the build machine's CPU" ON)
    if(NATIVE)
        add_compile_options(-march=native)
    endif()
endif()

add_executable(chess_engine
    src/main.cpp
    src/board.cpp
    src/movegen.cpp
    src/perft.cpp
    src/eval.cpp
    src/search.cpp
    src/uci.cpp
    src/tt.cpp
    src/zobrist.cpp
    src/book.cpp
    src/nnue.cpp
)

# Build a network into the binary, so that it runs without an nn.bin next to it:
#   cmake -S . -B build -DEMBED_NET=nn.bin
set(EMBED_NET "" CACHE FILEPATH "Network file to build into the binary")
if(EMBED_NET)
    get_filename_component(EMBED_NET_PATH "${EMBED_NET}" ABSOLUTE BASE_DIR "${CMAKE_SOURCE_DIR}")
    if(NOT EXISTS "${EMBED_NET_PATH}")
        message(FATAL_ERROR "EMBED_NET: ${EMBED_NET_PATH} does not exist")
    endif()
    set_source_files_properties(src/nnue.cpp PROPERTIES
        COMPILE_DEFINITIONS "EMBED_NET=\"${EMBED_NET_PATH}\""
        OBJECT_DEPENDS "${EMBED_NET_PATH}")
endif()

target_include_directories(chess_engine PRIVATE src)

# Search constants as UCI options, for scripts/spsa.py
option(TUNE "Make the search constants adjustable" OFF)
if(TUNE)
    target_compile_definitions(chess_engine PRIVATE TUNE)
endif()

find_package(Threads REQUIRED)
target_link_libraries(chess_engine PRIVATE Threads::Threads)
