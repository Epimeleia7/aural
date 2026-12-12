cmake_minimum_required(VERSION 3.16)

project(aural LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Keep all runnable binaries together under build/bin.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# Required by clang-tidy and IDE tooling.
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(AURAL_BUILD_TESTS "Build tests" ON)
option(AURAL_STRICT_WARNINGS "Enable strict compiler warnings" ON)
option(AURAL_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)
option(AURAL_ENABLE_AVX2 "Enable runtime-dispatched AVX2 kernels on x86" ON)
option(AURAL_ENABLE_AVXVNNI "Enable runtime-dispatched AVX-VNNI kernels on x86" ON)
option(AURAL_ENABLE_AVX512 "Enable runtime-dispatched AVX-512BW kernels on x86" ON)
option(AURAL_PORTABLE_BINARY "Link the C++ runtime statically where supported" ON)

# One place for warnings so every target is checked the same way.
function(aural_enable_warnings target)
    if (MSVC)
        target_compile_options(${target} PRIVATE /W4 /permissive- /utf-8)
        if (AURAL_WARNINGS_AS_ERRORS)
            target_compile_options(${target} PRIVATE /WX)
        endif()
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
        if (AURAL_STRICT_WARNINGS)
            target_compile_options(${target} PRIVATE
                -Wshadow
                -Wconversion
                -Wsign-conversion
                -Wcast-align
                -Wcast-qual
                -Wdouble-promotion
                -Wformat=2
                -Wnull-dereference
                -Wold-style-cast
                -Woverloaded-virtual
                -Wundef
                -Wunused
                -Wwrite-strings
                -Wmissing-declarations
                -Wredundant-decls
                -Wnon-virtual-dtor
                -Wimplicit-fallthrough
            )
            if (CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
                target_compile_options(${target} PRIVATE
                    -Wduplicated-cond
                    -Wduplicated-branches
                    -Wlogical-op
                )
            endif()
        endif()
        if (AURAL_WARNINGS_AS_ERRORS)
            target_compile_options(${target} PRIVATE -Werror)
        endif()
    endif()
endfunction()

enable_testing()

# Shared concrete infrastructure: audio I/O, weights, quantization, kernels.
add_subdirectory(src/common)

# Model directories are added here explicitly as they arrive.
add_subdirectory(src/models/whisper)
add_subdirectory(src/models/silero_vad)
add_subdirectory(src/models/mms_tts)
#
# The dispatcher only knows model prefixes. It is not a model abstraction.

add_executable(aural src/main.cpp)
target_link_libraries(aural PRIVATE aural::common aural::whisper aural::silero_vad
                                         aural::mms_tts)
aural_enable_warnings(aural)
set_target_properties(aural PROPERTIES OUTPUT_NAME "aural")

if (AURAL_PORTABLE_BINARY)
    if (MINGW)
        target_link_options(aural PRIVATE -static)
    elseif (UNIX AND NOT APPLE AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        target_link_options(aural PRIVATE -static-libstdc++ -static-libgcc)
    endif()
endif()

install(TARGETS aural RUNTIME DESTINATION bin)
