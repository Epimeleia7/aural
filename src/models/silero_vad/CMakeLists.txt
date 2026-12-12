add_library(aural_silero_vad STATIC
    silero_vad.cpp
    cli.cpp
)
add_library(aural::silero_vad ALIAS aural_silero_vad)

target_compile_features(aural_silero_vad PUBLIC cxx_std_17)
target_link_libraries(aural_silero_vad PUBLIC aural::common)
target_include_directories(aural_silero_vad PUBLIC ${PROJECT_SOURCE_DIR}/include)
aural_enable_warnings(aural_silero_vad)

if (AURAL_BUILD_TESTS)
    add_executable(aural_silero_vad_tests ${PROJECT_SOURCE_DIR}/tests/silero_vad_tests.cpp)
    target_link_libraries(aural_silero_vad_tests PRIVATE aural::silero_vad)
    aural_enable_warnings(aural_silero_vad_tests)
    add_test(NAME silero_vad_tests COMMAND aural_silero_vad_tests)
endif()
