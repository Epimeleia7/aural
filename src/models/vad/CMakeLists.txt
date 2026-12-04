add_library(aural_vad STATIC
    vad.cpp
    cli.cpp
)
add_library(aural::vad ALIAS aural_vad)

target_compile_features(aural_vad PUBLIC cxx_std_17)
target_link_libraries(aural_vad PUBLIC aural::common)
target_include_directories(aural_vad PUBLIC ${PROJECT_SOURCE_DIR}/include)
aural_enable_warnings(aural_vad)

if (AURAL_BUILD_TESTS)
    add_executable(aural_vad_tests ${PROJECT_SOURCE_DIR}/tests/vad_tests.cpp)
    target_link_libraries(aural_vad_tests PRIVATE aural::vad)
    aural_enable_warnings(aural_vad_tests)
    add_test(NAME vad_tests COMMAND aural_vad_tests)
endif()
