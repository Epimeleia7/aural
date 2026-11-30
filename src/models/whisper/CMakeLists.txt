add_library(aural_whisper STATIC
    whisper.cpp
    mel.cpp
    tokenizer.cpp
    json.cpp
    convert.cpp
    cli.cpp
)
add_library(aural::whisper ALIAS aural_whisper)

target_compile_features(aural_whisper PUBLIC cxx_std_17)
target_link_libraries(aural_whisper PUBLIC aural::common)
target_include_directories(aural_whisper PUBLIC ${PROJECT_SOURCE_DIR}/include)
aural_enable_warnings(aural_whisper)

if (AURAL_BUILD_TESTS)
    add_executable(aural_whisper_tests ${PROJECT_SOURCE_DIR}/tests/whisper_tests.cpp)
    target_link_libraries(aural_whisper_tests PRIVATE aural::whisper)
    aural_enable_warnings(aural_whisper_tests)
    add_test(NAME whisper_tests COMMAND aural_whisper_tests)
endif()
