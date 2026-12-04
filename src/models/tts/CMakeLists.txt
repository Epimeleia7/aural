add_library(aural_tts STATIC
    tts.cpp
    cli.cpp
)
add_library(aural::tts ALIAS aural_tts)

target_compile_features(aural_tts PUBLIC cxx_std_17)
target_link_libraries(aural_tts PUBLIC aural::common)
target_include_directories(aural_tts PUBLIC ${PROJECT_SOURCE_DIR}/include)
aural_enable_warnings(aural_tts)

# The VITS implementation indexes tensors with validated signed dimensions in
# the same expressions as std::vector indices. Keep -Wconversion enabled but
# silence the mechanical size_t/int sign-conversion noise for this model.
if (NOT MSVC)
    target_compile_options(aural_tts PRIVATE -Wno-sign-conversion)
endif()

if (AURAL_BUILD_TESTS)
    add_executable(aural_tts_tests ${PROJECT_SOURCE_DIR}/tests/tts_tests.cpp)
    target_link_libraries(aural_tts_tests PRIVATE aural::tts)
    aural_enable_warnings(aural_tts_tests)
    if (NOT MSVC)
        target_compile_options(aural_tts_tests PRIVATE -Wno-sign-conversion)
    endif()
    add_test(NAME tts_tests COMMAND aural_tts_tests)
endif()
