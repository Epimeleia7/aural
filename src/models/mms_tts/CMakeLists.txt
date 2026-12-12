add_library(aural_mms_tts STATIC
    mms_tts.cpp
    cli.cpp
)
add_library(aural::mms_tts ALIAS aural_mms_tts)

target_compile_features(aural_mms_tts PUBLIC cxx_std_17)
target_link_libraries(aural_mms_tts PUBLIC aural::common)
target_include_directories(aural_mms_tts PUBLIC ${PROJECT_SOURCE_DIR}/include)
aural_enable_warnings(aural_mms_tts)

# The VITS implementation indexes tensors with validated signed dimensions in
# the same expressions as std::vector indices. Keep -Wconversion enabled but
# silence the mechanical size_t/int sign-conversion noise for this model.
if (NOT MSVC)
    target_compile_options(aural_mms_tts PRIVATE -Wno-sign-conversion)
endif()

if (AURAL_BUILD_TESTS)
    add_executable(aural_mms_tts_tests ${PROJECT_SOURCE_DIR}/tests/mms_tts_tests.cpp)
    target_link_libraries(aural_mms_tts_tests PRIVATE aural::mms_tts)
    aural_enable_warnings(aural_mms_tts_tests)
    if (NOT MSVC)
        target_compile_options(aural_mms_tts_tests PRIVATE -Wno-sign-conversion)
    endif()
    add_test(NAME mms_tts_tests COMMAND aural_mms_tts_tests)
endif()
