# Shared concrete infrastructure, not a model abstraction.
#
# This library owns audio I/O, the native weight container, quantization, the
# thread pool, and the F32/Q8 kernels. Models keep their own graph, state,
# weight naming, and model-specific optimizations.

add_library(aural_common STATIC
    tensor.cpp
    quant.cpp
    cpu.cpp
    gemm_f32.cpp
    gemm_q8.cpp
    threads.cpp
    weights.cpp
    safetensors.cpp
    json.cpp
    wav.cpp
    resample.cpp
)
add_library(aural::common ALIAS aural_common)

target_compile_features(aural_common PUBLIC cxx_std_17)
target_include_directories(aural_common PUBLIC ${PROJECT_SOURCE_DIR}/include)
aural_enable_warnings(aural_common)

if (NOT MSVC)
    string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" AURAL_CPU)
    if (AURAL_CPU MATCHES "^(x86_64|amd64|i[3-6]86|x64)$")
        include(CheckCXXCompilerFlag)

        if (AURAL_ENABLE_AVX2)
            check_cxx_compiler_flag("-mavx2" AURAL_COMPILER_HAS_AVX2)
            check_cxx_compiler_flag("-mfma" AURAL_COMPILER_HAS_FMA)
            if (AURAL_COMPILER_HAS_AVX2 AND AURAL_COMPILER_HAS_FMA)
                target_compile_definitions(aural_common PUBLIC
                    AURAL_HAVE_AVX2=1)
            endif()
        endif()

        if (AURAL_ENABLE_AVXVNNI)
            check_cxx_compiler_flag("-mavxvnni" AURAL_COMPILER_HAS_AVXVNNI)
            if (AURAL_COMPILER_HAS_AVXVNNI)
                target_compile_definitions(aural_common PUBLIC
                    AURAL_HAVE_AVXVNNI=1)
            endif()
        endif()

        if (AURAL_ENABLE_AVX512)
            check_cxx_compiler_flag("-mavx512f" AURAL_COMPILER_HAS_AVX512F)
            check_cxx_compiler_flag("-mavx512bw" AURAL_COMPILER_HAS_AVX512BW)
            if (AURAL_COMPILER_HAS_AVX512F AND AURAL_COMPILER_HAS_AVX512BW)
                target_compile_definitions(aural_common PUBLIC
                    AURAL_HAVE_AVX512=1)
            endif()
        endif()
    endif()
endif()

if (AURAL_BUILD_TESTS)
    add_executable(aural_common_tests ${PROJECT_SOURCE_DIR}/tests/common_tests.cpp)
    target_link_libraries(aural_common_tests PRIVATE aural::common)
    aural_enable_warnings(aural_common_tests)
    add_test(NAME common_tests COMMAND aural_common_tests)
endif()
