cmake_minimum_required(VERSION 3.24)
project(irodori-ane VERSION 0.3.1 LANGUAGES CXX OBJCXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_OBJCXX_STANDARD 17)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
endif()

add_library(irodori STATIC
    src/ane.mm src/gguf.cpp src/codec.cpp src/dit.cpp src/linear.cpp src/speaker.cpp
    src/duration.cpp src/unicode.cpp src/text-normalizer.cpp src/tokenizer.cpp
    src/text-encoder.cpp src/sampler.cpp src/options.cpp src/synthesizer.cpp
    src/json.cpp src/stages.cpp src/wav.cpp src/resample.cpp src/loudness.cpp
    src/encoder.cpp src/voice-file.cpp src/parallel.cpp src/kernels/dispatch.cpp
    src/kernels/plain.cpp src/kernels/accelerate.cpp)
target_include_directories(irodori PUBLIC src)
set_source_files_properties(src/kernels/accelerate.cpp PROPERTIES COMPILE_OPTIONS "-march=armv8.2-a+fp16")
target_compile_options(irodori PRIVATE -Wall -Wextra "$<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>")
target_link_libraries(irodori PUBLIC "-framework Accelerate" "-framework Foundation" "-framework CoreML")

if(CMAKE_SYSTEM_NAME STREQUAL "iOS")
    add_executable(IrodoriBench MACOSX_BUNDLE ios/main.mm)
    target_compile_options(IrodoriBench PRIVATE -fobjc-arc)
    option(IRODORI_REFERENCE "Compare the current engine to the first ANE release on iOS" OFF)
    if(IRODORI_REFERENCE)
        set(reference_commit "98eb3e78f8f5bf7d132206f6b2deb1e63862f11d")
        set(base "${CMAKE_CURRENT_BINARY_DIR}/reference-${reference_commit}")
        file(MAKE_DIRECTORY "${base}")
        execute_process(COMMAND git archive ${reference_commit} src
                        COMMAND tar -xf - -C "${base}"
                        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
                        COMMAND_ERROR_IS_FATAL ANY)
        get_target_property(sources irodori SOURCES)
        list(TRANSFORM sources PREPEND "${base}/")
        add_library(reference STATIC ${sources})
        target_include_directories(reference PRIVATE "${base}/src")
        target_compile_definitions(reference PRIVATE irodori=reference)
        set_source_files_properties("${base}/src/kernels/accelerate.cpp" PROPERTIES COMPILE_OPTIONS "-march=armv8.2-a+fp16")
        target_compile_options(reference PRIVATE "$<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>")
        target_link_libraries(IrodoriBench PRIVATE reference)
        target_include_directories(IrodoriBench PRIVATE "${base}")
        target_compile_definitions(IrodoriBench PRIVATE IRODORI_REFERENCE="${reference_commit}")
    endif()
    target_link_libraries(IrodoriBench PRIVATE irodori "-framework UIKit")
    set_target_properties(IrodoriBench PROPERTIES MACOSX_BUNDLE_INFO_PLIST "${CMAKE_CURRENT_SOURCE_DIR}/ios/Info.plist"
        XCODE_ATTRIBUTE_PRODUCT_BUNDLE_IDENTIFIER org.irodori.ane.bench
        XCODE_ATTRIBUTE_TARGETED_DEVICE_FAMILY 1)
else()
    add_executable(irodori-ane tools/main.cpp tools/serve.cpp tools/models.cpp tools/process.cpp tools/sha256.cpp tools/setup.cpp tools/voice.cpp)
    target_link_libraries(irodori-ane PRIVATE irodori)
    target_compile_definitions(irodori-ane PRIVATE IRODORI_VERSION="${PROJECT_VERSION}")
    install(TARGETS irodori-ane RUNTIME DESTINATION bin)
    install(FILES LICENSE NOTICE DESTINATION share/irodori-ane)
    install(DIRECTORY licenses DESTINATION share/irodori-ane)
    enable_testing()
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME cli COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/cli.py" --binary $<TARGET_FILE:irodori-ane>)
        add_test(NAME setup COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/setup.py" $<TARGET_FILE:irodori-ane>)
    endif()
    add_executable(kernels-check tests/kernels-check.cpp)
    target_link_libraries(kernels-check PRIVATE irodori)
    add_test(NAME kernels COMMAND kernels-check)
    add_executable(ane-check tests/ane-check.cpp)
    target_link_libraries(ane-check PRIVATE irodori)
endif()
