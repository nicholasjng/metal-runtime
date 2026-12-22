cmake_minimum_required(VERSION 3.24)
project(metal_runtime LANGUAGES CXX)

if(NOT APPLE)
    message(FATAL_ERROR "metal-runtime requires Apple's Metal framework")
endif()

# Only the clangd build should update the source tree.
option(METAL_RUNTIME_SYNC_COMPILE_COMMANDS "Copy compile_commands.json to the source root" OFF)
if(PROJECT_IS_TOP_LEVEL AND METAL_RUNTIME_SYNC_COMPILE_COMMANDS)
    set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
    add_custom_target(sync_compile_commands ALL
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${CMAKE_BINARY_DIR}/compile_commands.json"
            "${CMAKE_CURRENT_SOURCE_DIR}/compile_commands.json"
        BYPRODUCTS "${CMAKE_CURRENT_SOURCE_DIR}/compile_commands.json"
        VERBATIM)
endif()

include(FetchContent)
FetchContent_Declare(metalcpp
    URL https://developer.apple.com/metal/cpp/files/metal-cpp_26.4.zip
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_MakeAvailable(metalcpp)
find_path(METAL_CPP_INCLUDE Metal/Metal.hpp
    PATHS "${metalcpp_SOURCE_DIR}" "${metalcpp_SOURCE_DIR}/metal-cpp"
    NO_DEFAULT_PATH NO_CACHE REQUIRED)

# C and Python clients share the device, command queue and pipeline cache.
add_library(metal_runtime SHARED
    src/buffer.cpp
    src/c_api.cpp
    src/dispatch.cpp
    src/dtype.cpp
    src/library.cpp
    src/metal.cpp
    src/runtime.cpp)
target_compile_features(metal_runtime PUBLIC cxx_std_20)
target_compile_definitions(metal_runtime PUBLIC METALCPP_SYMBOL_VISIBILITY_HIDDEN)
target_include_directories(metal_runtime PUBLIC src "${METAL_CPP_INCLUDE}")
target_link_libraries(metal_runtime PRIVATE "-framework Foundation" "-framework Metal")
set_target_properties(metal_runtime PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
    INSTALL_NAME_DIR "@rpath")

install(TARGETS metal_runtime LIBRARY DESTINATION metal_runtime)
install(FILES src/c_api.h src/metal_interop.h DESTINATION metal_runtime/include)
install(FILES cmake/metal-runtime.pc DESTINATION metal_runtime/pkgconfig)
install(FILES cmake/MetalRuntimeConfig.cmake DESTINATION metal_runtime/cmake)

# Wheels require the extension. Standalone CMake builds can omit Python.
find_package(Python 3.11 QUIET COMPONENTS Interpreter Development.Module)
if(Python_FOUND)
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
        OUTPUT_VARIABLE nanobind_ROOT
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET)
    find_package(nanobind CONFIG QUIET)
endif()
if(NOT Python_FOUND OR NOT nanobind_FOUND)
    if(SKBUILD)
        message(FATAL_ERROR "Building the Python package requires Python 3.11+ and nanobind")
    endif()
    message(STATUS "Building metal_runtime without the Python extension")
    return()
endif()

nanobind_add_module(_core NB_STATIC FREE_THREADED src/bindings.cpp)
target_link_libraries(_core PRIVATE metal_runtime)
set_target_properties(_core PROPERTIES INSTALL_RPATH "@loader_path")
install(TARGETS _core LIBRARY DESTINATION metal_runtime)

# Ship the reviewed stub. Only the maintenance targets import _core and run Ruff.
set(stub "${CMAKE_CURRENT_BINARY_DIR}/_core.pyi")
set(checked_stub "${CMAKE_CURRENT_SOURCE_DIR}/src/metal_runtime/_core.pyi")
install(FILES "${checked_stub}" DESTINATION metal_runtime)

nanobind_add_stub(_core_stub
    MODULE _core
    OUTPUT "${stub}"
    PYTHON_PATH $<TARGET_FILE_DIR:_core>
    DEPENDS _core)
set_property(TARGET _core_stub PROPERTY EXCLUDE_FROM_ALL TRUE)

set(ruff "${Python_EXECUTABLE}" -m ruff)
set(config "${CMAKE_CURRENT_SOURCE_DIR}/pyproject.toml")
add_custom_command(TARGET _core_stub POST_BUILD
    COMMAND ${ruff} check --config "${config}" --fix-only "${stub}"
    COMMAND ${ruff} format --config "${config}" --quiet "${stub}"
    COMMAND ${ruff} check --config "${config}" "${stub}"
    VERBATIM)
add_custom_target(update_metal_runtime_core_stub
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${stub}" "${checked_stub}"
    DEPENDS _core_stub VERBATIM)
add_custom_target(check_metal_runtime_core_stub
    COMMAND ${CMAKE_COMMAND} -E compare_files "${stub}" "${checked_stub}"
    DEPENDS _core_stub VERBATIM)
