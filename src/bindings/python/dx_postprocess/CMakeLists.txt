cmake_minimum_required(VERSION 3.16)
project(dx_postprocess_module)

set(CMAKE_CXX_STANDARD 14)
if(MSVC)
    # MSVC stays C++17, as in the main build (see CMakeLists.txt there).
    set(CMAKE_CXX_STANDARD 17)
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Python COMPONENTS Interpreter Development REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc calib3d)
if(MSVC)
    # Resolve DXRT install location from environment (set by build_env.bat)
    set(DXRT_INSTALLED_DIR "$ENV{DXRT_INSTALLED_DIR}")
    if(NOT DXRT_INSTALLED_DIR)
        message(FATAL_ERROR "DXRT_INSTALLED_DIR is not set. Run build_env.bat before building dx_postprocess.")
    endif()
    message(STATUS "DXRT_INSTALLED_DIR: ${DXRT_INSTALLED_DIR}")

    # Locate DXRT headers and library
    find_library(DXRT_LIB dxrt HINTS ${DXRT_INSTALLED_DIR}/lib ${DXRT_INSTALLED_DIR}/lib/x64 REQUIRED)
else()
    find_library(DXRT_LIB dxrt REQUIRED)
endif()

# Set PROJECT_ROOT
if(NOT DEFINED ENV{PROJECT_ROOT})
    get_filename_component(PROJECT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)
    message(STATUS "Auto-detected PROJECT_ROOT: ${PROJECT_ROOT}")
else()
    set(PROJECT_ROOT $ENV{PROJECT_ROOT})
    message(STATUS "Using PROJECT_ROOT from environment: ${PROJECT_ROOT}")
endif()
if(MSVC)
    string(REPLACE "\\" "/" PROJECT_ROOT ${PROJECT_ROOT})
    string(REPLACE "\\" "/" DXRT_INSTALLED_DIR ${DXRT_INSTALLED_DIR})
    set(INCLUDE_DIRS ${DXRT_INSTALLED_DIR}/include)
endif()
# After the MSVC separator normalisation above, so the path is always '/'-separated.
include("${PROJECT_ROOT}/cmake/dxapp_cxx14.cmake")

# Find pybind11 (pip-installed)
find_package(pybind11 CONFIG REQUIRED)

set(INCLUDE_DIRS
    ${INCLUDE_DIRS}
    ${CMAKE_CURRENT_SOURCE_DIR}
    "${PROJECT_ROOT}/src/postprocess/attribute"
    "${PROJECT_ROOT}/src/postprocess/classification"
    "${PROJECT_ROOT}/src/postprocess/damoyolo"
    "${PROJECT_ROOT}/src/postprocess/deeplabv3"
    "${PROJECT_ROOT}/src/postprocess/depth"
    "${PROJECT_ROOT}/src/postprocess/dncnn"
    "${PROJECT_ROOT}/src/postprocess/efficientdet"
    "${PROJECT_ROOT}/src/postprocess/yolact"
    "${PROJECT_ROOT}/src/postprocess/embedding"
    "${PROJECT_ROOT}/src/postprocess/espcn"
    "${PROJECT_ROOT}/src/postprocess/hand_landmark"
    "${PROJECT_ROOT}/src/postprocess/mediapipe_hand"
    "${PROJECT_ROOT}/src/postprocess/vitpose"
    "${PROJECT_ROOT}/src/postprocess/dope"
    "${PROJECT_ROOT}/src/postprocess/face3d"
    "${PROJECT_ROOT}/src/postprocess/nanodet"
    "${PROJECT_ROOT}/src/postprocess/obb"
    "${PROJECT_ROOT}/src/postprocess/realesrgan"
    "${PROJECT_ROOT}/src/postprocess/scrfd"
    "${PROJECT_ROOT}/src/postprocess/scrfd_ppu"
    "${PROJECT_ROOT}/src/postprocess/semantic_seg"
    "${PROJECT_ROOT}/src/postprocess/superpoint"
    "${PROJECT_ROOT}/src/postprocess/ssd"
    "${PROJECT_ROOT}/src/postprocess/yolov4"
    "${PROJECT_ROOT}/src/postprocess/yolov5"
    "${PROJECT_ROOT}/src/postprocess/yolov5_ppu"
    "${PROJECT_ROOT}/src/postprocess/yolov5face"
    "${PROJECT_ROOT}/src/postprocess/yolov5pose"
    "${PROJECT_ROOT}/src/postprocess/yolov5pose_ppu"
    "${PROJECT_ROOT}/src/postprocess/yolov7"
    "${PROJECT_ROOT}/src/postprocess/yolov7_ppu"
    "${PROJECT_ROOT}/src/postprocess/yolov8"
    "${PROJECT_ROOT}/src/postprocess/yolov8_ppu"
    "${PROJECT_ROOT}/src/postprocess/yolov8pose"
    "${PROJECT_ROOT}/src/postprocess/yolov8seg"
    "${PROJECT_ROOT}/src/postprocess/yolov9"
    "${PROJECT_ROOT}/src/postprocess/yolov10"
    "${PROJECT_ROOT}/src/postprocess/yolov11"
    "${PROJECT_ROOT}/src/postprocess/yolov12"
    "${PROJECT_ROOT}/src/postprocess/yolov26"
    "${PROJECT_ROOT}/src/postprocess/yolov5seg"
    "${PROJECT_ROOT}/src/postprocess/yolox"
    "${PROJECT_ROOT}/src/postprocess/yolox_ppu"
    "${PROJECT_ROOT}/src/postprocess/yolov3tiny_ppu"
    "${PROJECT_ROOT}/src/postprocess/yolopv2"
    "${PROJECT_ROOT}/src/postprocess/zero_dce"
    "${PROJECT_ROOT}/src/postprocess/retinaface"
    "${PROJECT_ROOT}/src/postprocess/sfa3d"
    "${PROJECT_ROOT}/src/postprocess/ulfgfd"
    "${PROJECT_ROOT}/src/postprocess/centerpose"
    "${PROJECT_ROOT}/src/postprocess/anomaly"
    "${PROJECT_ROOT}/src/postprocess/rtdetr"
    "${PROJECT_ROOT}/src/postprocess/preopt_topk"
    "${PROJECT_ROOT}/src/postprocess/picodet"
    "${PROJECT_ROOT}/src/postprocess/ppmatting"
    "${PROJECT_ROOT}/src/postprocess/clip_text"
    "${PROJECT_ROOT}/src/utility"
    "${PROJECT_ROOT}/extern"
)

file(GLOB POSTPROCESS_SOURCES "${PROJECT_ROOT}/src/postprocess/*/*.cpp")
set(SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/postprocess_pybinding.cpp"
    ${POSTPROCESS_SOURCES}
    "${PROJECT_ROOT}/src/utility/common_util.cpp"
)

pybind11_add_module(dx_postprocess ${SOURCES})
target_include_directories(dx_postprocess PRIVATE ${INCLUDE_DIRS}
    ${OpenCV_INCLUDE_DIRS} "${PROJECT_ROOT}/src/cpp_example")
target_link_libraries(dx_postprocess PRIVATE ${DXRT_LIB} ${OpenCV_LIBS})
# C++14 conformance, as in the main build (U-39).
dxapp_cxx14_conformance_flags(DX_POSTPROCESS_CXX14_FLAGS)
target_compile_options(dx_postprocess PRIVATE ${DX_POSTPROCESS_CXX14_FLAGS})

if(MSVC)
    # This is a separate CMake project (built via pip), so it does NOT inherit the
    # main app build's MSVC settings. Mirror them here so the shared postprocess
    # sources compile identically:
    #   NOMINMAX                - <Windows.h> min/max macros break std::min/std::max
    #   _CRT_SECURE_NO_WARNINGS - silence fopen/etc. deprecation warnings
    #   DXRT_LEGACY_HEADER_OK   - acknowledge <dxrt/dxrt_api.h> maintenance-mode notice
    target_compile_definitions(dx_postprocess PRIVATE
        NOMINMAX
        _CRT_SECURE_NO_WARNINGS
        DXRT_LEGACY_HEADER_OK
    )
    # Read UTF-8 sources as UTF-8 (avoid CP949 mis-decoding / garbled diagnostics)
    target_compile_options(dx_postprocess PRIVATE /utf-8)
endif()

# Use the correct extension per platform so Python can import the module
if(MSVC)
    # Windows Python extension modules use .pyd
    set_target_properties(dx_postprocess PROPERTIES PREFIX "" SUFFIX ".pyd")
else()
    set_target_properties(dx_postprocess PROPERTIES PREFIX "" SUFFIX ".so")
endif()

install(TARGETS dx_postprocess DESTINATION .)

if(DEFINED ENV{DEBUG})
    if(MSVC)
        target_compile_options(dx_postprocess PRIVATE /Od /Zi /W3)
    else()
        target_compile_options(dx_postprocess PRIVATE -g -O0 -Wall)
    endif()
    target_compile_definitions(dx_postprocess PRIVATE DX_DEBUG)
    message(STATUS "Building dx_postprocess in DEBUG mode")
else()
    if(MSVC)
        target_compile_options(dx_postprocess PRIVATE /O2 /W3)
    else()
        target_compile_options(dx_postprocess PRIVATE -O3 -march=native -Wall)
    endif()
    target_compile_definitions(dx_postprocess PRIVATE NDEBUG)
endif()

if(MSVC)
    # Silence <experimental/filesystem> deprecation warning until code is migrated
    target_compile_definitions(dx_postprocess PRIVATE _SILENCE_EXPERIMENTAL_FILESYSTEM_DEPRECATION_WARNING)
endif()