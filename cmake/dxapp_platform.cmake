# =============================================================================
# Cross builds (SP6 U-38)
# =============================================================================
# dxapp_detect_cross_compile()
#   CROSS_COMPILE = TRUE when the target processor differs from the host's.
#   NOT CMAKE_CROSSCOMPILING: both cmake/toolchain.*.cmake set
#   CMAKE_SYSTEM_NAME, which makes CMake report CMAKE_CROSSCOMPILING=TRUE on
#   every build.sh build, the native one included.
#
# dxapp_python_graph_decision(<build_var> <why_var>)
#   Whether to build the dx_graph Python module, and why not. A cross build
#   never builds it: the module would be built against the host's
#   interpreter (an x86_64 module in an aarch64 install). Build it on the
#   target with ./build.sh --all there.
include_guard(GLOBAL)

macro(dxapp_detect_cross_compile)
    if(NOT "${CMAKE_HOST_SYSTEM_PROCESSOR}" STREQUAL "${CMAKE_SYSTEM_PROCESSOR}")
        set(CROSS_COMPILE TRUE)
    else()
        set(CROSS_COMPILE FALSE)
    endif()
endmacro()

function(dxapp_python_graph_decision build_var why_var)
    set(build OFF)
    set(why "")
    if(NOT DXAPP_BUILD_PYTHON_GRAPH)
        set(why "DXAPP_BUILD_PYTHON_GRAPH is OFF")
    elseif(MSVC)
        set(why "no Windows build of dx_graph (MSVC)")
    elseif(CROSS_COMPILE)
        set(why "cross build (host ${CMAKE_HOST_SYSTEM_PROCESSOR}, target ${CMAKE_SYSTEM_PROCESSOR}): the module would be built against the host's Python - build it on the target with ./build.sh --all there")
    else()
        set(build ON)
    endif()
    set(${build_var} ${build} PARENT_SCOPE)
    set(${why_var} "${why}" PARENT_SCOPE)
endfunction()
