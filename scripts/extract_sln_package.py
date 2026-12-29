#!/usr/bin/env python3
"""Extract Visual Studio solution package draft for a DX-APP model."""

import argparse
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


ROOT = Path(__file__).resolve().parents[1]
CPP_EXAMPLE_DIR = ROOT / "src" / "cpp_example"
VS_GENERATOR = "Visual Studio 17 2022"
VS_ARCH = "x64"


def to_cmake_path(path):
    """Render a path for CMake files with forward slashes."""
    return str(path).replace("\\", "/")


def existing_path_or_empty(path):
    """Return a CMake-friendly path string only when the path exists."""
    if path and Path(path).exists():
        return to_cmake_path(Path(path).resolve())
    return ""


def detect_dependency_defaults():
    """Detect dependency defaults from the current repository and environment."""
    dxrt_dir = existing_path_or_empty(os.environ.get("DEEPX_SDK_DIR"))
    opencv_dir = existing_path_or_empty(
        ROOT / "vcpkg_installed" / "x64-windows" / "share" / "opencv"
    )
    vcpkg_installed_dir = existing_path_or_empty(ROOT / "vcpkg_installed")
    return {
        "DEEPX_SDK_DIR": dxrt_dir,
        "DXRT_INSTALLED_DIR": dxrt_dir,
        "OpenCV_DIR": opencv_dir,
        "VCPKG_INSTALLED_DIR": vcpkg_installed_dir,
    }


@dataclass(frozen=True)
class ModelRef:
    """Reference to a model in the cpp_example directory."""

    category: str
    model: str
    path: Path
    # Set when the caller named one <family>/<variant> folder. Optional, not
    # `str | None`: Python 3.8/3.9 evaluate a dataclass field's annotation when
    # the class is made, and the floor is 3.8.
    only_variant: Optional[str] = None


def resolve_model(raw, cpp_example_dir=CPP_EXAMPLE_DIR):
    """
    Resolve a model reference from user input.

    Args:
        raw: Either 'category/model' or 'model' basename
        cpp_example_dir: Root directory containing model categories

    Returns:
        ModelRef with resolved category, model name, and path

    Exits:
        - Non-zero if model not found (zero matches)
        - Non-zero if basename is ambiguous (multiple matches)
        - Non-zero if resolved path is outside cpp_example_dir (path traversal)
    """
    if "/" in raw:
        # Full category/model path
        parts = raw.split("/", 1)
        category, model = parts[0], parts[1]
        path = cpp_example_dir / category / model

        # Validate that resolved path stays within cpp_example_dir
        try:
            resolved_path = path.resolve()
            resolved_base = cpp_example_dir.resolve()
            resolved_path.relative_to(resolved_base)
        except (ValueError, RuntimeError):
            print(f"[DXAPP] [ERROR] Invalid model path: {raw}", file=sys.stderr)
            sys.exit(1)

        if not path.is_dir():
            print(f"[DXAPP] [ERROR] Model not found: {raw}", file=sys.stderr)
            sys.exit(1)

        # task/family/variant — the example lives in the variant folder.
        if (path / "config.json").is_file():
            if not (path / f"{path.name}_sync.cpp").is_file():
                print(f"[DXAPP] [ERROR] Model not found: {raw}", file=sys.stderr)
                sys.exit(1)
            return ModelRef(
                category=category,
                model=path.name,
                path=path,
                only_variant=path.name,
            )

        return ModelRef(category=category, model=model, path=path)
    else:
        # Basename search
        model = raw
        candidates = []

        # Search all categories for matching model
        for category_dir in sorted(cpp_example_dir.iterdir()):
            if not category_dir.is_dir():
                continue

            model_path = category_dir / model
            if model_path.is_dir():
                candidates.append(
                    ModelRef(category=category_dir.name, model=model, path=model_path)
                )
            for family_dir in category_dir.iterdir():
                if not family_dir.is_dir():
                    continue
                variant_path = family_dir / model
                if variant_path.is_dir() and (variant_path / "config.json").is_file():
                    candidates.append(
                        ModelRef(
                            category=category_dir.name,
                            model=model,
                            path=variant_path,
                        )
                    )

        if len(candidates) == 0:
            print(f"[DXAPP] [ERROR] Model not found: {raw}", file=sys.stderr)
            sys.exit(1)
        elif len(candidates) > 1:
            print(
                f"[DXAPP] [ERROR] Ambiguous model name: {raw}", file=sys.stderr
            )
            print(
                "Candidates:", file=sys.stderr
            )
            for ref in candidates:
                print(f"  {ref.category}/{ref.model}", file=sys.stderr)
            sys.exit(1)

        return candidates[0]


def copy_with_warn(src, dst, label):
    """
    Copy source to destination, with warning if source doesn't exist.

    Args:
        src: Source path (file or directory)
        dst: Destination path
        label: Label for warning message
    """
    if not src.exists():
        print(f"[DXAPP] [WARN] {label} not found: {src}", file=sys.stderr)
        return

    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True)
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def generate_dependency_files(output_dir, defaults):
    """
    Generate dependency defaults used by the extracted package.

    Args:
        output_dir: Directory where dependency helper files are written
        defaults: Dependency default paths detected at extraction time
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    cmake_content = f"""# Auto-generated by extract_sln_package.py.
# Override these values with -D... or environment variables if the package moves.

set(DXAPP_DEFAULT_DEEPX_SDK_DIR "{defaults['DEEPX_SDK_DIR']}" CACHE PATH "Default DXRT SDK path")
set(DXAPP_DEFAULT_DXRT_INSTALLED_DIR "{defaults['DXRT_INSTALLED_DIR']}" CACHE PATH "Default DXRT installed path")
set(DXAPP_DEFAULT_OpenCV_DIR "{defaults['OpenCV_DIR']}" CACHE PATH "Default OpenCV CMake package path")
set(DXAPP_DEFAULT_VCPKG_INSTALLED_DIR "{defaults['VCPKG_INSTALLED_DIR']}" CACHE PATH "Default vcpkg installed path")
"""
    (output_dir / "dxapp_package_deps.cmake").write_text(cmake_content, encoding="utf-8")

    copy_runtime_content = """# Auto-generated by extract_sln_package.py.

if(NOT DEFINED DXAPP_RUNTIME_SRC_DIR OR NOT DEFINED DXAPP_RUNTIME_DST_DIR)
    message(FATAL_ERROR "DXAPP_RUNTIME_SRC_DIR and DXAPP_RUNTIME_DST_DIR must be set.")
endif()

if(EXISTS "${DXAPP_RUNTIME_SRC_DIR}")
    file(GLOB _dxapp_runtime_dlls "${DXAPP_RUNTIME_SRC_DIR}/*.dll")
    foreach(_dll IN LISTS _dxapp_runtime_dlls)
        execute_process(
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                    "${_dll}" "${DXAPP_RUNTIME_DST_DIR}"
            RESULT_VARIABLE _dxapp_copy_result
        )
        if(NOT _dxapp_copy_result EQUAL 0)
            message(FATAL_ERROR "Failed to copy runtime DLL: ${_dll}")
        endif()
    endforeach()
else()
    message(WARNING "Runtime DLL directory not found, skipping copy: ${DXAPP_RUNTIME_SRC_DIR}")
endif()
"""
    (output_dir / "dxapp_copy_runtime_dir.cmake").write_text(
        copy_runtime_content, encoding="utf-8"
    )

    bat_content = f"""@echo off
REM Auto-generated by extract_sln_package.py.
REM Override these before running build.bat if dependencies moved.

if not defined DEEPX_SDK_DIR if not "{defaults['DEEPX_SDK_DIR']}"=="" set "DEEPX_SDK_DIR={defaults['DEEPX_SDK_DIR']}"
if not defined DXRT_INSTALLED_DIR if not "{defaults['DXRT_INSTALLED_DIR']}"=="" set "DXRT_INSTALLED_DIR={defaults['DXRT_INSTALLED_DIR']}"
if not defined OpenCV_DIR if not "{defaults['OpenCV_DIR']}"=="" set "OpenCV_DIR={defaults['OpenCV_DIR']}"
if not defined VCPKG_INSTALLED_DIR if not "{defaults['VCPKG_INSTALLED_DIR']}"=="" set "VCPKG_INSTALLED_DIR={defaults['VCPKG_INSTALLED_DIR']}"
"""
    (output_dir / "dxapp_package_deps.bat").write_text(bat_content, encoding="utf-8")


def generate_cmake(model, has_async, output_file):
    """
    Generate CMakeLists.txt for the model package.

    Args:
        model: Model name
        has_async: Whether async variant exists
        output_file: Path to write CMakeLists.txt
    """
    async_block = ""
    if has_async:
        async_block = f"""
add_dxapp_executable({model}_async src/{model}_async.cpp)
"""

    content = f"""cmake_minimum_required(VERSION 3.16)
project(dxapp_{model}_sln_package LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include(${{CMAKE_CURRENT_SOURCE_DIR}}/cmake/dxapp_package_deps.cmake OPTIONAL)

if(NOT DEEPX_SDK_DIR AND DEFINED ENV{{DEEPX_SDK_DIR}})
    set(DEEPX_SDK_DIR "$ENV{{DEEPX_SDK_DIR}}")
endif()
if(NOT DXRT_INSTALLED_DIR AND DEFINED ENV{{DXRT_INSTALLED_DIR}})
    set(DXRT_INSTALLED_DIR "$ENV{{DXRT_INSTALLED_DIR}}")
endif()
if(NOT DXRT_INSTALLED_DIR AND DEEPX_SDK_DIR)
    set(DXRT_INSTALLED_DIR "${{DEEPX_SDK_DIR}}")
endif()
if(NOT OpenCV_DIR AND DEFINED ENV{{OpenCV_DIR}})
    set(OpenCV_DIR "$ENV{{OpenCV_DIR}}")
endif()
if(NOT VCPKG_INSTALLED_DIR AND DEFINED ENV{{VCPKG_INSTALLED_DIR}})
    set(VCPKG_INSTALLED_DIR "$ENV{{VCPKG_INSTALLED_DIR}}")
endif()

if(NOT DEEPX_SDK_DIR AND DXAPP_DEFAULT_DEEPX_SDK_DIR)
    set(DEEPX_SDK_DIR "${{DXAPP_DEFAULT_DEEPX_SDK_DIR}}")
endif()
if(NOT DXRT_INSTALLED_DIR AND DXAPP_DEFAULT_DXRT_INSTALLED_DIR)
    set(DXRT_INSTALLED_DIR "${{DXAPP_DEFAULT_DXRT_INSTALLED_DIR}}")
endif()
if(NOT OpenCV_DIR AND DXAPP_DEFAULT_OpenCV_DIR)
    set(OpenCV_DIR "${{DXAPP_DEFAULT_OpenCV_DIR}}")
endif()
if(NOT VCPKG_INSTALLED_DIR AND DXAPP_DEFAULT_VCPKG_INSTALLED_DIR)
    set(VCPKG_INSTALLED_DIR "${{DXAPP_DEFAULT_VCPKG_INSTALLED_DIR}}")
endif()

foreach(_path_var DEEPX_SDK_DIR DXRT_INSTALLED_DIR OpenCV_DIR VCPKG_INSTALLED_DIR)
    if(DEFINED ${{_path_var}} AND NOT "${{${{_path_var}}}}" STREQUAL "")
        file(TO_CMAKE_PATH "${{${{_path_var}}}}" ${{_path_var}})
    endif()
endforeach()

if(NOT OpenCV_DIR)
    message(FATAL_ERROR "OpenCV_DIR is not set. Set OpenCV_DIR or edit cmake/dxapp_package_deps.cmake.")
endif()
if(NOT DXRT_INSTALLED_DIR)
    message(FATAL_ERROR "DXRT_INSTALLED_DIR is not set. Set DEEPX_SDK_DIR/DXRT_INSTALLED_DIR or edit cmake/dxapp_package_deps.cmake.")
endif()

find_package(OpenCV REQUIRED HINTS "${{OpenCV_DIR}}")
# Sync and async runners both start std::threads. Threads::Threads is the
# Win32 thread library on MSVC (no flag) and libpthread where glibc < 2.34.
find_package(Threads REQUIRED)

if(MSVC)
    find_library(DXRT_LIB dxrt HINTS "${{DXRT_INSTALLED_DIR}}/lib" "${{DXRT_INSTALLED_DIR}}/lib/x64" REQUIRED)
    set(DXRT_INCLUDE_DIR "${{DXRT_INSTALLED_DIR}}/include")
else()
    find_package(dxrt REQUIRED HINTS "${{DXRT_INSTALLED_DIR}}")
    set(DXRT_LIB dxrt)
    set(DXRT_INCLUDE_DIR "${{DXRT_INSTALLED_DIR}}/include")
endif()

set(DXAPP_INCLUDE_DIRS
    ${{CMAKE_CURRENT_SOURCE_DIR}}
    ${{CMAKE_CURRENT_SOURCE_DIR}}/common
    ${{CMAKE_CURRENT_SOURCE_DIR}}/common/processors
    ${{CMAKE_CURRENT_SOURCE_DIR}}/utility
    ${{CMAKE_CURRENT_SOURCE_DIR}}/extern
    ${{OpenCV_INCLUDE_DIRS}}
    ${{DXRT_INCLUDE_DIR}}
)

set(DXAPP_LIBS ${{OpenCV_LIBS}} ${{DXRT_LIB}} Threads::Threads)

if(MSVC)
    set(DXAPP_COMPILE_OPTIONS /W3 /MP)
    add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN)
else()
    set(DXAPP_COMPILE_OPTIONS -Wall -Wextra -O3)
endif()

add_library(dxapp_common_obj OBJECT utility/common_util.cpp)
target_include_directories(dxapp_common_obj PRIVATE ${{DXAPP_INCLUDE_DIRS}})
target_compile_options(dxapp_common_obj PRIVATE ${{DXAPP_COMPILE_OPTIONS}})
target_compile_definitions(dxapp_common_obj PRIVATE PROJECT_ROOT_DIR="${{CMAKE_CURRENT_SOURCE_DIR}}")

function(add_dxapp_executable target_name source_file)
    add_executable(${{target_name}} ${{source_file}})
    target_include_directories(${{target_name}} PRIVATE ${{DXAPP_INCLUDE_DIRS}})
    target_compile_options(${{target_name}} PRIVATE ${{DXAPP_COMPILE_OPTIONS}})
    target_compile_definitions(${{target_name}} PRIVATE PROJECT_ROOT_DIR="${{CMAKE_CURRENT_SOURCE_DIR}}")
    target_link_libraries(${{target_name}} PRIVATE dxapp_common_obj ${{DXAPP_LIBS}})
endfunction()

add_dxapp_executable({model}_sync src/{model}_sync.cpp)
{async_block}

if(MSVC)
    foreach(_target {model}_sync {model}_async)
        if(TARGET ${{_target}})
            add_custom_command(TARGET ${{_target}} POST_BUILD
                COMMAND ${{CMAKE_COMMAND}}
                        -DDXAPP_RUNTIME_SRC_DIR="${{DXRT_INSTALLED_DIR}}/bin"
                        -DDXAPP_RUNTIME_DST_DIR="$<TARGET_FILE_DIR:${{_target}}>"
                        -P "${{CMAKE_CURRENT_SOURCE_DIR}}/cmake/dxapp_copy_runtime_dir.cmake"
            )
            if(VCPKG_INSTALLED_DIR)
                add_custom_command(TARGET ${{_target}} POST_BUILD
                    COMMAND ${{CMAKE_COMMAND}}
                            -DDXAPP_RUNTIME_SRC_DIR="${{VCPKG_INSTALLED_DIR}}/x64-windows/bin"
                            -DDXAPP_RUNTIME_DST_DIR="$<TARGET_FILE_DIR:${{_target}}>"
                            -P "${{CMAKE_CURRENT_SOURCE_DIR}}/cmake/dxapp_copy_runtime_dir.cmake"
                )
            endif()
        endif()
    endforeach()
endif()
"""

    output_file.write_text(content, encoding="utf-8")


def generate_build_bat(output_file):
    """
    Generate build.bat for Windows Visual Studio build.

    Args:
        output_file: Path to write build.bat
    """
    content = """@echo off
setlocal
set "VSLANG=1033"
set "DOTNET_CLI_UI_LANGUAGE=en-US"

set "BUILD_DIR=%~dp0build"

if exist "%~dp0cmake\\dxapp_package_deps.bat" call "%~dp0cmake\\dxapp_package_deps.bat"

cmake -S "%~dp0." -B "%BUILD_DIR%" -G "Visual Studio 17 2022" -A x64 -DCMAKE_SUPPRESS_REGENERATION=ON
if %ERRORLEVEL% NEQ 0 exit /b %ERRORLEVEL%

for %%S in ("%BUILD_DIR%\\*.sln") do (
    if exist "%%~fS" echo [DXAPP] [INFO] Solution: %%~fS
)

cmake --build "%BUILD_DIR%" --config Release
exit /b %ERRORLEVEL%
"""
    output_file.write_text(content, encoding="utf-8")


def generate_solution(package_dir):
    """
    Generate a Visual Studio .sln file for the extracted package with CMake.

    Args:
        package_dir: Extracted package directory containing CMakeLists.txt

    Returns:
        Path to the generated .sln file, or None if generation was skipped/failed.
    """
    package_dir = package_dir.resolve()
    cmake = shutil.which("cmake")
    build_dir = package_dir / "build"
    if not cmake:
        print(
            "[DXAPP] [WARN] cmake not found; Visual Studio .sln was not generated.",
            file=sys.stderr,
        )
        print(
            "[DXAPP] [WARN] Run build.bat on a machine with CMake and Visual Studio 2022 to generate it.",
            file=sys.stderr,
        )
        return None

    command = [
        cmake,
        "-S",
        str(package_dir),
        "-B",
        str(build_dir),
        "-G",
        VS_GENERATOR,
        "-A",
        VS_ARCH,
        # Suppress the per-vcxproj ZERO_CHECK re-check custom build step (see
        # the matching note in scripts/generate_build_bat.py::build_configure_lines).
        "-DCMAKE_SUPPRESS_REGENERATION=ON",
    ]
    build_env = os.environ.copy()
    if os.name == "nt":
        # Native MSBuild/compiler diagnostics can use a different code page.
        build_env.update(VSLANG="1033", DOTNET_CLI_UI_LANGUAGE="en-US")
    completed = subprocess.run(
        command,
        cwd=package_dir,
        env=build_env,
        text=True,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )

    if completed.returncode != 0:
        print(
            "[DXAPP] [ERROR] Failed to generate Visual Studio .sln with CMake.",
            file=sys.stderr,
        )
        output = ((completed.stdout or "") + "\n" + (completed.stderr or "")).strip()
        if output:
            for line in output.splitlines()[-20:]:
                print(f"[DXAPP] [ERROR]   {line}", file=sys.stderr)
        print(
            f"[DXAPP] [ERROR] Retry manually: cmake -S \"{package_dir}\" -B \"{build_dir}\" -G \"{VS_GENERATOR}\" -A {VS_ARCH}",
            file=sys.stderr,
        )
        sys.exit(1)

    solutions = sorted(build_dir.glob("*.sln"))
    if not solutions:
        print(
            f"[DXAPP] [ERROR] CMake configure completed, but no .sln was found in: {build_dir}",
            file=sys.stderr,
        )
        sys.exit(1)

    print(f"[DXAPP] [INFO] Visual Studio solution generated: {solutions[0]}", file=sys.stderr)
    return solutions[0]


def generate_readme(category, model, output_file):
    """
    Generate README.md for the package.

    Args:
        category: Model category
        model: Model name
        output_file: Path to write README.md
    """
    content = f"""# DX-APP {category}/{model} Visual Studio Package Draft

This is a draft Visual Studio/CMake package skeleton. Full standalone behavior is not guaranteed.

The extractor attempts to generate a Visual Studio solution immediately with CMake. If generation succeeds, open the `.sln` file under `build/`.
Dependency defaults are written to `cmake/dxapp_package_deps.cmake` and `cmake/dxapp_package_deps.bat`.
On Windows, automatic solution generation and `build.bat` request English MSBuild/compiler diagnostics to avoid mixed-code-page messages. This setting is local to the build process and does not change the system language.

## Build Instructions

If `build/*.sln` is missing, run `build.bat` to configure and build the project with Visual Studio 2022:

```cmd
build.bat
```

## Dependency Paths

OpenCV and DXRT paths are configured through CMake, not Visual Studio property pages. The extractor writes the defaults it can detect at extraction time to:

```text
cmake/dxapp_package_deps.cmake
cmake/dxapp_package_deps.bat
```

To override them, set `DEEPX_SDK_DIR`, `DXRT_INSTALLED_DIR`, `OpenCV_DIR`, or `VCPKG_INSTALLED_DIR` before running `build.bat`, or edit `cmake/dxapp_package_deps.cmake`.

## Contents

- `src/` - Model source files
- `factory/` - Model-specific factory headers (if present)
- `common/` - Common utilities
- `utility/` - Utility functions
- `extern/` - Third-party dependencies
- `CMakeLists.txt` - CMake configuration
- `build.bat` - Windows build script
- `cmake/` - Auto-generated OpenCV/DXRT dependency defaults
- `build/` - Generated Visual Studio solution and project files, if CMake configure succeeded
"""
    output_file.write_text(content, encoding="utf-8")


def extract_package(model_ref, output_dir, generate_sln=True):
    """
    Extract solution package for a model.

    Args:
        model_ref: Resolved model reference
        output_dir: Output directory for package
        generate_sln: Whether to run CMake to generate a Visual Studio .sln
    """
    sync_cpp = model_ref.path / f"{model_ref.model}_sync.cpp"
    if not sync_cpp.is_file():
        print(
            f"[DXAPP] [ERROR] Sync source not found: {sync_cpp}",
            file=sys.stderr,
        )
        if model_ref.path.is_dir():
            variants = sorted(
                child.name
                for child in model_ref.path.iterdir()
                if child.is_dir() and (child / f"{child.name}_sync.cpp").is_file()
            )
            if variants:
                print(
                    "[DXAPP] [ERROR] This is a family directory. Pass a variant:",
                    file=sys.stderr,
                )
                for name in variants:
                    print(
                        f"        {model_ref.category}/{model_ref.model}/{name}",
                        file=sys.stderr,
                    )
        sys.exit(1)

    # Create package directory
    package_dir = output_dir / "sln" / model_ref.category / model_ref.model
    package_dir.mkdir(parents=True, exist_ok=True)

    # Create src directory
    src_dir = package_dir / "src"
    src_dir.mkdir(exist_ok=True)

    # Generate dependency defaults before CMake configure
    generate_dependency_files(package_dir / "cmake", detect_dependency_defaults())

    # Copy model source files
    async_cpp = model_ref.path / f"{model_ref.model}_async.cpp"

    copy_with_warn(
        sync_cpp,
        src_dir / f"{model_ref.model}_sync.cpp",
        "Sync source",
    )

    has_async = async_cpp.exists()
    if has_async:
        copy_with_warn(
            async_cpp,
            src_dir / f"{model_ref.model}_async.cpp",
            "Async source",
        )

    own_config = model_ref.path / "config.json"
    if own_config.is_file():
        copy_with_warn(
            own_config,
            package_dir / model_ref.path.name / "config.json",
            f"Model config {model_ref.path.name}",
        )

    # One config.json per model folder. A variant argument keeps only that folder.
    for child in sorted(model_ref.path.iterdir()):
        config_path = child / "config.json"
        if not child.is_dir() or not config_path.is_file():
            continue
        if model_ref.only_variant and child.name != model_ref.only_variant:
            continue
        copy_with_warn(
            config_path,
            package_dir / child.name / "config.json",
            f"Model config {child.name}",
        )

    # Copy model-local factory if present
    model_factory = model_ref.path / "factory"
    if model_factory.is_dir():
        copy_with_warn(
            model_factory,
            package_dir / "factory",
            "Model factory",
        )

    # Copy common directory
    common_dir = ROOT / "src" / "cpp_example" / "common"
    copy_with_warn(common_dir, package_dir / "common", "Common directory")

    # Copy utility directory
    utility_dir = ROOT / "src" / "utility"
    copy_with_warn(utility_dir, package_dir / "utility", "Utility directory")

    # Copy extern/cxxopts.hpp
    cxxopts_src = ROOT / "extern" / "cxxopts.hpp"
    cxxopts_dst = package_dir / "extern" / "cxxopts.hpp"
    copy_with_warn(cxxopts_src, cxxopts_dst, "cxxopts.hpp")

    # Generate CMakeLists.txt
    generate_cmake(
        model_ref.model,
        has_async,
        package_dir / "CMakeLists.txt",
    )

    # Generate build.bat
    generate_build_bat(package_dir / "build.bat")

    # Generate README.md
    generate_readme(
        model_ref.category,
        model_ref.model,
        package_dir / "README.md",
    )

    if generate_sln:
        generate_solution(package_dir)

    print(
        f"[DXAPP] Package extracted to: {package_dir}",
        file=sys.stderr,
    )


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Extract Visual Studio solution package for a DX-APP model"
    )
    parser.add_argument(
        "model",
        help="Model reference: 'category/model' or 'model' basename",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for package",
    )
    parser.add_argument(
        "--no-generate-sln",
        action="store_true",
        help="Skip CMake configure and only create the package skeleton",
    )

    args = parser.parse_args()

    # Resolve model reference
    model_ref = resolve_model(args.model)

    # Extract package
    extract_package(model_ref, args.output_dir, generate_sln=not args.no_generate_sln)


if __name__ == "__main__":
    main()
