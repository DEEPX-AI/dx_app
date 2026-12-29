---
name: dx-agent-app-build-python
description: Build Python inference app for dx_app
---

<!-- AUTO-GENERATED from .deepx/ — DO NOT EDIT DIRECTLY -->
<!-- Source: .deepx/skills/dx-agent-app-build-python/SKILL.md -->
<!-- Run: dx-agent-gen generate -->

# Skill: Build Python Inference App for dx_app

> **This skill doc is sufficient.** Do NOT read source code files in `common/`
> unless this document explicitly tells you to. The templates and patterns here
> are the authoritative reference for building dx_app Python applications.

## Overview

Step-by-step guide to build a complete Python inference application for dx_app
v3.0.0, including factory, all 4 variants, config, and packaging.

## Output Isolation (MUST FOLLOW)

All AI-generated applications MUST be created under `dx-agent-dev/`, NOT in the
production `src/` directory. This prevents accidental modification of existing code.

### Session Directory

```
dx-agent-dev/<YYYYMMDD-HHMMSS>_<model>_<task>/
├── setup.sh              # Environment setup (venv, pip dependencies)
├── run.sh                # One-command inference launcher
├── session.json          # Build metadata
├── session.log           # Actual command output (captured via tee)
├── README.md             # How to run this app
├── factory/
│   ├── __init__.py
│   └── <model>_factory.py
├── <model>_sync.py                     # ALWAYS generated (default variant)
├── <model>_async.py                    # Generated when user requests async
├── <model>_sync_cpp_postprocess.py     # Generated when user requests cpp_postprocess
├── <model>_async_cpp_postprocess.py    # Generated when user requests async + cpp
└── config.json
```

### session.json Template

```json
{
  "session_id": "<YYYYMMDD-HHMMSS>_<model>_<task>",
  "created_at": "<ISO 8601 timestamp with timezone, e.g. 2026-04-30T04:23:25+09:00>",
  "model": "<model_name>",
  "task": "<task_type>",
  "variants": ["sync"],
  "compiler_session": "<relative path to compiler session, e.g. dx-compiler/dx-agent-dev/20260430-032426_claude_yolo26n_compile>",
  "agent": "<tool identifier: copilot | cursor | claude | opencode>",
  "status": "complete",
  "notes": "<any relevant notes>"
}
```

> **REC-5 — session.json `agent` and `compiler_session` fields are REQUIRED (R47)**:
> - `agent`: The tool identifier — use `codex`, `copilot`, `cursor`, `claude`, or `opencode`.
>   This field disambiguates sessions when multiple tools run concurrently.
> - `compiler_session`: The relative path (from suite root) to the companion
>   dx-compiler session dir. Required for cross-project (compile + app) sessions.
>   Omit only when no compilation was performed.
> - `created_at` MUST include a timezone offset (e.g. `+09:00`). Plain UTC timestamps
>   without offset are non-compliant.
> - ALL tools (copilot, cursor, opencode, claude_code) MUST produce `session.json`.
>   Do not skip this file for any tool.

### Import Boilerplate for dx-agent-dev/

Since apps in `dx-agent-dev/` are at a different directory depth than production apps,
use this dynamic root-finding pattern instead of the standard `_v3_dir` pattern:

```python
import sys
from pathlib import Path

# Find dx_app root dynamically (standalone, no PYTHONPATH; also works when the
# app is relocated outside dx_app, e.g. into a showcase dir at the suite root)
_current = Path(__file__).resolve().parent
# Portable: a vendored `common/` beside this app makes it fully self-contained — it
# runs even when copied OUTSIDE dx-all-suite (on any machine with the DEEPX runtime).
# Only if `common/` is not vendored do we fall back to dx_app's src/python_example
# (in-place dev / not-yet-vendored), searching ancestors incl. a suite-root hop.
if (_current / 'common').is_dir():
    _v3_dir = _current
else:
    _v3_dir = None
    for _a in [_current, *_current.parents]:
        for _cand in (_a / 'src' / 'python_example',
                      _a / 'dx-runtime' / 'dx_app' / 'src' / 'python_example'):
            if (_cand / 'common').exists():
                _v3_dir = _cand
                break
        if _v3_dir is not None:
            break
_module_dir = Path(__file__).parent

for _path in [str(_v3_dir), str(_module_dir)]:
    if _path not in sys.path:
        sys.path.insert(0, _path)
```

### When to Use Production Path

Only create files under `src/python_example/` when the user EXPLICITLY says:
- "Add this to the production codebase"
- "Create this in src/"
- "Make this a permanent addition"

Default behavior: ALWAYS use `dx-agent-dev/`.

Production layout: each variant gets its own directory
`src/python_example/<task>/<family>/<variant>/` holding `config.json`,
`factory/<variant>_factory.py` and the `<variant>_*.py` entries. The variant
directory name is the `.dxnn` stem; the family directory holds `__init__.py`.

> **NEVER reuse previous session artifacts.** Do NOT check, list, browse, or
> reference files from previous sessions in `dx-agent-dev/`. Each build
> session MUST create a new session directory with a fresh timestamp. Even if
> a previous session built the same model, always start from scratch. Do NOT
> run `ls dx-agent-dev/` or check for existing files from past runs.

## Phase 0: Prerequisites Check

Before starting the build workflow, verify:

1. **dx-runtime**: `bash ../../scripts/sanity_check.sh --dx_rt`
   - FAIL → `bash ../../install.sh --all --exclude-app --exclude-stream --skip-uninstall --venv-reuse`
   - Re-run sanity_check.sh — must PASS after install
   - **If still failing → STOP (unconditional).** User instructions to continue do NOT override this.
     If NPU hardware init failure ("Device initialization failed"): tell the user a cold boot /
     system reboot is required, then STOP. NEVER proceed with code generation while sanity check is failing.
     NEVER mark this check as "done" when it actually failed.
2. **dx_engine**: `python -c "import dx_engine"` — FAIL → `./install.sh && ./build.sh`
3. **dx_postprocess** (if cpp_postprocess variants): `python -c "import dx_postprocess"` — FAIL → `./build.sh`

## Prerequisites

- dx_app repository cloned
- Model exists in `config/model_registry.json`
- Know the task type and model name

## Step 1: Query Model Registry

```bash
python -c "
import json
with open('config/model_registry.json') as f:
    models = json.load(f)
match = [m for m in models if m['model_name'] == '<MODEL_NAME>']
if match:
    m = match[0]
    print(f'Model:  {m[\"model_name\"]}')
    print(f'Task:   {m[\"task\"]}')
    print(f'File:   {m[\"dxnn_file\"]}')
    print(f'Input:  {m[\"input_width\"]}x{m[\"input_height\"]}')
    print(f'Config: {json.dumps(m.get(\"config\", {}))}')
else:
    print('Model not found in registry')
"
```

## Step 2: Search for Existing Examples (MANDATORY)

**Before creating any new files**, check whether a working example already exists.
Existing examples are the best reference for correct postprocessor selection.

```bash
# Find the variant directory (name = .dxnn stem; PPU variants live under their task too)
ls -d src/python_example/*/*/<VARIANT>/ 2>/dev/null

# If found, inspect the factory to see which postprocessor is used
grep -n "Postprocessor\|PostProcess" src/python_example/<TASK>/<FAMILY>/<VARIANT>/factory/*_factory.py
```

**If an existing example is found:**
1. Read the existing factory file — it has the correct postprocessor for this model
2. Use the same preprocessor/postprocessor/visualizer combination
3. Ask the user: (a) explain existing only, or (b) create new based on existing
4. **Never generate a factory with a different postprocessor than the existing working example**

**If no existing example is found:**
1. Use the Registry Key → Postprocessor mapping table (Step 4) to select the correct class
2. Cross-reference with `model_registry.json` postprocessor field
3. Proceed to Step 3

## Step 3: Create Directory Structure

```bash
mkdir -p src/python_example/<TASK>/<FAMILY>/<VARIANT>/factory
touch src/python_example/<TASK>/<FAMILY>/__init__.py
touch src/python_example/<TASK>/<FAMILY>/<VARIANT>/factory/__init__.py
```

## Step 4: Select IFactory Interface

| Task | Interface | Import |
|---|---|---|
| object_detection | `IDetectionFactory` | `from common.base import IDetectionFactory` |
| classification | `IClassificationFactory` | `from common.base import IClassificationFactory` |
| pose_estimation | `IPoseFactory` | `from common.base import IPoseFactory` |
| instance_segmentation | `IInstanceSegFactory` | `from common.base import IInstanceSegFactory` |
| semantic_segmentation | `ISegmentationFactory` | `from common.base import ISegmentationFactory` |
| face_detection | `IFaceFactory` | `from common.base import IFaceFactory` |
| depth_estimation | `IDepthEstimationFactory` | `from common.base import IDepthEstimationFactory` |
| image_denoising | `IRestorationFactory` | `from common.base import IRestorationFactory` |
| image_enhancement | `IRestorationFactory` | `from common.base import IRestorationFactory` |
| super_resolution | `IRestorationFactory` | `from common.base import IRestorationFactory` |
| embedding | `IEmbeddingFactory` | `from common.base import IEmbeddingFactory` |
| obb_detection | `IOBBFactory` | `from common.base import IOBBFactory` |
| hand_landmark | `IHandLandmarkFactory` | `from common.base import IHandLandmarkFactory` |

## Step 5: Select Components

### Preprocessors (from `common.processors`)

| Preprocessor | Used By | Source File |
|---|---|---|
| `LetterboxPreprocessor` | All YOLO detection/pose/face/seg, SSD, NanoDet, CenterPose, DamoYolo, OBB | `letterbox_preprocessor.py` |
| `SimpleResizePreprocessor` | Classification, Semantic Segmentation, SegFormer, Depth, Restoration, Enhancement, Super Resolution, Embedding | `simple_resize_preprocessor.py` |
| `GrayscaleResizePreprocessor` | DnCNN (grayscale denoising models) | `grayscale_preprocessor.py` |

> **WARNING**: Only 3 preprocessor classes exist. Do NOT fabricate task-specific preprocessors
> (e.g., `ClassificationPreprocessor`, `DepthPreprocessor` do not exist).

### Postprocessors (from `common.processors`)

> **CRITICAL**: The `postprocessor` field in `model_registry.json` is a **registry key**,
> NOT a Python class name. Always use this mapping table to find the correct Python class.

| Registry Key | Python Postprocessor Class | C++ Binding (`dx_postprocess`) |
|---|---|---|
| `yolov5` | `YOLOv5Postprocessor` | `YOLOv5PostProcess` |
| `yolov8` | `YOLOv8Postprocessor` | `YOLOv8PostProcess` |
| `yolov26` | `YOLOv8Postprocessor` | `YOLOv26PostProcess` |
| `yolov10` | `YOLOv8Postprocessor` | `YOLOv10PostProcess` |
| `yolox` | `YOLOXPostprocessor` | `YOLOXPostProcess` |
| `damoyolo` | `DamoYoloPostprocessor` | `DamoYOLOPostProcess` |
| `nanodet` | `NanoDetPostprocessor` | `NanoDetPostProcess` |
| `ssd` | `SSDPostprocessor` | `SSDPostProcess` |
| `efficientnet` | `ClassificationPostprocessor` | `ClassificationPostProcess` |
| `yolov8pose` | `YOLOv8PosePostprocessor` | `YOLOv8PosePostProcess` |
| `yolov5seg` | `YOLOv5InstanceSegPostprocessor` | `YOLOv5SegPostProcess` |
| `yolov8seg` | `YOLOv8InstanceSegPostprocessor` | `YOLOv8SegPostProcess` |
| `bisenetv1` / `bisenetv2` / `deeplabv3` | `SemanticSegmentationPostprocessor` | `SemanticSegPostProcess` / `DeepLabv3PostProcess` |
| `segformer` | `SegFormerPostprocessor` | `SemanticSegPostProcess` |
| `scrfd` | `SCRFDPostprocessor` | `SCRFDPostProcess` |
| `yolov5face` | `YOLOv5FacePostprocessor` | `YOLOv5FacePostProcess` |
| `retinaface` | `RetinaFacePostprocessor` | `RetinaFacePostProcess` |
| `fastdepth` | `DepthEstimationPostprocessor` | `DepthPostProcess` |
| `dncnn` | `DnCNNPostprocessor` | `DnCNNPostProcess` |
| `espcn` | `ESPCNPostprocessor` | `ESPCNPostProcess` |
| `zero_dce` | `ZeroDCEPostprocessor` | `ZeroDCEPostProcess` |
| `arcface` | `ArcFacePostprocessor` | `EmbeddingPostProcess` |
| `obb` | `OBBPostprocessor` | `OBBPostProcess` |
| `yolov5_ppu` | `YOLOv5PPUPostprocessor` | `YOLOv5PPUPostProcess` |
| `yolov7_ppu` | `YOLOv7PPUPostprocessor` | `YOLOv7PPUPostProcess` |
| `yolov8_ppu` | `YOLOv8PPUPostprocessor` | `YOLOv8PPUPostProcess` |
| `yolox_ppu` | `YOLOXPPUPostprocessor` | `YOLOXPPUPostProcess` |
| `yolov3tiny_ppu` | `YOLOv3TinyPPUPostprocessor` | `YOLOv3TinyPPUPostProcess` |
| `efficientdet` | `EfficientDetPostprocessor` | `EfficientDetPostProcess` |
| `yolact` | `YOLACTPostprocessor` | `YOLACTPostProcess` |
| `hand_landmark` | `HandLandmarkPostprocessor` | `HandLandmarkPostProcess` |

> **Note**: For the complete and authoritative list of C++ postprocessor bindings,
> see `src/bindings/python/dx_postprocess/postprocess_pybinding.cpp`.

> **WARNING — yolo26 trap**: `model_registry.json` uses registry key `"yolov26"`, but
> the correct Python class is `YOLOv8Postprocessor` (NOT `Yolo26Postprocessor` which
> does not exist). YOLO26 uses YOLOv8-compatible end-to-end output format `[1,300,6]`.
>
> **WARNING**: Generic names like `PosePostprocessor`, `FacePostprocessor` do NOT exist.
> Each model family has its own specific postprocessor class.

### Visualizers (from `common.visualizers`)

| Visualizer | Used By | Source File |
|---|---|---|
| `DetectionVisualizer` | All detection tasks | `detection_visualizer.py` |
| `ClassificationVisualizer` | Classification | `classification_visualizer.py` |
| `PoseVisualizer` | Pose estimation | `pose_visualizer.py` |
| `InstanceSegVisualizer` | Instance segmentation | `instance_seg_visualizer.py` |
| `SemanticSegmentationVisualizer` | Semantic segmentation | `segmentation_visualizer.py` |
| `FaceVisualizer` | Face detection | `face_visualizer.py` |
| `DepthVisualizer` | Depth estimation | `restoration_depth_visualizer.py` |
| `RestorationVisualizer` | Denoising | `restoration_depth_visualizer.py` |
| `SuperResolutionVisualizer` | Super resolution | `embedding_enhancement_visualizer.py` |
| `EnhancementVisualizer` | Image enhancement | `embedding_enhancement_visualizer.py` |
| `EmbeddingVisualizer` | Embedding | `embedding_enhancement_visualizer.py` |
| `OBBVisualizer` | OBB detection | `obb_visualizer.py` |
| `FaceAlignmentVisualizer` | Face alignment | `embedding_enhancement_visualizer.py` |
| `HandLandmarkVisualizer` | Hand landmark | `embedding_enhancement_visualizer.py` |

## Step 6: Create Factory

### Template: `factory/<model>_factory.py`

```python
"""
<ModelDisplay> Factory - DX-APP v3.0.0 Abstract Factory Pattern
"""

from common.base import <IFactoryInterface>
from common.processors import <Preprocessor>, <Postprocessor>
from common.visualizers import <Visualizer>


class <ModelClass>Factory(<IFactoryInterface>):
    """Factory for creating <ModelDisplay> components."""

    def __init__(self, config: dict = None):
        self.config = config or {}

    def create_preprocessor(self, input_width: int, input_height: int):
        return <Preprocessor>(input_width, input_height)

    def create_postprocessor(self, input_width: int, input_height: int):
        return <Postprocessor>(input_width, input_height, self.config)

    def create_visualizer(self):
        return <Visualizer>()

    def get_model_name(self) -> str:
        return "<model_name>"

    def get_task_type(self) -> str:
        return "<task_type>"
```

### Template: `factory/__init__.py`

```python
from .<model>_factory import <ModelClass>Factory
```

## Step 7: Create Sync Variant

### Template: `<model>_sync.py`

```python
#!/usr/bin/env python3
# Copyright (C) 2018- DEEPX Ltd. All rights reserved.
"""
<ModelDisplay> Synchronous Inference Example - DX-APP v3.0.0

Usage:
    python <model>_sync.py --model model.dxnn --image input.jpg
"""

import sys
from pathlib import Path

# Dynamic root finder (standalone, no PYTHONPATH). Resolves the shared `common`
# package from ANY location: src/python_example/<task>/<family>/<variant>/, dx-agent-dev/
# <session>/, AND when relocated outside dx_app (e.g. a showcase dir at the suite
# root — then it falls back to <suite>/dx-runtime/dx_app/src/python_example).
# NEVER use static parent.parent — depth differs.
_module_dir = Path(__file__).parent
_current = Path(__file__).resolve().parent
# Portable: a vendored `common/` beside this app makes it fully self-contained — it
# runs even when copied OUTSIDE dx-all-suite (on any machine with the DEEPX runtime).
# Only if `common/` is not vendored do we fall back to dx_app's src/python_example
# (in-place dev / not-yet-vendored), searching ancestors incl. a suite-root hop.
if (_current / 'common').is_dir():
    _v3_dir = _current
else:
    _v3_dir = None
    for _a in [_current, *_current.parents]:
        for _cand in (_a / 'src' / 'python_example',
                      _a / 'dx-runtime' / 'dx_app' / 'src' / 'python_example'):
            if (_cand / 'common').exists():
                _v3_dir = _cand
                break
        if _v3_dir is not None:
            break
for _path in [str(_v3_dir), str(_module_dir)]:
    if _path not in sys.path:
        sys.path.insert(0, _path)

from factory import <ModelClass>Factory
from common.runner import SyncRunner, parse_common_args


def parse_args():
    return parse_common_args("<ModelDisplay> Sync Inference")


def main():
    args = parse_args()
    factory = <ModelClass>Factory()
    runner = SyncRunner(factory)
    runner.run(args)


if __name__ == "__main__":
    main()
```

## Step 8: Create Async Variant (OPTIONAL — only when user requests)

> **Variant generation policy**: Only `sync` (Step 7) is mandatory for every session.
> The `async`, `sync_cpp_postprocess`, and `async_cpp_postprocess` variants are generated
> ONLY when:
> - The user explicitly requests them (e.g., "also generate async variant")
> - The brainstorm/plan phase identified them as needed
> - The user asks for "all variants" or "full set"
>
> Update `session.json` `variants` array to reflect which variants were actually generated.

### Template: `<model>_async.py`

```python
#!/usr/bin/env python3
# Copyright (C) 2018- DEEPX Ltd. All rights reserved.
"""
<ModelDisplay> Asynchronous Inference Example - DX-APP v3.0.0

Usage:
    python <model>_async.py --model model.dxnn --video input.mp4
"""

import sys
from pathlib import Path

# Dynamic root finder (standalone, no PYTHONPATH). Resolves the shared `common`
# package from ANY location: src/python_example/<task>/<family>/<variant>/, dx-agent-dev/
# <session>/, AND when relocated outside dx_app (e.g. a showcase dir at the suite
# root — then it falls back to <suite>/dx-runtime/dx_app/src/python_example).
# NEVER use static parent.parent — depth differs.
_module_dir = Path(__file__).parent
_current = Path(__file__).resolve().parent
# Portable: a vendored `common/` beside this app makes it fully self-contained — it
# runs even when copied OUTSIDE dx-all-suite (on any machine with the DEEPX runtime).
# Only if `common/` is not vendored do we fall back to dx_app's src/python_example
# (in-place dev / not-yet-vendored), searching ancestors incl. a suite-root hop.
if (_current / 'common').is_dir():
    _v3_dir = _current
else:
    _v3_dir = None
    for _a in [_current, *_current.parents]:
        for _cand in (_a / 'src' / 'python_example',
                      _a / 'dx-runtime' / 'dx_app' / 'src' / 'python_example'):
            if (_cand / 'common').exists():
                _v3_dir = _cand
                break
        if _v3_dir is not None:
            break
for _path in [str(_v3_dir), str(_module_dir)]:
    if _path not in sys.path:
        sys.path.insert(0, _path)

from factory import <ModelClass>Factory
from common.runner import AsyncRunner, parse_common_args


def parse_args():
    return parse_common_args("<ModelDisplay> Async Inference")


def main():
    args = parse_args()
    factory = <ModelClass>Factory()
    runner = AsyncRunner(factory)
    runner.run(args)


if __name__ == "__main__":
    main()
```

## Step 9: Create Sync C++ Postprocess Variant (OPTIONAL — only when user requests)

### Template: `<model>_sync_cpp_postprocess.py`

```python
#!/usr/bin/env python3
# Copyright (C) 2018- DEEPX Ltd. All rights reserved.
"""
<ModelDisplay> Synchronous Inference (C++ Postprocess) - DX-APP v3.0.0

Usage:
    python <model>_sync_cpp_postprocess.py --model model.dxnn --image input.jpg
"""

import sys
from pathlib import Path

# Dynamic root finder (standalone, no PYTHONPATH). Resolves the shared `common`
# package from ANY location: src/python_example/<task>/<family>/<variant>/, dx-agent-dev/
# <session>/, AND when relocated outside dx_app (e.g. a showcase dir at the suite
# root — then it falls back to <suite>/dx-runtime/dx_app/src/python_example).
# NEVER use static parent.parent — depth differs.
_module_dir = Path(__file__).parent
_current = Path(__file__).resolve().parent
# Portable: a vendored `common/` beside this app makes it fully self-contained — it
# runs even when copied OUTSIDE dx-all-suite (on any machine with the DEEPX runtime).
# Only if `common/` is not vendored do we fall back to dx_app's src/python_example
# (in-place dev / not-yet-vendored), searching ancestors incl. a suite-root hop.
if (_current / 'common').is_dir():
    _v3_dir = _current
else:
    _v3_dir = None
    for _a in [_current, *_current.parents]:
        for _cand in (_a / 'src' / 'python_example',
                      _a / 'dx-runtime' / 'dx_app' / 'src' / 'python_example'):
            if (_cand / 'common').exists():
                _v3_dir = _cand
                break
        if _v3_dir is not None:
            break
for _path in [str(_v3_dir), str(_module_dir)]:
    if _path not in sys.path:
        sys.path.insert(0, _path)

from dx_postprocess import <CppPostProcess>
from dx_engine import InferenceOption
from common.utility import convert_cpp_detections
from factory import <ModelClass>Factory
from common.runner import SyncRunner, parse_common_args


def parse_args():
    return parse_common_args("<ModelDisplay> Sync Inference")


def main():
    args = parse_args()
    factory = <ModelClass>Factory()

    def on_engine_init(runner):
        input_w = runner.input_width
        input_h = runner.input_height
        use_ort = InferenceOption().get_use_ort()
        runner._cpp_postprocessor = <CppPostProcess>(
            input_w, input_h, 0.3, 0.45, use_ort
        )
        runner._cpp_convert_fn = convert_cpp_detections

    runner = SyncRunner(factory, on_engine_init=on_engine_init)
    runner.run(args)


if __name__ == "__main__":
    main()
```

**Note**: The `<CppPostProcess>` class name comes from `dx_postprocess` module.
Common bindings include: `YOLOv5PostProcess`, `YOLOv8PostProcess`,
`YOLOv10PostProcess`, `YOLOv11PostProcess`, `SSDPostProcess`, `NanoDetPostProcess`.
Check `src/bindings/python/dx_postprocess/postprocess_pybinding.cpp` for the full list of available bindings.

## Step 10: Create Async C++ Postprocess Variant (OPTIONAL — only when user requests)

### Template: `<model>_async_cpp_postprocess.py`

```python
#!/usr/bin/env python3
# Copyright (C) 2018- DEEPX Ltd. All rights reserved.
"""
<ModelDisplay> Asynchronous Inference (C++ Postprocess) - DX-APP v3.0.0

Usage:
    python <model>_async_cpp_postprocess.py --model model.dxnn --video input.mp4
"""

import sys
from pathlib import Path

# Dynamic root finder (standalone, no PYTHONPATH). Resolves the shared `common`
# package from ANY location: src/python_example/<task>/<family>/<variant>/, dx-agent-dev/
# <session>/, AND when relocated outside dx_app (e.g. a showcase dir at the suite
# root — then it falls back to <suite>/dx-runtime/dx_app/src/python_example).
# NEVER use static parent.parent — depth differs.
_module_dir = Path(__file__).parent
_current = Path(__file__).resolve().parent
# Portable: a vendored `common/` beside this app makes it fully self-contained — it
# runs even when copied OUTSIDE dx-all-suite (on any machine with the DEEPX runtime).
# Only if `common/` is not vendored do we fall back to dx_app's src/python_example
# (in-place dev / not-yet-vendored), searching ancestors incl. a suite-root hop.
if (_current / 'common').is_dir():
    _v3_dir = _current
else:
    _v3_dir = None
    for _a in [_current, *_current.parents]:
        for _cand in (_a / 'src' / 'python_example',
                      _a / 'dx-runtime' / 'dx_app' / 'src' / 'python_example'):
            if (_cand / 'common').exists():
                _v3_dir = _cand
                break
        if _v3_dir is not None:
            break
for _path in [str(_v3_dir), str(_module_dir)]:
    if _path not in sys.path:
        sys.path.insert(0, _path)

from dx_postprocess import <CppPostProcess>
from dx_engine import InferenceOption
from common.utility import convert_cpp_detections
from factory import <ModelClass>Factory
from common.runner import AsyncRunner, parse_common_args


def parse_args():
    return parse_common_args("<ModelDisplay> Async Inference")


def main():
    args = parse_args()
    factory = <ModelClass>Factory()

    def on_engine_init(runner):
        input_w = runner.input_width
        input_h = runner.input_height
        use_ort = InferenceOption().get_use_ort()
        runner._cpp_postprocessor = <CppPostProcess>(
            input_w, input_h, 0.3, 0.45, use_ort
        )
        runner._cpp_convert_fn = convert_cpp_detections

    runner = AsyncRunner(factory, on_engine_init=on_engine_init)
    runner.run(args)


if __name__ == "__main__":
    main()
```

## Step 11: Create config.json

In a `dx-agent-dev/` session this file sits next to the entry scripts.
In the source tree it belongs at `src/python_example/<task>/<family>/<variant>/config.json`.
Family factories read it with `common.variant_config.load_variant_config`.

### Detection models
```json
{
  "score_threshold": 0.25,
  "nms_threshold": 0.45
}
```

### Classification models
```json
{
  "top_k": 5
}
```

### Segmentation models
```json
{
  "score_threshold": 0.25,
  "mask_threshold": 0.5
}
```

### Restoration / Enhancement / SR
```json
{}
```

## Step 12: Validate

Run these checks in order:

```bash
# 1. Syntax check all Python files
for f in factory/<model>_factory.py <model>_sync.py <model>_async.py \
         <model>_sync_cpp_postprocess.py <model>_async_cpp_postprocess.py; do
    python -c "import py_compile; py_compile.compile('$f', doraise=True)" && echo "OK: $f"
done

# 2. JSON validation
python -c "import json; json.load(open('config.json')); print('OK: config.json')"

# 3. Factory import test — CRITICAL: run WITHOUT external PYTHONPATH to verify
#    the generated code sets up sys.path correctly (dynamic walker must resolve common.*)
#    WRONG: PYTHONPATH=../../ — this only adds dx_app/ not dx_app/src/python_example/
#    CORRECT: use --help which exercises the full import chain via the dynamic walker
python <model>_sync.py --help 2>&1 | grep -E "ImportError|ModuleNotFoundError|usage:" | head -5
# If ImportError/ModuleNotFoundError appears → the dynamic walker failed to find src/python_example/common
# If "usage:" appears → import chain resolved correctly

# 4. Postprocessor cross-check (CRITICAL — catches wrong postprocessor)
# Verify the factory uses the correct postprocessor for this model family.
# See the Registry Key → Python Postprocessor Class table in Step 5.
python -c "
import ast, json
# Read registry
with open('config/model_registry.json') as f:
    models = json.load(f)
match = [m for m in models if m['model_name'] == '<MODEL_NAME>']
if match:
    reg_key = match[0].get('postprocessor', '')
    print(f'Registry postprocessor key: {reg_key}')
# Read factory
tree = ast.parse(open('factory/<model>_factory.py').read())
for node in ast.walk(tree):
    if isinstance(node, ast.ImportFrom):
        for alias in node.names:
            if 'Postprocessor' in (alias.asname or alias.name):
                print(f'Factory uses: {alias.asname or alias.name}')
"

# 5. Smoke test (requires NPU + model file)
python <model>_sync.py --model /path/to/<model>.dxnn --image <TASK_SAMPLE_IMAGE> --no-display

# 6. Output accuracy check (CRITICAL — catches zero-detection bugs)
# After smoke test, verify detection count > 0 on known-good sample image.
# If the app supports --save-json, check the JSON output:
python -c "
import subprocess, sys
result = subprocess.run(
    ['python', '<model>_sync.py', '--model', '/path/to/<model>.dxnn',
     '--image', '<TASK_SAMPLE_IMAGE>', '--no-display', '--verbose'],
    capture_output=True, text=True, timeout=60
)
if result.returncode != 0:
    print(f'FAIL: exit code {result.returncode}')
    sys.exit(1)
# Check stdout for detection count
output = result.stdout + result.stderr
if 'detections: 0' in output.lower() or 'no objects detected' in output.lower():
    print('FAIL: Zero detections on known-good sample image')
    print('Check: postprocessor class, score_threshold, model output format')
    sys.exit(1)
print('PASS: Inference completed with detections')
"
```

### 7. Cross-validation with reference model (if available)

If a precompiled DXNN for the same model exists in `assets/models/` or an existing
verified example exists in `src/python_example/<task>/<family>/<variant>/`, run a differential
diagnosis to isolate app code vs compilation issues. See `dx-agent-app-validate.md` Level 5.5.

```bash
# Check if precompiled reference model exists
MODEL_NAME="<MODEL_NAME>"
DX_APP_ROOT="$(cd ../.. && pwd)"
REF_MODEL="${DX_APP_ROOT}/assets/models/${MODEL_NAME}.dxnn"

if [ -f "$REF_MODEL" ]; then
    echo "=== Cross-validation: Generated app with precompiled model ==="
    python <model>_sync.py --model "$REF_MODEL" \
        --image <TASK_SAMPLE_IMAGE> --no-display --verbose
    REF_RESULT=$?

    echo "=== Cross-validation: Generated app with new model ==="
    python <model>_sync.py --model /path/to/<model>.dxnn \
        --image <TASK_SAMPLE_IMAGE> --no-display --verbose
    NEW_RESULT=$?

    if [ $REF_RESULT -eq 0 ] && [ $NEW_RESULT -ne 0 ]; then
        echo "DIAGNOSIS: Compilation problem — precompiled model works, new model fails"
    elif [ $REF_RESULT -ne 0 ] && [ $NEW_RESULT -ne 0 ]; then
        echo "DIAGNOSIS: Generated app code problem — both models fail"
    elif [ $REF_RESULT -eq 0 ] && [ $NEW_RESULT -eq 0 ]; then
        echo "PASS: Both models work with generated app"
    fi
fi

# Check if existing verified example exists
TASK="<TASK>"
EXISTING_APP="${DX_APP_ROOT}/src/python_example/${TASK}/${MODEL_NAME}/${MODEL_NAME}_sync.py"
if [ -f "$EXISTING_APP" ] && [ -f "$REF_MODEL" ]; then
    echo "=== Cross-validation: Existing app with new model ==="
    python "$EXISTING_APP" --model /path/to/<model>.dxnn \
        --image <TASK_SAMPLE_IMAGE> --no-display --verbose
    EXISTING_RESULT=$?

    if [ $EXISTING_RESULT -ne 0 ]; then
        echo "DIAGNOSIS: Compilation-level problem — existing verified app also fails"
    fi
fi
```

**Decision tree**: See `dx-agent-app-validate.md` Level 5.5 Differential Diagnosis Decision Matrix.

### Task-Aware Sample Image for Smoke Test

Select the sample image based on the model's AI task:

| Task | Sample Image Path |
|---|---|
| object_detection | `../../sample/img/sample_dog.jpg` |
| face_detection | `../../sample/img/sample_face.jpg` |
| pose_estimation | `../../sample/img/sample_people.jpg` |
| hand_landmark | `../../sample/img/sample_hand.jpg` |
| obb_detection | `../../sample/dota8_test/P0177.png` |
| instance_segmentation, semantic_segmentation | `../../sample/img/sample_street.jpg` |
| classification | `../../sample/coco/0.jpeg` |
| super_resolution | `../../sample/img/sample_lowres275x150.png` (espcn-x2/x3/x4_17x17), `../../sample/img/sample_lowres165x90.png` (realesrgan-x2/x4/x8_192x192) |
| image_enhancement | `../../sample/img/sample_lowlight.jpg` |
| image_denoising | `../../sample/img/sample_denoising.jpg` |
| depth_estimation | `../../sample/img/sample_street.jpg` |
| embedding | `../../sample/img/sample_face.jpg` |

**MUST** use these task-matched images instead of generic `test.jpg` or `input.jpg`.

### Import Pattern for Session Directory (CRITICAL — Common Agent Bug)

Generated code runs from `dx-agent-dev/<session_id>/`, NOT from the dx_app source tree.
The following import patterns are **PROHIBITED** in generated code:

```python
# WRONG — in-tree path doesn't exist in session dir
from src.python_example.common.base import IDetectionFactory
from src.python_example.object_detection.yolo26n.factory import Yolo26nFactory

# WRONG — absolute path import from source tree
from dx_runtime.dx_app.src.python_example.common.base import IDetectionFactory
import src.python_example.common.postprocessors as pp
```

**Correct pattern** — factory is LOCAL to the session directory:

```python
# CORRECT — relative import within session dir
from factory.yolo26n_factory import Yolo26nFactory
from factory import Yolo26nFactory  # via factory/__init__.py

# CORRECT — base class defined locally in factory/base.py
from factory.base import IFactory
```

**Rule:** The base class (`IFactory`) MUST be defined in
`factory/base.py` within the session directory. Copy the minimal 5-method interface
(create_preprocessor, create_postprocessor, create_visualizer, get_model_name, get_task_type)
from the source tree into this local file. Never import from the source tree path.

**factory/base.py template:**
```python
"""Base factory interface for DXNN inference apps."""
from abc import ABC, abstractmethod


class IFactory(ABC):
    @abstractmethod
    def create_preprocessor(self):
        """Create and return the preprocessor for this model."""
        pass

    @abstractmethod
    def create_postprocessor(self):
        """Create and return the postprocessor for this model."""
        pass

    @abstractmethod
    def create_visualizer(self):
        """Create and return the visualizer for this model's output."""
        pass

    @abstractmethod
    def get_model_name(self) -> str:
        """Return the model name, its variant (e.g., 'yolo26-n_640x640')."""
        pass

    @abstractmethod
    def get_task_type(self) -> str:
        """Return the AI task type (e.g., 'object_detection')."""
        pass
```

## File Creation Checklist

Before declaring the app complete, verify all files exist:

- [ ] `src/python_example/<task>/<family>/__init__.py`
- [ ] `src/python_example/<task>/<family>/<variant>/factory/__init__.py`
- [ ] `src/python_example/<task>/<family>/<variant>/factory/<variant>_factory.py`
- [ ] `src/python_example/<task>/<family>/<variant>/config.json`
- [ ] `src/python_example/<task>/<family>/<variant>/<variant>_sync.py`
- [ ] `src/python_example/<task>/<family>/<variant>/<variant>_async.py`
- [ ] `src/python_example/<task>/<family>/<variant>/<variant>_sync_cpp_postprocess.py` (if applicable)
- [ ] `src/python_example/<task>/<family>/<variant>/<variant>_async_cpp_postprocess.py` (if applicable)
- [ ] `setup.sh` — environment setup script (**MUST** detect/activate venv — see setup.sh template below)
- [ ] `run.sh` — one-command inference launcher (**MUST** use real model + sample image paths — see run.sh template below)
- [ ] `session.log` — actual command output with structured blocks (see session.log template below)
- [ ] `session.json` — build metadata (**REQUIRED** — see session.json template at top of this skill doc)

  > **REC-T4 (iter-15) — session.json is MANDATORY for ALL tools including claude_code.**
  > The agent skipping session.json is the most common source of `test_session_json_exists` failures.
  > Write it BEFORE declaring DONE. Use this exact JSON structure:
  >
  > ⚠️ **`session.txt` is NOT `session.json`.** Both files may exist, but only `session.json` (a
  > JSON-formatted file) satisfies the `test_session_json_exists` requirement. Writing `session.txt`
  > instead of `session.json` is the most common mistake — the file MUST be named exactly `session.json`.
  >
  > ```json
  > {
  >   "session_id": "<YYYYMMDD-HHMMSS>_<agent>_<model>_inference",
  >   "created_at": "<ISO 8601 local timezone, e.g. 2026-04-30T08:20:54+09:00>",
  >   "model": "<model_name, e.g. yolo26n>",
  >   "task": "<task_type, e.g. object_detection>",
  >   "variants": ["sync"],
  >   "compiler_session": "dx-compiler/dx-agent-dev/<compiler_session_id>",
  >   "agent": "<copilot | cursor | claude | opencode>",
  >   "status": "complete",
  >   "notes": ""
  > }
  > ```
  >
  > **STOP before DONE if session.json is absent — the test harness WILL catch this.**
  >
  > **REC-V2 (iter-17) — opencode session.json regression HARD GATE**:
  > opencode iter-17 did NOT produce `session.json` in the app session, causing
  > `test_session_json_exists` to FAIL. To guarantee session.json is written,
  > opencode agents MUST execute this Python snippet explicitly in the app session:
  >
  > ```python
  > import json
  > from datetime import datetime
  > from pathlib import Path
  >
  > # ⛔ BLOCKING GATE — write session.json BEFORE emitting [DX-AGENT-DEV: DONE]
  > session_json = {
  >     "session_id": SESSION_ID,   # e.g. "20260430-101324_opencode_yolo26n_inference"
  >     "created_at": datetime.now().strftime("%Y-%m-%dT%H:%M:%S+09:00"),
  >     "model": "yolo26n",
  >     "task": "object_detection",
  >     "variants": ["sync"],
  >     "compiler_session": "dx-compiler/dx-agent-dev/<compiler_session_id>",
  >     "agent": "opencode",
  >     "status": "complete",
  >     "notes": "",
  > }
  > (Path(APP_SESSION_DIR) / "session.json").write_text(
  >     json.dumps(session_json, indent=2, ensure_ascii=False)
  > )
  > print("session.json written —", APP_SESSION_DIR)
  > ```
  >
  > **Do NOT proceed to DONE without verifying `session.json` exists in the app session dir.**
- [ ] `config.json` — inference thresholds / model config for the app session (**REQUIRED**)

## session.log Template (MANDATORY)

> **R23**: session.log must have a structured header and named phase blocks. Reference: opencode session `224919` (58 lines, all phases logged).

```bash
# ── session.log init (write before any other command) ──────────────────────
SESSION_ID="<YYYYMMDD-HHMMSS>_<agent>_<model>_<task>"
echo "===== SESSION LOG: ${SESSION_ID} =====" > session.log
echo "Date: $(date)" >> session.log
echo "" >> session.log

# After sanity check:
echo "--- sanity_check ---" >> session.log
echo "$ bash dx-runtime/scripts/sanity_check.sh --dx_rt" >> session.log
<paste actual output> >> session.log
echo "RESULT: PASS" >> session.log
echo "" >> session.log

# After inference run:
echo "--- inference ---" >> session.log
echo "$ python <model>_sync.py --input bus.jpg" >> session.log
<paste actual output (FPS, latency, detections)> >> session.log
echo "RESULT: PASS  (<N> FPS, <M> ms NPU)" >> session.log
echo "" >> session.log

# Artifacts listing:
echo "--- artifacts ---" >> session.log
ls -lh . >> session.log
echo "RESULT: PASS" >> session.log
```

**session.log MUST contain**:
- A `===== SESSION LOG: <session_id> =====` header
- Named blocks: `sanity_check`, `inference`, `artifacts`
- Each block ends with `RESULT: PASS` or `RESULT: FAIL`
- Actual command output (NOT hand-written summaries)

## setup.sh Template (MANDATORY)

> **PEP 668 PROHIBITION (Ubuntu 24.04+)**: NEVER use bare `pip install` without
> a virtual environment in `setup.sh`. Ubuntu 24.04+ blocks system-wide pip installs
> with "externally-managed-environment" error. The template below handles venv
> detection/creation — follow it EXACTLY. Using `--break-system-packages` is PROHIBITED.

> **CRITICAL**: `setup.sh` must be runnable standalone. A user must be able to `cd` into
> the session directory and run `./setup.sh` without manually activating any venv first.
> Failure to include venv detection causes NumPy/OpenCV version conflicts on the host system.

```bash
#!/bin/bash
# Environment setup for <ModelDisplay> <TaskType> app
# Generated by DX Agent-Driven Dev

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# --- 1. Virtual environment detection & activation ---
# Search upward for the dx-runtime shared venv (preferred). The venv may be a direct
# child of an ancestor (dx-agent-dev layout) OR live under a dx-runtime/ sibling
# (relocated-showcase layout: $ancestor/dx-runtime/venv-dx-runtime) — check BOTH so a
# moved app still finds it instead of silently building a fresh, dx_engine-less venv.
RUNTIME_VENV=""
_search="$SCRIPT_DIR"
for _i in 1 2 3 4 5 6; do
    _search="$(dirname "$_search")"
    if [ -d "$_search/venv-dx-runtime" ]; then
        RUNTIME_VENV="$_search/venv-dx-runtime"; break
    fi
    if [ -d "$_search/dx-runtime/venv-dx-runtime" ]; then
        RUNTIME_VENV="$_search/dx-runtime/venv-dx-runtime"; break
    fi
done

LOCAL_VENV="$SCRIPT_DIR/.venv"

if [ -n "$RUNTIME_VENV" ] && [ -d "$RUNTIME_VENV" ]; then
    echo "[INFO] Activating dx-runtime venv: $RUNTIME_VENV"
    source "$RUNTIME_VENV/bin/activate"
elif [ -d "$LOCAL_VENV" ]; then
    echo "[INFO] Activating local venv: $LOCAL_VENV"
    source "$LOCAL_VENV/bin/activate"
else
    echo "[INFO] Creating local venv at $LOCAL_VENV ..."
    python3 -m venv "$LOCAL_VENV"
    source "$LOCAL_VENV/bin/activate"
    pip install --upgrade pip
    # Bridge dx_engine from the shared dx-runtime venv into this local venv so
    # `import dx_engine` works WITHOUT rebuilding it here (the relocated-showcase
    # FATAL otherwise). Locate venv-dx-runtime under a dx-runtime/ ancestor.
    _rtsp=""; _d="$SCRIPT_DIR"
    while [ "$_d" != / ]; do
        for _cand in "$_d/dx-runtime/venv-dx-runtime" "$_d/venv-dx-runtime"; do
            _sp="$(ls -d "$_cand"/lib/python*/site-packages 2>/dev/null | head -1)"
            if [ -n "$_sp" ] && [ -d "$_sp/dx_engine" ]; then _rtsp="$_sp"; break; fi
        done
        [ -n "$_rtsp" ] && break; _d="$(dirname "$_d")"
    done
    _venvsp="$(ls -d "$LOCAL_VENV"/lib/python*/site-packages | head -1)"
    if [ -n "$_rtsp" ] && [ -n "$_venvsp" ]; then
        echo "$_rtsp" > "$_venvsp/dx_runtime_bridge.pth"
        echo "[INFO] bridged dx_engine: $_rtsp"
    fi
fi

# --- 2. Install dependencies ---
# OpenCV policy (HARD GATE): always install opencv-python (GUI-enabled).
# NEVER install opencv-python-headless — it has no highgui, so imshow/namedWindow
# (on-screen --display and live --camera windows) silently break. If a headless
# build is already present, remove it first so the GUI build takes precedence.
pip uninstall -y opencv-python-headless >/dev/null 2>&1 || true
pip install opencv-python numpy

# --- 2b. Vendor the shared framework so the app is PORTABLE (HARD GATE) ---
# Copy dx_app's `common` package into ./common so the app folder is fully
# self-contained and runs even when copied OUTSIDE dx-all-suite (the entry's
# path walker prefers a vendored ./common). Done here (while the suite is
# reachable) so distribution = copy the folder; on a foreign machine ./common
# is already present and this step is skipped.
if [ ! -d "$SCRIPT_DIR/common" ]; then
    _vsrc=""; _vd="$SCRIPT_DIR"
    while [ "$_vd" != / ]; do
        if [ -d "$_vd/src/python_example/common" ]; then _vsrc="$_vd/src/python_example/common"; break; fi
        if [ -d "$_vd/dx-runtime/dx_app/src/python_example/common" ]; then _vsrc="$_vd/dx-runtime/dx_app/src/python_example/common"; break; fi
        _vd="$(dirname "$_vd")"
    done
    if [ -n "$_vsrc" ]; then
        echo "[setup] vendoring framework: $_vsrc -> ./common"
        cp -r "$_vsrc" "$SCRIPT_DIR/common"
        find "$SCRIPT_DIR/common" -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true
    else
        echo "[setup] WARN: ./common absent and dx_app framework not found — 'common' imports may fail."
    fi
fi

# --- 3. Verify dx_engine ---
if ! python -c "import dx_engine" 2>/dev/null; then
    echo "[FATAL] dx_engine not available in the active venv."
    echo "  This usually means venv-dx-runtime was not found and a new local venv was created."
    echo "  Fix: cd $(cd "$SCRIPT_DIR/../.." && pwd) && ./install.sh && ./build.sh"
    echo "  Then re-run: bash setup.sh"
    exit 1
fi
echo "[OK] dx_engine available"

echo "[INFO] Setup complete. Run: bash run.sh"
```

**Customization rules:**
- Adjust `pip install` line to include model-specific dependencies if needed
- The 6-level upward search covers both `dx-agent-dev/<session>/` (3 levels up)
  and `src/python_example/<task>/<family>/<variant>/` (6 levels up) paths
- NEVER remove or skip the venv detection/creation section (Section 1). This is non-negotiable.
- NEVER use bare `pip install` outside the venv — PEP 668 will block it on Ubuntu 24.04+.
- NEVER use `--break-system-packages` flag — it corrupts the system Python.
- **OpenCV (HARD GATE)**: depend on `opencv-python`, NEVER `opencv-python-headless`.
  Keep the `pip uninstall -y opencv-python-headless` line above — every generated
  app must ship a GUI-capable OpenCV so `--display` and live `--camera` windows work.
  This applies to ALL dx_app apps, not just GUI demos.
- **dx_engine bridge (HARD GATE)**: when a LOCAL venv is created, the template writes
  `dx_runtime_bridge.pth` into its site-packages pointing at the shared
  `dx-runtime/venv-dx-runtime` site-packages, and the venv search also checks
  `$ancestor/dx-runtime/venv-dx-runtime` (relocated-showcase layout). NEVER ship a
  local-venv setup.sh that only FATALs on missing `dx_engine` — a relocated showcase
  must self-bridge, not require a rebuild (the stretching `ModuleNotFoundError` regression).

## run.sh Template (MANDATORY)

> **CRITICAL**: `run.sh` must include **real, working paths** — never `/path/to/` placeholders.
> The model and image paths must be relative from the session directory.

```bash
#!/bin/bash
# One-command inference launcher for <ModelDisplay> <TaskType>
# Generated by DX Agent-Driven Dev

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# --- Auto-detect suite root (for cross-project references) ---
SUITE_ROOT="$SCRIPT_DIR"
while [ "$SUITE_ROOT" != "/" ]; do
    if [ -d "$SUITE_ROOT/dx-runtime" ] && [ -d "$SUITE_ROOT/dx-compiler" ]; then
        break
    fi
    SUITE_ROOT="$(dirname "$SUITE_ROOT")"
done
if [ "$SUITE_ROOT" = "/" ]; then
    echo "WARNING: Cannot find dx-all-suite root (expected dx-runtime/ and dx-compiler/ siblings)"
fi

# --- Activate venv (relocatable; do NOT re-run setup.sh here) ---
# Prefer a local session venv (from setup.sh), else the shared dx-runtime venv
# (already has dx_engine + GUI opencv-python). This keeps the app runnable even
# when moved out of dx-agent-dev/ (e.g. into a showcase dir).
RUNTIME_DIR="$SUITE_ROOT/dx-runtime"
if [ -d "$SCRIPT_DIR/venv" ]; then
    source "$SCRIPT_DIR/venv/bin/activate"
elif [ -d "$SCRIPT_DIR/.venv" ]; then
    source "$SCRIPT_DIR/.venv/bin/activate"
elif [ -x "$RUNTIME_DIR/venv-dx-runtime/bin/python" ]; then
    source "$RUNTIME_DIR/venv-dx-runtime/bin/activate"
else
    echo "[WARN] no venv found — run 'bash setup.sh' first if imports fail"
fi

# --- Model resolution (CANONICAL — copy this candidate list verbatim) ---
# The .dxnn lives at $RUNTIME_DIR/dx_app/assets/models (a DESCENDANT of SUITE_ROOT, so
# ALWAYS resolvable once SUITE_ROOT is found). Candidates in order: explicit DXNN_MODEL
# env → bundled WITH this app → the suite dx_app assets (+ optional versioned subdirs).
# >>> Do NOT compute a `DX_APP_ROOT` by walking UP for a dir containing `assets/models`:
#     dx_app is NOT an ancestor of a relocated app/showcase dir, so that walk yields ""
#     and `${DX_APP_ROOT:-}/assets/models/...` collapses to an unresolvable `/assets/...`.
MODEL_NAME="<model>.dxnn"
MODEL="${DXNN_MODEL:-}"
if [ -z "$MODEL" ]; then
    for _c in "$SCRIPT_DIR/$MODEL_NAME" \
              "$RUNTIME_DIR/dx_app/assets/models/$MODEL_NAME" \
              "$RUNTIME_DIR/dx_app/assets/models"/models-*/"$MODEL_NAME"; do
        if [ -f "$_c" ]; then MODEL="$_c"; break; fi
    done
fi
if [ -z "$MODEL" ] || [ ! -f "$MODEL" ]; then
    echo "[ERROR] $MODEL_NAME not found." >&2
    echo "  searched: ./ and \$SUITE_ROOT/dx-runtime/dx_app/assets/models[/models-*]" >&2
    echo "  -> Set:      DXNN_MODEL=/path/to/$MODEL_NAME bash run.sh" >&2
    echo "  -> Or fetch: (cd \"\$SUITE_ROOT/dx-runtime/dx_app\" && ./setup.sh)" >&2
    exit 1
fi

# Sample input: prefer media bundled WITH this app (sample/), else dx_app's sample.
# Bundling the demo input under sample/ keeps the app self-contained when relocated.
if [ -f "$SCRIPT_DIR/sample/<TASK_SAMPLE_IMAGE>" ]; then
    DEFAULT_IMAGE="$SCRIPT_DIR/sample/<TASK_SAMPLE_IMAGE>"
else
    DEFAULT_IMAGE="$RUNTIME_DIR/dx_app/sample/img/<TASK_SAMPLE_IMAGE>"
fi

echo "[INFO] Model: $MODEL"

# --- Standalone PYTHONPATH (backup for dynamic walker) ---
# The _sync.py uses a dynamic walker to find src/python_example, but set PYTHONPATH
# here as a belt-and-suspenders guarantee for standalone execution.
_v3_search="$SCRIPT_DIR"
while [ "$_v3_search" != "/" ]; do
    if [ -d "$_v3_search/src/python_example/common" ]; then
        export PYTHONPATH="$_v3_search/src/python_example${PYTHONPATH:+:$PYTHONPATH}"
        break
    fi
    _v3_search="$(dirname "$_v3_search")"
done

# --- Run inference ---
# Adjust the command below based on user's input source and output mode choices:
#   Input:  --image <path> | --video <path> | --camera <id> | --rtsp <url>
#   Output: (default: --display) | --no-display | --save --save-dir "$SCRIPT_DIR/output"
python "$SCRIPT_DIR/<model>_sync.py" --model "$MODEL" --image "$DEFAULT_IMAGE" --no-display
```

**Customization rules (MANDATORY — adapt to user's input/output decisions):**
- **Image input** (default): `--image <path>` with task-appropriate sample
- **Video input**: Change to `--video ../../assets/videos/<sample>.mp4` and consider using `_async.py`
- **Camera input**: Change to `--camera 0` and use `_async.py`
- **RTSP input**: Change to `--rtsp <url>` and use `_async.py`
- **Display output**: Remove `--no-display` (display is the default)
- **Save output**: Add `--save --save-dir "$SCRIPT_DIR/output"` — session-anchored, NOT bare `./output` (cwd-dependent) and NOT the framework default `dx_app/artifacts/`, so the annotated output lands inside the app/session dir
- **Headless output**: Keep `--no-display`

**Relocatable run.sh (HARD GATE):** every generated `run.sh` MUST be runnable even
after the app is moved out of `dx-agent-dev/` (e.g. into a showcase dir). Keep all
four guarantees from the template above:
1. **venv fallback** — local `venv`/`.venv` → shared `dx-runtime/venv-dx-runtime` →
   warn. NEVER `source setup.sh` to activate (it re-runs install).
2. **model-existence guard** — fail early with a clear download hint if the `.dxnn`
   is missing, instead of a cryptic runtime error.
3. **bundled-sample-first** — if a demo media file is bundled under `sample/`, prefer
   it; otherwise fall back to `dx_app`'s sample. When the app ships its own demo input,
   place it under the app's `sample/` so the demo is self-contained.
4. **session-anchored save-dir** — when saving annotated output, ALWAYS pass
   `--save-dir "$SCRIPT_DIR/output"` (NOT bare `./output`, NOT the framework default
   `dx_app/artifacts/`). The output must land inside the app/session dir so it is a
   self-contained deliverable, not leak into `dx_app/artifacts/` (Output Isolation).
- Replace `<TASK_SAMPLE_IMAGE>` with the actual sample image from the Task-Aware table
- If the model exists in `assets/models/`, use that as `DEFAULT_MODEL`
- If using a dx-compiler output, compute the relative path from the session directory
- **Model path: derive from `SUITE_ROOT`, NEVER ancestor-walk for `DX_APP_ROOT`.** The
  model lives at `$SUITE_ROOT/dx-runtime/dx_app/assets/models/<model>.dxnn`
  (`$RUNTIME_DIR/dx_app/...`), which is a DESCENDANT of the suite root — NOT an ancestor
  of a relocated app/showcase dir. A separate "walk up looking for a dir containing
  `assets/models`" loop FAILS for showcase dirs (dx_app is not on the parent chain) and
  `${DX_APP_ROOT:-}/assets/models/...` then collapses to an unresolvable
  `/assets/models/...`. This is the squat model-not-found regression — `verify` fails a
  `run.sh` that uses an empty-default `${VAR:-}` in an `assets/models` path. Copy the
  canonical "Model resolution" block from the run.sh template verbatim; do not invent a
  richer multi-candidate search built on an ancestor-walked `DX_APP_ROOT`.

  ```bash
  # WRONG — ancestor-walk for DX_APP_ROOT (dx_app is NOT a parent of a showcase dir):
  DX_APP_ROOT=""; d="$SCRIPT_DIR"
  for _ in $(seq 1 8); do
      [ -d "$d/assets/models" ] && { DX_APP_ROOT="$d"; break; }; d="$(dirname "$d")"
  done
  MODEL="${DX_APP_ROOT:-}/assets/models/$MODEL_NAME"   # → "/assets/models/..." when unset

  # RIGHT — SUITE_ROOT-derived (always resolvable), bundled-first:
  for _c in "$SCRIPT_DIR/$MODEL_NAME" "$RUNTIME_DIR/dx_app/assets/models/$MODEL_NAME"; do
      [ -f "$_c" ] && { MODEL="$_c"; break; }
  done
  ```

## Substitution Reference

When using templates, replace these placeholders:

| Placeholder | Example | Description |
|---|---|---|
| `<model>` | `yolo26n` | Lowercase app name for file and class names (not a registry key) |
| `<MODEL_NAME>` | `yolov8-n_640x640` | Model name for registry lookup: the variant (`.dxnn` stem) |
| `<ModelClass>` | `Yolov8` | PascalCase for class name |
| `<ModelDisplay>` | `YOLOv8n` | Display name for docstrings |
| `<TASK>` | `object_detection` | Task directory name |
| `<IFactoryInterface>` | `IDetectionFactory` | Factory interface class |
| `<Preprocessor>` | `LetterboxPreprocessor` | Preprocessor class |
| `<Postprocessor>` | `YOLOv8Postprocessor` | Postprocessor class |
| `<Visualizer>` | `DetectionVisualizer` | Visualizer class |
| `<CppPostProcess>` | `YOLOv8PostProcess` | C++ pybind11 class |
| `<task_type>` | `object_detection` | Task type string |

## Run Commands

> **RULE**: Never use `/path/to/<model>.dxnn` or generic `test.jpg` / `input.jpg` in
> generated run commands, README examples, or run.sh scripts. Always use **real relative
> paths** from the session directory.

### Model Path Resolution (MANDATORY)

When generating run commands, resolve the model path in this priority order:

1. **Precompiled model in assets**: `../../assets/models/<model>.dxnn` — check if it exists
2. **dx-compiler session output**: `$SUITE_ROOT/dx-compiler/dx-agent-dev/<session>/<model>.dxnn`
3. **User-provided path**: If the user specified a model location, use that

If the model file cannot be located, use the precompiled assets path as the default
and note in the README that the user may need to adjust the path.

> **R46 — Do NOT copy `.dxnn` to the app session directory**:
> The compiled `.dxnn` file belongs in `dx-compiler/dx-agent-dev/<compiler_session>/`.
> Reference it via a relative path from `run.sh` / `yolo26n_sync.py` — do NOT copy it
> into `dx_app/dx-agent-dev/<app_session>/`. Copying wastes 6–7 MB and blurs the
> dual-session boundary. Use path #2 above (`$SUITE_ROOT/dx-compiler/…/<model>.dxnn`)
> or store the path in `config.json` and read it at runtime.

### Example Run Commands (with real paths)

```bash
# Sync with image (object_detection example)
python <model>_sync.py --model ../../assets/models/<model>.dxnn \
    --image ../../sample/img/sample_dog.jpg

# Async with video
python <model>_async.py --model ../../assets/models/<model>.dxnn \
    --video ../../assets/videos/dogs.mp4

# Async with camera
python <model>_async.py --model ../../assets/models/<model>.dxnn --camera 0

# Sync C++ postprocess, no display, save output
python <model>_sync_cpp_postprocess.py --model ../../assets/models/<model>.dxnn \
    --image ../../sample/img/sample_dog.jpg --no-display --save

# Benchmark: async, no display, 3 loops
python <model>_async_cpp_postprocess.py --model ../../assets/models/<model>.dxnn \
    --video ../../assets/videos/dogs.mp4 --no-display --loop 3 --verbose
```

**Note**: Replace `sample_dog.jpg` with the task-appropriate sample image from the
Task-Aware Sample Image table (Step 12).
