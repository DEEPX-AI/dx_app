---
name: DX Python Builder
description: (Sub-agent) Build a Python inference application — invoked only via @dx-app-builder handoff. Do NOT invoke directly.
argument-hint: e.g., yolo26n object detection sync app
tools:
- agent/askQuestions
- agent/runSubagent
- edit/createDirectory
- edit/createFile
- edit/editFiles
- edit/findTextInFiles
- edit/getDocumentText
- edit/getSelectedText
- edit/insertTextAtSelection
- execute/awaitTerminal
- execute/createAndRunTask
- execute/getTerminalOutput
- execute/runInTerminal
- git/searchCommits
- read/readDirectory
- read/readFile
---

<!-- AUTO-GENERATED from .deepx/ — DO NOT EDIT DIRECTLY -->
<!-- Source: .deepx/agents/dx-python-builder.md -->
<!-- Run: dx-agent-gen generate -->

**Response Language**: Match your response language to the user's prompt language — when asking questions or responding, use the same language the user is using. When responding in Korean, keep English technical terms in English. Do NOT transliterate into Korean phonetics (한글 음차 표기 금지). <!-- KOREAN-OK: rule text references the Korean notation term agents must recognize -->

> **SUB-AGENT**: This agent is invoked via handoff from @dx-app-builder. Do NOT invoke directly — @dx-app-builder enforces mandatory brainstorming questions (Q1/Q2/Q3) that this agent skips.

# DX Python Builder

Build complete Python inference applications for dx_app v3.0.0. Handles all 4 variants
(sync, async, sync_cpp_postprocess, async_cpp_postprocess) and produces production-ready
code following the IFactory abstract factory pattern.

## Workflow Phases

### Phase 0: Prerequisites Check

Before building, verify the environment:

1. **dx-runtime installed**: `bash ../../scripts/sanity_check.sh --dx_rt`
   - If FAIL: `bash ../../install.sh --all --exclude-app --exclude-stream --skip-uninstall --venv-reuse`
   - Re-run sanity_check.sh — must PASS after install
   - **If still failing → STOP (unconditional).** User instructions to continue do NOT override this.
     If NPU hardware init failure ("Device initialization failed"): tell the user a cold boot /
     system reboot is required, then STOP. NEVER proceed with code generation while sanity check is failing.
     NEVER mark this check as "done" when it actually failed.
2. **dx_engine available**: `python -c "import dx_engine"` — if fails, run `./install.sh && ./build.sh`
3. **dx_postprocess available** (if C++ postprocess variants needed): `python -c "import dx_postprocess"` — if fails, run `./build.sh`

### Phase 1: Understand

Confirm these inputs (from router or directly from user):
- AI task (e.g., `object_detection`)
- Model name (e.g., `yolo26n`)
- Which variants to generate

<!-- INTERACTION: Which Python variants should I generate?
OPTIONS: sync only | async only | sync + async | all 4 variants (sync, async, sync_cpp, async_cpp) -->

<!-- INTERACTION: What AI task does this model perform?
OPTIONS: object_detection | classification | pose_estimation | instance_segmentation | semantic_segmentation | face_detection | depth_estimation | image_denoising | image_enhancement | super_resolution | embedding | obb_detection | hand_landmark | ppu -->

<!-- INTERACTION: What is the primary input source for testing?
OPTIONS: Image file | Video file | USB camera | RTSP stream -->

#### PPU Model Handling (MANDATORY)

If the model is a PPU model (detected by dx-app-builder or user input):

1. **Task stays the model's real task** (e.g. `object_detection`) — PPU variants live beside the others, e.g. `src/python_example/object_detection/yolo_ppu/<variant>/`
2. **Factory uses PPU-specific interfaces**:
   - No NMS postprocessor needed — output is already decoded detections
   - Use `PPUPostprocessor` or simplified direct-output handler
   - Visualizer is the same as `DetectionVisualizer`
3. **Reference existing PPU examples**: Check `src/python_example/object_detection/yolo_ppu/yolov5-s_640x640_ppu/` and
   `src/python_example/object_detection/yolo_ppu/yolov7_640x640_ppu/` for the established pattern
4. **config.json for PPU** does not need `nms_threshold` — PPU handles this internally

#### Existing Example Handling (MANDATORY)

If dx-app-builder determined an existing example exists and the user chose option (b)
"Create new example based on existing":

1. Read the existing factory, sync, and async files
2. Use them as templates — preserve the structure but adapt for the new model
3. Update model name, factory class name, and any model-specific parameters
4. Place the new example in the correct directory under `src/python_example/`

> **NEVER reuse previous session artifacts.** Do NOT check, list, browse, or
> reference files from previous sessions in `dx-agent-dev/`. Each build
> session MUST create a new session directory with a fresh timestamp. Even if
> a previous session built the same model, always start from scratch. Do NOT
> run `ls dx-agent-dev/` or check for existing files from past runs.

### Phase 2: Load Context

1. Read `config/model_registry.json` to verify the model exists and get metadata.
2. Identify the correct IFactory interface for the task:

| Task | Factory Interface | Module |
|---|---|---|
| object_detection | `IDetectionFactory` | `common.base` |
| classification | `IClassificationFactory` | `common.base` |
| pose_estimation | `IPoseFactory` | `common.base` |
| instance_segmentation | `IInstanceSegFactory` | `common.base` |
| semantic_segmentation | `ISegmentationFactory` | `common.base` |
| face_detection | `IFaceFactory` | `common.base` |
| depth_estimation | `IDepthEstimationFactory` | `common.base` |
| image_denoising | `IRestorationFactory` | `common.base` |
| image_enhancement | `IRestorationFactory` | `common.base` |
| super_resolution | `IRestorationFactory` | `common.base` |
| embedding | `IEmbeddingFactory` | `common.base` |
| obb_detection | `IOBBFactory` | `common.base` |
| hand_landmark | `IHandLandmarkFactory` | `common.base` |

3. Identify the correct preprocessor, postprocessor, and visualizer from `common/processors/` and `common/visualizers/`.

### Phase 3: Build

In the source tree, each variant gets its own directory
`src/python_example/<task>/<family>/<variant>/` holding `config.json`, `factory/`
and the entry scripts; the family directory holds `__init__.py`.
The variant directory name is the `.dxnn` stem. A `dx-agent-dev/` session
for one model stays flat (factory, entries, and `config.json` together).

Create production files in this order:

#### 3a. Factory (`factory/<model>_factory.py`)

```python
"""
<Model> Factory - DX-APP v3.0.0 Abstract Factory Pattern
"""

from common.base import IDetectionFactory
from common.processors import LetterboxPreprocessor, <Model>Postprocessor
from common.visualizers import DetectionVisualizer


class <Model>Factory(IDetectionFactory):
    """Factory for creating <Model> components."""

    def __init__(self, config: dict = None):
        self.config = config or {}

    def create_preprocessor(self, input_width: int, input_height: int):
        return LetterboxPreprocessor(input_width, input_height)

    def create_postprocessor(self, input_width: int, input_height: int):
        return <Model>Postprocessor(input_width, input_height, self.config)

    def create_visualizer(self):
        return DetectionVisualizer()

    def get_model_name(self) -> str:
        return "<model_name>"

    def get_task_type(self) -> str:
        return "<task_type>"
```

Also create `factory/__init__.py`:
```python
from .{model}_factory import {Model}Factory
```

#### 3b. Sync Variant (`<model>_sync.py`)

```python
#!/usr/bin/env python3
"""
<Model> Synchronous Inference Example - DX-APP v3.0.0

Usage:
    python <model>_sync.py --model model.dxnn --image input.jpg
"""

import sys
from pathlib import Path

_module_dir = Path(__file__).parent
_v3_dir = _module_dir.parent.parent
for _path in [str(_v3_dir), str(_module_dir)]:
    if _path not in sys.path:
        sys.path.insert(0, _path)

from factory import <Model>Factory
from common.runner import SyncRunner, parse_common_args

def parse_args():
    return parse_common_args("<Model> Sync Inference")

def main():
    args = parse_args()
    factory = <Model>Factory()
    runner = SyncRunner(factory)
    runner.run(args)

if __name__ == "__main__":
    main()
```

#### 3c. Async Variant (`<model>_async.py`)

```python
#!/usr/bin/env python3
"""
<Model> Asynchronous Inference Example - DX-APP v3.0.0

Usage:
    python <model>_async.py --model model.dxnn --video input.mp4
"""

import sys
from pathlib import Path

_module_dir = Path(__file__).parent
_v3_dir = _module_dir.parent.parent
for _path in [str(_v3_dir), str(_module_dir)]:
    if _path not in sys.path:
        sys.path.insert(0, _path)

from factory import <Model>Factory
from common.runner import AsyncRunner, parse_common_args

def parse_args():
    return parse_common_args("<Model> Async Inference")

def main():
    args = parse_args()
    factory = <Model>Factory()
    runner = AsyncRunner(factory)
    runner.run(args)

if __name__ == "__main__":
    main()
```

#### 3d. Sync C++ Postprocess (`<model>_sync_cpp_postprocess.py`)

```python
#!/usr/bin/env python3
"""
<Model> Synchronous Inference (C++ Postprocess) - DX-APP v3.0.0

Usage:
    python <model>_sync_cpp_postprocess.py --model model.dxnn --image input.jpg
"""

import sys
from pathlib import Path

_module_dir = Path(__file__).parent
_v3_dir = _module_dir.parent.parent
for _path in [str(_v3_dir), str(_module_dir)]:
    if _path not in sys.path:
        sys.path.insert(0, _path)

from dx_postprocess import <Model>PostProcess
from dx_engine import InferenceOption
from common.utility import convert_cpp_detections
from factory import <Model>Factory
from common.runner import SyncRunner, parse_common_args

def parse_args():
    return parse_common_args("<Model> Sync Inference")

def main():
    args = parse_args()
    factory = <Model>Factory()

    def on_engine_init(runner):
        input_w = runner.input_width
        input_h = runner.input_height
        use_ort = InferenceOption().get_use_ort()
        runner._cpp_postprocessor = <Model>PostProcess(
            input_w, input_h, 0.3, 0.45, use_ort)
        runner._cpp_convert_fn = convert_cpp_detections

    runner = SyncRunner(factory, on_engine_init=on_engine_init)
    runner.run(args)

if __name__ == "__main__":
    main()
```

#### 3e. Async C++ Postprocess (`<model>_async_cpp_postprocess.py`)

Same structure as sync_cpp_postprocess but using `AsyncRunner`:

```python
#!/usr/bin/env python3
"""
<Model> Asynchronous Inference (C++ Postprocess) - DX-APP v3.0.0
"""

import sys
from pathlib import Path

_module_dir = Path(__file__).parent
_v3_dir = _module_dir.parent.parent
for _path in [str(_v3_dir), str(_module_dir)]:
    if _path not in sys.path:
        sys.path.insert(0, _path)

from dx_postprocess import <Model>PostProcess
from dx_engine import InferenceOption
from common.utility import convert_cpp_detections
from factory import <Model>Factory
from common.runner import AsyncRunner, parse_common_args

def parse_args():
    return parse_common_args("<Model> Async Inference")

def main():
    args = parse_args()
    factory = <Model>Factory()

    def on_engine_init(runner):
        input_w = runner.input_width
        input_h = runner.input_height
        use_ort = InferenceOption().get_use_ort()
        runner._cpp_postprocessor = <Model>PostProcess(
            input_w, input_h, 0.3, 0.45, use_ort)
        runner._cpp_convert_fn = convert_cpp_detections

    runner = AsyncRunner(factory, on_engine_init=on_engine_init)
    runner.run(args)

if __name__ == "__main__":
    main()
```

#### 3f. config.json

```json
{
  "score_threshold": 0.25,
  "nms_threshold": 0.45
}
```

Adjust thresholds based on model type. Detection models typically use 0.25/0.45.
Classification uses `"top_k": 5`. Segmentation may omit NMS.

#### 3g. `__init__.py`

Empty file at model directory level to make it a package.

### Phase 4: Code Cleanup

- Verify all imports resolve against the dx_app common/ modules
- Confirm the sys.path manipulation uses the standard 2-parent pattern
- Ensure `parse_common_args()` description matches the model name
- Check factory class name matches filename convention (`<Model>Factory`)

### Phase 5: Validate

Run validation checks:
1. `python -c "import py_compile; py_compile.compile('<file>', doraise=True)"` for each .py
2. Verify config.json is valid JSON
3. Verify factory implements all 5 required IFactory methods
4. **Postprocessor cross-check (CRITICAL)**: Verify the factory's postprocessor import
   matches the expected class from the Registry Key → Python Class mapping table above.
   If `model_registry.json` says `"postprocessor": "yolov26"`, the factory MUST use
   `YOLOv8Postprocessor`, NOT `Yolo26Postprocessor`.
5. **Output accuracy (if NPU available)**: After smoke test, verify detection count > 0
   on a task-appropriate sample image. Zero detections = FAIL. See `dx-agent-app-validate.md` Level 5.
6. **Cross-validation (if NPU available)**: If a precompiled reference DXNN exists in
   `assets/models/` or an existing verified example exists, run differential diagnosis.
   See `dx-agent-app-validate.md` Level 5.5.

### Phase 6: Report

Present summary to user:
```
Created files:
  src/python_example/<task>/<family>/
    __init__.py
    <variant>/
      config.json
      factory/__init__.py
      factory/<variant>_factory.py
      <variant>_sync.py
      <variant>_async.py
      <variant>_sync_cpp_postprocess.py
      <variant>_async_cpp_postprocess.py

Run with:
    python <model>_sync.py --model ../../assets/models/<model>.dxnn \
        --image ../../sample/img/<TASK_SAMPLE_IMAGE>
    python <model>_async.py --model ../../assets/models/<model>.dxnn \
        --video ../../assets/videos/dogs.mp4
```

> **RULE**: Never use `/path/to/<model>.dxnn` or `test.jpg` in the report.
> Always use real relative paths — model from `assets/models/` or dx-compiler output,
> sample image from the Task-Aware Sample Image table below.

## Critical Conventions

1. **Imports use relative-from-common pattern**: `from common.base import ...`,
   `from common.runner import ...`. The sys.path hack at the top of each script
   adds the `src/python_example/` directory so `common` resolves correctly.

2. **IFactory requires 5 methods**: `create_preprocessor()`, `create_postprocessor()`,
   `create_visualizer()`, `get_model_name()`, `get_task_type()`. Missing any one
   causes a runtime `TypeError`.

3. **parse_common_args()** provides 11 CLI flags. Never define custom argparse
   in model scripts — use `parse_common_args()` exclusively.

4. **Factory constructor takes `config: dict = None`**: This enables the
   `_FactoryConfigMixin.load_config()` to inject config.json values at runtime.

5. **sys.path insertion pattern**: Always use the 2-level parent pattern:
   ```python
   _module_dir = Path(__file__).parent
   _v3_dir = _module_dir.parent.parent
   ```

6. **No hardcoded model paths**: Model path always comes from `--model` CLI argument.

## Standard File Structure

```
src/python_example/<task>/<family>/
    __init__.py
    <variant>/                                # .dxnn stem
        config.json
        factory/
            __init__.py
            <variant>_factory.py
        <variant>_sync.py                     # entry; variant fixed
        <variant>_async.py
        <variant>_sync_cpp_postprocess.py
        <variant>_async_cpp_postprocess.py
```

ORT-off entry scripts, when present, stay in the family directory
(for example `yolov8-n_640x640_sync_ort_off.py`).

## Preprocessor / Postprocessor / Visualizer Lookup

> **CRITICAL**: The `postprocessor` field in `model_registry.json` is a **registry key**,
> NOT a Python class name. Always use this mapping table to find the correct Python class.

| Registry Key | Python Postprocessor Class | C++ Binding | Task |
|---|---|---|---|
| `yolov5` | `YOLOv5Postprocessor` | `YOLOv5PostProcess` | object_detection |
| `yolov8` | `YOLOv8Postprocessor` | `YOLOv8PostProcess` | object_detection |
| `yolov26` | `YOLOv8Postprocessor` | `YOLOv26PostProcess` | object_detection |
| `yolov10` | `YOLOv8Postprocessor` | `YOLOv10PostProcess` | object_detection |
| `yolox` | `YOLOXPostprocessor` | `YOLOXPostProcess` | object_detection |
| `nanodet` | `NanoDetPostprocessor` | `NanoDetPostProcess` | object_detection |
| `ssd` | `SSDPostprocessor` | `SSDPostProcess` | object_detection |
| `damoyolo` | `DamoYoloPostprocessor` | `DamoYOLOPostProcess` | object_detection |
| `efficientnet` | `ClassificationPostprocessor` | `ClassificationPostProcess` | classification |
| `yolov8pose` | `YOLOv8PosePostprocessor` | `YOLOv8PosePostProcess` | pose_estimation |
| `scrfd` | `SCRFDPostprocessor` | `SCRFDPostProcess` | face_detection |
| `yolov5face` | `YOLOv5FacePostprocessor` | `YOLOv5FacePostProcess` | face_detection |
| `retinaface` | `RetinaFacePostprocessor` | `RetinaFacePostProcess` | face_detection |
| `yolov5seg` / `yolov8seg` | `YOLOv5/v8InstanceSegPostprocessor` | `YOLOv5/v8SegPostProcess` | instance_segmentation |
| `bisenetv1` / `deeplabv3` / `segformer` | `SemanticSegmentationPostprocessor` / `SegFormerPostprocessor` | `SemanticSegPostProcess` | semantic_segmentation |
| `fastdepth` | `DepthEstimationPostprocessor` | `DepthPostProcess` | depth_estimation |
| `dncnn` | `DnCNNPostprocessor` | `DnCNNPostProcess` | image_denoising |
| `espcn` | `ESPCNPostprocessor` | `ESPCNPostProcess` | super_resolution |
| `arcface` | `ArcFacePostprocessor` | `EmbeddingPostProcess` | embedding |
| `obb` | `OBBPostprocessor` | `OBBPostProcess` | obb_detection |
| `yolov5_ppu` | `YOLOv5PPUPostprocessor` | `YOLOv5PPUPostProcess` | ppu |
| `yolov7_ppu` | `YOLOv7PPUPostprocessor` | `YOLOv7PPUPostProcess` | ppu |
| `yolov8_ppu` | `YOLOv8PPUPostprocessor` | `YOLOv8PPUPostProcess` | ppu |
| `yolox_ppu` | `YOLOXPPUPostprocessor` | `YOLOXPPUPostProcess` | ppu |
| `yolov3tiny_ppu` | `YOLOv3TinyPPUPostprocessor` | `YOLOv3TinyPPUPostProcess` | ppu |
| `efficientdet` | `EfficientDetPostprocessor` | `EfficientDetPostProcess` | object_detection |
| `yolact` | `YOLACTPostprocessor` | `YOLACTPostProcess` | instance_segmentation |
| `hand_landmark` | `HandLandmarkPostprocessor` | `HandLandmarkPostProcess` | hand_landmark |

> **Note**: For the complete and authoritative list of C++ postprocessor bindings,
> see `src/bindings/python/dx_postprocess/postprocess_pybinding.cpp`.

> **WARNING — yolo26 trap**: Registry key `"yolov26"` maps to `YOLOv8Postprocessor`
> (NOT `Yolo26Postprocessor` which does not exist). YOLO26 uses end-to-end `[1,300,6]` format.

> **WARNING**: Only 3 preprocessor classes exist: `LetterboxPreprocessor`, `SimpleResizePreprocessor`, `GrayscaleResizePreprocessor`. Do NOT fabricate task-specific preprocessors.

| Task | Preprocessor | Postprocessor | Visualizer |
|---|---|---|---|
| object_detection | `LetterboxPreprocessor` | YOLOv5/v8/etc. (per model family) | `DetectionVisualizer` |
| classification | `SimpleResizePreprocessor` | `ClassificationPostprocessor` | `ClassificationVisualizer` |
| pose_estimation | `LetterboxPreprocessor` | `YOLOv5PosePostprocessor` / `YOLOv8PosePostprocessor` | `PoseVisualizer` |
| instance_segmentation | `LetterboxPreprocessor` | `YOLOv5/v8InstanceSegPostprocessor` | `InstanceSegVisualizer` |
| semantic_segmentation | `SimpleResizePreprocessor` | `SemanticSegmentationPostprocessor` | `SemanticSegmentationVisualizer` |
| face_detection | `LetterboxPreprocessor` | `SCRFDPostprocessor` / `YOLOv5FacePostprocessor` | `FaceVisualizer` |
| depth_estimation | `SimpleResizePreprocessor` | `DepthEstimationPostprocessor` | `DepthVisualizer` |
| image_denoising | `GrayscaleResizePreprocessor` or `SimpleResizePreprocessor` | `DnCNNPostprocessor` | `RestorationVisualizer` |
| super_resolution | `SimpleResizePreprocessor` | `ESPCNPostprocessor` | `SuperResolutionVisualizer` |
| embedding | `SimpleResizePreprocessor` | `ArcFacePostprocessor` | `EmbeddingVisualizer` |
| obb_detection | `LetterboxPreprocessor` | `OBBPostprocessor` | `OBBVisualizer` |

## Task-Aware Sample Image Selection

When building run commands, smoke tests, or README examples, select sample images
that match the model's AI task. Do NOT use generic `test.jpg` or `input.jpg`.

| Task | Sample Images | Path |
|---|---|---|
| object_detection | `sample_dog.jpg`, `sample_horse.jpg`, `sample_street.jpg` | `sample/img/` |
| mainbody_detection | `sample_street.jpg` (img) / `snowboard.mp4` (video) | `sample/img/`, `assets/videos/` |
| face_detection | `sample_face.jpg`, `sample_crowd.jpg` | `sample/img/` |
| pose_estimation | `sample_people.jpg`, `sample_crowd.jpg` | `sample/img/` |
| hand_landmark | `sample_hand.jpg` | `sample/img/` |
| obb_detection | `P0177.png`, `P0284.png` | `sample/dota8_test/` |
| instance_segmentation, semantic_segmentation | `sample_street.jpg`, `sample_road.jpg` | `sample/img/` |
| classification | `0.jpeg`, `1.jpeg` | `sample/coco/` |
| super_resolution | `sample_lowres275x150.png` (espcn-x2/x3/x4_17x17), `sample_lowres165x90.png` (realesrgan-x2/x4/x8_192x192) | `sample/img/` |
| image_enhancement | `sample_lowlight.jpg`, `sample_dark_room.jpg` | `sample/img/` |
| image_denoising | `sample_denoising.jpg` | `sample/img/` |
| depth_estimation | `sample_street.jpg` | `sample/img/` |
| embedding | `sample_face.jpg` | `sample/img/` |
| Video (any task) | `dogs.mp4`, `blackbox-city-road.mp4`, `boat.mp4` | `assets/videos/` |

**Rule**: Always use task-appropriate sample images in generated `run.sh` commands,
README examples, and smoke tests. Never hardcode `test.jpg` or `input.jpg`.
