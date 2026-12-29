---
name: dx-agent-app-model-management
description: Model download, HEF resolution, and config management
---

<!-- AUTO-GENERATED from .deepx/ — DO NOT EDIT DIRECTLY -->
<!-- Source: .deepx/skills/dx-agent-app-model-management/SKILL.md -->
<!-- Run: dx-agent-gen generate -->

# Skill: Model Management for dx_app

> Manage .dxnn models: query the registry, download via setup scripts,
> register new models, and validate compatibility.

## model_registry.json

Location: `config/model_registry.json`

### Schema

Each model entry:

```json
{
  "model_name": "yolov8-n_640x640",
  "variant": "yolov8-n_640x640",
  "family": "yolov8",
  "task": "object_detection",
  "dxnn_file": "yolov8-n_640x640.dxnn",
  "original_name": "YoloV8N",
  "csv_task": "OD",
  "postprocessor": "yolov8",
  "input_width": 640,
  "input_height": 640,
  "config": {
    "score_threshold": 0.25,
    "nms_threshold": 0.45
  },
  "source": "csv",
  "supported": true
}
```

### Field Reference

| Field | Type | Required | Description |
|---|---|---|---|
| `model_name` | string | Yes | Unique lowercase identifier |
| `dxnn_file` | string | Yes | Compiled model filename |
| `original_name` | string | Yes | Display name |
| `csv_task` | string | Yes | Task code (OD, IC, SEG, POSE, etc.) |
| `postprocessor` | string | Yes | Maps to dx_postprocess binding |
| `input_width` | int | Yes | Model input width |
| `input_height` | int | Yes | Model input height |
| `config` | object | Yes | Default thresholds (can be empty `{}`) |
| `source` | string | Yes | "csv" (auto-generated) or "manual" |
| `supported` | bool | Yes | Whether actively maintained |

## Querying the Registry

### List all models

```bash
python -c "
import json
with open('config/model_registry.json') as f:
    models = json.load(f)
print(f'Total models: {len(models)}')
for m in sorted(models, key=lambda x: x['task']):
    print(f\"  {m['task']:25s} {m['model_name']:30s} {m['input_width']}x{m['input_height']}\")
"
```

### List models by task

```bash
python -c "
import json, sys
task = sys.argv[1] if len(sys.argv) > 1 else 'object_detection'
with open('config/model_registry.json') as f:
    models = json.load(f)
matches = [m for m in models if m['task'] == task]
print(f'{task}: {len(matches)} models')
for m in matches:
    print(f\"  {m['model_name']:30s} {m['dxnn_file']:40s} {m['input_width']}x{m['input_height']}\")
" object_detection
```

### Find a specific model

```bash
python -c "
import json, sys
name = sys.argv[1]
with open('config/model_registry.json') as f:
    models = json.load(f)
match = [m for m in models if m['variant'] == name]
if match:
    print(json.dumps(match[0], indent=2))
else:
    print(f'Model \"{name}\" not found')
" yolov8-n_640x640
```

### Count by task

```bash
python -c "
import json
from collections import Counter
with open('config/model_registry.json') as f:
    models = json.load(f)
counts = Counter(m['task'] for m in models)
for task, count in sorted(counts.items(), key=lambda x: -x[1]):
    print(f'  {task:30s} {count}')
print(f'  {\"TOTAL\":30s} {len(models)}')
"
```

## Downloading Models

### setup.sh (All models)

```bash
./setup.sh
```

Downloads all supported models and test media to their default locations.

### setup_sample_models.sh (Sample subset)

```bash
./setup_sample_models.sh
```

Downloads a curated subset of models for quick testing.

### setup_sample_videos.sh (Test videos)

```bash
./setup_sample_videos.sh
```

Downloads sample video files for testing inference.

## Validating a .dxnn Model

### Basic load test

```python
from dx_engine import InferenceEngine

ie = InferenceEngine("path/to/model.dxnn")

# Input info
input_info = ie.get_input_tensors_info()
for i, info in enumerate(input_info):
    print(f"Input {i}: shape={info['shape']}")

# Output info
output_info = ie.get_output_tensors_info()
for i, info in enumerate(output_info):
    print(f"Output {i}: shape={info['shape']}")

# Model version
try:
    ver = ie.get_model_version()
    print(f"Model format version: {ver}")
except:
    print("Model version not available")
```

### NPU availability check

```bash
dxrt-cli -s
```

If this fails, the NPU is not accessible. Check:
- Hardware present
- DX-RT installed
- Kernel driver loaded (`lsmod | grep deepx`)

### Quick inference test

```python
import numpy as np
from dx_engine import InferenceEngine

ie = InferenceEngine("model.dxnn")
info = ie.get_input_tensors_info()
shape = info[0]["shape"]

# Create dummy input matching model shape
dummy = np.zeros(shape, dtype=np.float32)
outputs = ie.run([dummy])

print(f"Inference OK: {len(outputs)} output tensors")
for i, o in enumerate(outputs):
    print(f"  Output {i}: shape={np.array(o).shape}")
```

## Registering a New Model

### Step 1: Compile to .dxnn

Use DX-Compiler to convert ONNX/TFLite to .dxnn format.

### Step 2: Determine metadata

- Task type (object_detection, classification, etc.)
- Input dimensions
- Postprocessor family (which C++ binding to use)
- Default thresholds

### Step 3: Add registry entry

```python
import json

with open("config/model_registry.json") as f:
    models = json.load(f)

new_model = {
    "model_name": "my-custom-model_640x640",
    "variant": "my-custom-model_640x640",
    "family": "my_custom_model",
    "task": "object_detection",
    "dxnn_file": "my-custom-model_640x640.dxnn",
    "original_name": "My Custom Model",
    "csv_task": "OD",
    "postprocessor": "yolov8",
    "input_width": 640,
    "input_height": 640,
    "config": {
        "score_threshold": 0.25,
        "nms_threshold": 0.45
    },
    "source": "manual",
    "supported": true
}

models.append(new_model)

with open("config/model_registry.json", "w") as f:
    json.dump(models, f, indent=2)
```

### Step 4: Create application

Use `dx-agent-app-build-python` or `dx-agent-app-build-cpp` skill to generate the
application code.

## Task Code Reference

| task | csv_task |
|---|---|
| 3d_object_detection | 3DOD |
| anomaly_detection | AD |
| depth_estimation | DEPTH |
| face_attribute | ATTR |
| face_detection | FD |
| face_landmark | F3D |
| face_recognition | FREC |
| hand_detection | HD |
| hand_landmark | HAND |
| image_classification | IC, REID |
| image_denoising | DN |
| image_matting | SEG |
| image_retrieval | FREC |
| instance_segmentation | ISEG, SEG |
| keypoint_detection | KD |
| low_light_enhancement | LLIE |
| mainbody_detection | OD |
| object_detection | OD, PPU |
| object_pose_estimation | OD |
| oriented_object_detection | OBB |
| panoptic_driving_perception | OD |
| person_attribute | MCL, ATTR |
| person_reid | REID |
| pose_estimation | POSE |
| semantic_segmentation | SEG |
| super_resolution | SR |
| visual_place_recognition | FREC |
| zero_shot_image_classification | FREC |
| zero_shot_instance_segmentation | ISEG |

> For per-task model counts see `agents/dx-model-manager.md` ("Model Count by Task")
> or query `config/model_registry.json` directly.
