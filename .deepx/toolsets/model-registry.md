# Model Registry Reference

> **SDK Source of Truth**: `config/model_registry.json`

> `config/model_registry.json` -- the single source of truth for all models
> and task types in dx_app. Query the file for current counts.

## Anti-Fabrication Notice

This document was verified against the actual `config/model_registry.json` file.
**Do NOT invent field names.** If a field is not listed here, it does not exist.
See [Fields That Do NOT Exist](#fields-that-do-not-exist) for commonly hallucinated fields.

When in doubt, read the source file directly:
```bash
python3 -c "import json; print(json.dumps(json.load(open('config/model_registry.json'))[0], indent=2))"
```

## Source File

| Item | Value |
|---|---|
| Path | `config/model_registry.json` |
| Format | JSON **array** (`[]`) |
| Entry count | See `config/model_registry.json` (use `jq length` to query) |
| Loading code | `tests/common/utils.py`, `.deepx/scripts/validate_framework.py` |

## Structure

The registry is a **JSON array of objects** -- NOT a JSON object with model names as keys.

```
[              <-- top-level is an ARRAY
  { ... },     <-- each entry is an object
  { ... },
  ...
]
```

Each entry is a flat object describing one model. Access is always via **array iteration**,
never via dict-key lookup by model name.

## Schema

### Required Fields (present in all entries)

| Field | Type | Description | Example |
|---|---|---|---|
| `variant` | `string` | The model's one name: the `.dxnn` stem | `"yolov8-n_640x640"` |
| `model_name` | `string` | Always equal to `variant` | `"yolov8-n_640x640"` |
| `family` | `string` | Family directory under the task | `"yolov8"` |
| `task` | `string` | Task directory (`src/*_example/<task>/<family>/<variant>/`), the model's one task name | `"object_detection"` |
| `dxnn_file` | `string` | Compiled model filename (no path), `<variant>.dxnn` | `"yolov8-n_640x640.dxnn"` |
| `postprocessor` | `string` | Postprocess binding key | `"yolov8"` |
| `supported` | `boolean` | Whether the model is available | `true` |

### Optional Fields (present in most but not all entries)

| Field | Type | Description | Example |
|---|---|---|---|
| `original_name` | `string` | Display name (mixed case) | `"YoloV8N"` |
| `csv_task` | `string` | Short task code from CSV import | `"OD"` |
| `input_width` | `integer` | Input width in pixels | `640` |
| `input_height` | `integer` | Input height in pixels | `640` |
| `config` | `object` | Default thresholds (see below) | `{"score_threshold": 0.25, "nms_threshold": 0.45}` |
| `source` | `string` | Registration source | `"csv"` |

### `config` Sub-Fields

The `config` object contains threshold and parameter defaults. Not all sub-fields appear
in every entry -- contents vary by task type.

| Sub-field | Type | Description | Typical Value |
|---|---|---|---|
| `score_threshold` | `float` | Confidence score threshold | `0.25` |
| `nms_threshold` | `float` | NMS IoU threshold | `0.45` |
| `obj_threshold` | `float` | Objectness threshold | `0.5` |
| `top_k` | `int` | Top-K results (classification) | `5` |

### `source` Values

| Value | Meaning |
|---|---|
| `"csv"` | Imported from model CSV |
| `"inferred"` | Auto-detected from model file |
| `"manifest"` | From model manifest |
| `"stream_model_list"` | From streaming model list |

## Example Entries

### Object Detection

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
  "config": {"score_threshold": 0.25, "nms_threshold": 0.45},
  "source": "csv",
  "supported": true
}
```

### Classification

```json
{
  "model_name": "alexnet_224x224",
  "variant": "alexnet_224x224",
  "family": "alexnet",
  "task": "image_classification",
  "dxnn_file": "alexnet_224x224.dxnn",
  "original_name": "AlexNet",
  "csv_task": "IC",
  "postprocessor": "efficientnet",
  "input_width": 224,
  "input_height": 224,
  "config": {"top_k": 5},
  "source": "csv",
  "supported": true
}
```

### Depth Estimation

```json
{
  "model_name": "fastdepth_224x224",
  "variant": "fastdepth_224x224",
  "family": "fastdepth",
  "task": "depth_estimation",
  "dxnn_file": "fastdepth_224x224.dxnn",
  "original_name": "FastDepth_1",
  "csv_task": "DEPTH",
  "postprocessor": "fastdepth",
  "input_width": 224,
  "input_height": 224,
  "config": {},
  "source": "csv",
  "supported": true
}
```

## Query Patterns

### Python: Load and Query

```python
import json
from pathlib import Path

# Load registry (returns a LIST, not a dict)
registry_path = Path("config/model_registry.json")
with open(registry_path) as f:
    registry = json.load(f)  # type: list[dict]

# Find a model by its variant (array iteration)
def find_model(variant: str) -> dict | None:
    return next((e for e in registry if e["variant"] == variant), None)

# List supported models
def list_supported() -> list[dict]:
    return [e for e in registry if e.get("supported")]

# List models by task
def list_by_task(task: str) -> list[str]:
    return [e["variant"] for e in registry if e["task"] == task]

# Get input dimensions
model = find_model("yolov8-n_640x640")
if model:
    w, h = model.get("input_width"), model.get("input_height")  # 640, 640

# Get thresholds from config sub-object
if model:
    cfg = model.get("config", {})
    score_thresh = cfg.get("score_threshold", 0.25)
    nms_thresh = cfg.get("nms_threshold", 0.45)
```

### How the Codebase Loads the Registry

```python
# From tests/common/utils.py
def load_registry() -> list:
    with open(REGISTRY_PATH) as f:
        registry = json.load(f)  # Returns list, not dict
    return [e for e in registry if e.get("supported") and e.get("variant") not in SKIP_MODELS]
```

### CLI Queries (jq)

```bash
# The file is an ARRAY, so use .[] not .key

# Find a model by its variant
jq '.[] | select(.variant == "yolov8-n_640x640")' config/model_registry.json

# List all object_detection variants
jq '[.[] | select(.task == "object_detection") | .variant]' config/model_registry.json

# Get input dimensions for a model
jq '.[] | select(.variant == "yolov8-n_640x640") | {w: .input_width, h: .input_height}' config/model_registry.json

# Count models per task
jq 'group_by(.task) | map({task: .[0].task, count: length}) | sort_by(-.count)' config/model_registry.json

# List all supported models
jq '[.[] | select(.supported) | .variant]' config/model_registry.json

# Get thresholds from config sub-object
jq '.[] | select(.variant == "yolov8-n_640x640") | .config' config/model_registry.json
```

## Task Types

Known `task` values, the task directories (query `config/model_registry.json` for the current full list):

| `task` | `csv_task` | Description |
|---|---|---|
| `3d_object_detection` | `3DOD` | 3D object detection (LiDAR) |
| `anomaly_detection` | `AD` | Anomaly detection (anomaly map) |
| `depth_estimation` | `DEPTH` | Monocular depth |
| `face_attribute` | `ATTR` | Face attribute recognition |
| `face_detection` | `FD` | Face detection |
| `face_landmark` | `F3D` | Face alignment (3D landmarks) |
| `face_recognition` | `FREC` | Face embedding / recognition |
| `hand_detection` | `HD` | Hand detection |
| `hand_landmark` | `HAND` | Hand keypoint detection |
| `image_classification` | `IC, REID` | Image classification (also the casvit re-id encoders) |
| `image_denoising` | `DN` | Image noise reduction |
| `image_matting` | `SEG` | Alpha matting |
| `image_retrieval` | `FREC` | Image embedding for retrieval |
| `instance_segmentation` | `ISEG, SEG` | Per-instance masks |
| `keypoint_detection` | `KD` | Generic keypoint detection |
| `low_light_enhancement` | `LLIE` | Low-light image enhancement |
| `mainbody_detection` | `OD` | Main-body (salient object) detection, one class |
| `object_detection` | `OD, PPU` | Bounding-box object detection; the PPU models are its `yolo_ppu` family |
| `object_pose_estimation` | `OD` | 6-DoF object pose estimation |
| `oriented_object_detection` | `OBB` | Oriented bounding-box detection |
| `panoptic_driving_perception` | `OD` | Panoptic driving perception |
| `person_attribute` | `MCL, ATTR` | Pedestrian attribute recognition |
| `person_reid` | `REID` | Person re-identification |
| `pose_estimation` | `POSE` | Keypoint-based pose |
| `semantic_segmentation` | `SEG` | Per-pixel class labels |
| `super_resolution` | `SR` | Image upscaling |
| `visual_place_recognition` | `FREC` | Place-recognition embedding |
| `zero_shot_image_classification` | `FREC` | Zero-shot classification (CLIP) |
| `zero_shot_instance_segmentation` | `ISEG` | Zero-shot instance segmentation |

**Note:** This table may not be exhaustive. Always verify against `config/model_registry.json`:
```bash
jq '[.[].task] | unique' config/model_registry.json
```

## Fields That Do NOT Exist

These field names have been hallucinated in previous documentation. They are **not real**.

| Fabricated Field | What Actually Exists |
|---|---|
| `input_size` | Separate `input_width` and `input_height` fields |
| `default_threshold` | `config.score_threshold` (inside `config` object) |
| `nms_threshold` (top-level) | `config.nms_threshold` (inside `config` object) |
| `labels_file` | Does not exist in any entry |
| `output_format` | Does not exist in any entry |
| `num_classes` | Does not exist in any entry |
| `add_model_task`, `task_legacy` | Removed: `task`, the task directory, is a model's one task name |

**The top-level structure is a JSON array, NOT a JSON object with model names as keys.**
Dict-key access like `registry["yolov8-n_640x640"]` will raise a `TypeError`. Use array iteration.
