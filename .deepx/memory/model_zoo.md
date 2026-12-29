# Model Zoo — dx_app

> Compact reference for the model zoo. Do NOT enumerate models here —
> query `config/model_registry.json` as the single source of truth for current
> model counts and task types.

---

## Anti-Fabrication Warning

**NEVER guess or fabricate model names.** A model is named by its `variant`, the
lowercase `.dxnn` stem (e.g., `yolov8-n_640x640`, `scrfd-10g_640x640`), NOT a
PascalCase class name or a short name; `model_name` always equals the variant. If you
are unsure whether a model exists, query the registry. Any other name is an unknown
model: the framework looks up `.dxnn` files by exact `variant`.

**NEVER guess postprocessor values.** The `postprocessor` field in the registry is a
lowercase string key (e.g., `yolov8`, `scrfd`), NOT a Python or C++ class name.
The framework maps these keys to implementation classes internally.

---

## Source of Truth

```
config/model_registry.json
```

This is a **JSON array** of model entries (not an object). Each entry has:

| Field | Required | Description |
|---|---|---|
| `variant` | yes | The model's one name: the `.dxnn` stem (e.g., `yolov8-n_640x640`) |
| `model_name` | yes | Always equal to `variant` |
| `dxnn_file` | yes | Compiled model filename (e.g., `yolov8-n_640x640.dxnn`) |
| `task` | yes | Task directory, the model's one task name (see Task Overview below) |
| `postprocessor` | yes | Registry key for postprocessor (see mapping below) |
| `supported` | yes | `true` if model is available for use |
| `original_name` | no | Upstream model name |
| `csv_task` | no | CSV-compatible task label |
| `input_width` | no | Model input width in pixels |
| `input_height` | no | Model input height in pixels |
| `config` | no | Path to model-specific config JSON |
| `source` | no | Model provenance |

---

## Quick Queries

List all supported models:
```bash
jq '[.[] | select(.supported == true)] | length' config/model_registry.json
```

List models for a specific task:
```bash
jq '[.[] | select(.task == "object_detection" and .supported == true)] | .[].variant' config/model_registry.json
```

Get a model's postprocessor and input size:
```bash
jq '.[] | select(.variant == "yolov8-n_640x640") | {postprocessor, input_width, input_height}' config/model_registry.json
```

List all distinct postprocessor keys:
```bash
jq '[.[].postprocessor] | unique' config/model_registry.json
```

List all distinct task types:
```bash
jq '[.[].task] | unique' config/model_registry.json
```

---

## Postprocessor Mapping

The `postprocessor` field in the registry is a **lowercase string key**. The framework
maps it to a Python class (for Python runner) and a C++ binding (for C++ runner).

| Registry Key | Python Class | C++ `dx_postprocess` | Notes |
|---|---|---|---|
| `yolov5` | `YOLOv5Postprocessor` | `YOLOv5PostProcess` | |
| `yolov8` | `YOLOv8Postprocessor` | `YOLOv8PostProcess` | |
| `yolov26` | `YOLOv8Postprocessor` | `YOLOv26PostProcess` | Python reuses YOLOv8 |
| `yolov10` | `YOLOv8Postprocessor` | `YOLOv10PostProcess` | Python reuses YOLOv8 |
| `yolox` | `YOLOXPostprocessor` | `YOLOXPostProcess` | |
| `damoyolo` | `DamoYoloPostprocessor` | `DamoYOLOPostProcess` | |
| `nanodet` | `NanoDetPostprocessor` | `NanoDetPostProcess` | |
| `ssd` | `SSDPostprocessor` | `SSDPostProcess` | |
| `efficientnet` | `ClassificationPostprocessor` | `ClassificationPostProcess` | All classifiers |
| `yolov8pose` | `YOLOv8PosePostprocessor` | `YOLOv8PosePostProcess` | |
| `yolov5seg` | `YOLOv5InstanceSegPostprocessor` | `YOLOv5SegPostProcess` | |
| `yolov8seg` | `YOLOv8InstanceSegPostprocessor` | `YOLOv8SegPostProcess` | |
| `yolact` | `YOLACTPostprocessor` | — | No C++ binding |
| `bisenetv1` | `SemanticSegmentationPostprocessor` | `SemanticSegPostProcess` | |
| `bisenetv2` | `SemanticSegmentationPostprocessor` | `SemanticSegPostProcess` | Shares with bisenetv1 |
| `deeplabv3` | `SemanticSegmentationPostprocessor` | `DeepLabv3PostProcess` | |
| `segformer` | `SegFormerPostprocessor` | `SemanticSegPostProcess` | |
| `scrfd` | `SCRFDPostprocessor` | `SCRFDPostProcess` | |
| `yolov5face` | `YOLOv5FacePostprocessor` | `YOLOv5FacePostProcess` | |
| `yolov7face` | `YOLOv7FacePostprocessor` | — | No C++ binding |
| `retinaface` | `RetinaFacePostprocessor` | `RetinaFacePostProcess` | |
| `fastdepth` | `DepthEstimationPostprocessor` | `DepthPostProcess` | |
| `dncnn` | `DnCNNPostprocessor` | `DnCNNPostProcess` | |
| `espcn` | `ESPCNPostprocessor` | `ESPCNPostProcess` | |
| `zero_dce` | `ZeroDCEPostprocessor` | `ZeroDCEPostProcess` | |
| `arcface` | `ArcFacePostprocessor` | `EmbeddingPostProcess` | |
| `obb` | `OBBPostprocessor` | `OBBPostProcess` | Score threshold only, no NMS |
| `yolov5_ppu` | `YOLOv5PPUPostprocessor` | `YOLOv5PPUPostProcess` | |
| `yolov7_ppu` | `YOLOv7PPUPostprocessor` | `YOLOv7PPUPostProcess` | |
| `hand_landmark` | `HandLandmarkPostprocessor` | — | No C++ binding |

**Key insight:** `yolov10` and `yolov26` share `YOLOv8Postprocessor` in Python but
have distinct C++ postprocessors. PPU models have dedicated postprocessors — never
use standard YOLO postprocessors with PPU models.

---

## Task Overview

The following task types are known (query `config/model_registry.json` for the current full list):

| Task | Postprocessor Keys Used | Example Models (query registry for full list) |
|---|---|---|
| `object_detection` | `yolov5`, `yolov8`, `yolov10`, `yolov26`, `yolox`, `damoyolo`, `nanodet`, `ssd` | yolov8-n_640x640, yolov5-s_640x640 |
| `image_classification` | `efficientnet` | efficientnet-lite0_224x224, resnet50_224x224 |
| `pose_estimation` | `yolov8pose` | yolov8-n-pose_640x640, yolov8-s-pose_640x640 |
| `instance_segmentation` | `yolov5seg`, `yolov8seg`, `yolact` | yolov8-n-seg_640x640, yolov5-s-seg_640x640 |
| `semantic_segmentation` | `bisenetv1`, `bisenetv2`, `deeplabv3`, `segformer` | bisenetv1_1024x2048, deeplabv3plus_mobilenetv1_512x512 |
| `face_detection` | `scrfd`, `yolov5face`, `yolov7face`, `retinaface` | scrfd-10g_640x640 |
| `depth_estimation` | `fastdepth` | fastdepth_224x224 |
| `image_denoising` | `dncnn` | dncnn-15_512x512, dncnn-25_512x512, dncnn-50_512x512 |
| `super_resolution` | `espcn` | espcn-x2_17x17, espcn-x3_17x17, espcn-x4_17x17 |
| `low_light_enhancement` | `zero_dce` | zerodce_400x600 |
| `face_recognition` | `arcface` | arcface_mobilefacenet_112x112 |
| `oriented_object_detection` | `obb` | yolo26-n-obb_1024x1024 |
| `object_detection` (family `yolo_ppu`) | `yolov5_ppu`, `yolov7_ppu` | yolov5-s_640x640_ppu, yolov7_640x640_ppu |
| `hand_landmark` | `hand_landmark` | mediapipe-hands-lite_224x224 |
| `person_attribute`, `face_attribute` | — | Query registry for models |
| `person_reid` | — | Query registry for models |

**Do NOT hardcode model names from this table.** These are examples only. Always
query `config/model_registry.json` for the current list.

---

## Common Mistakes

1. **Fabricating model names** — a short or old name, or a model such as
   `efficientdet_d0`, is not a registered variant. Always verify with `jq`.

2. **Using PascalCase for postprocessor** — the registry field is a lowercase string
   like `yolov8`, not `YoloV8PostProcess`. The mapping to classes is internal.

3. **Wrong postprocessor family** — `segformer` models use `segformer` postprocessor,
   not `efficientnet`. Classification postprocessor is only for `image_classification` task.

4. **Ignoring `supported` field** — some models have `"supported": false`. Always
   filter by `supported == true` when listing available models.

5. **Mixing PPU and standard postprocessors** — PPU models (`yolov5_ppu`, `yolov7_ppu`)
   require their dedicated postprocessors. Standard YOLO postprocessors will fail.

6. **Assuming input sizes** — not all YOLO models use 640x640. Check `input_width` and
   `input_height` in the registry. Some models (e.g., nanodet, ssd) use smaller inputs.

7. **Hardcoding model lists** — the registry is the live source. This document
   intentionally does not list every model to avoid going stale.

## dx-modelzoo Alignment (Phase 0, 2026-09-16)

`config/model_registry.json` carries the authoritative (task, family, variant)
mapping, joined from a committed snapshot of the dx-modelzoo CV tree.

| Field | Meaning |
|---|---|
| `variant` | Identity for `--variant` and `assets/models/<variant>.dxnn`. Equals the dxnn stem except for the 3 documented exceptions. |
| `family` | dx-modelzoo family, snake_cased (`wide-resnet` → `wide_resnet`). 89 families. |
| `task` | dx-modelzoo task name and example directory, the model's one task name. 29 values. |
| `image_only` | Per-variant replacement for the task-keyed `_IMAGE_ONLY_TASKS`. 17 variants. |
| `zoo_canonical` | `false` for the entries absent from DX Model Zoo q-lite `2_4_0`. |
| `alias_of` | Always `null`: a model has one name, its variant, and no alias. |

- Family assignment is **data, not an algorithm**: dx-modelzoo folds depth/width
  into the family (`resnet50_224x224` → `resnet`, `vgg16-bn` → `vgg`). Never derive it —
  a best-effort heuristic yields 211 families against the authoritative 89.
- **`variant` follows the `.dxnn`, and it is the only name.** Every `.dxnn` belongs
  to exactly one row, named by its variant (e.g. `deit-b_384x384_distilled`). The
  old registry and example-dir names were removed and resolve nowhere: a graph, the
  downloader and the examples answer them as an unknown model and suggest the variant.
- **RETENTION POLICY — conflicting EXAMPLES are kept, never deleted.** The
  alignment renames and regroups; it does not remove examples. Every row owns
  exactly one variant, so conflict scope is 0. Differing `config` within a family
  (14 of 89) is NOT a conflict — each variant keeps its own
  `<family>/<variant>/config.json`.
