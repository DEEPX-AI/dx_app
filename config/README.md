# config/ — DX-APP Configuration Files

Two configuration files that define **which models exist** and **how to run them**.

---

## `model_registry.json` — Single Source of Truth

A JSON array containing metadata for every supported model. This file is the authoritative reference for model code generation and validation.

### Format

An actual row (`yolov8-n_640x640`):

```json
{
  "model_name": "yolov8-n_640x640",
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
  "supported": true,
  "variant": "yolov8-n_640x640",
  "family": "yolov8",
  "task": "object_detection",
  "image_only": false,
  "zoo_canonical": true,
  "alias_of": null,
  "published": true
}
```

The model key is the **variant**: its example lives in
`src/{cpp,python}_example/<task>/<family>/<variant>/` (factory, `config.json`
and entry files), and its model file is `assets/models/<variant>.dxnn`.
`model_name` always equals the variant and `alias_of` is always `null`.
The variant is a model's only name: graph configurations, example commands
and model downloads all take it.

### Where It Is Used

| Script | Purpose |
|---|---|
| `scripts/gen_model_registry.py` | Generates the graph engine registry and model table from the rows and factory tree. CMake writes its outputs to the build directory. `--docs-only` updates the published [Graph Model List](../GRAPH_MODELS.md). |
| `scripts/download_models.py` / `setup.sh --models` | Takes a variant (the `.dxnn` stem) or a `.dxnn` file name, as `scripts/modelzoo_manifest.json` has them. It does not read this file |
| C++ and Python runners | An example run without `-m` takes its variant's `dxnn_file` from here |

### Field Reference

| Field | Description |
|---|---|
| `variant` | The model's identity: the `.dxnn` stem and the name of its example directory `<task>/<family>/<variant>/` |
| `family` | The family directory that groups related variants (e.g. `yolov8`) |
| `task` | The AI task directory, and the task name `add_model.sh` and `validate_models.sh` take (e.g. `object_detection`, `image_classification`); see [Tasks](#tasks-task) |
| `model_name` | Always equal to `variant` (kept for tools that read it) |
| `alias_of` | Always `null` |
| `published` | `true` when the model zoo publishes the `.dxnn`. Every current row is `true`. `false` is reserved for a declared model that is not downloadable yet (manifest `pending: true`) |
| `dxnn_file` | Filename inside `assets/models/` (`<variant>.dxnn`) — case must match exactly |
| `original_name` | The model zoo's display name (e.g., `YoloV8N`) |
| `input_width` / `input_height` | Model input size in pixels |
| `config` | Per-model runtime parameters (thresholds, `num_classes`, etc.) |
| `postprocessor` | `--postprocessor` value passed to `add_model.sh` |
| `csv_task` | Short task **label** for CSV export / model-zoo bookkeeping (e.g., `OD`, `IC`, `SEG`). **Metadata only** — not read by any example code or runtime script |
| `image_only` | `true` for a model whose examples take only `--image` (no video, camera or RTSP input) |
| `zoo_canonical` | `true` when the variant is in the DX Model Zoo release tree |
| `source` | Origin of the row: `csv`, `inferred`, `manifest`, `auto_classify`, or `manual` |
| `supported` | Set to `false` to skip this model during validation (add `failure_reason` to note why) |

### Tasks (`task`)

A model's one task name is its task directory. It drives the tooling: the example
directory `src/{cpp,python}_example/<task>/`, the default input media in
`run_examples.sh` and `bench_models.sh`, the filter of `validate_models.sh`, and the
`<task>` argument of `add_model.sh`. The 29 tasks:

`3d_object_detection`, `anomaly_detection`, `depth_estimation`, `face_attribute`,
`face_detection`, `face_landmark`, `face_recognition`, `hand_detection`,
`hand_landmark`, `image_classification`, `image_denoising`, `image_matting`,
`image_retrieval`, `instance_segmentation`, `keypoint_detection`,
`low_light_enhancement`, `mainbody_detection`, `object_detection`,
`object_pose_estimation`, `oriented_object_detection`, `panoptic_driving_perception`,
`person_attribute`, `person_reid`, `pose_estimation`, `semantic_segmentation`,
`super_resolution`, `visual_place_recognition`, `zero_shot_image_classification`,
`zero_shot_instance_segmentation`

---

## `test_models.conf` — Execution Reference for Examples and Benchmarks

A tab-separated file, generated from `model_registry.json`, that maps each variant to its family, task and compiled `.dxnn` path. Used by the example runner and benchmark scripts to determine which model file to load and which default inputs to use.

### Format

```
# family<TAB>task<TAB>model_file<TAB>variant
yolov8	object_detection	assets/models/yolov8-n_640x640.dxnn	yolov8-n_640x640
```

### Where It Is Used

| Script | Purpose |
|---|---|
| `scripts/run_examples.sh` | Interactive or CLI execution of examples with per-model performance output |
| `scripts/bench_models.sh` | Selects models and `.dxnn` paths for benchmarking |

### Category → Default Input Mapping

| Category | Image | Video |
|---|---|---|
| `object_detection` | `sample/img/sample_street.jpg` | `assets/videos/blackbox-city-road.mp4` |
| `face_detection` | `sample/img/sample_face.jpg` | `assets/videos/dance-solo.mov` |
| `pose_estimation` | `sample/img/sample_people.jpg` | `assets/videos/dance-solo.mov` |
| `image_classification` | `sample/img/sample_dog.jpg` | `assets/videos/dogs.mp4` |
| others | See comments at the top of the file | |

---

## Workflow

```
model_registry.json
       │
       ▼
  add_model.sh --auto-add       (generate source packages)
       │
       ▼
  validate_models.sh             (build + inference verification)
       │
       ▼
  run_examples.sh / bench_models.sh  (run / benchmark)
```

`add_model.sh --auto-add` generates the example of every registry row that has
none, under `src/{cpp,python}_example/<task>/<family>/<variant>/`; a single
`add_model.sh <variant> <task>` also adds the row and the `test_models.conf`
line for a variant that is not registered yet.

---

## Important Notes

- `dxnn_file` must match the actual filename inside `assets/models/` **exactly, including letter case**.
- The `variant` column of `test_models.conf` is the registry's `variant`; `add_model.sh` writes a variant's line together with its registry row.
- To add a new model, run `add_model.sh <variant> <task>`: it adds the registry row (`variant`, `family`, `task`, `dxnn_file`), generates the example under `src/{cpp,python}_example/<task>/<family>/<variant>/` and adds the `test_models.conf` line.
- `input_width`/`input_height` should match the **compiled `.dxnn` input tensor** (as reported by `dxrt-cli` model parsing / the model-zoo "Input Resolution"), not the nominal paper resolution — e.g. `RegNetY16GF` compiles at `384×384`, `ulfgfd-RFB-640` at `640×480`. For non-square models the order is **W×H** (`input_width` first).
- `task` / `csv_task` / (`category` in the Model Zoo manifest) should agree. If they disagree, trust the **example directory** + `test_models.conf` (what actually runs); the manifest category may be less precise.
