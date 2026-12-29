# DOPE Hope-Ketchup — C++ example

Two binaries, `dope-hope-ketchup_480x640_sync` and `dope-hope-ketchup_480x640_async`,
find the eight corners and the centre of the HOPE "Ketchup" bottle's bounding cuboid.
With a camera calibration file they also solve the 6DoF pose and draw the projected
cuboid. They give the same result as the Python entry points.

How the example works, every `pose_status` value, the camera file and troubleshooting
are in the [DOPE example guide](../../../python_example/object_pose_estimation/dope/README.md).
This page has the C++ commands and names only.

> **Non-commercial.** The model weights and the sample images are under
> non-commercial licences. See the [model card](dope-hope-ketchup_480x640/README.md)
> and [`sample/dope/SOURCE.md`](../../../../sample/dope/SOURCE.md).

## Build and run

Run from the dx_app root.

```bash
./build.sh --target dope-hope-ketchup_480x640     # builds the sync and async binaries
./setup.sh --models dope-hope-ketchup_480x640     # download the model

./bin/dope-hope-ketchup_480x640_sync  -i sample/dope/000000.png
./bin/dope-hope-ketchup_480x640_async -i sample/dope --no-display --save
```

- `-m` is optional; the default is `assets/models/dope-hope-ketchup_480x640.dxnn`.
- Without `-i`, the binaries run `sample/dope/000000.png`.
- `-i` takes an image file or a directory. `-v`, `-c` and `-r` are refused for this task.
- `--save` writes the rendered images under `artifacts/cpp_example/`; `--save-dir`
  changes the base directory.
- `-h` lists every option.

The sample images come without a calibration file, so running them as they are shows
`DOPE 2D - pose unavailable`. For a 6DoF pose, set the camera file first:

```bash
export DOPE_CAMERA_CONFIG=/absolute/path/to/camera.json
./bin/dope-hope-ketchup_480x640_sync -i <your_image.jpg>
```

The file format is in
[CALIBRATION.md](../../../python_example/object_pose_estimation/dope/dope-hope-ketchup_480x640/CALIBRATION.md).

## Settings

`dope-hope-ketchup_480x640/config.json` is read automatically; `--config` selects
another file.

| Key | Effect |
|-----|--------|
| `conf_threshold` | Drops a candidate whose centre belief is below this value (default `0.0`). |
| `solve_pnp` | `false` skips PnP: keypoints only. |
| `object_size_cm` | Fixed to the Ketchup cuboid. Any other value stops the binary with an error. |
| `focal_length` | Must stay `null`. A value stops the binary with an error. |

## Result (`PoseResult`)

One `PoseResult` per candidate object.

| Field | Contents |
|-------|----------|
| `keypoints` | 9 points in pixels of the original image: corners 0–7, centre 8, each with its belief |
| `dope_valid` | 9 flags — which keypoints were found |
| `confidence` | belief at the centre peak |
| `dope_pose_status` | `calibrated`, `unavailable_no_calibration`, `incomplete_cuboid`, `disabled` or `pnp_failed` |
| `dope_R`, `dope_t` | rotation (3 × 3) and translation in centimetres; empty without a pose |
| `dope_projected` | the 9 cuboid points projected with the pose; empty without a pose |
| `dope_camera_matrix`, `dope_distortion` | the calibration used, scaled to the image size |

## Code

| Path | What it is |
|------|------------|
| `dope-hope-ketchup_480x640/dope-hope-ketchup_480x640_sync.cpp`, `_async.cpp` | entry points |
| `dope-hope-ketchup_480x640/factory/dope-hope-ketchup_480x640_factory.hpp` | postprocessor wrapper, visualizer, config checks |
| `src/postprocess/dope/` | peaks, grouping, camera file and PnP; shared with the Python `*_cpp_postprocess.py` entry points |
