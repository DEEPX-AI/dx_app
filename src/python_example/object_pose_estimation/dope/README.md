# DOPE Hope-Ketchup — 6DoF object pose estimation example

This example finds the eight corners and the centre of the HOPE "Ketchup" bottle's
bounding cuboid in an image. With a camera calibration file it also solves the 6DoF
pose (rotation and translation in centimetres) and draws the projected cuboid.
There are four Python entry points and two C++ entry points; all six give the same
result.

| Item | Value |
|------|-------|
| Model | `dope-hope-ketchup_480x640` (`dope-hope-ketchup_480x640.dxnn`) |
| Task type | `object_pose_estimation` |
| Input | RGB UINT8 image, resized to 640 × 480 without keeping the aspect ratio |
| Output | `[1, 25, 60, 80]` — channels 0–8 belief maps (8 corners + centre), channels 9–24 affinity fields |
| Object | HOPE Ketchup only; the cuboid size is fixed |
| Sample images | `sample/dope/000000.png`, `000001.png`, `000003.png` |

> **Non-commercial.** The model weights and the sample images are under
> non-commercial licences. See the [model card](dope-hope-ketchup_480x640/README.md)
> and [`sample/dope/SOURCE.md`](../../../../sample/dope/SOURCE.md).

---

## What the example does

1. **Peaks.** Each belief map is smoothed (Gaussian, σ = 3) and every local maximum
   with a belief of 0.1 or more becomes a peak, refined to sub-pixel position. A map
   can have several peaks.
2. **Grouping.** Every centre peak starts one candidate object. A corner peak joins
   the candidate its affinity vector points at; if several match, the nearest one.
3. **Pose.** A candidate with all eight corners and the centre is solved with PnP
   against the fixed Ketchup cuboid, using the camera calibration you supply.

Differences from [NVlabs/Deep_Object_Pose](https://github.com/NVlabs/Deep_Object_Pose):
the grouping code is an independent implementation, and the image is resized directly
to 640 × 480. A candidate with a missing corner is still returned, as 2D points
without a pose.

**The example never guesses the camera.** Without a calibration file it returns 2D
points only. The sample images come without a calibration file, so running them as
they are shows `DOPE 2D - pose unavailable`.

---

## 1. Prerequisites

```bash
./install.sh && ./build.sh                       # C++ examples + dx_postprocess module
./setup.sh --models dope-hope-ketchup_480x640    # download the model
```

The `*_cpp_postprocess.py` entry points use the `dx_postprocess` pybind11 module.
After editing `src/postprocess/dope/`, run `./build.sh` again so the module is rebuilt.

---

## 2. Layout

```
src/python_example/object_pose_estimation/dope/
├── README.md                                              # this file
└── dope-hope-ketchup_480x640/
    ├── README.md, model.html, result.webp                 # model card (generated)
    ├── CALIBRATION.md                                     # camera file reference
    ├── config.json                                        # settings (section 5)
    ├── factory/                                           # builds the pre/postprocessor and visualizer
    ├── custom_ops.py                                      # factory code the config cannot express
    ├── dope-hope-ketchup_480x640_sync.py                  # Python sync
    ├── dope-hope-ketchup_480x640_async.py                 # Python async
    ├── dope-hope-ketchup_480x640_sync_cpp_postprocess.py  # Python sync + C++ postprocess
    └── dope-hope-ketchup_480x640_async_cpp_postprocess.py # Python async + C++ postprocess

src/python_example/common/processors/dope_postprocessor.py   # peaks, grouping, pose
src/python_example/common/processors/_dope_geometry.py       # cuboid, camera file, PnP
src/python_example/common/visualizers/dope_visualizer.py     # drawing
src/postprocess/dope/                                        # C++ peaks, grouping, pose
src/cpp_example/object_pose_estimation/dope/dope-hope-ketchup_480x640/   # C++ example
sample/dope/                                                 # sample images
```

---

## 3. How to run

Run from the dx_app root. Input is an image file or a directory of images; video,
camera and RTSP input are refused for this task.

```bash
V=src/python_example/object_pose_estimation/dope/dope-hope-ketchup_480x640

# Python
python $V/dope-hope-ketchup_480x640_sync.py                  -i sample/dope/000000.png
python $V/dope-hope-ketchup_480x640_async.py                 -i sample/dope
python $V/dope-hope-ketchup_480x640_sync_cpp_postprocess.py  -i sample/dope/000000.png
python $V/dope-hope-ketchup_480x640_async_cpp_postprocess.py -i sample/dope

# C++
./bin/dope-hope-ketchup_480x640_sync  -i sample/dope/000000.png
./bin/dope-hope-ketchup_480x640_async -i sample/dope

# no window, write the rendered images
python $V/dope-hope-ketchup_480x640_sync.py -i sample/dope --no-display --save
```

- `-m` is optional; the default is `assets/models/dope-hope-ketchup_480x640.dxnn`.
- `--config` is optional; the default is `config.json` of the example's own folder.
- Without `-i`, the C++ binaries run `sample/dope/000000.png`. The Python scripts
  print the command to use and exit without running.
- `-h` lists every option.

To get a 6DoF pose, set the camera file first (section 6):

```bash
export DOPE_CAMERA_CONFIG=/absolute/path/to/camera.json
python $V/dope-hope-ketchup_480x640_sync.py -i <your_image.jpg>
```

---

## 4. Output (`DopeResult`)

The postprocessor returns one `DopeResult` per candidate object, so a frame can have
none, one or several.

| Field | Contents |
|-------|----------|
| `keypoints` | `(9, 2)` coordinates normalized to `[0, 1]`: corners 0–7, centre 8. A missing corner is `(0, 0)`. |
| `valid_mask` | `(9,)` bool — which keypoints were found |
| `centroid` | `(2,)` the centre, same as `keypoints[8]` |
| `confidence` | belief at the centre peak |
| `all_conf` | `(9,)` belief at each keypoint |
| `pose` | `{'R': (3, 3), 't': (3,), 'rvec', 'tvec'}` with `t` in centimetres, or `None` |
| `pose_status` | why `pose` is or is not filled (table below) |
| `camera_matrix`, `distortion` | the calibration used, scaled to the image size, or `None` |
| `image_width`, `image_height` | size of the original image |

| `pose_status` | Meaning |
|---------------|---------|
| `calibrated` | pose solved with the camera file |
| `unavailable_no_calibration` | all nine keypoints found, no camera file set |
| `incomplete_cuboid` | a corner is missing; 2D points only, with or without a camera file |
| `disabled` | `solve_pnp` is `false` |
| `pnp_failed` | PnP gave no solution in front of the camera |

`R` and `t` are in OpenCV camera axes. The C++ examples carry the same data in
`PoseResult` (`dope_pose_status`, `dope_valid`, `dope_R`, `dope_t`); the
[C++ page](../../../cpp_example/object_pose_estimation/dope/README.md) lists the fields.

---

## 5. `config.json` settings

| Key | Default | Effect |
|-----|---------|--------|
| `conf_threshold` | `0.0` | Drops a candidate whose centre belief is below this value. Centre peaks under 0.1 are never produced, so values up to 0.1 change nothing. `sample/dope/000000.png` scores 0.11; a threshold of 0.2 removes it. |
| `solve_pnp` | `true` | `false` skips PnP: keypoints only, `pose_status` is `disabled`. |
| `object_size_cm` | Ketchup `[14.86, 4.34, 6.45]` | **Fixed.** The model was trained for this cuboid. Any other value stops the example with an error. |
| `focal_length` | `null` | **Must stay `null`.** A focal length alone is not a calibration; a value stops the example with an error. Use the camera file. |
| `subpixel_refine` | `true` | Not read. Peaks are always refined. |

The settings apply to all six entry points.

---

## 6. Camera calibration

Set `DOPE_CAMERA_CONFIG` to a JSON file with the calibration of the camera that took
the image:

```json
{
  "camera_matrix": [[1390.53, 0, 964.957], [0, 1386.99, 522.586], [0, 0, 1]],
  "distortion": [0, 0, 0, 0, 0],
  "width": 1920,
  "height": 1080
}
```

- `camera_matrix` is in pixels of a `width` × `height` image. The example scales it
  to the size of each input image, so give the values for the original image, not
  for 640 × 480.
- `distortion` holds OpenCV coefficients; leave it out for a rectified image.
- A HOPE per-image annotation file is accepted as it is (`camera.intrinsics`,
  `camera.width`, `camera.height`).
- A file that is set but cannot be used stops the example with an error. It never
  falls back to a guessed camera.

[CALIBRATION.md](dope-hope-ketchup_480x640/CALIBRATION.md) has the full contract.

---

## 7. Visualization

- A magenta dot on every keypoint that was found.
- Green lines: the 12 cuboid edges and an X across one face.
  - With a pose, the lines are the cuboid projected from `R` and `t`.
  - Without a pose, the lines join the detected 2D points, and only where both ends
    were found.
- Top-left label: `DOPE calibrated pose` when any candidate has a pose, otherwise
  `DOPE 2D - pose unavailable`.

---

## 8. Troubleshooting

| Symptom | Cause and fix |
|---------|---------------|
| Label says `DOPE 2D - pose unavailable`, `pose` is `None` | No camera file: set `DOPE_CAMERA_CONFIG` (section 6). If it is set, the candidate is missing a corner (`pose_status` is `incomplete_cuboid`); the object is probably occluded or cut off by the image edge. |
| Error about `focal_length` or "fixed Ketchup dimensions" | `config.json` was changed. Restore `focal_length: null` and the original `object_size_cm` (section 5). |
| Error about the calibration file | The file has no `camera_matrix` / `camera.intrinsics`, or the matrix is not a valid 3 × 3 pinhole matrix. |
| Nothing is drawn | No centre peak reached 0.1, or `conf_threshold` is above the object's score. |
| Several boxes in one image | Each centre peak is one candidate. Raise `conf_threshold` to keep the strong ones. |
| Distance in `t` looks wrong | The calibration belongs to another camera or another resolution. `width` / `height` must be the size the matrix was measured for. |
| Python and `*_cpp_postprocess.py` results differ | `src/postprocess/dope/` was edited and `dx_postprocess` was not rebuilt. Run `./build.sh` again. |
| "supports image input only" | `-v`, `-c` and `-r` are refused for this task. Use `-i`. |
