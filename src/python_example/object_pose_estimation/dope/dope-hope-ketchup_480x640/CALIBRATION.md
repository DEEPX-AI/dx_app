# DOPE calibrated pose

The four Python entry points and two C++ entry points use the same camera-file
contract. Before each invocation, set `DOPE_CAMERA_CONFIG` to a JSON file containing
calibration for that image or camera. The environment variable applies only to
DOPE. It is not inferred from the filename.

```bash
export DOPE_CAMERA_CONFIG=/absolute/path/to/camera.json
python src/python_example/object_pose_estimation/dope/dope-hope-ketchup_480x640/dope-hope-ketchup_480x640_sync.py \
  --model assets/models/dope-hope-ketchup_480x640.dxnn --image image.jpg --no-display --save
# The same environment variable works with *_async.py, *_cpp_postprocess.py,
# and bin/dope-hope-ketchup_480x640_{sync,async}.
```

Camera JSON example (OpenCV camera axes, pixel intrinsics):

```json
{
  "camera_matrix": [[1390.53, 0, 964.957], [0, 1386.99, 522.586], [0, 0, 1]],
  "distortion": [0, 0, 0, 0, 0],
  "width": 1920,
  "height": 1080
}
```

HOPE per-image annotation JSON is also accepted directly: its `camera.intrinsics`,
`camera.width`, and `camera.height` are read. Missing distortion means a rectified
pinhole image with zero distortion; provide the OpenCV coefficients explicitly
when the image is not rectified. Calibration width/height describe the reference
resolution; K is scaled independently in x/y to the original input image size.
The model uses RGB uint8 and direct resize. Keypoints are restored to that original
image coordinate system before PnP; pass K for the original image, not 640x480.

Without a camera file, the examples produce 2D landmarks and `pose=null`, with
`pose_status="unavailable_no_calibration"`. Invalid calibration raises an error;
it never falls back to guessed focal length. A scalar `focal_length` is not full
calibration and is rejected. The visualizer does not perform hidden pose solves.

The decoder finds local belief peaks and associates vertices to centroids using
affinity directions. An incomplete cuboid remains a 2D diagnostic result with
`pose_status="incomplete_cuboid"`; PnP requires all eight associated corners and
centroid. Multiple candidates may exist, so evaluation must match candidates to
GT instead of always taking detection zero. A calibrated pose has `R` (3x3), `t`
(3 values, centimeters), `has_pose=true`, and `pose_status="calibrated"` in verify
JSON. The cuboid frame matches DOPE's fixed HOPE Ketchup dimensions. This does not
establish the transform to another dataset's mesh frame or an official ADD score.

`conf_threshold` and `solve_pnp` model config options apply to Python, C++, and
Python with C++ postprocessing; `solve_pnp=false` reports `pose_status="disabled"`.
This compiled model supports only its fixed Ketchup cuboid size; a different
`object_size_cm` is rejected instead of silently changing physical scale.

For compatibility, `dx_postprocess.DOPEPostProcess.postprocess()` retains its
legacy single-global-argmax `(9,3)` array API. The examples use the new
`postprocess_groups()` API; `solve_dope_pose()` computes the native calibrated
pose from normalized grouped landmarks and the original image dimensions.
The grouping implementation is independent; no NVlabs source was copied.
