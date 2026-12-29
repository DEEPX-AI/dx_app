# ZOD sample data (SFA3D demo frames)

These frames are from the [Zenseact Open Dataset (ZOD) Frames mini split](https://zod.zenseact.com/frames/).
Copyright © 2022 Zenseact AB. The data files in this directory are distributed
under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
See the [official ZOD licensing information](https://zod.zenseact.com/license/).

Each file keeps the ID of its ZOD frame as its name: `018591` (the default
demo input) and `065838`.

Changes for the DX-APP demo:

- Kept the anonymized front camera keyframes, rectified the fisheye projection,
  resized the images and encoded them as JPEG.
- Rotated each keyframe scan into vehicle-forward, vehicle-left and up axes
  while retaining the LiDAR origin. Exported x, y, z and normalized intensity
  as little-endian float32 records. Omitted timestamp and diode fields.
- Exported camera projection and LiDAR-to-camera calibration for the rotated
  points in the KITTI-compatible layout expected by the SFA3D example.
- Converted selected 3D annotations to the supported KITTI label classes and
  projected the 3D boxes to obtain 2D rectangles on the rectified images.

The two frames (018591 and 065838) come from the
[official ZOD Frames mini dataset](https://zod.zenseact.com/download/), exported with
zod 0.8.0 and dataclass-wizard 0.30.1.

These files are for demonstration. KITTI benchmark results use the official
KITTI benchmark.

## Required Zenseact notice

> For this dataset, Zenseact AB has taken all reasonable measures to remove all personally identifiable information, including faces and license plates. To the extent that you like to request removal of specific images from the dataset, please contact privacy@zenseact.com.
