# sample/efficientad

`efficientad-m_256x256.json` is the calibration of the three EfficientAD-M models
(`efficientad-m-{teacher,student,autoencoder}_256x256.dxnn`): the four quantiles and
`normal_max` that give the anomaly map its scale, and the size of the map those models
give (56 x 56), by which the examples recognise them. What it is for and how to make one
for other networks is in
[CALIBRATION.md](../../src/python_example/anomaly_detection/efficientad/CALIBRATION.md).

## How the file was made

`scripts/calibrate_efficientad.py`, on a DX-M1 with DX-RT 3.5.0: the 32 good capsule
images the PatchCore memory bank is built from (see `sample/patchcore/SOURCE.md`), run
through the three models on the NPU with the example's own preprocessing. None of the 32
was a training image.

## Where the models are

In one archive, with their ONNX and DX-COM settings:
`https://sdk.deepx.ai/res/assets/dxapp-test/anomaly-detection-trained/efficientad-m_256x256_capsule-v1.tar.gz`.
They are not Model Zoo files: the Model Zoo's files of the same names are a different,
untrained set, and those are what `setup.sh` and `scripts/modelzoo_manifest.json`
download by default. These are an opt-in:
`./setup_sample_models.sh --efficientad-trained` shows the license notice of the student
and the autoencoder, and only after the user agrees (`y`) takes the
three `.dxnn` out of the archive (`download_models.EFFICIENTAD_TRAINED_ARCHIVE`) in place
of the Model Zoo's. The notice is in `docs/source/docs/Appendix_Third_Party_License.md`,
section "DEEPX-trained EfficientAD-M models".

| File | License |
|---|---|
| `efficientad-m-student_256x256`, `efficientad-m-autoencoder_256x256` | The DEEPX notice above: evaluation of this example only, not for commercial use |
| `efficientad-m-teacher_256x256` | Apache-2.0, the original license of nelson1425/EfficientAD `teacher_medium.pth` |

This calibration belongs to these files only. With the Model Zoo's files (a 64 x 64 map,
not the 56 x 56 recorded here) the examples do not use it and run uncalibrated.

## How the models were made

| | |
|---|---|
| Architecture | EfficientAD-M (PDN-medium teacher and student, autoencoder), [nelson1425/EfficientAD](https://github.com/nelson1425/EfficientAD) at `fcab5146`, Apache-2.0 |
| Teacher | `models/teacher_medium.pth` of that repository, unchanged apart from two lossless steps: weights below 1e-30 in magnitude set to 0, and the feature normalisation (mean and deviation over the training images) folded into the last convolution |
| Student, autoencoder | Trained by DEEPX on 300 good capsule images, 3500 steps, Adam 1e-4, the reference implementation's losses |
| Training images | Made by DEEPX the same way as the PatchCore sample images (see `sample/patchcore/SOURCE.md`), layout seeds 1001 to 1300. No MVTec AD image was used |
| Input | 256 x 256, resized from 512 x 512 |
| Compiler | DX-COM 2.4.0, calibration on 100 of the training images; the autoencoder with `--aggressive_partitioning` |

## What they reach

Measured on the NPU (DX-M1, DX-RT 3.5.0), threshold = `normal_max` x 1.1 = 0.183.
None of these images was used for training or for the calibration.

| Images | Count | Score | Wrong verdicts |
|---|---|---|---|
| Good | 88 | 0.046 to 0.156 | 0 |
| Defect (burnt, discoloured, stain, foreign object) | 48 | 2.65 to 4.59 | 0 |

Image AUROC 1.000, pixel AUROC 0.999 (136 images, 48 masks). The same models in ONNX
on the CPU give the same two numbers.

These numbers describe green capsules on this background. They say nothing about any
other product: for that the student and the autoencoder are trained again.
