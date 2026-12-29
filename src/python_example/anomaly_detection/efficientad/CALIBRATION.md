# EfficientAD: the three networks and their calibration

EfficientAD ([paper](https://arxiv.org/abs/2303.14535), reference implementation
[nelson1425/EfficientAD](https://github.com/nelson1425/EfficientAD)) is three networks
that look at the same 256 x 256 frame:

| Model | What it is | Output |
|---|---|---|
| `efficientad-m-teacher_256x256` | A fixed feature extractor (PDN-medium). Not trained on your part. | `teacher_features` 384 x 56 x 56 (Model Zoo files: 64 x 64) |
| `efficientad-m-student_256x256` | Trained on good images to predict the teacher (first 384 channels) and the autoencoder (last 384). | `student_features` 768 x 56 x 56 (64 x 64) |
| `efficientad-m-autoencoder_256x256` | Trained on good images to reproduce the teacher's features through a 64-value bottleneck. | `autoencoder_features` 384 x 56 x 56 (64 x 64) |

On a good frame the student predicts both targets well. On a defect it does not: it has
never seen one, so it disagrees with the teacher (a local defect: a scratch, a stain)
or with the autoencoder (a defect of arrangement: a missing or misplaced part). The
anomaly map is those two disagreements. Whichever of the three `-m` names, the example
loads the other two from the same folder.

## Two sets of model files

| | Model Zoo files (default) | DEEPX-trained files (opt-in) |
|---|---|---|
| Download | `./setup.sh`, or `./setup_sample_models.sh --models efficientad-m-teacher_256x256,efficientad-m-student_256x256,efficientad-m-autoencoder_256x256` | `./setup_sample_models.sh --efficientad-trained`, after agreeing to the license notice of the student and the autoencoder |
| License | as listed in MODELS.md (Apache-2.0) | student, autoencoder: the DEEPX notice; teacher: Apache-2.0, its original license |
| Student, autoencoder | untrained | trained by DEEPX on capsule images like those of `sample/patchcore` |
| Map | 64 x 64 | 56 x 56 |
| What the example shows | where this frame differs most, labelled `relative severity`; no verdict | `OK` or `DEFECT  score <s> / threshold <t>` |

Both sets use the same file names, and the example tells them apart by the size of the
map, which the calibration file records. With the Model Zoo files it does not use the
calibration (it belongs to the trained files) and says so once when it starts:

```
[DXAPP] [INFO] EfficientADPostprocessor - the models give a 64x64 map; calibration 'efficientad-m_256x256.json' was measured on 56x56, so it is not used: the map is relative to each frame and there is no OK / DEFECT verdict.
  The Model Zoo's EfficientAD files (the default download) have an untrained student and autoencoder. To try the full workflow, download the files DEEPX trained on the sample capsules (you are asked to agree to their license notice):
    ./setup_sample_models.sh --efficientad-trained
```

### Getting the trained files: the license notice

The trained files are not Model Zoo files. They are in one archive beside the zoo,
`https://sdk.deepx.ai/res/assets/dxapp-test/anomaly-detection-trained/efficientad-m_256x256_capsule-v1.tar.gz`,
with their ONNX and DX-COM settings, and are downloaded only on request:

```bash
./setup_sample_models.sh --efficientad-trained     # also: ./setup.sh --efficientad-trained
```

The downloader first shows the usual third-party license notice, then the notice of these
files, and asks:

```
  I agree to the EfficientAD trained-model license notice [y/n] >
```

- `y` downloads the three files and puts them in place of the Model Zoo files of the same
  names (even with `--no-force`).
- `n`, or closing the input, cancels: nothing is downloaded and the files already there stay.
- A run without a terminal downloads nothing: unlike the third-party notice, this one is
  never agreed to by default.

The notice covers only the two networks DEEPX trained, the student and the autoencoder
(trained on images DEEPX generated): they are provided as-is, for evaluation of this
example only, and are not licensed for commercial use. The teacher in the same download
is `teacher_medium.pth` of nelson1425/EfficientAD and keeps its original license,
Apache-2.0. The full text is in the DX-APP documentation, *Appendix: Third-Party License
Notice*, section *DEEPX-trained EfficientAD-M models*
(`docs/source/docs/Appendix_Third_Party_License.md`).

**The trained student and autoencoder know one product**: the green capsules of
`sample/patchcore`, and only pictures like those. On any other subject every frame is
reported as a defect, which is the correct answer to the question the model was trained
to ask. For your own part you train your own student and autoencoder
([below](#train-the-networks-for-your-own-part)).

To go back to the Model Zoo files, download them again with the `--models` command in the
table above.

## Run the sample

```bash
# Python
python src/python_example/anomaly_detection/efficientad/efficientad-m-student_256x256/efficientad-m-student_256x256_sync.py \
  --model assets/models/efficientad-m-student_256x256.dxnn \
  --image sample/patchcore/burnt_01.jpg

# C++
./bin/efficientad-m-student_256x256_sync \
  -m assets/models/efficientad-m-student_256x256.dxnn \
  -i sample/patchcore/burnt_01.jpg
```

With the trained files the frame is labelled `OK|DEFECT  score <s> / threshold <t>`, and
the heat map is on a fixed scale: the threshold is mid-scale, twice the threshold
saturates. A good frame stays cold; it is not stretched to its own maximum. With the Model
Zoo files the frame is labelled `relative severity <s>` and the map is stretched to each
frame.

Measured on a DX-M1 (DX-RT 3.5.0), 16 capsule test images (8 good, 8 defect) in Python
and C++, sync, async and the `*_cpp_postprocess` scripts:

| Files | Good (8) | Defect (8) |
|---|---|---|
| Model Zoo | relative, score 0.0053 to 0.0054 | relative, score 0.0053 to 0.0056 |
| DEEPX-trained | all `OK`, score 0.065 to 0.113 | all `DEFECT`, score 2.81 to 4.49 |

Threshold of the trained files: 0.183. Python and C++ give the same score on every image.

## What the calibration file is

The two disagreement maps have no scale of their own. The reference implementation
gives them one from good images: the 90 % point of each map over those images becomes
0 and the 99.5 % point becomes 0.1. `sample/efficientad/efficientad-m_256x256.json`
holds those four quantiles and `normal_max`, the highest score any of the good images
then reached. It was measured **on the NPU**, with the example's own preprocessing,
because quantisation moves the disagreement of good images and the constants have to
describe what the runtime produces.

Without a calibration file, or with model files it was not measured on (the Model Zoo's),
the example still runs, but it can only normalise each map against its own frame: the
picture shows where this frame disagrees most, the number is labelled "relative", and
there is no verdict.

## Calibrate your own networks

1. Collect good images only, and not the ones the networks were trained on. On their
   own training images the student and the autoencoder agree better than on any new
   frame; the quantiles then come out too low and good parts are reported as defects.
   Use at least 10; 20 to 50 that cover the normal variation is better.
2. Measure. This runs every image through the three models on the NPU:

   ```bash
   python scripts/calibrate_efficientad.py \
     --images path/to/good_images \
     --out path/to/my_part.json
   ```

   It prints the quantiles, the scores of the good images and the threshold.
3. Point the example at it. Either pass a config file,

   ```bash
   echo '{"calibration": "path/to/my_part.json"}' > my_part.json
   python .../efficientad-m-student_256x256_sync.py --model ... --image ... --config my_part.json
   ./bin/efficientad-m-student_256x256_sync -m ... -i ... --config my_part.json
   ```

   or change `calibration` in the three variants' `config.json`, in both trees. The
   path may be absolute or relative to the dx_app root.

## Settings

| Key | Default | Meaning |
|---|---|---|
| `calibration` | `sample/efficientad/efficientad-m_256x256.json` | The calibration file. |
| `threshold_margin` | `1.1` | Threshold = the calibration's `normal_max` times this. |
| `threshold` | unset | A fixed threshold. Replaces the one derived from the calibration. |

## What is computed

Following nelson1425/EfficientAD `predict()` and `test()`:

1. **Preprocess**: resize to 256 x 256 (the model's compile setting).
2. **Disagreements**, per cell of the 56 x 56 grid, averaged over the 384 channels:
   `st = mean((teacher - student[:384])^2)`, `ae = mean((autoencoder - student[384:])^2)`.
   The teacher's normalisation (the mean and deviation of its features on the training
   images) is folded into the teacher model's last convolution, so nothing else is
   needed beside the three files.
3. **Scale**: `st = 0.1 * (st - q_st_start) / (q_st_end - q_st_start)`, the same for
   `ae`, then `0.5 * st + 0.5 * ae`.
4. **Score**: the largest cell of that map.
5. **Map**: the networks run without padding, so the 56 x 56 map covers the input minus
   16 pixels on every side. It is zero-padded back to 64 x 64 and resized to the image,
   so a response is drawn where it is.

## Train the networks for your own part

The teacher is used as it is (`models/teacher_medium.pth` of the reference
implementation, Apache-2.0). The student and the autoencoder are trained on good images
of your part with the reference implementation's `efficientad.py --model_size medium`;
no defect image is needed. Then:

1. Export the three networks to ONNX at 1 x 3 x 256 x 256. Fold the teacher's
   normalisation into its last convolution: weight divided by the deviation, bias
   `(bias - mean) / deviation`, per output channel.
2. Compile each with DX-COM, calibrating on your good images with the preprocessing
   `resize 256 -> BGR2RGB -> div 255 -> normalize (ImageNet mean / deviation)`. Compile
   the autoencoder with `--aggressive_partitioning`: its bilinear upsampling uses
   non-integer factors, which the NPU does not run, and without the option the whole
   decoder is left on the CPU.
3. Name the files `efficientad-m-{teacher,student,autoencoder}_256x256.dxnn`, put them
   in one folder and calibrate as above.

How the trained files were made, with the numbers they reach on the NPU, is in
[sample/efficientad/SOURCE.md](../../../../sample/efficientad/SOURCE.md).
