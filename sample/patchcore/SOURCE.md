# sample/patchcore -- PatchCore demo images and memory bank

Green soft-gel capsules on a grey surface, made by DEEPX for the `patchcore_224x224`
example. **No dataset image and no third-party photograph was used.**

| Path | Content |
| --- | --- |
| `burnt_01.jpg`, `burnt_02.jpg` | Defect images: a charred capsule with soot around it. `burnt_01.jpg` is the example's default input. |
| `patchcore_224x224.bin` | The memory bank the example loads by default. |
| `SDXL_LICENSE.md` | The licence of the generating model, as downloaded with it. |

The memory bank is built from 32 good images of the same capsules, which DEEPX made the
same way as the two images here: one output of Stable Diffusion XL base 1.0, re-arranged
and edited with OpenCV. The good images are not part of this package; to build a bank for
your own part, see
[MEMORY_BANK.md](../../src/python_example/anomaly_detection/patchcore/patchcore_224x224/MEMORY_BANK.md).

## Licence

The images are outputs of Stable Diffusion XL base 1.0, edited by DEEPX. The model's
licence is the CreativeML Open RAIL++-M License (a copy is in
[SDXL_LICENSE.md](SDXL_LICENSE.md),
[source](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/blob/main/LICENSE.md)).
