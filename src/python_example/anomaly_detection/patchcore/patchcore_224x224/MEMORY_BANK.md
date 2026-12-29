# PatchCore memory bank

`patchcore_224x224.dxnn` is the backbone only (Wide-ResNet50-2 up to layer3). It does
not know what a good part looks like. PatchCore has no training step for that: it
keeps patch features of known-good images in a **memory bank** and scores a new frame
by how far each of its patches is from the nearest patch in the bank.

So this example needs two things: the model and a memory bank built from good images
of **your** part, seen the way **your** camera sees it. The bank that ships with the
example is built from good images of the sample capsules (see `sample/patchcore/SOURCE.md`)
and is only valid for pictures like those. On any other subject every frame is reported as a defect,
which is the correct answer to the question the bank asks.

## Run the sample

```bash
./setup_sample_models.sh --models patchcore_224x224

# Python
python src/python_example/anomaly_detection/patchcore/patchcore_224x224/patchcore_224x224_sync.py \
  --model assets/models/patchcore_224x224.dxnn \
  --image sample/patchcore/burnt_01.jpg

# C++
./bin/patchcore_224x224_sync \
  -m assets/models/patchcore_224x224.dxnn \
  -i sample/patchcore/burnt_01.jpg
```

The frame is labelled `OK|DEFECT  score <s> / threshold <t>`, and the heat map
is on a fixed scale: the threshold is mid-scale, twice the threshold saturates. A good
frame stays cold; it is not stretched to its own maximum.

## Build a bank for your own part

1. Collect good images only. Use at least 10; 20 to 50 that cover the normal variation
   (position, lighting, lot) is better. One defective image in the set teaches the bank
   that the defect is normal.
2. Build the bank. This runs every image through the model on the NPU, with the same
   preprocessing as the example:

   ```bash
   python scripts/build_patchcore_memory_bank.py \
     --variant patchcore_224x224 \
     --images path/to/good_images \
     --out path/to/my_part.bin
   ```

   It prints the scores of the good images and the threshold it stored.
3. Point the example at it. Either pass a config file,

   ```bash
   echo '{"memory_bank": "path/to/my_part.bin"}' > my_part.json
   python .../patchcore_224x224_sync.py --model ... --image ... --config my_part.json
   ./bin/patchcore_224x224_sync -m ... -i ... --config my_part.json
   ```

   or change `memory_bank` in this folder's `config.json` and in the C++ one
   (`src/cpp_example/anomaly_detection/patchcore/patchcore_224x224/config.json`). The
   path may be absolute or relative to the dx_app root.

## Settings

| Key | Default | Meaning |
|---|---|---|
| `memory_bank` | `sample/patchcore/patchcore_224x224.bin` | The bank file. |
| `threshold_margin` | `1.1` | Threshold = the bank's `normal_max` times this. `normal_max` is the highest score any of the good images reached against the rest of the bank. |
| `threshold` | unset | A fixed threshold. Replaces the one derived from the bank. |

`build_patchcore_memory_bank.py --rows N` sets how many patch features are kept
(default 1024, a 4 MB file). The nearest-patch search is the cost of the postprocess
and grows with `N`. A part that always sits in the same place needs few rows; a scene
that varies (loose parts in any position) needs more. Raise it when good frames score
close to the threshold.

## What is computed

Following [amazon-science/patchcore-inspection](https://github.com/amazon-science/patchcore-inspection)
with `layer2` + `layer3`, patch size 3 and one nearest neighbour:

1. **Preprocess**: resize to 256 x 256, centre crop 224 x 224 (the model's compile
   setting). The outer 12.5 % of the frame on each side is not examined, and the heat
   map leaves it empty.
2. **Patch embedding**: `feat_layer2` (512 x 28 x 28) and `feat_layer3`
   (1024 x 14 x 14) become 784 vectors of 1024 values, one per 8 x 8 pixel cell.
3. **Score**: the squared L2 distance of each vector to its nearest row in the bank.
   The image score is the largest of the 784.
4. **Map**: the 28 x 28 scores, bilinear to 224 x 224, Gaussian blur (sigma 4).

The bank is a subset of the good images' patch vectors chosen by greedy coreset
selection. The file format is described in
`src/python_example/common/processors/memory_bank_format.py`; the Python and C++
examples read the same file.

A bank is tied to the model and the preprocessing it was built with. A bank built by
another model is refused. If you change the preprocessing, rebuild the bank.
