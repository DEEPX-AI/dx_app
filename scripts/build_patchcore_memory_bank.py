#!/usr/bin/env python3
# Copyright (C) 2018- DEEPX Ltd. All rights reserved.
"""Build a PatchCore memory bank from known-good images, on the NPU.

PatchCore has no training step: it remembers what good parts look like. This
script is that memory. It runs every good image through the model, turns the
backbone features into patch embeddings exactly as the runtime does
(``PatchCorePostprocessor.embed``), keeps a representative subset of them
(greedy coreset selection, as amazon-science/patchcore-inspection's
ApproximateGreedyCoresetSampler) and writes the one file both example trees
search at runtime (``common/processors/memory_bank_format``).

The bank is encoded through the variant's OWN factory preprocessing and on the
NPU, not through a float model or a reimplemented resize: the rows must be what
the runtime will produce for the same picture, quantisation included.

It also measures the threshold. Each good image is scored against the bank
without its own rows; the highest of those scores is stored as ``normal_max``
and the runtime's default threshold is that times ``threshold_margin`` (1.1) --
a frame scoring above it has a patch clearly farther from the good set than any
good image had.

Usage::

    python scripts/build_patchcore_memory_bank.py \\
        --variant patchcore_224x224 \\
        --images path/to/good_images \\
        --out path/to/my_part.bin

Use at least 10 good images that show the part as the camera will see it; one
image's worth of patches is 784 rows, and ``--rows`` (default 1024) caps what is
kept.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "python_example"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_gallery_database import IMAGE_SUFFIXES, _shown, collect_images, find_variant_dir  # noqa: E402,F401


def greedy_coreset(rows: np.ndarray, count: int, seed: int = 0,
                   projection: int = 128, starts: int = 10) -> np.ndarray:
    """Indices of ``count`` rows that cover the set: k-centre greedy on a random
    projection, started from the mean distance to ``starts`` random rows
    (patchcore-inspection ApproximateGreedyCoresetSampler)."""
    rng = np.random.default_rng(seed)
    proj = (rng.standard_normal((rows.shape[1], projection)) / np.sqrt(projection)).astype(np.float32)
    points = rows @ proj
    sq = np.einsum("ij,ij->i", points, points)
    first = rng.choice(len(points), min(starts, len(points)), replace=False)
    d0 = sq[:, None] - 2.0 * points @ points[first].T + sq[first][None, :]
    dist = np.sqrt(np.maximum(d0, 0.0)).mean(axis=1)
    picked = np.empty(count, dtype=np.int64)
    for k in range(count):
        j = int(np.argmax(dist))
        picked[k] = j
        d = sq - 2.0 * (points @ points[j]) + sq[j]
        np.minimum(dist, np.sqrt(np.maximum(d, 0.0)), out=dist)
    return picked


def leave_one_out_scores(embeddings: list, bank: np.ndarray, owner: np.ndarray) -> np.ndarray:
    """Each good image's score against the bank WITHOUT its own rows.

    Scored against the whole bank, an image whose patches were kept finds
    itself at distance 0 and every good image looks perfect."""
    from common.processors.patchcore_postprocessor import nearest_squared_distance

    scores = np.zeros(len(embeddings), dtype=np.float32)
    for i, emb in enumerate(embeddings):
        others = bank[owner != i]
        if len(others) == 0:
            raise SystemExit("[DXAPP] [ERROR] every kept row comes from one image; "
                             "use more good images")
        scores[i] = float(nearest_squared_distance(emb, others).max())
    return scores


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", default="patchcore_224x224", help="the .dxnn stem")
    ap.add_argument("--images", required=True, nargs="+",
                    help="folder(s) or file(s) of known-GOOD images")
    ap.add_argument("--out", required=True, help="destination .bin")
    ap.add_argument("--models-dir", default=str(ROOT / "assets" / "models"))
    ap.add_argument("--rows", type=int, default=1024,
                    help="patch embeddings to keep (default 1024, about 4 MB)")
    ap.add_argument("--seed", type=int, default=0, help="coreset selection seed")
    ap.add_argument("--limit", type=int, default=0, help="use at most N images (0 = all)")
    args = ap.parse_args()

    import cv2
    from dx_engine import InferenceEngine
    from common.processors.memory_bank_format import write_memory_bank
    from common.processors.patchcore_postprocessor import (
        DEFAULT_THRESHOLD_MARGIN, patchcore_embedding)
    from common.variant_config import build_processor, load_variant_config

    variant_dir = find_variant_dir(args.variant)
    spec = load_variant_config(str(variant_dir.parent), args.variant)
    dxnn = Path(args.models_dir) / f"{args.variant}.dxnn"
    if not dxnn.is_file():
        raise SystemExit(
            f"[DXAPP] [ERROR] model not found: {dxnn}\n"
            f"  Download it with:  ./setup_sample_models.sh --models {args.variant}")

    images = collect_images(args.images)
    if args.limit:
        images = images[:args.limit]
    if len(images) < 2:
        raise SystemExit("[DXAPP] [ERROR] a memory bank needs at least 2 good images "
                         "(10 or more recommended): the threshold is measured by "
                         "scoring each one against the others")

    iw, ih = int(spec["input_width"]), int(spec["input_height"])
    pre = build_processor(spec["preprocessor"], input_width=iw, input_height=ih,
                         config=spec.get("config") or {})
    preprocess = json.dumps(spec["preprocessor"].get("kwargs") or {}, sort_keys=True)
    engine = InferenceEngine(str(dxnn))

    print(f"[DXAPP] [INFO] variant  : {args.variant}")
    print(f"[DXAPP] [INFO] preproc  : {spec['preprocessor']['class']} {iw}x{ih}  kwargs={preprocess}")
    print(f"[DXAPP] [INFO] images   : {len(images)}")

    embeddings: list = []
    kept: list = []
    for i, path in enumerate(images, 1):
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            print(f"  [WARN] unreadable, skipped: {path}")
            continue
        tensor, _ = pre.process(img)
        maps = [np.asarray(o)[0] for o in engine.run([tensor])
                if getattr(o, "ndim", 0) == 4 and o.shape[0] == 1]
        if len(maps) != 2:
            raise SystemExit(f"[DXAPP] [ERROR] {args.variant} did not return two "
                             f"(1, C, H, W) feature maps; this is not a PatchCore backbone")
        layer2, layer3 = sorted(maps, key=lambda m: -m.shape[1] * m.shape[2])
        embeddings.append(patchcore_embedding(layer2, layer3))
        kept.append(path)
        if i % 10 == 0 or i == len(images):
            print(f"  encoded {i}/{len(images)}")
    if len(embeddings) < 2:
        raise SystemExit("[DXAPP] [ERROR] fewer than 2 readable images")

    patches = np.concatenate(embeddings)
    owner = np.repeat(np.arange(len(embeddings)), [len(e) for e in embeddings])
    count = min(int(args.rows), len(patches))
    if count < 1:
        raise SystemExit("[DXAPP] [ERROR] --rows must be at least 1")
    picked = np.sort(greedy_coreset(patches, count, seed=args.seed)) if count < len(patches) \
        else np.arange(len(patches))
    bank, bank_owner = patches[picked], owner[picked]

    scores = leave_one_out_scores(embeddings, bank, bank_owner)
    normal_max = float(scores.max())

    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    rel = [str(_shown(p)) for p in kept]
    write_memory_bank(out, bank, normal_max, len(kept), args.variant, preprocess, rel)

    print(f"[DXAPP] [INFO] patches  : {len(patches)} from {len(kept)} images, kept {len(bank)}")
    print(f"[DXAPP] [INFO] good-image scores (leave-one-out): "
          f"min {scores.min():.3f}  median {np.median(scores):.3f}  max {normal_max:.3f}")
    print(f"[DXAPP] [INFO] normal_max: {normal_max:.3f}  -> threshold "
          f"{normal_max * DEFAULT_THRESHOLD_MARGIN:.3f} at the default threshold_margin "
          f"{DEFAULT_THRESHOLD_MARGIN}")
    print(f"[DXAPP] [INFO] wrote {_shown(out)}: {bank.shape[0]} x {bank.shape[1]}-d, "
          f"{out.stat().st_size:,d} B")
    print(f"[DXAPP] [INFO] use it: set \"memory_bank\": \"{_shown(out)}\" in the "
          f"example's config.json (both trees)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
