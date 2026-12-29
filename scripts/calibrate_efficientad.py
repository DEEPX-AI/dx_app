#!/usr/bin/env python3
# Copyright (C) 2018- DEEPX Ltd. All rights reserved.
"""Measure EfficientAD's map normalisation and threshold from known-good images, on the NPU.

EfficientAD's three networks give two disagreement maps (student against teacher,
student against autoencoder). On their own those numbers have no scale. The
reference implementation (nelson1425/EfficientAD ``map_normalization``) fixes one
from good images: the 90 % and 99.5 % points of each map become 0 and 0.1. This
script measures those four quantiles, and the highest score any of the good images
then reaches (``normal_max``; the example's default threshold is that times
``threshold_margin``, 1.1), and writes the one file both example trees read.

It runs the images through the variant's OWN factory preprocessing and on the NPU,
not through a float model: quantisation moves the disagreement of good images, and
the constants must describe what the runtime will produce for the same picture.

Use good images the student and the autoencoder were NOT trained on. On their own
training images the two agree better than on any new frame, the quantiles come out
too low, and good parts are reported as defects.

Usage::

    python scripts/calibrate_efficientad.py \\
        --images path/to/good_images \\
        --out path/to/my_part.json

Use at least 10 good images that show the part as the camera will see it.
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

from build_gallery_database import _shown, collect_images, find_variant_dir  # noqa: E402


def quantiles_of(st_maps: list, ae_maps: list) -> dict:
    """nelson1425/EfficientAD ``map_normalization``: q0.9 and q0.995 of each branch."""
    st = np.concatenate([m.ravel() for m in st_maps])
    ae = np.concatenate([m.ravel() for m in ae_maps])
    return {
        "q_st_start": float(np.quantile(st, 0.9)),
        "q_st_end": float(np.quantile(st, 0.995)),
        "q_ae_start": float(np.quantile(ae, 0.9)),
        "q_ae_end": float(np.quantile(ae, 0.995)),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", default="efficientad-m-student_256x256",
                    help="the .dxnn stem of any one of the three networks")
    ap.add_argument("--images", required=True, nargs="+",
                    help="folder(s) or file(s) of known-GOOD images, not used for training")
    ap.add_argument("--out", required=True, help="destination .json")
    ap.add_argument("--models-dir", default=str(ROOT / "assets" / "models"))
    ap.add_argument("--limit", type=int, default=0, help="use at most N images (0 = all)")
    args = ap.parse_args()

    import cv2
    from dx_engine import InferenceEngine
    from common.processors.efficientad_postprocessor import (
        CALIBRATION_FORMAT, DEFAULT_THRESHOLD_MARGIN, EfficientADPostprocessor)
    from common.variant_config import build_processor, load_variant_config

    variant_dir = find_variant_dir(args.variant)
    spec = load_variant_config(str(variant_dir.parent), args.variant)
    roles = [str(r) for r in ((spec.get("config") or {}).get("roles") or [])]
    if sorted(roles) != ["autoencoder", "student", "teacher"]:
        raise SystemExit(f"[DXAPP] [ERROR] {args.variant} is not an EfficientAD variant: "
                         f"its config names no teacher / student / autoencoder roles")
    primary = roles[0]
    if f"-{primary}_" not in args.variant:
        raise SystemExit(f"[DXAPP] [ERROR] {args.variant}: the first role in config.roles "
                         f"({primary}) is not the network the variant is named after")
    models = {role: args.variant.replace(f"-{primary}_", f"-{role}_") + ".dxnn" for role in roles}
    for name in models.values():
        if not (Path(args.models_dir) / name).is_file():
            raise SystemExit(
                f"[DXAPP] [ERROR] model not found: {Path(args.models_dir) / name}\n"
                f"  Download it with:  ./setup_sample_models.sh --models {name[:-5]}")

    images = collect_images(args.images)
    if args.limit:
        images = images[:args.limit]
    if len(images) < 2:
        raise SystemExit("[DXAPP] [ERROR] calibration needs at least 2 good images "
                         "(10 or more recommended)")

    iw, ih = int(spec["input_width"]), int(spec["input_height"])
    pre = build_processor(spec["preprocessor"], input_width=iw, input_height=ih,
                         config=spec.get("config") or {})
    # Roles only: the calibration this run is about to write must not be read here.
    post = EfficientADPostprocessor(iw, ih, {"roles": roles})
    engines = [InferenceEngine(str(Path(args.models_dir) / models[role])) for role in roles]

    print(f"[DXAPP] [INFO] networks : {', '.join(models[r] for r in roles)}")
    print(f"[DXAPP] [INFO] preproc  : {spec['preprocessor']['class']} {iw}x{ih}")
    print(f"[DXAPP] [INFO] images   : {len(images)}")

    st_maps: list = []
    ae_maps: list = []
    kept: list = []
    for i, path in enumerate(images, 1):
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            print(f"  [WARN] unreadable, skipped: {path}")
            continue
        tensor, _ = pre.process(img)
        outputs = [np.asarray(engine.run([tensor])[0]) for engine in engines]
        st, ae, _ = post.raw_maps(outputs)
        st_maps.append(st)
        ae_maps.append(ae)
        kept.append(path)
        if i % 10 == 0 or i == len(images):
            print(f"  measured {i}/{len(images)}")
    if len(kept) < 2:
        raise SystemExit("[DXAPP] [ERROR] fewer than 2 readable images")

    calibration = quantiles_of(st_maps, ae_maps)
    post.calibration = calibration
    scores = np.array([float(post.combine(st, ae).max()) for st, ae in zip(st_maps, ae_maps)])
    normal_max = float(scores.max())
    if not normal_max > 0:
        raise SystemExit("[DXAPP] [ERROR] the good images give no positive score; "
                         "these are not the outputs of a trained EfficientAD")

    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    document = {
        "format": CALIBRATION_FORMAT,
        "models": models,
        "preprocess": f"{spec['preprocessor']['class']} {iw}x{ih}",
        "image_count": len(kept),
        # What these models give. The examples refuse other model files of the same
        # names (the Model Zoo's untrained ones give 64x64) instead of judging with them.
        "map_width": int(st_maps[0].shape[1]),
        "map_height": int(st_maps[0].shape[0]),
        "images": [str(_shown(p)) for p in kept],
        **calibration,
        "normal_max": normal_max,
    }
    out.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")

    print("[DXAPP] [INFO] quantiles: "
          + "  ".join(f"{k} {v:.5f}" for k, v in calibration.items()))
    print(f"[DXAPP] [INFO] good-image scores: min {scores.min():.3f}  "
          f"median {np.median(scores):.3f}  max {normal_max:.3f}")
    print(f"[DXAPP] [INFO] normal_max: {normal_max:.3f}  -> threshold "
          f"{normal_max * DEFAULT_THRESHOLD_MARGIN:.3f} at the default threshold_margin "
          f"{DEFAULT_THRESHOLD_MARGIN}")
    print(f"[DXAPP] [INFO] wrote {_shown(out)}")
    print(f"[DXAPP] [INFO] use it: set \"calibration\": \"{_shown(out)}\" in the "
          f"three variants' config.json (both trees)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
