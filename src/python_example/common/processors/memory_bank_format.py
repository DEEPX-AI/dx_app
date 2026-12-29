# Copyright (C) 2018- DEEPX Ltd. All rights reserved.
"""The on-disk PatchCore memory bank: ONE format, read by both example trees.

PatchCore scores a patch by its distance to the nearest patch of known-good
images. Those known-good patches are the memory bank: built once on the NPU by
``scripts/build_patchcore_memory_bank.py``, and searched at runtime by
:class:`PatchCorePostprocessor` and the C++ ``loadMemoryBank`` in
``common/processors/patchcore_postprocessor.hpp``.

Like the retrieval gallery (:mod:`gallery_format`) it is one flat little-endian
file, so both trees score against the same rows bit for bit::

    char[8]        "DXPCB1\\0\\0"   magic + format version
    uint32         n              rows (patches kept after coreset selection)
    uint32         dim            embedding width
    uint32         images         good images the bank was built from
    float32        normal_max     highest leave-one-out image score of those
                                  images: the default decision threshold
    float32[n*dim] rows           row-major patch embeddings
    uint32 + bytes model          producing .dxnn stem
    uint32 + bytes preprocess     the preprocessor kwargs the rows were made with (JSON)
    uint32 + bytes paths          the good images, '\\n'-joined, repo-relative

``model`` and ``preprocess`` are part of the payload because a bank is only valid
for the features it was built from: another backbone, or the same backbone fed a
differently resized frame, still yields rows of the same width, and the scores
that come out look plausible and mean nothing.
"""
from __future__ import annotations

import struct
from pathlib import Path
from typing import Sequence

import numpy as np

MAGIC = b"DXPCB1\0\0"
HEADER = struct.Struct("<IIIf")
LENGTH = struct.Struct("<I")


def write_memory_bank(path: str | Path, rows: np.ndarray, normal_max: float,
                      images: int, model: str, preprocess: str,
                      paths: Sequence[str]) -> Path:
    """Write one memory bank. ``rows`` must be (n, dim)."""
    matrix = np.asarray(rows, dtype=np.float32)
    if matrix.ndim != 2 or matrix.size == 0:
        raise ValueError(f"rows must be a non-empty (n, dim) array, got {matrix.shape}")
    if not np.isfinite(matrix).all():
        raise ValueError("rows contain NaN or Inf")
    if not np.isfinite(normal_max) or normal_max <= 0:
        raise ValueError(f"normal_max must be finite and positive, got {normal_max}")
    if any("\n" in p for p in paths):
        raise ValueError("paths are newline-joined, so they cannot contain a newline")
    n, dim = matrix.shape

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as fh:
        fh.write(MAGIC)
        fh.write(HEADER.pack(n, dim, int(images), float(normal_max)))
        fh.write(np.ascontiguousarray(matrix, dtype="<f4").tobytes())
        for blob in (model.encode("utf-8"), preprocess.encode("utf-8"),
                     "\n".join(paths).encode("utf-8")):
            fh.write(LENGTH.pack(len(blob)))
            fh.write(blob)
    return out


def read_memory_bank(path: str | Path) -> dict:
    """``{rows, dim, images, normal_max, model, preprocess, paths}``. Raises on a malformed file."""
    p = Path(path)
    raw = p.read_bytes()
    if raw[:8] != MAGIC:
        raise ValueError(
            f"[DXAPP] [ERROR] {p} is not a DXPCB1 memory bank (magic {raw[:8]!r}). "
            f"Rebuild it with scripts/build_patchcore_memory_bank.py.")
    if len(raw) < 8 + HEADER.size:
        raise ValueError(f"[DXAPP] [ERROR] {p} is truncated: {len(raw)} bytes, "
                         f"the header alone needs {8 + HEADER.size}")
    n, dim, images, normal_max = HEADER.unpack_from(raw, 8)
    if n == 0 or dim == 0:
        raise ValueError(f"[DXAPP] [ERROR] {p} declares {n}x{dim} rows")
    if not np.isfinite(normal_max) or normal_max <= 0:
        raise ValueError(f"[DXAPP] [ERROR] {p} declares normal_max {normal_max}")

    offset = 8 + HEADER.size
    count = n * dim
    need = offset + count * 4
    if len(raw) < need:
        raise ValueError(f"[DXAPP] [ERROR] {p} is truncated: {len(raw)} bytes, "
                         f"the rows alone need {need}")
    rows = np.frombuffer(raw, dtype="<f4", count=count, offset=offset).reshape(n, dim)
    offset = need

    blobs = []
    for field in ("model", "preprocess", "paths"):
        if len(raw) < offset + LENGTH.size:
            raise ValueError(f"[DXAPP] [ERROR] {p} is missing its {field} field")
        (length,) = LENGTH.unpack_from(raw, offset)
        offset += LENGTH.size
        if len(raw) < offset + length:
            raise ValueError(f"[DXAPP] [ERROR] {p} has a truncated {field} field")
        blobs.append(raw[offset:offset + length].decode("utf-8"))
        offset += length
    model, preprocess, paths_blob = blobs
    return {"rows": rows, "dim": int(dim), "images": int(images),
            "normal_max": float(normal_max), "model": model,
            "preprocess": preprocess,
            "paths": paths_blob.split("\n") if paths_blob else []}
