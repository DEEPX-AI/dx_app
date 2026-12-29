# Copyright (C) 2018- DEEPX Ltd. All rights reserved.
"""PatchCore: distance of every patch to the nearest patch of known-good images.

The ``patchcore_224x224`` .dxnn is the backbone only -- a Wide-ResNet50-2 cut
after layer3, emitting ``feat_layer2`` (1, 512, 28, 28) and ``feat_layer3``
(1, 1024, 14, 14). Everything that makes those features an anomaly score is
host-side and follows amazon-science/patchcore-inspection (``-le layer2
-le layer3``, patchsize 3, 1024/1024 dimensions, 1 nearest neighbour):

1. **Patch embedding.** Each layer is unfolded into 3x3 patches (zero padded),
   layer3's patches are upsampled to layer2's 28x28 grid, each patch is average
   pooled to 1024 values, and the two layers are pooled together to 1024. Because
   every step is an average, the whole chain reduces to::

       first half   layer2, per channel: a 3x3 sum weighted 0.1 (0.2 at the centre)
       second half  layer3: the mean of adjacent channel pairs, a 3x3 mean,
                    bilinear 14 -> 28

   :func:`patchcore_embedding` is that closed form; the unit tests check it against
   a literal transcription of the upstream pooling.
2. **Score.** The squared L2 distance of each of the 784 patch embeddings to its
   nearest row of the memory bank (faiss ``IndexFlatL2``). The image score is the
   largest patch score.
3. **Map.** The 28x28 patch scores, bilinear to the model input and blurred with
   a Gaussian of sigma 4.

The memory bank is built from known-good images by
``scripts/build_patchcore_memory_bank.py`` (:mod:`memory_bank_format`). It also
records the highest score any of those good images reaches against the rest of
the bank (``normal_max``). The default threshold is that times ``threshold_margin``
(1.1): a frame scoring above it has a patch clearly farther from the good set than
any good image had. ``threshold`` in the config replaces it with a fixed value.

Without a bank there is nothing to compare with, so a missing or foreign bank is
an error here, not a fallback to some other map.
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

import cv2
import numpy as np

from ..base import AnomalyResult, IPostprocessor, PreprocessContext
from ..utility import anomaly_map_on_image
from .gallery_retrieval_postprocessor import resolve_gallery_path
from .memory_bank_format import read_memory_bank

# upstream: scipy.ndimage.gaussian_filter(sigma=4), truncate 4.0 -> 33 taps, mode "reflect"
#: Default ``threshold_margin``: the threshold is the bank's normal_max times this.
DEFAULT_THRESHOLD_MARGIN = 1.1
_BLUR_SIGMA = 4.0
_BLUR_KSIZE = 33
_LAYER2_KERNEL = np.full((3, 3), 0.1, dtype=np.float32)
_LAYER2_KERNEL[1, 1] = 0.2
_LAYER3_KERNEL = np.full((3, 3), 1.0 / 9.0, dtype=np.float32)


def _shapes(outputs: Sequence[np.ndarray]) -> str:
    return ", ".join("(" + ", ".join(str(d) for d in o.shape) + ")" for o in outputs)


def _correlate3(maps: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """A 3x3 correlation of every (H, W) map in ``(C, H, W)``, zero padded."""
    height, width = maps.shape[1:]
    padded = np.pad(maps, ((0, 0), (1, 1), (1, 1)))
    out = np.zeros_like(maps)
    for i in range(3):
        for j in range(3):
            out += kernel[i, j] * padded[:, i:i + height, j:j + width]
    return out


def _bilinear_matrix(n_in: int, n_out: int) -> np.ndarray:
    """Bilinear resampling with half-pixel centres as an (n_out, n_in) matrix --
    torch ``F.interpolate(align_corners=False)`` and ``cv2.resize(INTER_LINEAR)``."""
    matrix = np.zeros((n_out, n_in), dtype=np.float32)
    scale = n_in / n_out
    for i in range(n_out):
        x = max(scale * (i + 0.5) - 0.5, 0.0)
        i0 = min(int(np.floor(x)), n_in - 1)
        i1 = min(i0 + 1, n_in - 1)
        w = x - i0
        matrix[i, i0] += 1.0 - w
        matrix[i, i1] += w
    return matrix


def patchcore_embedding(layer2: np.ndarray, layer3: np.ndarray) -> np.ndarray:
    """``(C2, H, W)`` and ``(C3, H3, W3)`` features -> ``(H*W, C2 + C3/2)`` patch
    embeddings, row-major over the layer2 grid."""
    layer2 = np.asarray(layer2, dtype=np.float32)
    layer3 = np.asarray(layer3, dtype=np.float32)
    channels2, height, width = layer2.shape
    channels3, height3, width3 = layer3.shape
    if channels3 % 2:
        raise ValueError(f"layer3 needs an even channel count, got {channels3}")
    first = _correlate3(layer2, _LAYER2_KERNEL)
    pairs = 0.5 * (layer3[0::2] + layer3[1::2])
    second = _correlate3(pairs, _LAYER3_KERNEL)
    if (height3, width3) != (height, width):
        second = np.einsum("ab,cbd,ed->cae", _bilinear_matrix(height3, height), second,
                           _bilinear_matrix(width3, width), optimize=True)
    grid = np.concatenate([first, second], axis=0)
    return np.ascontiguousarray(grid.reshape(channels2 + channels3 // 2, height * width).T,
                                dtype=np.float32)


def nearest_squared_distance(queries: np.ndarray, bank: np.ndarray,
                             bank_sq: np.ndarray = None) -> np.ndarray:
    """Squared L2 distance of every query row to its nearest bank row."""
    if bank_sq is None:
        bank_sq = np.einsum("ij,ij->i", bank, bank)
    cross = queries @ bank.T
    cross *= -2.0
    cross += bank_sq[None, :]
    nearest = cross.min(axis=1) + np.einsum("ij,ij->i", queries, queries)
    return np.maximum(nearest, 0.0).astype(np.float32)


class PatchCorePostprocessor(IPostprocessor):
    """Backbone features -> PatchCore anomaly map and image score."""

    def __init__(self, input_width: int = 224, input_height: int = 224,
                 config: dict = None, model_name: str = "patchcore_224x224"):
        self.input_width = input_width
        self.input_height = input_height
        self.config = config or {}
        self.model_name = model_name

        raw = self.config.get("memory_bank")
        if not raw:
            raise ValueError(
                "[DXAPP] [ERROR] PatchCorePostprocessor - no memory bank configured.\n"
                "  PatchCore scores a frame against known-good images; without them "
                "there is no score.\n  Build one from good images and name it in "
                "config.json as \"memory_bank\":\n"
                f"    python scripts/build_patchcore_memory_bank.py --variant {model_name} "
                "--images <good image folder> --out <bank.bin>")
        path = resolve_gallery_path(str(raw))
        if not path.is_file():
            raise FileNotFoundError(
                f"[DXAPP] [ERROR] PatchCorePostprocessor - memory bank not found: {raw}\n"
                f"  Looked at: {path}\n  Build it with:\n"
                f"    python scripts/build_patchcore_memory_bank.py --variant {model_name} "
                f"--images <good image folder> --out {raw}")
        bank = read_memory_bank(path)
        if bank["model"] and bank["model"] != model_name \
                and not self.config.get("allow_model_mismatch", False):
            raise ValueError(
                f"[DXAPP] [ERROR] PatchCorePostprocessor - memory bank '{path.name}' was "
                f"built by '{bank['model']}' but this is '{model_name}'.\n  Rows of "
                "another backbone have the same width and give scores that look "
                "plausible and mean nothing. Rebuild the bank with this model.")
        self._bank = np.ascontiguousarray(bank["rows"], dtype=np.float32)
        self._bank_sq = np.einsum("ij,ij->i", self._bank, self._bank)
        self.bank_path = path
        self.normal_max = float(bank["normal_max"])
        threshold = self.config.get("threshold")
        # Unless one is configured: the highest score a good image reached against
        # the rest of the bank when it was built, plus a margin. That maximum is
        # taken over the few images the bank was built from, and the next good
        # frame can land a little above it (one of 20 held-out good MVTec bottles
        # did, by 0.1 %, while the nearest defect was 52 % above).
        margin = float(self.config.get("threshold_margin", DEFAULT_THRESHOLD_MARGIN))
        self.threshold = float(threshold) if threshold else self.normal_max * margin
        if not np.isfinite(self.threshold) or self.threshold <= 0:
            raise ValueError(
                f"[DXAPP] [ERROR] PatchCorePostprocessor - threshold must be positive, "
                f"got {self.threshold}")

    def _find_features(self, outputs: Sequence[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        """``(layer2, layer3)`` as (C, H, W): the two feature maps, the finer one first."""
        maps = [np.asarray(o)[0] for o in outputs
                if getattr(o, "ndim", 0) == 4 and o.shape[0] == 1]
        if len(maps) != 2:
            raise ValueError(
                "[DXAPP] [ERROR] PatchCorePostprocessor - expected two (1, C, H, W) "
                f"feature maps (layer2 and layer3).\n  Got: {_shapes(outputs)}")
        layer2, layer3 = sorted(maps, key=lambda m: -m.shape[1] * m.shape[2])
        width = layer2.shape[0] + layer3.shape[0] // 2
        if width != self._bank.shape[1]:
            raise ValueError(
                f"[DXAPP] [ERROR] PatchCorePostprocessor - the model's patch embedding "
                f"is {width}-d and memory bank '{self.bank_path.name}' is "
                f"{self._bank.shape[1]}-d.\n  Got: {_shapes(outputs)}\n  A bank belongs "
                "to the model that built it; rebuild it with "
                f"scripts/build_patchcore_memory_bank.py --variant {self.model_name}")
        return layer2, layer3

    def embed(self, outputs: Sequence[np.ndarray]) -> Tuple[np.ndarray, Tuple[int, int]]:
        """Model outputs -> ``(patch embeddings, (grid_h, grid_w))``."""
        layer2, layer3 = self._find_features(outputs)
        return patchcore_embedding(layer2, layer3), layer2.shape[1:]

    def score_embedding(self, embedding: np.ndarray, grid: Tuple[int, int],
                        ctx: PreprocessContext) -> List[AnomalyResult]:
        """Patch embeddings -> the result. Split from :meth:`process` so the
        ``*_cpp_postprocess`` scripts can hand in the embedding dx_postprocess made."""
        embedding = np.ascontiguousarray(embedding, dtype=np.float32)
        patch_scores = nearest_squared_distance(embedding, self._bank, self._bank_sq)
        score_map = cv2.resize(patch_scores.reshape(grid), (self.input_width, self.input_height),
                               interpolation=cv2.INTER_LINEAR)
        score_map = cv2.GaussianBlur(score_map, (_BLUR_KSIZE, _BLUR_KSIZE), _BLUR_SIGMA,
                                     borderType=cv2.BORDER_REFLECT)
        # The threshold sits at the middle of the colour scale: what is as far from
        # the good set as a good image gets is mid-scale, twice that saturates.
        heatmap, _ = anomaly_map_on_image(score_map / (2.0 * self.threshold), ctx)
        return [AnomalyResult(
            heatmap=heatmap,
            score=float(patch_scores.max()),
            channels=int(embedding.shape[1]),
            threshold=self.threshold,
        )]

    def process(self, outputs: List[np.ndarray],
                ctx: PreprocessContext) -> List[AnomalyResult]:
        embedding, grid = self.embed(outputs)
        return self.score_embedding(embedding, grid, ctx)

    def get_model_name(self) -> str:
        return "patchcore"
