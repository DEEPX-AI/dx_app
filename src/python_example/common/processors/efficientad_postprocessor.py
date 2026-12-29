# Copyright (C) 2018- DEEPX Ltd. All rights reserved.
"""EfficientAD's published anomaly map, computed from all three of its networks.

MEASURED on DX-RT 3.5.0, the EfficientAD-M triple at 256x256::

    efficientad-m-teacher_256x256      out teacher_features     [1, 384, 56, 56]
    efficientad-m-student_256x256      out student_features     [1, 768, 56, 56]
    efficientad-m-autoencoder_256x256  out autoencoder_features [1, 384, 56, 56]

768 = 384 + 384. The student predicts the TEACHER with its first half and the
AUTOENCODER with its second, and EfficientAD scores the two disagreements::

    st = mean((teacher     - student[:384])**2, axis=C)
    ae = mean((autoencoder - student[384:])**2, axis=C)
    anomaly = 0.5*norm(st) + 0.5*norm(ae)

This is why a one-network example could not be right: the magnitude of a single
feature map is not a disagreement, and a disagreement is the entire method.

**Two modes, chosen by the calibration file and the models.**

*Calibrated* (``config.calibration`` names a file written by
``scripts/calibrate_efficientad.py``, and the models give the map size it records)
is the reference implementation's scoring,
nelson1425/EfficientAD ``predict()`` and ``test()``::

    st = 0.1 * (st - q_st_start) / (q_st_end - q_st_start)
    ae = 0.1 * (ae - q_ae_start) / (q_ae_end - q_ae_start)
    anomaly = 0.5*st + 0.5*ae

The four quantiles are the 90 % and 99.5 % points of each branch over known-good
images, so a good frame stays near 0..0.1 and the number is comparable from frame to
frame. ``score`` is the largest cell of that map and ``threshold`` is the highest
score a good image reached at calibration (``normal_max``) times
``threshold_margin``; the heat map is on a fixed scale with the threshold mid-scale,
as PatchCore's is. The networks without padding give a 56x56 map for a 256x256 input;
it is zero-padded back to the 64x64 grid (4 cells a side) before it is laid on the
image, as upstream does, so a response is drawn where it is.

*Uncalibrated* (no file, or models the file was not measured on) cannot give a
comparable number, so each branch is normalised against its own frame, ``threshold``
is 0 and the frame is labelled "relative". It shows which pixels disagree most in this
frame and nothing else. This is what the Model Zoo's files give: their student and
autoencoder are untrained and their map is 64x64, so the shipped calibration (the
DEEPX-trained files, 56x56) does not apply to them, and the example says so once and
names ``./setup_sample_models.sh --efficientad-trained``.

The quantiles are measured on the NPU, not copied from training: quantisation moves
the disagreement of good images, and the constants have to describe what the runtime
produces.

Teacher and autoencoder are both (1, 384, H, W), so nothing in the data distinguishes
them. Which output is which is therefore declared, not inferred: each variant config
carries ``config.roles`` naming its outputs in arrival order, because the PRIMARY
model is whichever one ``-m`` names and the companions follow it. Without that, a run
started from the autoencoder variant would silently swap the two 384-channel maps and
compute a different quantity under the same name.

Absent ``roles`` the class falls back to shape order -- the 768-channel map is the
student, the remaining two are teacher then autoencoder as they arrive.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Sequence, Tuple

import cv2
import numpy as np

from ..base import AnomalyResult, IPostprocessor, PreprocessContext
from ..utility.common_util import anomaly_map_on_image, convert_cpp_efficientad
from .gallery_retrieval_postprocessor import resolve_gallery_path

CALIBRATION_FORMAT = "dxapp-efficientad-calibration-1"
DEFAULT_THRESHOLD_MARGIN = 1.1
_QUANTILE_KEYS = ("q_st_start", "q_st_end", "q_ae_start", "q_ae_end")


def read_efficientad_calibration(path) -> dict:
    """The quantiles and ``normal_max`` of a calibration file, checked."""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"[DXAPP] [ERROR] EfficientADPostprocessor - cannot read calibration "
            f"'{path}': {exc}") from exc
    if not isinstance(data, dict) or data.get("format") != CALIBRATION_FORMAT:
        raise ValueError(
            f"[DXAPP] [ERROR] EfficientADPostprocessor - '{path.name}' is not an "
            f"EfficientAD calibration file (format \"{CALIBRATION_FORMAT}\").\n"
            "  Write one with scripts/calibrate_efficientad.py.")
    try:
        values = {k: float(data[k]) for k in _QUANTILE_KEYS + ("normal_max",)}
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            f"[DXAPP] [ERROR] EfficientADPostprocessor - calibration '{path.name}' "
            f"lacks a number for {exc}.") from exc
    for branch in ("st", "ae"):
        if not values[f"q_{branch}_end"] > values[f"q_{branch}_start"]:
            raise ValueError(
                f"[DXAPP] [ERROR] EfficientADPostprocessor - calibration "
                f"'{path.name}': q_{branch}_end must be above q_{branch}_start "
                f"({values[f'q_{branch}_end']} and {values[f'q_{branch}_start']}).")
    if not (np.isfinite(values["normal_max"]) and values["normal_max"] > 0):
        raise ValueError(
            f"[DXAPP] [ERROR] EfficientADPostprocessor - calibration '{path.name}': "
            f"normal_max must be positive, got {values['normal_max']}.")
    values["models"] = dict(data.get("models") or {})
    values["name"] = path.name
    # The size of the map the calibrated models give. Absent from a file written
    # before it was recorded: then nothing is checked.
    try:
        values["map_size"] = (int(data["map_width"]), int(data["map_height"]))
    except (KeyError, TypeError, ValueError):
        values["map_size"] = None
    return values


def other_models_message(name: str, got, expected) -> str:
    """The models are not the ones the calibration was measured on: say why the run
    is relative, and how to get the files it belongs to. C++: the same text."""
    return (
        f"[DXAPP] [INFO] EfficientADPostprocessor - the models give a "
        f"{got[0]}x{got[1]} map; calibration '{name}' was measured on "
        f"{expected[0]}x{expected[1]}, so it is not used: the map is relative to each "
        "frame and there is no OK / DEFECT verdict.\n"
        "  The Model Zoo's EfficientAD files (the default download) have an untrained "
        "student and autoencoder. To try the full workflow, download the files DEEPX "
        "trained on the sample capsules (you are asked to agree to their license "
        "notice):\n"
        "    ./setup_sample_models.sh --efficientad-trained\n"
        "  For your own networks, calibrate them: scripts/calibrate_efficientad.py.")


def _shapes(outputs: Sequence[np.ndarray]) -> str:
    return ", ".join("(" + ", ".join(str(d) for d in o.shape) + ")" for o in outputs)


def _to_chw(out: np.ndarray) -> np.ndarray:
    """``(C, H, W)`` from either layout.

    The spatial grid of these networks is square (56x56 at a 256x256 input), which is
    what tells the layouts apart: in NHWC the equal pair is FIRST, in NCHW it is LAST.
    A wrong guess here transposes the map without erroring.
    """
    arr = out[0] if out.ndim == 4 else out
    if arr.ndim != 3:
        raise ValueError(
            "[DXAPP] [ERROR] EfficientADPostprocessor - expected a (1, C, H, W) "
            f"feature map, got shape {out.shape}."
        )
    a, b, c = arr.shape
    if a == b and b != c:
        return np.transpose(arr, (2, 0, 1))      # NHWC
    return arr                                    # NCHW


def _normalise(response: np.ndarray) -> np.ndarray:
    """Frame-relative 0..1. A flat branch stays at 0 rather than becoming all-hot."""
    low, high = float(response.min()), float(response.max())
    span = high - low
    return ((response - low) / span) if span > 1e-12 else np.zeros_like(response)


class EfficientADPostprocessor(IPostprocessor):
    """Student-teacher + autoencoder disagreement -> per-pixel anomaly map."""

    def __init__(self, input_width: int = 256, input_height: int = 256,
                 config: dict = None):
        self.input_width = input_width
        self.input_height = input_height
        self.config = config or {}
        # The percentile reported as `score`; 99 rather than max, so one hot pixel of
        # quantisation noise cannot dominate a frame's severity.
        self.score_percentile = float(self.config.get("score_percentile", 99.0))
        self.st_weight = float(self.config.get("st_weight", 0.5))
        self.ae_weight = float(self.config.get("ae_weight", 0.5))
        # Output roles in arrival order, e.g. ["student", "teacher", "autoencoder"].
        self.roles = [str(r) for r in (self.config.get("roles") or [])]

        # Calibrated mode: the quantiles and the threshold of known-good images.
        self.calibration = None
        self.calibration_path = None
        self.threshold = 0.0
        raw = self.config.get("calibration")
        if raw:
            path = resolve_gallery_path(str(raw))
            if not path.is_file():
                raise FileNotFoundError(
                    "[DXAPP] [ERROR] EfficientADPostprocessor - calibration not "
                    f"found: {raw}\n  Looked at: {path}\n  Write it with:\n"
                    "    python scripts/calibrate_efficientad.py "
                    f"--images <good image folder> --out {raw}")
            self.calibration = read_efficientad_calibration(path)
            self.calibration_path = path
            threshold = self.config.get("threshold")
            margin = float(self.config.get("threshold_margin", DEFAULT_THRESHOLD_MARGIN))
            self.threshold = float(threshold) if threshold \
                else self.calibration["normal_max"] * margin
            if not np.isfinite(self.threshold) or self.threshold <= 0:
                raise ValueError(
                    "[DXAPP] [ERROR] EfficientADPostprocessor - threshold must be "
                    f"positive, got {self.threshold}")
        self._told_other_models = False

    # --------------------------------------------------------------- unpacking
    def _split(self, outputs: Sequence[np.ndarray]
               ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if len(outputs) != 3:
            raise ValueError(
                "[DXAPP] [ERROR] EfficientADPostprocessor - needs all three "
                "EfficientAD networks, got "
                f"{len(outputs)} output(s): {_shapes(outputs)}\n"
                "  Expected a 768-channel student plus a 384-channel teacher and a "
                "384-channel autoencoder, in that order.\n"
                "  The student alone cannot be scored: 768 = 384 (student-teacher "
                "branch) + 384 (autoencoder branch), and both halves need their "
                "target to be a disagreement at all."
            )
        maps = [_to_chw(o).astype(np.float32) for o in outputs]

        if len(self.roles) == len(maps):
            by_role = dict(zip(self.roles, maps))
            missing = {"student", "teacher", "autoencoder"} - set(by_role)
            if missing:
                raise ValueError(
                    "[DXAPP] [ERROR] EfficientADPostprocessor - config.roles does not "
                    f"name every network: missing {sorted(missing)}, got {self.roles}."
                )
            student = by_role["student"]
            teacher = by_role["teacher"]
            autoencoder = by_role["autoencoder"]
        else:
            student_idx = int(np.argmax([m.shape[0] for m in maps]))
            student = maps[student_idx]
            teacher, autoencoder = [m for i, m in enumerate(maps) if i != student_idx]

        if student.shape[0] != teacher.shape[0] + autoencoder.shape[0] \
                or teacher.shape[0] != autoencoder.shape[0]:
            raise ValueError(
                "[DXAPP] [ERROR] EfficientADPostprocessor - the student's channels do "
                "not split into its two targets.\n"
                f"  student {student.shape[0]}, teacher {teacher.shape[0]}, "
                f"autoencoder {autoencoder.shape[0]}\n"
                "  EfficientAD's student emits exactly twice its teacher's channels."
            )
        return student, teacher, autoencoder

    # ---------------------------------------------------------------- decoding
    def raw_maps(self, outputs: Sequence[np.ndarray]) -> Tuple[np.ndarray, np.ndarray, int]:
        """``(st, ae, student channels)``: the two disagreements, per cell, as measured."""
        student, teacher, autoencoder = self._split(outputs)
        half = teacher.shape[0]
        st = np.mean((teacher - student[:half]) ** 2, axis=0)
        ae = np.mean((autoencoder - student[half:]) ** 2, axis=0)
        return st, ae, int(student.shape[0])

    def combine(self, st: np.ndarray, ae: np.ndarray) -> np.ndarray:
        """The calibrated map: each branch on the scale of the good images, then mixed."""
        q = self.calibration
        st_n = 0.1 * (st - q["q_st_start"]) / (q["q_st_end"] - q["q_st_start"])
        ae_n = 0.1 * (ae - q["q_ae_start"]) / (q["q_ae_end"] - q["q_ae_start"])
        return (self.st_weight * st_n + self.ae_weight * ae_n).astype(np.float32)

    def _on_input_grid(self, grid: np.ndarray) -> np.ndarray:
        """Zero-pad the map back to the stride-4 grid of the input (56 -> 64).

        The networks run without padding, so the map covers the input minus the half
        receptive field on every side. Stretching it to the full image instead would
        draw every response up to 16 px outward of where it is.
        """
        full_h, full_w = self.input_height // 4, self.input_width // 4
        pad_y, pad_x = full_h - grid.shape[0], full_w - grid.shape[1]
        if pad_y <= 0 or pad_x <= 0 or pad_y % 2 or pad_x % 2:
            return grid
        return np.pad(grid, ((pad_y // 2, pad_y // 2), (pad_x // 2, pad_x // 2)))

    def calibration_applies(self, map_shape) -> bool:
        """Whether the calibration describes the models that gave a map of this shape.

        A calibration is only valid for the files it was measured on, and records the
        size of their map. Other files under the same names -- the Model Zoo's, whose
        student and autoencoder are untrained, give 64x64 -- are run uncalibrated, and
        the first such frame says why (other_models_message).
        """
        if self.calibration is None:
            return False
        expected = self.calibration.get("map_size")
        got = (int(map_shape[1]), int(map_shape[0]))
        if not expected or got == tuple(expected):
            return True
        if not self._told_other_models:
            self._told_other_models = True
            print(other_models_message(self.calibration.get("name", "calibration"),
                                       got, expected), flush=True)
        return False

    def calibrated_result(self, combined: np.ndarray, channels: int,
                          ctx: PreprocessContext) -> List[AnomalyResult]:
        """The calibrated map at feature resolution -> the result.

        Split from :meth:`process` so the ``*_cpp_postprocess`` scripts can hand in
        the map dx_postprocess made. Only for maps calibration_applies() accepts.
        """
        combined = np.asarray(combined, dtype=np.float32)
        # The threshold sits at the middle of the colour scale, as PatchCore's does:
        # what a good image reaches at most is mid-scale, twice that saturates, and
        # what is below the good images' 90 % point is cold.
        heatmap, _ = anomaly_map_on_image(
            self._on_input_grid(combined) / (2.0 * self.threshold), ctx)
        return [AnomalyResult(
            heatmap=heatmap,
            score=float(combined.max()),
            channels=int(channels),
            threshold=self.threshold,
        )]

    def cpp_result(self, cpp_tuple, ctx: PreprocessContext) -> List[AnomalyResult]:
        """The result of dx_postprocess.EfficientADPostProcess: ``(map, score, channels)``.

        The ``*_cpp_postprocess`` scripts give the C++ class the calibration with the
        map size it records, so it scores calibrated exactly when
        calibration_applies() does; this takes the matching path here.
        """
        anomaly_map, _score, channels = cpp_tuple
        if self.calibration_applies(np.shape(anomaly_map)):
            return self.calibrated_result(anomaly_map, channels, ctx)
        return convert_cpp_efficientad(cpp_tuple, ctx)

    def process(self, outputs: List[np.ndarray],
                ctx: PreprocessContext) -> List[AnomalyResult]:
        st, ae, channels = self.raw_maps(outputs)

        if self.calibration_applies(st.shape):
            return self.calibrated_result(self.combine(st, ae), channels, ctx)

        # Uncalibrated. Two maps, two jobs. The HEATMAP is normalised against its own
        # frame, which is what makes a hot region visible whatever the absolute
        # magnitudes are. The SCORE is read off the RAW disagreement, because a
        # per-frame normalised map has roughly the same 99th percentile whether the
        # anomaly is faint or glaring -- it could not rank one frame against another,
        # which is the only thing a single number is good for here.
        combined = self.st_weight * _normalise(st) + self.ae_weight * _normalise(ae)
        raw = self.st_weight * st + self.ae_weight * ae

        heatmap = cv2.resize(combined, (ctx.original_width, ctx.original_height),
                             interpolation=cv2.INTER_LINEAR)
        heatmap = np.clip(heatmap, 0.0, 1.0).astype(np.float32)

        return [AnomalyResult(
            heatmap=heatmap,
            # Comparable across frames for THIS model set, and to nothing else:
            # without a calibration file there are no q_st/q_ae quantiles to put it
            # on the scale of good images.
            score=float(np.percentile(raw, self.score_percentile)),
            channels=channels,
        )]

    def get_model_name(self) -> str:
        return "efficientad"
