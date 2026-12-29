"""Independent DOPE local-peak/affinity grouping and calibrated pose solver."""

from dataclasses import dataclass
from typing import Any, Dict, Optional
import cv2
import numpy as np
from ..base import IPostprocessor
from ._dope_geometry import (
    KETCHUP_SIZE_CM,
    build_cuboid_3d,
    load_camera,
    solve_pose,
    validate_dope_config,
)


@dataclass
class DopeResult:
    keypoints: np.ndarray
    centroid: np.ndarray
    confidence: float
    all_conf: np.ndarray
    pose: Optional[Dict[str, Any]]
    image_width: int = 0
    image_height: int = 0
    valid_mask: Optional[np.ndarray] = None
    pose_status: str = "unavailable_no_calibration"
    camera_matrix: Optional[np.ndarray] = None
    distortion: Optional[np.ndarray] = None


def _peaks(plane):
    smooth = cv2.GaussianBlur(plane, (0, 0), 3, borderType=cv2.BORDER_REFLECT)
    maximum = cv2.dilate(smooth, np.ones((3, 3), np.uint8))
    ys, xs = np.where((smooth >= maximum) & (smooth > 0.01))
    result = []
    for y, x in zip(ys, xs):
        if plane[y, x] < 0.1:
            continue
        y0, y1 = max(0, y - 5), min(plane.shape[0], y + 6)
        x0, x1 = max(0, x - 5), min(plane.shape[1], x + 6)
        weights = np.maximum(plane[y0:y1, x0:x1], 0).astype(np.float64)
        total = weights.sum()
        cx = (
            float((weights.sum(0) * np.arange(x0, x1)).sum() / total)
            if total > 1e-9
            else float(x)
        )
        cy = (
            float((weights.sum(1) * np.arange(y0, y1)).sum() / total)
            if total > 1e-9
            else float(y)
        )
        result.append((cx + 0.5, cy + 0.5, float(plane[y, x])))
    return result


class DOPEPostprocessor(IPostprocessor):
    def __init__(self, input_width, input_height, config=None):
        self.input_width = input_width
        self.input_height = input_height
        self.config = config or {}
        validate_dope_config(self.config)
        self._obj_3d = build_cuboid_3d(
            self.config.get("object_size_cm", KETCHUP_SIZE_CM)
        )

    def process(self, outputs, ctx):
        raw = np.asarray(outputs[0])
        raw = raw[0] if raw.ndim == 4 else raw
        if raw.ndim != 3 or raw.shape[0] != 25:
            raise ValueError("DOPE expects merged [1,25,H,W] belief/affinity tensor")
        h, w = raw.shape[1:]
        peaks = [_peaks(np.asarray(p, dtype=np.float32)) for p in raw[:9]]
        groups = []
        for center in peaks[8]:
            if center[2] < float(self.config.get("conf_threshold", 0)):
                continue
            kp = np.zeros((9, 2), dtype=np.float64)
            conf = np.zeros(9)
            valid = np.zeros(9, dtype=bool)
            kp[8] = center[:2]
            conf[8] = center[2]
            valid[8] = True
            groups.append([kp, conf, valid])
        for channel in range(8):
            for x, y, confidence in peaks[channel]:
                ix = min(w - 1, max(0, int(x)))
                iy = min(h - 1, max(0, int(y)))
                affinity = raw[9 + 2 * channel : 11 + 2 * channel, iy, ix].astype(
                    np.float64
                )
                norm = np.linalg.norm(affinity)
                if norm < 1e-9:
                    continue
                affinity /= norm
                candidates = []
                for i, (kp, conf, valid) in enumerate(groups):
                    direction = kp[8] - [x, y]
                    distance = np.linalg.norm(direction)
                    if (
                        distance > 1e-9
                        and np.linalg.norm(direction / distance - affinity) < 0.5
                    ):
                        candidates.append((distance, i))
                if candidates:
                    _, i = min(candidates)
                    kp, conf, valid = groups[i]
                    if not valid[channel] or confidence > conf[channel]:
                        kp[channel] = [x, y]
                        conf[channel] = confidence
                        valid[channel] = True
        iw, ih = ctx.original_width, ctx.original_height
        K, dist, status = load_camera(iw, ih, self.config)
        results = []
        for kp, conf, valid in groups:
            kp /= [w, h]
            pose = None
            state = status
            if not valid.all():
                state = "incomplete_cuboid"
            elif not self.config.get("solve_pnp", True):
                state = "disabled"
            elif K is not None:
                pose = solve_pose(kp * [iw, ih], self._obj_3d, K, dist)
                state = "calibrated" if pose is not None else "pnp_failed"
            results.append(
                DopeResult(
                    kp,
                    kp[8].copy(),
                    float(conf[8]),
                    conf,
                    pose,
                    iw,
                    ih,
                    valid,
                    state,
                    K,
                    dist,
                )
            )
        return results

    def get_model_name(self):
        return "dope"
