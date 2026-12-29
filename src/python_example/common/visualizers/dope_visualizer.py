"""DOPE renderer: draw computed pose only, otherwise valid 2D landmarks."""

import cv2
import numpy as np
from ..base import IVisualizer
from ..processors._dope_geometry import KETCHUP_SIZE_CM, build_cuboid_3d

CUBOID_EDGES = [
    (1, 0),
    (0, 3),
    (3, 2),
    (2, 1),
    (5, 4),
    (4, 7),
    (7, 6),
    (6, 5),
    (2, 6),
    (1, 5),
    (3, 7),
    (0, 4),
]
TOP_X_EDGES = [(0, 5), (1, 4)]


class DOPEVisualizer(IVisualizer):
    def __init__(self, object_size_cm=None, focal_length=None):
        self._obj_pts_3d = build_cuboid_3d(object_size_cm or KETCHUP_SIZE_CM)

    def visualize(self, image, results):
        out = image.copy()
        h, w = out.shape[:2]
        for r in results:
            points = r.keypoints * np.array([r.image_width or w, r.image_height or h])
            valid = np.ones(len(points), bool) if r.valid_mask is None else r.valid_mask
            for i, p in enumerate(points):
                if valid[i] and np.isfinite(p).all():
                    cv2.circle(
                        out, tuple(p.astype(int)), 4, (255, 0, 255), -1, cv2.LINE_AA
                    )
            draw = points
            mask = valid
            if r.pose is not None and r.camera_matrix is not None:
                draw = cv2.projectPoints(
                    self._obj_pts_3d,
                    r.pose["rvec"],
                    r.pose["tvec"],
                    r.camera_matrix,
                    r.distortion,
                )[0].reshape(-1, 2)
                mask = np.ones(9, bool)
            for a, b in CUBOID_EDGES + TOP_X_EDGES:
                if mask[a] and mask[b] and np.isfinite(draw[[a, b]]).all():
                    cv2.line(
                        out,
                        tuple(draw[a].astype(int)),
                        tuple(draw[b].astype(int)),
                        (0, 255, 0),
                        2,
                        cv2.LINE_AA,
                    )
        label = (
            "DOPE calibrated pose"
            if any(r.pose is not None for r in results)
            else "DOPE 2D - pose unavailable"
        )
        cv2.putText(
            out, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2
        )
        return out
