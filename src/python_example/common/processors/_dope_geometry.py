"""DOPE cuboid geometry and explicit camera calibration (centimeters)."""

import json
import os
import numpy as np

KETCHUP_SIZE_CM = (14.860799789428711, 4.3368000984191895, 6.4513998031616211)


def build_cuboid_3d(size_cm=KETCHUP_SIZE_CM):
    w, h, d = np.asarray(size_cm, dtype=np.float64) / 2
    return np.array(
        [
            [w, -h, d],
            [-w, -h, d],
            [-w, h, d],
            [w, h, d],
            [w, -h, -d],
            [-w, -h, -d],
            [-w, h, -d],
            [w, h, -d],
            [0, 0, 0],
        ],
        dtype=np.float64,
    )


def build_camera_matrix(img_w, img_h, focal=None):
    """Approximate camera, never used as metric calibration implicitly."""
    f = float(focal or img_w)
    return np.array(
        [[f, 0, img_w / 2], [0, f, img_h / 2], [0, 0, 1.0]], dtype=np.float64
    )


def load_camera(img_w, img_h, config=None):
    """Read camera_matrix config or DOPE_CAMERA_CONFIG JSON (also HOPE metadata)."""
    if not np.isfinite([img_w, img_h]).all() or img_w <= 0 or img_h <= 0:
        raise ValueError("DOPE image dimensions must be finite and positive")
    cfg = dict(config or {})
    path = cfg.get("camera_config") or os.environ.get("DOPE_CAMERA_CONFIG")
    if path:
        with open(path, encoding="utf-8") as f:
            cfg.update(json.load(f))
    cfg = cfg.get("camera", cfg)
    matrix = cfg.get("camera_matrix", cfg.get("intrinsics"))
    if matrix is None:
        if path:
            raise ValueError(
                "DOPE calibration file has no camera_matrix or camera.intrinsics"
            )
        return None, None, "unavailable_no_calibration"
    K = np.asarray(matrix, dtype=np.float64)
    dist = np.asarray(
        cfg.get("distortion", cfg.get("dist_coeffs", [0, 0, 0, 0])), dtype=np.float64
    ).reshape(-1, 1)
    if (
        K.shape != (3, 3)
        or not np.isfinite(K).all()
        or K[0, 0] <= 0
        or K[1, 1] <= 0
        or np.max(np.abs(K[2] - [0, 0, 1])) > 1e-9
        or len(dist) not in (4, 5, 8, 12, 14)
        or not np.isfinite(dist).all()
    ):
        raise ValueError(
            "DOPE requires finite calibrated 3x3 K and OpenCV distortion coefficients"
        )
    rw = float(cfg.get("width", img_w))
    rh = float(cfg.get("height", img_h))
    if not np.isfinite([rw, rh]).all() or rw <= 0 or rh <= 0:
        raise ValueError("DOPE camera reference dimensions must be positive")
    K = K.copy()
    K[0, :] *= img_w / rw
    K[1, :] *= img_h / rh
    return K, dist, "calibrated"


def solve_pose(keypoints_px, obj_3d, K, dist=None):
    import cv2

    if K is None:
        return None
    p = np.asarray(keypoints_px, dtype=np.float64)
    q = np.asarray(obj_3d, dtype=np.float64)
    if len(p) < 4 or len(p) != len(q) or not np.isfinite(p).all():
        return None
    dist = np.zeros((4, 1)) if dist is None else dist
    ok, r, t = cv2.solvePnP(q, p, K, dist, flags=cv2.SOLVEPNP_EPNP)
    if not ok or not np.isfinite(t).all() or t[2, 0] <= 0:
        return None
    R = cv2.Rodrigues(r)[0]
    if np.any((q @ R.T + t.reshape(3))[:, 2] <= 0):
        return None
    return dict(R=R, t=t.reshape(3), rvec=r, tvec=t)


def validate_dope_config(config):
    size = np.asarray(config.get("object_size_cm", KETCHUP_SIZE_CM), dtype=np.float64)
    if size.shape != (3,) or not np.allclose(size, KETCHUP_SIZE_CM, rtol=0, atol=1e-6):
        raise ValueError(
            "This DOPE model supports only the fixed HOPE Ketchup cuboid dimensions"
        )
    if config.get("focal_length") is not None:
        raise ValueError(
            "DOPE requires a full calibrated camera matrix; focal_length alone is unsupported"
        )
