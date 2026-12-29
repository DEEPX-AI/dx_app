#!/usr/bin/env python3
# Copyright (C) 2018- DEEPX Ltd. All rights reserved.
"""
Synchronous inference runner using factory pattern.

Provides a generic runner that accepts any factory implementation,
mirroring the C++ SyncDetectionRunner / SyncClassificationRunner / etc.

Usage:
    from common.runner import SyncRunner
    from factory import Yolov5Factory
    runner = SyncRunner(Yolov5Factory())
    runner.run(parse_args())
"""

import glob
import os
import subprocess
import sys
import time
import traceback
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

import numpy as np
import cv2

from ..base.i_processor import SuperResolutionResult
from ..config import load_config
from ..utility import print_image_processing_summary, print_sync_performance_summary
from ..utility.camera import open_camera_capture
from ..utility.common_util import window_exists
from ..utility.progress import progress_tick
from ..utility.video_io import no_frames_message, write_video_frame
from ..utility.colorspace import bgr_to_y_limited, bgr_to_ycrcb_limited, ycrcb_limited_to_bgr
from .interrupts import interrupt_scope
from .run_dir import create_run_dir, write_run_info, dump_tensors, dump_tensors_on_exception
from .sr_tiling import (
    plan_tiles, resolve_runner_halo, run_and_assemble_tiles,
)
from .verify_serialize import is_verify_enabled, dump_verify_json

logging.addLevelName(logging.WARNING, "WARN")
logging.basicConfig(level=logging.INFO, format="[DXAPP] [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

_MSG_HEADLESS_SKIP = "Headless environment - display skipped"


# Platforms whose OpenCV HighGUI uses a native window backend (Win32 / Cocoa)
# instead of X11 or Wayland, so no display env var is ever set.
_NATIVE_GUI_PLATFORMS = ("win32", "darwin")


def _has_display() -> bool:
    """Return True if a graphical display server is available."""
    if sys.platform in _NATIVE_GUI_PLATFORMS:
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


# Tri-state cache for WND_PROP_VISIBLE support: None = not probed yet.
# HighGUI backend support cannot change within a process, so probing once is
# enough for every window this run creates.
_window_prop_supported: Optional[bool] = None


def _window_prop_visible_supported(winname: str) -> bool:
    """Return True if this HighGUI backend really implements WND_PROP_VISIBLE.

    Only the Qt backend does. GTK builds -- what the ``opencv-python`` wheels
    ship on Linux -- return ``-1`` for it unconditionally, which is
    indistinguishable from "the window was destroyed". Probing once while the
    window is known to be alive tells the two apart: anything but a
    fully-visible answer means the property carries no information and the
    close check must be skipped, exactly as the C++ runners do
    (``async_detection_runner.hpp::pollDisplay``).

    Trusting the property only on a clean ``1.0`` also covers backends that
    report ``0`` while the window is still being mapped; the cost of being
    wrong is that quitting needs q/ESC instead of the window's X button, which
    beats tearing the window down before it is ever seen.
    """
    global _window_prop_supported
    if _window_prop_supported is None:
        try:
            probe = cv2.getWindowProperty(winname, cv2.WND_PROP_VISIBLE)
        except Exception:
            probe = -1.0
        _window_prop_supported = probe >= 0.5
    return _window_prop_supported


def _window_should_close(winname: str = "Output") -> bool:
    """Return True if user requested quit (q/ESC) or closed the window.

    q/ESC works on every backend. Window-close (X) detection additionally needs
    a backend that implements WND_PROP_VISIBLE — see
    :func:`_window_prop_visible_supported`; where it does not (GTK), only the
    keypress path can end the run.
    """
    if not _has_display():
        return False
    if not window_exists():
        # No window was ever created — nothing to keep open, nothing to poll.
        return True
    try:
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:
            return True
    except Exception:
        pass
    # Probe after waitKey so the backend has pumped its event loop once.
    if not _window_prop_visible_supported(winname):
        return False
    try:
        # On a supporting backend: 1 while visible, <= 0 once the user closed
        # the window (-1 after it was destroyed).
        vis = cv2.getWindowProperty(winname, cv2.WND_PROP_VISIBLE)
        if vis <= 0.0:
            return True
    except Exception:
        pass
    return False

# ======================================================================
# Metrics helpers (sync — 7 fields)
# ======================================================================

_SYNC_METRIC_KEYS = (
    "sum_read",
    "sum_preprocess",
    "sum_inference",
    "sum_postprocess",
    "sum_render",
    "sum_save",
    "sum_display",
)


def _create_sync_metrics() -> Dict[str, float]:
    return dict.fromkeys(_SYNC_METRIC_KEYS, 0.0)


def _add_sync_metrics(dst: Dict[str, float], src: Dict[str, float]) -> None:
    for k in _SYNC_METRIC_KEYS:
        dst[k] += src.get(k, 0.0)


def _sr_image_result(t_start, t0, t1, t2, t3, t4, t5):
    """One reconstructed image counts as one frame, irrespective of tile count."""
    metrics = _create_sync_metrics()
    metrics.update(sum_read=t0-t_start, sum_preprocess=t1-t0,
                   sum_inference=t2-t1, sum_postprocess=t3-t2,
                   sum_render=t4-t3, sum_display=0.0 if t5 is None else t5-t4)
    return {"metrics": metrics, "count": 1,
            "elapsed": (t4 if t5 is None else t5)-t_start}


def _run_sr_image_loops(runner, run_once, display):
    """Repeat the complete tiled image path; save only the first iteration."""
    metrics = _create_sync_metrics()
    count = 0
    elapsed = 0.0
    for index in range(runner._loop):
        result = run_once(index == 0)
        if result is None:
            break
        _add_sync_metrics(metrics, result["metrics"])
        count += result["count"]
        elapsed += result["elapsed"]
    if runner._loop > 1 and count:
        print_sync_performance_summary(metrics, count, elapsed,
                                       display or runner._save)


# ======================================================================
# DX-RT version check
# ======================================================================

def _check_dxrt_version(minimum: str = "3.0.0") -> None:
    """Exit early if DX-RT is too old."""
    try:
        from dx_engine import Configuration
        from packaging import version
        rt_ver = Configuration().get_version()
        if version.parse(rt_ver) < version.parse(minimum):
            logger.error(f"DX-RT v{minimum} or higher is required "
                f"(current: {rt_ver}). Please update DX-RT.")
            sys.exit(1)
    except ImportError:
        pass


def _check_model_version(ie, minimum_format: int = 7) -> None:
    """Warn if model format version is too old."""
    try:
        fmt_ver = ie.get_model_version()
        if isinstance(fmt_ver, int) and fmt_ver < minimum_format:
            logger.warning(f"Model format version ({fmt_ver}) is older than "
                f"recommended minimum ({minimum_format}). "
                f"Re-compile with latest DX-Compiler for best results.")
    except (AttributeError, RuntimeError):
        pass  # API not available or model doesn't report version


_DEFAULT_DISPLAY_SIZE = (960, 640)


# ======================================================================
# Config / loop resolution
# ======================================================================

def _resolve_config_path(args) -> Optional[str]:
    """Locate config.json next to model or next to the main script."""
    config_path = getattr(args, "config", None)
    if config_path is not None:
        return config_path
    candidate = os.path.join(os.path.dirname(args.model), "config.json")
    if os.path.isfile(candidate):
        return candidate
    import __main__
    pkg_dir = os.path.dirname(os.path.abspath(
        getattr(__main__, '__file__', '')))
    candidate = os.path.join(pkg_dir, "config.json")
    return candidate if os.path.isfile(candidate) else None


def _parse_loop_value(args) -> int:
    """Normalise the --loop argument to an integer >= 1."""
    loop_val = getattr(args, "loop", 1)
    if isinstance(loop_val, bool):
        return 2 if loop_val else 1
    if isinstance(loop_val, int):
        return max(1, loop_val)
    return 1


# ======================================================================
# Default sample image per task type (bundled in sample/)
# ======================================================================

_IMG_STREET = "sample/img/sample_street.jpg"
_IMG_ROAD = "sample/img/sample_road.jpg"
# Super-resolution needs a genuinely low-resolution input, otherwise the upscaled
# output is indistinguishable from the source. The right size depends on the
# model's scale factor: ESPCN (x2/x3/x4) reads a 275x150 crop, Real-ESRGAN
# (x2/x4/x8) a smaller 165x90 one so the x8 output stays a sane size.
_IMG_LOWRES_275x150 = "sample/img/sample_lowres275x150.png"
_IMG_LOWRES_165x90 = "sample/img/sample_lowres165x90.png"
_VID_DANCE_GROUP = "assets/videos/dance-group.mov"
_VID_BLACKBOX = "assets/videos/blackbox-city-road.mp4"
_VID_DOGS = "assets/videos/dogs.mp4"
_VID_SNOWBOARD = "assets/videos/snowboard.mp4"
# Super-resolution needs a genuinely low-resolution source, or the upscaled
# output is indistinguishable from the input (and the frames are huge).
_VID_LOWRES = "assets/videos/lowres-drone-city-road.mp4"

# Tasks that accept image input only (no video/camera/rtsp stream).
#   - embedding/reid/attribute_recognition: image-pair / single-image tasks
#   - object_pose_estimation (DOPE): static-object pose, sample is sample/dope/*.png
#   - 3d_object_detection (SFA3D): LiDAR .bin input, no video
# NOTE: hand_detection / hand_landmark are NOT image-only — they run the single
# model per frame on video/camera/RTSP the same way they run on a whole image
# (no palm-detector crop stage), so they use the normal stream pipeline.
# NOTE: -v/-c/-r are still accepted as CLI options; stream input is rejected at
# runtime by _reject_image_only_stream_input() with a clear message.
_IMAGE_ONLY_TASKS = {
    "embedding", "reid", "attribute_recognition",
    "face_recognition", "person_attribute", "face_attribute",
    "person_reid", "image_retrieval", "visual_place_recognition",
    "object_pose_estimation", "3d_object_detection",
}

_DEFAULT_SAMPLE_IMAGE = {
    "object_detection":       _IMG_STREET,
    "mainbody_detection":     _IMG_STREET,
    "face_detection":         "sample/img/sample_face.jpg",
    "obb_detection":          "sample/img/sample_airport_satellite_view.png",
    "pose_estimation":        "sample/img/sample_people.jpg",
    "hand_detection":         "sample/img/sample_person_a2.jpg",
    "hand_landmark":          "sample/img/sample_hand.jpg",
    "face_alignment":         "sample/img/sample_face_a1.jpg",
    "instance_segmentation":  _IMG_STREET,
    "semantic_segmentation":  _IMG_ROAD,
    "classification":         "sample/img/sample_dog.jpg",
    "image_classification":   "sample/img/sample_dog.jpg",
    "oriented_object_detection": "sample/img/sample_airport_satellite_view.png",
    "face_recognition":       "sample/img/face_pair",
    "face_attribute":         "sample/img/sample_person_a1.jpg",
    "face_landmark":          "sample/img/sample_face_a1.jpg",
    "person_attribute":       "sample/img/sample_person_a1.jpg",
    "person_reid":            "sample/reid/queries/sample_person_a2.jpg",
    "image_retrieval":        "sample/img/sample_person_a2.jpg",
    "visual_place_recognition": "sample/vpr/queries/q1.jpg",
    "image_matting":          "sample/img/sample_person_b.jpg",
    "low_light_enhancement":  "sample/img/sample_lowlight.jpg",
    "zero_shot_image_classification": "sample/img/sample_dog.jpg",
    "zero_shot_instance_segmentation": _IMG_STREET,
    "depth_estimation":       _IMG_ROAD,
    "image_denoising":        "sample/img/sample_denoising.jpg",
    "super_resolution":       _IMG_LOWRES_275x150,
    "image_enhancement":      "sample/img/sample_lowlight.jpg",
    "embedding":              "sample/img/face_pair",
    "attribute_recognition":  "sample/img/sample_person_a1.jpg",
    "reid":                   "sample/img/person_pair",
    "ppu":                    _IMG_STREET,
    "keypoint_detection":     _IMG_STREET,
    "object_pose_estimation": "sample/dope/000000.png",
    "panoptic_driving_perception": _IMG_ROAD,
    "3d_object_detection":    "sample/zod/velodyne/018591.bin",
    # No industrial-defect sample ships with dx_app, and these models produce a
    # feature response for any input, so a structured scene is the honest default
    # rather than a stand-in that implies a defect dataset is bundled.
    "anomaly_detection":      _IMG_ROAD,
}

# Per-model sample image overrides, applied ahead of the task default.
# Keys are matched as prefixes against the factory's model name normalised to
# lowercase alphanumerics — factories report names in inconsistent casing
# ("espcn-x4_17x17", "Espcn_x3", "Realesrgan X4"), so an exact-match table is brittle.
_MODEL_SAMPLE_IMAGE_OVERRIDE = {
    "realesrgan": _IMG_LOWRES_165x90,
    "espcn":      _IMG_LOWRES_275x150,
    # scored against a memory bank of good images: a picture of what the shipped
    # bank was built from (also the variant's default_image in config.json)
    "patchcore":  "sample/patchcore/burnt_01.jpg",
}

# ======================================================================
# Default sample video per task type (downloaded to assets/videos/)
# ======================================================================

_DEFAULT_SAMPLE_VIDEO = {
    "object_detection":       _VID_SNOWBOARD,
    "mainbody_detection":     _VID_SNOWBOARD,
    "face_detection":         _VID_DANCE_GROUP,
    "obb_detection":          "assets/videos/obb.mp4",
    "pose_estimation":        "assets/videos/dance-solo.mov",
    "hand_detection":         "assets/videos/hand.mp4",
    "hand_landmark":          "assets/videos/hand.mp4",
    "face_alignment":         "assets/videos/face-alignment-closeup.mp4",
    "instance_segmentation":  _VID_DOGS,
    "semantic_segmentation":  _VID_BLACKBOX,
    "classification":         _VID_DOGS,
    "depth_estimation":       _VID_BLACKBOX,
    "image_denoising":        "assets/videos/noisy_hand.mp4",
    "super_resolution":       _VID_LOWRES,
    "image_enhancement":      "assets/videos/lowlight.mp4",
    "embedding":              None,   # image-only task
    "attribute_recognition":  None,   # image-only task
    "reid":                   None,   # image-only task
    "ppu":                    _VID_SNOWBOARD,
    "keypoint_detection":     _VID_SNOWBOARD,
    "object_pose_estimation": _VID_SNOWBOARD,
    "panoptic_driving_perception": _VID_BLACKBOX,
    # LiDAR .bin input only; there is no video form of a point cloud.
    "3d_object_detection":    None,
    "anomaly_detection":      _VID_BLACKBOX,
}


def _variant_spec(factory) -> dict:
    """The factory's variant config, when it is a family factory.

    A family factory serves every variant of its family, so per-variant behaviour --
    image-only-ness and the default sample media -- comes from the variant config
    rather than from a table keyed on the task name. The dx-modelzoo task rename
    invalidates those keys, and two of its moves would otherwise change behaviour
    outright (reid/casvit -> image_classification, embedding/eigenplaces ->
    super_resolution). The tables remain the fallback for a hand-written factory.
    """
    spec = getattr(factory, "spec", None)
    return spec if isinstance(spec, dict) else {}


def resolve_companion_models(factory, primary_path: str) -> List[tuple]:
    """``[(role, absolute path)]`` for the extra .dxnn files *factory* needs.

    A factory opts in by defining ``get_companion_models(primary_path)`` returning
    ``[(role, filename-or-path)]``; a relative name is resolved in the primary model's
    own directory, which is how every deployment keeps a model set together.

    Declaring this on the FACTORY rather than on the command line keeps the one-``-m``
    contract that run_demo.sh, the sweeps and every generated entry script rely on.

    A missing companion raises. Falling back to the primary alone would produce a
    heatmap that still looks like a heatmap while meaning something else entirely --
    the exact failure that a single-network "EfficientAD" example already demonstrated.
    """
    getter = getattr(factory, "get_companion_models", None)
    if getter is None:
        return []
    declared = getter(primary_path) or []

    base = Path(primary_path).resolve().parent
    resolved = []
    for role, name in declared:
        path = Path(name)
        if not path.is_absolute():
            path = base / path
        if not path.is_file():
            raise FileNotFoundError(
                f"[DXAPP] [ERROR] companion model for role {role!r} not found: {path}\n"
                f"  {type(factory).__name__} needs it alongside the primary model "
                f"({Path(primary_path).name}).\n"
                "  This model set must be downloaded together; running the primary "
                "network alone would produce a different measurement under the same "
                "name."
            )
        resolved.append((role, str(path)))
    return resolved


def _is_image_only(factory, task_type: Optional[str]) -> bool:
    spec = _variant_spec(factory)
    if "image_only" in spec:
        return bool(spec["image_only"])
    return task_type in _IMAGE_ONLY_TASKS


def _resolve_default_sample_image(task_type: Optional[str],
                                  model_name: Optional[str] = None) -> str:
    """Default sample image for a task, with per-model overrides applied."""
    key = "".join(c for c in (model_name or "").lower() if c.isalnum())
    for prefix, image in _MODEL_SAMPLE_IMAGE_OVERRIDE.items():
        if key.startswith(prefix):
            return image
    return _DEFAULT_SAMPLE_IMAGE.get(task_type, _IMG_STREET)


def _resolve_default_sample_image_for(factory, task_type: Optional[str]) -> str:
    spec = _variant_spec(factory)
    if spec.get("default_image"):
        return spec["default_image"]
    return _resolve_default_sample_image(task_type, _factory_model_name(factory))


def _factory_model_name(factory=None) -> Optional[str]:
    if factory and hasattr(factory, "get_model_name"):
        return factory.get_model_name()
    return None


def _apply_default_input(args, factory=None) -> None:
    """If no input source was specified, fall back to a bundled sample image."""
    has_input = any([
        getattr(args, "image", None),
        getattr(args, "video", None),
        getattr(args, "camera", None) is not None and getattr(args, "camera", None) != -1,
        getattr(args, "rtsp", None),
    ])
    if has_input:
        return

    task_type = factory.get_task_type() if factory else None
    # Image-only tasks: do not auto-fill an input. Let the dispatcher show a
    # hint so the user explicitly provides an image with --image.
    if _is_image_only(factory, task_type):
        return
    default_image = _resolve_default_sample_image_for(factory, task_type)
    args.image = default_image
    logger.info(f"No input specified. Using default sample: {default_image}")


def _show_image_only_no_input_hint(args, factory=None) -> bool:
    task_type = factory.get_task_type() if factory and hasattr(factory, "get_task_type") else ""
    if not _is_image_only(factory, task_type) or getattr(args, "image", None):
        return False

    hint = _resolve_default_sample_image_for(factory, task_type)
    logger.info(
        f"Task '{task_type}' takes image input only.\n"
        f"        -> Provide an image with --image (-i), "
        f"e.g. --image {hint}")
    return True


def _has_stream_input(args) -> bool:
    return bool(
        getattr(args, "video", None)
        or getattr(args, "camera", None) is not None
        or getattr(args, "rtsp", None)
    )


def _reject_image_only_stream_input(args, factory=None) -> None:
    task_type = factory.get_task_type() if factory and hasattr(factory, "get_task_type") else ""
    if not _is_image_only(factory, task_type) or not _has_stream_input(args):
        return

    logger.error(
        "Task '%s' supports image input only (--image). "
        "Video/camera input requires a detection crop pipeline "
        "and is not supported in single-model examples. "
        "Use --image (-i) to provide an image file or directory.",
        task_type,
    )
    sys.exit(1)


def _find_script(name: str) -> Optional[str]:
    """Locate a setup script relative to dx_app root."""
    # Walk up from this file to find dx_app root (contains setup.sh)
    candidate = Path(__file__).resolve()
    for _ in range(10):
        candidate = candidate.parent
        if (candidate / name).is_file():
            return str(candidate / name)
    return None


def _auto_download_model(model_path: Path) -> bool:
    """Attempt to download a missing model via setup_sample_models.sh."""
    script = _find_script("setup_sample_models.sh")
    if not script:
        return False
    model_stem = model_path.stem
    models_dir = str(model_path.parent) if str(model_path.parent) != "." else "./assets/models"
    logger.info(f"Model not found: {model_path} — attempting auto-download...")
    result = subprocess.run(
        [script, f"--output={models_dir}", "--models", model_stem],
        timeout=300)
    return result.returncode == 0 and model_path.is_file()


def _auto_download_videos() -> bool:
    """Attempt to download sample videos via setup_sample_videos.sh."""
    script = _find_script("setup_sample_videos.sh")
    if not script:
        return False
    logger.info("Videos not found — attempting auto-download...")
    result = subprocess.run(
        [script, "--output=./assets/videos"],
        timeout=600)
    return result.returncode == 0


# ======================================================================
# Input validation
# ======================================================================

def example_key(name: str) -> str:
    """The example key of an entry script stem (SDKREQ-529).

    Entry scripts are named ``<example>_sync.py`` / ``<example>_async.py``
    (optionally ``_cpp_postprocess``). For a per-model script ``<example>``
    is the registry ``variant``. The family's ORT-off debug scripts
    (``yolov8-n_640x640_sync_ort_off.py``) carry a trailing ``_ort_off``,
    which is dropped first.
    """
    if name.endswith("_ort_off"):
        name = name[: -len("_ort_off")]
    for suf in ("_async_cpp_postprocess", "_sync_cpp_postprocess",
                "_cpp_postprocess", "_async", "_sync"):
        if name.endswith(suf):
            return name[: -len(suf)]
    return name


def _example_key_from_argv0() -> str:
    """:func:`example_key` of the entry script that started this process."""
    return example_key(Path(sys.argv[0]).stem)  # stem drops ".py"


def _resolve_default_model_path() -> Optional[str]:
    """Resolve this example's default .dxnn from config/model_registry.json.

    Returns ``assets/models/<dxnn_file>`` for the example key, or ``None`` when
    the registry or entry is missing (caller then errors out).
    """
    key = _example_key_from_argv0()
    if not key:
        return None
    reg_path = _find_script("config/model_registry.json") or \
        (_find_project_root() / "config" / "model_registry.json"
         if _find_project_root() else None)
    if not reg_path or not Path(reg_path).is_file():
        return None
    try:
        import json
        with open(reg_path) as f:
            entries = json.load(f)
    except Exception:
        return None
    for row in entries:
        if isinstance(row, dict) and row.get("dxnn_file") and row.get("variant") == key:
            return f"assets/models/{row['dxnn_file']}"
    return None


def _find_project_root() -> Optional[Path]:
    """Walk up from this file to the dx_app root (the dir containing setup.sh)."""
    candidate = Path(__file__).resolve()
    for _ in range(10):
        candidate = candidate.parent
        if (candidate / "setup.sh").is_file():
            return candidate
    return None


def _validate_model(args) -> None:
    """Resolve/validate the model path (SDKREQ-529 policy).

    - ``-m`` omitted  : resolve this example's default model from the registry
      and auto-download it if missing (convenience path).
    - ``-m <path>``   : an explicit path is a contract — a missing file errors
      out immediately and does NOT trigger the auto-downloader.
    """
    if not getattr(args, "model", None):
        default = _resolve_default_model_path()
        if not default:
            logger.error(
                "Model path is required. Use --model (-m) option.\n"
                "        → Download:  ./setup.sh --models <variant>\n"
                "        → Or use:    ./run_demo.sh  (auto-downloads demo models)")
            sys.exit(1)
        args.model = default
        logger.info(f"No model specified (-m). Using example default: {default}")
        model = Path(args.model)
        if model.is_file():
            return
        if _auto_download_model(model):
            logger.info(f"Model downloaded successfully: {args.model}")
            return
        logger.error(
            f"Model file not found: {args.model}\n"
            f"        → Download:  ./setup.sh --models {model.stem}\n"
            f"        → Or use:    ./run_demo.sh  (auto-downloads demo models)")
        sys.exit(1)

    # Explicit -m: no auto-download — a wrong path is a user error.
    model = Path(args.model)
    if model.is_file():
        return
    logger.error(
        f"Model file not found: {args.model}\n"
        f"        → Check the path, or omit -m to use this example's default model.\n"
        f"        → Download:  ./setup.sh --models {model.stem}")
    sys.exit(1)


def _validate_media(args, factory=None) -> None:
    """Validate explicit image/video paths (SDKREQ-529 policy).

    A wrong ``--image``/``--video`` path errors out immediately — we never fall
    back to a default sample and never auto-download. ``.bin``-requiring 3D
    examples reject a non-.bin input.
    """
    task_type = factory.get_task_type() if factory and hasattr(factory, "get_task_type") else ""
    if getattr(args, "image", None):
        p = Path(args.image)
        if not p.exists():
            logger.error(f"Input file not found: {args.image}")
            sys.exit(1)
        if not p.is_file() and not p.is_dir():
            logger.error(f"Image path must be a valid file or directory: {args.image}")
            sys.exit(1)
        # 3D LiDAR examples consume raw point clouds — reject a non-.bin file.
        if (task_type == "3d_object_detection" and p.is_file()
                and p.suffix.lower() != ".bin"):
            logger.error(
                "This example requires a LiDAR point-cloud .bin input "
                f"(--image / -i). Got: {args.image}")
            sys.exit(1)

    if not getattr(args, "video", None):
        return
    p = Path(args.video)
    if not p.is_file():
        logger.error(f"Input file not found: {args.video}")
        sys.exit(1)


def _validate_loop(args) -> None:
    """Validate loop and live-source options."""
    loop = getattr(args, "loop", 1)
    if isinstance(loop, bool):
        loop = 2 if loop else 1
    if isinstance(loop, int) and loop < 1:
        logger.error("--loop must be >= 1.")
        sys.exit(1)
    is_live = (getattr(args, "camera", None) is not None) or \
              (getattr(args, "rtsp", None) is not None)
    if is_live and isinstance(loop, int) and loop > 1:
        logger.error("--loop is not valid with --camera or --rtsp.")
        sys.exit(1)


def _validate_inputs(args, factory=None) -> None:
    """Pre-validate input paths before starting inference."""
    _validate_model(args)
    _validate_media(args, factory)
    _validate_loop(args)


# ======================================================================
# SyncRunner
# ======================================================================

class SyncRunner:
    """
    Generic synchronous runner for any model using factory pattern.

    Features ported from OLD yolov5 common-feature-alignment:
    - Structured run-directory with ``run_info.txt``
    - Multi-loop with averaged performance summary
    - Automatic tensor dump on exception (input + output + reason.txt)
    - 7-field metrics (read/pre/infer/post/render/save/display)
    - VideoWriter mp4v → XVID fallback
    - DX-RT version check, input pre-validation
    """

    def __init__(
        self,
        factory,
        use_ort: Optional[bool] = None,
        cpp_postprocessor=None,
        cpp_convert_fn=None,
        cpp_visualize_fn=None,
        on_engine_init=None,
        display_size: tuple = None,
    ):
        self.factory = factory
        self._use_ort = use_ort
        self._cpp_postprocessor = cpp_postprocessor
        self._cpp_convert_fn = cpp_convert_fn
        self._cpp_original_masks = False
        self._cpp_visualize_fn = cpp_visualize_fn
        self._on_engine_init = on_engine_init
        self._display_size = display_size or _DEFAULT_DISPLAY_SIZE

        self.ie: Optional[Any] = None
        self._companion_engines: List[tuple] = []
        self.input_width = 0
        self.input_height = 0
        self.preprocessor = None
        self.postprocessor = None
        self.visualizer = None

        self._save = False
        self._save_dir: Optional[str] = None
        self._loop: int = 1
        self._dump_tensors = False
        self._model_path = ""
        self._verbose = False
        self._fast_postprocess = False
        self._sr_cache: Optional[dict] = None  # cached SR probe info
        self._config: dict = {}                # loaded config.json (may be empty)
        self._sr_halo_cli: Optional[int] = None  # --sr-tile-halo (None = unset)
        self._sr_halo: Optional[int] = None      # resolved once, then cached
        self._sr_tiling_logged = False           # tiles-per-frame line: once per run
        self._video_writer_size = None  # (w, h) the writer was opened with
        self._verify_source = ""  # DXAPP_VERIFY "input_image" of a stream

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, args) -> None:
        """Main entry point."""
        with interrupt_scope():
            try:
                self._run(args)
            except KeyboardInterrupt:
                # SIGINT/SIGTERM outside a stream loop (setup, image mode): end cleanly.
                logger.info("\nInterrupted by user.")

    def _run(self, args) -> None:
        _check_dxrt_version()
        _apply_default_input(args, self.factory)
        _reject_image_only_stream_input(args, self.factory)
        # An image-only example given no image answers with the hint before anything
        # else -- it needs no model to say "use --image" (a missing model used to win).
        if _show_image_only_no_input_hint(args, self.factory):
            return
        _validate_inputs(args, self.factory)

        self._verbose = getattr(args, "show_log", False)
        self._model_path = args.model
        self._fast_postprocess = getattr(args, "fast_postprocess", False)
        self._sr_halo_cli = getattr(args, "sr_tile_halo", None)
        self._init_engine(args.model, _resolve_config_path(args))

        self._save = getattr(args, "save", False)
        self._save_dir = getattr(args, "save_dir", None)
        self._dump_tensors = getattr(args, "dump_tensors", False)
        self._loop = _parse_loop_value(args)

        logger.info("\nStarting inference...")
        self._dispatch_input(args)

    def _dispatch_input(self, args) -> None:
        """Route to the correct inference method based on input args."""
        display = args.display
        task = self.factory.get_task_type() if hasattr(self.factory, "get_task_type") else ""
        _reject_image_only_stream_input(args, self.factory)
        if _is_image_only(self.factory, task) and not getattr(args, "image", None):
            _show_image_only_no_input_hint(args, self.factory)
            return
        if getattr(args, "image", None):
            if os.path.isdir(args.image):
                self._image_dir_inference(args.image, display)
            else:
                self._image_inference(args.image, display)
        elif getattr(args, "video", None):
            self._stream_inference(args.video, display)
        elif getattr(args, "camera", None) is not None:
            self._stream_inference(args.camera, display)
        elif getattr(args, "rtsp", None):
            self._stream_inference(args.rtsp, display)

    # ------------------------------------------------------------------
    # Engine initialisation
    # ------------------------------------------------------------------

    def _init_engine(self, model_path: str, config_path: Optional[str] = None) -> None:
        from dx_engine import InferenceOption  # type: ignore[import-not-found]
        from .device_select import open_engine

        option = InferenceOption()
        if self._use_ort is None:
            if not option.get_use_ort():
                logger.error("USE_ORT=OFF is not supported in this example.")
                sys.exit(1)
            self.ie = open_engine(model_path)
        elif self._use_ort is False:
            option.set_use_ort(False)
            self.ie = open_engine(model_path, option)
        else:
            self.ie = open_engine(model_path)

        _check_model_version(self.ie)

        self._companion_engines = []
        for role, path in resolve_companion_models(self.factory, model_path):
            engine = open_engine(path)
            _check_model_version(engine)
            self._companion_engines.append((role, engine))
            logger.info(f"Companion model ({role}): {path}")

        input_info = self.ie.get_input_tensors_info()
        shape = input_info[0]["shape"]
        self._input_dtype = input_info[0].get("dtype", np.uint8)
        self._input_shape = shape
        self._nchw = len(shape) >= 4 and shape[1] in (1, 3, 4)
        self.input_height, self.input_width = self._resolve_input_shape(shape)
        logger.info(f"\nModel loaded: {model_path}")
        logger.info(f"Model input size (WxH): {self.input_width}x{self.input_height}")
        if len(shape) < 3:
            logger.warning(f"Non-image model detected (shape={shape}).")

        if config_path:
            config = load_config(config_path, verbose=self._verbose)
            if config:
                self._config = config
                self.factory.load_config(config)

        self.preprocessor = self.factory.create_preprocessor(self.input_width, self.input_height)
        self.postprocessor = self.factory.create_postprocessor(self.input_width, self.input_height)
        self._maybe_enable_fast_postprocess()
        self.visualizer = self.factory.create_visualizer()
        if self._on_engine_init is not None:
            self._on_engine_init(self)

    @staticmethod
    def _resolve_input_shape(shape):
        if len(shape) >= 4:
            if shape[-1] in (1, 3, 4):
                return shape[1], shape[2]
            return shape[2], shape[3]
        if len(shape) == 3:
            return shape[1], shape[2]
        if len(shape) == 2:
            return 1, shape[1]
        return 1, 1

    def _maybe_enable_fast_postprocess(self) -> None:
        """Swap in the opt-in fast postprocessor when requested and available."""
        if not getattr(self, "_fast_postprocess", False):
            return
        fast = self.factory.create_fast_postprocessor(self.input_width, self.input_height)
        if fast is not None:
            self.postprocessor = fast
            logger.info("Fast postprocess ENABLED (opt-in, approximation path)")
        else:
            logger.warning(
                "--fast-postprocess requested but no fast variant is available "
                "for this model; using standard postprocessor")

    # ------------------------------------------------------------------
    # Pipeline steps
    # ------------------------------------------------------------------

    def preprocess(self, image: np.ndarray):
        return self.preprocessor.process(image)

    def _prep_input(self, input_tensor: np.ndarray) -> np.ndarray:
        """Coerce dtype/layout to what the engine expects, without running it.

        Split out of :meth:`infer` so the tiled SR path can prepare many tiles
        and submit them through ``run_async`` itself.
        """
        expected = getattr(self, "_input_dtype", None)
        if expected is not None and input_tensor.dtype != expected:
            if expected == np.float32 and input_tensor.dtype == np.uint8:
                input_tensor = input_tensor.astype(np.float32) / 255.0
            else:
                input_tensor = input_tensor.astype(expected)
        # HWC → CHW for NCHW models (e.g., ViT, DeiT)
        # Skip if already CHW (channel dim first); detect HWC by last dim being small channel count
        # and first two dims being spatial (both > 4)
        if getattr(self, "_nchw", False) and input_tensor.ndim == 3:
            h, w, c = input_tensor.shape
            if c in (1, 3, 4) and h > 4 and w > 4:
                input_tensor = np.transpose(input_tensor, (2, 0, 1))
        return input_tensor

    def infer(self, input_tensor: np.ndarray) -> List[np.ndarray]:
        prepared = self._prep_input(input_tensor)
        outputs = list(self.ie.run([prepared]))
        # Primary first, then companions in the order the factory declared them.
        # Teacher and autoencoder are the same shape, so nothing downstream could
        # recover the mapping if this order were incidental.
        for _role, engine in self._companion_engines:
            outputs.extend(engine.run([prepared]))
        return outputs

    def postprocess(self, outputs: List[np.ndarray], ctx):
        if self._cpp_postprocessor is not None:
            self._preprocess_ctx = ctx
            converted = [
                o.astype(np.float32)
                if o.dtype not in (np.float32, np.float64, np.int32, np.int64, np.uint8)
                else o for o in outputs
            ]
            if getattr(self, "_cpp_original_masks", False):
                if ctx is None:
                    raise ValueError("original-mask postprocessing requires this frame's context")
                cpp_result = self._cpp_postprocessor.postprocess_original_masks(
                    converted, ctx.original_width, ctx.original_height,
                    int(ctx.pad_x), int(ctx.pad_y), float(ctx.scale))
            else:
                cpp_result = self._cpp_postprocessor.postprocess(converted)
            if self._cpp_convert_fn is not None:
                try:
                    results = self._cpp_convert_fn(cpp_result, ctx)
                except TypeError:
                    results = self._cpp_convert_fn(cpp_result)
            else:
                results = cpp_result

            # Scale C++ results to original coords. Skip when _cpp_convert_fn
            # is None — that indicates PythonFallbackPostProcess which already
            # returns results in original image coordinates.
            if ctx is not None and results is not None and self._cpp_convert_fn is not None:
                self._scale_cpp_results_to_original(results, ctx)

            return results
        return self.postprocessor.process(outputs, ctx)

    def _scale_cpp_results_to_original(self, results, ctx):
        """Scale C++ postprocessor results from model input space to original image space."""
        try:
            from ..utility.preprocessing import scale_to_original

            for r in results:
                if hasattr(r, 'box') and r.box and len(r.box) >= 4:
                    bx = [float(v) for v in r.box[:4]]
                    if all(v <= 1.01 for v in bx) and any(v > 0 for v in bx):
                        bx[0] *= self.input_width
                        bx[1] *= self.input_height
                        bx[2] *= self.input_width
                        bx[3] *= self.input_height
                    x1, y1 = scale_to_original(bx[0], bx[1], ctx)
                    x2, y2 = scale_to_original(bx[2], bx[3], ctx)
                    r.box = [x1, y1, x2, y2]

                elif hasattr(r, 'cx') and hasattr(r, 'cy') and hasattr(r, 'width') and hasattr(r, 'height'):
                    nx, ny = scale_to_original(r.cx, r.cy, ctx)
                    scale = getattr(ctx, 'scale', 1.0) or 1.0
                    r.cx = float(nx)
                    r.cy = float(ny)
                    r.width = float(r.width / scale)
                    r.height = float(r.height / scale)

                if hasattr(r, 'keypoints') and r.keypoints:
                    for kp in r.keypoints:
                        if hasattr(kp, 'x') and hasattr(kp, 'y'):
                            kp.x, kp.y = scale_to_original(kp.x, kp.y, ctx)
                            kp.x = float(kp.x)
                            kp.y = float(kp.y)
        except Exception:
            pass

    def visualize(self, image: np.ndarray, results, *, source_path: str = None) -> np.ndarray:
        # SFA3D visualizer uses the source path to locate KITTI calib/camera images.
        if source_path and hasattr(self.visualizer, "set_source_path"):
            self.visualizer.set_source_path(source_path)
        if self._cpp_visualize_fn is not None:
            ctx = getattr(self, '_preprocess_ctx', None)
            return self._cpp_visualize_fn(image, results, self.visualizer, ctx)
        return self.visualizer.visualize(image, results)

    # ------------------------------------------------------------------
    # Looped execution wrapper
    # ------------------------------------------------------------------

    def _run_looped(self, *, loop: int, display: bool, save: bool,
                    run_once: Callable[[int, bool], dict]) -> dict:
        """Execute *run_once* up to *loop* times. Save only on first loop."""
        agg_metrics = _create_sync_metrics()
        agg_count = 0
        agg_elapsed = 0.0
        processed_loops = 0
        summary_render = display or save

        for loop_idx in range(loop):
            if loop > 1 and self._verbose:
                logger.info(f"\n{'='*40}\n Loop [{loop_idx + 1}/{loop}]\n{'='*40}")
            save_enabled = save and (loop_idx == 0)
            result = run_once(loop_idx, save_enabled)
            _add_sync_metrics(agg_metrics, result["metrics"])
            agg_count += result["count"]
            agg_elapsed += result["elapsed"]
            processed_loops += 1
            if result.get("quit_requested", False):
                break

        return {"metrics": agg_metrics, "count": agg_count,
                "elapsed": agg_elapsed, "processed_loops": processed_loops,
                "summary_render": summary_render}

    def _print_average_summary(self, result: dict, *, loop: int) -> None:
        count = result["count"]
        if loop <= 1 or count <= 0:
            return
        processed = result["processed_loops"]
        if self._verbose:
            if processed < loop:
                logger.info(f"\nAverage performance over {processed}/{loop} loops "
                      "(stopped early)")
            else:
                logger.info(f"\nAverage performance over {loop} loops")
        print_sync_performance_summary(
            result["metrics"], count, result["elapsed"],
            result["summary_render"])

    # ------------------------------------------------------------------
    # Image inference
    # ------------------------------------------------------------------

    def _image_inference_once(self, image_path: str, display: bool,
                              save_enabled: bool,
                              run_dir: Optional[Path]) -> dict:
        metrics = _create_sync_metrics()
        t_start = time.perf_counter()

        # LiDAR-aware load: .bin point cloud → BEV frame; otherwise cv2.imread.
        from ..utility.lidar_input import load_display_frame
        img = load_display_frame(
            image_path,
            input_height=self.input_height,
            input_width=self.input_width,
        )
        t_read = time.perf_counter()

        input_tensor: Optional[np.ndarray] = None
        outputs: List[np.ndarray] = []
        try:
            t0 = time.perf_counter()
            input_tensor, ctx = self.preprocess(img)
            t1 = time.perf_counter()
            outputs = self.infer(input_tensor)
            t2 = time.perf_counter()
            results = self.postprocess(outputs, ctx)
            t3 = time.perf_counter()

            self._try_verify_dump(results, image_path, img)

            output_img = self.visualize(img, results, source_path=image_path)
            t4 = time.perf_counter()

            metrics["sum_read"] += t_read - t_start
            metrics["sum_preprocess"] += t1 - t0
            metrics["sum_inference"] += t2 - t1
            metrics["sum_postprocess"] += t3 - t2
            metrics["sum_render"] += t4 - t3

            if self._dump_tensors and run_dir:
                dump_tensors(input_tensor, outputs, run_dir / "tensors")

            # Super-resolution: also save the upscaled output on its own.
            sr_only = None
            task_type = self.factory.get_task_type() \
                if hasattr(self.factory, "get_task_type") else ""
            if task_type == "super_resolution" and results:
                sr_only = getattr(results[0], "output_image", None)
            metrics["sum_save"] += self._save_image_output(
                output_img, image_path, save_enabled, run_dir, sr_only=sr_only)
            metrics["sum_display"] += self._display_image_output(
                output_img, display)

            if self._verbose:
                logger.info(
                    f"  Read: {(t_read-t_start)*1000:.2f}ms  Pre: {(t1-t0)*1000:.2f}ms  "
                    f"Infer: {(t2-t1)*1000:.2f}ms  Post: {(t3-t2)*1000:.2f}ms  "
                    f"Render: {(t4-t3)*1000:.2f}ms")

        except Exception:
            dump_dir = run_dir if run_dir else create_run_dir(
                "image-exception", os.path.basename(image_path),
                self._save_dir)
            dump_tensors_on_exception(input_tensor, outputs,
                                      dump_dir / "tensors")
            logger.warning(f"Exception — tensors dumped → {dump_dir / 'tensors'}")
            raise

        return {"metrics": metrics, "count": 1,
                "elapsed": time.perf_counter() - t_start,
                "quit_requested": False}

    def _show_output(self, img: np.ndarray) -> None:
        """Display image in a screen-aware resizable window."""
        from common.utility import show_output
        show_output(img)

    def _try_verify_dump(self, results, image_path: str,
                         img: np.ndarray) -> None:
        """Dump numerical verification JSON if DXAPP_VERIFY=1."""
        if not is_verify_enabled():
            return
        task = self.factory.get_task_type() \
            if hasattr(self.factory, "get_task_type") else ""
        dump_verify_json(
            results, image_path, self._model_path,
            task, (img.shape[0], img.shape[1]),
            verbose=self._verbose, ctx=getattr(self, "_preprocess_ctx", None))

    def _save_image_output(self, output_img: np.ndarray, image_path: str,
                           save_enabled: bool,
                           run_dir: Optional[Path],
                           sr_only: Optional[np.ndarray] = None) -> float:
        """Save output image to run_dir and/or DXAPP_SAVE_IMAGE. Returns time.

        For super-resolution, ``sr_only`` (the upscaled output without the
        side-by-side comparison panel) is saved alongside as ``*_output_only``,
        matching the tiled SR path.
        """
        env_save = os.environ.get("DXAPP_SAVE_IMAGE")
        if not save_enabled and not env_save:
            return 0.0
        if output_img is None:
            self._warn_nothing_rendered(image_path)
            return 0.0
        t0 = time.perf_counter()
        if save_enabled and run_dir and output_img is not None:
            base = os.path.splitext(os.path.basename(image_path))[0]
            run_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(run_dir / f"{base}_result.jpg"), output_img)
            if sr_only is not None:
                cv2.imwrite(str(run_dir / f"{base}_output_only.jpg"), sr_only)
        if env_save and output_img is not None:
            cv2.imwrite(env_save, output_img)
            if sr_only is not None:
                _stem, _ext = os.path.splitext(env_save)
                cv2.imwrite(f"{_stem}_output_only{_ext}", sr_only)
        return time.perf_counter() - t0

    def _warn_nothing_rendered(self, image_path: str) -> None:
        """Say that --save wrote nothing, and why -- once per run.

        A comparison visualizer keeps the first image as its reference and returns no
        frame for it, so a single-image run legitimately saves nothing. Without this
        message the run looks completely successful -- performance summary, run
        directory, no picture -- and the only way to find out why is to read the
        visualizer.
        """
        if getattr(self, "_nothing_rendered_warned", False):
            return
        self._nothing_rendered_warned = True
        name = os.path.basename(image_path) if image_path else "the input"
        if getattr(self.visualizer, "NEEDS_REFERENCE", False):
            logger.warning(
                "No output image for %s: this task compares against a reference, and "
                "the FIRST image becomes that reference (nothing to compare it with "
                "yet). Pass a directory holding 2 or more images so each one after the "
                "first is compared -- e.g. --image sample/img/face_pair (or "
                "sample/img/person_pair for Re-ID).", name)
        else:
            logger.warning(
                "No output image for %s: the visualizer returned no frame, so nothing "
                "was saved.", name)

    def _display_image_output(self, output_img: np.ndarray,
                              display: bool) -> float:
        """Show image and return imshow time (excludes user wait)."""
        if not display or output_img is None:
            return 0.0
        t0 = time.perf_counter()
        if _has_display():
            self._show_output(output_img)
        elif self._verbose:
            logger.info(_MSG_HEADLESS_SKIP)
        t_display = time.perf_counter() - t0
        # Block until user closes — outside timing.
        if _has_display():
            while not _window_should_close("Output"):
                time.sleep(0.01)
        return t_display

    def _image_inference(self, image_path: str, display: bool) -> None:
        if self._verbose:
            logger.info(f"Input image: {image_path}")
            img_probe = cv2.imread(image_path)
            if img_probe is not None:
                logger.info(f"Resolution (WxH): "
                      f"{img_probe.shape[1]}x{img_probe.shape[0]}")

        if self._is_sr_tiled():
            img = cv2.imread(image_path)
            if img is not None:
                self._run_image_sr_tiled(img, display, image_path)
            return

        need_run_dir = self._save or self._dump_tensors

        def run_once(loop_idx: int, save_enabled: bool) -> dict:
            run_dir = None
            if need_run_dir and (save_enabled or self._dump_tensors):
                run_dir = create_run_dir(
                    "image", os.path.basename(image_path), self._save_dir)
                write_run_info(run_dir, self._model_path, image_path)
            return self._image_inference_once(
                image_path, display, save_enabled, run_dir)

        result = self._run_looped(
            loop=self._loop, display=display, save=self._save,
            run_once=run_once)
        if self._loop <= 1 and result["count"] > 0:
            print_sync_performance_summary(
                result["metrics"], result["count"], result["elapsed"],
                display or self._save)
        self._print_average_summary(result, loop=self._loop)
        if display and _has_display():
            cv2.destroyAllWindows()

    def _image_dir_inference(self, dir_path: str, display: bool) -> None:
        extensions = ("*.jpg", "*.jpeg", "*.png", "*.bmp",
                      "*.tiff", "*.tif", "*.webp", "*.bin")  # .bin = KITTI velodyne LiDAR
        image_files: List[str] = []
        for ext in extensions:
            image_files.extend(glob.glob(os.path.join(dir_path, ext)))
            image_files.extend(glob.glob(os.path.join(dir_path, ext.upper())))
        image_files = sorted(set(image_files))
        if not image_files:
            raise FileNotFoundError(f"No images found in: {dir_path}")

        if self._verbose:
            logger.info(f"Processing {len(image_files)} images from: {dir_path}")
        need_run_dir = self._save or self._dump_tensors

        def run_once(loop_idx: int, save_enabled: bool) -> dict:
            batch_metrics = _create_sync_metrics()
            batch_count = 0
            batch_start = time.perf_counter()
            batch_run_dir = None
            if need_run_dir and (save_enabled or self._dump_tensors):
                batch_run_dir = create_run_dir(
                    "image-dir", os.path.basename(dir_path), self._save_dir)
                write_run_info(batch_run_dir, self._model_path, dir_path)

            for i, img_path in enumerate(image_files, 1):
                if self._verbose:
                    logger.info(f"\n[{i}/{len(image_files)}] "
                          f"{os.path.basename(img_path)}")
                sub_dir = None
                if batch_run_dir:
                    base = os.path.splitext(os.path.basename(img_path))[0]
                    sub_dir = batch_run_dir / base
                    # Created lazily, where the image is actually written: a comparison
                    # visualizer renders nothing for its reference frame, and creating
                    # the folder here left an empty 1_reference/ that reads like an
                    # output which failed to be written.
                result = self._image_inference_once(
                    img_path, display, save_enabled, sub_dir)
                _add_sync_metrics(batch_metrics, result["metrics"])
                batch_count += result["count"]

            return {"metrics": batch_metrics, "count": batch_count,
                    "elapsed": time.perf_counter() - batch_start,
                    "quit_requested": False}

        result = self._run_looped(
            loop=self._loop, display=display, save=self._save,
            run_once=run_once)
        if self._loop <= 1 and result["count"] > 0:
            print_sync_performance_summary(
                result["metrics"], result["count"], result["elapsed"],
                display or self._save)
        self._print_average_summary(result, loop=self._loop)
        if display and _has_display():
            cv2.destroyAllWindows()

    # ------------------------------------------------------------------
    # Stream inference
    # ------------------------------------------------------------------

    def _process_stream_frame(self, frame: np.ndarray,
                              frame_count: int, run_dir: Optional[Path],
                              source_label: str,
                              do_render: bool = True) -> dict:
        """Run pre/infer/post/viz on a single frame. Returns timing dict + output."""
        input_tensor: Optional[np.ndarray] = None
        outputs: List[np.ndarray] = []
        try:
            t0 = time.perf_counter()
            input_tensor, ctx = self.preprocess(frame)
            t1 = time.perf_counter()
            outputs = self.infer(input_tensor)
            t2 = time.perf_counter()

            if self._dump_tensors and run_dir:
                dump_tensors(input_tensor, outputs,
                             run_dir / "tensors",
                             frame_index=frame_count)

            results = self.postprocess(outputs, ctx)
            t3 = time.perf_counter()
            self._try_verify_dump(results, self._verify_source, frame)
            output_frame = self.visualize(frame, results) if do_render else None
            t4 = time.perf_counter()
        except Exception:
            dump_target = run_dir if run_dir else create_run_dir(
                "stream-exception", source_label.replace(":", "_"),
                self._save_dir)
            dump_tensors_on_exception(
                input_tensor, outputs, dump_target / "tensors",
                frame_index=frame_count)
            logger.warning(f"Exception at frame {frame_count} — "
                  f"tensors dumped → {dump_target / 'tensors'}")
            raise

        return {"output_frame": output_frame,
                "t_pre": t1 - t0, "t_infer": t2 - t1,
                "t_post": t3 - t2, "t_render": t4 - t3}

    def _init_sr_cache(self) -> None:
        """Probe once to cache SR scale info for tiled video processing."""
        if self._sr_cache is not None:
            return
        tile_w, tile_h = self.input_width, self.input_height
        probe = np.zeros((tile_h, tile_w, 1), dtype=np.uint8)
        try:
            out = self.infer(probe)
            arr = np.squeeze(out[0]) if out else np.array([])
            if arr.ndim == 3:
                oth, otw = arr.shape[1], arr.shape[2]
            elif arr.ndim == 2:
                oth, otw = arr.shape[0], arr.shape[1]
            else:
                oth, otw = tile_h, tile_w
            scale_x = max(1, otw // tile_w)
            scale_y = max(1, oth // tile_h)
            self._sr_cache = {
                "scale_x": scale_x, "scale_y": scale_y,
                "oth": oth, "otw": otw,
            }
        except Exception:
            self._sr_cache = None

    def _process_sr_stream_frame(self, frame: np.ndarray,
                                 frame_count: int) -> dict:
        """Tiled super-resolution for a single video frame."""
        tile_w, tile_h = self.input_width, self.input_height
        sr = self._sr_cache
        scale_x, scale_y = sr["scale_x"], sr["scale_y"]
        oth, otw = sr["oth"], sr["otw"]

        t0 = time.perf_counter()
        orig_h, orig_w = frame.shape[:2]
        out_w, out_h = orig_w * scale_x, orig_h * scale_y
        t1 = time.perf_counter()

        sr_y, tiles_done, tiles_planned = self._sr_tiled_luma(
            frame, tile_h, tile_w, scale_y, scale_x)
        t2 = time.perf_counter()

        sr_bgr = self._merge_ycrcb(sr_y, frame, out_w, out_h)
        self._try_verify_dump([SuperResolutionResult(output_image=sr_bgr, scale_factor=scale_x)],
                              self._verify_source, frame)
        t3 = time.perf_counter()

        # Side-by-side canvas
        lr_up = cv2.resize(frame, (out_w, out_h),
                           interpolation=cv2.INTER_CUBIC)
        canvas = np.zeros((out_h, out_w * 2 + 4, 3), dtype=np.uint8)
        canvas[:, :out_w] = lr_up
        canvas[:, out_w + 4:] = sr_bgr
        cv2.putText(canvas, f"Bicubic ({orig_w}x{orig_h})",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
        cv2.putText(canvas,
                    f"ESPCN x{scale_x} ({out_w}x{out_h}, {tiles_done} tiles)",
                    (out_w + 14, 25), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 100), 2)
        t4 = time.perf_counter()

        return {"output_frame": canvas,
                "t_pre": t1 - t0, "t_infer": t2 - t1,
                "t_post": t3 - t2, "t_render": t4 - t3}

    def _save_stream_frame(self, output_frame: np.ndarray,
                           writer: Optional[cv2.VideoWriter]) -> float:
        """Write frame to video writer. Returns time spent."""
        if writer is None or output_frame is None:
            return 0.0
        t0 = time.perf_counter()
        # Resize to the writer's frame size — cv2 drops mismatched frames silently
        write_video_frame(writer, output_frame, self._video_writer_size)
        return time.perf_counter() - t0

    def _display_stream_frame(self, output_frame: np.ndarray,
                              display: bool, frame_count: int) -> tuple:
        """Show frame if display enabled. Returns (time_spent, quit_requested)."""
        if not display or output_frame is None:
            return 0.0, False
        t0 = time.perf_counter()
        quit_requested = False
        if _has_display():
            self._show_output(output_frame)
            if _window_should_close("Output"):
                quit_requested = True
        elif frame_count == 1 and self._verbose:
            logger.info(_MSG_HEADLESS_SKIP)
        return time.perf_counter() - t0, quit_requested

    def _stream_loop_body(self, cap, frame_count, run_dir, source_label,
                          display, metrics):
        """Process one frame from the capture source. Returns (frame_count, quit)."""
        t_read_start = time.perf_counter()
        ret, frame = cap.read()
        t_read_end = time.perf_counter()
        if not ret:
            return frame_count, True  # end-of-stream

        frame_count += 1
        result = self._process_stream_frame(
            frame, frame_count, run_dir, source_label)

        metrics["sum_read"] += t_read_end - t_read_start
        metrics["sum_preprocess"] += result["t_pre"]
        metrics["sum_inference"] += result["t_infer"]
        metrics["sum_postprocess"] += result["t_post"]
        metrics["sum_render"] += result["t_render"]

        metrics["sum_save"] += self._save_stream_frame(
            result["output_frame"], None)  # writer handled outside

        t_disp, quit_requested = self._display_stream_frame(
            result["output_frame"], display, frame_count)
        metrics["sum_display"] += t_disp
        progress_tick(metrics)   # [PROGRESS] for front ends (DXAPP_PROGRESS=1)
        return frame_count, quit_requested

    @staticmethod
    def _classify_source(source: Union[str, int]):
        """Classify video source and return (is_live, source_label)."""
        is_live = isinstance(source, int) or (
            isinstance(source, str) and source.lower().startswith("rtsp://"))
        label = f"camera:{source}" if isinstance(source, int) else str(source)
        return is_live, label

    @staticmethod
    def _accumulate_stream_metrics(metrics: dict, result: dict, t_read: float):
        """Accumulate per-frame timing metrics."""
        metrics["sum_read"] += t_read
        metrics["sum_preprocess"] += result["t_pre"]
        metrics["sum_inference"] += result["t_infer"]
        metrics["sum_postprocess"] += result["t_post"]
        metrics["sum_render"] += result["t_render"]

    @staticmethod
    def _release_capture(writer, cap):
        """Release video capture resources."""
        if writer is not None:
            writer.release()
        cap.release()
        if _has_display():
            cv2.destroyAllWindows()

    def _stream_inference_once(self, source: Union[str, int],
                               display: bool, save_enabled: bool,
                               run_dir: Optional[Path]) -> dict:
        cap = open_camera_capture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open source: {source}")

        is_live, source_label = self._classify_source(source)
        self._verify_source = source_label
        if is_live:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if self._verbose:
            logger.info(f"Input: {source_label}")
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            logger.info(f"Resolution: {w}x{h}, FPS: {fps:.1f}, "
                  f"Frames: {total if total > 0 else 'N/A'}")
        else:
            logger.info("Processing... Only FPS will be displayed.")

        metrics = _create_sync_metrics()
        frame_count = 0
        quit_requested = False
        writer = None

        # Detect if this model needs tiled super-resolution
        use_sr_tiled = self._is_sr_tiled()
        if use_sr_tiled:
            self._init_sr_cache()
            use_sr_tiled = self._sr_cache is not None

        start_time = time.perf_counter()
        # Preview rate for the serial sync loop. -s still renders every frame.
        preview_interval_s = 0.1
        last_preview = 0.0
        env_save = os.environ.get("DXAPP_SAVE_IMAGE")

        try:
            while True:
                t_read_start = time.perf_counter()
                ret, frame = cap.read()
                t_read = time.perf_counter() - t_read_start
                if not ret:
                    break

                # Opened on the first frame, not before the first read: a live
                # source stopped before it delivers one (RTSP still waiting for
                # its first keyframe) leaves no empty, unplayable output video -
                # even when a second Ctrl-C kills a run blocked in cap.read().
                if writer is None and save_enabled and run_dir:
                    writer = self._init_video_writer_probed(cap, run_dir)

                frame_count += 1
                now = time.perf_counter()
                preview_due = display and (now - last_preview) >= preview_interval_s
                do_render = bool(save_enabled or env_save or preview_due)
                if use_sr_tiled:
                    result = self._process_sr_stream_frame(
                        frame, frame_count)
                else:
                    result = self._process_stream_frame(
                        frame, frame_count, run_dir, source_label,
                        do_render=do_render)
                if preview_due and result.get("output_frame") is not None:
                    last_preview = now

                self._accumulate_stream_metrics(metrics, result, t_read)
                metrics["sum_save"] += self._save_stream_frame(
                    result["output_frame"], writer)

                t_disp, quit_requested = self._display_stream_frame(
                    result["output_frame"], display and preview_due, frame_count)
                metrics["sum_display"] += t_disp
                progress_tick(metrics)   # [PROGRESS] for front ends (DXAPP_PROGRESS=1)

                if quit_requested:
                    break
        except KeyboardInterrupt:
            logger.info("\nInterrupted by user.")
            # Stop the whole run: without this, --loop N starts the next pass.
            quit_requested = True
        finally:
            self._release_capture(writer, cap)

        elapsed = time.perf_counter() - start_time
        if frame_count == 0:
            logger.warning(no_frames_message(
                source_label, quit_requested, bool(save_enabled and run_dir)))
        elif self._loop <= 1:
            print_sync_performance_summary(
                metrics, frame_count, elapsed, display or save_enabled)

        return {"metrics": metrics, "count": frame_count,
                "elapsed": elapsed, "quit_requested": quit_requested}

    def _stream_inference(self, source: Union[str, int],
                          display: bool) -> None:
        need_run_dir = self._save or self._dump_tensors

        def run_once(loop_idx: int, save_enabled: bool) -> dict:
            run_dir = None
            if need_run_dir and (save_enabled or self._dump_tensors):
                src_name = f"camera{source}" if isinstance(source, int) \
                    else os.path.splitext(
                        os.path.basename(str(source)))[0] or "stream"
                run_dir = create_run_dir("stream", src_name, self._save_dir)
                write_run_info(run_dir, self._model_path, source)
            return self._stream_inference_once(
                source, display, save_enabled, run_dir)

        result = self._run_looped(
            loop=self._loop, display=display, save=self._save,
            run_once=run_once)
        self._print_average_summary(result, loop=self._loop)

    # ------------------------------------------------------------------
    # VideoWriter with mp4v → XVID fallback
    # ------------------------------------------------------------------

    def _init_video_writer_probed(self, cap: cv2.VideoCapture,
                                  run_dir: Path) -> cv2.VideoWriter:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        if w <= 0 or h <= 0:
            raise RuntimeError(
                f"Cannot determine video dimensions (w={w}, h={h}).")
        # Remembered because writer.get(CAP_PROP_FRAME_*) returns 0 on some builds
        self._video_writer_size = (w, h)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        save_path = str(run_dir / "output.mp4")
        writer = cv2.VideoWriter(save_path, fourcc, fps, (w, h))
        if writer.isOpened():
            if self._verbose:
                logger.info(f"Saving output video: {save_path}")
            return writer
        writer.release()

        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        save_path = str(run_dir / "output.avi")
        writer = cv2.VideoWriter(save_path, fourcc, fps, (w, h))
        if writer.isOpened():
            if self._verbose:
                logger.info(f"Saving output video: {save_path} (XVID fallback)")
            return writer
        writer.release()
        raise RuntimeError("Failed to open VideoWriter for output.")

    # ------------------------------------------------------------------
    # Super-resolution helpers
    # ------------------------------------------------------------------

    def _log_sr_tiling(self, orig_w, orig_h, tile_w, tile_h, halo, tiles) -> None:
        """Report the tiling plan once per run.

        At a fixed model input the per-frame cost is driven by how many tiles the
        frame is cut into — that is how many inferences run per frame. Logged once
        (the plan only changes with input size or halo) so a stream does not repeat
        it every frame.
        """
        if self._sr_tiling_logged:
            return
        self._sr_tiling_logged = True
        logger.info(
            f"SR tiling: {orig_w}x{orig_h} -> {tiles} tiles of {tile_w}x{tile_h} "
            f"(halo={halo} px), so {tiles} inferences per frame")

    def _resolve_sr_halo(self) -> int:
        """Tile halo for the tiled SR path.

        ``--sr-tile-halo`` > config.json ``sr_tile_halo`` > ``DXAPP_SR_TILE_HALO``
        > default. Resolved once per run against this model's tile size.
        """
        if self._sr_halo is None:
            self._sr_halo = resolve_runner_halo(
                cli=self._sr_halo_cli, config=self._config,
                tile_h=self.input_height, tile_w=self.input_width,
                verbose=self._verbose)
        return self._sr_halo

    def _probe_sr_output_size(self, tile_h, tile_w):
        """Learn the model's output tile size. Only the shape matters, so a zero
        tile is enough — no need for real image data."""
        probe = np.zeros((tile_h, tile_w, 1), dtype=np.uint8)
        probe_out = self.infer(probe)
        arr = np.squeeze(probe_out[0]) if probe_out else np.array([])
        if arr.ndim == 3:
            return arr.shape[1], arr.shape[2]
        if arr.ndim == 2:
            return arr.shape[0], arr.shape[1]
        return tile_h * 2, tile_w * 2

    def _sr_tiled_luma(self, bgr, tile_h, tile_w, scale_y, scale_x):
        """Tiled super-resolution of one BGR frame -> SR luminance plane.

        Tiles are cut with a halo (see ``sr_tiling``) and only their valid centres
        are stitched, so no tile seams appear in the result. The tiles are
        submitted through ``run_async`` so the per-call overhead — which dominates
        a 17x17 forward pass — is pipelined away.

        Returns ``(sr_y, tiles_done, tiles_planned)`` with ``sr_y`` cropped to
        ``orig * scale``.
        """
        orig_h, orig_w = bgr.shape[:2]
        halo = self._resolve_sr_halo()
        padded_h, padded_w, plans = plan_tiles(orig_h, orig_w, tile_h, tile_w, halo)
        self._log_sr_tiling(orig_w, orig_h, tile_w, tile_h, halo, len(plans))

        lr_bgr = cv2.copyMakeBorder(
            bgr, 0, padded_h - orig_h, 0, padded_w - orig_w, cv2.BORDER_REPLICATE)
        # ESPCN is trained on MATLAB rgb2ycbcr Y, so feed limited-range Y rather
        # than full-range gray.
        lr_gray = bgr_to_y_limited(lr_bgr)

        # Each tile is stitched as it arrives, so the frame never holds every
        # tile output at once.
        sr_y, tiles_done = run_and_assemble_tiles(
            self.ie, self._prep_input, lr_gray, plans, tile_h, tile_w,
            padded_h * scale_y, padded_w * scale_x, scale_y, scale_x)

        return (sr_y[:orig_h * scale_y, :orig_w * scale_x],
                tiles_done, len(plans))

    @staticmethod
    def _merge_ycrcb(sr_y, lr_bgr, out_w, out_h):
        # sr_y comes out of ESPCN as a limited-range Y, so the chroma planes and
        # the inverse matrix must use the limited-range convention too.
        lr_ycrcb = bgr_to_ycrcb_limited(lr_bgr)
        cr_up = cv2.resize(lr_ycrcb[:, :, 1], (out_w, out_h),
                           interpolation=cv2.INTER_CUBIC)
        cb_up = cv2.resize(lr_ycrcb[:, :, 2], (out_w, out_h),
                           interpolation=cv2.INTER_CUBIC)
        return ycrcb_limited_to_bgr(np.stack([sr_y, cr_up, cb_up], axis=2))

    def _run_image_sr_tiled(self, img: np.ndarray, display: bool,
                             image_path: str = "") -> None:
        _run_sr_image_loops(
            self, lambda first: self._run_image_sr_tiled_once(
                img, display, image_path, first), display)

    def _run_image_sr_tiled_once(self, img: np.ndarray, display: bool,
                                 image_path: str, first: bool) -> dict:
        t_start = time.perf_counter()
        tile_w, tile_h = self.input_width, self.input_height
        orig_h, orig_w = img.shape[:2]

        t0 = time.perf_counter()
        oth, otw = self._probe_sr_output_size(tile_h, tile_w)
        scale_x = max(1, otw // tile_w)
        scale_y = max(1, oth // tile_h)
        out_w, out_h = orig_w * scale_x, orig_h * scale_y

        t_i0 = time.perf_counter()
        sr_y, tiles_done, tiles_planned = self._sr_tiled_luma(
            img, tile_h, tile_w, scale_y, scale_x)
        t_i1 = time.perf_counter()

        sr_bgr = self._merge_ycrcb(sr_y, img, out_w, out_h)
        self._try_verify_dump([SuperResolutionResult(output_image=sr_bgr, scale_factor=scale_x)],
                              image_path, img)
        t3 = time.perf_counter()

        lr_up = cv2.resize(img, (out_w, out_h),
                           interpolation=cv2.INTER_CUBIC)
        canvas = np.zeros((out_h, out_w * 2 + 4, 3), dtype=np.uint8)
        canvas[:, :out_w] = lr_up
        canvas[:, out_w+4:] = sr_bgr
        cv2.putText(canvas, f"Bicubic ({orig_w}x{orig_h})",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
        cv2.putText(canvas,
                    f"ESPCN x{scale_x} ({out_w}x{out_h}, {tiles_done} tiles)",
                    (out_w + 14, 25), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 100), 2)
        t4 = time.perf_counter()

        logger.info(
            f"\nSR tiled: {tiles_done}/{tiles_planned} tiles "
            f"(halo={self._resolve_sr_halo()} px), "
            f"LR {orig_w}x{orig_h} -> SR {out_w}x{out_h} (x{scale_x})")
        env_save = os.environ.get("DXAPP_SAVE_IMAGE")
        if env_save and first:
            cv2.imwrite(env_save, canvas)
            # Also save the upscaled output on its own (no Bicubic panel / labels),
            # alongside the side-by-side image, so the raw x{scale} result at full
            # resolution is available as its own file. Self-descriptive suffix so the
            # user can tell the two apart: "<name>_output_only" next to the combined.
            _stem, _ext = os.path.splitext(env_save)
            cv2.imwrite(f"{_stem}_output_only{_ext}", sr_bgr)

        if self._save and first:
            run_dir = create_run_dir(
                "image", os.path.basename(image_path) if image_path else "sr_output",
                self._save_dir)
            write_run_info(run_dir, self._model_path, image_path or "unknown")
            # Clear, self-descriptive names: one side-by-side comparison, one raw output.
            cv2.imwrite(str(run_dir / "sr_input_output.jpg"), canvas)  # side-by-side: input | SR output
            cv2.imwrite(str(run_dir / "sr_output_only.jpg"), sr_bgr)   # SR output only (full x{scale} res)

        t5 = None
        if display:
            if _has_display():
                t_d0 = time.perf_counter()
                self._show_output(canvas)
                t5 = time.perf_counter()
            elif self._verbose:
                logger.info(_MSG_HEADLESS_SKIP)

        result = _sr_image_result(t_start, t0, t_i0, t_i1, t3, t4, t5)
        if self._loop <= 1:
            print_image_processing_summary(t_start, t0, t_i0, t_i1, t3, t4, t5)

        if display and _has_display():
            while not _window_should_close("Output"):
                time.sleep(0.01)
            cv2.destroyAllWindows()
        return result

    def _is_sr_tiled(self) -> bool:
        task_type = self.factory.get_task_type() \
            if hasattr(self.factory, "get_task_type") else ""
        if task_type != "super_resolution":
            return False
        # The tiled path is a luminance-only (Y-channel) pipeline: it feeds
        # 1-channel grayscale tiles and reconstructs chroma via bicubic YCrCb.
        # It only applies to single-channel-input SR models (e.g. ESPCN
        # [1,H,W,1]). Full-color SR models (e.g. RealESRGAN [1,H,W,3]) must use
        # the standard 3-channel postprocess/visualize path — feeding them
        # grayscale produces a wrong, discolored result that differs from C++.
        shape = getattr(self, "_input_shape", None)
        if shape is not None and len(shape) >= 4:
            in_ch = shape[1] if self._nchw else shape[-1]
            if in_ch != 1:
                return False
        probe = np.zeros((self.input_height, self.input_width, 1),
                         dtype=np.uint8)
        try:
            out = self.infer(probe)
            arr = np.squeeze(out[0]) if out else np.array([])
            if arr.ndim == 3:
                ph = arr.shape[1]
            elif arr.ndim == 2:
                ph = arr.shape[0]
            else:
                ph = 0
            return ph > self.input_height
        except Exception:
            return False
