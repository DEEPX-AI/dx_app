#!/usr/bin/env python3
# Copyright (C) 2018- DEEPX Ltd. All rights reserved.
"""
Asynchronous inference runner using factory pattern.

Provides a pipelined async runner with separate threads.

Pipeline (5 workers + main-thread display):
    read_worker → preprocess_worker → wait_worker → postprocess_worker → render_worker
    display runs on the **main thread** (cv2.imshow GUI constraint).

Uses ``ie.run_async()`` + ``ie.wait()`` for true asynchronous pipelining so that
preprocessing of the next frame overlaps with inference of the current frame.

Features ported from OLD yolov5 common-feature-alignment:
- True async via run_async / wait with inflight tracking
- Graceful shutdown via stop_event + SENTINEL chain + queue drain
- Worker exception capture and re-raise on main thread
- Display on main thread (cv2.imshow)
- Input + output tensor dump (normal & exception)
- Structured run-directory with run_info.txt
- VideoWriter mp4v → XVID fallback
- Per-image save support (image input via async)
- Multi-loop support (--loop N)
- Display resize to prevent slowdown on 4K input
- Extended async metrics (inflight tracking, sum_save, sum_display)
- DXAPP_SAVE_IMAGE env-var support
- Exception auto-dump with run_dir auto-creation
"""

import glob
import os
import sys
import time
import threading
import traceback
import logging
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Union

import numpy as np
import cv2

from ..base.i_processor import SuperResolutionResult
from ..inputs import InputFactory
from ..utility import print_async_performance_summary_legacy, SafeQueue
from ..utility import print_image_processing_summary, print_sync_performance_summary
from ..utility.camera import open_camera_capture
from ..utility.progress import progress_tick
from ..utility.video_io import no_frames_message, write_video_frame
from ..utility.colorspace import bgr_to_y_limited, bgr_to_ycrcb_limited, ycrcb_limited_to_bgr
from .interrupts import interrupt_scope
from .run_dir import create_run_dir, write_run_info, dump_tensors, dump_tensors_on_exception
from .sr_tiling import (
    plan_tiles, resolve_runner_halo, run_and_assemble_tiles,
)
from .verify_serialize import is_verify_enabled, dump_verify_json

# Import shared validation / version check / helpers from sync_runner
from .sync_runner import (
    _check_dxrt_version, _validate_inputs, _apply_default_input, _has_display,
    _resolve_config_path, _parse_loop_value, _window_should_close,
    _create_sync_metrics, _add_sync_metrics, _sr_image_result, _run_sr_image_loops,
    _DEFAULT_SAMPLE_IMAGE, _IMG_STREET, _IMAGE_ONLY_TASKS,
    _show_image_only_no_input_hint, _reject_image_only_stream_input,
    resolve_companion_models,
)

logger = logging.getLogger(__name__)

# Sentinel object for queue termination chain
_SENTINEL = object()
_ASYNC_QUEUE_MAXSIZE = 4

# How many stale frames offer_latest() will evict in one call before giving up.
# A small bound keeps the helper O(1)-ish even if another thread is refilling.
_DISPLAY_DROP_LIMIT = 8

# Live preview budget. Frames the window will not show are not drawn: drawing
# every frame fills render_queue (maxsize 4) and the back-pressure reaches
# inference. --no-display passes display=False and skips this entirely.
# -s / DXAPP_SAVE_IMAGE still render every frame because the file is the overlay.
_PREVIEW_INTERVAL_S = 1.0 / 60.0


def offer_latest(display_q, item, on_drop=None) -> bool:
    """Publish a frame for display, dropping stale frames instead of blocking.

    The preview window is a *best-effort* consumer. A queued frame that has been
    superseded is worthless to the viewer, but blocking until the window catches
    up propagates back-pressure through the render worker into the inference
    pipeline -- which is what made end-to-end FPS collapse to the GUI's rate as
    soon as ``--no-display`` was omitted.

    So: try to enqueue; if the queue is full, evict the OLDEST frame and retry.
    ``_SENTINEL`` is never evicted, because it is the shutdown marker and losing
    it would hang the display loop.

    Args:
        display_q: the bounded display queue.
        item: the rendered frame to publish.
        on_drop: optional callable invoked once per dropped frame (metrics).

    Returns:
        True if the frame was published, False if it had to be abandoned.
    """
    for _ in range(_DISPLAY_DROP_LIMIT):
        if display_q.put(item, block=False):
            return True
        stale = display_q.try_get()
        if stale is None:            # drained by the consumer; retry the put
            continue
        if stale is _SENTINEL:       # shutdown marker: put it back, drop ours
            display_q.put(stale, block=False)
            return False
        if on_drop is not None:
            on_drop(stale)
    return False
_DEFAULT_DISPLAY_SIZE = (960, 640)


class _ImageFrame(NamedTuple):
    frame: np.ndarray
    save_path: Optional[str]


class AsyncRunner:
    """
    Generic asynchronous runner for any model using factory pattern.

    Five-worker pipeline (display on main):
        read_worker → preprocess_worker(+run_async) → wait_worker →
        postprocess_worker → render_worker → display on main thread
    """

    def __init__(
        self,
        factory,
        use_ort: Optional[bool] = None,
        on_engine_init=None,
        display_size: tuple = _DEFAULT_DISPLAY_SIZE,
    ):
        self.factory = factory
        self._use_ort = use_ort
        self._on_engine_init = on_engine_init
        self._display_size = display_size

        self.ie: Optional[Any] = None
        self._companion_engines: List[tuple] = []
        self.preprocessor = None
        self.postprocessor = None
        self.visualizer = None
        self.input_width = 0
        self.input_height = 0

        # C++ postprocess support
        self._cpp_postprocessor = None
        self._cpp_convert_fn = None
        self._cpp_original_masks = False
        self._cpp_visualize_fn = None
        self._fast_postprocess = False

        # Runtime options
        self._save = False
        self._save_dir: Optional[str] = None
        self._dump_tensors = False
        self._loop: int = 1
        self._model_path = ""
        self._run_dir: Optional[Path] = None
        self._is_image_input = False
        self._input_path = ""      # For verify dump
        self._verbose = False

        # SR tiled fallback (ESPCN etc.)
        self._sr_cache: Optional[dict] = None
        self._config: dict = {}                  # loaded config.json (may be empty)
        self._sr_halo_cli: Optional[int] = None  # --sr-tile-halo (None = unset)
        self._sr_halo: Optional[int] = None      # resolved once, then cached
        self._sr_tiling_logged = False           # tiles-per-frame line: once per run

        # Pipeline state
        self._stop_event = threading.Event()
        self._metrics_lock = threading.Lock()
        self._metrics: Dict[str, object] = {}
        self._worker_error: Dict[str, object] = {"name": None, "exc": None}
        self._video_writer = None
        self._video_writer_size = None  # (w, h) the writer was opened with
        self._pending_video = None  # (run_dir, w, h, fps): opened on the first saved frame
        self.frame_count = 0

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------

    @staticmethod
    def _create_async_metrics() -> Dict[str, object]:
        return {
            "sum_read": 0.0,
            "sum_preprocess": 0.0,
            "sum_inference": 0.0,
            "sum_inference_turnaround": 0.0,
            "sum_wait_block": 0.0,
            "sum_reqid_queue_wait": 0.0,
            "sum_reqid_enqueue_block": 0.0,
            "sum_postprocess": 0.0,
            "sum_render": 0.0,
            "sum_save": 0.0,
            "sum_display": 0.0,
            "infer_completed": 0,
            "render_completed": 0,
            "save_completed": 0,
            "display_completed": 0,
            "infer_first_ts": None,
            "infer_last_ts": None,
            "inflight_last_ts": None,
            "inflight_current": 0,
            "inflight_max": 0,
            "inflight_time_sum": 0.0,
        }

    # ------------------------------------------------------------------
    # Queue factory
    # ------------------------------------------------------------------

    def _create_queues(self) -> dict:
        return {
            "read_queue": SafeQueue(maxsize=_ASYNC_QUEUE_MAXSIZE),
            "reqid_queue": SafeQueue(maxsize=_ASYNC_QUEUE_MAXSIZE),
            "output_queue": SafeQueue(maxsize=_ASYNC_QUEUE_MAXSIZE),
            "render_queue": SafeQueue(maxsize=_ASYNC_QUEUE_MAXSIZE),
            "display_queue": SafeQueue(maxsize=_ASYNC_QUEUE_MAXSIZE),
        }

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
        if task in _IMAGE_ONLY_TASKS and not getattr(args, "image", None):
            _show_image_only_no_input_hint(args, self.factory)
            return
        if getattr(args, "image", None):
            self._is_image_input = True
            if os.path.isdir(args.image):
                self._run_image_dir(args.image, display)
            elif self._is_sr_tiled():
                self._run_image_sr(args.image, display)
            else:
                self._run_image(args.image, display)
        elif getattr(args, "video", None):
            self._is_image_input = False
            source = args.video
            if self._is_sr_tiled():
                self._run_stream_sr(source, display)
            else:
                self._run_stream(source, display)
        elif getattr(args, "camera", None) is not None:
            self._is_image_input = False
            source = args.camera
            if self._is_sr_tiled():
                self._run_stream_sr(source, display)
            else:
                self._run_stream(source, display)
        elif getattr(args, "rtsp", None):
            self._is_image_input = False
            source = args.rtsp
            if self._is_sr_tiled():
                self._run_stream_sr(source, display)
            else:
                self._run_stream(source, display)
        else:
            logger.error("No input source specified.")
            sys.exit(1)

    # ------------------------------------------------------------------
    # Engine initialisation
    # ------------------------------------------------------------------

    def _init_engine(self, model_path: str,
                     config_path: Optional[str] = None) -> None:
        from dx_engine import InferenceOption  # type: ignore[import-not-found]
        from .device_select import open_engine

        option = InferenceOption()
        if self._use_ort is False:
            option.set_use_ort(False)
            self.ie = open_engine(model_path, option)
        else:
            self.ie = open_engine(model_path)

        self._companion_engines = []
        for role, path in resolve_companion_models(self.factory, model_path):
            self._companion_engines.append((role, open_engine(path)))
            logger.info(f"Companion model ({role}): {path}")

        input_info = self.ie.get_input_tensors_info()
        shape = input_info[0]["shape"]
        self._input_dtype = input_info[0].get("dtype", None)
        self._input_shape = shape
        self._nchw = len(shape) >= 4 and shape[1] in (1, 3, 4)
        if len(shape) >= 4:
            if shape[-1] in (1, 3, 4):
                input_h, input_w = shape[1], shape[2]
            else:
                input_h, input_w = shape[2], shape[3]
        elif len(shape) == 3:
            input_h, input_w = shape[1], shape[2]
        elif len(shape) == 2:
            input_h, input_w = 1, shape[1]
        else:
            input_h, input_w = 1, 1

        logger.info(f"\nModel loaded: {model_path}")
        logger.info(f"Model input size (WxH): {input_w}x{input_h}")

        if config_path:
            from ..config import load_config
            config = load_config(config_path, verbose=self._verbose)
            if config:
                self._config = config
                self.factory.load_config(config)

        self.preprocessor = self.factory.create_preprocessor(input_w, input_h)
        self.postprocessor = self.factory.create_postprocessor(input_w, input_h)
        self.visualizer = self.factory.create_visualizer()
        self.input_width = input_w
        self.input_height = input_h
        self._maybe_enable_fast_postprocess()
        if self._on_engine_init is not None:
            self._on_engine_init(self)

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
    # Stop / Drain helpers (graceful shutdown)
    # ------------------------------------------------------------------

    def _set_stop(self, queues: dict) -> None:
        """Signal all workers to stop and drain all queues."""
        self._stop_event.set()
        for q in queues.values():
            # Drain
            while True:
                item = q.try_get()
                if item is None:
                    break
            # Push sentinel
            self._push_sentinel(q)

    def _push_sentinel(self, q: SafeQueue, grace: float = 5.0) -> None:
        """Append the end-of-stream sentinel without discarding queued items.

        A full queue at end-of-stream means the consumer is still working, so
        wait for room — evicting an item here silently dropped the tail frames
        of a stream. Only if nothing drains the queue within `grace` seconds
        (consumer already gone, e.g. quit requested) do we make room, so
        shutdown can never deadlock.
        """
        deadline = time.monotonic() + grace
        while time.monotonic() < deadline:
            if q.put(_SENTINEL, timeout=0.1):
                return
        # Last resort: nobody is consuming — make room so shutdown can finish.
        for _ in range(16):
            q.try_get()
            if q.put(_SENTINEL, block=False):
                return
        logger.warning("Could not post the end-of-stream sentinel (queue stopped).")

    def _enqueue(self, q: SafeQueue, item: object) -> bool:
        """Blocking put with stop_event check and 100ms timeout."""
        while not self._stop_event.is_set():
            if q.put(item, timeout=0.1):
                return True
        return False

    def _dequeue(self, q: SafeQueue, timeout: float = 0.5):
        """Blocking get with stop_event check."""
        while not self._stop_event.is_set():
            item = q.get(timeout=timeout)
            if item is not None:
                return item
        return _SENTINEL

    def _handle_worker_exception(self, name: str, exc: Exception,
                                 queues: dict) -> None:
        with self._metrics_lock:
            if self._worker_error["exc"] is None:
                self._worker_error["name"] = name
                self._worker_error["exc"] = exc
        self._set_stop(queues)

    def _track_inflight_submit(self, timestamp: float) -> None:
        """Update inflight metrics on async submit (call under lock)."""
        m = self._metrics
        if m["infer_first_ts"] is None:
            m["infer_first_ts"] = timestamp
        if m["inflight_last_ts"] is not None:
            dt = timestamp - m["inflight_last_ts"]
            m["inflight_time_sum"] += m["inflight_current"] * dt
        m["inflight_last_ts"] = timestamp
        m["inflight_current"] += 1
        if m["inflight_current"] > m["inflight_max"]:
            m["inflight_max"] = m["inflight_current"]

    def _track_inflight_complete(self, timestamp: float) -> None:
        """Update inflight metrics on wait complete (call under lock)."""
        m = self._metrics
        m["infer_completed"] += 1
        m["infer_last_ts"] = timestamp
        if m["inflight_last_ts"] is not None:
            dt = timestamp - m["inflight_last_ts"]
            m["inflight_time_sum"] += m["inflight_current"] * dt
        m["inflight_last_ts"] = timestamp
        m["inflight_current"] -= 1

    # ------------------------------------------------------------------
    # Workers (5-worker pipeline using run_async/wait)
    # ------------------------------------------------------------------

    def _read_worker(self, input_source, queues: dict) -> None:
        """Read frames from input source and measure read time."""
        read_q = queues["read_queue"]
        try:
            for source_frame in input_source:
                if self._stop_event.is_set():
                    break
                if isinstance(source_frame, _ImageFrame):
                    frame, image_save_path = source_frame
                else:
                    frame, image_save_path = source_frame, None
                t_read = time.perf_counter()
                if not self._enqueue(read_q, (frame, t_read, image_save_path)):
                    break
        except Exception as exc:
            self._handle_worker_exception("read_worker", exc, queues)
        finally:
            self._push_sentinel(read_q)

    def _preprocess_worker(self, queues: dict) -> None:
        """Preprocess + submit async inference (run_async)."""
        read_q = queues["read_queue"]
        reqid_q = queues["reqid_queue"]
        try:
            while not self._stop_event.is_set():
                item = self._dequeue(read_q)
                if item is _SENTINEL:
                    break
                frame, t_read_ts, image_save_path = item
                t_read_done = time.perf_counter()

                t0 = time.perf_counter()
                input_tensor, ctx = self.preprocessor.process(frame)
                t1 = time.perf_counter()

                # Submit async inference
                input_tensor = self._prep_input(input_tensor)
                req_ids = [self.ie.run_async([input_tensor])]
                for _role, engine in self._companion_engines:
                    req_ids.append(engine.run_async([input_tensor]))
                req_id = req_ids
                t_submit = time.perf_counter()

                with self._metrics_lock:
                    self._metrics["sum_read"] += t_read_done - t_read_ts
                    self._metrics["sum_preprocess"] += t1 - t0
                    self._track_inflight_submit(t_submit)

                t_queue_entry = time.perf_counter()
                payload = (frame, input_tensor, req_id, ctx, t_submit, t_queue_entry,
                           image_save_path)
                if not self._enqueue(reqid_q, payload):
                    break
                t_queue_done = time.perf_counter()
                with self._metrics_lock:
                    self._metrics["sum_reqid_enqueue_block"] += t_queue_done - t_queue_entry
        except Exception as exc:
            self._handle_worker_exception("preprocess_worker", exc, queues)
        finally:
            self._push_sentinel(reqid_q)

    def _wait_worker(self, queues: dict) -> None:
        """Wait for async inference results."""
        reqid_q = queues["reqid_queue"]
        output_q = queues["output_queue"]
        try:
            while not self._stop_event.is_set():
                item = self._dequeue(reqid_q)
                if item is _SENTINEL:
                    break
                t_wait_start = time.perf_counter()
                frame, input_tensor, req_id, ctx, t_submit, t_queue_entry, image_save_path = item

                # Companion results are appended in the order the factory declared
                # them: EfficientAD's teacher and autoencoder are the same shape, so
                # the order is the only thing that identifies them.
                outputs = list(self.ie.wait(req_id[0]))
                for (_role, engine), rid in zip(self._companion_engines, req_id[1:]):
                    outputs.extend(engine.wait(rid))
                t_done = time.perf_counter()

                with self._metrics_lock:
                    self._metrics["sum_inference"] += t_done - t_submit
                    self._metrics["sum_inference_turnaround"] += t_done - t_submit
                    self._metrics["sum_wait_block"] += t_done - t_wait_start
                    self._metrics["sum_reqid_queue_wait"] += t_wait_start - t_queue_entry
                    self._track_inflight_complete(t_done)

                # --dump-tensors (normal path)
                if self._dump_tensors and self._run_dir:
                    dump_tensors(input_tensor, outputs,
                                 self._run_dir / "tensors",
                                 frame_index=self.frame_count + 1)

                if not self._enqueue(output_q, (frame, input_tensor, outputs, ctx,
                                                image_save_path)):
                    break
        except Exception as exc:
            # Auto-dump on exception
            if self._run_dir:
                try:
                    dump_tensors_on_exception(
                        input_tensor if 'input_tensor' in dir() else None,
                        outputs if 'outputs' in dir() else [],
                        self._run_dir / "tensors",
                        frame_index=self.frame_count + 1)
                except Exception:
                    pass
            self._handle_worker_exception("wait_worker", exc, queues)
        finally:
            self._push_sentinel(output_q)

    def _verify_dump(self, results, frame) -> None:
        """DXAPP_VERIFY: this frame's results, every frame, in input order."""
        if not is_verify_enabled():
            return
        task = self.factory.get_task_type() \
            if hasattr(self.factory, "get_task_type") else ""
        dump_verify_json(results, self._input_path, self._model_path, task,
                         (frame.shape[0], frame.shape[1]), verbose=self._verbose,
                         ctx=getattr(self, "_preprocess_ctx", None))

    def _postprocess_worker(self, queues: dict) -> None:
        """Run postprocessing on inference outputs."""
        output_q = queues["output_queue"]
        render_q = queues["render_queue"]
        try:
            while not self._stop_event.is_set():
                item = self._dequeue(output_q)
                if item is _SENTINEL:
                    break
                frame, _, outputs, ctx, image_save_path = item

                t0 = time.perf_counter()
                results = self._run_postprocess(outputs, ctx)
                t1 = time.perf_counter()

                self._verify_dump(results, frame)

                with self._metrics_lock:
                    self._metrics["sum_postprocess"] += t1 - t0
                    self.frame_count += 1
                    progress_tick(self._metrics)   # [PROGRESS] for front ends (DXAPP_PROGRESS=1)

                if not self._enqueue(render_q, (frame, results, image_save_path)):
                    break
        except Exception as exc:
            self._handle_worker_exception("postprocess_worker", exc, queues)
        finally:
            self._push_sentinel(render_q)

    def _save_render_output(self, output_img: Optional[np.ndarray],
                            save_enabled: bool, render_idx: int,
                            image_save_path: Optional[str],
                            sr_only: Optional[np.ndarray] = None) -> None:
        """Save a rendered frame (image or video) and env-var export.

        For super-resolution, ``sr_only`` (the upscaled output without the
        side-by-side panel) is saved alongside as ``*_output_only``, matching
        the sync and tiled SR paths.
        """
        if save_enabled and output_img is not None:
            if image_save_path is not None:
                cv2.imwrite(image_save_path, output_img)
                if sr_only is not None:
                    _stem, _ext = os.path.splitext(image_save_path)
                    if _stem.endswith("_result"):
                        _stem = _stem[:-len("_result")]
                    cv2.imwrite(f"{_stem}_output_only{_ext}", sr_only)
                with self._metrics_lock:
                    self._metrics["save_completed"] += 1
            else:
                if self._video_writer is None and self._pending_video is not None:
                    self._open_pending_video_writer()
                if self._video_writer is not None:
                    write_video_frame(self._video_writer, output_img,
                                      self._video_writer_size)
                    with self._metrics_lock:
                        self._metrics["save_completed"] += 1
        env_save = os.environ.get("DXAPP_SAVE_IMAGE")
        if env_save and output_img is not None and render_idx == 0:
            cv2.imwrite(env_save, output_img)
            if sr_only is not None:
                _stem, _ext = os.path.splitext(env_save)
                cv2.imwrite(f"{_stem}_output_only{_ext}", sr_only)

    def _show_output(self, img: Optional[np.ndarray]) -> None:
        """Display image in a screen-aware resizable window."""
        from common.utility import show_output
        show_output(img)

    def _render_worker(self, queues: dict, save_enabled: bool,
                       display: bool = True) -> None:
        """Render + save thread. Pushes frames to display_queue for main."""
        render_q = queues["render_queue"]
        display_q = queues["display_queue"]
        render_idx = 0
        # Frames that get persisted must not be dropped; frames that are only
        # shown on screen must not be allowed to throttle the pipeline.
        lossy_display = not save_enabled
        env_save = os.environ.get("DXAPP_SAVE_IMAGE")
        persist_all = bool(save_enabled or env_save)
        last_preview = 0.0
        try:
            while not self._stop_event.is_set():
                item = self._dequeue(render_q)
                if item is _SENTINEL:
                    break
                frame, results, image_save_path = item

                now = time.perf_counter()
                preview = display and (now - last_preview) >= _PREVIEW_INTERVAL_S
                if not persist_all and not preview:
                    render_idx += 1
                    continue
                if preview:
                    last_preview = now

                t0 = time.perf_counter()
                output_img = self._run_visualize(frame, results)
                t1 = time.perf_counter()
                with self._metrics_lock:
                    self._metrics["sum_render"] += t1 - t0
                    self._metrics["render_completed"] += 1

                sr_only = None
                task_type = self.factory.get_task_type() \
                    if hasattr(self.factory, "get_task_type") else ""
                if task_type == "super_resolution" and results:
                    sr_only = getattr(results[0], "output_image", None)

                t_s0 = time.perf_counter()
                self._save_render_output(
                    output_img, save_enabled, render_idx, image_save_path,
                    sr_only=sr_only)
                with self._metrics_lock:
                    self._metrics["sum_save"] += time.perf_counter() - t_s0

                render_idx += 1
                if lossy_display:
                    # Display-only: never let the window pace inference.
                    offer_latest(display_q, output_img, self._count_display_drop)
                elif not self._enqueue(display_q, output_img):
                    break
        except Exception as exc:
            self._handle_worker_exception("render_worker", exc, queues)
        finally:
            self._push_sentinel(display_q)

    # ------------------------------------------------------------------
    # Display loop (main thread)
    # ------------------------------------------------------------------

    def _count_display_drop(self, _frame) -> None:
        """Count a preview frame dropped because the window fell behind.

        Dropping here is healthy, not an error -- it is what keeps the display
        off the inference critical path -- but it is reported so the behaviour
        stays visible in the performance summary.
        """
        with self._metrics_lock:
            self._metrics["display_dropped"] = \
                self._metrics.get("display_dropped", 0) + 1

    def _run_display_loop(self, queues: dict, display: bool) -> None:
        """Run on main thread. Consumes display_queue."""
        display_q = queues["display_queue"]
        has_gui = _has_display()
        is_image = getattr(self, "_is_image_input", False)
        while not self._stop_event.is_set():
            item = display_q.get(timeout=0.5)
            if item is _SENTINEL:
                break
            if item is None:
                continue
            if not (display and has_gui):
                continue
            t_d0 = time.perf_counter()
            self._show_output(item)
            if is_image:
                # Image mode: pause on each result until user presses a key
                while not _window_should_close("Output"):
                    time.sleep(0.01)
            else:
                # Video/stream mode: check quit on each frame
                if _window_should_close("Output"):
                    self._set_stop(queues)
                    break
            with self._metrics_lock:
                self._metrics["sum_display"] += time.perf_counter() - t_d0
                self._metrics["display_completed"] += 1
            

    # ------------------------------------------------------------------
    # Postprocess / Visualize helpers
    # ------------------------------------------------------------------

    def _run_postprocess(self, outputs: List[np.ndarray], ctx):
        if self._cpp_postprocessor is not None:
            self._preprocess_ctx = ctx
            converted = [
                o.astype(np.float32)
                if o.dtype not in (np.float32, np.float64, np.int32,
                                   np.int64, np.uint8)
                else o for o in outputs
            ]
            if getattr(self, "_cpp_original_masks", False):
                if ctx is None:
                    raise ValueError("original-mask postprocessing requires this frame's context")
                results = self._cpp_postprocessor.postprocess_original_masks(
                    converted, ctx.original_width, ctx.original_height,
                    int(ctx.pad_x), int(ctx.pad_y), float(ctx.scale))
            else:
                results = self._cpp_postprocessor.postprocess(converted)
            if self._cpp_convert_fn is not None:
                try:
                    results = self._cpp_convert_fn(results, ctx)
                except TypeError:
                    results = self._cpp_convert_fn(results)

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

            if isinstance(results, np.ndarray):
                if results.size == 0:
                    return
                cols = results.shape[1] if results.ndim >= 2 else 0
                if cols >= 6:
                    max_coord = float(np.max(np.abs(results[:, :4]))) if results.shape[0] > 0 else 0.0
                    if max_coord <= 1.01 and max_coord > 0:
                        results[:, 0] *= float(self.input_width)
                        results[:, 2] *= float(self.input_width)
                        results[:, 1] *= float(self.input_height)
                        results[:, 3] *= float(self.input_height)
                    for i in range(results.shape[0]):
                        x1, y1 = scale_to_original(float(results[i, 0]), float(results[i, 1]), ctx)
                        x2, y2 = scale_to_original(float(results[i, 2]), float(results[i, 3]), ctx)
                        results[i, 0], results[i, 1] = x1, y1
                        results[i, 2], results[i, 3] = x2, y2
                        if cols > 6:
                            for j in range(6, cols, 2):
                                if j + 1 < cols:
                                    nx, ny = scale_to_original(float(results[i, j]), float(results[i, j+1]), ctx)
                                    results[i, j], results[i, j+1] = nx, ny
                elif cols == 7:
                    scale = getattr(ctx, 'scale', 1.0) or 1.0
                    for i in range(results.shape[0]):
                        nx, ny = scale_to_original(float(results[i, 0]), float(results[i, 1]), ctx)
                        results[i, 0], results[i, 1] = nx, ny
                        results[i, 2] = float(results[i, 2]) / scale
                        results[i, 3] = float(results[i, 3]) / scale
                return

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

    def _run_visualize(self, frame: np.ndarray, results) -> np.ndarray:
        # SFA3D visualizer uses the source path to locate KITTI calib/camera images.
        if hasattr(self.visualizer, "set_source_path"):
            self.visualizer.set_source_path(self._input_path or None)
        if self._cpp_visualize_fn is not None:
            ctx = getattr(self, '_preprocess_ctx', None)
            return self._cpp_visualize_fn(frame, results, self.visualizer, ctx)
        return self.visualizer.visualize(frame, results)

    # ------------------------------------------------------------------
    # SR tiled fallback (ESPCN etc.) — sync tiled within async runner
    # ------------------------------------------------------------------

    def _is_sr_tiled(self) -> bool:
        """Detect super-resolution model requiring tiled processing."""
        task_type = (self.factory.get_task_type()
                     if hasattr(self.factory, "get_task_type") else "")
        if task_type != "super_resolution":
            return False
        # Tiled path is a luminance-only (Y-channel) pipeline for single-channel
        # SR models (e.g. ESPCN [1,H,W,1]). Full-color models (RealESRGAN
        # [1,H,W,3]) must use the standard 3-channel path — feeding them
        # grayscale yields a wrong, discolored result that differs from C++.
        shape = getattr(self, "_input_shape", None)
        if shape is not None and len(shape) >= 4:
            in_ch = shape[1] if getattr(self, "_nchw", False) else shape[-1]
            if in_ch != 1:
                return False
        probe = np.zeros((self.input_height, self.input_width, 1),
                         dtype=np.uint8)
        try:
            out = self.ie.run([probe])
            arr = np.squeeze(out[0]) if out else np.array([])
            ph = (arr.shape[1] if arr.ndim == 3
                  else arr.shape[0] if arr.ndim == 2 else 0)
            return ph > self.input_height
        except Exception:
            return False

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

    def _init_sr_cache(self) -> None:
        """Probe once to cache SR scale info."""
        if self._sr_cache is not None:
            return
        tile_w, tile_h = self.input_width, self.input_height
        probe = np.zeros((tile_h, tile_w, 1), dtype=np.uint8)
        try:
            out = self.ie.run([probe])
            arr = np.squeeze(out[0]) if out else np.array([])
            if arr.ndim == 3:
                oth, otw = arr.shape[1], arr.shape[2]
            elif arr.ndim == 2:
                oth, otw = arr.shape[0], arr.shape[1]
            else:
                oth, otw = tile_h, tile_w
            self._sr_cache = {
                "scale_x": max(1, otw // tile_w),
                "scale_y": max(1, oth // tile_h),
                "oth": oth, "otw": otw,
            }
        except Exception:
            self._sr_cache = None

    def _prep_input(self, input_tensor: np.ndarray) -> np.ndarray:
        """Coerce dtype/layout to what the engine expects, without running it.

        Mirrors ``SyncRunner._prep_input`` so both runners feed the engine
        identically.
        """
        if self._input_dtype is not None and input_tensor.dtype != self._input_dtype:
            if self._input_dtype == np.float32 and input_tensor.dtype == np.uint8:
                input_tensor = input_tensor.astype(np.float32) / 255.0
            else:
                input_tensor = input_tensor.astype(self._input_dtype)
        # HWC → CHW for NCHW models (e.g., ViT, DeiT)
        # Skip if already CHW (channel dim first); detect HWC by last dim being small channel count
        # and first two dims being spatial (both > 4)
        if getattr(self, "_nchw", False) and input_tensor.ndim == 3:
            h, w, c = input_tensor.shape
            if c in (1, 3, 4) and h > 4 and w > 4:
                input_tensor = np.transpose(input_tensor, (2, 0, 1))
        return input_tensor

    def _process_sr_frame(self, frame: np.ndarray) -> dict:
        """Tiled super-resolution for one frame (sync). Returns dict with canvas and timings."""
        sr = self._sr_cache
        tile_w, tile_h = self.input_width, self.input_height
        scale_x, scale_y = sr["scale_x"], sr["scale_y"]
        oth, otw = sr["oth"], sr["otw"]

        t0 = time.perf_counter()
        orig_h, orig_w = frame.shape[:2]
        out_w, out_h = orig_w * scale_x, orig_h * scale_y
        halo = self._resolve_sr_halo()
        padded_h, padded_w, plans = plan_tiles(orig_h, orig_w, tile_h, tile_w, halo)
        self._log_sr_tiling(orig_w, orig_h, tile_w, tile_h, halo, len(plans))

        lr_bgr = cv2.copyMakeBorder(
            frame, 0, padded_h - orig_h, 0, padded_w - orig_w,
            cv2.BORDER_REPLICATE)
        # ESPCN-only path (see _is_sr_tiled): the model is trained on MATLAB
        # rgb2ycbcr Y, so feed limited-range Y rather than full-range gray.
        lr_gray = bgr_to_y_limited(lr_bgr)
        t1 = time.perf_counter()

        # Only each tile's valid centre is stitched, so with halo >= the
        # receptive-field radius (4 px for ESPCN) no tile seams remain. Tiles go
        # through run_async so the per-call overhead is pipelined away, and each
        # is stitched as it arrives instead of holding every output of the frame.
        sr_y, tiles_done = run_and_assemble_tiles(
            self.ie, self._prep_input, lr_gray, plans, tile_h, tile_w,
            padded_h * scale_y, padded_w * scale_x, scale_y, scale_x)
        t2 = time.perf_counter()
        sr_y = sr_y[:out_h, :out_w]

        # Merge with CrCb from LR — sr_y is limited-range, so stay on the
        # limited-range convention for the chroma planes and the inverse.
        lr_ycrcb = bgr_to_ycrcb_limited(frame)
        cr_up = cv2.resize(lr_ycrcb[:, :, 1], (out_w, out_h),
                           interpolation=cv2.INTER_CUBIC)
        cb_up = cv2.resize(lr_ycrcb[:, :, 2], (out_w, out_h),
                           interpolation=cv2.INTER_CUBIC)
        sr_bgr = ycrcb_limited_to_bgr(np.stack([sr_y, cr_up, cb_up], axis=2))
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

        return {"output_frame": canvas, "sr_output": sr_bgr,
                "t_pre": t1 - t0, "t_infer": t2 - t1,
                "t_post": t3 - t2, "t_render": t4 - t3}

    def _run_stream_sr(self, source, display: bool) -> None:
        """SR fallback: synchronous tiled loop (like C++ async SR path).

        Honours ``--loop`` like ``_run_stream``: the source is reopened for
        each loop, only loop 0 is saved, and an interrupt or a closed window
        ends all loops. One summary covers every processed frame.
        """
        source_label = (f"camera:{source}" if isinstance(source, int)
                        else str(source))
        self._input_path = source_label
        if self._verbose:
            logger.info(f"SR tiled mode (sync within async runner)")

        self._init_sr_cache()
        if self._sr_cache is None:
            logger.warning("SR probe failed, falling back to normal pipeline")
            self._run_stream(source, display)
            return

        metrics = _create_sync_metrics()
        frame_count = 0
        elapsed = 0.0
        processed_loops = 0
        for loop_idx in range(self._loop):
            if self._loop > 1 and self._verbose:
                logger.info(f"\n{'='*40}\n Loop [{loop_idx + 1}/{self._loop}]\n{'='*40}")
            save_enabled = self._save and (loop_idx == 0)
            result = self._run_stream_sr_once(source, source_label, display,
                                              save_enabled)
            if result is None:
                break
            _add_sync_metrics(metrics, result["metrics"])
            frame_count += result["count"]
            elapsed += result["elapsed"]
            processed_loops += 1
            if result["quit_requested"]:
                break

        if frame_count > 0:
            if self._loop > 1 and self._verbose:
                logger.info(f"\nAverage performance over {processed_loops}"
                            f"/{self._loop} loops")
            print_sync_performance_summary(
                metrics, frame_count, elapsed,
                display or self._save)

    def _run_stream_sr_once(self, source, source_label: str, display: bool,
                            save_enabled: bool) -> Optional[dict]:
        """One pass over the SR stream. None when the source cannot be opened."""
        cap = open_camera_capture(source)
        if not cap.isOpened():
            logger.error(f"Cannot open {source_label}")
            return None

        fps = cap.get(cv2.CAP_PROP_FPS)
        run_dir = None
        writer = None

        if save_enabled or self._dump_tensors:
            src_name = (f"camera{source}" if isinstance(source, int)
                        else os.path.splitext(
                            os.path.basename(str(source)))[0] or "stream")
            run_dir = create_run_dir("stream", src_name, self._save_dir)
            write_run_info(run_dir, self._model_path, source)

        metrics = _create_sync_metrics()
        frame_count = 0
        quit_requested = False
        start = time.perf_counter()
        try:
            while True:
                t_read0 = time.perf_counter()
                ret, frame = cap.read()
                t_read1 = time.perf_counter()
                if not ret:
                    break

                # Opened on the first frame (see SyncRunner._stream_inference_once):
                # a stop before it arrives leaves no empty output video.
                if writer is None and save_enabled and run_dir:
                    dw, dh = self._display_size
                    writer = self._init_video_writer(run_dir, dw, dh,
                                                     fps if fps > 0 else 30.0)

                result = self._process_sr_frame(frame)
                self._verify_dump([SuperResolutionResult(output_image=result["sr_output"],
                                                         scale_factor=self._sr_cache["scale_x"])],
                                  frame)
                canvas = result["output_frame"]
                frame_count += 1

                metrics["sum_read"] += t_read1 - t_read0
                metrics["sum_preprocess"] += result["t_pre"]
                metrics["sum_inference"] += result["t_infer"]
                metrics["sum_postprocess"] += result["t_post"]
                metrics["sum_render"] += result["t_render"]
                progress_tick(metrics)   # [PROGRESS] for front ends (DXAPP_PROGRESS=1)

                if writer is not None:
                    t_s0 = time.perf_counter()
                    write_video_frame(writer, canvas, self._video_writer_size)
                    metrics["sum_save"] += time.perf_counter() - t_s0

                if display and _has_display():
                    t_d0 = time.perf_counter()
                    self._show_output(canvas)
                    metrics["sum_display"] += time.perf_counter() - t_d0
                    if _window_should_close("Output"):
                        quit_requested = True
                        break
        except KeyboardInterrupt:
            logger.info("\nInterrupted by user.")
            quit_requested = True
        finally:
            cap.release()
            if writer is not None:
                writer.release()
            if _has_display():
                cv2.destroyAllWindows()

        if frame_count == 0:
            logger.warning(no_frames_message(
                source_label, quit_requested, bool(save_enabled and run_dir)))
        return {"metrics": metrics, "count": frame_count,
                "elapsed": time.perf_counter() - start,
                "quit_requested": quit_requested}

    def _run_image_sr(self, image_path: str, display: bool) -> None:
        """SR tiled path for a single image (mirrors sync runner _run_image_sr_tiled)."""
        if self._verbose:
            logger.info(f"SR tiled image mode")
        self._init_sr_cache()
        if self._sr_cache is None:
            logger.warning("SR probe failed, falling back to normal pipeline")
            self._run_image(image_path, display)
            return

        _run_sr_image_loops(
            self, lambda first: self._run_image_sr_once(
                image_path, display, first), display)

    def _run_image_sr_once(self, image_path: str, display: bool,
                           first: bool) -> Optional[dict]:
        t_start = time.perf_counter()
        img = cv2.imread(image_path)
        if img is None:
            logger.error(f"Cannot read image: {image_path}")
            return
        t0 = time.perf_counter()

        result = self._process_sr_frame(img)
        self._input_path = image_path
        self._verify_dump([SuperResolutionResult(output_image=result["sr_output"],
                                                 scale_factor=self._sr_cache["scale_x"])],
                          img)
        canvas = result["output_frame"]
        sr_only = result.get("sr_output")
        # Map internal timings to image summary timestamps
        t_i0 = t0 + result["t_pre"]
        t_i1 = t_i0 + result["t_infer"]
        t3 = t_i1 + result["t_post"]
        t4 = t3 + result["t_render"]

        env_save = os.environ.get("DXAPP_SAVE_IMAGE")
        if env_save and first:
            cv2.imwrite(env_save, canvas)
            # Standalone upscaled output alongside the side-by-side (same naming as
            # the sync runner): <name>_output_only.<ext>.
            if sr_only is not None:
                _stem, _ext = os.path.splitext(env_save)
                cv2.imwrite(f"{_stem}_output_only{_ext}", sr_only)
        if self._save and first:
            run_dir = create_run_dir(
                "image", os.path.basename(image_path) if image_path else "sr_output",
                self._save_dir)
            write_run_info(run_dir, self._model_path, image_path or "unknown")
            cv2.imwrite(str(run_dir / "sr_input_output.jpg"), canvas)  # side-by-side
            if sr_only is not None:
                cv2.imwrite(str(run_dir / "sr_output_only.jpg"), sr_only)  # upscaled only

        t5 = None
        if display and _has_display():
            t_d0 = time.perf_counter()
            self._show_output(canvas)
            t5 = time.perf_counter()

        metrics_result = _sr_image_result(t_start, t0, t_i0, t_i1, t3, t4, t5)
        if self._loop <= 1:
            print_image_processing_summary(t_start, t0, t_i0, t_i1, t3, t4, t5)

        if display and _has_display():
            while not _window_should_close("Output"):
                time.sleep(0.01)
            cv2.destroyAllWindows()
        return metrics_result

    # ------------------------------------------------------------------
    # VideoWriter with mp4v → XVID fallback
    # ------------------------------------------------------------------

    def _init_video_writer(self, run_dir: Path, w: int, h: int,
                           fps: float) -> cv2.VideoWriter:
        if w <= 0 or h <= 0:
            raise RuntimeError(
                f"Cannot determine video dimensions (w={w}, h={h}).")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        save_path = str(run_dir / "output.mp4")
        writer = cv2.VideoWriter(save_path, fourcc, fps, (w, h))
        if writer.isOpened():
            self._video_writer_size = (w, h)
            return writer
        writer.release()
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        save_path = str(run_dir / "output.avi")
        writer = cv2.VideoWriter(save_path, fourcc, fps, (w, h))
        if writer.isOpened():
            self._video_writer_size = (w, h)
            return writer
        writer.release()
        raise RuntimeError("Failed to open VideoWriter for output.")

    # ------------------------------------------------------------------
    # Pipeline orchestration (stream source)
    # ------------------------------------------------------------------

    @staticmethod
    def _probe_source_geometry(input_source) -> tuple:
        """(width, height, fps) of an input source. Zeros when undeterminable.

        Uses the IInputSource accessors — the source has already opened the
        stream, so re-opening it here is both slower and fragile (a previous
        version reopened `str(input_source)`, i.e. the object repr, which always
        probed as 0x0 and silently disabled video saving).
        """
        try:
            w = int(input_source.get_width())
            h = int(input_source.get_height())
            fps = float(input_source.get_fps() or 0.0)
        except Exception as exc:
            logger.warning(f"Could not read input geometry: {exc}")
            return 0, 0, 0.0
        return w, h, fps if fps > 0 else 30.0

    def _setup_video_writer(self, input_source, save_enabled: bool,
                            run_dir: Optional[Path],
                            is_video: bool) -> None:
        """Plan the output VideoWriter for a video/stream input.

        The writer itself is opened by the render worker when it saves the
        first frame (``_save_render_output``): a live source stopped before it
        delivers one leaves no empty, unplayable output video.
        """
        self._pending_video = None
        if not (save_enabled and run_dir and is_video):
            return
        w, h, fps = self._probe_source_geometry(input_source)
        if w <= 0 or h <= 0:
            logger.warning(
                "Input frame size is unknown — output video will NOT be saved.")
            return
        self._pending_video = (run_dir, w, h, fps)

    def _open_pending_video_writer(self) -> None:
        """Open the writer planned by ``_setup_video_writer`` (render worker only)."""
        run_dir, w, h, fps = self._pending_video
        self._pending_video = None
        try:
            self._video_writer = self._init_video_writer(run_dir, w, h, fps)
        except Exception as exc:
            logger.warning(f"Failed to open output video writer: {exc}")

    def _drain_display_queue(self, queues: dict) -> None:
        """Consume display_queue without showing (headless / no-display)."""
        display_q = queues["display_queue"]
        while not self._stop_event.is_set():
            item = display_q.get(timeout=0.5)
            if item is _SENTINEL:
                break
            if item is None and self._stop_event.is_set():
                break

    def _finalize_metrics(self) -> None:
        """Compute derived metrics fields after pipeline completes."""
        first_ts = self._metrics.get("infer_first_ts")
        last_ts = self._metrics.get("infer_last_ts")
        self._metrics["infer_time_window"] = (
            (last_ts - first_ts)
            if first_ts is not None and last_ts is not None else 0.0)
        if self._metrics["infer_first_ts"] is None:
            self._metrics["infer_first_ts"] = 0.0
        if self._metrics["infer_last_ts"] is None:
            self._metrics["infer_last_ts"] = 0.0

    def _run_pipeline_once(self, input_source, display: bool,
                           save_enabled: bool,
                           run_dir: Optional[Path],
                           is_video: bool = False) -> dict:
        """Run the 5-worker pipeline once. Returns metrics dict."""
        # Reset state
        self._stop_event.clear()
        self._metrics = self._create_async_metrics()
        self._worker_error = {"name": None, "exc": None}
        self._video_writer = None
        self._video_writer_size = None  # (w, h) the writer was opened with
        self._pending_video = None
        self.frame_count = 0
        self._run_dir = run_dir

        queues = self._create_queues()
        start_time = time.perf_counter()

        threads = [
            threading.Thread(target=self._read_worker,
                             args=(input_source, queues), daemon=True),
            threading.Thread(target=self._preprocess_worker,
                             args=(queues,), daemon=True),
            threading.Thread(target=self._wait_worker,
                             args=(queues,), daemon=True),
            threading.Thread(target=self._postprocess_worker,
                             args=(queues,), daemon=True),
            threading.Thread(target=self._render_worker,
                             args=(queues, save_enabled, display),
                             daemon=True),
        ]

        finished = False
        try:
            # Inside the try: a stop request while the writer opens or the
            # workers start still releases the writer and joins what started.
            self._setup_video_writer(input_source, save_enabled, run_dir, is_video)
            start_time = time.perf_counter()
            for t in threads:
                t.start()
            if display:
                # Image mode holds each result inside the display loop until q
                # or the window is closed (as SyncRunner does); a second hold
                # here made the run need one more q.
                self._run_display_loop(queues, display)
            else:
                self._drain_display_queue(queues)
            finished = True
        except KeyboardInterrupt:
            logger.info("\nInterrupted by user.")
            self._set_stop(queues)
            finished = True
        finally:
            # Also on an interrupt that lands after the loop: the video must be finalized.
            try:
                if not finished:
                    # Any other error: stop the workers before joining them,
                    # or each join waits its full 5 s and the error surfaces late.
                    self._set_stop(queues)
                # A thread that never started cannot be joined (RuntimeError).
                self._join_workers([t for t in threads if t.ident is not None], queues)
                elapsed = time.perf_counter() - start_time
            finally:
                if self._video_writer is not None:
                    self._video_writer.release()
                    if run_dir and self._verbose:
                        logger.info(f"Saved output video to: {run_dir}/")
                if _has_display():
                    cv2.destroyAllWindows()

        self._finalize_metrics()

        return {
            "metrics": dict(self._metrics),
            "count": self.frame_count,
            "elapsed": elapsed,
            "summary_render": display or save_enabled,
            "quit_requested": self._stop_event.is_set(),
        }

    def _join_workers(self, threads: list, queues: dict) -> None:
        """Join the pipeline workers (5 s each).

        A stop request that lands while they finish stops them first, so the
        writer is never released under a worker still writing to it.
        """
        try:
            for t in threads:
                t.join(timeout=5.0)
        except KeyboardInterrupt:
            logger.info("\nInterrupted by user.")
            self._set_stop(queues)
            for t in threads:
                t.join(timeout=5.0)

    def _print_summary(self, result: dict) -> None:
        if result["count"] > 0:
            print_async_performance_summary_legacy(
                result["metrics"], result["count"],
                result["elapsed"], result["summary_render"])

    def _print_average_summary(self, results: list) -> None:
        if len(results) <= 1:
            return
        total_count = sum(r["count"] for r in results)
        if total_count <= 0:
            return
        # Aggregate metrics
        agg = self._create_async_metrics()
        for r in results:
            m = r["metrics"]
            for k in ("sum_read", "sum_preprocess", "sum_inference",
                      "sum_postprocess", "sum_render", "sum_save",
                      "sum_display"):
                agg[k] += m.get(k, 0.0)
            agg["infer_completed"] += m.get("infer_completed", 0)
        # Use max inflight from any loop
        agg["inflight_max"] = max(r["metrics"].get("inflight_max", 0)
                                  for r in results)
        total_elapsed = sum(r["elapsed"] for r in results)

        # infer_time_window: sum of all windows
        total_window = sum(r["metrics"].get("infer_time_window", 0.0)
                           for r in results)
        agg["inflight_time_sum"] = sum(r["metrics"].get("inflight_time_sum", 0.0)
                                       for r in results)
        if total_window > 0:
            agg["infer_first_ts"] = 0.0
            agg["infer_last_ts"] = total_window
        else:
            agg["infer_first_ts"] = 0.0
            agg["infer_last_ts"] = 0.0

        processed = len(results)
        if self._verbose:
            logger.info(f"\nAverage performance over {processed}"
                  f"/{self._loop} loops")
        print_async_performance_summary_legacy(
            agg, total_count, total_elapsed,
            any(r["summary_render"] for r in results))

    # ------------------------------------------------------------------
    # Stream dispatch (video / camera / rtsp)
    # ------------------------------------------------------------------

    def _run_stream(self, source: Union[str, int], display: bool) -> None:
        source_label = f"camera:{source}" if isinstance(source, int) else str(source)
        self._input_path = source_label  # same label as the sync runner
        if self._verbose:
            logger.info(f"Input: {source_label}")
            probe_cap = open_camera_capture(source)
            if probe_cap.isOpened():
                w = int(probe_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(probe_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = probe_cap.get(cv2.CAP_PROP_FPS)
                total = int(probe_cap.get(cv2.CAP_PROP_FRAME_COUNT))
                probe_cap.release()
                logger.info(f"Resolution: {w}x{h}, FPS: {fps:.1f}, "
                      f"Frames: {total if total > 0 else 'N/A'}")
            else:
                probe_cap.release()
        else:
            logger.info("Processing... Only FPS will be displayed.")

        need_run_dir = self._save or self._dump_tensors
        results = []

        for loop_idx in range(self._loop):
            if self._loop > 1 and self._verbose:
                logger.info(f"\n{'='*40}\n Loop [{loop_idx + 1}/{self._loop}]\n{'='*40}")

            save_enabled = self._save and (loop_idx == 0)
            run_dir = None
            if need_run_dir and (save_enabled or self._dump_tensors):
                src_name = f"camera{source}" if isinstance(source, int) \
                    else os.path.splitext(
                        os.path.basename(str(source)))[0] or "stream"
                run_dir = create_run_dir("stream", src_name, self._save_dir)
                write_run_info(run_dir, self._model_path, source)

            input_source = InputFactory.create(
                f"camera:{source}" if isinstance(source, int)
                else str(source))

            result = self._run_pipeline_once(
                input_source, display, save_enabled, run_dir,
                is_video=True)
            results.append(result)

            if result["count"] == 0:
                logger.warning(no_frames_message(
                    source_label, result.get("quit_requested", False),
                    bool(save_enabled and run_dir)))
            elif self._loop <= 1:
                # Single loop: print immediately
                self._print_summary(result)

            if result.get("quit_requested", False):
                break

        if self._loop > 1:
            self._print_average_summary(results)

        # Re-raise worker exception
        self._reraise_worker_error()

    # ------------------------------------------------------------------
    # Image dispatch
    # ------------------------------------------------------------------

    def _run_image(self, image_path: str, display: bool) -> None:
        self._input_path = image_path
        from ..utility.lidar_input import is_lidar_input, load_display_frame
        if self._verbose:
            logger.info(f"Input image: {image_path}")
            try:
                img_probe = load_display_frame(
                    image_path,
                    input_height=self.input_height,
                    input_width=self.input_width,
                ) if is_lidar_input(image_path) else cv2.imread(image_path)
            except Exception:
                img_probe = None
            if img_probe is not None:
                logger.info(f"Resolution (WxH): "
                      f"{img_probe.shape[1]}x{img_probe.shape[0]}")

        need_run_dir = self._save or self._dump_tensors
        results = []

        for loop_idx in range(self._loop):
            if self._loop > 1 and self._verbose:
                logger.info(f"\n{'='*40}\n Loop [{loop_idx + 1}/{self._loop}]\n{'='*40}")

            save_enabled = self._save and (loop_idx == 0)
            run_dir = None
            image_save_path = None
            if need_run_dir and (save_enabled or self._dump_tensors):
                run_dir = create_run_dir(
                    "image", os.path.basename(image_path), self._save_dir)
                write_run_info(run_dir, self._model_path, image_path)
                if save_enabled:
                    base = os.path.splitext(os.path.basename(image_path))[0]
                    image_save_path = str(run_dir / f"{base}_result.jpg")

            # Create a single-frame iterable (LiDAR .bin → BEV frame; else image)
            frame = load_display_frame(
                image_path,
                input_height=self.input_height,
                input_width=self.input_width,
            )
            input_source = iter((_ImageFrame(frame, image_save_path),))

            result = self._run_pipeline_once(
                input_source, display, save_enabled, run_dir)
            results.append(result)

            if self._loop <= 1:
                self._print_summary(result)

            if result.get("quit_requested", False):
                break

        if self._loop > 1:
            self._print_average_summary(results)

        self._reraise_worker_error()

    def _run_image_dir(self, dir_path: str, display: bool) -> None:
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
        results = []

        for loop_idx in range(self._loop):
            if self._loop > 1 and self._verbose:
                logger.info(f"\n{'='*40}\n Loop [{loop_idx + 1}/{self._loop}]\n{'='*40}")

            save_enabled = self._save and (loop_idx == 0)
            run_dir = None
            image_save_paths: Dict[str, str] = {}
            if need_run_dir and (save_enabled or self._dump_tensors):
                run_dir = create_run_dir(
                    "image-dir", os.path.basename(dir_path), self._save_dir)
                write_run_info(run_dir, self._model_path, dir_path)
                if save_enabled:
                    stem_counts = Counter(Path(p).stem.casefold() for p in image_files)
                    used_stems = set(stem_counts)
                    for img_p in image_files:
                        source = Path(img_p)
                        stem = source.stem
                        if stem_counts[stem.casefold()] > 1:
                            # Keep the source extension when input stems collide.
                            stem = source.name
                            suffix = 1
                            while stem.casefold() in used_stems:
                                stem = f"{source.name}_{suffix}"
                                suffix += 1
                            used_stems.add(stem.casefold())
                        image_save_paths[img_p] = str(run_dir / f"{stem}_result.jpg")

            # Create iterator that loads frames (LiDAR .bin → BEV frame; else image)
            from ..utility.lidar_input import load_display_frame

            def _load_images():
                for img_p in image_files:
                    try:
                        img = load_display_frame(
                            img_p,
                            input_height=self.input_height,
                            input_width=self.input_width,
                        )
                    except Exception:
                        img = None
                    if img is not None:
                        yield _ImageFrame(img, image_save_paths.get(img_p))

            result = self._run_pipeline_once(
                _load_images(), display, save_enabled, run_dir)
            results.append(result)

            if self._loop <= 1:
                self._print_summary(result)

            if result.get("quit_requested", False):
                break

        if self._loop > 1:
            self._print_average_summary(results)

        self._reraise_worker_error()

    # ------------------------------------------------------------------
    # Error re-raise
    # ------------------------------------------------------------------

    def _reraise_worker_error(self) -> None:
        if self._worker_error["exc"] is not None:
            exc = self._worker_error["exc"]
            name = self._worker_error["name"]
            if isinstance(exc, (FileNotFoundError, RuntimeError, ValueError)):
                raise exc
            raise RuntimeError(f"{name} failed: {exc}") from exc
