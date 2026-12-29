#!/usr/bin/env python3
# Copyright (C) 2018- DEEPX Ltd. All rights reserved.
"""fastsam-s_1024x1024 async_cpp_postprocess inference.

Post-processing runs in C++ through the dx_postprocess pybind11 module
(``YOLOv8SegPostProcess``) instead of the Python postprocessor that
``fastsam-s_1024x1024_async.py`` uses.

The variant is fixed to this folder. Run it from here with no PYTHONPATH::

    python fastsam-s_1024x1024_async_cpp_postprocess.py -i <image>
"""
import sys
from pathlib import Path

_script = Path(__file__).resolve()
# Vendored ./common (extract layout) wins; otherwise walk up to src/python_example.
_script_dir = _script.parent
for _cursor in (_script_dir, *_script_dir.parents):
    if (_cursor / "common" / "runner" / "entry.py").is_file():
        if str(_cursor) not in sys.path:
            sys.path.insert(0, str(_cursor))
        break

from common.runner.entry import install_import_paths, run_entry

install_import_paths(_script)

from common.runner.binding_config import convert_original_instance_masks
from factory import FastsamFactory
from common.runner import AsyncRunner

# Directory name is the .dxnn stem this script always builds.
_FIXED_VARIANT = "fastsam-s_1024x1024"


def on_engine_init(runner):
    """Swap the Python postprocessor for the C++ one from dx_postprocess.

    Imported here rather than at module level so ``--help`` works before
    the pybind11 module is built (``./build.sh``).
    """
    from dx_engine import InferenceOption
    from dx_postprocess import YOLOv8SegPostProcess

    input_w = runner.input_width
    input_h = runner.input_height
    use_ort = InferenceOption().get_use_ort()
    reference = runner.postprocessor
    score_thr = reference.score_threshold
    nms_thr = reference.nms_threshold
    post = YOLOv8SegPostProcess(input_w, input_h, score_thr, nms_thr, use_ort, 1)
    post.set_fastsam_mask_refinement(reference.fastsam_mask_refinement)
    runner._cpp_postprocessor = post
    runner._cpp_original_masks = True
    runner._cpp_convert_fn = convert_original_instance_masks
    runner._cpp_visualize_fn = None


def main():
    run_entry(
        _script,
        factory_cls=FastsamFactory,
        runner_cls=AsyncRunner,
        description="fastsam-s_1024x1024 async_cpp_postprocess inference",
        fixed_variant=_FIXED_VARIANT,
        on_engine_init=on_engine_init,
    )


if __name__ == "__main__":
    main()
