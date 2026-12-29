#!/usr/bin/env python3
# Copyright (C) 2018- DEEPX Ltd. All rights reserved.
"""efficientad-m-autoencoder_256x256 async_cpp_postprocess inference.

Post-processing runs in C++ through the dx_postprocess pybind11 module
(``EfficientADPostProcess``) instead of the Python postprocessor that
``efficientad-m-autoencoder_256x256_async.py`` uses.

The variant is fixed to this folder. Run it from here with no PYTHONPATH::

    python efficientad-m-autoencoder_256x256_async_cpp_postprocess.py -i <image>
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

from common.utility import convert_cpp_efficientad
from factory import EfficientadFactory
from common.runner import AsyncRunner

# Directory name is the .dxnn stem this script always builds.
_FIXED_VARIANT = "efficientad-m-autoencoder_256x256"


def on_engine_init(runner):
    """Swap the Python postprocessor for the C++ one from dx_postprocess.

    Imported here rather than at module level so ``--help`` works before
    the pybind11 module is built (``./build.sh``).
    """
    from dx_postprocess import EfficientADPostProcess

    config = runner.factory.config
    # Teacher and autoencoder are both 384-channel, so config.roles names the
    # outputs in arrival order, as EfficientADPostprocessor reads it.
    runner._cpp_postprocessor = EfficientADPostProcess(
        [str(r) for r in (config.get("roles") or [])],
        float(config.get("st_weight", 0.5)),
        float(config.get("ae_weight", 0.5)),
        float(config.get("score_percentile", 99.0)))
    runner._cpp_convert_fn = convert_cpp_efficientad
    # With a calibration file the C++ class scores as the reference implementation
    # does, for maps of the size the file records; the Model Zoo's files (64x64) run
    # uncalibrated. The padding and the colour scale need the threshold and the
    # frame, so they stay with the Python postprocessor.
    post = runner.postprocessor
    if post.calibration is not None:
        q = post.calibration
        map_width, map_height = q.get("map_size") or (0, 0)
        runner._cpp_postprocessor.set_calibration(
            q["q_st_start"], q["q_st_end"], q["q_ae_start"], q["q_ae_end"],
            map_width, map_height)
        runner._cpp_convert_fn = post.cpp_result


def main():
    run_entry(
        _script,
        factory_cls=EfficientadFactory,
        runner_cls=AsyncRunner,
        description="efficientad-m-autoencoder_256x256 async_cpp_postprocess inference",
        fixed_variant=_FIXED_VARIANT,
        on_engine_init=on_engine_init,
    )


if __name__ == "__main__":
    main()
