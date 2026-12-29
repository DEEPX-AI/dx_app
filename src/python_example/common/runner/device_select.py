# Copyright (C) 2018- DEEPX Ltd. All rights reserved.
"""``--device``: run an example on chosen NPU devices only.

A host can carry more than one NPU device (``dxcli -s`` lists them as
"Device 0", "Device 1", ...). By default DX-RT spreads work over all of them.
``--device`` (or the ``DXAPP_DEVICE`` environment variable, which the option
overrides) narrows that to a list of device ids::

    --device 1        device 1
    --device 0,1      devices 0 and 1
    --device all      no restriction (the default)

Devices are named by id only, never by type: two devices of the same type can
sit in one host.

The spec is process-wide: ``parse_common_args`` records it and every engine the
runners open goes through :func:`open_engine`, so a model's companion engines
land on the same devices as its main engine.
"""

import logging
import os
import sys
from typing import List, Optional

logger = logging.getLogger(__name__)

_spec: Optional[str] = None
_resolved: Optional[List[int]] = None


def set_device_spec(spec: Optional[str]) -> None:
    """Record the ``--device`` value for this process (``None`` = not given)."""
    global _spec, _resolved
    _spec = spec
    _resolved = None


def resolve_device_spec(spec: str, device_count: int) -> List[int]:
    """Turn a spec into device ids, given how many devices there are.

    Empty or ``all`` yields ``[]``, which DX-RT reads as "every device".
    Raises ``ValueError`` on anything that is not an id in range.
    """
    id_range = f"0..{device_count - 1}" if device_count > 0 else "none found"
    ids: List[int] = []
    for raw in spec.split(","):
        token = raw.strip()
        if not token:
            continue
        if token.lower() == "all":
            return []
        if not (token.isascii() and token.isdigit()):
            raise ValueError(
                f"--device {token}: expected device ids such as 0 or 0,1, or all "
                f"(device ids: {id_range}, see dxcli -s)")
        dev_id = int(token)
        if dev_id >= device_count:
            raise ValueError(
                f"--device {token}: no such device (device ids: {id_range}, see dxcli -s)")
        if dev_id not in ids:
            ids.append(dev_id)
    return sorted(ids)


def selected_devices() -> List[int]:
    """The device ids this process is restricted to; ``[]`` = no restriction.

    Resolved once from ``--device``, else ``DXAPP_DEVICE``. A bad spec ends the
    process.
    """
    global _resolved
    if _resolved is not None:
        return _resolved
    spec = _spec if _spec else os.environ.get("DXAPP_DEVICE", "")
    if not spec.strip():
        _resolved = []
        return _resolved
    from dx_engine import DeviceStatus  # type: ignore[import-not-found]

    try:
        _resolved = resolve_device_spec(spec, DeviceStatus.get_device_count())
    except ValueError as exc:
        logger.error(str(exc))
        sys.exit(1)
    if _resolved:
        logger.info(f"NPU device selection: {', '.join(str(i) for i in _resolved)}")
    return _resolved


def open_engine(model_path: str, option=None):
    """Open an InferenceEngine on the selected devices.

    ``option`` is the caller's InferenceOption, if it set anything; with no
    option and no device selection the engine opens with DX-RT's defaults.
    """
    from dx_engine import InferenceEngine, InferenceOption  # type: ignore[import-not-found]

    devices = selected_devices()
    if devices:
        if option is None:
            option = InferenceOption()
        option.set_devices(list(devices))
    if option is None:
        return InferenceEngine(model_path)
    return InferenceEngine(model_path, option)
