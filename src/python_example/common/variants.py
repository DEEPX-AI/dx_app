# Copyright (C) 2018- DEEPX Ltd. All rights reserved.
"""Variant resolution -- the one place that reads ``config/model_registry.json``.

A *variant* is identified by its ``.dxnn`` stem (e.g. ``yolov5-s_640x640``), which the
dx-modelzoo alignment made the registry's primary key. Resolution is therefore a plain
lookup. Existing callers can also use the old registry and example-directory names.
An unknown key fails with nearby canonical variants as a hint.
"""
from __future__ import annotations

import difflib
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterator

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_REGISTRY = _PROJECT_ROOT / "config" / "model_registry.json"
_MODELS_DIR = _PROJECT_ROOT / "assets" / "models"


class VariantNotFound(KeyError):
    """Raised when a key matches no variant."""

    def __str__(self) -> str:                      # KeyError quotes its arg otherwise
        return self.args[0] if self.args else ""


@dataclass(frozen=True)
class Variant:
    """One compiled model: its identity, geometry, processors and defaults."""

    variant: str
    dxnn_file: str
    task: str
    family: str
    postprocessor: str
    input_width: int
    input_height: int
    config: dict
    image_only: bool

    @property
    def model_path(self) -> Path:
        """Absolute path to the ``.dxnn`` under ``assets/models/``."""
        return _MODELS_DIR / self.dxnn_file


def _to_variant(e: dict[str, Any]) -> Variant:
    return Variant(
        variant=e["variant"],
        dxnn_file=e["dxnn_file"],
        task=e["task"],
        family=e["family"],
        postprocessor=e["postprocessor"],
        input_width=e["input_width"],
        input_height=e["input_height"],
        config=dict(e.get("config") or {}),
        image_only=e["image_only"],
    )


@lru_cache(maxsize=1)
def _index() -> dict[str, Variant]:
    """Canonical variants in registry order."""
    entries = json.loads(_REGISTRY.read_text(encoding="utf-8"))
    return {e["variant"]: _to_variant(e) for e in entries}


def resolve_variant(key: str) -> Variant:
    """Look up a variant (the ``.dxnn`` stem)."""
    model = _index().get(key)
    if model is not None:
        return model
    close = difflib.get_close_matches(key, list(_index()), n=3, cutoff=0.5)
    hint = f" Did you mean: {', '.join(close)}?" if close else ""
    raise VariantNotFound(
        f"unknown variant {key!r}: expected a .dxnn stem such as "
        f"'yolov5-s_640x640'.{hint} {len(_index())} variants are "
        f"registered in config/model_registry.json."
    )


def variant_from_model_path(path: str) -> str | None:
    """The variant key a ``.dxnn`` path denotes, or None when it is not a known one.

    A variant key IS the ``.dxnn`` stem, so a caller that only passes ``--model`` has
    already named the variant. Honouring that keeps every pre-existing ``-m``-based
    caller -- run_examples.sh, bench_models.sh, the .vscode launch configs -- correct
    under the family layout without changing any of them, and makes the python entry
    behave like the C++ one, which derives the variant the same way.

    A path outside assets/models, or a locally compiled .dxnn, simply returns None and
    the family default applies.
    """
    if not path:
        return None
    stem = Path(path).name
    if stem.endswith(".dxnn"):
        stem = stem[: -len(".dxnn")]
    v = _index().get(stem)
    return v.variant if v is not None else None


def list_variants(
    *, task: str | None = None, family: str | None = None
) -> Iterator[Variant]:
    """Yield each distinct variant, optionally filtered by task and/or family."""
    for v in _index().values():
        if task is not None and v.task != task:
            continue
        if family is not None and v.family != family:
            continue
        yield v
