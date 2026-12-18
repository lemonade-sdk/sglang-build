"""Registers the plugin's hooks with SGLang's ``HookRegistry``.

Every hook names an SGLang function by dotted path. ``fingerprints.json`` records a
digest of each target's source as it was when the hook was validated. A feature whose
targets changed upstream is skipped with a warning, so an SGLang upgrade can make the
plugin slower but never runs a hook against code it was not written for. Features
marked ``required`` replace an upstream path that cannot run on ROCm at all; they are
applied anyway and only warn.
"""

from __future__ import annotations

import hashlib
import importlib.resources
import inspect
import json
import logging
import pkgutil
import sys
from dataclasses import dataclass, field
from typing import Callable, Optional

from . import _platform

logger = logging.getLogger("lemonade_sglang_rocm")


@dataclass(frozen=True)
class Hook:
    target: str
    fn: Callable
    kind: str = "around"  # around, after, before, replace


@dataclass(frozen=True)
class Feature:
    name: str
    group: str  # "rocm": every ROCm GPU; "gfx115": RDNA3.5 (Strix Halo, Strix Point)
    summary: str
    hooks: tuple[Hook, ...] = field(default_factory=tuple)
    required: bool = False


def source_digest(target: str) -> Optional[str]:
    try:
        obj = inspect.unwrap(pkgutil.resolve_name(target))
        return hashlib.sha256(inspect.getsource(obj).encode()).hexdigest()[:16]
    except Exception:  # noqa: BLE001 - a missing or unreadable target is a mismatch
        return None


def load_fingerprints() -> dict[str, str]:
    text = importlib.resources.files(__package__).joinpath("fingerprints.json").read_text()
    return json.loads(text)["targets"]


def _in_model_process() -> bool:
    """Only scheduler processes run the model. The HTTP server and detokenizer also
    call ``load_plugins()``; importing model code there costs memory for nothing."""
    frame = sys._getframe(1)
    while frame is not None:
        if frame.f_code.co_name == "run_scheduler_process":
            return True
        frame = frame.f_back
    return False


def all_features() -> list[Feature]:
    from .gfx115 import features as gfx115_features
    from .rocm import features as rocm_features

    return rocm_features() + gfx115_features()


def register_all() -> None:
    if not _platform.plugin_enabled() or not _platform.has_rocm_gpu():
        return
    if not _in_model_process():
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    fingerprints = load_fingerprints()
    ignore = _platform.ignore_fingerprints()
    applied, skipped = [], []
    for feature in all_features():
        if feature.group == "gfx115" and not _platform.has_gfx115():
            continue
        if not _platform.feature_enabled(feature.name):
            skipped.append(f"{feature.name} (disabled)")
            continue
        changed = [
            h.target for h in feature.hooks if source_digest(h.target) != fingerprints.get(h.target)
        ]
        if changed and not (feature.required or ignore):
            logger.warning(
                "lemonade-sglang-rocm: skipping %s, SGLang changed %s since it was validated",
                feature.name,
                ", ".join(changed),
            )
            skipped.append(f"{feature.name} (sglang changed)")
            continue
        if changed:
            logger.warning(
                "lemonade-sglang-rocm: applying %s although SGLang changed %s",
                feature.name,
                ", ".join(changed),
            )
        for hook in feature.hooks:
            HookRegistry.register(hook.target, hook.fn, HookType[hook.kind.upper()])
        applied.append(feature.name)
    from . import __version__

    summary = "lemonade-sglang-rocm {} on {}: applied {}{}".format(
        __version__,
        ",".join(_platform.gpu_targets()),
        ", ".join(applied) or "nothing",
        f"; skipped {', '.join(skipped)}" if skipped else "",
    )
    if logger.isEnabledFor(logging.INFO) and logging.getLogger().handlers:
        logger.info(summary)
    else:
        # SGLang configures logging after load_plugins(); an INFO record would be lost.
        print(summary, file=sys.stderr, flush=True)
