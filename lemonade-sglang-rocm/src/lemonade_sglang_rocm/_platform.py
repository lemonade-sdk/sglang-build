"""Which AMD GPUs are present and which plugin features the environment allows.

Detection reads the KFD topology in sysfs so that no process initializes HIP just to
load the plugin. The hooks still check the actual device at call time.
"""

from __future__ import annotations

import functools
import os
from pathlib import Path

_KFD_NODES = Path("/sys/class/kfd/kfd/topology/nodes")

ENV_ENABLE = "LEMONADE_SGLANG_ROCM"
ENV_DISABLE = "LEMONADE_SGLANG_ROCM_DISABLE"
ENV_IGNORE_FINGERPRINTS = "LEMONADE_SGLANG_ROCM_IGNORE_FINGERPRINTS"


def _target_name(version: int) -> str:
    # gfx_target_version packs major, minor and stepping as decimal pairs; the ISA
    # name spells minor and stepping as hex digits (90010 -> gfx90a).
    major, minor, step = version // 10000, (version // 100) % 100, version % 100
    return f"gfx{major}{minor:x}{step:x}"


@functools.lru_cache(maxsize=1)
def gpu_targets() -> tuple[str, ...]:
    """ISA names of the GPU agents KFD reports, e.g. ("gfx1151",)."""
    targets = []
    try:
        nodes = sorted(_KFD_NODES.iterdir())
    except OSError:
        nodes = []
    for node in nodes:
        try:
            for line in (node / "properties").read_text().splitlines():
                key, _, value = line.partition(" ")
                if key == "gfx_target_version" and int(value) > 0:
                    targets.append(_target_name(int(value)))
        except (OSError, ValueError):
            continue
    if not targets:
        # No sysfs (containers without /sys/class/kfd): Lemonade passes the target.
        targets = [t for t in os.environ.get("GPU_ARCHS", "").replace(",", ";").split(";") if t]
    return tuple(dict.fromkeys(targets))


def has_rocm_gpu() -> bool:
    return any(t.startswith("gfx") for t in gpu_targets())


def has_gfx115() -> bool:
    return any(t.startswith("gfx115") for t in gpu_targets())


def plugin_enabled() -> bool:
    return os.environ.get(ENV_ENABLE, "1").strip().lower() not in ("0", "false", "off", "no")


@functools.lru_cache(maxsize=1)
def disabled_features() -> frozenset[str]:
    raw = os.environ.get(ENV_DISABLE, "")
    return frozenset(name.strip() for name in raw.split(",") if name.strip())


def feature_enabled(name: str) -> bool:
    return name not in disabled_features()


def ignore_fingerprints() -> bool:
    return os.environ.get(ENV_IGNORE_FINGERPRINTS, "0").strip().lower() in (
        "1",
        "true",
        "on",
        "yes",
    )
