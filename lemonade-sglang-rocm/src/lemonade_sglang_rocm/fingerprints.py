"""Compare the SGLang source of every hook target with the source it was validated against.

``python -m lemonade_sglang_rocm.fingerprints`` lists the targets that changed or cannot
be imported and exits non-zero if there are any. ``--write FILE`` records the current
source after the plugin's tests pass on the target GPU. Needs no GPU.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import os
import sys
from pathlib import Path


def _use_env_rocm_sdk() -> None:
    # AITER, which SGLang imports, reads the ROCm version under ROCM_PATH at import
    # time; Lemonade points it at the environment's own SDK the same way.
    if os.environ.get("ROCM_PATH"):
        return
    spec = importlib.util.find_spec("_rocm_sdk_core")
    if spec and spec.submodule_search_locations:
        root = list(spec.submodule_search_locations)[0]
        os.environ["ROCM_PATH"] = root
        os.environ.setdefault("ROCM_HOME", root)


def current() -> dict[str, str | None]:
    from ._registry import all_features, source_digest

    return {hook.target: source_digest(hook.target) for f in all_features() for hook in f.hooks}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", type=Path, metavar="FILE")
    args = parser.parse_args(argv)
    _use_env_rocm_sdk()
    sglang = importlib.metadata.version("sglang")
    digests = current()
    missing = sorted(t for t, d in digests.items() if d is None)
    if missing:
        print("not importable:\n  " + "\n  ".join(missing))
        return 1
    if args.write:
        data = {"sglang": sglang, "targets": dict(sorted(digests.items()))}
        args.write.write_text(json.dumps(data, indent=2) + "\n")
        print(f"{len(digests)} targets recorded for sglang {sglang}")
        return 0
    from ._registry import load_fingerprints

    recorded = load_fingerprints()
    changed = sorted(t for t, d in digests.items() if recorded.get(t) != d)
    if changed:
        print(f"changed since validation (sglang {sglang}):\n  " + "\n  ".join(changed))
        return 1
    print(f"all {len(digests)} targets match sglang {sglang}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
