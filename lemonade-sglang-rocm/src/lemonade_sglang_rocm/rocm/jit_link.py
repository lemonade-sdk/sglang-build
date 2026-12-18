"""Link SGLang's JIT kernels against the HIP runtime of the ROCm SDK wheels.

The ``rocm-sdk-core`` wheel ships ``libamdhip64.so.7`` without the unversioned
``libamdhip64.so``, so ``-lamdhip64`` finds nothing. Upstream handles the same gap for
the CUDA wheels in ``_cudart_link_flag``.
"""

from __future__ import annotations

from pathlib import Path

_TARGET = "sglang.kernels.jit.utils.compile.toolchain.base_link_flags"


def base_link_flags(result, *args, **kwargs):
    if "-lamdhip64" not in result:
        return result
    from sglang.kernels.jit.utils.compile.toolchain import rocm_home

    lib = Path(rocm_home()) / "lib"
    if (lib / "libamdhip64.so").is_file() or not (lib / "libamdhip64.so.7").is_file():
        return result
    return ["-l:libamdhip64.so.7" if flag == "-lamdhip64" else flag for flag in result]


def hooks():
    from .._registry import Hook

    return (Hook(_TARGET, base_link_flags, "after"),)
