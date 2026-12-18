"""Features for every ROCm GPU: upstream paths that cannot run on ROCm at all."""

from .._registry import Feature


def features() -> list[Feature]:
    from . import jit_link, wna16_dense

    return [
        Feature(
            "wna16_dense",
            "rocm",
            "dense compressed-tensors WNA16 layers without Marlin (CUDA-only)",
            wna16_dense.hooks(),
            required=True,
        ),
        Feature(
            "jit_hip_soname",
            "rocm",
            "link JIT kernels against libamdhip64.so.7 when the SDK wheel lacks the dev symlink",
            jit_link.hooks(),
            required=True,
        ),
    ]
