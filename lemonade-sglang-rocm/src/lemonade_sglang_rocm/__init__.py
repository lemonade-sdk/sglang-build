"""ROCm enablement and gfx115x (RDNA3.5) kernels for an unmodified SGLang.

SGLang loads this package through its ``sglang.srt.plugins`` entry point group and
calls :func:`register`; nothing in SGLang's own files changes. Built and pinned next to
the SGLang wheels by lemonade-sdk/sglang-build.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    # The build stamps the SGLang commit into the local version.
    __version__ = version("lemonade-sglang-rocm")
except PackageNotFoundError:
    __version__ = "0+unknown"


def register() -> None:
    from ._registry import register_all

    register_all()
