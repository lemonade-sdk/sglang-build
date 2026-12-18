"""Reject wrong or empty packages before exporting artifacts."""
import hashlib
import json
import os
import platform
import zipfile
from pathlib import Path
from packaging.utils import parse_wheel_filename
import torch

gpu = os.environ["TARGET_GFX"]
files = {}
expected = {"sglang", "sglang-kernel"}
if gpu == "gfx1151":
    expected.add("rocm")
if os.environ["WITH_AITER"] == "true":
    expected.add("aiter")
for path in sorted(Path.cwd().glob("*.whl")):
    name, version, build, tags = parse_wheel_filename(path.name)
    if name == "amd-aiter":
        name = "aiter"
    if name not in expected or (name != "rocm" and gpu not in path.name):
        raise ValueError(path.name)
    expected.remove(name)
    with zipfile.ZipFile(path) as wheel:
        if wheel.testzip() is not None:
            raise ValueError("Invalid wheel CRC")
        members = wheel.namelist()
        if name == "sglang" and "sglang/__init__.py" not in members:
            raise ValueError("Missing SGLang package")
        if name == "sglang":
            # Keep the loader and model routing from the same revision as the aliases.
            for member in (
                "sglang/srt/configs/qwen4_exp.py",
                "sglang/srt/hf_transformers/common.py",
                "sglang/srt/hf_transformers/config.py",
                "sglang/srt/models/qwen3_5.py",
            ):
                if wheel.read(member) != (Path("/src/python") / member).read_bytes():
                    raise ValueError(f"Stale Qwen4 module: {member}")
        if name == "sglang-kernel":
            ext, = [p for p in members if p.startswith("sgl_kernel/common_ops") and p.endswith(".so")]
            if gpu.encode() not in wheel.read(ext):
                raise ValueError("HIP target missing from common_ops")
        if name == "rocm" and "rocm_sdk/__init__.py" not in members:
            raise ValueError("Missing ROCm SDK entry point")
        if gpu == "gfx1151" and name == "aiter" and not any(
            Path(m).parent == Path("aiter/jit") and Path(m).match("module_aiter_core*.so")
            for m in members
        ):
            raise ValueError("Missing prebuilt AITER core")
        if name == "aiter" and not any(p.endswith((".so", ".co")) for p in members):
            raise ValueError("Empty AITER binary payload")
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        files[path.name] = {"sha256": digest.hexdigest(),
                            "bytes": path.stat().st_size}
if expected:
    raise ValueError(expected)
data = dict(target=gpu, glibc=platform.libc_ver()[1], source=os.environ["SGL_SHA"], aiter=os.getenv("AITER_SHA"),
            python=platform.python_version(), torch=str(torch.__version__), hip=torch.version.hip,
            cxx11_abi=torch.compiled_with_cxx11_abi(), wheels=files, hardware_tested=False)
Path("manifest.json").write_text(json.dumps(data, indent=2) + "\n")
