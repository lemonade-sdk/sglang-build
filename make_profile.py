"""Resolve a wheel-only Halo runtime in CI. Convert local paths only at release time."""
import concurrent.futures
import hashlib
import importlib.metadata as md
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit
from urllib.request import Request, urlopen

AMD = "https://stable.repo.amd.com/rocm/whl-next/"
# The aggregate pip index links to separate AMD artifact trees.
AMD_WHEEL_ROOTS = (
    AMD,
    "https://stable.repo.amd.com/rocm/pytorch/whl-next/",
    "https://stable.repo.amd.com/rocm/core/whl-next/",
)
STACK = ("torch", "torchvision", "torchaudio", "triton", "rocm-sdk-core",
         "rocm-sdk-libraries", "rocm-sdk-device-gfx1151",
         "amd-torch-device-gfx1151", "amd-torchvision-device-gfx1151")
LOCAL = {"sglang", "sglang-kernel", "amd-aiter", "rocm", "lemonade-sglang-rocm"}


def remote_size(url):
    try:
        with urlopen(Request(url, method="HEAD"), timeout=60) as response:
            if response.headers.get("Content-Length"):
                return int(response.headers["Content-Length"])
    except OSError:
        pass
    with urlopen(url, timeout=120) as response:
        return sum(len(chunk) for chunk in iter(lambda: response.read(1 << 20), b""))


def package(item, manifest):
    name = re.sub(r"[-_.]+", "-", item["metadata"]["name"]).lower()
    info = item["download_info"]
    url = info["url"].split("#", 1)[0]
    parts = urlsplit(url)
    digest = info["archive_info"]["hashes"]["sha256"]
    if not re.fullmatch("[0-9a-f]{64}", digest) or not url.endswith(".whl"):
        raise ValueError(url)
    if name in LOCAL:
        url = Path(unquote(parts.path)).name
        record = manifest["wheels"][url]
        if parts.scheme != "file" or digest != record["sha256"]:
            raise ValueError(url)
        size = record["bytes"]
    else:
        if parts.scheme != "https" or parts.username or parts.hostname not in (
            "files.pythonhosted.org", "stable.repo.amd.com"
        ):
            raise ValueError(url)
        if name in STACK and not url.startswith(AMD_WHEEL_ROOTS):
            raise ValueError(f"Unexpected ROCm source: {url}")
        if name.startswith(("cuda-", "nvidia-", "cupy-cuda", "pytorch-triton-rocm")):
            raise ValueError(name)
        if name == "rocm-sdk-devel" or ("-device-" in name and
                name.startswith(("amd-torch", "rocm-sdk")) and not name.endswith("-gfx1151")):
            raise ValueError(name)
        size = remote_size(url)
    if size <= 0:
        raise ValueError(url)
    return dict(name=name, version=item["metadata"]["version"], url=url, sha256=digest, size=size)


def profile(manifest, report):
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        packages = sorted(pool.map(lambda i: package(i, manifest), report["install"]),
                          key=lambda p: p["name"])
    versions = {p["name"]: p["version"] for p in packages}
    if len(versions) != len(packages) or not LOCAL.union(STACK) <= versions.keys():
        raise ValueError("Incomplete or duplicate runtime packages")
    if versions["torch"] != manifest["torch"] or versions["torch"] != "2.11.0+rocm10.0.0":
        raise ValueError("The runtime must match the ROCm 10.0 builder")
    expect = {k: versions[k] for k in ("torch", "sglang", "sglang-kernel")}
    expect.update(hip=manifest["hip"], cxx11_abi=manifest["cxx11_abi"], aiter=True)
    identity = hashlib.sha256(json.dumps(packages, sort_keys=True).encode()).hexdigest()[:16]
    return dict(schema_version=1, id="sglang-gfx1151-" + identity,
                target="gfx1151", python=manifest["python"], min_glibc=manifest["glibc"],
                sglang_source="https://github.com/sgl-project/sglang/tree/" + manifest["source"],
                hardware_tested=False, expect=expect, packages=packages)


def publish(directory, tag):
    if not re.fullmatch(r"[A-Za-z0-9._-]+", tag):
        raise ValueError(tag)
    data = json.loads((directory / "lemonade-profile.json").read_text())
    for item in data["packages"]:
        name = item["url"]
        if item["name"] in LOCAL:
            if Path(name).name != name or not (directory / name).is_file():
                raise ValueError(name)
            item["url"] = ("https://github.com/lemonade-sdk/sglang-build/releases/download/"
                           + tag + "/" + quote(name))
    Path("assets/lemonade-profile-gfx1151.json").write_text(json.dumps(data, indent=2) + "\n")


def resolve():
    manifest = json.loads(Path("manifest.json").read_text())
    if manifest["target"] != "gfx1151" or sys.version_info[:2] != (3, 12):
        raise ValueError("Expected a CPython 3.12 Halo builder")
    stack = [f"{name}=={md.version(name)}" for name in STACK]
    # Avoid the optional git-based monokernels extra and CUDA packages.
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "report.json"
        subprocess.run([sys.executable, "-m", "venv", tmp], check=True)
        pip = [tmp + "/bin/python", "-m", "pip"]
        subprocess.run([*pip, "install", "--report", str(report), "--only-binary=:all:",
                        "--no-cache-dir", "--ignore-installed", "--extra-index-url", AMD,
                        *stack, *manifest["wheels"], "sglang[runtime_common]",
                        "compressed-tensors==0.16.0", "pyyaml", "accelerate", "soundfile",
                        "fastokens>=0.3.5"], check=True)
        subprocess.run([*pip, "check"], check=True)
        # The plugin skips hooks whose SGLang source changed, so a stale fingerprint would
        # silently drop decode speed. Like Lemonade, use the environment's own ROCm SDK.
        env = {k: v for k, v in os.environ.items() if k not in ("ROCM_PATH", "ROCM_HOME")}
        subprocess.run([tmp + "/bin/python", "-m", "lemonade_sglang_rocm.fingerprints"],
                       check=True, env=env, cwd=tmp)
        data = profile(manifest, json.loads(report.read_text()))
    Path("lemonade-profile.json").write_text(json.dumps(data, indent=2) + "\n")
    Path("requirements.lock").write_text("".join(
        f"{p['url']} --hash=sha256:{p['sha256']}\n" for p in data["packages"]))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        resolve()
    else:
        publish(Path(sys.argv[1]), sys.argv[2])
