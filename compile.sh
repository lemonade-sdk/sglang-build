#!/usr/bin/env bash
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y --no-install-recommends git curl ca-certificates build-essential cmake ninja-build libnuma-dev libssl-dev pkg-config unzip
export ROCM_HOME=${ROCM_HOME:-/opt/rocm}
export ROCM_PATH=$ROCM_HOME PATH="$HOME/.cargo/bin:$ROCM_HOME/bin:$ROCM_HOME/llvm/bin:$PATH"
export AMDGPU_TARGET=$TARGET_GFX PYTORCH_ROCM_ARCH=$TARGET_GFX GPU_ARCHS=$TARGET_GFX
export MAX_JOBS=$JOBS CARGO_BUILD_JOBS=$JOBS
python3 -c 'import torch; assert torch.version.hip and not torch.cuda.is_available(), "Expected an offline HIP compiler"'
hipcc --version
curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal
python3 -m pip install --no-cache-dir 'setuptools>=75,<82' 'wheel>=0.43,<0.46' setuptools-rust setuptools-scm packaging ninja
mkdir /wheels
if [[ $TARGET_GFX == gfx1151 ]]; then
  # AMD publishes this meta package as an sdist. Build it on the CI host
  # before compiling kernels. The runtime installer still accepts wheels only.
  python3 -m pip wheel --no-deps --no-cache-dir --wheel-dir /wheels \
    --index-url https://stable.repo.amd.com/rocm/whl-next/ rocm==10.0.0
fi
cp python/pyproject_other.toml python/pyproject.toml
# Build the Python/Rust package before generating any HIP intermediates.
build_id="lemonade.$TARGET_GFX.g${SGL_SHA:0:8}"
if [[ $TARGET_GFX == gfx1151 ]]; then
  build_id+=.rocm100
fi
SETUPTOOLS_SCM_PRETEND_VERSION="1.0.0+$build_id" \
  python3 -m pip wheel --no-build-isolation --no-deps -w /wheels ./python
(
  cd python/sglang/kernels/aot
  cp pyproject_rocm.toml pyproject.toml
  if [[ $TARGET_GFX == gfx1151 ]]; then
    sh /src/docker/patches/sgl-kernel-gfx1151.sh setup_rocm.py
  fi
  sed -i -E 's/^(version = "[^"]+)"/\1+'"$build_id"'"/' pyproject.toml
  python3 setup_rocm.py bdist_wheel --dist-dir /wheels
)
if [[ $WITH_AITER == true ]]; then
  export AITER_SHA=09497204a230a265b419f27965563ed5325c9562
  git init -q /tmp/aiter
  (
    cd /tmp/aiter
    git fetch --depth=1 https://github.com/ROCm/aiter.git "$AITER_SHA"
    git checkout -q --detach FETCH_HEAD
    git remote add origin https://github.com/ROCm/aiter.git
    if [[ $TARGET_GFX == gfx1151 ]]; then
      # Keep the JIT registry intact, limit only the offline build queue.
      export ENABLE_CK=0
      python3 - <<'PYTHON'
from pathlib import Path
p = Path("setup.py")
src = p.read_text()
needle = 'all_opts_args_build, _ = core.get_args_of_build("all", exclude=exclude_ops)'
if src.count(needle) != 1:
    raise SystemExit("Review AITER prebuild queue for this revision")
p.write_text(src.replace(needle, needle + """
        all_opts_args_build = [a for a in all_opts_args_build if a["md_name"] == "module_aiter_core"]
        if len(all_opts_args_build) != 1:
            raise RuntimeError("Missing AITER core build rule")"""))
PYTHON
    else
      git submodule update --init --recursive
    fi
    patchfile=aiter/ops/flydsl/kernels/mqa_logits/pa_mqa_logits_fp4_prefill.py
    sed -i 's/from functools import lru_cache/from functools import cache/;s/@lru_cache(maxsize=32)/@cache/' "$patchfile"
    if [[ $TARGET_GFX == gfx950 ]]; then
      cp /src/python/sglang/kernels/ops/attention/dsv4/asm/gfx950/mla_v4/mla_a8w8_qh64_qseqlen1_gqaratio64_nm.co hsa/gfx950/mla_v4/
    fi
    python3 -m pip freeze | grep -Ei '^(torch|triton)==' > /tmp/constraints
    python3 -m pip install -c /tmp/constraints -r requirements.txt
    export PREBUILD_KERNELS=1 AITER_USE_SYSTEM_TRITON=1
    # Shallow checkouts lack the release tags used by setuptools-scm.
    if [[ $TARGET_GFX == gfx1151 ]]; then
      export SETUPTOOLS_SCM_PRETEND_VERSION="0.0.0+lemonade.$TARGET_GFX.g${AITER_SHA:0:8}"
    fi
    python3 setup.py --quiet bdist_wheel --build-number "1$TARGET_GFX" --dist-dir /wheels
  )
fi
if [[ $TARGET_GFX == gfx1151 ]]; then
  # The plugin's hook fingerprints hold for this SGLang commit only; its version names it.
  sed -i -E 's/^(version = "[^"+]+)"/\1+g'"${SGL_SHA:0:8}"'"/' /src/lemonade-sglang-rocm/pyproject.toml
  python3 -m pip wheel --no-build-isolation --no-deps -w /wheels /src/lemonade-sglang-rocm
fi
cd /wheels
python3 /src/verify.py
