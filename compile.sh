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
cp python/pyproject_other.toml python/pyproject.toml
# Build the Python/Rust package before generating any HIP intermediates.
build_id="lemonade.$TARGET_GFX.g${SGL_SHA:0:8}"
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
    git submodule update --init --recursive
    patchfile=aiter/ops/flydsl/kernels/mqa_logits/pa_mqa_logits_fp4_prefill.py
    sed -i 's/from functools import lru_cache/from functools import cache/;s/@lru_cache(maxsize=32)/@cache/' "$patchfile"
    if [[ $TARGET_GFX == gfx950 ]]; then
      cp /src/python/sglang/kernels/ops/attention/dsv4/asm/gfx950/mla_v4/mla_a8w8_qh64_qseqlen1_gqaratio64_nm.co hsa/gfx950/mla_v4/
    fi
    python3 -m pip freeze | grep -Ei '^(torch|triton)==' > /tmp/constraints
    python3 -m pip install -c /tmp/constraints -r requirements.txt
    export PREBUILD_KERNELS=1 AITER_USE_SYSTEM_TRITON=1
    python3 setup.py bdist_wheel --build-number "1$TARGET_GFX" --dist-dir /wheels
  )
fi
cd /wheels
python3 /src/verify.py
sha256sum *.whl manifest.json > SHA256SUMS
