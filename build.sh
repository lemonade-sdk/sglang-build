#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
target=${1:-gfx1151}
aiter=${2:-false}
case "$target" in
  gfx1151|gfx942|gfx950) file=rocm.Dockerfile; stage=rocm1000-base; arch=$target-rocm1000 ;;
  *) echo "Unsupported target: $target" >&2; exit 2 ;;
esac
[[ $aiter == true || $aiter == false ]] || exit 2
sdk_args=()
if [[ $target == gfx1151 ]]; then
  # The upstream Triton override mutates Torch METADATA in-place. Keep
  # the ABI-compatible, unmodified AMD pair for wheel-only consumers.
  sdk_args=(--build-arg ROCM_DEVICE_ARCH_LIST=gfx1151
            --build-arg ROCM1000_TRITON_OVERRIDE_VERSION=)
  aiter=true
fi
sha=16f6c2486550c81cb373efd13c5e02c74035cb1f
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
out=$PWD/dist/$target
mkdir -p "$out"
[[ -z $(ls -A "$out") ]] || { echo "Use an empty $out" >&2; exit 1; }
git init -q "$work"
git -C "$work" fetch --depth=1 https://github.com/sgl-project/sglang.git "$sha"
git -C "$work" checkout -q --detach FETCH_HEAD
test "$(git -C "$work" rev-parse HEAD)" = "$sha"
# Reuse only the upstream SDK stage. No model server image is shipped.
awk -v stage="$stage" '
  /^FROM / && seen {exit}
  {print}
  /^FROM / && $NF==stage {seen=1}
  END {if(!seen) exit 1}
' "$work/docker/$file" > "$work/Wheels.Dockerfile"
echo "FROM $stage AS builder" >> "$work/Wheels.Dockerfile"
cat >> "$work/Wheels.Dockerfile" <<'DOCKER'
ARG TARGET_GFX
ARG WITH_AITER
ARG SGL_SHA
ARG JOBS
COPY . /src
WORKDIR /src
RUN bash /src/compile.sh
# Give dependency resolution its own BuildKit log and cache boundary.
WORKDIR /wheels
RUN if [ "$TARGET_GFX" = gfx1151 ]; then python3 /src/make_profile.py; fi
RUN if [ "$TARGET_GFX" = gfx1151 ]; then \
      sha256sum *.whl manifest.json lemonade-profile.json requirements.lock > SHA256SUMS; \
    else \
      sha256sum *.whl manifest.json > SHA256SUMS; \
    fi
FROM scratch AS wheel_export
COPY --from=builder /wheels/ /
DOCKER
cp compile.sh verify.py make_profile.py "$work/"
cp -r lemonade-sglang-rocm "$work/"
printf '\n!.gitignore\n!compile.sh\n!verify.py\n!make_profile.py\n!lemonade-sglang-rocm\n' >> "$work/.dockerignore"
docker buildx build --platform linux/amd64 --target wheel_export \
  "${sdk_args[@]}" --build-arg GPU_ARCH="$arch" --build-arg TARGET_GFX="$target" \
  --build-arg SGL_SHA="$sha" --build-arg WITH_AITER="$aiter" \
  --build-arg JOBS="${MAX_JOBS:-2}" -f "$work/Wheels.Dockerfile" \
  --output "type=local,dest=$out" "$work"
(cd "$out" && sha256sum -c SHA256SUMS)
