#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
target=${1:-gfx1151}
aiter=${2:-false}
case "$target" in
  gfx1151) file=rocm-gfx1151.Dockerfile; stage=rocm-torch; arch=$target ;;
  gfx942|gfx950) file=rocm.Dockerfile; stage=rocm1000-base; arch=$target-rocm1000 ;;
  *) echo "Unsupported target: $target" >&2; exit 2 ;;
esac
[[ $aiter == true || $aiter == false ]] || exit 2
if [[ $target == gfx1151 && $aiter == true ]]; then
  echo 'AITER prebuild is CDNA-only' >&2; exit 2
fi
sha=168f85b3a1d85935da845cef2dd7fdd777329db1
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
FROM scratch AS wheel_export
COPY --from=builder /wheels/ /
DOCKER
cp compile.sh verify.py "$work/"
printf '\n!.gitignore\n!compile.sh\n!verify.py\n' >> "$work/.dockerignore"
docker buildx build --platform linux/amd64 --target wheel_export \
  --build-arg GPU_ARCH="$arch" --build-arg TARGET_GFX="$target" \
  --build-arg SGL_SHA="$sha" --build-arg WITH_AITER="$aiter" \
  --build-arg JOBS="${MAX_JOBS:-2}" -f "$work/Wheels.Dockerfile" \
  --output "type=local,dest=$out" "$work"
(cd "$out" && sha256sum -c SHA256SUMS)
