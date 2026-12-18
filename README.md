# Experimental SGLang ROCm wheels for Lemonade

Linux x86_64 only. [SGLang 16f6c248](https://github.com/sgl-project/sglang/tree/16f6c2486550c81cb373efd13c5e02c74035cb1f) supplies the SDK stages, ROCm pyprojects and HIP sources. The build host needs Docker Buildx, Git, Bash and sufficient temporary disk space. It needs no GPU. Docker runs only during compilation.

| Target | Build environment | AITER |
| --- | --- | --- |
| gfx1151 | AMD pip SDK 10.0.0, Torch 2.11, Python 3.12, upstream wave32 patch | Set SGLANG_USE_AITER=0 |
| gfx942 | AMD ROCm 10.0, Torch 2.11, Python 3.12 | Optional prebuild |
| gfx950 | AMD ROCm 10.0, Torch 2.11, Python 3.12 | Optional prebuild |

Run **Actions → ROCm wheels → Run workflow** or use a clean checkout and run
`bash build.sh gfx1151` or `bash build.sh gfx950 true`. Each target requires an empty dist/<gpu> directory.
The second argument enables the experimental AITER build using the upstream CDNA source pin.
Select all to fan out. Halo always prebuilds the AITER import core with CK disabled. Set repository variable SGLANG_BUILD_RUNNER to a larger Linux runner label if needed. Plan for 80+ GB free for ROCm builds and more for AITER. The default hosted runner can run out of disk. Use MAX_JOBS locally to tune compilation.

Each artifact includes SGLang with its Rust extension, sglang-kernel, optional AITER, a manifest and SHA256SUMS. The gfx1151 artifact also includes the lemonade-sglang-rocm plugin. The HIP compiler targets one GPU. Upstream packages may also contain generic sources and prebuilt resources for other devices. The manifest records the actual compiler environment. Only draft prereleases are created when explicitly requested on main.

## ROCm plugin

SGLang is built from the pinned upstream source without changes. [lemonade-sglang-rocm](lemonade-sglang-rocm/README.md) loads through SGLang's `sglang.srt.plugins` entry point and attaches ROCm fixes and gfx115x decode kernels with SGLang's hook API. Dense W4A16 checkpoints and MTP with a quantized `lm_head` do not load on ROCm without it. Its kernels raise Qwen4-35B-A3B-W4A16 decode on a Radeon 8060S from 37 to 108 tok/s for one stream and from 83 to 197 tok/s for four streams, with MTP.

compile.sh builds it for gfx1151 as `<plugin version>+g<SGLang commit>`. verify.py checks the version, the entry point and the recorded source fingerprints. make_profile.py fails when the source of any hooked SGLang function differs from those fingerprints, so a new SGLang pin cannot ship a plugin that was not checked against it. Update the fingerprints with the pin, as described in the plugin README.

## Strix Halo installation profile

Run the workflow with target gfx1151 and draft enabled. The sglang-gfx1151 artifact contains SGLang, the HIP kernel, amd-aiter, the unmodified AMD rocm meta wheel and the plugin. The builder resolves the runtime in a fresh environment, runs pip check and the plugin's fingerprint check. The SDK compiler stays on the builder. Keep the five local wheels beside lemonade-profile.json, manifest.json, requirements.lock and SHA256SUMS. Check the directory with the Lemonade branch's `python3 tools/sglang_rocm_profile.py check DIR` before local installation.

The draft contains lemonade-profile-gfx1151.json with final release URLs. Those URLs work after publication. Download the profile and run `python3 tools/sglang_rocm_profile.py pin lemonade-profile-gfx1151.json` in Lemonade to verify downloads. Pinning the resource is a separate consumer change. Hardware validation is still required. SGLANG_USE_AITER=0 disables execution, but SGLang imports aiter.ops.shuffle during startup.

## Consumer contract

The pinned revision includes [Qwen4 checkpoint routing](https://github.com/sgl-project/sglang/pull/55674). Run `python test_qwen4.py` with the installed runtime before downloading weights. It checks MoE, dense and legacy configurations offline. This does not qualify W4A16 kernels.

Choose the exact GPU and match Python, HIP, Torch and the C++ ABI before installing. GPU names in local versions and build tags do not drive pip hardware detection. Select exact wheel URLs and hashes. Use AMD's device-specific runtime dependencies separately. CDNA artifacts contain build outputs only. Do not mix wheels with the vLLM Torch stack by assumption.

Before promotion, test in a clean matching environment with the HIP dependencies from python/pyproject_other.toml, run pip check, import torch and sgl_kernel.common_ops, start python -m sglang.launch_server with a local model and verify streaming inference on each GPU. Check AITER imports and a real kernel where enabled. Upstream also installs AITER on Halo with execution disabled. Check for import requirements before declaring a minimal install. Verify licenses and notices before publishing.

Upstream references
- [Strix Halo build](https://github.com/sgl-project/sglang/blob/16f6c2486550c81cb373efd13c5e02c74035cb1f/docker/rocm-gfx1151.Dockerfile)
- [Instinct build](https://github.com/sgl-project/sglang/blob/16f6c2486550c81cb373efd13c5e02c74035cb1f/docker/rocm.Dockerfile)
- [AMD wheel index](https://stable.repo.amd.com/rocm/whl-next/)
- [AITER](https://github.com/ROCm/aiter/tree/09497204a230a265b419f27965563ed5325c9562)

When updating, review the Docker stages, pyproject versions, upstream patches, AITER commit, plugin fingerprints and workflow tag together. Build tools and transitive dependencies are not fully locked.
