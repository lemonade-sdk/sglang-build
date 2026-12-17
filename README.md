# Experimental SGLang ROCm wheels for Lemonade

Linux x86_64 only. [SGLang 16f6c248](https://github.com/sgl-project/sglang/tree/16f6c2486550c81cb373efd13c5e02c74035cb1f) supplies the SDK stages, ROCm pyprojects and HIP sources. The build host needs Docker Buildx, Git, Bash and sufficient temporary disk space. It needs no GPU. Docker runs only during compilation.

| Target | Build environment | AITER |
| --- | --- | --- |
| gfx1151 | Upstream Strix Halo image, ROCm 7.2.4, Torch 2.9.1, upstream wave32 patch | Set SGLANG_USE_AITER=0 |
| gfx942 | AMD ROCm 10.0, Torch 2.11, Python 3.12 | Optional prebuild |
| gfx950 | AMD ROCm 10.0, Torch 2.11, Python 3.12 | Optional prebuild |

Run **Actions → ROCm wheels → Run workflow** or use a clean checkout and run
`bash build.sh gfx1151` or `bash build.sh gfx950 true`. Each target requires an empty dist/<gpu> directory.
The second argument enables the experimental AITER build using the upstream CDNA source pin.
Select all to fan out. The workflow skips AITER on Halo. Set repository variable SGLANG_BUILD_RUNNER to a larger Linux runner label if needed. Plan for 80+ GB free for ROCm builds and more for AITER. The default hosted runner can run out of disk. Use MAX_JOBS locally to tune compilation.

Each artifact includes SGLang with its Rust extension, sglang-kernel, optional AITER, a manifest and SHA256SUMS. The HIP compiler targets one GPU. Upstream packages may also contain generic sources and prebuilt resources for other devices. The manifest records the actual compiler environment. Only draft prereleases are created when explicitly requested on main.

## Consumer contract

The pinned revision includes [Qwen4 checkpoint routing](https://github.com/sgl-project/sglang/pull/55674). Run `python test_qwen4.py` with the installed runtime before downloading weights. It checks MoE, dense and legacy configurations offline. This does not qualify W4A16 kernels.

Choose the exact GPU and match Python, HIP, Torch and the C++ ABI before installing. GPU names in local versions and build tags do not drive pip hardware detection. Select exact wheel URLs and hashes. Use AMD's device-specific runtime dependencies separately. The output is not a full dependency lock or a portable server. Do not mix wheels with the vLLM Torch stack by assumption.

Before promotion, test in a clean matching environment with the HIP dependencies from python/pyproject_other.toml, run pip check, import torch and sgl_kernel.common_ops, start python -m sglang.launch_server with a local model and verify streaming inference on each GPU. Check AITER imports and a real kernel where enabled. Upstream also installs AITER on Halo with execution disabled. Check for import requirements before declaring a minimal install. Verify licenses and notices before publishing.

Upstream references
- [Strix Halo build](https://github.com/sgl-project/sglang/blob/16f6c2486550c81cb373efd13c5e02c74035cb1f/docker/rocm-gfx1151.Dockerfile)
- [Instinct build](https://github.com/sgl-project/sglang/blob/16f6c2486550c81cb373efd13c5e02c74035cb1f/docker/rocm.Dockerfile)
- [AMD wheel index](https://stable.repo.amd.com/rocm/whl-next/)
- [AITER](https://github.com/ROCm/aiter/tree/09497204a230a265b419f27965563ed5325c9562)

When updating, review the Docker stages, pyproject versions, upstream patches, AITER commit and workflow tag together. Build tools and transitive dependencies are not fully locked.
