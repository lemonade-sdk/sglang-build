# lemonade-sglang-rocm

An [SGLang plugin](https://github.com/sgl-project/sglang) that lets an **unmodified**
SGLang build serve on ROCm consumer GPUs and makes it fast on gfx115x (RDNA 3.5:
Strix Halo, Strix Point). It ships next to the SGLang wheel built by
`lemonade-sdk/sglang-build` and is installed into the same environment.

SGLang loads the plugin through its own extension points: the `sglang.srt.plugins` entry
point and `HookRegistry`. The hooks wrap SGLang functions in memory, in the model
processes only. No SGLang, AITER, PyTorch, Triton or ROCm file is changed, at build
time or at install time.

## Layers

| Layer | Owns | Does not own |
|---|---|---|
| SGLang wheel (`sglang-build`) | Upstream source at a pinned commit, built for the GPU target | Any Lemonade-specific code |
| This plugin (`sglang-build`, same release) | ROCm enablement fixes and gfx115x kernels, attached through SGLang's hook API | SGLang source, server options, process management |
| Lemonade | Installing the locked environment (`sglang_rocm_profiles.json`), launch arguments, process lifecycle, API | Kernels or anything inside the SGLang process |

## Features

Every feature is a named set of hooks. `required` features fix upstream paths that do
not run at all on the target. The others replace an upstream path with a faster kernel
at decode and speculative-verify sizes and fall back to upstream for everything else
(prefill, unsupported shapes and dtypes, other GPUs).

| Feature | GPUs | Required | What it does |
|---|---|---|---|
| `wna16_dense` | any ROCm | yes | Dense compressed-tensors WNA16 layers. Upstream repacks them for Marlin (CUDA only) and fails to load. The plugin decodes them to BF16, or on gfx115x keeps int4 g32/g64/g128 and int8 g128 packed for WMMA GEMMs (sub-switch `dense_wmma`). |
| `jit_hip_soname` | any ROCm | yes | JIT kernels link `-l:libamdhip64.so.7` when the ROCm SDK wheel lacks the unversioned dev symlink. |
| `group_norm` | gfx115x | yes | Triton grouped Gemma RMSNorm for group sizes whose upstream JIT kernel does not run on gfx115x. |
| `qsa_hip` | gfx115x | yes | QSA top-k and indexer prep guards for HIP. |
| `moe_gemv` | gfx115x | no | int4 MoE decode as a per-(token, expert) GEMV with fused silu-mul, instead of 16-row padded GEMM tiles. |
| `shared_expert_fusion` | gfx115x | no | Shared expert as a routed slot; router top-k plus shared gate in one launch. |
| `hc_mix` | gfx115x | no | Hyper-connection mix GEMV with fused inject logits and combine (sub-switch `hc_int8` for int8 weights). |
| `bf16_gemv` | gfx115x | no | BF16 projections at decode sizes. |
| `qsa_decode` | gfx115x | no | Triton paged QSA decode scorer. |
| `gdn_tiles` | gfx115x | no | Gated DeltaNet speculative-verify tile sizes. |
| `mtp_head` | gfx115x | yes | MTP with a quantized target `lm_head` (upstream fails with `'ParallelLMHead' object has no attribute 'weight'`): the draft uses an int4 copy, narrowed by the token map. |

### Measured value

Qwen4-35B-A3B-W4A16 (int4 g32 dense layers and experts, int8 g128 `lm_head`) on a
Radeon 8060S (Strix Halo, gfx1151), MTP on (`NEXTN`, 2 steps, 3 draft tokens, 64k token
map, `--enable-linear-replayssm-spec`), 192-token answers. Decode tok/s: single-stream
median and 4-stream aggregate. Each "without" row turns off one feature. Runs vary by
about ±1 tok/s single and ±5 tok/s with 4 streams.

| Configuration | 1 stream | 4 streams | Change vs. all features |
|---|---|---|---|
| All features | 108 | 197 | |
| Required features only (MTP works, no speed-ups) | 37 | 83 | −66 % / −58 % |
| Required + `dense_wmma` | 46 | 99 | −57 % / −50 % |
| without `moe_gemv` | 64 | 124 | −41 % / −37 % |
| without `shared_expert_fusion` | 66 | 126 | −39 % / −36 % |
| without `hc_mix` | 76 | 168 | −30 % / −15 % |
| without `gdn_tiles` | 94 | 178 | −13 % / −10 % |
| without `qsa_decode` | 95 | 165 | −12 % / −16 % |
| without `hc_int8` | 100 | 195 | −7 % / ±0 |
| without `bf16_gemv` | 103 | 189 | −5 % / −4 % |

Without MTP, all features give 63 tok/s single and 145 tok/s with 4 streams.

The speed-ups target decode. Prefill runs upstream's kernels: with all features, time
to first token is 1.1 s for a 1.5k-token prompt and 5.0 s for 6k tokens.

Two earlier features were measured and removed because they changed neither decode nor
time to first token: tuned Triton MoE configs for prefill, and a hook that enabled
upstream's fused Qwen4 gate at hidden size 2048. New features are kept only with a
measured gain.

## Switches

| Variable | Effect |
|---|---|
| `LEMONADE_SGLANG_ROCM=0` | Plugin does nothing (plain upstream; dense WNA16 models then fail on ROCm). |
| `LEMONADE_SGLANG_ROCM_DISABLE=a,b` | Turns off the named features or sub-switches (`dense_wmma`, `hc_int8`). |
| `LEMONADE_SGLANG_ROCM_IGNORE_FINGERPRINTS=1` | Applies features whose targets changed (for revalidating an SGLang upgrade only). |

At startup each scheduler process logs one line naming the GPU and the features
applied, for example:

```
lemonade-sglang-rocm 0.1.0+g16f6c248 on gfx1151: applied wna16_dense, jit_hip_soname, group_norm, ...
```

## Staying in step with SGLang

The coupling to SGLang is explicit and checked:

- Every hook names its target by dotted path. `fingerprints.json` holds a digest of the
  source of each of the 28 targets, as validated.
- At startup a feature whose target is missing or whose source changed is **skipped with
  a warning**. A new SGLang therefore runs as plain upstream for that feature: slower,
  not broken. Required features are applied anyway, because without them the model (or MTP)
  does not load; the tests show whether they still fit.
- Kernels depend on SGLang only through `sglang.srt.utils.use_gfx115_kernels` and the QSA
  decode input check; the rest is PyTorch and Triton. The Gluon W4A16 GEMM needs
  Triton 3.7 or later and falls back to Triton GEMMs otherwise.

The gfx1151 build runs `python -m lemonade_sglang_rocm.fingerprints` in the resolved
runtime and fails when a target changed, so an SGLang bump cannot ship a plugin that
was not checked against it. On a bump:

1. Build, then install the new SGLang wheels and this plugin into a gfx115x machine's
   environment.
2. `python -m lemonade_sglang_rocm.fingerprints` lists the targets whose source changed.
3. For each listed target, read the upstream diff. Usually the hook still fits; if the
   signature or behaviour changed, adjust the hook, or drop the feature if upstream now
   covers it.
4. Run the tests on the gfx115x GPU (below) and the serving benchmark.
5. `python -m lemonade_sglang_rocm.fingerprints --write src/lemonade_sglang_rocm/fingerprints.json`
   records the new source. Commit it with the SGLang pin.

Features that upstream absorbs are deleted, not kept in sync.

## Tests

```
python -m unittest discover -s tests -v
```

- `test_registry.py`: platform detection, feature switches, and every hook target
  against `fingerprints.json`. No GPU needed.
- `test_gfx115_kernels.py`: each kernel against an independent reference, using
  upstream SGLang's own implementation where one exists (Triton MoE, `topk_softmax`
  plus the shared-expert append, `hc_combine`, `torch_qsa_mqa_decode`). It is skipped
  without a gfx115x GPU.

## Packaging

`compile.sh` builds the wheel (pure Python, `py3-none-any`) for gfx1151, versioned
`<plugin>+g<SGLang commit>`. It ships beside the SGLang wheels and in the gfx1151
`lemonade-profile.json`; Lemonade requires it in every sglang:rocm profile and checks
after installing that SGLang sees its entry point.

Other ROCm targets (gfx942, gfx950) need the `rocm` group too, but get the wheel only
together with a profile of their own: the draft release holds one file per name, so all
targets must then ship the same wheel bytes. On those GPUs the gfx115x features detect
the GPU and stay inactive.

## Upstream candidates

These are small, self-contained changes; once upstream has them, the feature is deleted:

- `jit_hip_soname`: upstream's `_cudart_link_flag` already solves the same problem for
  CUDA; the HIP equivalent is a few lines.
- `mtp_head`: MTP with a quantized target `lm_head`.
- `wna16_dense`: a non-Marlin dense WNA16 path on ROCm.

## Known packaging note

AITER's JIT `module_custom_all_reduce` fails to build (`ck_tile/core.hpp` missing from
the wheel). It is only used with tensor parallelism > 1 and fails the same way without
this plugin.
