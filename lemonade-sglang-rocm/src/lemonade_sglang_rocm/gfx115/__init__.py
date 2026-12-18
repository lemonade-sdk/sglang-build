"""Features for gfx115x (RDNA3.5: Strix Halo, Strix Point).

``required`` features make upstream run on gfx115x (``mtp_head``: MTP with a quantized
``lm_head``); the others are kernels that replace upstream's path at decode and
speculative-verify sizes.
"""

from .._registry import Feature


def features() -> list[Feature]:
    from . import dense, gdn, hc, moe, mtp_head, norm, qsa, router

    return [
        Feature(
            "group_norm",
            "gfx115",
            "grouped RMSNorm and HC combine shapes upstream's JIT kernels miss",
            norm.hooks(),
            required=True,
        ),
        Feature(
            "qsa_hip",
            "gfx115",
            "QSA top-k and indexer prep on gfx115x",
            qsa.hip_hooks(),
            required=True,
        ),
        Feature("moe_gemv", "gfx115", "int4 MoE decode GEMV with fused silu-mul", moe.hooks()),
        Feature(
            "shared_expert_fusion",
            "gfx115",
            "shared expert as a routed slot, one-launch router top-k",
            router.hooks(),
        ),
        Feature(
            "hc_mix", "gfx115", "hyper-connection mix GEMV with fused inject logits", hc.hooks()
        ),
        Feature("bf16_gemv", "gfx115", "BF16 projections at decode sizes", dense.hooks()),
        Feature("qsa_decode", "gfx115", "Triton paged QSA decode scorer", qsa.decode_hooks()),
        Feature("gdn_tiles", "gfx115", "GDN speculative-verify tiles", gdn.hooks()),
        Feature(
            "mtp_head",
            "gfx115",
            "MTP drafting from a quantized lm_head (int4 copy, token map)",
            mtp_head.hooks(),
            required=True,
        ),
    ]
