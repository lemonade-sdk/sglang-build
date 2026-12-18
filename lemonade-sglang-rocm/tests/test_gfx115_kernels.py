"""Each gfx115x kernel against an independent reference, upstream SGLang's own where one
exists. Runs on a gfx115x GPU; skipped elsewhere."""

import unittest

import torch


def _on_gfx115() -> bool:
    try:
        from sglang.srt.utils import use_gfx115_kernels

        return torch.cuda.is_available() and use_gfx115_kernels()
    except Exception:  # noqa: BLE001
        return False


def _rel_err(got: torch.Tensor, ref: torch.Tensor) -> float:
    got, ref = got.float(), ref.float()
    return ((got - ref).norm() / ref.norm().clamp_min(1e-12)).item()


def _ct_pack(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """compressed-tensors packing: code ``j`` of each int32 word at bit ``bits * j``."""
    per = 32 // bits
    n, k = codes.shape
    c = codes.to(torch.int64).reshape(n, k // per, per)
    word = torch.zeros(n, k // per, dtype=torch.int64, device=codes.device)
    for j in range(per):
        word |= c[:, :, j] << (bits * j)
    return (word - ((word >> 31) << 32)).to(torch.int32)


@unittest.skipUnless(_on_gfx115(), "needs a gfx115x GPU")
class Gfx115Kernels(unittest.TestCase):
    dev = "cuda"

    @classmethod
    def setUpClass(cls):
        from sglang.srt.plugins.hook_registry import HookRegistry, HookType
        from sglang.srt.runtime_context import get_context

        from lemonade_sglang_rocm.rocm import jit_link

        # The upstream references need what a server process has: the plugin's JIT
        # link fix and a published config.
        for hook in jit_link.hooks():
            HookRegistry.register(hook.target, hook.fn, HookType[hook.kind.upper()])
        HookRegistry.apply_hooks()
        cls._config = get_context().override_server_args()
        cls._config.install()

    @classmethod
    def tearDownClass(cls):
        cls._config.restore()

    def setUp(self):
        torch.manual_seed(0)

    def test_moe_gemv_matches_upstream_triton_moe(self):
        from types import SimpleNamespace

        from sglang.srt.layers.moe.moe_runner.triton_utils import fused_moe as fm
        from sglang.srt.runtime_context import get_parallel

        from lemonade_sglang_rocm.gfx115 import moe

        E, H, I, G, TOPK = 257, 2048, 512, 32, 9
        w1 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, device=self.dev)
        s1 = (torch.rand(E, 2 * I, H // G, device=self.dev) * 0.02).to(torch.bfloat16)
        w2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device=self.dev)
        s2 = (torch.rand(E, H, I // G, device=self.dev) * 0.02).to(torch.bfloat16)
        kw = dict(
            use_int4_w4a16=True, w1_scale=s1, w2_scale=s2, block_shape=[0, G], filter_expert=False
        )
        tp_group = SimpleNamespace(rank_in_group=0, world_size=1)
        for m in (1, 3, 4, 12):
            x = torch.randn(m, H, dtype=torch.bfloat16, device=self.dev)
            routed = torch.stack(
                [torch.randperm(256, device=self.dev)[: TOPK - 1] for _ in range(m)]
            )
            shared = torch.full((m, 1), 256, device=self.dev)
            ids = torch.cat([routed, shared], 1).to(torch.int32).contiguous()
            weights = torch.rand(m, TOPK, device=self.dev).contiguous()
            inplace = x.clone()
            with get_parallel().override(tp_group=tp_group):
                ref = fm.fused_experts_impl(x.clone(), w1, w2, weights, ids, **kw)
                got = moe._fast_path(fm.fused_experts_impl, (x.clone(), w1, w2, weights, ids), kw)
                moe._fast_path(
                    fm.fused_experts_impl, (inplace, w1, w2, weights, ids), dict(kw, inplace=True)
                )
            self.assertIsNotNone(got, f"M={m}: fast path declined")
            self.assertLess(_rel_err(got, ref), 1e-2, f"M={m}")
            self.assertTrue(torch.equal(inplace, got), f"M={m}: inplace differs")

    def _dense(self, bits, group, n, k):
        codes = torch.randint(0, 1 << bits, (n, k), device=self.dev)
        scales = (torch.rand(n, k // group, device=self.dev) * 0.02 + 0.001).to(torch.bfloat16)
        dense = (codes - (1 << (bits - 1))).to(torch.bfloat16) * scales.repeat_interleave(group, 1)
        return _ct_pack(codes, bits), scales, dense

    def test_dense_w4a16_group32(self):
        from sglang.kernels.ops.quantization.w4a16_skinny_triton import pad_rows

        from lemonade_sglang_rocm.rocm.wna16_dense import ct_w4_to_skinny, w4a16_gemm

        for n, k in ((4096, 2048), (2048, 4096), (640, 2048)):
            packed, scales, dense = self._dense(4, 32, n, k)
            weight = pad_rows(ct_w4_to_skinny(packed))
            for m in (1, 3, 4, 16, 40, 300):
                x = torch.randn(m, k, dtype=torch.bfloat16, device=self.dev)
                ref = torch.nn.functional.linear(x, dense)
                got = w4a16_gemm(x, weight, scales, 32)
                self.assertEqual(tuple(got.shape), (m, n))
                self.assertLess(_rel_err(got, ref), 1e-2, f"{n}x{k} M={m}")

    def test_w8a16_head(self):
        from sglang.kernels.ops.quantization.w4a16_skinny_triton import pad_rows

        from lemonade_sglang_rocm.rocm.wna16_dense import gluon_small_m_available, w8a16_gemm

        if not gluon_small_m_available():
            self.skipTest("needs Triton >= 3.7 Gluon")
        from lemonade_sglang_rocm.gfx115.kernels.w4a16_small_m import repack_w8_to_w4_pairs

        n, k = 4096, 2048
        packed, scales, dense = self._dense(8, 128, n, k)
        weight, wscales = repack_w8_to_w4_pairs(packed, scales)
        weight = pad_rows(weight)
        for m in (1, 3, 16, 20):
            x = torch.randn(m, k, dtype=torch.bfloat16, device=self.dev)
            ref = torch.nn.functional.linear(x, dense)
            self.assertLess(_rel_err(w8a16_gemm(x, weight, wscales), ref), 1e-2, f"M={m}")

    def test_bf16_gemv(self):
        from lemonade_sglang_rocm.gfx115.kernels.bf16_gemv import (
            bf16_gemv_gfx115,
            bf16_gemv_gfx115_applies,
        )

        w = (torch.randn(2048, 2048, device=self.dev) * 0.02).to(torch.bfloat16)
        for m in (1, 2, 3, 4):
            x = torch.randn(m, 2048, dtype=torch.bfloat16, device=self.dev)
            self.assertTrue(bf16_gemv_gfx115_applies(x, w), f"M={m}")
            ref = torch.nn.functional.linear(x, w)
            self.assertLess(_rel_err(bf16_gemv_gfx115(x, w), ref), 5e-3, f"M={m}")

    def test_hc_mix_and_combine(self):
        import torch.nn.functional as F
        from sglang.kernels.ops.elementwise.hc_combine import hc_combine

        from lemonade_sglang_rocm.gfx115.kernels.hc_mix import (
            hc_combine_gfx115,
            hc_mix_gfx115,
            hc_q8_weights_gfx115,
        )

        hc, hs, lr = 4, 2048, 256
        k = hc * hs
        wd = (torch.randn(lr, k, device=self.dev) * 0.02).to(torch.bfloat16)
        wu = (torch.randn(k, lr, device=self.dev) * 0.05).to(torch.bfloat16)
        inj = (torch.randn(hc, k, device=self.dev) * 0.02).to(torch.bfloat16)
        q8 = hc_q8_weights_gfx115(wd, wu)
        for m in (1, 3, 4, 12):
            xn = torch.randn(m, k, dtype=torch.bfloat16, device=self.dev)
            xf = xn.float()
            mixw = torch.sigmoid(F.linear(F.silu(F.linear(xf, wd.float()) / hc), wu.float()))
            ref = (mixw.unflatten(-1, (hc, hs)) * xf.unflatten(-1, (hc, hs))).mean(-2)
            mixed, logits = hc_mix_gfx115(xn, wd, wu, hc, hs, inj)
            self.assertLess(_rel_err(mixed, ref), 1e-2, f"M={m}")
            self.assertLess(_rel_err(logits, xf @ inj.float().T), 1e-2, f"M={m}")
            if m <= 4:
                mixed8, _ = hc_mix_gfx115(xn, wd, wu, hc, hs, inj, q8=q8)
                self.assertLess(_rel_err(mixed8, ref), 2e-2, f"M={m} int8")
            residual = torch.randn(m, k, dtype=torch.bfloat16, device=self.dev)
            y = torch.randn(m, hs, dtype=torch.bfloat16, device=self.dev)
            comb, _ = hc_combine_gfx115(y, residual, logits, hc, hs)
            self.assertLess(
                _rel_err(comb, hc_combine(y, residual, xn, inj, hc, hs)), 1e-2, f"M={m}"
            )

    def test_router_topk_matches_upstream(self):
        from sglang.kernels.ops.moe.fused_moe_triton_kernels import (
            fused_append_shared_experts_with_weights,
        )
        from sglang.srt.layers.moe import topk as T

        from lemonade_sglang_rocm.gfx115.kernels.router_topk import router_topk_gfx115

        E, K, H = 256, 8, 2048
        sw = (torch.randn(1, H, device=self.dev) * 0.02).to(torch.bfloat16)
        for m in (1, 3, 4, 12):
            x = torch.randn(m, H, device=self.dev).to(torch.bfloat16)
            logits = (torch.randn(m, E, device=self.dev) * 2).to(torch.bfloat16)
            w0 = torch.empty(m, K, dtype=torch.float32, device=self.dev)
            i0 = torch.empty(m, K, dtype=torch.int32, device=self.dev)
            T.topk_softmax(w0, i0, logits, True)
            ref_ids, ref_w = fused_append_shared_experts_with_weights(
                i0, w0, None, 1, N=E, fuse_gate=True, hidden_states=x, gate_weight=sw, scale=1.0
            )
            got_w, got_ids = router_topk_gfx115(logits, x, sw, K, True, 1.0, E)
            self.assertTrue(torch.equal(got_ids, ref_ids), f"M={m}")
            self.assertLess((got_w - ref_w).abs().max().item(), 1e-5, f"M={m}")

    def test_qsa_decode_matches_torch_reference(self):
        from sglang.srt.layers.attention.qsa import mqa

        from lemonade_sglang_rocm.gfx115.kernels.qsa_mqa_decode import (
            triton_qsa_mqa_decode,
            triton_qsa_mqa_decode_applies,
        )

        rows, heads, dim, page, pages = 4, 8, 128, 64, 32
        q = torch.randn(rows, heads, dim, dtype=torch.bfloat16, device=self.dev)
        k_cache = torch.randn(pages * rows, page, 1, dim, dtype=torch.bfloat16, device=self.dev)
        page_table = (
            torch.randperm(pages * rows, device=self.dev).reshape(rows, pages).to(torch.int32)
        )
        lengths = torch.tensor([1, 100, 1000, 2048], dtype=torch.int32, device=self.dev)
        self.assertTrue(triton_qsa_mqa_decode_applies(q, k_cache))
        ref = mqa.torch_qsa_mqa_decode(q, k_cache, page_table, lengths, 2048)
        got = triton_qsa_mqa_decode(q, k_cache, page_table, lengths, 2048)
        valid = torch.isfinite(ref)
        self.assertTrue(torch.equal(valid, torch.isfinite(got)))
        self.assertLess(_rel_err(got[valid], ref[valid]), 1e-4)

    def test_group_norm(self):
        from lemonade_sglang_rocm.gfx115.kernels.group_norm import group_norm

        for group, width in ((256, 1024), (2560, 2560), (512, 8192)):
            x = torch.randn(5, width, dtype=torch.bfloat16, device=self.dev)
            w = (torch.randn(width, device=self.dev) * 0.1).to(torch.bfloat16)
            xf = x.float().unflatten(-1, (-1, group))
            ref = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)).flatten(-2)
            ref = ref * (1.0 + w.float())
            self.assertLess(_rel_err(group_norm(x, w, group, 1e-6), ref), 5e-3, f"group={group}")


if __name__ == "__main__":
    unittest.main()
