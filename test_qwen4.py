"""Offline loader smoke test. Run with the installed SGLang runtime."""
import json
import os
import tempfile
import unittest
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from sglang.srt.hf_transformers import AutoConfig, get_config


class Qwen4ConfigTest(unittest.TestCase):
    def test_checkpoint_names(self):
        for kind, prefix in (("qwen4_moe", "Qwen4Moe"), ("qwen4", "Qwen4"),
                             ("qwen4_exp", "Qwen4Exp")):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as directory:
                text = dict(model_type=kind + "_text", num_hidden_layers=4,
                            layer_types=["linear_attention"] * 3 + ["full_attention"],
                            hc_count=4, ple_layer_ids=[], intermediate_size=9216)
                if kind != "qwen4":
                    text.update(num_experts=256, num_experts_per_tok=8,
                                moe_intermediate_size=512)
                raw = dict(model_type=kind, text_config=text,
                           architectures=[prefix + "ForConditionalGeneration"])
                Path(directory, "config.json").write_text(json.dumps(raw))
                for config in (get_config(directory, trust_remote_code=False),
                               AutoConfig.from_pretrained(directory, local_files_only=True)):
                    self.assertEqual(config.model_type, "qwen4_exp")
                    self.assertEqual(config.architectures, ["Qwen4ExpForConditionalGeneration"])
                    self.assertEqual(config.text_config.model_type, "qwen4_exp_text")
                    self.assertEqual(config.text_config.num_experts,
                                     None if kind == "qwen4" else 256)


if __name__ == "__main__":
    unittest.main()
