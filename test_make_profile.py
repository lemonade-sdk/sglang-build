import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from make_profile import package, publish

PLUGIN = "lemonade_sglang_rocm-0.1.0+g16f6c248-py3-none-any.whl"


class WheelSourceTest(unittest.TestCase):
    def wheel(self, name, url):
        return package({
            "metadata": {"name": name, "version": "1"},
            "download_info": {"url": url, "archive_info": {"hashes": {"sha256": "a" * 64}}},
        }, {})

    @patch("make_profile.remote_size", return_value=123)
    def test_amd_artifact_paths(self, size):
        for tree, name in (("", "torch"), ("pytorch/", "torch"), ("core/", "rocm-sdk-core")):
            url = f"https://stable.repo.amd.com/rocm/{tree}whl-next/{name}/test.whl"
            with self.subTest(url=url):
                self.assertEqual(self.wheel(name, url)["url"], url)

    @patch("make_profile.remote_size")
    def test_invalid_stack_sources(self, size):
        for url in (
            "https://files.pythonhosted.org/torch.whl",
            "https://stable.repo.amd.com/rocm/other/torch.whl",
            "https://stable.repo.amd.com.example.org/rocm/pytorch/whl-next/torch.whl",
            "http://stable.repo.amd.com/rocm/core/whl-next/torch.whl",
        ):
            with self.subTest(url=url), self.assertRaises(ValueError):
                self.wheel("torch", url)
        size.assert_not_called()


class LocalWheelTest(unittest.TestCase):
    def plugin(self, digest):
        return package({
            "metadata": {"name": "lemonade_sglang_rocm", "version": "0.1.0+g16f6c248"},
            "download_info": {"url": "file:///wheels/" + PLUGIN,
                              "archive_info": {"hashes": {"sha256": digest}}},
        }, {"wheels": {PLUGIN: {"sha256": "b" * 64, "bytes": 42}}})

    @patch("make_profile.remote_size")
    def test_plugin_is_a_local_wheel(self, size):
        self.assertEqual(self.plugin("b" * 64), {
            "name": "lemonade-sglang-rocm", "version": "0.1.0+g16f6c248",
            "url": PLUGIN, "sha256": "b" * 64, "size": 42})
        size.assert_not_called()

    def test_plugin_hash_must_match_manifest(self):
        with self.assertRaises(ValueError):
            self.plugin("c" * 64)

    def test_publish_links_plugin_to_release(self):
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                build = Path("build")
                build.mkdir()
                Path("assets").mkdir()
                (build / PLUGIN).write_bytes(b"wheel")
                (build / "lemonade-profile.json").write_text(json.dumps({"packages": [
                    {"name": "lemonade-sglang-rocm", "url": PLUGIN},
                    {"name": "torch", "url": "https://stable.repo.amd.com/rocm/whl-next/t.whl"},
                ]}))
                publish(build, "sglang-16f6c248-1-1")
                urls = [p["url"] for p in json.loads(
                    Path("assets/lemonade-profile-gfx1151.json").read_text())["packages"]]
            finally:
                os.chdir(cwd)
        self.assertEqual(urls, [
            "https://github.com/lemonade-sdk/sglang-build/releases/download/"
            "sglang-16f6c248-1-1/lemonade_sglang_rocm-0.1.0%2Bg16f6c248-py3-none-any.whl",
            "https://stable.repo.amd.com/rocm/whl-next/t.whl",
        ])
