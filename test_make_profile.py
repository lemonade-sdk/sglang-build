import unittest
from unittest.mock import patch

from make_profile import package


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
