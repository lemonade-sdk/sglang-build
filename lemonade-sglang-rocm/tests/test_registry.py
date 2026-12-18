"""Plugin wiring: hook targets, fingerprints, feature switches. Needs the SGLang
environment, no GPU for the platform checks."""

import os
import unittest

from lemonade_sglang_rocm import _platform
from lemonade_sglang_rocm import fingerprints
from lemonade_sglang_rocm._registry import all_features


class Platform(unittest.TestCase):
    def test_isa_names(self):
        self.assertEqual(_platform._target_name(110501), "gfx1151")
        self.assertEqual(_platform._target_name(110500), "gfx1150")
        self.assertEqual(_platform._target_name(90500), "gfx950")
        self.assertEqual(_platform._target_name(90010), "gfx90a")

    def test_disable_list(self):
        old = os.environ.get(_platform.ENV_DISABLE)
        try:
            os.environ[_platform.ENV_DISABLE] = "moe_gemv, hc_int8"
            _platform.disabled_features.cache_clear()
            self.assertFalse(_platform.feature_enabled("moe_gemv"))
            self.assertFalse(_platform.feature_enabled("hc_int8"))
            self.assertTrue(_platform.feature_enabled("hc_mix"))
        finally:
            if old is None:
                os.environ.pop(_platform.ENV_DISABLE, None)
            else:
                os.environ[_platform.ENV_DISABLE] = old
            _platform.disabled_features.cache_clear()


class Hooks(unittest.TestCase):
    def test_feature_names_unique(self):
        names = [f.name for f in all_features()]
        self.assertEqual(len(names), len(set(names)))

    def test_targets_match_validated_sglang(self):
        """Fails after an SGLang upgrade until every changed target has been reviewed
        and ``python -m lemonade_sglang_rocm.fingerprints --write`` recorded it."""
        self.assertEqual(fingerprints.main([]), 0)


if __name__ == "__main__":
    unittest.main()
