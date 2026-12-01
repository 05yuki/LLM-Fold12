import unittest

from yuzuri_1cat.hooks.sm70_moe_inplace_compile import uses_inductor


class TestSm70MoeInplaceCompile(unittest.TestCase):
    def test_inductor_with_a_compile_mode(self):
        self.assertTrue(uses_inductor("inductor", False))

    def test_enforce_eager(self):
        self.assertFalse(uses_inductor("inductor", True))

    def test_eager_backend(self):
        self.assertFalse(uses_inductor("eager", False))

    def test_unknown_counts_as_inductor(self):
        self.assertTrue(uses_inductor(None, None))
        self.assertTrue(uses_inductor("inductor", None))


if __name__ == "__main__":
    unittest.main()
