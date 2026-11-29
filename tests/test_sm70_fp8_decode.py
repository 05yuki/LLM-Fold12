import unittest

from yuzuri_1cat.hooks.sm70_fp8_decode import choose_splits


class TestSm70Fp8Decode(unittest.TestCase):
    def test_choose_splits_global(self):
        self.assertEqual(choose_splits(1, 1, 0), 80)
        self.assertEqual(choose_splits(1, 4, 0), 20)
        self.assertEqual(choose_splits(4, 4, 0), 16)

    def test_choose_splits_swa(self):
        # window=1024 -> max_useful=32; kv=4 -> target=20
        self.assertEqual(choose_splits(1, 4, 1024), 20)
        self.assertEqual(choose_splits(1, 1, 1024), 32)
        self.assertEqual(choose_splits(1, 4, 128), 4)


if __name__ == "__main__":
    unittest.main()
