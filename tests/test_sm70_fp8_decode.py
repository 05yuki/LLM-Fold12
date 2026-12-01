import unittest

from yuzuri_1cat.hooks.sm70_fp8_decode import _get_num_sms, choose_splits


class TestSm70Fp8Decode(unittest.TestCase):
    def test_choose_splits_global(self):
        # Explicit SM counts (V100=80, RTX 5070 Ti=70) + live device SM count
        self.assertEqual(choose_splits(1, 1, 0, num_sms=80), 80)
        self.assertEqual(choose_splits(1, 4, 0, num_sms=80), 20)
        self.assertEqual(choose_splits(4, 4, 0, num_sms=80), 16)
        self.assertEqual(choose_splits(1, 1, 0, num_sms=70), 70)
        self.assertEqual(choose_splits(1, 1, 0), min(128, max(16, _get_num_sms())))

    def test_choose_splits_swa(self):
        # window=1024 -> max_useful=32; kv=4 -> target=ceil(sms/4)
        self.assertEqual(choose_splits(1, 4, 1024, num_sms=80), 20)
        self.assertEqual(choose_splits(1, 4, 1024, num_sms=70), 18)
        self.assertEqual(choose_splits(1, 1, 1024, num_sms=80), 32)
        self.assertEqual(choose_splits(1, 4, 128, num_sms=80), 4)


if __name__ == "__main__":
    unittest.main()
