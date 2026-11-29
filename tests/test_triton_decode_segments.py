import unittest

from yuzuri_1cat.hooks.triton_decode_segments import choose_decode_segments


class TestTritonDecodeSegments(unittest.TestCase):
    def test_auto_scales_low_kv_heads(self):
        self.assertEqual(choose_decode_segments(1, 16), 64)
        self.assertEqual(choose_decode_segments(2, 16), 32)
        self.assertEqual(choose_decode_segments(4, 16), 16)
        self.assertEqual(choose_decode_segments(8, 16), 16)

    def test_override_values(self):
        self.assertEqual(choose_decode_segments(1, 16, override="0"), 16)
        self.assertEqual(choose_decode_segments(1, 16, override="off"), 16)
        self.assertEqual(choose_decode_segments(1, 16, override="128"), 128)
        self.assertEqual(choose_decode_segments(1, 16, override="96"), 128)
        self.assertEqual(choose_decode_segments(4, 16, override="64"), 64)


if __name__ == "__main__":
    unittest.main()
