import os
import types
import unittest

from yuzuri_1cat.hooks import cpu_overflow_kv
from yuzuri_1cat.hooks.cpu_overflow_kv import compute_split


class _FakeBlock:
    def __init__(self, block_id: int):
        self.block_id = block_id
        self.prev_free_block = None
        self.next_free_block = None


class _FakeQueue:
    def __init__(self, blocks):
        self._items = list(blocks)
        self.num_free_blocks = len(self._items)

    def popleft(self):
        if not self._items:
            raise ValueError("No free blocks available")
        b = self._items.pop(0)
        self.num_free_blocks -= 1
        return b

    def popleft_n(self, n):
        assert self.num_free_blocks >= n
        ret = self._items[:n]
        del self._items[:n]
        self.num_free_blocks -= n
        return ret

    def remove(self, block):
        self._items.remove(block)
        self.num_free_blocks -= 1

    def append(self, block):
        self._items.append(block)
        self.num_free_blocks += 1

    def prepend_n(self, blocks):
        self._items = list(blocks) + self._items
        self.num_free_blocks += len(blocks)

    def append_n(self, blocks):
        self._items.extend(blocks)
        self.num_free_blocks += len(blocks)

    def get_all_free_blocks(self):
        return list(self._items)


class TestCpuOverflowKV(unittest.TestCase):
    def test_compute_split_basic(self):
        # 10000 blocks, 32768 B/block (~312 MiB), +1000 blocks overflow
        bpb = 32768
        n_gpu, n_cpu = compute_split(10000, 10000 * bpb, 1000 * bpb)
        self.assertEqual(n_gpu, 9000)
        self.assertEqual(n_cpu, 1000)

    def test_compute_split_zero_or_tiny(self):
        self.assertEqual(compute_split(1000, 1000 * 32768, 0), (1000, 0))
        # Profiling dummy config (2 blocks) must never be split.
        self.assertEqual(compute_split(2, 2 * 32768, 1 << 30), (2, 0))

    def test_compute_split_clamps_to_keep_gpu_blocks(self):
        # Even if overflow_bytes exceeds total_bytes, keep at least 2 GPU blocks.
        n_gpu, n_cpu = compute_split(10, 10 * 32768, 100 * 32768)
        self.assertEqual(n_gpu, 2)
        self.assertEqual(n_cpu, 8)

    def test_two_tier_queue_never_spills_under_prefix_caching(self):
        # Regression test: 50 sequential prefix-cached requests (cumulative 200 blocks
        # against 10 GPU + 5 CPU blocks) must NEVER pop a CPU block while GPU blocks
        # are free in the LRU cache.
        old_env = os.environ.get("YUZURI_1CAT_CPU_OVERFLOW_GIB")
        old_n_gpu = cpu_overflow_kv._STATE["n_gpu"]
        try:
            os.environ["YUZURI_1CAT_CPU_OVERFLOW_GIB"] = "1.0"
            cpu_overflow_kv._STATE["n_gpu"] = 10

            class Q(_FakeQueue):
                pass

            mod = types.SimpleNamespace(
                get_kv_cache_configs=lambda vllm_config, kv_cache_specs, available_memory: [],
                FreeKVCacheBlockQueue=Q,
            )
            cpu_overflow_kv._hook_kv_utils(mod)

            blocks = [_FakeBlock(i) for i in range(1, 15)]  # 1..9 GPU (9), 10..14 CPU (5)
            q = Q(blocks)
            self.assertEqual(q.num_free_blocks, 14)

            for _ in range(50):
                got = q.popleft_n(4)
                self.assertEqual(len(got), 4)
                self.assertTrue(all(b.block_id < 10 for b in got), [b.block_id for b in got])
                # Simulate prefix-cache hit remove + re-append on completion
                q.append_n(got)
                self.assertEqual(q.num_free_blocks, 14)

            # True overflow: requesting 12 blocks (> 9 GPU) takes all 9 GPU + 3 CPU.
            burst = q.popleft_n(12)
            self.assertEqual(sum(1 for b in burst if b.block_id < 10), 9)
            self.assertEqual(sum(1 for b in burst if b.block_id >= 10), 3)
            self.assertEqual(q.num_free_blocks, 2)

            # Free burst in mixed order -> next small request must be 100% GPU again.
            q.append_n(list(reversed(burst)))
            self.assertEqual(q.num_free_blocks, 14)
            after = q.popleft_n(5)
            self.assertTrue(all(b.block_id < 10 for b in after), [b.block_id for b in after])
            # Verify remove & prepend_n keep num_free_blocks exact.
            q.prepend_n(after[:2])
            q.remove(after[0])
            self.assertEqual(q.num_free_blocks, 10)
            self.assertEqual(len(q.get_all_free_blocks()), 10)
        finally:
            cpu_overflow_kv._STATE["n_gpu"] = old_n_gpu
            if old_env is None:
                os.environ.pop("YUZURI_1CAT_CPU_OVERFLOW_GIB", None)
            else:
                os.environ["YUZURI_1CAT_CPU_OVERFLOW_GIB"] = old_env

    def test_upstream_vllm_main_kv_cache_planning_hook(self):
        """Verify cpu_overflow_kv hooks upstream vLLM main kv_cache_planning.get_kv_cache_configs."""
        import os
        from yuzuri_1cat.hooks import cpu_overflow_kv

        seen = {}
        gib = 1 << 30

        class _FakeTensor:
            def __init__(self, size):
                self.size = size

        class _FakeCfg:
            def __init__(self, num_blocks, total_bytes):
                self.num_blocks = num_blocks
                self.kv_cache_tensors = [_FakeTensor(total_bytes)]

        def get_kv_cache_configs(vllm_config, layer_configs, available_memory, global_kv_cache_groups):
            seen["mem"] = list(available_memory)
            return [_FakeCfg(num_blocks=1000, total_bytes=10 * gib)]

        fake_mod = type("_FakePlan", (), {"get_kv_cache_configs": staticmethod(get_kv_cache_configs)})()
        prev = os.environ.get("YUZURI_1CAT_CPU_OVERFLOW_GIB")
        prev_ngpu, prev_ncpu = cpu_overflow_kv._STATE["n_gpu"], cpu_overflow_kv._STATE["n_cpu"]
        try:
            os.environ["YUZURI_1CAT_CPU_OVERFLOW_GIB"] = "2.0"
            cpu_overflow_kv._hook_kv_planning(fake_mod)
            fake_mod.get_kv_cache_configs(None, [], [8 * gib], [])
            self.assertEqual(seen["mem"], [10 * gib])
            self.assertEqual(cpu_overflow_kv._STATE["n_gpu"], 800)
            self.assertEqual(cpu_overflow_kv._STATE["n_cpu"], 200)
        finally:
            cpu_overflow_kv._STATE["n_gpu"] = prev_ngpu
            cpu_overflow_kv._STATE["n_cpu"] = prev_ncpu
            if prev is None:
                os.environ.pop("YUZURI_1CAT_CPU_OVERFLOW_GIB", None)
            else:
                os.environ["YUZURI_1CAT_CPU_OVERFLOW_GIB"] = prev


if __name__ == "__main__":
    unittest.main()
