from pathlib import Path
import math
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from train_causal_memory_lm import (
    estimate_stage_weighted_steps_per_epoch,
    estimate_stage_weighted_steps_per_epoch_flat,
)


class EpochSizeTests(unittest.TestCase):
    def estimates(self, chunks, **settings):
        documents = [SimpleNamespace(chunks=range(chunks))]
        collection = SimpleNamespace(shards=[SimpleNamespace(chunk_count=lambda _: chunks)])
        refs = [SimpleNamespace(shard_index=0, document_index=0)]
        return (
            estimate_stage_weighted_steps_per_epoch(documents=documents, **settings),
            estimate_stage_weighted_steps_per_epoch_flat(collection=collection, documents=refs, **settings),
        )

    def test_two_chunk_default_consumes_one_epoch(self):
        settings = dict(stage1_ratio=0., stage2_ratio=0.,
                        stage1_batch_size=8, stage2_batch_size=8, stage3_batch_size=8,
                        stage1_span=1, stage2_span=2, stage3_span=2)
        self.assertEqual(self.estimates(96, **settings), (6, 6))

    def test_mixed_curriculum_weights_batch_sizes_and_spans(self):
        settings = dict(stage1_ratio=.25, stage2_ratio=.75,
                        stage1_batch_size=2, stage2_batch_size=4, stage3_batch_size=8,
                        stage1_span=1, stage2_span=4, stage3_span=8)
        expected = math.ceil(1280 / (.25 * 2 + .5 * 4 * 4 + .25 * 8 * 8))
        self.assertEqual(self.estimates(1280, **settings), (expected, expected))

    def test_single_chunk_defaults_preserve_old_estimate(self):
        settings = dict(stage1_ratio=.25, stage2_ratio=.75,
                        stage1_batch_size=2, stage2_batch_size=4, stage3_batch_size=8)
        expected = math.ceil(96 / (.25 * 2 + .5 * 4 + .25 * 8))
        self.assertEqual(self.estimates(96, **settings), (expected, expected))

    def test_partial_final_iteration_is_rounded_up(self):
        settings = dict(stage1_ratio=0., stage2_ratio=0.,
                        stage1_batch_size=8, stage2_batch_size=8, stage3_batch_size=8,
                        stage1_span=1, stage2_span=2, stage3_span=2)
        self.assertEqual(self.estimates(97, **settings), (7, 7))
        self.assertEqual(self.estimates(1, **settings), (1, 1))


if __name__ == "__main__":
    unittest.main()
