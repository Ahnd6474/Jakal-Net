import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from jakal_net import JakalNet
from training_loss import chunked_lm_loss, _recomputed_lm_loss


class LossOptimizationTests(unittest.TestCase):
    def test_recomputed_blocks_match_dense_loss_and_both_gradients(self):
        for size in (1, 4, 64):
            with self.subTest(chunk_size=size):
                torch.manual_seed(51)
                h = torch.randn(11, 7, requires_grad=True)
                w = torch.randn(19, 7, requires_grad=True)
                target = torch.randint(19, (11,))
                mask = torch.tensor([1.0, 0.0, 0.5, 1.0, 1.0, 0.0, 1.0, 0.25, 1.0, 1.0, 0.0])
                dense = (F.cross_entropy(F.linear(h, w), target, reduction="none") * mask).sum() / mask.sum()
                expected = torch.autograd.grad(dense, (h, w))
                actual = _recomputed_lm_loss(h, w, target, mask, size)
                grads = torch.autograd.grad(actual, (h, w))
                torch.testing.assert_close(actual, dense)
                for a, b in zip(grads, expected):
                    torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-7)

    def test_zero_mask_and_mixed_precision_are_finite(self):
        for mask_value in (0.0, 1.0):
            h = torch.randn(11, 8, requires_grad=True)
            w = torch.randn(19, 8, requires_grad=True)
            target = torch.randint(19, (11,))
            with torch.autocast("cpu", dtype=torch.bfloat16):
                loss = _recomputed_lm_loss(h, w, target, torch.full((11,), mask_value), 4)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(torch.isfinite(h.grad).all())
            self.assertTrue(torch.isfinite(w.grad).all())
            if mask_value == 0:
                self.assertEqual(loss.item(), 0.0)
                self.assertEqual(h.grad.abs().sum().item(), 0.0)

    def test_checkpoint_does_not_retain_vocabulary_activations(self):
        h = torch.randn(33, 8, requires_grad=True)
        w = torch.randn(127, 8, requires_grad=True)
        shapes = []

        def pack(tensor):
            shapes.append(tuple(tensor.shape))
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
            loss = _recomputed_lm_loss(h, w, torch.randint(127, (33,)), torch.ones(33), 8)
        self.assertFalse(any(len(shape) == 2 and shape[-1] == 127 for shape in shapes))
        loss.backward()
        self.assertIsNotNone(w.grad)

    def test_cpu_path_is_the_dense_reference(self):
        h = torch.randn(2, 5, 8, requires_grad=True)
        w = torch.randn(19, 8, requires_grad=True)
        target = torch.randint(19, (2, 5))
        mask = torch.ones(2, 5)
        expected = F.cross_entropy(F.linear(h, w).flatten(0, 1), target.flatten())
        torch.testing.assert_close(chunked_lm_loss(h, w, target, mask), expected)
        with self.assertRaises(ValueError):
            chunked_lm_loss(h, w, target, mask, 0)


class MemoryProjectionTests(unittest.TestCase):
    def model(self):
        return JakalNet(
            vocab_size=19, dim=8, heads=2, ff_dim=16, memory_slots=(4, 2, 1), inference_stages=4
        ).double()

    def test_each_incoming_memory_projection_runs_once_for_all_stages(self):
        model = self.model()
        calls = [0, 0, 0]
        handles = []
        for i, memory in enumerate(model.memory_network.memories):

            def count(_module, _inputs, _output, index=i):
                calls[index] += 1

            handles.append(memory.retrieval.kg.register_forward_hook(count))
        try:
            model(torch.randint(19, (2, 5)), return_memory_state=True, update_memory=False)
        finally:
            for handle in handles:
                handle.remove()
        self.assertEqual(calls, [1, 1, 1])

    def test_cached_and_uncached_forward_states_and_gradients_match(self):
        torch.manual_seed(71)
        cached = self.model()
        uncached = copy.deepcopy(cached)
        ids = torch.randint(19, (2, 5))
        actual = cached(ids, return_memory_state=True)
        with patch.object(
            uncached.memory_network, "project_memories", side_effect=lambda states: (None,) * len(states)
        ):
            expected = uncached(ids, return_memory_state=True)
        torch.testing.assert_close(actual.logits, expected.logits, rtol=1e-11, atol=1e-12)
        for a, b in zip(actual.memory_state, expected.memory_state):
            torch.testing.assert_close(a, b, rtol=1e-11, atol=1e-12)
        (actual.logits.square().mean() + sum(x.square().mean() for x in actual.memory_state)).backward()
        (expected.logits.square().mean() + sum(x.square().mean() for x in expected.memory_state)).backward()
        for (name, a), (_, b) in zip(cached.named_parameters(), uncached.named_parameters()):
            with self.subTest(parameter=name):
                torch.testing.assert_close(a.grad, b.grad, rtol=1e-9, atol=1e-12)
