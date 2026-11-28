import argparse
import io
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from jakal_net import CausalMemoryLM, JakalNet, JAttn, MemoryScanOutput
from train_causal_memory_lm import (
    DocumentBatch,
    build_query_memory_model,
    detach_memory_state,
    parse_args,
    run_model,
)


def small_model(**kwargs):
    config = dict(
        vocab_size=24,
        dim=12,
        max_seq_len=16,
        context_layers=2,
        inference_stages=2,
        heads=3,
        ff_dim=24,
        memory_slots=(8, 4, 2),
        memory_update_rates=(0.5, 0.1, 0.01),
    )
    config.update(kwargs)
    return CausalMemoryLM(**config)


class JAttnTests(unittest.TestCase):
    def test_signed_math_matches_manual_multihead_operator(self):
        attention = JAttn(4, 4, 2).double()
        with torch.no_grad():
            for projection in (attention.kg, attention.ka, attention.value):
                projection.weight.copy_(torch.eye(4))
        memory = torch.tensor([[[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0]]], dtype=torch.double)
        qg = torch.ones(1, 1, 4, dtype=torch.double)
        qa = torch.tensor([[[2.0, -3.0, -1.0, 4.0]]], dtype=torch.double)
        sg = torch.ones(1, 2, 1, 2, dtype=torch.double) / math.sqrt(2)
        sa = torch.tensor([[[[2.0, -3.0]], [[-1.0, 4.0]]]], dtype=torch.double) / math.sqrt(2)
        raw = F.silu(sg) * sa
        expected = raw / (1 + raw.abs().sum(-1, keepdim=True))
        weights = attention.connection_weights(qg, qa, memory)
        torch.testing.assert_close(weights, expected)
        self.assertTrue((weights < 0).any())
        self.assertTrue((weights.abs().sum(-1) < 1).all())
        torch.testing.assert_close(attention(qg, qa, memory), expected.reshape(1, 1, 4))

    def test_zero_query_is_finite_and_zero(self):
        attention = JAttn(6, 8, 2)
        q = torch.zeros(2, 3, 8)
        result = attention(q, q, torch.randn(2, 4, 6))
        self.assertTrue(torch.equal(result, torch.zeros_like(result)))

    def test_double_precision_gradcheck(self):
        torch.manual_seed(8)
        attention = JAttn(2, 2, 1).double()
        inputs = tuple(torch.randn(1, n, 2, dtype=torch.double, requires_grad=True) for n in (2, 2, 3))
        self.assertTrue(torch.autograd.gradcheck(attention, inputs))


class QueryMemoryTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)

    def test_default_architecture_and_external_state_shapes(self):
        model = CausalMemoryLM(vocab_size=32)
        self.assertIs(JakalNet, CausalMemoryLM)
        self.assertEqual(len(model.context_encoder), 2)
        self.assertEqual(len(model.inference_core), 4)
        self.assertFalse(any("relation" in name for name, _ in model.named_parameters()))
        states = model.initialize_memory_state(2)
        self.assertEqual([s.shape for s in states], [(2, 256, 256), (2, 64, 256), (2, 16, 256)])
        self.assertFalse(torch.equal(states[0][:, 0], states[0][:, 1]))

    def test_forward_supports_distinct_memory_widths_and_state_roundtrip(self):
        model = small_model(memory_dims=(10, 6, 4))
        ids = torch.randint(24, (2, 5))
        output = model(ids, return_memory_state=True, return_layers=True)
        self.assertIsInstance(output, MemoryScanOutput)
        self.assertEqual(output.logits.shape, (2, 5, 24))
        self.assertEqual([s.shape for s in output.memory_state], [(2, 8, 10), (2, 4, 6), (2, 2, 4)])
        self.assertEqual(output.query_layer.val.shape, (2, 5, 12))
        next_output = model(ids, memory_state=output.recurrent_state, return_memory_state=True)
        self.assertFalse(torch.allclose(output.logits, next_output.logits))

    def test_future_suffix_cannot_affect_current_prefix(self):
        model = small_model().eval()
        prior = model(torch.randint(24, (2, 4)), return_memory_state=True).memory_state
        ids = torch.randint(24, (2, 8))
        changed = ids.clone()
        changed[:, 4:] = (changed[:, 4:] + 7) % 24
        a = model(ids, memory_state=prior, return_memory_state=True)
        b = model(changed, memory_state=prior, return_memory_state=True)
        prefix = model(ids[:, :4], memory_state=prior)
        torch.testing.assert_close(a.logits[:, :4], b.logits[:, :4])
        torch.testing.assert_close(a.logits[:, :4], prefix)
        self.assertFalse(torch.allclose(a.memory_state[0], b.memory_state[0]))

    def test_bidirectional_context_uses_future_tokens(self):
        model = small_model(causal=False).eval()
        a = torch.randint(24, (1, 5))
        b = a.clone()
        b[:, -1] = (b[:, -1] + 1) % 24
        self.assertFalse(torch.allclose(model(a)[:, 0], model(b)[:, 0]))

    def test_no_mutation_reset_and_batch_isolation(self):
        model = small_model().eval()
        ids = torch.randint(24, (2, 5))
        prior = model(ids, return_memory_state=True).memory_state
        copies = tuple(s.detach().clone() for s in prior)
        params = {name: value.detach().clone() for name, value in model.named_parameters()}
        output = model(
            ids, memory_state=prior, reset_mask=torch.tensor([True, False]), return_memory_state=True
        )
        fresh = model(ids, return_memory_state=True)
        carried_row = model(ids[1:], memory_state=tuple(s[1:] for s in prior), return_memory_state=True)
        torch.testing.assert_close(output.logits[0], fresh.logits[0])
        torch.testing.assert_close(output.logits[1:], carried_row.logits)
        for actual, expected in zip(prior, copies):
            torch.testing.assert_close(actual, expected)
        for name, parameter in model.named_parameters():
            torch.testing.assert_close(parameter, params[name])
        for actual, expected in zip(output.memory_state, fresh.memory_state):
            torch.testing.assert_close(actual[0], expected[0])

    def test_reads_use_incoming_snapshot_and_updates_can_be_disabled(self):
        model = small_model().eval()
        ids = torch.randint(24, (2, 5))
        initial = model.initialize_memory_state(2)
        saved = model(ids, memory_state=initial, return_memory_state=True)
        frozen = model(ids, memory_state=initial, return_memory_state=True, update_memory=False)
        torch.testing.assert_close(saved.logits, frozen.logits)
        for actual, expected in zip(frozen.memory_state, initial):
            torch.testing.assert_close(actual, expected)
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(saved.memory_state, initial)))

    def test_zero_update_rates_freeze_every_memory_operation(self):
        model = small_model(memory_update_rates=(0.0, 0.0, 0.0))
        initial = model.initialize_memory_state(2)
        output = model(torch.randint(24, (2, 4)), memory_state=initial, return_memory_state=True)
        for actual, expected in zip(output.memory_state, initial):
            torch.testing.assert_close(actual, expected)

    def test_memory_connections_cover_consolidation_and_refinement(self):
        model = small_model()
        self.assertEqual(set(model.memory_network.connections), {(0, 1), (1, 0), (1, 2), (2, 1)})

    def test_shared_inference_parameters_and_single_memory(self):
        model = small_model(share_inference_weights=True, memory_slots=(3,), memory_update_rates=(0.2,))
        self.assertEqual(len(model.inference_core), 1)
        output = model(torch.randint(24, (2, 4)), return_memory_state=True)
        self.assertEqual(len(output.memory_state), 1)
        self.assertEqual(output.memory_state[0].shape, (2, 3, 12))

    def test_two_chunk_training_reaches_writer_interactions_and_all_queries(self):
        model = small_model()

        def batch(reset):
            return DocumentBatch(
                context=torch.randint(24, (2, 5)),
                target=torch.randint(24, (2, 5)),
                loss_mask=torch.ones(2, 5),
                reset_mask=torch.full((2,), reset),
            )

        _, _, state = run_model(model, batch(True), memory_state=None, precision="fp32", grad_enabled=True)
        loss, _, state = run_model(
            model, batch(False), memory_state=state, precision="fp32", grad_enabled=True
        )
        loss.backward()
        missing = [name for name, p in model.named_parameters() if p.grad is None]
        self.assertEqual(missing, [])
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
        self.assertGreater(model.write_projection.weight.grad.abs().sum().item(), 0)
        for memory in model.memory_network.memories:
            self.assertGreater(memory.update_gate.weight.grad.abs().sum().item(), 0)
        detached = detach_memory_state(state)
        self.assertTrue(all(not s.requires_grad for s in detached.memory_state))

    def test_mixed_precision_is_finite(self):
        model = small_model()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            first = model(torch.randint(24, (2, 4)), return_memory_state=True)
            second = model(
                torch.randint(24, (2, 4)), memory_state=first.memory_state, return_memory_state=True
            )
            second.logits.float().square().mean().backward()
        self.assertTrue(torch.isfinite(second.logits).all())
        self.assertTrue(all(torch.isfinite(s).all() for s in second.memory_state))

    def test_checkpoint_roundtrip_preserves_carried_results(self):
        model = small_model().eval()
        ids = torch.randint(24, (2, 5))
        state = model(ids, return_memory_state=True).memory_state
        data = io.BytesIO()
        torch.save(dict(weights=model.state_dict(), memory=state), data)
        data.seek(0)
        saved = torch.load(data, weights_only=True)
        restored = small_model().eval()
        restored.load_state_dict(saved["weights"])
        torch.testing.assert_close(
            restored(ids, memory_state=saved["memory"]), model(ids, memory_state=state)
        )

    def test_invalid_configuration_and_states_fail_clearly(self):
        for config in (
            dict(heads=5),
            dict(context_layers=0),
            dict(memory_slots=()),
            dict(memory_update_rates=(1.1, 0.1, 0.01)),
            dict(memory_dims=(8,)),
        ):
            with self.subTest(config=config), self.assertRaises(ValueError):
                small_model(**config)
        model = small_model()
        for ids in (torch.empty(2, 0, dtype=torch.long), torch.zeros(2, 17, dtype=torch.long)):
            with self.assertRaises(ValueError):
                model(ids)
        with self.assertRaisesRegex(ValueError, "3 tensors"):
            model(torch.zeros(2, 3, dtype=torch.long), memory_state=(torch.zeros(2, 8, 12),))
        with self.assertRaisesRegex(ValueError, "reset_mask"):
            model(torch.zeros(2, 3, dtype=torch.long), reset_mask=torch.zeros(1))
        with self.assertRaises(TypeError):
            CausalMemoryLM(vocab_size=8, knowledge_memory_size=4)

    def test_training_cli_builds_v23_and_uses_fixed_two_chunk_spans(self):
        with patch.object(sys, "argv", ["train"]):
            args = parse_args()
        self.assertEqual(args.memory_span, 2)
        self.assertEqual(args.steps, 1000)
        model = build_query_memory_model(args, vocab_size=24)
        self.assertEqual(model.memory_slots, (256, 64, 16))
        self.assertEqual(model.dim, 256)


if __name__ == "__main__":
    unittest.main()
