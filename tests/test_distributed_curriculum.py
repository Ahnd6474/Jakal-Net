from pathlib import Path
import sys
import unittest

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from jakal_net import JakalNet
from train_causal_memory_lm import (
    DocumentBatch, detach_memory_state, run_model, wrap_distributed_model,
)

try:
    # Exercises the actual DDP reducer without sockets or inter-rank collectives.
    # This checks reducer bookkeeping, not distributed communication correctness.
    import torch.testing._internal.distributed.fake_pg
    HAS_FAKE_PROCESS_GROUP = True
except ImportError:
    HAS_FAKE_PROCESS_GROUP = False


def identity_reduction(state, bucket):
    # No communication is needed at world_size=1. Keep the actual DDP reducer
    # and its unused-parameter checks, replacing only the collective operation.
    future = torch.futures.Future()
    future.set_result(bucket.buffer())
    return future


@unittest.skipUnless(dist.is_available() and HAS_FAKE_PROCESS_GROUP,
                     "PyTorch fake process group is unavailable")
class DistributedCurriculumTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        dist.init_process_group("fake", store=dist.HashStore(), rank=0, world_size=1)
        self.addCleanup(dist.destroy_process_group)
        model = JakalNet(vocab_size=16, dim=8, heads=2, ff_dim=16,
                         context_layers=1, inference_stages=2, memory_slots=(4, 2, 1))
        self.model = wrap_distributed_model(model, device=torch.device("cpu"))
        self.model.register_comm_hook(None, identity_reduction)
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=.01)

    def batch(self, reset):
        return DocumentBatch(context=torch.randint(16, (2, 4)), target=torch.randint(16, (2, 4)),
                             loss_mask=torch.ones(2, 4), reset_mask=torch.full((2,), reset))

    def test_repeated_frozen_memory_steps_then_connected_memory_training(self):
        self.assertTrue(self.model.find_unused_parameters)
        writer = self.model.module.write_projection.weight
        original = writer.detach().clone()
        for _ in range(3):
            self.optimizer.zero_grad(set_to_none=True)
            loss, _, _ = run_model(self.model, self.batch(True), memory_state=None,
                                   precision="fp32", grad_enabled=True, update_memory=False)
            loss.backward()
            self.assertIsNone(writer.grad)
            self.optimizer.step()
        torch.testing.assert_close(writer, original)
        # Transition to non-frozen memory without rebuilding DDP or the optimizer.
        state = None
        for span in (2, 3, 2):
            self.optimizer.zero_grad(set_to_none=True)
            for index in range(span):
                loss, _, state = run_model(
                    self.model, self.batch(index == 0), memory_state=state,
                    precision="fp32", grad_enabled=True,
                    synchronize_gradients=index == span - 1,
                )
            loss.backward()
            self.assertIsNotNone(writer.grad)
            self.assertTrue(torch.isfinite(writer.grad).all())
            self.assertGreater(writer.grad.abs().sum().item(), 0)
            self.optimizer.step()
            state = detach_memory_state(state)

    def test_connected_spans_support_gradient_accumulation(self):
        for _ in range(2):
            self.optimizer.zero_grad(set_to_none=True)
            state = None
            for micro_step in range(2):
                context = self.model.no_sync() if micro_step == 0 else torch.enable_grad()
                with context:
                    for index in range(2):
                        loss, _, state = run_model(
                            self.model, self.batch(index == 0), memory_state=state,
                            precision="fp32", grad_enabled=True,
                            synchronize_gradients=index == 1,
                        )
                    (loss / 2).backward()
                state = detach_memory_state(state)
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                for p in self.model.parameters()))
            self.optimizer.step()


if __name__ == "__main__":
    unittest.main()
