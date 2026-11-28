from contextlib import nullcontext
from unittest.mock import patch
from pathlib import Path
import sys
import unittest

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from jakal_net import JakalNet
from train_causal_memory_lm import DocumentBatcher, model_config, train_step, wrap_distributed_model
from training_data import DocumentStore
from test_training import configuration, documents
from training_loss import _recomputed_lm_loss

try:
    import torch.testing._internal.distributed.fake_pg

    HAS_FAKE_PROCESS_GROUP = True
except ImportError:
    HAS_FAKE_PROCESS_GROUP = False


def identity_reduction(state, bucket):
    future = torch.futures.Future()
    future.set_result(bucket.buffer())
    return future


@unittest.skipUnless(dist.is_available() and HAS_FAKE_PROCESS_GROUP, "No fake process group")
class DistributedTrainingTests(unittest.TestCase):
    def test_fixed_spans_and_accumulation_use_every_parameter_across_repeated_steps(self):
        # Actual reducer bookkeeping with one rank; no communication is tested.
        dist.init_process_group("fake", store=dist.HashStore(), rank=0, world_size=1)
        self.addCleanup(dist.destroy_process_group)
        args = configuration()
        model = wrap_distributed_model(JakalNet(**model_config(args, 16)), device=torch.device("cpu"))
        model.register_comm_hook(None, identity_reduction)
        self.assertFalse(model.find_unused_parameters)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
        batcher = DocumentBatcher(DocumentStore(documents()), 2, 13)
        state = None

        def recomputed(hidden, weight, target, mask, chunk_size):
            return _recomputed_lm_loss(hidden.flatten(0, -2), weight, target.flatten(), mask.flatten(), 4)

        for span, accumulation in ((2, 1), (3, 2), (2, 1)):
            # Exercise the CUDA loss algorithm on CPU with the actual reducer.
            context = (
                patch("train_causal_memory_lm.chunked_lm_loss", side_effect=recomputed)
                if span == 3
                else nullcontext()
            )
            with context:
                loss, state = train_step(
                    model,
                    batcher,
                    optimizer,
                    state,
                    device=torch.device("cpu"),
                    precision="fp32",
                    memory_span=span,
                    grad_accum_steps=accumulation,
                    grad_clip=1.0,
                )
            self.assertTrue(torch.isfinite(torch.tensor(loss)))
            self.assertTrue(
                all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
            )


if __name__ == "__main__":
    unittest.main()
