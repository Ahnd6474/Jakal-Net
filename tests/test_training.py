from contextlib import redirect_stderr
import io
from pathlib import Path
import random
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from jakal_net import JakalNet
from train_causal_memory_lm import (
    DocumentBatcher,
    evaluate,
    model_config,
    parse_args,
    restore_checkpoint,
    save_checkpoint,
    split_corpus,
    train_step,
    training_config,
)
from training_data import (
    DocumentStore,
    TokenizedDocument,
    load_flat_pretokenized_directory,
    load_pretokenized_bundle,
    make_document_chunks,
    save_pretokenized_bundle,
)


def documents():
    result = []
    for index in range(6):
        chunks = make_document_chunks(
            content_ids=torch.tensor([4 + index % 3] * (10 + index)),
            mode_token_id=3,
            seq_len=6,
            bos_token_id=1,
            cont_token_id=2,
            eos_token_id=3,
            pad_token_id=0,
        )
        result.append(TokenizedDocument("text", f"document-{index}", chunks, 10 + index))
    return result


def configuration():
    return parse_args(
        [
            "--dim",
            "8",
            "--heads",
            "2",
            "--ff-dim",
            "16",
            "--context-layers",
            "1",
            "--inference-stages",
            "2",
            "--memory-slots",
            "4",
            "2",
            "1",
            "--seq-len",
            "6",
            "--batch-size",
            "2",
            "--dropout",
            ".15",
        ]
    )


class DataTests(unittest.TestCase):
    def test_batch_rows_keep_document_order_and_reset_at_boundaries(self):
        store = DocumentStore(documents())
        batcher = DocumentBatcher(store, 2, 13)
        previous = None
        for _ in range(12):
            before = list(zip(batcher.current_doc, batcher.current_chunk))
            batch = batcher.next_batch()
            for row, (index, position) in enumerate(before):
                if index == -1:
                    self.assertTrue(batch.reset_mask[row])
                else:
                    self.assertFalse(batch.reset_mask[row])
                    torch.testing.assert_close(batch.context[row], store.chunk(index, position).context)
            previous = batch
        self.assertIsNotNone(previous)

    def test_batcher_resume_replays_identical_chunks_and_resets(self):
        a = DocumentBatcher(DocumentStore(documents()), 2, 17)
        for _ in range(5):
            a.next_batch()
        b = DocumentBatcher(DocumentStore(documents()), 2, 999)
        b.load_state_dict(a.state_dict())
        for _ in range(20):
            actual, expected = a.next_batch(), b.next_batch()
            for name in ("context", "target", "loss_mask", "reset_mask"):
                torch.testing.assert_close(getattr(actual, name), getattr(expected, name))

    def test_existing_flat_cache_and_lazy_shards_match_in_memory_data(self):
        original = documents()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index, subset in enumerate((original[:3], original[3:])):
                save_pretokenized_bundle(
                    root / f"shard-{index}.pt",
                    documents=subset,
                    vocab_size=16,
                    tokenizer_label="byte_bpe",
                    tokenizer_model_path=None,
                    corpus_info={"special_tokens": {"pad": 0, "eos": 3, "cont": 2}},
                )
            collection = load_flat_pretokenized_directory(root, max_loaded_shards=1)
            lazy = DocumentStore(collection)
            self.assertTrue(all(shard.context_flat is None for shard in collection.shards))
            for i, document in enumerate(original):
                for j, expected in enumerate(document.chunks):
                    actual = lazy.chunk(i, j)
                    torch.testing.assert_close(actual.context, expected.context)
                    torch.testing.assert_close(actual.target, expected.target)
                    torch.testing.assert_close(actual.loss_mask, expected.loss_mask)
                self.assertLessEqual(sum(shard.context_flat is not None for shard in collection.shards), 1)
            restored = load_pretokenized_bundle(root / "shard-0.pt")["documents"]
            torch.testing.assert_close(restored[0].chunks[0].context, original[0].chunks[0].context)

    def test_document_split_has_no_overlap_and_single_document_can_split(self):
        train, val = split_corpus(DocumentStore(documents()), 0.8, 23)
        self.assertTrue(set(train.indices).isdisjoint(val.indices))
        single = DocumentStore([documents()[0]])
        a, b = split_corpus(single, 0.7, 23)
        self.assertEqual(a.chunk_count(0) + b.chunk_count(0), single.chunk_count(0))


class TrainerTests(unittest.TestCase):
    def test_obsolete_options_are_rejected(self):
        for flag in (
            "--curriculum-stage1-ratio",
            "--warmup-steps",
            "--epochs",
            "--knowledge-hops",
            "--optimizer",
            "--rolling-prefetch-workers",
            "--model-kind",
        ):
            with self.subTest(flag=flag), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args([flag, "1"])
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(["--memory-span", "1"])

    def test_fixed_training_updates_writer_and_evaluation_keeps_weights_and_mode(self):
        args = configuration()
        model = JakalNet(**model_config(args, 16))
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
        batcher = DocumentBatcher(DocumentStore(documents()), 2, 13)
        original = model.write_projection.weight.detach().clone()
        loss, _ = train_step(
            model,
            batcher,
            optimizer,
            None,
            device=torch.device("cpu"),
            precision="fp32",
            memory_span=2,
            grad_accum_steps=2,
            grad_clip=1.0,
        )
        self.assertTrue(torch.isfinite(torch.tensor(loss)))
        self.assertGreater((model.write_projection.weight - original).abs().sum().item(), 0)
        saved = {name: value.clone() for name, value in model.state_dict().items()}
        value = evaluate(
            model, DocumentStore(documents()), device=torch.device("cpu"), precision="fp32", limit=1
        )
        self.assertTrue(torch.isfinite(torch.tensor(value)))
        self.assertTrue(model.training)
        for name, tensor in model.state_dict().items():
            torch.testing.assert_close(tensor, saved[name])

    def test_checkpoint_resume_matches_uninterrupted_training_with_dropout(self):
        torch.manual_seed(31)
        random.seed(31)
        args = configuration()
        config, train_config = model_config(args, 16), training_config(args)
        model = JakalNet(**config)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
        )
        batcher = DocumentBatcher(DocumentStore(documents()), 2, args.seed)
        options = dict(
            device=torch.device("cpu"), precision="fp32", memory_span=2, grad_accum_steps=1, grad_clip=1.0
        )
        _, state = train_step(model, batcher, optimizer, None, **options)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "last.pt"
            save_checkpoint(
                path,
                model=model,
                optimizer=optimizer,
                batcher=batcher,
                memory_state=state,
                step=1,
                config=config,
                train_config=train_config,
                fingerprint="test-corpus",
                rank=0,
                world_size=1,
            )
            expected_loss, expected_state = train_step(model, batcher, optimizer, state, **options)
            restored = JakalNet(**config)
            restored_optimizer = torch.optim.AdamW(restored.parameters())
            restored_batcher = DocumentBatcher(DocumentStore(documents()), 2, 0)
            step, state = restore_checkpoint(
                path,
                model=restored,
                optimizer=restored_optimizer,
                batcher=restored_batcher,
                config=config,
                train_config=train_config,
                fingerprint="test-corpus",
                device=torch.device("cpu"),
                rank=0,
                world_size=1,
            )
            self.assertEqual(step, 1)
            actual_loss, actual_state = train_step(
                restored, restored_batcher, restored_optimizer, state, **options
            )
            self.assertEqual(actual_loss, expected_loss)
            for name, value in model.state_dict().items():
                torch.testing.assert_close(restored.state_dict()[name], value, rtol=0, atol=0)
            for actual, expected in zip(actual_state.memory_state, expected_state.memory_state):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                restore_checkpoint(
                    path,
                    model=restored,
                    optimizer=restored_optimizer,
                    batcher=restored_batcher,
                    config=config,
                    train_config=train_config,
                    fingerprint="changed-corpus",
                    device=torch.device("cpu"),
                    rank=0,
                    world_size=1,
                )


if __name__ == "__main__":
    unittest.main()
