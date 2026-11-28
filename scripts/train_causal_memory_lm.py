"""Train Jakal-Net V2.3 with one fixed configuration and a constant AdamW LR."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import glob
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Sequence

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from jakal_net import CausalMemoryLM, MemoryScanOutput, ModelRecurrentState, resolve_device
from tokenizer_utils import build_tokenizer, resolve_autocast_dtype
from training_loss import chunked_lm_loss
from training_data import (
    CAUSAL_DOC_SPECIAL_TOKENS,
    DocumentBatch,
    DocumentStore,
    TokenizedDocument,
    build_special_token_id_map,
    build_training_text,
    byte_bpe_tokenizer_cache_exists,
    load_flat_pretokenized_directory,
    load_pretokenized_bundle,
    load_serialized_documents,
    tokenize_documents,
)


class DocumentBatcher:
    """One shuffled document traversal with a stable document stream per row."""

    def __init__(self, documents: DocumentStore, batch_size: int, seed: int) -> None:
        self.documents, self.batch_size = documents, batch_size
        self.rng = random.Random(seed)
        self.order = list(range(len(documents)))
        self.rng.shuffle(self.order)
        self.cursor = 0
        self.current_doc = [-1] * batch_size
        self.current_chunk = [0] * batch_size

    def next_batch(self) -> DocumentBatch:
        chunks, resets = [], []
        for row in range(self.batch_size):
            reset = self.current_doc[row] == -1
            if reset:
                if self.cursor == len(self.order):
                    self.rng.shuffle(self.order)
                    self.cursor = 0
                self.current_doc[row] = self.order[self.cursor]
                self.current_chunk[row] = 0
                self.cursor += 1
            index, position = self.current_doc[row], self.current_chunk[row]
            chunks.append(self.documents.chunk(index, position))
            resets.append(reset)
            self.current_chunk[row] += 1
            if self.current_chunk[row] == self.documents.chunk_count(index):
                self.current_doc[row] = -1
        return DocumentBatch(
            context=torch.stack([chunk.context for chunk in chunks]),
            target=torch.stack([chunk.target for chunk in chunks]),
            loss_mask=torch.stack([chunk.loss_mask for chunk in chunks]),
            reset_mask=torch.tensor(resets, dtype=torch.bool),
        )

    def state_dict(self) -> dict:
        return dict(
            batch_size=self.batch_size,
            order=list(self.order),
            cursor=self.cursor,
            current_doc=list(self.current_doc),
            current_chunk=list(self.current_chunk),
            rng=self.rng.getstate(),
        )

    def load_state_dict(self, state: dict) -> None:
        if state["batch_size"] != self.batch_size or sorted(state["order"]) != list(
            range(len(self.documents))
        ):
            raise ValueError("Checkpoint batch size or document collection does not match.")
        if not 0 <= state["cursor"] <= len(self.documents):
            raise ValueError("Invalid checkpoint document cursor.")
        if len(state["current_doc"]) != self.batch_size or len(state["current_chunk"]) != self.batch_size:
            raise ValueError("Invalid checkpoint batch rows.")
        for index, position in zip(state["current_doc"], state["current_chunk"], strict=True):
            if index != -1 and not (
                0 <= index < len(self.documents) and 0 <= position < self.documents.chunk_count(index)
            ):
                raise ValueError("Invalid checkpoint document position.")
        self.order, self.cursor = list(state["order"]), state["cursor"]
        self.current_doc, self.current_chunk = list(state["current_doc"]), list(state["current_chunk"])
        self.rng.setstate(state["rng"])


def unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, DistributedDataParallel) else model


def wrap_distributed_model(model: nn.Module, *, device: torch.device) -> DistributedDataParallel:
    # Every step has at least two connected chunks; all writer parameters are
    # used through the next chunk. There is no memory-free curriculum stage.
    return DistributedDataParallel(
        model,
        device_ids=[device.index] if device.type == "cuda" else None,
        output_device=device.index if device.type == "cuda" else None,
        broadcast_buffers=False,
    )


def detach_memory_state(state: ModelRecurrentState | None) -> ModelRecurrentState | None:
    return (
        None
        if state is None
        else ModelRecurrentState(tuple(tensor.detach() for tensor in state.memory_state))
    )


def move_batch(batch: DocumentBatch, device: torch.device) -> DocumentBatch:
    return DocumentBatch(
        batch.context.to(device, non_blocking=device.type == "cuda"),
        batch.target.to(device, non_blocking=device.type == "cuda"),
        batch.loss_mask.to(device, non_blocking=device.type == "cuda"),
        batch.reset_mask.to(device, non_blocking=device.type == "cuda"),
    )


def run_model(
    model: nn.Module,
    batch: DocumentBatch,
    *,
    memory_state: ModelRecurrentState | None,
    precision: str,
    grad_enabled: bool,
    synchronize_gradients: bool = True,
    loss_chunk_size: int = 256,
    update_memory: bool = True,
):
    dtype = resolve_autocast_dtype(precision)
    autocast = torch.autocast(batch.context.device.type, dtype=dtype) if dtype is not None else nullcontext()
    sync = (
        model.no_sync()
        if isinstance(model, DistributedDataParallel) and not synchronize_gradients
        else nullcontext()
    )
    with torch.set_grad_enabled(grad_enabled), sync, autocast:
        output = model(
            batch.context,
            memory_state=memory_state,
            reset_mask=batch.reset_mask,
            return_memory_state=True,
            return_layers=True,
            return_logits=False,
            update_memory=update_memory,
        )
        assert isinstance(output, MemoryScanOutput)
        assert output.query_layer is not None
        loss = chunked_lm_loss(
            output.query_layer.val,
            unwrap_model(model).lm_head.weight,
            batch.target,
            batch.loss_mask,
            loss_chunk_size,
        )
    return loss, loss.detach(), output.recurrent_state


def train_step(
    model: nn.Module,
    batcher: DocumentBatcher,
    optimizer: torch.optim.Optimizer,
    memory_state: ModelRecurrentState | None,
    *,
    device: torch.device,
    precision: str,
    memory_span: int,
    grad_accum_steps: int,
    grad_clip: float,
    loss_chunk_size: int = 256,
    scaler=None,
) -> tuple[float, ModelRecurrentState]:
    optimizer.zero_grad(set_to_none=True)
    logged_losses = []
    for micro_step in range(grad_accum_steps):
        sync = (
            model.no_sync()
            if isinstance(model, DistributedDataParallel) and micro_step < grad_accum_steps - 1
            else nullcontext()
        )
        with sync:
            losses = []
            for index in range(memory_span):
                batch = move_batch(batcher.next_batch(), device)
                loss, value, memory_state = run_model(
                    model,
                    batch,
                    memory_state=memory_state,
                    precision=precision,
                    grad_enabled=True,
                    synchronize_gradients=index == memory_span - 1,
                    loss_chunk_size=loss_chunk_size,
                )
                losses.append(loss)
                logged_losses.append(value)
            loss = torch.stack(losses).mean() / grad_accum_steps
            (scaler.scale(loss) if scaler is not None else loss).backward()
        memory_state = detach_memory_state(memory_state)
    loss_value = float(torch.stack(logged_losses).mean())
    if not math.isfinite(loss_value):
        raise RuntimeError("Non-finite training loss.")
    if scaler is not None:
        scaler.unscale_(optimizer)
    nn.utils.clip_grad_norm_(model.parameters(), grad_clip, error_if_nonfinite=True)
    if scaler is not None:
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()
    return loss_value, memory_state


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    documents: DocumentStore,
    *,
    device: torch.device,
    precision: str,
    limit: int,
    loss_chunk_size: int = 256,
) -> float:
    model = unwrap_model(model)
    was_training = model.training
    model.eval()
    total, count = torch.zeros((), device=device), 0.0
    try:
        for index in range(min(limit, len(documents))):
            state = None
            for position in range(documents.chunk_count(index)):
                chunk = documents.chunk(index, position)
                batch = move_batch(
                    DocumentBatch(
                        chunk.context[None],
                        chunk.target[None],
                        chunk.loss_mask[None],
                        torch.tensor([position == 0]),
                    ),
                    device,
                )
                _, value, state = run_model(
                    model,
                    batch,
                    memory_state=state,
                    precision=precision,
                    grad_enabled=False,
                    loss_chunk_size=loss_chunk_size,
                    update_memory=position + 1 < documents.chunk_count(index),
                )
                tokens = float(chunk.loss_mask.sum())
                total += value * tokens
                count += tokens
    finally:
        model.train(was_training)
    if count == 0:
        raise ValueError("Evaluation documents contain no target tokens.")
    return float(total / count)


def model_config(args, vocab_size: int) -> dict:
    return dict(
        vocab_size=vocab_size,
        dim=args.dim,
        max_seq_len=args.seq_len,
        context_layers=args.context_layers,
        inference_stages=args.inference_stages,
        heads=args.heads,
        ff_dim=args.ff_dim,
        dropout=args.dropout,
        memory_slots=tuple(args.memory_slots),
        memory_dims=tuple(args.memory_dims) if args.memory_dims else None,
        memory_update_rates=tuple(args.memory_update_rates),
        share_inference_weights=args.share_inference_weights,
    )


def training_config(args) -> dict:
    return {
        name: getattr(args, name)
        for name in (
            "batch_size",
            "memory_span",
            "grad_accum_steps",
            "learning_rate",
            "weight_decay",
            "grad_clip",
            "precision",
            "seed",
            "train_fraction",
        )
    }


def build_query_memory_model(args, *, vocab_size: int) -> CausalMemoryLM:
    return CausalMemoryLM(**model_config(args, vocab_size))


def load_corpus(args) -> tuple[DocumentStore, int]:
    if args.pretokenized_dir:
        collection = load_flat_pretokenized_directory(
            Path(args.pretokenized_dir), max_loaded_shards=args.max_loaded_shards
        )
        if any(shard.seq_len != args.seq_len for shard in collection.shards):
            raise ValueError("--seq-len must match the pretokenized shards.")
        return DocumentStore(collection), collection.vocab_size
    if args.pretokenized_path:
        bundle = load_pretokenized_bundle(Path(args.pretokenized_path))
        documents = bundle["documents"]
        if any(chunk.context.numel() != args.seq_len for doc in documents for chunk in doc.chunks):
            raise ValueError("--seq-len must match the pretokenized cache.")
        return DocumentStore(documents), int(bundle["vocab_size"])
    documents = load_serialized_documents(
        text_file=args.text_file,
        text_sources=(),
        jsonl_sources=tuple(args.jsonl_source),
        hf_dataset=None,
        hf_config=None,
        hf_split="train",
        hf_text_key="text",
        hf_streaming=False,
        max_samples=args.max_documents,
    )
    if not documents:
        raise ValueError("No nonempty training documents found.")
    cached = args.tokenizer == "byte_bpe" and byte_bpe_tokenizer_cache_exists(
        tokenizer_prefix=args.tokenizer_prefix, vocab_size=args.vocab_size
    )
    text = "" if cached else build_training_text(documents, tokenizer_label=args.tokenizer)
    vocab, label, _ = build_tokenizer(
        text,
        text_path=None,
        tokenizer=args.tokenizer,
        subword_vocab_size=args.vocab_size,
        tokenizer_prefix=args.tokenizer_prefix,
        user_defined_symbols=CAUSAL_DOC_SPECIAL_TOKENS,
        hf_tokenizer_model=args.hf_tokenizer_model,
    )
    tokenized = tokenize_documents(
        documents,
        vocab=vocab,
        seq_len=args.seq_len,
        special_token_ids=build_special_token_id_map(vocab, tokenizer_label=label),
        workers=0,
        tokenizer_label=label,
    )
    return DocumentStore(tokenized), int(vocab.size)


def split_corpus(documents: DocumentStore, fraction: float, seed: int) -> tuple[DocumentStore, DocumentStore]:
    if len(documents) == 1:
        count = documents.chunk_count(0)
        if count < 2:
            raise ValueError("Provide at least two documents or one document with two chunks for validation.")
        boundary = min(count - 1, max(1, int(count * fraction)))
        chunks = tuple(documents.chunk(0, i) for i in range(count))
        train = TokenizedDocument("text", "single-document/train", chunks[:boundary], 0)
        val = TokenizedDocument("text", "single-document/validation", chunks[boundary:], 0)
        return DocumentStore([train]), DocumentStore([val])
    order = list(range(len(documents)))
    random.Random(seed).shuffle(order)
    boundary = min(len(order) - 1, max(1, int(len(order) * fraction)))
    return documents.subset(order[:boundary]), documents.subset(order[boundary:])


def corpus_fingerprint(args) -> str:
    paths = []
    sources = [args.text_file, args.pretokenized_path, *args.jsonl_source]
    if args.pretokenized_dir:
        sources.append(str(Path(args.pretokenized_dir) / "*.pt"))
    for source in filter(None, sources):
        for path in sorted(glob.glob(source, recursive=True)):
            p = Path(path)
            stat = p.stat()
            paths.append((str(p.resolve()), stat.st_size, stat.st_mtime_ns))
    if args.tokenizer_prefix and not (args.pretokenized_dir or args.pretokenized_path):
        for suffix in ("-vocab.json", "-merges.txt"):
            p = Path(args.tokenizer_prefix + suffix)
            if p.exists():
                stat = p.stat()
                paths.append((str(p.resolve()), stat.st_size, stat.st_mtime_ns))
    identity = dict(
        files=paths,
        max_documents=args.max_documents,
        tokenizer=args.tokenizer,
        hf_tokenizer_model=args.hf_tokenizer_model,
    )
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def rank_checkpoint_path(path: Path, rank: int) -> Path:
    return path if rank == 0 else path.with_name(f"{path.stem}.rank{rank}{path.suffix}")


def save_checkpoint(
    path: Path,
    *,
    model,
    optimizer,
    batcher,
    memory_state,
    step,
    config: dict,
    train_config: dict,
    fingerprint: str,
    rank: int,
    world_size: int,
    scaler=None,
) -> None:
    payload = dict(
        format_version=1,
        architecture="jakal-net-v2.3",
        model_config=config,
        training_config=train_config,
        fingerprint=fingerprint,
        model=unwrap_model(model).state_dict(),
        optimizer=optimizer.state_dict(),
        step=step,
        batcher=batcher.state_dict(),
        rank=rank,
        world_size=world_size,
        memory=tuple(s.detach().cpu() for s in memory_state.memory_state),
        python_rng=random.getstate(),
        torch_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        scaler=scaler.state_dict() if scaler is not None else None,
    )
    path = rank_checkpoint_path(path, rank)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def restore_checkpoint(
    path: Path,
    *,
    model,
    optimizer,
    batcher,
    config: dict,
    train_config: dict,
    fingerprint: str,
    device: torch.device,
    rank: int,
    world_size: int,
    scaler=None,
) -> tuple[int, ModelRecurrentState]:
    checkpoint = torch.load(rank_checkpoint_path(path, rank), map_location="cpu", weights_only=True)
    if checkpoint.get("architecture") != "jakal-net-v2.3" or checkpoint.get("format_version") != 1:
        raise ValueError("Unsupported checkpoint. Use a checkpoint from the simplified V2.3 trainer.")
    for name, value in dict(
        model_config=config,
        training_config=train_config,
        fingerprint=fingerprint,
        rank=rank,
        world_size=world_size,
    ).items():
        if checkpoint[name] != value:
            raise ValueError(
                f"Checkpoint {name} differs; resume with the same model, data and training configuration."
            )
    unwrap_model(model).load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    batcher.load_state_dict(checkpoint["batcher"])
    if scaler is not None:
        scaler.load_state_dict(checkpoint["scaler"])
    random.setstate(checkpoint["python_rng"])
    torch.set_rng_state(checkpoint["torch_rng"])
    if device.type == "cuda" and checkpoint["cuda_rng"] is not None:
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
    return checkpoint["step"], ModelRecurrentState(tuple(s.to(device) for s in checkpoint["memory"]))


def parse_args(argv: Sequence[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    data = parser.add_argument_group("Data")
    data.add_argument("--text-file")
    data.add_argument("--jsonl-source", action="append", default=[])
    data.add_argument("--pretokenized-path")
    data.add_argument("--pretokenized-dir")
    data.add_argument("--max-loaded-shards", type=int, default=2)
    data.add_argument("--max-documents", type=int)
    data.add_argument("--tokenizer", choices=("byte_bpe", "hf_auto"), default="byte_bpe")
    data.add_argument("--tokenizer-prefix")
    data.add_argument("--hf-tokenizer-model")
    data.add_argument("--vocab-size", type=int, default=16384)
    data.add_argument("--train-fraction", type=float, default=0.9)
    model = parser.add_argument_group("V2.3 model")
    model.add_argument("--seq-len", type=int, default=512)
    model.add_argument("--dim", type=int, default=256)
    model.add_argument("--context-layers", type=int, default=2)
    model.add_argument("--inference-stages", type=int, default=4)
    model.add_argument("--heads", type=int, default=4)
    model.add_argument("--ff-dim", type=int, default=768)
    model.add_argument("--dropout", type=float, default=0.0)
    model.add_argument("--memory-slots", type=int, nargs="+", default=[256, 64, 16])
    model.add_argument("--memory-dims", type=int, nargs="+")
    model.add_argument("--memory-update-rates", type=float, nargs="+", default=[0.5, 0.1, 0.01])
    model.add_argument("--share-inference-weights", action="store_true")
    train = parser.add_argument_group("Fixed training configuration")
    train.add_argument(
        "--steps", type=int, default=1000, help="Total optimizer steps, including restored steps."
    )
    train.add_argument("--batch-size", type=int, default=4)
    train.add_argument(
        "--memory-span", type=int, default=2, help="Connected chronological chunks per backward (>=2)."
    )
    train.add_argument("--grad-accum-steps", type=int, default=1)
    train.add_argument(
        "--loss-chunk-size",
        type=int,
        default=256,
        help="Token positions per recomputed vocabulary-logit block.",
    )
    train.add_argument("--learning-rate", type=float, default=3e-4)
    train.add_argument("--weight-decay", type=float, default=0.01)
    train.add_argument("--grad-clip", type=float, default=1.0)
    train.add_argument("--device", default="auto")
    train.add_argument("--precision", choices=("fp32", "bf16", "fp16"), default="fp32")
    train.add_argument("--seed", type=int, default=1337)
    output = parser.add_argument_group("Evaluation and checkpoints")
    output.add_argument("--output-dir", default="artifacts/training_runs/v2_3")
    output.add_argument("--resume")
    output.add_argument("--eval-interval", type=int, default=100)
    output.add_argument("--eval-documents", type=int, default=8)
    output.add_argument("--checkpoint-interval", type=int, default=100)
    output.add_argument("--tensorboard", action="store_true")
    args = parser.parse_args(argv)
    if args.memory_span < 2:
        parser.error("--memory-span must be >=2 so memory writers receive a learning signal.")
    if any(
        getattr(args, name) <= 0
        for name in (
            "steps",
            "batch_size",
            "grad_accum_steps",
            "eval_interval",
            "eval_documents",
            "checkpoint_interval",
            "max_loaded_shards",
            "grad_clip",
            "learning_rate",
            "loss_chunk_size",
        )
    ):
        parser.error(
            "Step counts, batch size, intervals, cache limit, clipping and learning rate must be positive."
        )
    if not 0 < args.train_fraction < 1 or args.weight_decay < 0:
        parser.error("--train-fraction must be in (0,1) and --weight-decay must be nonnegative.")
    if (
        sum(
            bool(x)
            for x in (args.pretokenized_path, args.pretokenized_dir, args.text_file or args.jsonl_source)
        )
        > 1
    ):
        parser.error(
            "Use raw text/JSONL, --pretokenized-path, or --pretokenized-dir as one data source mode."
        )
    if (
        args.tokenizer == "hf_auto"
        and not args.hf_tokenizer_model
        and not (args.pretokenized_path or args.pretokenized_dir)
    ):
        parser.error("--hf-tokenizer-model is required for raw data with --tokenizer hf_auto.")
    return args


def main() -> None:
    args = parse_args()
    if not args.resume and any(
        (Path(args.output_dir) / name).exists() for name in ("last.pt", "history.jsonl")
    ):
        raise ValueError("Output directory contains an existing run; use --resume or a new --output-dir.")
    rank, world_size = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    device = resolve_device(args.device)
    if world_size > 1:
        if device.type == "cuda":
            device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
            torch.cuda.set_device(device)
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    writer = None
    try:
        if args.precision == "fp16" and device.type != "cuda":
            raise ValueError("fp16 training requires CUDA; use fp32 or bf16 on CPU.")
        if args.precision == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
            raise ValueError("This CUDA device does not support bf16.")
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        documents, vocab_size = load_corpus(args)
        train, val = split_corpus(documents, args.train_fraction, args.seed)
        fingerprint = corpus_fingerprint(args)
        if len(train) < world_size:
            raise ValueError("Provide at least one training document per distributed rank.")
        if world_size > 1:
            train = train.subset(list(range(rank, len(train), world_size)))
        batcher = DocumentBatcher(train, args.batch_size, args.seed + rank)
        config, train_config = model_config(args, vocab_size), training_config(args)
        model = CausalMemoryLM(**config).to(device)
        if world_size > 1:
            model = wrap_distributed_model(model, device=device)
        torch.manual_seed(args.seed + rank)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.learning_rate,
            weight_decay=args.weight_decay,
            fused=device.type == "cuda",
        )
        scaler = torch.cuda.amp.GradScaler() if args.precision == "fp16" else None
        start, state = 0, None
        if args.resume:
            start, state = restore_checkpoint(
                Path(args.resume),
                model=model,
                optimizer=optimizer,
                batcher=batcher,
                config=config,
                train_config=train_config,
                fingerprint=fingerprint,
                device=device,
                rank=rank,
                world_size=world_size,
                scaler=scaler,
            )
        if start >= args.steps:
            raise ValueError("--steps must exceed the checkpoint's completed optimizer steps.")
        output = Path(args.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        if rank == 0:
            (output / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
            if args.tensorboard:
                from torch.utils.tensorboard import SummaryWriter

                writer = SummaryWriter(str(output / "tensorboard"))
            print(
                f"Jakal-Net V2.3 | device={device} | params={sum(p.numel() for p in model.parameters()):,} | "
                f"steps={start}->{args.steps} | batch={args.batch_size} | memory_span={args.memory_span} | "
                f"AdamW lr={args.learning_rate:g}",
                flush=True,
            )
        model.train()
        started = time.monotonic()
        for step in range(start + 1, args.steps + 1):
            loss, state = train_step(
                model,
                batcher,
                optimizer,
                state,
                device=device,
                precision=args.precision,
                memory_span=args.memory_span,
                grad_accum_steps=args.grad_accum_steps,
                grad_clip=args.grad_clip,
                loss_chunk_size=args.loss_chunk_size,
                scaler=scaler,
            )
            record = dict(step=step, train_loss=loss, learning_rate=args.learning_rate)
            if world_size > 1:
                value = torch.tensor(loss, device=device)
                dist.all_reduce(value)
                record["train_loss"] = float(value / world_size)
            if step % args.eval_interval == 0 or step == args.steps:
                if world_size > 1:
                    dist.barrier()
                if rank == 0:
                    record["val_loss"] = evaluate(
                        model,
                        val,
                        device=device,
                        precision=args.precision,
                        limit=args.eval_documents,
                        loss_chunk_size=args.loss_chunk_size,
                    )
                    record["val_ppl"] = math.exp(min(20.0, record["val_loss"]))
                if world_size > 1:
                    dist.barrier()
            if rank == 0:
                with (output / "history.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record) + "\n")
                if writer is not None:
                    for name, value in record.items():
                        if name != "step":
                            writer.add_scalar(name, value, step)
                if step == start + 1 or step % 10 == 0 or "val_loss" in record:
                    print(json.dumps(record) + f" | elapsed={time.monotonic() - started:.1f}s", flush=True)
            if step % args.checkpoint_interval == 0 or step == args.steps:
                save_checkpoint(
                    output / "last.pt",
                    model=model,
                    optimizer=optimizer,
                    batcher=batcher,
                    memory_state=state,
                    step=step,
                    config=config,
                    train_config=train_config,
                    fingerprint=fingerprint,
                    rank=rank,
                    world_size=world_size,
                    scaler=scaler,
                )
    finally:
        if writer is not None:
            writer.close()
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
