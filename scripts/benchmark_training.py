"""Measure a fixed synthetic V2.3 training workload; does not tune configurations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import torch

try:
    import resource
except ImportError:
    resource = None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--vocab-size", type=int, default=16384)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.source_root / "scripts"))
    sys.path.insert(0, str(args.source_root / "src"))
    from jakal_net import JakalNet, resolve_device
    from train_causal_memory_lm import DocumentBatcher, train_step
    from training_data import DocumentChunk, DocumentStore, TokenizedDocument

    torch.set_num_threads(args.threads)
    torch.manual_seed(37)
    device = resolve_device(args.device)
    model = JakalNet(
        vocab_size=args.vocab_size,
        dim=args.dim,
        heads=4,
        max_seq_len=args.seq_len,
        ff_dim=args.dim * 3,
        memory_slots=(128, 32, 8),
    ).to(device)
    documents = []
    for index in range(8):
        ids = torch.randint(args.vocab_size, (64, args.seq_len + 1))
        chunks = tuple(
            DocumentChunk(x[:-1], x[1:], torch.ones(args.seq_len), i > 0) for i, x in enumerate(ids)
        )
        documents.append(TokenizedDocument("text", f"synthetic-{index}", chunks, ids.numel()))
    batcher = DocumentBatcher(DocumentStore(documents), args.batch_size, 37)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=device.type == "cuda")
    options = dict(device=device, precision=args.precision, memory_span=2, grad_accum_steps=1, grad_clip=1.0)
    state = None

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    for _ in range(args.warmup):
        _, state = train_step(model, batcher, optimizer, state, **options)
    synchronize()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    for _ in range(args.steps):
        loss, state = train_step(model, batcher, optimizer, state, **options)
    synchronize()
    duration = time.perf_counter() - started
    peak_rss = (
        (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024))
        if resource
        else None
    )
    peak_cuda = torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else None
    # Count unique tensor storages retained by autograd, excluding parameters.
    parameter_storages = {p.untyped_storage().data_ptr() for p in model.parameters()}
    saved = {}

    def pack(tensor):
        storage = tensor.untyped_storage()
        if storage.data_ptr() not in parameter_storages:
            saved[(str(tensor.device), storage.data_ptr())] = storage.nbytes()
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        _, state = train_step(model, batcher, optimizer, state, **options)
    result = dict(
        torch=torch.__version__,
        device=str(device),
        threads=args.threads,
        vocab_size=args.vocab_size,
        dim=args.dim,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        memory_slots=[128, 32, 8],
        context_layers=2,
        inference_stages=4,
        memory_span=2,
        precision=args.precision,
        steps=args.steps,
        seconds_per_step=duration / args.steps,
        tokens_per_second=args.steps * args.batch_size * args.seq_len * 2 / duration,
        peak_rss_mib=peak_rss,
        unique_saved_storage_mib=sum(saved.values()) / 1024**2,
        peak_cuda_allocated_mib=peak_cuda,
        loss=loss,
    )
    print(json.dumps(result, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
