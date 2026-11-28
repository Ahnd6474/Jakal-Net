"""Corpus parsing, tokenization and flat-v2 caches, independent of training."""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
import json
import os
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence
from uuid import uuid4
import torch
from torch.nn import functional as F
from corpus_utils import _expand_sources, _load_hf_dataset_texts, write_json
from tokenizer_utils import (
    ASSISTANT_TOKEN,
    ByteBPEVocab,
    EOS_TOKEN,
    HFTokenizerVocab,
    PAD_TOKEN,
    USER_TOKEN,
    _encode_byte_bpe_text_batch_worker,
    _encode_hf_text_batch_worker,
    _chat_stream_from_record,
    _init_byte_bpe_encode_worker,
    _init_hf_encode_worker,
    _iter_nonempty_text_chunks,
    _message_content,
    _message_role,
    _text_from_record_keys,
    encode_text_in_chunks,
    resolve_tokenizer_prefix,
)

BOS_TOKEN = "<|bos|>"


TEXT_TOKEN = "<|text|>"


CODE_TOKEN = "<|code|>"


MATH_TOKEN = "<|math|>"


CONT_TOKEN = "<|cont|>"


DIALOGUE_TOKEN = "<|dialogue|>"


INSTRUCTION_TOKEN = "<|instruction|>"


RESPONSE_TOKEN = "<|response|>"


EOT_TOKEN = "<|eot|>"


CAUSAL_DOC_SPECIAL_TOKENS = (
    BOS_TOKEN,
    EOS_TOKEN,
    PAD_TOKEN,
    TEXT_TOKEN,
    CODE_TOKEN,
    MATH_TOKEN,
    CONT_TOKEN,
    DIALOGUE_TOKEN,
    INSTRUCTION_TOKEN,
    RESPONSE_TOKEN,
    USER_TOKEN,
    ASSISTANT_TOKEN,
    EOT_TOKEN,
)


MODE_TOKEN_BY_KIND = {
    "text": TEXT_TOKEN,
    "code": CODE_TOKEN,
    "math": MATH_TOKEN,
    "dialogue": DIALOGUE_TOKEN,
    "instruction": INSTRUCTION_TOKEN,
}


CODE_SUFFIXES = {
    ".c",
    ".cc",
    ".cpp",
    ".cs",
    ".cu",
    ".go",
    ".h",
    ".hpp",
    ".java",
    ".js",
    ".json",
    ".kt",
    ".m",
    ".mdx",
    ".php",
    ".py",
    ".rb",
    ".rs",
    ".scala",
    ".sh",
    ".sql",
    ".swift",
    ".toml",
    ".ts",
    ".tsx",
    ".yaml",
    ".yml",
}


@dataclass(frozen=True, slots=True)
class SerializedDocument:
    kind: str
    source: str
    body: str
    loss_mode: str = "all"


@dataclass(frozen=True, slots=True)
class TokenizedDocument:
    kind: str
    source: str
    chunks: tuple["DocumentChunk", ...]
    token_count: int


@dataclass(frozen=True, slots=True)
class DocumentChunk:
    context: torch.Tensor
    target: torch.Tensor
    loss_mask: torch.Tensor
    is_continuation: bool


@dataclass(frozen=True, slots=True)
class DocumentBatch:
    context: torch.Tensor
    target: torch.Tensor
    loss_mask: torch.Tensor
    reset_mask: torch.Tensor


@dataclass(frozen=True, slots=True)
class FlatDocumentRef:
    shard_index: int
    document_index: int


@dataclass(slots=True)
class FlatPretokenizedShard:
    path: Path
    kind: tuple[str, ...]
    source: tuple[str, ...]
    token_count: torch.Tensor
    document_chunk_offsets: torch.Tensor
    chunk_token_offsets: torch.Tensor
    context_flat: torch.Tensor | None
    loss_mask_flat: torch.Tensor | None
    is_continuation: torch.Tensor | None
    seq_len: int
    pad_token_id: int
    eos_token_id: int
    cont_token_id: int
    special_token_ids: dict[str, int]
    vocab_size: int
    tokenizer_label: str | None
    tokenizer_model_path: str | None
    corpus_info: dict[str, Any]
    _load_lock: threading.RLock = field(default_factory=threading.RLock, repr=False, compare=False)
    _loaded: bool = False

    @property
    def num_documents(self) -> int:
        return len(self.kind)

    def document_chunk_range(self, document_index: int) -> tuple[int, int]:
        start = int(self.document_chunk_offsets[document_index].item())
        end = int(self.document_chunk_offsets[document_index + 1].item())
        return start, end

    def chunk_count(self, document_index: int) -> int:
        start, end = self.document_chunk_range(document_index)
        return end - start

    def build_chunk_tensors(
        self,
        chunk_index: int,
        *,
        document_index: int,
        is_last_chunk: bool,
        loss_mode: str = "default",
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]:
        with self._load_lock:
            if self.context_flat is None or self.loss_mask_flat is None or self.is_continuation is None:
                self.ensure_loaded()
            if self.context_flat is None or self.loss_mask_flat is None or self.is_continuation is None:
                raise RuntimeError(f"Shard tensors are unavailable: {self.path}")
            token_start = int(self.chunk_token_offsets[chunk_index].item())
            token_end = int(self.chunk_token_offsets[chunk_index + 1].item())
            active_context = self.context_flat[token_start:token_end]
            active_length = int(active_context.shape[0])
            context = torch.full((self.seq_len,), self.pad_token_id, dtype=torch.long)
            if active_length > 0:
                context[:active_length] = active_context.to(dtype=torch.long)
            target = torch.full((self.seq_len,), self.pad_token_id, dtype=torch.long)
            if active_length > 1:
                target[: active_length - 1] = active_context[1:].to(dtype=torch.long)
            if active_length > 0:
                target[active_length - 1] = self.eos_token_id if is_last_chunk else self.cont_token_id
            loss_mask = torch.zeros(self.seq_len, dtype=torch.float32)
            document_kind = self.kind[document_index].lower()
            if active_length > 0:
                if loss_mode == "full":
                    loss_mask[:active_length] = 1.0
                elif (
                    document_kind in {"dialogue", "instruction"}
                    and active_length > 2
                    and int(self.special_token_ids.get("assistant", -1)) >= 0
                    and int(self.special_token_ids.get("eot", -1)) >= 0
                ):
                    content_ids = active_context[2:].to(dtype=torch.long)
                    content_visibility = _content_target_visibility(
                        content_ids,
                        loss_mode="assistant_only",
                        special_token_ids=self.special_token_ids,
                    )
                    loss_mask[1 : 1 + content_visibility.shape[0]] = content_visibility.to(
                        dtype=torch.float32
                    )
                else:
                    loss_mask[:active_length] = self.loss_mask_flat[token_start:token_end].to(
                        dtype=torch.float32
                    )
            return context, target, loss_mask, bool(self.is_continuation[chunk_index].item())

    def ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._load_lock:
            if self._loaded:
                return
            bundle = torch.load(self.path, map_location="cpu", weights_only=True)
            if not isinstance(bundle, dict):
                raise ValueError(f"Invalid pretokenized shard payload: {self.path}")
            _validate_flat_bundle_payload(bundle, path=self.path)
            chunk_meta = bundle["chunks"]
            self.context_flat = chunk_meta["context_flat"].detach().cpu().to(dtype=torch.long)
            self.loss_mask_flat = chunk_meta["loss_mask_flat"].detach().cpu()
            self.is_continuation = chunk_meta["is_continuation"].detach().cpu().to(dtype=torch.bool)
            self._loaded = True

    def unload(self) -> None:
        with self._load_lock:
            self.context_flat = None
            self.loss_mask_flat = None
            self.is_continuation = None
            self._loaded = False


@dataclass(slots=True)
class FlatPretokenizedDirectory:
    shards: tuple[FlatPretokenizedShard, ...]
    document_refs: tuple[FlatDocumentRef, ...]
    vocab_size: int
    tokenizer_label: str | None
    tokenizer_model_path: str | None
    corpus_info: dict[str, Any]
    max_loaded_shards: int = 0
    _cache_lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)
    _loaded_shard_lru: OrderedDict[int, None] = field(default_factory=OrderedDict, repr=False, compare=False)

    def get_shard(self, shard_index: int) -> FlatPretokenizedShard:
        shard = self.shards[shard_index]
        shard.ensure_loaded()
        max_loaded_shards = max(0, int(self.max_loaded_shards))
        if max_loaded_shards <= 0:
            return shard
        evicted: list[FlatPretokenizedShard] = []
        with self._cache_lock:
            self._loaded_shard_lru.pop(shard_index, None)
            self._loaded_shard_lru[shard_index] = None
            while len(self._loaded_shard_lru) > max_loaded_shards:
                evicted_index, _ = self._loaded_shard_lru.popitem(last=False)
                if evicted_index == shard_index:
                    self._loaded_shard_lru[shard_index] = None
                    break
                evicted.append(self.shards[evicted_index])
        for evicted_shard in evicted:
            evicted_shard.unload()
        return shard


_DISPLAY_MATH_PATTERN = re.compile(r"(?s)\$\$.*?\$\$")


_INLINE_DOLLAR_MATH_PATTERN = re.compile(r"(?s)(?<!\$)\$(?!\$)(?:\\.|[^$\\\n])+\$(?!\$)")


_BRACKET_MATH_PATTERN = re.compile(r"(?s)\\\[.*?\\\]")


_INLINE_PAREN_MATH_PATTERN = re.compile(r"(?s)\\\(.*?\\\)")


_MATH_ENV_PATTERN = re.compile(
    r"(?s)\\begin\{(?P<env>equation\*?|align\*?|gather\*?|multline\*?)\}.*?\\end\{(?P=env)\}"
)


_EXECUTE_BLOCK_PATTERN = re.compile(r"(?s)<execute>.*?</execute>")


_CODE_FENCE_PATTERN = re.compile(
    r"(?ms)(?:(?<=\A)|(?<=\n))(?P<fence>`{3,}|~{3,})[^\n]*\n.*?(?:\n(?P=fence)[ \t]*(?=\n|$)|\Z)"
)


def _coerce_text(value: object) -> str | None:
    if isinstance(value, str):
        return value
    return None


def _segment_token(kind: str) -> str:
    if kind not in MODE_TOKEN_BY_KIND:
        raise ValueError(f"Unsupported segment kind: {kind!r}")
    return MODE_TOKEN_BY_KIND[kind]


def _merge_segment_records(segments: Sequence[dict[str, str]]) -> list[dict[str, str]]:
    merged: list[dict[str, str]] = []
    for segment in segments:
        kind = segment["kind"]
        text = segment["text"]
        if not text:
            continue
        if merged and merged[-1]["kind"] == kind:
            merged[-1]["text"] += text
        else:
            merged.append({"kind": kind, "text": text})
    return merged


def _segment_message_content_exact(content: str) -> list[dict[str, str]]:
    segments: list[dict[str, str]] = []
    cursor = 0
    patterns = (
        ("code", _CODE_FENCE_PATTERN),
        ("code", _EXECUTE_BLOCK_PATTERN),
        ("math", _DISPLAY_MATH_PATTERN),
        ("math", _INLINE_DOLLAR_MATH_PATTERN),
        ("math", _BRACKET_MATH_PATTERN),
        ("math", _INLINE_PAREN_MATH_PATTERN),
        ("math", _MATH_ENV_PATTERN),
    )
    while cursor < len(content):
        best_kind: str | None = None
        best_match: re.Match[str] | None = None
        for kind, pattern in patterns:
            match = pattern.search(content, cursor)
            if match is None:
                continue
            if best_match is None or match.start() < best_match.start():
                best_kind = kind
                best_match = match
        if best_match is None:
            tail = content[cursor:]
            if tail:
                segments.append({"kind": "text", "text": tail})
            break
        if best_match.start() > cursor:
            segments.append({"kind": "text", "text": content[cursor : best_match.start()]})
        assert best_kind is not None
        segments.append({"kind": best_kind, "text": best_match.group(0)})
        cursor = best_match.end()
    return _merge_segment_records(segments)


def _normalize_segment_records(segments: Sequence[object]) -> list[dict[str, str]]:
    normalized: list[dict[str, str]] = []
    for segment in segments:
        if not isinstance(segment, dict):
            continue
        kind_value = segment.get("kind")
        text_value = _coerce_text(segment.get("text"))
        if text_value is None:
            continue
        kind = str(kind_value).strip().lower() if isinstance(kind_value, str) else "text"
        if kind not in MODE_TOKEN_BY_KIND:
            kind = "text"
        normalized.append({"kind": kind, "text": text_value})
    return _merge_segment_records(normalized)


def _serialize_segments(segments: Sequence[dict[str, str]]) -> str | None:
    parts: list[str] = []
    for segment in segments:
        text = segment["text"]
        if not text.strip():
            continue
        parts.append(f"{_segment_token(segment['kind'])}\n{text}")
    if not parts:
        return None
    return "\n".join(parts)


def _message_segments(message: dict[str, Any]) -> list[dict[str, str]]:
    segments = message.get("segments")
    if isinstance(segments, list):
        normalized = _normalize_segment_records(segments)
        if normalized:
            return normalized
    content = _message_content(message)
    if not content:
        return []
    return _segment_message_content_exact(content)


def _content_target_visibility(
    content_ids: torch.Tensor,
    *,
    loss_mode: str,
    special_token_ids: dict[str, int],
) -> torch.Tensor:
    content_ids = content_ids.detach().to(dtype=torch.long)
    if loss_mode == "all":
        return torch.ones(content_ids.shape[0], dtype=torch.float32, device=content_ids.device)
    if loss_mode != "assistant_only":
        raise ValueError(f"Unsupported loss_mode: {loss_mode!r}")
    assistant_start_mask = (content_ids == int(special_token_ids["assistant"])) | (
        content_ids == int(special_token_ids["response"])
    )
    assistant_stop_mask = content_ids == int(special_token_ids["eot"])
    visibility = torch.zeros(content_ids.shape[0], dtype=torch.float32, device=content_ids.device)
    start_positions = torch.nonzero(assistant_start_mask, as_tuple=False).flatten().tolist()
    stop_positions = torch.nonzero(assistant_stop_mask, as_tuple=False).flatten().tolist()
    for start_index in start_positions:
        stop_index = content_ids.shape[0] - 1
        for candidate in stop_positions:
            if candidate >= start_index:
                stop_index = candidate
                break
        visibility[start_index : stop_index + 1] = 1.0
    return visibility


def _tokenize_document_payload_batch_worker(
    payloads: Sequence[tuple[str, str, str]],
) -> list[tuple[str, str, list[int]]]:
    encoded_payloads: list[tuple[str, str, list[int]]] = []
    for kind, source, body in payloads:
        token_ids: list[int] = []
        chunks = list(_iter_nonempty_text_chunks(body, chunk_chars=8_000_000))
        if chunks:
            for encoded_chunk in _encode_byte_bpe_text_batch_worker(chunks):
                token_ids.extend(encoded_chunk)
        encoded_payloads.append((kind, source, token_ids))
    return encoded_payloads


def _is_probably_code(text: str, *, source: str = "") -> bool:
    lower_source = source.lower()
    if any(lower_source.endswith(suffix) for suffix in CODE_SUFFIXES):
        return True
    hints = (
        "def ",
        "class ",
        "import ",
        "#include",
        "public static",
        "fn ",
        "let ",
        "const ",
        "return ",
        "SELECT ",
        "{",
        "};",
    )
    hit_count = sum(1 for hint in hints if hint in text)
    return hit_count >= 2


def _normalize_dialogue_body(messages: Sequence[dict[str, Any]]) -> str | None:
    parts: list[str] = []
    for message in messages:
        role = _message_role(message)
        segments = _message_segments(message)
        serialized_segments = _serialize_segments(segments)
        if serialized_segments is None:
            continue
        if role == "user":
            parts.append(f"{USER_TOKEN}\n{serialized_segments}\n{EOT_TOKEN}")
        elif role == "assistant":
            parts.append(f"{ASSISTANT_TOKEN}\n{serialized_segments}\n{EOT_TOKEN}")
        elif role in {"system", "developer"}:
            parts.append(f"{INSTRUCTION_TOKEN}\n{serialized_segments}\n{EOT_TOKEN}")
    if not parts:
        return None
    return "\n".join(parts)


def _record_source(record: dict[str, Any], *, fallback: str) -> str:
    value = record.get("source")
    if isinstance(value, str) and value.strip():
        source = value.strip()
        return source if source == fallback else f"{source} ({fallback})"
    return fallback


def _record_kind(record: dict[str, Any], *, text: str, source: str) -> str:
    value = record.get("kind")
    if isinstance(value, str):
        kind = value.strip().lower()
        if kind in MODE_TOKEN_BY_KIND:
            return kind
        if kind in {"mixed", "wiki"}:
            return "text"
    return "code" if _is_probably_code(text, source=source) else "text"


def _record_to_document(record: Any, *, source: str) -> SerializedDocument | None:
    if isinstance(record, str):
        text = record.strip()
        if not text:
            return None
        return SerializedDocument(
            kind="code" if _is_probably_code(text, source=source) else "text",
            source=source,
            body=text,
            loss_mode="all",
        )
    if not isinstance(record, dict):
        return None

    record_source = _record_source(record, fallback=source)
    messages = record.get("messages") or record.get("conversations")
    if isinstance(messages, list):
        normalized = [message for message in messages if isinstance(message, dict)]
        dialogue_body = _normalize_dialogue_body(normalized)
        if dialogue_body:
            return SerializedDocument(
                kind="dialogue", source=record_source, body=dialogue_body, loss_mode="assistant_only"
            )

    prompt = None
    for key in ("prompt", "instruction", "question", "input"):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            prompt = value.strip()
            break
    response = None
    for key in ("response", "output", "answer", "completion"):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            response = value.strip()
            break
    if prompt and response:
        return SerializedDocument(
            kind="instruction",
            source=record_source,
            body=f"{TEXT_TOKEN}\n{prompt}\n{RESPONSE_TOKEN}\n{TEXT_TOKEN}\n{response}",
            loss_mode="assistant_only",
        )

    segments = record.get("segments")
    if isinstance(segments, list):
        serialized_segments = _serialize_segments(_normalize_segment_records(segments))
        if serialized_segments is not None:
            top_kind = str(record.get("kind") or "text").strip().lower()
            return SerializedDocument(
                kind=top_kind if top_kind in MODE_TOKEN_BY_KIND else "text",
                source=record_source,
                body=serialized_segments,
                loss_mode="assistant_only" if top_kind in {"dialogue", "instruction"} else "all",
            )

    text = _text_from_record_keys(record, ("text", "content", "body", "code", "document"))
    if text is None:
        transcript = _chat_stream_from_record(record)
        if transcript is not None:
            text = transcript.strip()
    if text is None or not text.strip():
        return None
    body = text.strip()
    kind = _record_kind(record, text=body, source=record_source)
    return SerializedDocument(kind=kind, source=record_source, body=body, loss_mode="all")


def load_serialized_documents(
    *,
    text_file: str | None,
    text_sources: Sequence[str],
    jsonl_sources: Sequence[str],
    hf_dataset: str | None,
    hf_config: str | None,
    hf_split: str,
    hf_text_key: str,
    hf_streaming: bool,
    max_samples: int | None,
) -> list[SerializedDocument]:
    documents: list[SerializedDocument] = []
    seen = 0
    for raw_source in ([text_file] if text_file else []) + list(text_sources):
        if raw_source is None:
            continue
        for path in _expand_sources(
            (raw_source,), directory_suffixes=(".txt", ".md", ".py", ".json", ".cpp")
        ):
            text = path.read_text(encoding="utf-8")
            if not text.strip():
                continue
            documents.append(
                SerializedDocument(
                    kind="code" if _is_probably_code(text, source=str(path)) else "text",
                    source=str(path),
                    body=text.strip(),
                    loss_mode="all",
                )
            )
            seen += 1
            if max_samples is not None and seen >= max_samples:
                return documents
    for raw_source in jsonl_sources:
        for path in _expand_sources((raw_source,), directory_suffixes=(".jsonl", ".json")):
            with path.open("r", encoding="utf-8") as handle:
                for line_number, raw_line in enumerate(handle, start=1):
                    line = raw_line.strip().lstrip("\ufeff")
                    if not line:
                        continue
                    document = _record_to_document(
                        json.loads(line),
                        source=f"{path}:{line_number}",
                    )
                    if document is None:
                        continue
                    documents.append(document)
                    seen += 1
                    if max_samples is not None and seen >= max_samples:
                        return documents
    if hf_dataset is not None and (max_samples is None or seen < max_samples):
        remaining = None if max_samples is None else max_samples - seen
        hf_texts = _load_hf_dataset_texts(
            dataset_name=hf_dataset,
            config_name=hf_config,
            split=hf_split,
            text_key=hf_text_key,
            streaming=hf_streaming,
            max_samples=remaining,
        )
        for index, text in enumerate(hf_texts):
            if not text.strip():
                continue
            documents.append(
                SerializedDocument(
                    kind="text", source=f"{hf_dataset}:{index}", body=text.strip(), loss_mode="all"
                )
            )
    if not documents:
        documents.append(
            SerializedDocument(
                kind="text",
                source="default_text",
                body="Jakal-Net causal memory training sample document.",
                loss_mode="all",
            )
        )
    return documents


def render_document_for_tokenizer(document: SerializedDocument) -> str:
    mode_token = MODE_TOKEN_BY_KIND[document.kind]
    return f"{BOS_TOKEN}\n{mode_token}\n{document.body}\n{EOS_TOKEN}"


def render_document_for_hf_tokenizer(document: SerializedDocument) -> str:
    body = document.body
    replacements = {
        f"{USER_TOKEN}\n": "User:\n",
        f"{ASSISTANT_TOKEN}\n": "Assistant:\n",
        f"{INSTRUCTION_TOKEN}\n": "System:\n",
        f"{EOT_TOKEN}": "\n",
        f"{TEXT_TOKEN}\n": "",
        f"{CODE_TOKEN}\n": "Code:\n",
        f"{MATH_TOKEN}\n": "Math:\n",
        f"{DIALOGUE_TOKEN}\n": "Dialogue:\n",
        f"{RESPONSE_TOKEN}\n": "Response:\n",
    }
    rendered = body
    for source, target in replacements.items():
        rendered = rendered.replace(source, target)
    rendered = rendered.strip()
    if document.kind == "dialogue":
        return rendered
    prefix = {
        "code": "Code document:\n",
        "math": "Math document:\n",
        "instruction": "Instruction:\n",
    }.get(document.kind, "")
    return f"{prefix}{rendered}".strip()


def build_training_text(documents: Sequence[SerializedDocument], *, tokenizer_label: str = "byte_bpe") -> str:
    if tokenizer_label == "hf_auto":
        return "\n\n".join(render_document_for_hf_tokenizer(document) for document in documents)
    return "\n\n".join(render_document_for_tokenizer(document) for document in documents)


def byte_bpe_tokenizer_cache_exists(
    *,
    tokenizer_prefix: str | None,
    vocab_size: int,
) -> bool:
    if not tokenizer_prefix:
        return False
    prefix_path = resolve_tokenizer_prefix(
        text="",
        tokenizer="byte_bpe",
        model_type="byte_level",
        vocab_size=vocab_size,
        prefix=tokenizer_prefix,
    )
    vocab_path = prefix_path.parent / f"{prefix_path.name}-vocab.json"
    merges_path = prefix_path.parent / f"{prefix_path.name}-merges.txt"
    return vocab_path.exists() and merges_path.exists()


def _safe_token_id(vocab: object, piece: str, default: int = -1) -> int:
    if not hasattr(vocab, "token_id"):
        return int(default)
    try:
        return int(vocab.token_id(piece))
    except Exception:
        return int(default)


def build_special_token_id_map(vocab: object, *, tokenizer_label: str = "byte_bpe") -> dict[str, int]:
    if tokenizer_label == "hf_auto":
        tokenizer = getattr(vocab, "tokenizer", None)
        bos_piece = getattr(tokenizer, "bos_token", None) if tokenizer is not None else None
        eos_piece = getattr(tokenizer, "eos_token", None) if tokenizer is not None else None
        pad_piece = getattr(tokenizer, "pad_token", None) if tokenizer is not None else None
        bos_id = _safe_token_id(vocab, str(bos_piece), -1) if bos_piece is not None else -1
        eos_id = (
            _safe_token_id(vocab, str(eos_piece), bos_id if bos_id >= 0 else 0)
            if eos_piece is not None
            else (bos_id if bos_id >= 0 else 0)
        )
        pad_id = (
            _safe_token_id(vocab, str(pad_piece), eos_id if eos_id >= 0 else 0)
            if pad_piece is not None
            else (eos_id if eos_id >= 0 else 0)
        )
        return {
            "bos": bos_id if bos_id >= 0 else eos_id,
            "eos": eos_id,
            "pad": pad_id,
            "text": -1,
            "code": -1,
            "math": -1,
            "cont": eos_id,
            "dialogue": -1,
            "instruction": -1,
            "response": -1,
            "user": _safe_token_id(vocab, "<|im_start|>"),
            "assistant": _safe_token_id(vocab, "<|im_start|>"),
            "eot": _safe_token_id(vocab, "<|im_end|>"),
        }
    if not hasattr(vocab, "token_id"):
        raise ValueError("The causal-memory path requires a tokenizer with explicit special-token ids.")
    return {
        "bos": vocab.token_id(BOS_TOKEN),
        "eos": vocab.token_id(EOS_TOKEN),
        "pad": vocab.token_id(PAD_TOKEN),
        "text": vocab.token_id(TEXT_TOKEN),
        "code": vocab.token_id(CODE_TOKEN),
        "math": vocab.token_id(MATH_TOKEN),
        "cont": vocab.token_id(CONT_TOKEN),
        "dialogue": vocab.token_id(DIALOGUE_TOKEN),
        "instruction": vocab.token_id(INSTRUCTION_TOKEN),
        "response": vocab.token_id(RESPONSE_TOKEN),
        "user": vocab.token_id(USER_TOKEN),
        "assistant": vocab.token_id(ASSISTANT_TOKEN),
        "eot": vocab.token_id(EOT_TOKEN),
    }


def make_document_chunks(
    *,
    content_ids: torch.Tensor,
    content_target_visibility: torch.Tensor | None = None,
    mode_token_id: int | None,
    seq_len: int,
    bos_token_id: int,
    cont_token_id: int,
    eos_token_id: int,
    pad_token_id: int,
) -> tuple[DocumentChunk, ...]:
    if seq_len <= 2:
        raise ValueError("seq_len must be larger than 2 to fit boundary tokens.")
    payload_capacity = seq_len - 2
    content_ids = content_ids.detach().cpu().to(dtype=torch.long)
    if content_target_visibility is None:
        content_target_visibility = torch.ones(content_ids.shape[0], dtype=torch.float32)
    else:
        content_target_visibility = content_target_visibility.detach().cpu().to(dtype=torch.float32)
        if content_target_visibility.shape != content_ids.shape:
            raise ValueError("content_target_visibility must have the same shape as content_ids.")
    chunks: list[DocumentChunk] = []
    cursor = 0
    first = True
    first_prefix = [bos_token_id] if bos_token_id >= 0 else []
    continuation_prefix = [cont_token_id] if cont_token_id >= 0 else []
    if mode_token_id is not None and mode_token_id >= 0:
        first_prefix = [*first_prefix, int(mode_token_id)]
        continuation_prefix = [*continuation_prefix, int(mode_token_id)]
    if content_ids.numel() == 0:
        empty_prefix = first_prefix if first_prefix else [eos_token_id]
        context = torch.tensor(empty_prefix, dtype=torch.long)
        target = torch.empty_like(context)
        if context.numel() > 1:
            target[:-1] = context[1:]
        target[-1] = eos_token_id
        loss_mask = torch.zeros(context.shape[0], dtype=torch.float32)
        return (
            DocumentChunk(
                context=F.pad(context, (0, seq_len - context.shape[0]), value=pad_token_id),
                target=F.pad(target, (0, seq_len - target.shape[0]), value=pad_token_id),
                loss_mask=F.pad(loss_mask, (0, seq_len - loss_mask.shape[0]), value=0.0),
                is_continuation=False,
            ),
        )
    while cursor < content_ids.numel():
        prefix = first_prefix if first else continuation_prefix
        take = min(payload_capacity, content_ids.numel() - cursor)
        content_slice = content_ids[cursor : cursor + take]
        content_visibility_slice = content_target_visibility[cursor : cursor + take]
        context = torch.tensor(prefix, dtype=torch.long)
        if content_slice.numel() > 0:
            context = torch.cat((context, content_slice), dim=0)
        target = torch.empty_like(context)
        target[:-1] = context[1:]
        target[-1] = eos_token_id if cursor + take >= content_ids.numel() else cont_token_id
        loss_mask = torch.zeros(target.shape[0], dtype=torch.float32)
        if content_visibility_slice.numel() > 0:
            loss_mask[1 : 1 + content_visibility_slice.shape[0]] = content_visibility_slice
        pad = seq_len - context.shape[0]
        chunks.append(
            DocumentChunk(
                context=F.pad(context, (0, pad), value=pad_token_id),
                target=F.pad(target, (0, pad), value=pad_token_id),
                loss_mask=F.pad(loss_mask, (0, pad), value=0.0),
                is_continuation=not first,
            )
        )
        cursor += take
        first = False
    return tuple(chunks)


def tokenize_documents(
    documents: Sequence[SerializedDocument],
    *,
    vocab: object,
    seq_len: int,
    special_token_ids: dict[str, int],
    workers: int,
    processing_device: torch.device | str | None = None,
    tokenizer_label: str = "byte_bpe",
) -> list[TokenizedDocument]:
    tokenized_documents: list[TokenizedDocument] = []
    mode_token_id_map = {
        "text": special_token_ids["text"],
        "code": special_token_ids["code"],
        "math": special_token_ids["math"],
        "dialogue": special_token_ids["dialogue"],
        "instruction": special_token_ids["instruction"],
    }
    token_total = 0
    chunk_total = 0
    progress_interval = 2_000

    def append_document(
        kind: str, source: str, content_ids: torch.Tensor, *, loss_mode: str, index: int
    ) -> None:
        nonlocal token_total, chunk_total
        if tokenizer_label == "hf_auto":
            target_visibility = torch.ones(content_ids.shape[0], dtype=torch.float32)
        else:
            visibility_input = (
                content_ids.to(device=processing_device, dtype=torch.long)
                if processing_device is not None and content_ids.numel() > 0
                else content_ids
            )
            target_visibility = _content_target_visibility(
                visibility_input,
                loss_mode=loss_mode,
                special_token_ids=special_token_ids,
            )
        chunks = make_document_chunks(
            content_ids=content_ids,
            content_target_visibility=target_visibility,
            mode_token_id=None if tokenizer_label == "hf_auto" else mode_token_id_map[kind],
            seq_len=seq_len,
            bos_token_id=special_token_ids["bos"],
            cont_token_id=special_token_ids["cont"],
            eos_token_id=special_token_ids["eos"],
            pad_token_id=special_token_ids["pad"],
        )
        token_count = int(content_ids.numel())
        token_total += token_count
        chunk_total += len(chunks)
        tokenized_documents.append(
            TokenizedDocument(
                kind=kind,
                source=source,
                chunks=chunks,
                token_count=token_count,
            )
        )
        if index % progress_interval == 0 or index == len(documents):
            avg_chunks = chunk_total / max(1, index)
            avg_tokens = token_total / max(1, index)
            print(
                f"pretokenize_progress | documents={index:,}/{len(documents):,} | chunks={chunk_total:,} | avg_chunks_per_doc={avg_chunks:.2f} | avg_tokens_per_doc={avg_tokens:.1f}",
                flush=True,
            )

    if workers > 1 and isinstance(vocab, ByteBPEVocab):
        payload_count = len(documents)
        payload_batch_size = max(32, min(512, payload_count // max(1, workers * 8) or 128))
        payload_batches = [
            [
                (document.kind, document.source, document.body)
                for document in documents[batch_start : batch_start + payload_batch_size]
            ]
            for batch_start in range(0, payload_count, payload_batch_size)
        ]
        total_payload_batches = len(payload_batches)
        chunksize = max(1, min(32, total_payload_batches // max(1, workers * 2) or 1))
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_byte_bpe_encode_worker,
            initargs=(str(vocab.vocab_path), str(vocab.merges_path), vocab.special_tokens),
        ) as executor:
            index = 0
            for encoded_batch in executor.map(
                _tokenize_document_payload_batch_worker,
                payload_batches,
                chunksize=chunksize,
            ):
                for kind, source, token_ids in encoded_batch:
                    index += 1
                    if token_ids:
                        content_ids = torch.tensor(token_ids, dtype=torch.long)
                    else:
                        content_ids = torch.empty(0, dtype=torch.long)
                    document = documents[index - 1]
                    append_document(
                        document.kind, document.source, content_ids, loss_mode=document.loss_mode, index=index
                    )
        return tokenized_documents

    if workers > 1 and isinstance(vocab, HFTokenizerVocab):
        payload_count = len(documents)
        payload_batch_size = max(32, min(512, payload_count // max(1, workers * 8) or 128))
        payload_batches = [
            [
                render_document_for_hf_tokenizer(document)
                for document in documents[batch_start : batch_start + payload_batch_size]
            ]
            for batch_start in range(0, payload_count, payload_batch_size)
        ]
        total_payload_batches = len(payload_batches)
        chunksize = max(1, min(32, total_payload_batches // max(1, workers * 2) or 1))
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_hf_encode_worker,
            initargs=(str(vocab.model_path),),
        ) as executor:
            index = 0
            for encoded_batch in executor.map(
                _encode_hf_text_batch_worker,
                payload_batches,
                chunksize=chunksize,
            ):
                for token_ids in encoded_batch:
                    index += 1
                    if token_ids:
                        content_ids = torch.tensor(token_ids, dtype=torch.long)
                    else:
                        content_ids = torch.empty(0, dtype=torch.long)
                    document = documents[index - 1]
                    append_document(
                        document.kind, document.source, content_ids, loss_mode=document.loss_mode, index=index
                    )
        return tokenized_documents

    for index, document in enumerate(documents, start=1):
        source_text = (
            render_document_for_hf_tokenizer(document) if tokenizer_label == "hf_auto" else document.body
        )
        content_ids = encode_text_in_chunks(vocab, source_text, workers=workers)
        append_document(
            document.kind, document.source, content_ids, loss_mode=document.loss_mode, index=index
        )
    return tokenized_documents


def save_pretokenized_bundle(
    path: Path,
    *,
    documents: Sequence[TokenizedDocument],
    vocab_size: int,
    tokenizer_label: str,
    tokenizer_model_path: str | None,
    corpus_info: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    special_tokens = dict(corpus_info.get("special_tokens") or {})
    pad_token_id = special_tokens.get("pad")
    eos_token_id = special_tokens.get("eos")
    cont_token_id = special_tokens.get("cont")
    if pad_token_id is None or eos_token_id is None or cont_token_id is None:
        raise ValueError("Pretokenized bundle save requires pad/eos/cont special token ids in corpus_info.")
    token_dtype = torch.int16 if vocab_size <= int(torch.iinfo(torch.int16).max) else torch.int32
    chunk_offsets: list[int] = [0]
    document_offsets: list[int] = [0]
    flat_context_parts: list[torch.Tensor] = []
    flat_loss_mask_parts: list[torch.Tensor] = []
    chunk_is_continuation: list[bool] = []
    document_kinds: list[str] = []
    document_sources: list[str] = []
    document_token_counts: list[int] = []
    binary_loss_mask = True

    for document in documents:
        document_kinds.append(document.kind)
        document_sources.append(document.source)
        document_token_counts.append(int(document.token_count))
        for chunk in document.chunks:
            context = chunk.context.detach().cpu().to(dtype=torch.long)
            loss_mask = chunk.loss_mask.detach().cpu().to(dtype=torch.float32)
            nonpad = torch.nonzero(context != int(pad_token_id), as_tuple=False)
            active_length = int(nonpad[-1].item() + 1) if nonpad.numel() > 0 else 0
            active_context = context[:active_length].to(dtype=token_dtype)
            active_loss_mask = loss_mask[:active_length]
            if (
                binary_loss_mask
                and not torch.all((active_loss_mask == 0.0) | (active_loss_mask == 1.0)).item()
            ):
                binary_loss_mask = False
            flat_context_parts.append(active_context)
            flat_loss_mask_parts.append(active_loss_mask)
            chunk_is_continuation.append(bool(chunk.is_continuation))
            chunk_offsets.append(chunk_offsets[-1] + active_length)
        document_offsets.append(document_offsets[-1] + len(document.chunks))

    flat_context = (
        torch.cat(flat_context_parts, dim=0) if flat_context_parts else torch.empty(0, dtype=token_dtype)
    )
    seq_len = int(documents[0].chunks[0].context.shape[0]) if documents and documents[0].chunks else 0
    if binary_loss_mask:
        flat_loss_mask = (
            torch.cat([part.to(dtype=torch.uint8) for part in flat_loss_mask_parts], dim=0)
            if flat_loss_mask_parts
            else torch.empty(0, dtype=torch.uint8)
        )
    else:
        flat_loss_mask = (
            torch.cat([part.to(dtype=torch.float16) for part in flat_loss_mask_parts], dim=0)
            if flat_loss_mask_parts
            else torch.empty(0, dtype=torch.float16)
        )

    payload = {
        "storage_format": "flat_v2",
        "documents": {
            "kind": document_kinds,
            "source": document_sources,
            "token_count": torch.tensor(document_token_counts, dtype=torch.int32),
            "chunk_offsets": torch.tensor(document_offsets, dtype=torch.int64),
        },
        "chunks": {
            "token_offsets": torch.tensor(chunk_offsets, dtype=torch.int64),
            "context_flat": flat_context,
            "loss_mask_flat": flat_loss_mask,
            "is_continuation": torch.tensor(chunk_is_continuation, dtype=torch.bool),
        },
        "seq_len": seq_len,
        "vocab_size": vocab_size,
        "tokenizer_label": tokenizer_label,
        "tokenizer_model_path": tokenizer_model_path,
        "corpus_info": corpus_info,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(f"{path.name}.tmp-{os.getpid()}-{uuid4().hex}")
    meta_path = path.with_suffix(f"{path.suffix}.meta.json")
    meta_payload = {
        "storage_format": "flat_v2",
        "documents": {
            "kind": document_kinds,
            "source": document_sources,
            "token_count": document_token_counts,
            "chunk_offsets": document_offsets,
        },
        "chunks": {
            "token_offsets": chunk_offsets,
        },
        "seq_len": seq_len,
        "vocab_size": vocab_size,
        "tokenizer_label": tokenizer_label,
        "tokenizer_model_path": tokenizer_model_path,
        "corpus_info": corpus_info,
    }
    try:
        with temp_path.open("wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
        write_json(meta_path, meta_payload)
    finally:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass


def _validate_flat_bundle_payload(bundle: dict[str, Any], *, path: Path) -> None:
    if bundle.get("storage_format") != "flat_v2":
        raise ValueError(f"Expected flat_v2 pretokenized shard: {path}")
    if not isinstance(bundle.get("documents"), dict) or not isinstance(bundle.get("chunks"), dict):
        raise ValueError(f"Invalid flat pretokenized shard structure: {path}")
    corpus_info = bundle.get("corpus_info") or {}
    special_tokens = dict(corpus_info.get("special_tokens") or {})
    for key in ("pad", "eos", "cont"):
        if special_tokens.get(key) is None:
            raise ValueError(f"Flat pretokenized bundle is missing special token '{key}': {path}")
    seq_len = int(bundle.get("seq_len") or 0)
    if seq_len <= 0:
        raise ValueError(f"Flat pretokenized bundle is missing seq_len: {path}")
    document_meta = bundle["documents"]
    chunk_meta = bundle["chunks"]
    for key in ("kind", "source", "token_count", "chunk_offsets"):
        if key not in document_meta:
            raise ValueError(f"Flat pretokenized bundle is missing documents['{key}']: {path}")
    for key in ("token_offsets", "context_flat", "loss_mask_flat", "is_continuation"):
        if key not in chunk_meta:
            raise ValueError(f"Flat pretokenized bundle is missing chunks['{key}']: {path}")


def validate_flat_pretokenized_shard(path: Path) -> None:
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(bundle, dict):
        raise ValueError(f"Invalid pretokenized shard payload: {path}")
    _validate_flat_bundle_payload(bundle, path=path)


def _flat_shard_meta_path(path: Path) -> Path:
    return path.with_suffix(f"{path.suffix}.meta.json")


def _flat_shard_meta_payload(shard: FlatPretokenizedShard) -> dict[str, Any]:
    return {
        "storage_format": "flat_v2",
        "documents": {
            "kind": list(shard.kind),
            "source": list(shard.source),
            "token_count": shard.token_count.to(dtype=torch.int64).tolist(),
            "chunk_offsets": shard.document_chunk_offsets.to(dtype=torch.int64).tolist(),
        },
        "chunks": {
            "token_offsets": shard.chunk_token_offsets.to(dtype=torch.int64).tolist(),
        },
        "seq_len": int(shard.seq_len),
        "vocab_size": int(shard.vocab_size),
        "tokenizer_label": shard.tokenizer_label,
        "tokenizer_model_path": shard.tokenizer_model_path,
        "corpus_info": shard.corpus_info,
    }


def load_flat_pretokenized_shard_metadata(path: Path) -> FlatPretokenizedShard:
    meta_path = _flat_shard_meta_path(path)
    if meta_path.exists():
        with meta_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if payload.get("storage_format") != "flat_v2":
            raise ValueError(f"Expected flat_v2 shard metadata: {meta_path}")
        corpus_info = payload.get("corpus_info") or {}
        special_tokens = dict(corpus_info.get("special_tokens") or {})
        pad_token_id = special_tokens.get("pad")
        eos_token_id = special_tokens.get("eos")
        cont_token_id = special_tokens.get("cont")
        if pad_token_id is None or eos_token_id is None or cont_token_id is None:
            raise ValueError(f"Flat pretokenized metadata is missing pad/eos/cont ids: {meta_path}")
        document_meta = payload["documents"]
        chunk_meta = payload["chunks"]
        return FlatPretokenizedShard(
            path=path,
            kind=tuple(str(item) for item in document_meta["kind"]),
            source=tuple(str(item) for item in document_meta["source"]),
            token_count=torch.tensor(document_meta["token_count"], dtype=torch.int64),
            document_chunk_offsets=torch.tensor(document_meta["chunk_offsets"], dtype=torch.int64),
            chunk_token_offsets=torch.tensor(chunk_meta["token_offsets"], dtype=torch.int64),
            context_flat=None,
            loss_mask_flat=None,
            is_continuation=None,
            seq_len=int(payload["seq_len"]),
            pad_token_id=int(pad_token_id),
            eos_token_id=int(eos_token_id),
            cont_token_id=int(cont_token_id),
            special_token_ids={key: int(value) for key, value in special_tokens.items()},
            vocab_size=int(payload["vocab_size"]),
            tokenizer_label=payload.get("tokenizer_label"),
            tokenizer_model_path=payload.get("tokenizer_model_path"),
            corpus_info=corpus_info,
        )
    shard = load_flat_pretokenized_shard(path)
    write_json(meta_path, _flat_shard_meta_payload(shard))
    return shard


def load_pretokenized_bundle(path: Path) -> dict[str, Any]:
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(bundle, dict) or "documents" not in bundle:
        raise ValueError(f"Invalid pretokenized bundle: {path}")
    storage_format = bundle.get("storage_format")
    if storage_format == "flat_v2":
        corpus_info = bundle.get("corpus_info") or {}
        special_tokens = dict(corpus_info.get("special_tokens") or {})
        pad_token_id = special_tokens.get("pad")
        eos_token_id = special_tokens.get("eos")
        cont_token_id = special_tokens.get("cont")
        if pad_token_id is None or eos_token_id is None or cont_token_id is None:
            raise ValueError(f"Flat pretokenized bundle is missing pad/eos/cont special token ids: {path}")
        document_meta = bundle["documents"]
        chunk_meta = bundle["chunks"]
        document_kinds = list(document_meta["kind"])
        document_sources = list(document_meta["source"])
        document_token_counts = document_meta["token_count"].detach().cpu().to(dtype=torch.int64)
        document_chunk_offsets = document_meta["chunk_offsets"].detach().cpu().to(dtype=torch.int64)
        chunk_token_offsets = chunk_meta["token_offsets"].detach().cpu().to(dtype=torch.int64)
        flat_context = chunk_meta["context_flat"].detach().cpu().to(dtype=torch.long)
        loss_mask_flat = chunk_meta["loss_mask_flat"].detach().cpu()
        chunk_is_continuation = chunk_meta["is_continuation"].detach().cpu().to(dtype=torch.bool)
        seq_len = int(bundle.get("seq_len") or 0)
        if seq_len <= 0:
            raise ValueError(f"Flat pretokenized bundle is missing seq_len: {path}")
        documents: list[TokenizedDocument] = []
        for document_index, kind in enumerate(document_kinds):
            chunk_start = int(document_chunk_offsets[document_index].item())
            chunk_end = int(document_chunk_offsets[document_index + 1].item())
            restored_chunks: list[DocumentChunk] = []
            for chunk_index in range(chunk_start, chunk_end):
                token_start = int(chunk_token_offsets[chunk_index].item())
                token_end = int(chunk_token_offsets[chunk_index + 1].item())
                active_context = flat_context[token_start:token_end]
                active_length = int(active_context.shape[0])
                context = torch.full((seq_len,), int(pad_token_id), dtype=torch.long)
                if active_length > 0:
                    context[:active_length] = active_context
                target = torch.full((seq_len,), int(pad_token_id), dtype=torch.long)
                if active_length > 1:
                    target[: active_length - 1] = active_context[1:]
                if active_length > 0:
                    terminal_token = int(eos_token_id) if chunk_index == chunk_end - 1 else int(cont_token_id)
                    target[active_length - 1] = terminal_token
                loss_mask = torch.zeros(seq_len, dtype=torch.float32)
                if active_length > 0:
                    active_loss_mask = loss_mask_flat[token_start:token_end].to(dtype=torch.float32)
                    loss_mask[:active_length] = active_loss_mask
                restored_chunks.append(
                    DocumentChunk(
                        context=context,
                        target=target,
                        loss_mask=loss_mask,
                        is_continuation=bool(chunk_is_continuation[chunk_index].item()),
                    )
                )
            documents.append(
                TokenizedDocument(
                    kind=kind,
                    source=document_sources[document_index],
                    token_count=int(document_token_counts[document_index].item()),
                    chunks=tuple(restored_chunks),
                )
            )
    else:
        documents = [
            TokenizedDocument(
                kind=item["kind"],
                source=item["source"],
                token_count=int(item["token_count"]),
                chunks=tuple(
                    DocumentChunk(
                        context=chunk["context"].detach().cpu().to(dtype=torch.long),
                        target=chunk["target"].detach().cpu().to(dtype=torch.long),
                        loss_mask=chunk["loss_mask"].detach().cpu().to(dtype=torch.float32),
                        is_continuation=bool(chunk["is_continuation"]),
                    )
                    for chunk in item["chunks"]
                ),
            )
            for item in bundle["documents"]
        ]
    return {
        "documents": documents,
        "vocab_size": int(bundle["vocab_size"]),
        "tokenizer_label": bundle.get("tokenizer_label"),
        "tokenizer_model_path": bundle.get("tokenizer_model_path"),
        "corpus_info": bundle.get("corpus_info") or {},
    }


def load_flat_pretokenized_shard(path: Path) -> FlatPretokenizedShard:
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(bundle, dict):
        raise ValueError(f"Invalid pretokenized shard payload: {path}")
    _validate_flat_bundle_payload(bundle, path=path)
    corpus_info = bundle.get("corpus_info") or {}
    special_tokens = dict(corpus_info.get("special_tokens") or {})
    pad_token_id = special_tokens.get("pad")
    eos_token_id = special_tokens.get("eos")
    cont_token_id = special_tokens.get("cont")
    if pad_token_id is None or eos_token_id is None or cont_token_id is None:
        raise ValueError(f"Flat pretokenized bundle is missing pad/eos/cont special token ids: {path}")
    document_meta = bundle["documents"]
    chunk_meta = bundle["chunks"]
    seq_len = int(bundle.get("seq_len") or 0)
    if seq_len <= 0:
        raise ValueError(f"Flat pretokenized bundle is missing seq_len: {path}")
    return FlatPretokenizedShard(
        path=path,
        kind=tuple(str(item) for item in document_meta["kind"]),
        source=tuple(str(item) for item in document_meta["source"]),
        token_count=document_meta["token_count"].detach().cpu().to(dtype=torch.int64),
        document_chunk_offsets=document_meta["chunk_offsets"].detach().cpu().to(dtype=torch.int64),
        chunk_token_offsets=chunk_meta["token_offsets"].detach().cpu().to(dtype=torch.int64),
        context_flat=chunk_meta["context_flat"].detach().cpu().to(dtype=torch.long),
        loss_mask_flat=chunk_meta["loss_mask_flat"].detach().cpu(),
        is_continuation=chunk_meta["is_continuation"].detach().cpu().to(dtype=torch.bool),
        seq_len=seq_len,
        pad_token_id=int(pad_token_id),
        eos_token_id=int(eos_token_id),
        cont_token_id=int(cont_token_id),
        special_token_ids={key: int(value) for key, value in special_tokens.items()},
        vocab_size=int(bundle["vocab_size"]),
        tokenizer_label=bundle.get("tokenizer_label"),
        tokenizer_model_path=bundle.get("tokenizer_model_path"),
        corpus_info=corpus_info,
        _loaded=True,
    )


def summarize_documents(documents: Sequence[SerializedDocument]) -> dict[str, int]:
    summary: dict[str, int] = {}
    for document in documents:
        summary[document.kind] = summary.get(document.kind, 0) + 1
    return summary


def summarize_tokenized_documents(documents: Sequence[TokenizedDocument]) -> dict[str, int]:
    return {
        "documents": len(documents),
        "chunks": sum(len(document.chunks) for document in documents),
        "tokens": sum(document.token_count for document in documents),
    }


def load_flat_pretokenized_directory(path: Path, *, max_loaded_shards: int = 2) -> FlatPretokenizedDirectory:
    """Index flat-v2 shards once; load token tensors lazily through one LRU cache."""
    paths = sorted(path.glob("*.pt"))
    if not paths:
        raise ValueError(f"No pretokenized shards found in {path}")
    shards = tuple(load_flat_pretokenized_shard_metadata(p) for p in paths)
    first = shards[0]
    for shard in shards[1:]:
        if (shard.vocab_size, shard.seq_len, shard.special_token_ids) != (
            first.vocab_size,
            first.seq_len,
            first.special_token_ids,
        ):
            raise ValueError(f"Incompatible tokenizer or sequence length in {shard.path}")
    return FlatPretokenizedDirectory(
        shards=shards,
        document_refs=tuple(
            FlatDocumentRef(i, j) for i, shard in enumerate(shards) for j in range(shard.num_documents)
        ),
        vocab_size=first.vocab_size,
        tokenizer_label=first.tokenizer_label,
        tokenizer_model_path=first.tokenizer_model_path,
        corpus_info={"directory": str(path)},
        max_loaded_shards=max_loaded_shards,
    )


class DocumentStore:
    """Uniform access to document chunks in memory or in existing flat-v2 shards."""

    def __init__(
        self,
        documents: Sequence[TokenizedDocument] | FlatPretokenizedDirectory,
        indices: Sequence[int] | None = None,
    ) -> None:
        self.documents = documents
        size = (
            len(documents.document_refs)
            if isinstance(documents, FlatPretokenizedDirectory)
            else len(documents)
        )
        self.indices = tuple(range(size)) if indices is None else tuple(indices)
        if not self.indices:
            raise ValueError("The document collection is empty.")

    def __len__(self) -> int:
        return len(self.indices)

    def subset(self, indices: Sequence[int]) -> "DocumentStore":
        return DocumentStore(self.documents, [self.indices[i] for i in indices])

    def chunk_count(self, index: int) -> int:
        actual = self.indices[index]
        if isinstance(self.documents, FlatPretokenizedDirectory):
            ref = self.documents.document_refs[actual]
            return self.documents.shards[ref.shard_index].chunk_count(ref.document_index)
        return len(self.documents[actual].chunks)

    def chunk(self, index: int, position: int) -> DocumentChunk:
        actual = self.indices[index]
        if isinstance(self.documents, FlatPretokenizedDirectory):
            ref = self.documents.document_refs[actual]
            shard = self.documents.get_shard(ref.shard_index)
            start, end = shard.document_chunk_range(ref.document_index)
            context, target, mask, continuation = shard.build_chunk_tensors(
                start + position,
                document_index=ref.document_index,
                is_last_chunk=start + position == end - 1,
            )
            return DocumentChunk(context, target, mask, continuation)
        return self.documents[actual].chunks[position]
