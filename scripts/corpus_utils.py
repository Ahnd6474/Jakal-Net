"""Shared corpus file helpers."""

from __future__ import annotations
import glob
import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Sequence


def to_jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return {key: to_jsonable(item) for key, item in asdict(value).items()}
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    return value


def write_json(path: str | Path, payload: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(to_jsonable(payload), indent=2, ensure_ascii=False), encoding="utf-8")


def _expand_sources(
    sources: Sequence[str],
    *,
    directory_suffixes: tuple[str, ...],
) -> list[Path]:
    resolved: list[Path] = []
    seen: set[Path] = set()
    for source in sources:
        candidate = Path(source)
        matches: list[Path] = []
        if candidate.exists():
            if candidate.is_dir():
                for suffix in directory_suffixes:
                    matches.extend(path for path in candidate.rglob(f"*{suffix}") if path.is_file())
            else:
                matches.append(candidate)
        else:
            matches.extend(Path(match) for match in glob.glob(source, recursive=True))
        for match in matches:
            resolved_match = match.resolve()
            if resolved_match in seen:
                continue
            seen.add(resolved_match)
            resolved.append(resolved_match)
    return sorted(resolved)


def _extract_text_from_json_record(record: Any, text_keys: Sequence[str]) -> str | None:
    if isinstance(record, str):
        return record
    if not isinstance(record, dict):
        return None
    for key in text_keys:
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value
    messages = record.get("messages")
    if isinstance(messages, list):
        parts: list[str] = []
        for message in messages:
            if isinstance(message, dict):
                content = message.get("content")
                if isinstance(content, str) and content.strip():
                    parts.append(content)
        if parts:
            return "\n".join(parts)
    return None


def _load_hf_dataset_texts(
    *,
    dataset_name: str,
    config_name: str | None,
    split: str,
    text_key: str,
    streaming: bool,
    max_samples: int | None,
) -> list[str]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "The datasets package is required for --hf-dataset corpus loading. "
            "Install it with `python -m pip install datasets`."
        ) from exc

    dataset = load_dataset(dataset_name, config_name, split=split, streaming=streaming)
    texts: list[str] = []
    skipped_rows = 0
    iterator = dataset if streaming else iter(dataset)
    for row in iterator:
        if max_samples is not None and len(texts) >= max_samples:
            break
        extracted = _extract_text_from_json_record(row, (text_key,))
        if extracted is None:
            skipped_rows += 1
            continue
        texts.append(extracted)
    if not texts:
        raise ValueError(
            "Hugging Face dataset "
            f"{dataset_name!r} split {split!r} did not yield any usable text. "
            f"Skipped {skipped_rows} rows without {text_key!r} content."
        )
    return texts
