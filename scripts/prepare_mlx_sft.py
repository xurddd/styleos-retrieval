"""Prepare MLX-LM LoRA SFT `train.jsonl` + `valid.jsonl` for Qwen3 with `enable_thinking=False`.

Verified format decision against installed `mlx-lm==0.32.2` (`mlx_lm/tuner/datasets.py` and
`mlx_lm/tokenizer_utils.py`):
1. Pre-rendered `{"text": "..."}` (`TextDataset`) raises
   `ValueError("Prompt masking not supported for text dataset.")` whenever `mask_prompt: true`
   is set (`datasets.py:197-200`).
2. `{"prompt": "...", "completion": "..."}` (`CompletionsDataset`) in `mlx-lm==0.32.2` wraps
   `prompt` and `completion` into `[user, assistant]` messages and calls
   `tokenizer.apply_chat_template` (`datasets.py:109-129`), dropping the `system` role and
   double-wrapping pre-rendered ChatML strings.
3. `{"messages": [...]}` (`ChatDataset`) is the canonical `mlx_lm.lora` format compatible with
   `mask_prompt: true` (`datasets.py:41-80, 193-196`), requiring `train.jsonl` and `valid.jsonl`
   filenames (`datasets.py:220-222`).

How `enable_thinking=False` is enforced and verified:
- Every assistant message has any `<think>...</think>` block and `reasoning_content` stripped,
  and is validated against `ExpanderDecision` so no `<think>` content ever enters the target JSON.
- Under Qwen3's chat template, `[system, user, assistant]` with clean JSON assistant content
  renders `<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n{JSON}<|im_end|>\\n`, which is
  token-for-token identical to `(inference prompt rendered with add_generation_prompt=True,
  enable_thinking=False) + {JSON}<|im_end|>\\n`.
- Note on `mlx-lm==0.32.2` `TokenizerWrapper`: `ChatDataset.process` computes prompt-mask
  `offset` without passing `enable_thinking=False` (`TokenizerWrapper` defaults
  `enable_thinking=True`), leaving the 4 empty-thought scaffold tokens
  (`<think>\\n\\n</think>\\n\\n`) unmasked immediately before `{JSON}<|im_end|>\\n`. Autoregressive
  loss on `{JSON}<|im_end|>\\n` remains conditioned on the exact `enable_thinking=False` prefix
  used at inference by `scripts/eval_mlx_expander.py`.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from styleos.expander.contract import ExpanderDecision

DEFAULT_INPUT_DIR = ROOT / "data/derived/expander-v1/sft"
DEFAULT_OUTPUT_DIR = ROOT / "data/derived/expander-v1/mlx-sft"
DEFAULT_MODEL = "Qwen/Qwen3-0.6B"
DEFAULT_MAX_SEQ_LENGTH = 2048

_CLOSED_THINK_RE = re.compile(r"<think>.*?</think>\s*", flags=re.DOTALL)
_FAKE_TOKEN_RE = re.compile(
    r"<\|im_start\|>|<\|im_end\|>|<think>|</think>|\w+|[^\w\s]",
    flags=re.UNICODE,
)

RenderedSample = tuple[str, list[int]]
TemplateRenderer = Callable[[Sequence[Mapping[str, str]], bool, bool], RenderedSample]


def strip_thinking_blocks(text: str) -> str:
    """Remove complete `<think>...</think>` blocks and reject stray thinking tags."""

    cleaned = _CLOSED_THINK_RE.sub("", text).strip()
    if "<think>" in cleaned or "</think>" in cleaned:
        raise ValueError("Unclosed or stray <think> tag found in assistant training target")
    return cleaned


def format_qwen3_chatml(
    messages: Sequence[Mapping[str, str]],
    *,
    add_generation_prompt: bool = False,
    enable_thinking: bool = False,
) -> str:
    """Deterministic lightweight Qwen3 ChatML renderer for offline `--fake` verification."""

    if not messages:
        raise ValueError("messages must not be empty")

    last_user_idx = -1
    for idx, msg in enumerate(messages):
        if msg["role"] == "user":
            last_user_idx = idx
    if last_user_idx < 0:
        raise ValueError("No user message found in messages")

    parts: list[str] = []
    for idx, msg in enumerate(messages):
        role = msg["role"]
        content = msg["content"].strip()
        if role == "system":
            if idx != 0:
                raise ValueError("System message must be first")
            parts.append(f"<|im_start|>system\n{content}<|im_end|>\n")
        elif role == "user":
            parts.append(f"<|im_start|>user\n{content}<|im_end|>\n")
        elif role == "assistant":
            if idx > last_user_idx:
                parts.append(
                    f"<|im_start|>assistant\n<think>\n\n</think>\n\n{content}<|im_end|>\n"
                )
            else:
                parts.append(f"<|im_start|>assistant\n{content}<|im_end|>\n")
        else:
            raise ValueError(f"Unsupported ChatML role: {role}")

    if add_generation_prompt:
        if enable_thinking:
            parts.append("<|im_start|>assistant\n<think>\n")
        else:
            parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")

    return "".join(parts)


def _fake_renderer(
    messages: Sequence[Mapping[str, str]],
    add_generation_prompt: bool,
    enable_thinking: bool,
) -> RenderedSample:
    rendered = format_qwen3_chatml(
        messages,
        add_generation_prompt=add_generation_prompt,
        enable_thinking=enable_thinking,
    )
    pseudo_ids = [
        idx for idx, _ in enumerate(_FAKE_TOKEN_RE.findall(rendered), start=1)
    ]
    return rendered, pseudo_ids


def _build_hf_renderer(model_id: str) -> TemplateRenderer:
    transformers = importlib.import_module("transformers")
    tokenizer: Any = transformers.AutoTokenizer.from_pretrained(model_id)

    def _render(
        messages: Sequence[Mapping[str, str]],
        add_generation_prompt: bool,
        enable_thinking: bool,
    ) -> RenderedSample:
        msg_list = [dict(m) for m in messages]
        text = str(
            tokenizer.apply_chat_template(
                msg_list,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=enable_thinking,
            )
        )
        raw_ids: Any = tokenizer.apply_chat_template(
            msg_list,
            tokenize=True,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
            return_dict=False,
        )
        token_ids = [int(tok) for tok in raw_ids]
        return text, token_ids

    return _render


def _normalize_and_verify_row(
    row: Mapping[str, Any],
    *,
    renderer: TemplateRenderer,
) -> tuple[dict[str, list[dict[str, str]]], dict[str, int]]:
    raw_messages = row.get("messages")
    if not isinstance(raw_messages, list):
        raise TypeError("Each ChatML row must contain a 'messages' list")
    if len(raw_messages) < 2:
        raise ValueError("Each ChatML row must contain at least user and assistant messages")

    clean_messages: list[dict[str, str]] = []
    for idx, item in enumerate(raw_messages):
        if not isinstance(item, Mapping):
            raise TypeError(f"Message at index {idx} must be a JSON object")
        role = str(item.get("role", "")).strip()
        content = item.get("content")
        if not isinstance(content, str):
            raise TypeError(f"Message content at index {idx} must be a string")
        if role not in {"system", "user", "assistant"}:
            raise ValueError(f"Invalid role at message index {idx}: {role}")
        if role == "assistant":
            cleaned_content = strip_thinking_blocks(content)
            ExpanderDecision.model_validate_json(cleaned_content)
        else:
            cleaned_content = content.strip()
            if not cleaned_content:
                raise ValueError(f"Empty {role} message content at index {idx}")
        clean_messages.append({"role": role, "content": cleaned_content})

    roles = [m["role"] for m in clean_messages]
    if roles not in (["system", "user", "assistant"], ["user", "assistant"]):
        raise ValueError(f"Unsupported SFT turn layout: {roles}")

    prompt_text, prompt_ids = renderer(clean_messages[:-1], True, False)
    full_text, full_ids = renderer(clean_messages, False, False)

    if not full_text.startswith(prompt_text):
        raise ValueError(
            "Rendered full sequence does not start with enable_thinking=False prompt prefix"
        )
    target_text = full_text[len(prompt_text) :]
    if "<think>" in target_text or "</think>" in target_text:
        raise ValueError(
            f"Thinking wrapper leaked into assistant target: {target_text[:80]!r}"
        )
    if len(full_ids) <= len(prompt_ids):
        raise ValueError("Tokenized full sequence is not longer than prompt prefix")
    if not fake_token_ids(prompt_ids) and full_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError(
            "BPE boundary mismatch between enable_thinking=False prompt prefix and full sequence"
        )

    stats = {
        "prompt_tokens": len(prompt_ids),
        "target_tokens": len(full_ids) - len(prompt_ids),
        "total_tokens": len(full_ids),
    }
    return {"messages": clean_messages}, stats


def fake_token_ids(ids: list[int]) -> bool:
    """Detect sequential 1..N placeholder IDs emitted by `_fake_renderer`."""

    return bool(ids) and ids == list(range(1, len(ids) + 1))


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Input SFT split not found: {path}")
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError(f"Input SFT split is empty: {path}")
    return rows


def _summarize_lengths(
    stats: Sequence[Mapping[str, int]], *, max_seq_length: int
) -> dict[str, int]:
    totals = sorted(int(item["total_tokens"]) for item in stats)
    targets = sorted(int(item["target_tokens"]) for item in stats)
    p95_idx = math.ceil(0.95 * len(totals)) - 1
    return {
        "count": len(totals),
        "max_total_tokens": totals[-1],
        "p95_total_tokens": totals[p95_idx],
        "max_target_tokens": targets[-1],
        "over_max_seq_length_count": sum(t > max_seq_length for t in totals),
    }


def prepare_mlx_sft_dataset(
    *,
    input_dir: Path = DEFAULT_INPUT_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    model_id: str = DEFAULT_MODEL,
    max_seq_length: int = DEFAULT_MAX_SEQ_LENGTH,
    train_path: Path | None = None,
    val_path: Path | None = None,
    fake: bool = False,
) -> dict[str, Any]:
    """Convert Phase 1 ChatML `train.jsonl` + `val.jsonl` into MLX `train.jsonl` + `valid.jsonl`."""

    if max_seq_length < 128:
        raise ValueError("max_seq_length must be at least 128")

    resolved_train = train_path if train_path is not None else (input_dir / "train.jsonl")
    if val_path is not None:
        resolved_val = val_path
    elif (input_dir / "val.jsonl").is_file():
        resolved_val = input_dir / "val.jsonl"
    else:
        resolved_val = input_dir / "valid.jsonl"

    raw_train = _load_jsonl(resolved_train)
    raw_val = _load_jsonl(resolved_val)
    renderer: TemplateRenderer = _fake_renderer if fake else _build_hf_renderer(model_id)

    mlx_train: list[dict[str, list[dict[str, str]]]] = []
    train_stats: list[dict[str, int]] = []
    for row in raw_train:
        clean_row, row_stats = _normalize_and_verify_row(row, renderer=renderer)
        mlx_train.append(clean_row)
        train_stats.append(row_stats)

    mlx_valid: list[dict[str, list[dict[str, str]]]] = []
    valid_stats: list[dict[str, int]] = []
    for row in raw_val:
        clean_row, row_stats = _normalize_and_verify_row(row, renderer=renderer)
        mlx_valid.append(clean_row)
        valid_stats.append(row_stats)

    output_dir.mkdir(parents=True, exist_ok=True)
    train_text = "".join(
        json.dumps(item, ensure_ascii=False) + "\n" for item in mlx_train
    )
    valid_text = "".join(
        json.dumps(item, ensure_ascii=False) + "\n" for item in mlx_valid
    )
    out_train_path = output_dir / "train.jsonl"
    out_valid_path = output_dir / "valid.jsonl"
    out_train_path.write_text(train_text, encoding="utf-8")
    out_valid_path.write_text(valid_text, encoding="utf-8")

    manifest: dict[str, Any] = {
        "schema_version": "1",
        "fake": fake,
        "model_id": "fake" if fake else model_id,
        "dataset_format": "messages",
        "mask_prompt_compatible": True,
        "enable_thinking": False,
        "max_seq_length": max_seq_length,
        "source_train": str(resolved_train.resolve()),
        "source_val": str(resolved_val.resolve()),
        "train_file": str(out_train_path.resolve()),
        "valid_file": str(out_valid_path.resolve()),
        "train_count": len(mlx_train),
        "valid_count": len(mlx_valid),
        "train_token_stats": _summarize_lengths(train_stats, max_seq_length=max_seq_length),
        "valid_token_stats": _summarize_lengths(valid_stats, max_seq_length=max_seq_length),
        "train_sha256": "sha256:" + hashlib.sha256(train_text.encode("utf-8")).hexdigest(),
        "valid_sha256": "sha256:" + hashlib.sha256(valid_text.encode("utf-8")).hexdigest(),
    }
    (output_dir / "mlx-sft-manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--train-path", type=Path, default=None)
    parser.add_argument("--val-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--max-seq-length", type=int, default=DEFAULT_MAX_SEQ_LENGTH)
    parser.add_argument("--fake", action="store_true")
    args = parser.parse_args()

    manifest = prepare_mlx_sft_dataset(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        model_id=args.model,
        max_seq_length=args.max_seq_length,
        train_path=args.train_path,
        val_path=args.val_path,
        fake=args.fake,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
