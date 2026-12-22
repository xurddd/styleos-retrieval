"""Colab GPU LoRA SFT trainer and full llama.cpp GGUF exporter for Qwen3-0.6B / Qwen3-1.7B.

Key invariants enforced in both live GPU training and offline `--dry-run`:
1. `enable_thinking=False` chat template rendering with explicit assistant-only loss masking
   (`labels[:prompt_len] == -100`, supervised loss strictly on assistant JSON + `<|im_end|>`).
2. No silent truncation of assistant targets: rows exceeding `max_seq_length` raise an error.
3. Full shallow `llama.cpp` clone (no sparse checkout) for HF -> F16 GGUF -> Q8_0 & Q4_K_M
   quantization, avoiding R1's missing `conversion` module failure.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def _resolve_repo_root(explicit: Path | None = None) -> Path:
    if explicit is not None:
        return explicit.resolve()
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "src" / "styleos").is_dir():
        return candidate
    colab_default = Path("/content/styleos")
    if (colab_default / "src" / "styleos").is_dir():
        return colab_default
    return candidate


ROOT = _resolve_repo_root()
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from styleos.expander.contract import ExpanderDecision

DEFAULT_MODEL_ID = "Qwen/Qwen3-1.7B"
DEFAULT_DATA_DIR = ROOT / "data/derived/expander-v2/sft"
DEFAULT_OUTPUT_DIR = ROOT / "data/derived/expander-v2/runs/qwen3-1.7b-v2"
DEFAULT_LLAMA_CPP_REF = "b5448"
DEFAULT_LLAMA_CPP_REPO = "https://github.com/ggml-org/llama.cpp.git"
DEFAULT_LORA_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
SUPPORTED_QUANT_TYPES: tuple[str, ...] = ("Q8_0", "Q4_K_M")

_FAKE_TOKEN_RE = re.compile(
    r"<\|im_start\|>|<\|im_end\|>|<think>|</think>|\w+|[^\w\s]",
    flags=re.UNICODE,
)


@dataclass(frozen=True, slots=True)
class MaskedSftSample:
    """Tokenized ChatML training sample with prompt tokens masked to -100."""

    input_ids: list[int]
    attention_mask: list[int]
    labels: list[int]
    prompt_len: int
    assistant_len: int


ChatTemplateTokenizeFn = Callable[[Sequence[Mapping[str, str]], bool, bool], list[int]]


def _render_qwen3_chatml_offline(
    messages: Sequence[Mapping[str, str]],
    *,
    add_generation_prompt: bool,
    enable_thinking: bool,
) -> str:
    if not messages:
        raise ValueError("messages must not be empty")
    last_user_idx = max(
        (idx for idx, msg in enumerate(messages) if msg["role"] == "user"),
        default=-1,
    )
    if last_user_idx < 0:
        raise ValueError("messages must include a user turn")

    parts: list[str] = []
    for idx, msg in enumerate(messages):
        role = msg["role"]
        content = msg["content"].strip()
        if role == "system":
            parts.append(f"<|im_start|>system\n{content}<|im_end|>\n")
        elif role == "user":
            parts.append(f"<|im_start|>user\n{content}<|im_end|>\n")
        elif role == "assistant":
            if idx > last_user_idx and not enable_thinking:
                parts.append(
                    f"<|im_start|>assistant\n<think>\n\n</think>\n\n{content}<|im_end|>\n"
                )
            else:
                parts.append(f"<|im_start|>assistant\n{content}<|im_end|>\n")
        else:
            raise ValueError(f"Unsupported role: {role}")

    if add_generation_prompt:
        if enable_thinking:
            parts.append("<|im_start|>assistant\n<think>\n")
        else:
            parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return "".join(parts)


def make_offline_tokenize_fn() -> ChatTemplateTokenizeFn:
    """Deterministic vocabulary-indexed tokenizer mirroring Qwen3 ChatML for dry-runs/tests."""

    vocab: dict[str, int] = {}

    def _tokenize(
        messages: Sequence[Mapping[str, str]],
        add_generation_prompt: bool,
        enable_thinking: bool,
    ) -> list[int]:
        text = _render_qwen3_chatml_offline(
            messages,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
        )
        ids: list[int] = []
        for token in _FAKE_TOKEN_RE.findall(text):
            if token not in vocab:
                vocab[token] = len(vocab) + 1
            ids.append(vocab[token])
        return ids

    return _tokenize


def make_hf_tokenize_fn(tokenizer: Any) -> ChatTemplateTokenizeFn:
    """Wrap a HuggingFace tokenizer's `apply_chat_template` returning plain `list[int]`."""

    def _tokenize(
        messages: Sequence[Mapping[str, str]],
        add_generation_prompt: bool,
        enable_thinking: bool,
    ) -> list[int]:
        raw: Any = tokenizer.apply_chat_template(
            [dict(m) for m in messages],
            tokenize=True,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
            return_dict=False,
        )
        if isinstance(raw, Mapping):
            raw = raw["input_ids"]
        if hasattr(raw, "tolist"):
            raw = raw.tolist()
        if isinstance(raw, list) and raw and isinstance(raw[0], list):
            raw = raw[0]
        return [int(tok) for tok in raw]

    return _tokenize


def tokenize_chatml_for_assistant_sft(
    messages: Sequence[Mapping[str, str]],
    *,
    tokenize_fn: ChatTemplateTokenizeFn,
    max_seq_length: int = 2048,
) -> MaskedSftSample:
    """Tokenize `[system, user, assistant]` with `enable_thinking=False` and `-100` prompt mask."""

    if len(messages) != 3 or [m["role"] for m in messages] != [
        "system",
        "user",
        "assistant",
    ]:
        raise ValueError("Expected exact [system, user, assistant] ChatML sequence")

    assistant_content = messages[2]["content"]
    if "<think>" in assistant_content or "</think>" in assistant_content:
        raise ValueError("Assistant training target contains forbidden <think> tags")

    prompt_ids = tokenize_fn(messages[:2], True, False)
    full_ids = tokenize_fn(messages, False, False)

    if len(full_ids) > max_seq_length:
        raise ValueError(
            f"Sequence length {len(full_ids)} exceeds max_seq_length={max_seq_length}"
        )

    prompt_len = len(prompt_ids)
    if prompt_len == 0 or prompt_len >= len(full_ids):
        raise ValueError(
            f"Invalid prompt/full token boundary: prompt_len={prompt_len}, total={len(full_ids)}"
        )
    if full_ids[:prompt_len] != prompt_ids:
        raise ValueError(
            "Chat template prefix mismatch between add_generation_prompt=True and full render "
            "(enable_thinking=False); refusing to compute misaligned assistant loss mask"
        )

    labels = [-100] * prompt_len + list(full_ids[prompt_len:])
    return MaskedSftSample(
        input_ids=list(full_ids),
        attention_mask=[1] * len(full_ids),
        labels=labels,
        prompt_len=prompt_len,
        assistant_len=len(full_ids) - prompt_len,
    )


def load_and_validate_chatml_split(path: Path) -> list[dict[str, Any]]:
    """Load a v2 ChatML JSONL split and validate every assistant target against ExpanderDecision."""

    if not path.is_file():
        raise FileNotFoundError(f"Missing SFT dataset split: {path}")
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError(f"SFT dataset split is empty: {path}")

    for idx, row in enumerate(rows):
        messages = row.get("messages")
        if not isinstance(messages, list) or len(messages) != 3:
            raise ValueError(f"Row {idx} in {path} does not have 3 ChatML messages")
        assistant_content = str(messages[2].get("content") or "")
        if "<think>" in assistant_content or "</think>" in assistant_content:
            raise ValueError(f"Row {idx} in {path} contains <think> tags")
        ExpanderDecision.model_validate_json(assistant_content)
    return rows


def build_gguf_export_plan(
    *,
    merged_hf_dir: Path,
    gguf_dir: Path,
    model_slug: str,
    llama_cpp_dir: Path,
    quant_types: Sequence[str] = SUPPORTED_QUANT_TYPES,
    llama_cpp_ref: str = DEFAULT_LLAMA_CPP_REF,
) -> dict[str, Any]:
    """Return exact commands for full llama.cpp shallow clone, F16 conversion, and quantization."""

    f16_path = gguf_dir / f"{model_slug}-f16.gguf"
    quant_outputs = {
        qtype: gguf_dir / f"{model_slug}-{qtype.lower()}.gguf" for qtype in quant_types
    }
    return {
        "llama_cpp_ref": llama_cpp_ref,
        "clone_cmd": [
            "git",
            "clone",
            "--depth",
            "1",
            "--branch",
            llama_cpp_ref,
            DEFAULT_LLAMA_CPP_REPO,
            str(llama_cpp_dir),
        ],
        "convert_cmd": [
            sys.executable,
            str(llama_cpp_dir / "convert_hf_to_gguf.py"),
            str(merged_hf_dir),
            "--outfile",
            str(f16_path),
            "--outtype",
            "f16",
        ],
        "cmake_configure_cmd": [
            "cmake",
            "-B",
            str(llama_cpp_dir / "build"),
            "-S",
            str(llama_cpp_dir),
        ],
        "cmake_build_cmd": [
            "cmake",
            "--build",
            str(llama_cpp_dir / "build"),
            "--target",
            "llama-quantize",
            "-j",
        ],
        "f16_path": str(f16_path),
        "quantize_cmds": {
            qtype: [
                str(llama_cpp_dir / "build/bin/llama-quantize"),
                str(f16_path),
                str(out_path),
                qtype,
            ]
            for qtype, out_path in quant_outputs.items()
        },
        "quant_outputs": {qtype: str(p) for qtype, p in quant_outputs.items()},
    }


def preflight_gguf_toolchain(
    *, llama_cpp_dir: Path = Path("/tmp/llama-cpp-full")
) -> dict[str, Any]:
    """Fail before model loading if the GGUF toolchain is unavailable."""

    tools = {name: shutil.which(name) for name in ("git", "cmake")}
    tools["c++"] = shutil.which("c++") or shutil.which("g++")
    missing = [name for name, executable in tools.items() if executable is None]
    if importlib.util.find_spec("gguf") is None:
        missing.append("Python package gguf")
    if missing:
        raise RuntimeError(f"GGUF preflight missing: {', '.join(missing)}")
    return {"tools": tools, "gguf_available": True, "llama_cpp_dir": str(llama_cpp_dir)}


def _prepare_llama_cpp(plan: dict[str, Any], llama_cpp_dir: Path) -> str:
    if not llama_cpp_dir.exists():
        subprocess.run(plan["clone_cmd"], check=True)
    if not (llama_cpp_dir / "convert_hf_to_gguf.py").is_file():
        raise RuntimeError("Existing llama.cpp directory is not a full checkout")

    def revision(ref: str) -> str:
        return subprocess.run(
            ["git", "-C", str(llama_cpp_dir), "rev-parse", ref],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    resolved = revision("HEAD")
    if resolved != revision(str(plan["llama_cpp_ref"]) + "^{commit}"):
        raise ValueError(
            "Existing llama.cpp checkout differs from requested llama_cpp_ref"
        )
    if subprocess.run(
        ["git", "-C", str(llama_cpp_dir), "status", "--porcelain"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip():
        raise ValueError("llama.cpp checkout has uncommitted changes")
    return resolved


def _package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in ("torch", "transformers", "peft", "gguf"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def colab_setup_commands(llama_cpp_ref: str = DEFAULT_LLAMA_CPP_REF) -> str:
    """Print setup steps without replacing Colab's CUDA-enabled torch installation."""

    import shlex

    return "\n".join(
        [
            "# Keep Colab's preinstalled CUDA torch; run in a fresh GPU runtime.",
            "%pip install 'transformers>=4.51,<5' 'peft>=0.15,<1' 'accelerate>=1,<2' safetensors sentencepiece gguf",
            "!apt-get -qq update && apt-get -qq install -y git cmake g++",
            f"!git clone --depth 1 --branch {shlex.quote(llama_cpp_ref)} {DEFAULT_LLAMA_CPP_REPO} /tmp/llama-cpp-full",
            "!python -m pip check",
        ]
    )


def _export_gguf_artifacts(
    plan: dict[str, Any], *, llama_cpp_dir: Path
) -> dict[str, str]:
    gguf_dir = Path(plan["f16_path"]).parent
    gguf_dir.mkdir(parents=True, exist_ok=True)

    _prepare_llama_cpp(plan, llama_cpp_dir)

    env = dict(os.environ)
    extra_pythonpath = os.pathsep.join(
        [str(llama_cpp_dir), str(llama_cpp_dir / "gguf-py")]
    )
    env["PYTHONPATH"] = (
        f"{extra_pythonpath}{os.pathsep}{env['PYTHONPATH']}"
        if env.get("PYTHONPATH")
        else extra_pythonpath
    )
    subprocess.run(plan["convert_cmd"], check=True, env=env)

    quantize_bin = llama_cpp_dir / "build/bin/llama-quantize"
    if not quantize_bin.is_file():
        subprocess.run(plan["cmake_configure_cmd"], check=True)
        subprocess.run(plan["cmake_build_cmd"], check=True)

    checksums: dict[str, str] = {}
    f16_path = Path(plan["f16_path"])
    checksums["F16"] = (
        "sha256:" + hashlib.file_digest(f16_path.open("rb"), "sha256").hexdigest()
    )
    for qtype, cmd in plan["quantize_cmds"].items():
        subprocess.run(cmd, check=True)
        out_path = Path(plan["quant_outputs"][qtype])
        checksums[qtype] = (
            "sha256:" + hashlib.file_digest(out_path.open("rb"), "sha256").hexdigest()
        )
    return checksums


def _slugify_model(model_id: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", model_id.casefold()).strip("-")


def _select_cuda_precision(torch_mod: Any) -> tuple[Any, bool, bool]:
    """Select native bf16 on Ampere+ GPUs (SM >= 8.0) and fp16 AMP on Turing GPUs like T4.

    PyTorch 2.x `is_bf16_supported()` defaults to `including_emulation=True`, which
    returns True on T4 (SM 7.5) and silently runs slow software-emulated bf16.
    """

    if hasattr(torch_mod.cuda, "get_device_capability"):
        major, _minor = torch_mod.cuda.get_device_capability()
        native_bf16 = int(major) >= 8
    else:
        try:
            native_bf16 = bool(
                torch_mod.cuda.is_bf16_supported(including_emulation=False)
            )
        except TypeError:
            native_bf16 = bool(torch_mod.cuda.is_bf16_supported())
    if native_bf16:
        return torch_mod.bfloat16, True, False
    return torch_mod.float16, False, True


def compute_masked_lm_loss(
    model: Any,
    inputs: Mapping[str, Any],
    *,
    num_items_in_batch: Any = None,
) -> Any:
    """Compute causal LM CE only on non-`-100` tokens, skipping full-vocab prompt logits."""

    torch: Any = importlib.import_module("torch")
    functional: Any = importlib.import_module("torch.nn.functional")

    labels = inputs["labels"]
    base_causal = model.get_base_model() if hasattr(model, "get_base_model") else model
    backbone = getattr(base_causal, "model", None)
    lm_head = (
        base_causal.get_output_embeddings()
        if hasattr(base_causal, "get_output_embeddings")
        else getattr(base_causal, "lm_head", None)
    )
    if backbone is None or lm_head is None:
        outputs = model(**dict(inputs))
        return outputs["loss"] if isinstance(outputs, Mapping) else outputs.loss

    backbone_inputs = {
        key: inputs[key]
        for key in ("input_ids", "attention_mask", "position_ids")
        if key in inputs and inputs[key] is not None
    }
    backbone_out = backbone(**backbone_inputs, use_cache=False)
    hidden = backbone_out.last_hidden_state[:, :-1, :]
    shift_labels = labels[:, 1:]
    valid_mask = shift_labels.ne(-100)
    active_hidden = hidden[valid_mask]
    active_labels = shift_labels[valid_mask].long()
    if active_labels.numel() == 0:
        return hidden.sum() * 0.0

    active_logits = lm_head(active_hidden).float()
    if num_items_in_batch is not None:
        denom = (
            num_items_in_batch.to(active_logits.device)
            if isinstance(num_items_in_batch, torch.Tensor)
            else num_items_in_batch
        )
        return (
            functional.cross_entropy(active_logits, active_labels, reduction="sum")
            / denom
        )
    return functional.cross_entropy(active_logits, active_labels, reduction="mean")


def run_training_v2(
    *,
    model_id: str = DEFAULT_MODEL_ID,
    data_dir: Path = DEFAULT_DATA_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    max_seq_length: int = 2048,
    lora_r: int = 32,
    lora_alpha: int = 64,
    lora_dropout: float = 0.05,
    epochs: float = 3.0,
    learning_rate: float = 2e-4,
    per_device_batch_size: int = 4,
    grad_accum_steps: int = 4,
    eval_steps: int = 50,
    save_steps: int = 50,
    warmup_ratio: float = 0.05,
    seed: int = 2026,
    gradient_checkpointing: bool = False,
    export_gguf: bool = True,
    llama_cpp_dir: Path = Path("/tmp/llama-cpp-full"),
    dry_run: bool = False,
    llama_cpp_ref: str = DEFAULT_LLAMA_CPP_REF,
) -> dict[str, Any]:
    """Train LoRA SFT on Colab GPU (or validate end-to-end under `--dry-run`) and export GGUF."""

    train_path = data_dir / "train.jsonl"
    val_path = data_dir / "val.jsonl"
    train_rows = load_and_validate_chatml_split(train_path)
    val_rows = load_and_validate_chatml_split(val_path)

    output_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = output_dir / "adapter"
    merged_dir = output_dir / "merged-hf"
    gguf_dir = output_dir / "gguf"
    model_slug = f"styleos-expander-v2-{_slugify_model(model_id)}"
    gguf_plan = build_gguf_export_plan(
        merged_hf_dir=merged_dir,
        gguf_dir=gguf_dir,
        model_slug=model_slug,
        llama_cpp_dir=llama_cpp_dir,
        llama_cpp_ref=llama_cpp_ref,
    )

    if dry_run:
        offline_tok = make_offline_tokenize_fn()
        train_samples = [
            tokenize_chatml_for_assistant_sft(
                row["messages"], tokenize_fn=offline_tok, max_seq_length=max_seq_length
            )
            for row in train_rows
        ]
        val_samples = [
            tokenize_chatml_for_assistant_sft(
                row["messages"], tokenize_fn=offline_tok, max_seq_length=max_seq_length
            )
            for row in val_rows
        ]
        manifest: dict[str, Any] = {
            "schema_version": "2",
            "dry_run": True,
            "llama_cpp_ref": llama_cpp_ref,
            "llama_cpp_commit": None,
            "python_package_versions": _package_versions(),
            "model_id": model_id,
            "train_count": len(train_samples),
            "val_count": len(val_samples),
            "max_train_tokens_offline": max(len(s.input_ids) for s in train_samples),
            "max_val_tokens_offline": max(len(s.input_ids) for s in val_samples),
            "all_prompts_masked": all(
                all(lbl == -100 for lbl in s.labels[: s.prompt_len])
                and all(lbl != -100 for lbl in s.labels[s.prompt_len :])
                for s in (*train_samples, *val_samples)
            ),
            "lora": {
                "r": lora_r,
                "alpha": lora_alpha,
                "dropout": lora_dropout,
                "target_modules": list(DEFAULT_LORA_TARGET_MODULES),
            },
            "training": {
                "epochs": epochs,
                "learning_rate": learning_rate,
                "effective_batch_size": per_device_batch_size * grad_accum_steps,
                "max_seq_length": max_seq_length,
                "enable_thinking": False,
                "seed": seed,
            },
            "export_gguf": export_gguf,
            "gguf_plan": gguf_plan if export_gguf else None,
        }
        (output_dir / "training-manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return manifest

    llama_cpp_commit: str | None = None
    if export_gguf:
        preflight_gguf_toolchain(llama_cpp_dir=llama_cpp_dir)
        llama_cpp_commit = _prepare_llama_cpp(gguf_plan, llama_cpp_dir)
    started = time.perf_counter()
    torch: Any = importlib.import_module("torch")
    transformers: Any = importlib.import_module("transformers")
    peft: Any = importlib.import_module("peft")

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is required for live Colab training (use --dry-run offline)"
        )

    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    transformers.set_seed(seed)
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    hf_tok = make_hf_tokenize_fn(tokenizer)

    train_encoded = [
        tokenize_chatml_for_assistant_sft(
            row["messages"], tokenize_fn=hf_tok, max_seq_length=max_seq_length
        )
        for row in train_rows
    ]
    val_encoded = [
        tokenize_chatml_for_assistant_sft(
            row["messages"], tokenize_fn=hf_tok, max_seq_length=max_seq_length
        )
        for row in val_rows
    ]

    class _ListDataset:
        def __init__(self, samples: list[MaskedSftSample]) -> None:
            self._samples = samples

        def __len__(self) -> int:
            return len(self._samples)

        def __getitem__(self, idx: int) -> dict[str, list[int]]:
            item = self._samples[idx]
            return {
                "input_ids": item.input_ids,
                "attention_mask": item.attention_mask,
                "labels": item.labels,
            }

    pad_token_raw = tokenizer.pad_token_id
    if not isinstance(pad_token_raw, int):
        raise TypeError(
            "Tokenizer must expose an integer pad_token_id after EOS fallback"
        )
    pad_token_id = pad_token_raw

    def _collate(batch: list[dict[str, list[int]]]) -> dict[str, Any]:
        max_len = max(len(item["input_ids"]) for item in batch)
        input_ids: list[list[int]] = []
        attention_mask: list[list[int]] = []
        labels: list[list[int]] = []
        for item in batch:
            pad = max_len - len(item["input_ids"])
            input_ids.append(item["input_ids"] + [pad_token_id] * pad)
            attention_mask.append(item["attention_mask"] + [0] * pad)
            labels.append(item["labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    model_dtype, use_bf16, use_fp16 = _select_cuda_precision(torch)
    cap = torch.cuda.get_device_capability(0)
    precision_label = "bf16" if use_bf16 else "fp16"
    print(
        f"[train-v2] gpu={torch.cuda.get_device_name(0)} "
        f"sm={cap[0]}.{cap[1]} precision={precision_label}",
        flush=True,
    )
    base_model = transformers.AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=model_dtype,
        device_map="auto",
    )
    if gradient_checkpointing:
        base_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        base_model.enable_input_require_grads()
        base_model.config.use_cache = False

    lora_config = peft.LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=list(DEFAULT_LORA_TARGET_MODULES),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = peft.get_peft_model(base_model, lora_config)
    if use_fp16:
        for param in model.parameters():
            if param.requires_grad:
                param.data = param.data.to(torch.float32)

    effective_batch = max(1, per_device_batch_size * grad_accum_steps)
    steps_per_epoch = max(1, math.ceil(len(train_encoded) / effective_batch))
    total_optim_steps = max(1, math.ceil(steps_per_epoch * epochs))
    computed_warmup_steps = (
        max(1, math.ceil(total_optim_steps * warmup_ratio)) if warmup_ratio > 0 else 0
    )

    training_args = transformers.TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        num_train_epochs=epochs,
        learning_rate=learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=computed_warmup_steps,
        per_device_train_batch_size=per_device_batch_size,
        per_device_eval_batch_size=per_device_batch_size,
        gradient_accumulation_steps=grad_accum_steps,
        bf16=use_bf16,
        fp16=use_fp16,
        max_grad_norm=1.0,
        group_by_length=True,
        prediction_loss_only=True,
        dataloader_pin_memory=True,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        seed=seed,
        report_to="none",
        remove_unused_columns=False,
    )

    class _MaskedLmHeadTrainer(transformers.Trainer):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.model_accepts_loss_kwargs = True

        def compute_loss(
            self,
            model: Any,
            inputs: dict[str, Any],
            return_outputs: bool = False,
            num_items_in_batch: Any = None,
        ) -> Any:
            loss = compute_masked_lm_loss(
                model, inputs, num_items_in_batch=num_items_in_batch
            )
            return (loss, {"loss": loss}) if return_outputs else loss

    trainer = _MaskedLmHeadTrainer(
        model=model,
        args=training_args,
        train_dataset=_ListDataset(train_encoded),
        eval_dataset=_ListDataset(val_encoded),
        data_collator=_collate,
    )
    train_result = trainer.train()
    eval_metrics = trainer.evaluate()

    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    merged_dir.mkdir(parents=True, exist_ok=True)
    merged = model.merge_and_unload()
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(merged_dir))

    gguf_checksums: dict[str, str] | None = None
    if export_gguf:
        gguf_checksums = _export_gguf_artifacts(gguf_plan, llama_cpp_dir=llama_cpp_dir)

    live_manifest: dict[str, Any] = {
        "schema_version": "2",
        "dry_run": False,
        "llama_cpp_ref": llama_cpp_ref,
        "llama_cpp_commit": llama_cpp_commit,
        "python_package_versions": _package_versions(),
        "seed": seed,
        "model_id": model_id,
        "precision": precision_label,
        "compute_capability": f"{cap[0]}.{cap[1]}",
        "masked_lm_head_ce": True,
        "gpu": torch.cuda.get_device_name(0),
        "train_count": len(train_encoded),
        "val_count": len(val_encoded),
        "max_train_tokens": max(len(s.input_ids) for s in train_encoded),
        "max_val_tokens": max(len(s.input_ids) for s in val_encoded),
        "best_model_checkpoint": trainer.state.best_model_checkpoint,
        "train_loss": getattr(train_result, "training_loss", None),
        "eval_metrics": eval_metrics,
        "adapter_dir": str(adapter_dir),
        "merged_hf_dir": str(merged_dir),
        "gguf_outputs": gguf_plan["quant_outputs"] if export_gguf else None,
        "gguf_checksums": gguf_checksums,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    (output_dir / "training-manifest.json").write_text(
        json.dumps(live_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return live_manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--per-device-batch-size", type=int, default=4)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--eval-steps", type=int, default=50)
    parser.add_argument("--save-steps", type=int, default=50)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--no-export-gguf", action="store_true")
    parser.add_argument(
        "--llama-cpp-dir", type=Path, default=Path("/tmp/llama-cpp-full")
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--llama-cpp-ref", default=DEFAULT_LLAMA_CPP_REF)
    parser.add_argument("--print-colab-setup", action="store_true")
    args = parser.parse_args()
    if args.print_colab_setup:
        print(colab_setup_commands(args.llama_cpp_ref))
        return 0

    manifest = run_training_v2(
        model_id=args.model_id,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        max_seq_length=args.max_seq_length,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        per_device_batch_size=args.per_device_batch_size,
        grad_accum_steps=args.grad_accum_steps,
        eval_steps=args.eval_steps,
        save_steps=args.save_steps,
        warmup_ratio=args.warmup_ratio,
        seed=args.seed,
        gradient_checkpointing=args.gradient_checkpointing,
        export_gguf=not args.no_export_gguf,
        llama_cpp_dir=args.llama_cpp_dir,
        llama_cpp_ref=args.llama_cpp_ref,
        dry_run=args.dry_run,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
