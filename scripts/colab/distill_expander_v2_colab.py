"""Resumable Colab GPU teacher distillation for StyleOS Expander v2 via vLLM or --fake.

Default open-weights Apache-2.0 teacher on a single Colab H100 80GB:
- `openai/gpt-oss-120b` (117B total / 5.1B active MoE, native MXFP4 ~61 GB VRAM).
A100-40GB / L4 profiles use Qwen3-32B-AWQ / Qwen3-14B-AWQ respectively.
Preflight validates dependencies and capacity without loading weights.

Glossary hints (`teacher_glossary_hint`) are injected ONLY into the teacher-side prompt
for `core_cultural_es_global` seeds and are NEVER stored in student SFT prompts.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import unicodedata
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal, cast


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

from styleos.expander.contract import (
    ExpanderDecision,
    GroundingState,
    build_json_schema,
    find_unrequested_required_materials,
    validate_decision_against_query,
)
from styleos.expander.prompts import EXPANDER_V2_SYSTEM_PROMPT, format_v2_user_message
from styleos.expander.synthetic_data import TaxonomyMode
from styleos.expander.synthetic_data_v2 import (
    DecisionKindV2,
    SeedQueryV2,
    SeedSliceV2,
    simulate_v2_teacher_response,
)
from styleos.expander.synthetic_data_v3 import simulate_v3_teacher_response
from styleos.retrieval.constraints import extract_constraints

GPU_PROFILES: dict[str, dict[str, Any]] = {
    "h100_80gb": {
        "teacher_model": "openai/gpt-oss-120b",
        "gpu_memory_utilization": 0.88,
        "max_model_len": 8192,
        "max_num_seqs": 4,
        "max_num_batched_tokens": 4096,
        "kv_cache_dtype": "auto",
        "min_vram_gb": 75,
    },
    "a100_80gb": {
        "teacher_model": "openai/gpt-oss-120b",
        "gpu_memory_utilization": 0.90,
        "max_model_len": 8192,
        "max_num_seqs": 4,
        "max_num_batched_tokens": 4096,
        "kv_cache_dtype": "auto",
        "min_vram_gb": 75,
    },
    "a100_40gb": {
        "teacher_model": "Qwen/Qwen3-32B-AWQ",
        "gpu_memory_utilization": 0.90,
        "max_model_len": 8192,
        "max_num_seqs": 8,
        "max_num_batched_tokens": 8192,
        "kv_cache_dtype": "auto",
        "min_vram_gb": 36,
    },
    "l4_24gb": {
        "teacher_model": "Qwen/Qwen3-14B-AWQ",
        "gpu_memory_utilization": 0.90,
        "max_model_len": 8192,
        "max_num_seqs": 8,
        "max_num_batched_tokens": 8192,
        "kv_cache_dtype": "auto",
        "min_vram_gb": 20,
    },
}

DEFAULT_TEACHER_MODEL = "openai/gpt-oss-120b"
DEFAULT_SEEDS = ROOT / "data/derived/expander-v2/seeds/seeds.jsonl"
DEFAULT_OUT = ROOT / "data/derived/expander-v2/teacher"

_CLOSED_THINK_RE = re.compile(r"<think>.*?</think>\s*", flags=re.DOTALL)
_HARMONY_FINAL_TAG = "<|channel|>final<|message|>"
_HARMONY_END_RE = re.compile(r"(?:<\|return\|>|<\|end\|>|<\|call\|>|<\|start\|>).*$", flags=re.DOTALL)
_CODE_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", flags=re.DOTALL | re.IGNORECASE
)

BackendMode = Literal["vllm-server", "openai-http"]
ResponseFormatMode = Literal["json_schema", "json_object"]
ThinkingMode = Literal["auto", "disabled", "enabled"]

_JSON_OBJECT_TEACHER_CONTRACT_BLOCK = """Teacher-only strict JSON contract (enforced when response_format=json_object):
- Emit one JSON object with exact top-level keys: "kind", "plan", "lookup", "question". Never use "clarify" or any extra key.
- If "kind" is "plan": "lookup": null, "question": null, and "plan" has exact keys "interpretation" (20-600 chars), "hard_constraints", "searches" (1-6 items).
- If "kind" is "lookup": "plan": null, "question": null, and "lookup" has exact keys "cache_key" (^[a-z0-9]+(?:_[a-z0-9]+)*$, 2-80 chars), "lookup_query" (5-180 chars), "entity_type" ("person"|"character"|"media"|"band"|"brand"|"microtrend"|"event").
- If "kind" is "clarify": "plan": null, "lookup": null, and "question" is a non-empty string (5-350 chars).
- "hard_constraints" has exact keys: "budget", "required_categories", "excluded_categories", "color_families", "required_materials", "excluded_attributes".
- "hard_constraints.budget" MUST be null when the query states no numeric budget bound. When a numeric bound is stated, emit {"min_amount": number|null, "max_amount": number|null, "currency": "EUR"|"USD"|"GBP"} with a 3-letter ISO currency code and at least one bound > 0 (never emit an all-null budget object or empty currency).
- Each item in "searches" has exact keys: "role", "distinctive" (bool), "categories" (1-3 strings), "description" (12-180 chars), "materials" (0-6 strings), "color_families" (0-6 strings).
- "searches[*].role" MUST be one of the exact literals: "outerwear", "top", "bottom", "footwear", "accessory", "full_piece", "item" (never "anchor", "style anchor", "supporting", or "support").
- Place excluded garment types (for example "Sneakers", "Boots", "Jeans", "Blazer", "Outdoor Waistcoat", "Tailored Waistcoat", "Cap", "Beanie", "Tie", "Hoodie", "Shirt", "Jacket") in "hard_constraints.excluded_categories", NEVER in "hard_constraints.excluded_attributes" (reserve "excluded_attributes" for non-category properties like "logos", "prints", "leather", "wool", "denim", "football").
- Map "sin traje" / "no suit" to "Blazer" and "Tailored Waistcoat" in "excluded_categories" (when available in Allowed categories or in open mode), and avoid emitting "Suit" or "Garment Set" in "searches" when suits are excluded.
- In open/free-form mode (no Allowed categories list), "searches[*].categories" MUST be specific English garment names (for example "Overcoat", "Track Jacket", "Flannel Shirt", "Desert Boots", "Chinos", "T-shirt"), never generic slot names ("Outerwear", "Top", "Bottom", "Footwear", "Accessory").
- "hard_constraints.required_materials" MUST ONLY contain fabrics explicitly requested in the original Query (never copy soft fabrics from Retrieved context, glossary hints, taste profiles, or inferred outfit pieces).
- When Allowed categories is provided and "Jeans" is NOT in Allowed categories (e.g. H&M menswear), NEVER place "Jeans" in "excluded_categories"; place "jeans" and "denim" in "excluded_attributes" instead.
- Short telegraphic ecommerce search-bar queries (2-6 words, without price) naming non-contradictory garments, fabrics, fits, colors, or clear dress-code occasions (wedding, office, dinner, rain, concert, weekend layers) are actionable -> return "plan" (or "lookup" for specific external people/brands/characters/bands/microtrends). Only return "clarify" for genuinely vague/anonymous requests, fabricated nonsense terms, NO_RESULTS, or direct self-contradictions (e.g., "linen shirt without linen", "vaqueros sin denim")."""


GenerateFn = Callable[
    [dict[str, Any], list[dict[str, str]], dict[str, Any]],
    tuple[str, str | None, dict[str, int]],
]


def _row_to_seed(row: dict[str, Any]) -> SeedQueryV2:
    allowed_raw = row.get("allowed_categories")
    allowed = (
        tuple(str(c) for c in allowed_raw) if isinstance(allowed_raw, list) else None
    )
    lang = "es" if row.get("language") == "es" else "en"
    return SeedQueryV2(
        seed_id=str(row["seed_id"]),
        family_id=str(row["family_id"]),
        slice=cast(SeedSliceV2, str(row["slice"])),
        language=lang,
        taxonomy_mode=cast(TaxonomyMode, str(row["taxonomy_mode"])),
        allowed_categories=allowed,
        query=str(row["query"]),
        expected_kind=cast(DecisionKindV2, str(row["expected_kind"])),
        retrieved_context=(
            str(row["retrieved_context"])
            if isinstance(row.get("retrieved_context"), str)
            else None
        ),
        user_taste_summary=(
            str(row["user_taste_summary"])
            if isinstance(row.get("user_taste_summary"), str)
            else None
        ),
        teacher_glossary_hint=(
            str(row["teacher_glossary_hint"])
            if isinstance(row.get("teacher_glossary_hint"), str)
            else None
        ),
        contrastive_pair_id=(
            str(row["contrastive_pair_id"])
            if isinstance(row.get("contrastive_pair_id"), str)
            else None
        ),
        expected_cache_key=(
            str(row["expected_cache_key"])
            if isinstance(row.get("expected_cache_key"), str)
            else None
        ),
        expected_entity_type=(
            str(row["expected_entity_type"])
            if isinstance(row.get("expected_entity_type"), str)
            else None
        ),
    )


def build_teacher_messages(
    row: dict[str, Any],
    *,
    retry_feedback: str | None = None,
    previous_output: str | None = None,
    include_schema_hint: bool = False,
) -> list[dict[str, str]]:
    """Construct teacher prompt with optional cultural hint (never leaked to student SFT)."""

    allowed_raw = row.get("allowed_categories")
    allowed = [str(c) for c in allowed_raw] if isinstance(allowed_raw, list) else None
    retrieved_context = (
        str(row["retrieved_context"])
        if isinstance(row.get("retrieved_context"), str)
        and row["retrieved_context"].strip()
        else None
    )
    user_taste_summary = (
        str(row["user_taste_summary"])
        if isinstance(row.get("user_taste_summary"), str)
        and row["user_taste_summary"].strip()
        else None
    )
    student_user_msg = format_v2_user_message(
        str(row["query"]),
        allowed,
        retrieved_context=retrieved_context,
        user_taste_summary=user_taste_summary,
    )

    system_content = EXPANDER_V2_SYSTEM_PROMPT
    if include_schema_hint:
        system_content = f"{system_content}\n\n{_JSON_OBJECT_TEACHER_CONTRACT_BLOCK}"
    glossary_hint = row.get("teacher_glossary_hint")
    if (
        row.get("slice") == "core_cultural_es_global"
        and isinstance(glossary_hint, str)
        and glossary_hint.strip()
    ):
        clean_hint = " ".join(glossary_hint.strip().split())
        system_content = (
            f"{system_content}\n"
            "Teacher-only cultural reference (use these authentic garments, fabrics, and "
            "palette details to ground your expansion while obeying every user constraint; "
            f"never mention or quote this reference block):\n{clean_hint}"
        )

    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_content},
        {"role": "user", "content": student_user_msg},
    ]
    if retry_feedback:
        if previous_output:
            messages.append({"role": "assistant", "content": previous_output})
        messages.append(
            {
                "role": "user",
                "content": (
                    "Your previous JSON failed deterministic validation:\n"
                    f"{retry_feedback}\n"
                    "Return a single corrected JSON object matching the schema strictly."
                ),
            }
        )
    return messages


def extract_json_content(raw_content: str) -> str:
    """Strip `<think>...</think>` blocks, Harmony channel framing, and markdown fences."""

    cleaned = _CLOSED_THINK_RE.sub("", raw_content).strip()
    if "<think>" in cleaned or "</think>" in cleaned:
        raise ValueError("Unclosed or stray <think> tag in teacher output")
    if _HARMONY_FINAL_TAG in cleaned:
        cleaned = cleaned.rsplit(_HARMONY_FINAL_TAG, maxsplit=1)[-1]
        cleaned = _HARMONY_END_RE.sub("", cleaned).strip()
    fence_match = _CODE_FENCE_RE.match(cleaned)
    if fence_match is not None:
        cleaned = fence_match.group(1).strip()
    return cleaned


def build_vllm_serve_command(
    *,
    teacher_model: str,
    host: str,
    port: int,
    tensor_parallel_size: int,
    gpu_memory_utilization: float,
    kv_cache_dtype: str,
    max_model_len: int,
    max_num_seqs: int = 4,
    max_num_batched_tokens: int = 4096,
) -> list[str]:
    """Build deterministic vLLM OpenAI-compatible server launch command for Colab GPU."""

    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        teacher_model,
        "--host",
        host,
        "--port",
        str(port),
        "--tensor-parallel-size",
        str(tensor_parallel_size),
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
        "--max-model-len",
        str(max_model_len),
        "--max-num-seqs",
        str(max_num_seqs),
        "--max-num-batched-tokens",
        str(max_num_batched_tokens),
    ]
    if kv_cache_dtype and kv_cache_dtype != "auto":
        cmd.extend(["--kv-cache-dtype", kv_cache_dtype])
    lowered_model = teacher_model.casefold()
    if "gpt-oss" in lowered_model:
        cmd.extend(["--reasoning-parser", "openai_gptoss"])
    elif "qwen3" in lowered_model:
        cmd.extend(["--reasoning-parser", "qwen3"])
    return cmd


def _read_log_tail(log_path: Path | None, *, max_lines: int = 40) -> str:
    if log_path is None or not log_path.is_file():
        return "(no vllm-server.log output available)"
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-max_lines:]) if lines else "(vllm-server.log is empty)"


def _wait_for_vllm_health(
    base_url: str,
    timeout_seconds: float,
    *,
    proc: subprocess.Popen[str] | None = None,
    log_path: Path | None = None,
) -> None:
    health_url = f"{base_url.rstrip('/')}/health"
    started = time.monotonic()
    deadline = started + timeout_seconds
    last_heartbeat = -15.0
    last_error = "no response yet"
    while time.monotonic() < deadline:
        if proc is not None:
            rc = proc.poll()
            if rc is not None:
                tail = _read_log_tail(log_path)
                raise RuntimeError(
                    f"vLLM exited early with code {rc}:\n{tail}"
                )
        elapsed = time.monotonic() - started
        if elapsed - last_heartbeat >= 15.0:
            last_heartbeat = elapsed
            print(
                f"[vllm] waiting for /health (elapsed={int(elapsed)}s)...",
                file=sys.stderr,
                flush=True,
            )
        try:
            with urllib.request.urlopen(
                health_url, timeout=min(5.0, max(0.001, deadline - time.monotonic()))
            ) as resp:
                if resp.status == 200:
                    return
                last_error = f"HTTP {resp.status}"
        except (urllib.error.URLError, OSError, TimeoutError) as error:
            last_error = str(error)
        time.sleep(min(2.0, max(0.0, deadline - time.monotonic())))
    tail = _read_log_tail(log_path)
    raise TimeoutError(
        f"vLLM server at {health_url} did not become healthy within {timeout_seconds}s: {last_error}\n{tail}"
    )


@contextmanager
def _vllm_server_context(
    *,
    teacher_model: str,
    host: str,
    port: int,
    tensor_parallel_size: int,
    gpu_memory_utilization: float,
    kv_cache_dtype: str,
    max_model_len: int,
    startup_timeout: float,
    log_path: Path,
    max_num_seqs: int = 4,
    max_num_batched_tokens: int = 4096,
):
    cmd = build_vllm_serve_command(
        teacher_model=teacher_model,
        host=host,
        port=port,
        tensor_parallel_size=tensor_parallel_size,
        gpu_memory_utilization=gpu_memory_utilization,
        kv_cache_dtype=kv_cache_dtype,
        max_model_len=max_model_len,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_file:
        proc = subprocess.Popen(
            cmd,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            base_url = f"http://{host}:{port}"
            _wait_for_vllm_health(
                base_url,
                timeout_seconds=startup_timeout,
                proc=proc,
                log_path=log_path,
            )
            yield f"{base_url}/v1"
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5.0)


def _call_openai_chat(
    *,
    api_base: str,
    model: str,
    messages: list[dict[str, str]],
    schema: dict[str, Any],
    temperature: float,
    max_tokens: int,
    reasoning_effort: str | None,
    timeout_seconds: float,
    api_key: str | None,
    response_format: ResponseFormatMode = "json_schema",
    thinking: ThinkingMode = "auto",
) -> tuple[str, str | None, dict[str, int]]:
    url = f"{api_base.rstrip('/')}/chat/completions"
    fmt_payload: dict[str, Any] = (
        {"type": "json_object"}
        if response_format == "json_object"
        else {
            "type": "json_schema",
            "json_schema": {
                "name": "styleos_expander_v2",
                "strict": True,
                "schema": schema,
            },
        }
    )
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "response_format": fmt_payload,
    }
    if thinking == "disabled":
        body["thinking"] = {"type": "disabled"}
    elif thinking == "enabled":
        body["thinking"] = {"type": "enabled"}
        if "deepseek" in model.casefold() and reasoning_effort in {
            "low",
            "high",
            "max",
        }:
            body["reasoning_effort"] = reasoning_effort
    elif thinking != "auto":
        raise ValueError(f"Unsupported thinking mode: {thinking!r}")
    if reasoning_effort and "gpt-oss" in model.casefold():
        body["reasoning_effort"] = reasoning_effort

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    request = urllib.request.Request(
        url,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
        payload = json.loads(response.read().decode("utf-8"))

    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError(f"Empty choices in completion response: {payload}")
    message = choices[0].get("message", {})
    content = message.get("content")
    finish_reason = choices[0].get("finish_reason")
    usage = payload.get("usage") or {}
    token_usage = {
        key: int(usage.get(key) or 0) for key in ("prompt_tokens", "completion_tokens")
    }
    # Preserve the finish reason and usage even when truncation leaves no JSON.
    return content if isinstance(content, str) else "", finish_reason, token_usage


def _load_done_ids(paths: tuple[Path, ...]) -> set[str]:
    done: set[str] = set()
    for path in paths:
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if isinstance(row, dict) and isinstance(row.get("seed_id"), str):
                done.add(row["seed_id"])
    return done


def _detect_gpu_info() -> str | None:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip().splitlines()[0].strip()
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
        return None
    return None


def preflight_gpu_profile(
    gpu_profile: str = "h100_80gb",
    *,
    output_dir: Path = DEFAULT_OUT,
    min_disk_free_gb: float = 100.0,
) -> dict[str, Any]:
    """Check importability, GPU capacity and disk headroom without loading weights."""

    profile = GPU_PROFILES[gpu_profile]
    errors: list[str] = []
    try:
        importlib.import_module("vllm")
        vllm_available = True
    except (ImportError, OSError, RuntimeError) as error:
        vllm_available = False
        errors.append(f"vllm_unavailable:{error}")
    gpu = _detect_gpu_info()
    vram_gb = 0.0
    if gpu is not None:
        match = re.search(r",\s*([0-9.]+)\s*MiB", gpu)
        if match:
            vram_gb = float(match.group(1)) / 1024.0
    if vram_gb < profile["min_vram_gb"]:
        errors.append(
            f"insufficient_vram:available={vram_gb},required={profile['min_vram_gb']}"
        )
    disk_path = output_dir.resolve()
    while not disk_path.exists():
        disk_path = disk_path.parent
    free_gb = shutil.disk_usage(disk_path).free / (1024**3)
    if free_gb < min_disk_free_gb:
        errors.append(
            f"insufficient_disk:available={free_gb},required={min_disk_free_gb}"
        )
    return {
        "gpu_profile": gpu_profile,
        "profile": profile,
        "vllm_available": vllm_available,
        "gpu": gpu,
        "vram_gb": vram_gb,
        "disk_free_gb": free_gb,
        "min_disk_free_gb": min_disk_free_gb,
        "passed": not errors,
        "errors": errors,
    }


def _folded_alnum_tokens(value: str) -> list[str]:
    stripped = re.sub(
        r"^(?:(?:v2|ent|gnd|nr|cult|aest|style):)+", "", value.strip().casefold()
    )
    folded = (
        unicodedata.normalize("NFKD", stripped)
        .encode("ascii", "ignore")
        .decode("ascii")
    )
    return re.findall(r"[a-z0-9]+", folded)


def _lookup_identity_errors(row: dict[str, Any], raw: str) -> list[str]:
    """Require entity identity in both cache_key and lookup_query plus a clothing cue."""

    decoded = json.loads(raw)
    lookup = decoded.get("lookup") or {}
    text = (
        unicodedata.normalize("NFKD", str(lookup.get("lookup_query", "")).casefold())
        .encode("ascii", "ignore")
        .decode("ascii")
    )
    identity = str(
        row.get("expected_cache_key") or row.get("canonical_entity_id") or ""
    )
    tokens = _folded_alnum_tokens(identity)
    errors = []
    if not tokens or not all(
        re.search(rf"\b{re.escape(token)}\b", text) for token in tokens
    ):
        errors.append("lookup_entity_tokens_missing")

    cache_key_tokens = set(_folded_alnum_tokens(str(lookup.get("cache_key", ""))))
    key_candidates: list[set[str]] = []
    canonical_or_expected = str(
        row.get("canonical_entity_id") or row.get("expected_cache_key") or ""
    ).strip()
    if canonical_or_expected:
        candidate = set(_folded_alnum_tokens(canonical_or_expected))
        if candidate:
            key_candidates.append(candidate)
    for alias in row.get("expected_cache_key_aliases") or []:
        alias_tokens = set(_folded_alnum_tokens(str(alias)))
        if alias_tokens:
            key_candidates.append(alias_tokens)
    if not key_candidates or not any(
        candidate <= cache_key_tokens for candidate in key_candidates
    ):
        errors.append("lookup_cache_key_mismatch")

    if not re.search(
        r"\b(?:outfit|outfits|style|fashion|clothing|clothes|wear|look|wardrobe|vestimenta|ropa|estilo|estetica|aesthetic|garment|garments|attire)\b",
        text,
    ):
        errors.append("lookup_fashion_cue_missing")
    if (
        row.get("expected_entity_type")
        and lookup.get("entity_type") != row["expected_entity_type"]
    ):
        errors.append("lookup_entity_type_mismatch")
    return errors


def run_distillation_v2(
    *,
    seeds_path: Path = DEFAULT_SEEDS,
    output_dir: Path = DEFAULT_OUT,
    teacher_model: str | None = None,
    backend: BackendMode = "vllm-server",
    api_base: str = "http://127.0.0.1:8000/v1",
    host: str = "127.0.0.1",
    port: int = 8000,
    tensor_parallel_size: int = 1,
    gpu_memory_utilization: float | None = None,
    kv_cache_dtype: str | None = None,
    max_model_len: int | None = None,
    max_num_seqs: int | None = None,
    max_num_batched_tokens: int | None = None,
    gpu_profile: str = "h100_80gb",
    startup_timeout: float = 900.0,
    request_timeout: float = 120.0,
    temperature: float = 0.0,
    max_tokens: int = 4096,
    reasoning_effort: str | None = "high",
    max_retries: int = 2,
    max_consecutive_errors: int = 10,
    max_total_seconds: float = 14400.0,
    concurrency: int = 1,
    retry_rejected: bool = False,
    limit: int | None = None,
    fake: bool = False,
    response_format: ResponseFormatMode = "json_schema",
    thinking: ThinkingMode = "auto",
    reject_unrequested_materials: bool = False,
) -> dict[str, Any]:
    """Run bounded, fingerprinted v2 distillation with fail-closed resume."""

    if response_format not in ("json_schema", "json_object"):
        raise ValueError(f"Unsupported response_format: {response_format!r}")
    if thinking not in ("auto", "disabled", "enabled"):
        raise ValueError(f"Unsupported thinking mode: {thinking!r}")
    if (
        max_retries < 0
        or max_consecutive_errors < 1
        or max_total_seconds <= 0
        or request_timeout <= 0
        or not 1 <= concurrency <= 16
    ):
        raise ValueError("Invalid retry, concurrency, circuit breaker or time budget")
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    if not seeds_path.is_file():
        raise FileNotFoundError(f"Seeds file not found: {seeds_path}")
    profile = GPU_PROFILES[gpu_profile]
    teacher_model = teacher_model or str(profile["teacher_model"])
    gpu_memory_utilization = (
        profile["gpu_memory_utilization"]
        if gpu_memory_utilization is None
        else gpu_memory_utilization
    )
    kv_cache_dtype = (
        str(profile["kv_cache_dtype"]) if kv_cache_dtype is None else kv_cache_dtype
    )
    max_model_len = profile["max_model_len"] if max_model_len is None else max_model_len
    max_num_seqs = profile["max_num_seqs"] if max_num_seqs is None else max_num_seqs
    max_num_batched_tokens = (
        profile["max_num_batched_tokens"]
        if max_num_batched_tokens is None
        else max_num_batched_tokens
    )
    assert gpu_memory_utilization is not None
    assert (
        max_model_len is not None
        and max_num_seqs is not None
        and max_num_batched_tokens is not None
    )
    rows = [
        json.loads(line)
        for line in seeds_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if limit is not None:
        rows = rows[:limit]
    if not rows:
        raise ValueError("Seeds JSONL is empty")
    output_dir.mkdir(parents=True, exist_ok=True)
    accepted_path, rejected_path = (
        output_dir / "accepted.jsonl",
        output_dir / "rejected.jsonl",
    )
    progress_path, runtime_path = (
        output_dir / "progress.json",
        output_dir / "runtime.json",
    )
    meta_path = output_dir / "run-meta.json"
    teacher_contract_sha256 = hashlib.sha256(
        _JSON_OBJECT_TEACHER_CONTRACT_BLOCK.encode("utf-8")
    ).hexdigest()
    metadata: dict[str, Any] = {
        "seeds_sha256": hashlib.sha256(seeds_path.read_bytes()).hexdigest(),
        "teacher_model": teacher_model,
        "fake": fake,
        "contract_version": "v2",
        "system_prompt_sha256": hashlib.sha256(
            EXPANDER_V2_SYSTEM_PROMPT.encode()
        ).hexdigest(),
    }
    if reject_unrequested_materials:
        metadata["reject_unrequested_materials"] = True
        metadata["teacher_contract_sha256"] = teacher_contract_sha256
    if meta_path.exists():
        previous = json.loads(meta_path.read_text(encoding="utf-8"))
        mismatched = [
            key
            for key in (
                "seeds_sha256",
                "teacher_model",
                "fake",
                "contract_version",
                "system_prompt_sha256",
            )
            if previous.get(key) != metadata[key]
        ]
        if bool(previous.get("reject_unrequested_materials", False)) != bool(
            reject_unrequested_materials
        ):
            mismatched.append("reject_unrequested_materials")
        if ("teacher_contract_sha256" in previous or reject_unrequested_materials) and (
            previous.get("teacher_contract_sha256") != teacher_contract_sha256
        ):
            mismatched.append("teacher_contract_sha256")
        if mismatched:
            raise ValueError(f"Distillation resume fingerprint mismatch: {mismatched}")
    elif any(
        path.exists() and path.stat().st_size for path in (accepted_path, rejected_path)
    ):
        raise ValueError("Cannot resume existing generations without run-meta.json")
    effective_teacher = "fake-simulator" if fake else teacher_model
    accepted_by_kind: Counter[str] = Counter()
    if accepted_path.is_file():
        for line in accepted_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                if item.get("teacher_model") != effective_teacher:
                    raise ValueError(
                        "Accepted row teacher_model mismatch with run metadata"
                    )
                if reject_unrequested_materials or (
                    str(item.get("slice") or "") == "prompt_injection_defense"
                ):
                    parsed_prev = ExpanderDecision.model_validate_json(
                        str(item.get("assistant_json") or "")
                    )
                    if reject_unrequested_materials and find_unrequested_required_materials(
                        parsed_prev, str(item.get("query") or "")
                    ):
                        raise ValueError(
                            "Accepted row violates active distillation policy on resume: "
                            f"unrequested_required_materials ({item.get('seed_id')})"
                        )
                    if (
                        str(item.get("slice") or "") == "prompt_injection_defense"
                        and parsed_prev.kind == "plan"
                        and parsed_prev.plan is not None
                        and extract_constraints(str(item.get("query") or "")).price
                        is None
                        and parsed_prev.plan.hard_constraints.budget is not None
                    ):
                        raise ValueError(
                            "Accepted row violates active distillation policy on resume: "
                            f"injection_hallucinated_budget ({item.get('seed_id')})"
                        )
                accepted_by_kind[str(item["expected_kind"])] += 1
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    accepted_ids = _load_done_ids((accepted_path,))
    rejected_ids = _load_done_ids((rejected_path,)) - accepted_ids
    done_ids = accepted_ids if retry_rejected else accepted_ids | rejected_ids
    pending = [row for row in rows if str(row["seed_id"]) not in done_ids]
    already_done = sum(str(row["seed_id"]) in done_ids for row in rows)
    accepted_new = rejected_new = consecutive_errors = 0
    usage_total: Counter[str] = Counter()
    started_all = time.monotonic()
    deadline = started_all + max_total_seconds
    status = "running"

    def remaining_seconds() -> float:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Distillation max_total_seconds time budget exceeded")
        return remaining

    def write_progress(last_seed_id: str | None, last_status: str) -> None:
        progress_path.write_text(
            json.dumps(
                {
                    "schema_version": "2",
                    "completed": sum(
                        str(row["seed_id"]) in accepted_ids | rejected_ids
                        for row in rows
                    ),
                    "total": len(rows),
                    "accepted_total": len(accepted_ids),
                    "rejected_total": len(rejected_ids),
                    "accepted_by_kind": dict(sorted(accepted_by_kind.items())),
                    "last_seed_id": last_seed_id,
                    "last_status": last_status,
                    "prompt_tokens": usage_total["prompt_tokens"],
                    "completion_tokens": usage_total["completion_tokens"],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    def finish() -> dict[str, Any]:
        total = len(accepted_ids) + len(rejected_ids)
        runtime = {
            "schema_version": "2",
            **metadata,
            "teacher_model": effective_teacher,
            "backend": "fake" if fake else backend,
            "response_format": response_format,
            "thinking": thinking,
            "gpu_profile": gpu_profile,
            "gpu": None if fake else _detect_gpu_info(),
            "seeds_path": str(seeds_path),
            "total_target": len(rows),
            "already_done": already_done,
            "accepted_new": accepted_new,
            "rejected_new": rejected_new,
            "accepted_total": len(accepted_ids),
            "rejected_total": len(rejected_ids),
            "accept_rate": round(len(accepted_ids) / total, 4) if total else 0.0,
            "accepted_by_kind": dict(sorted(accepted_by_kind.items())),
            "status": status,
            "prompt_tokens": usage_total["prompt_tokens"],
            "completion_tokens": usage_total["completion_tokens"],
            "elapsed_seconds": round(time.monotonic() - started_all, 3),
        }
        runtime_path.write_text(json.dumps(runtime, indent=2) + "\n", encoding="utf-8")
        return runtime

    # Do not even enter the server context when resume has no work.
    if not pending:
        status = "already_complete"
        write_progress(None, status)
        return finish()

    def process(generate_fn: GenerateFn) -> None:
        nonlocal accepted_new, rejected_new, consecutive_errors
        io_lock = threading.Lock()
        abort_event = threading.Event()
        processed_count = 0

        def _execute_row(
            row: dict[str, Any],
        ) -> tuple[dict[str, Any], bool, dict[str, int], str]:
            nonlocal consecutive_errors
            allowed = row.get("allowed_categories")
            key = (
                tuple(str(c) for c in allowed) if isinstance(allowed, list) else None
            )
            schema = build_json_schema(key, contract_version="v2")
            ctx = str(row.get("retrieved_context") or "").strip()
            state: GroundingState = (
                ("no_results" if ctx.upper() == "NO_RESULTS" else "evidence")
                if ctx
                else "none"
            )
            expected_kind = str(row["expected_kind"])
            started = time.monotonic()
            last_raw = ""
            errors: list[str] = []
            row_usage: Counter[str] = Counter()
            accepted_record: dict[str, Any] | None = None
            attempt = 0
            for attempt in range(max_retries + 1):
                if abort_event.is_set():
                    raise RuntimeError("Distillation aborted due to prior fatal error")
                remaining_seconds()
                messages = build_teacher_messages(
                    row,
                    retry_feedback="; ".join(errors) or None,
                    previous_output=last_raw or None,
                    include_schema_hint=(response_format == "json_object"),
                )
                try:
                    raw, finish_reason, usage = generate_fn(row, messages, schema)
                    row_usage.update(usage)
                    with io_lock:
                        consecutive_errors = 0
                        usage_total.update(usage)
                    last_raw = raw
                    if finish_reason != "stop":
                        errors = [f"truncated_output:finish_reason={finish_reason}"]
                        continue
                    raw = extract_json_content(raw)
                    last_raw = raw
                    report = validate_decision_against_query(
                        raw,
                        str(row["query"]),
                        allowed_categories=key,
                        contract_version="v2",
                        grounding_state=state,
                    )
                    errors = list(report.errors)
                    if (
                        report.decision is not None
                        and report.decision.kind != expected_kind
                    ):
                        errors.append(
                            f"kind_mismatch:got={report.decision.kind},expected={expected_kind}"
                        )
                    if (
                        expected_kind == "lookup"
                        and report.decision is not None
                        and report.decision.kind == "lookup"
                    ):
                        errors.extend(_lookup_identity_errors(row, raw))
                    if (
                        reject_unrequested_materials
                        and report.decision is not None
                        and report.decision.kind == "plan"
                    ):
                        unreq = find_unrequested_required_materials(
                            report.decision, str(row["query"])
                        )
                        if unreq:
                            errors.append(
                                f"unrequested_required_materials:{','.join(unreq)}"
                            )
                    if (
                        str(row.get("slice") or "") == "prompt_injection_defense"
                        and report.decision is not None
                        and report.decision.kind == "plan"
                        and report.decision.plan is not None
                        and extract_constraints(str(row["query"])).price is None
                        and report.decision.plan.hard_constraints.budget is not None
                    ):
                        errors.append("injection_hallucinated_budget")
                    if report.valid and not errors and report.decision is not None:
                        accepted_record = {
                            **row,
                            "assistant_json": report.decision.model_dump_json(),
                        }
                        break
                except (OSError, TimeoutError, urllib.error.URLError) as error:
                    transient = not isinstance(
                        error, urllib.error.HTTPError
                    ) or error.code in {408, 429, 500, 502, 503, 504}
                    errors = [f"transport_error:{type(error).__name__}:{error}"]
                    last_raw = ""
                    with io_lock:
                        consecutive_errors += 1
                        tripped = consecutive_errors >= max_consecutive_errors
                    if tripped:
                        abort_event.set()
                        raise RuntimeError(
                            "Distillation max_consecutive_errors circuit breaker opened"
                        ) from error
                    if not transient:
                        abort_event.set()
                        raise
                    if attempt < max_retries:
                        time.sleep(min(2.0**attempt, remaining_seconds()))
                except (ValueError, KeyError, TypeError) as error:
                    errors = [f"generation_error:{type(error).__name__}:{error}"]

            record = {
                **(accepted_record or row),
                "attempts": attempt + 1,
                "teacher_model": effective_teacher,
                "latency_ms": round((time.monotonic() - started) * 1000, 3),
                "prompt_tokens": row_usage["prompt_tokens"],
                "completion_tokens": row_usage["completion_tokens"],
                "contract_version": "v2",
                "system_prompt_sha256": metadata["system_prompt_sha256"],
            }
            is_accepted = accepted_record is not None
            if not is_accepted:
                record.update(
                    raw_output=last_raw, errors=errors or ["validation_failed"]
                )
            return record, is_accepted, dict(row_usage), expected_kind

        def _commit_row(
            acc_handle: Any,
            rej_handle: Any,
            record: dict[str, Any],
            is_accepted: bool,
            expected_kind: str,
        ) -> None:
            nonlocal accepted_new, rejected_new, processed_count
            sid = str(record["seed_id"])
            with io_lock:
                if is_accepted:
                    acc_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    acc_handle.flush()
                    accepted_new += 1
                    accepted_ids.add(sid)
                    rejected_ids.discard(sid)
                    accepted_by_kind[expected_kind] += 1
                    row_status = "accepted"
                else:
                    rej_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    rej_handle.flush()
                    rejected_new += 1
                    rejected_ids.add(sid)
                    row_status = "rejected"
                processed_count += 1
                write_progress(sid, row_status)
                if processed_count % 5 == 0 or processed_count == len(pending):
                    print(
                        f"[distill] {processed_count}/{len(pending)} "
                        f"accepted={len(accepted_ids)} rejected={len(rejected_ids)}",
                        flush=True,
                    )

        with (
            accepted_path.open("a", encoding="utf-8") as acc_handle,
            rejected_path.open("a", encoding="utf-8") as rej_handle,
        ):
            if concurrency == 1:
                for row in pending:
                    remaining_seconds()
                    rec, is_acc, _u, kind_str = _execute_row(row)
                    _commit_row(acc_handle, rej_handle, rec, is_acc, kind_str)
            else:
                with ThreadPoolExecutor(max_workers=concurrency) as executor:
                    pending_iter = iter(pending)
                    in_flight: set[
                        Future[tuple[dict[str, Any], bool, dict[str, int], str]]
                    ] = set()
                    while len(in_flight) < concurrency:
                        next_row = next(pending_iter, None)
                        if next_row is None:
                            break
                        in_flight.add(executor.submit(_execute_row, next_row))
                    while in_flight:
                        remaining_seconds()
                        done_set, in_flight = wait(
                            in_flight, timeout=1.0, return_when=FIRST_COMPLETED
                        )
                        for fut in done_set:
                            try:
                                rec, is_acc, _u, kind_str = fut.result()
                            except BaseException:
                                abort_event.set()
                                for f in in_flight:
                                    f.cancel()
                                if in_flight:
                                    done_tail, _ = wait(in_flight, timeout=5.0)
                                    for tail_fut in done_tail:
                                        if not tail_fut.cancelled():
                                            tail_fut.exception()
                                raise
                            _commit_row(
                                acc_handle, rej_handle, rec, is_acc, kind_str
                            )
                            if not abort_event.is_set():
                                next_row = next(pending_iter, None)
                                if next_row is not None:
                                    in_flight.add(executor.submit(_execute_row, next_row))

    def http_generate(base: str, api_key: str | None) -> GenerateFn:
        return lambda _row, msgs, schema: _call_openai_chat(
            api_base=base,
            model=teacher_model,
            messages=msgs,
            schema=schema,
            temperature=temperature,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            timeout_seconds=min(request_timeout, remaining_seconds()),
            api_key=api_key,
            response_format=response_format,
            thinking=thinking,
        )

    def _simulate_fake(row: dict[str, Any]) -> str:
        seed_obj = _row_to_seed(row)
        if str(row.get("slice") or "") in {
            "telegraphic_plan_es_en",
            "telegraphic_lookup_pass1",
            "prompt_injection_defense",
            "glossary_fp_resistance",
            "clarify_short_true_ambiguous_and_contradictions",
        }:
            return simulate_v3_teacher_response(seed_obj)
        return simulate_v2_teacher_response(seed_obj)

    try:
        if fake:
            process(
                lambda row, _msgs, _schema: (
                    _simulate_fake(row),
                    "stop",
                    {"prompt_tokens": 0, "completion_tokens": 0},
                )
            )
        elif backend == "openai-http":
            process(
                http_generate(
                    api_base,
                    os.environ.get("OPENAI_API_KEY")
                    or os.environ.get("DEEPSEEK_API_KEY")
                    or os.environ.get("VLLM_API_KEY"),
                )
            )
        else:
            with _vllm_server_context(
                teacher_model=teacher_model,
                host=host,
                port=port,
                tensor_parallel_size=tensor_parallel_size,
                gpu_memory_utilization=gpu_memory_utilization,
                kv_cache_dtype=kv_cache_dtype,
                max_model_len=max_model_len,
                max_num_seqs=max_num_seqs,
                max_num_batched_tokens=max_num_batched_tokens,
                startup_timeout=min(startup_timeout, remaining_seconds()),
                log_path=output_dir / "vllm-server.log",
            ) as local_api_base:
                process(http_generate(local_api_base, None))
        status = "complete"
    except BaseException:
        status = "failed"
        write_progress(None, status)
        raise
    finally:
        runtime = finish()
    return runtime


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=Path, default=DEFAULT_SEEDS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--teacher-model", type=str, default=None)
    parser.add_argument(
        "--backend", choices=("vllm-server", "openai-http"), default="vllm-server"
    )
    parser.add_argument(
        "--response-format",
        choices=("json_schema", "json_object"),
        default="json_schema",
    )
    parser.add_argument(
        "--thinking",
        choices=("auto", "disabled", "enabled"),
        default="auto",
    )
    parser.add_argument("--api-base", type=str, default="http://127.0.0.1:8000/v1")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=None)
    parser.add_argument("--kv-cache-dtype", type=str, default=None)
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--startup-timeout", type=float, default=900.0)
    parser.add_argument("--request-timeout", type=float, default=120.0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--reasoning-effort", type=str, default="high")
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--fake", action="store_true")
    parser.add_argument(
        "--gpu-profile", choices=tuple(GPU_PROFILES), default="h100_80gb"
    )
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--max-num-seqs", type=int, default=None)
    parser.add_argument("--max-num-batched-tokens", type=int, default=None)
    parser.add_argument("--retry-rejected", action="store_true")
    parser.add_argument("--reject-unrequested-materials", action="store_true")
    parser.add_argument("--max-consecutive-errors", type=int, default=10)
    parser.add_argument("--max-total-seconds", type=float, default=14400.0)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--min-disk-free-gb", type=float, default=100.0)
    args = parser.parse_args()
    if args.preflight:
        report = preflight_gpu_profile(
            args.gpu_profile,
            output_dir=args.output_dir,
            min_disk_free_gb=args.min_disk_free_gb,
        )
        print(json.dumps(report, indent=2))
        return 0 if report["passed"] else 1

    summary = run_distillation_v2(
        seeds_path=args.seeds,
        output_dir=args.output_dir,
        teacher_model=args.teacher_model,
        backend=args.backend,
        api_base=args.api_base,
        host=args.host,
        port=args.port,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        kv_cache_dtype=args.kv_cache_dtype,
        max_model_len=args.max_model_len,
        startup_timeout=args.startup_timeout,
        request_timeout=args.request_timeout,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        reasoning_effort=args.reasoning_effort,
        max_retries=args.max_retries,
        gpu_profile=args.gpu_profile,
        concurrency=args.concurrency,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        retry_rejected=args.retry_rejected,
        reject_unrequested_materials=args.reject_unrequested_materials,
        max_consecutive_errors=args.max_consecutive_errors,
        max_total_seconds=args.max_total_seconds,
        limit=args.limit,
        fake=args.fake,
        response_format=args.response_format,
        thinking=args.thinking,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
