"""Evaluate Qwen/Qwen3-0.6B (zero-shot, LoRA adapter, or fused) via mlx-lm on open-expander-benchmark-v1."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import statistics
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from styleos.expander.prompts import EXPANDER_SYSTEM_PROMPT, format_user_message
from styleos.expander.synthetic_data import (
    categories_for_mode,
    simulate_teacher_response,
)

evaluate_expander: Any = importlib.import_module("evaluate_expander")
serve_retrieval: Any = importlib.import_module("serve_retrieval")

DEFAULT_BENCHMARK: Path = evaluate_expander.DEFAULT_BENCHMARK
DEFAULT_OUT = ROOT / "data/derived/expander-v1/mlx-eval"
DEFAULT_MODEL_PATH = "Qwen/Qwen3-0.6B"
DEFAULT_MAX_TOKENS = 1024
DEFAULT_TEMP = 0.0


@dataclass(frozen=True, slots=True)
class MlxGenerationOutput:
    """Single-query generation payload and token/throughput telemetry."""

    raw_output: str
    prompt_tokens: int
    completion_tokens: int
    prompt_tps: float
    generation_tps: float
    finish_reason: str | None


CaseGenerator = Callable[[dict[str, Any], str], MlxGenerationOutput]


@contextmanager
def _mlx_inference_session(
    *,
    model_path: str,
    adapter_path: Path | None,
    max_tokens: int,
    temp: float,
) -> Iterator[tuple[CaseGenerator, Callable[[], int]]]:
    """Lazily load MLX model/tokenizer under the local Metal model lock."""

    mx: Any = importlib.import_module("mlx.core")
    mlx_lm: Any = importlib.import_module("mlx_lm")
    sample_utils: Any = importlib.import_module("mlx_lm.sample_utils")

    if adapter_path is not None and not adapter_path.exists():
        raise FileNotFoundError(f"Adapter directory does not exist: {adapter_path}")

    with serve_retrieval.model_lock():
        if hasattr(mx, "reset_peak_memory"):
            mx.reset_peak_memory()

        adapter_arg = str(adapter_path) if adapter_path is not None else None
        model, tokenizer = mlx_lm.load(model_path, adapter_path=adapter_arg)
        sampler = sample_utils.make_sampler(temp=temp)

        def _generate_case(_row: dict[str, Any], user_message: str) -> MlxGenerationOutput:
            messages = [
                {"role": "system", "content": EXPANDER_SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ]
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            chunks: list[str] = []
            last_resp: Any = None
            for resp in mlx_lm.stream_generate(
                model,
                tokenizer,
                prompt=prompt,
                max_tokens=max_tokens,
                sampler=sampler,
            ):
                chunks.append(str(resp.text))
                last_resp = resp

            raw_text = "".join(chunks)
            if last_resp is None:
                fallback_prompt_len = len(prompt) if isinstance(prompt, list) else 0
                return MlxGenerationOutput(
                    raw_output=raw_text,
                    prompt_tokens=fallback_prompt_len,
                    completion_tokens=0,
                    prompt_tps=0.0,
                    generation_tps=0.0,
                    finish_reason=None,
                )
            return MlxGenerationOutput(
                raw_output=raw_text,
                prompt_tokens=int(last_resp.prompt_tokens),
                completion_tokens=int(last_resp.generation_tokens),
                prompt_tps=round(float(last_resp.prompt_tps), 3),
                generation_tps=round(float(last_resp.generation_tps), 3),
                finish_reason=(
                    str(last_resp.finish_reason)
                    if last_resp.finish_reason is not None
                    else None
                ),
            )

        def _read_peak_bytes() -> int:
            if hasattr(mx, "get_peak_memory"):
                return int(mx.get_peak_memory())
            return 0

        yield _generate_case, _read_peak_bytes


@contextmanager
def _fake_inference_session() -> Iterator[tuple[CaseGenerator, Callable[[], int]]]:
    """Deterministic offline session simulating schema-valid expander outputs."""

    def _generate_case(row: dict[str, Any], user_message: str) -> MlxGenerationOutput:
        allowed = categories_for_mode(row["taxonomy_mode"])
        raw = simulate_teacher_response(
            row["query"],
            allowed,
            expect_clarify=(row["expected_kind"] == "clarify"),
        )
        prompt_toks = max(1, len(EXPANDER_SYSTEM_PROMPT.split()) + len(user_message.split()))
        completion_toks = max(1, len(raw.split()))
        return MlxGenerationOutput(
            raw_output=raw,
            prompt_tokens=prompt_toks,
            completion_tokens=completion_toks,
            prompt_tps=10000.0,
            generation_tps=5000.0,
            finish_reason="stop",
        )

    yield _generate_case, (lambda: 0)


def _resolve_model_id(
    *, model_path: str, adapter_path: Path | None, fake: bool
) -> str:
    if fake:
        return "fake"
    if adapter_path is not None:
        return f"{model_path}+{adapter_path.name}"
    return model_path


def run_evaluation(
    *,
    benchmark_path: Path = DEFAULT_BENCHMARK,
    output_dir: Path = DEFAULT_OUT,
    model_path: str = DEFAULT_MODEL_PATH,
    adapter_path: Path | None = None,
    split: str = "dev",
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temp: float = DEFAULT_TEMP,
    fake: bool = False,
) -> dict[str, Any]:
    """Run MLX (or `--fake`) benchmark inference and compute evaluation + runtime reports."""

    if split not in {"dev", "test", "all"}:
        raise ValueError(f"Unsupported benchmark split: {split}")
    if max_tokens < 1:
        raise ValueError("max_tokens must be >= 1")
    if temp < 0.0:
        raise ValueError("temp must be >= 0.0")

    benchmark_bytes = benchmark_path.read_bytes()
    benchmark = json.loads(benchmark_bytes)
    rows = [
        row for row in benchmark["cases"] if split == "all" or row["split"] == split
    ]
    if not rows:
        raise ValueError(f"No benchmark cases selected for split: {split}")

    model_id = _resolve_model_id(
        model_path=model_path, adapter_path=adapter_path, fake=fake
    )
    prompt_version = (
        "sha256:"
        + hashlib.sha256(
            (EXPANDER_SYSTEM_PROMPT + "\n" + format_user_message("", None)).encode(
                "utf-8"
            )
        ).hexdigest()
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "predictions.jsonl"
    runtime_path = output_dir / "runtime.json"

    runtime: dict[str, Any] = {
        "schema_version": "1",
        "backend": "mlx-lm",
        "fake": fake,
        "model_path": model_path,
        "adapter_path": str(adapter_path.resolve()) if adapter_path is not None else None,
        "model_id": model_id,
        "enable_thinking": False,
        "temp": temp,
        "max_tokens": max_tokens,
        "prompt_version": prompt_version,
        "benchmark": str(benchmark_path.resolve()),
        "benchmark_sha256": "sha256:" + hashlib.sha256(benchmark_bytes).hexdigest(),
        "benchmark_id": benchmark["benchmark_id"],
        "split": split,
        "total": len(rows),
        "completed": 0,
        "generation_errors": 0,
        "total_prompt_tokens": 0,
        "total_completion_tokens": 0,
        "p50_latency_ms": None,
        "p95_latency_ms": None,
        "tokens_per_second": None,
        "mean_generation_tps": None,
        "peak_mlx_memory_bytes": 0,
        "peak_mlx_memory_mb": 0.0,
        "peak_mlx_memory_gb": 0.0,
        "status": "running",
    }
    started = time.perf_counter()

    def _write_runtime() -> None:
        runtime["elapsed_seconds"] = round(time.perf_counter() - started, 3)
        runtime_path.write_text(
            json.dumps(runtime, ensure_ascii=False, indent=2, default=str) + "\n",
            encoding="utf-8",
        )

    _write_runtime()
    latencies_ms: list[float] = []
    gen_tps_samples: list[float] = []
    total_gen_seconds = 0.0

    session_cm = (
        _fake_inference_session()
        if fake
        else _mlx_inference_session(
            model_path=model_path,
            adapter_path=adapter_path,
            max_tokens=max_tokens,
            temp=temp,
        )
    )

    try:
        with (
            session_cm as (generate_case, read_peak_bytes),
            predictions_path.open("w", encoding="utf-8") as handle,
        ):
            for idx, row in enumerate(rows, start=1):
                case_started = time.perf_counter()
                raw_output = ""
                errors: list[str] = []
                usage: dict[str, Any] | None = None

                try:
                    allowed = categories_for_mode(row["taxonomy_mode"])
                    user_msg = format_user_message(row["query"], allowed)
                    result = generate_case(row, user_msg)
                    if not isinstance(result.raw_output, str):
                        raise TypeError("Model output must be a string")
                    raw_output = result.raw_output
                    usage = {
                        "prompt_tokens": result.prompt_tokens,
                        "completion_tokens": result.completion_tokens,
                        "total_tokens": result.prompt_tokens + result.completion_tokens,
                        "prompt_tps": result.prompt_tps,
                        "generation_tps": result.generation_tps,
                        "finish_reason": result.finish_reason,
                    }
                    runtime["total_prompt_tokens"] += result.prompt_tokens
                    runtime["total_completion_tokens"] += result.completion_tokens
                    if result.generation_tps > 0.0:
                        gen_tps_samples.append(result.generation_tps)
                except (
                    ValueError,
                    KeyError,
                    TypeError,
                    OSError,
                    TimeoutError,
                    RuntimeError,
                ) as error:
                    raw_output = ""
                    errors.append(f"generation_error:{type(error).__name__}:{error}")
                    runtime["generation_errors"] += 1

                elapsed_s = time.perf_counter() - case_started
                elapsed_ms = round(elapsed_s * 1000.0, 3)
                total_gen_seconds += elapsed_s
                latencies_ms.append(elapsed_ms)

                record = {
                    "id": row["id"],
                    "query": row["query"],
                    "taxonomy_mode": row["taxonomy_mode"],
                    "raw_output": raw_output,
                    "latency_ms": elapsed_ms,
                    "errors": errors,
                    "model_id": model_id,
                    "prompt_version": prompt_version,
                    "usage": usage,
                    "estimated_api_cost_usd": 0.0,
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()

                peak_bytes = int(read_peak_bytes())
                runtime["completed"] = idx
                runtime["last_case_id"] = row["id"]
                runtime["peak_mlx_memory_bytes"] = peak_bytes
                runtime["peak_mlx_memory_mb"] = round(peak_bytes / (1024 * 1024), 3)
                runtime["peak_mlx_memory_gb"] = round(peak_bytes / 1e9, 4)
                _write_runtime()

        sorted_lats = sorted(latencies_ms)
        runtime["p50_latency_ms"] = (
            round(statistics.median(sorted_lats), 3) if sorted_lats else None
        )
        runtime["p95_latency_ms"] = (
            round(sorted_lats[math.ceil(0.95 * len(sorted_lats)) - 1], 3)
            if sorted_lats
            else None
        )
        runtime["tokens_per_second"] = (
            round(runtime["total_completion_tokens"] / max(total_gen_seconds, 1e-9), 3)
            if runtime["total_completion_tokens"] > 0
            else 0.0
        )
        runtime["mean_generation_tps"] = (
            round(statistics.mean(gen_tps_samples), 3) if gen_tps_samples else None
        )

        report: dict[str, Any] = evaluate_expander.evaluate_benchmark(
            benchmark_path=benchmark_path,
            predictions_path=predictions_path,
            output_path=output_dir / "eval-report.json",
            split=split,
            fake=False,
        )
        report["fake"] = fake
        (output_dir / "eval-report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        runtime["status"] = "complete"
        return report
    except BaseException as error:
        runtime["status"] = "failed"
        runtime["error"] = f"{type(error).__name__}:{error}"
        raise
    finally:
        _write_runtime()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--split", choices=("dev", "test", "all"), default="dev")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--model-path",
        "--model",
        dest="model_path",
        type=str,
        default=DEFAULT_MODEL_PATH,
    )
    parser.add_argument("--adapter-path", type=Path, default=None)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--temp", type=float, default=DEFAULT_TEMP)
    parser.add_argument("--fake", action="store_true")
    args = parser.parse_args()

    report = run_evaluation(
        benchmark_path=args.benchmark,
        output_dir=args.output_dir,
        model_path=args.model_path,
        adapter_path=args.adapter_path,
        split=args.split,
        max_tokens=args.max_tokens,
        temp=args.temp,
        fake=args.fake,
    )
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
