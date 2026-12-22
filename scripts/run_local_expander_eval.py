"""Evaluate a local GGUF expander with single-slot inference, or smoke-test with --fake."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import evaluate_expander
import run_transfer_comparison as rtc
import serve_retrieval as demo
from generate_expander_sft import DEFAULT_MODEL_CONFIG, preflight_local_teacher

from styleos.expander.contract import build_json_schema
from styleos.expander.prompts import EXPANDER_SYSTEM_PROMPT, format_user_message
from styleos.expander.synthetic_data import (
    categories_for_mode,
    simulate_teacher_response,
)

DEFAULT_BENCHMARK = evaluate_expander.DEFAULT_BENCHMARK
DEFAULT_OUT = ROOT / "data/derived/expander-v1/local-eval"


def run_evaluation(
    *,
    benchmark_path: Path,
    output_dir: Path,
    model_config_path: Path,
    split: str = "dev",
    fake: bool = False,
) -> dict[str, Any]:
    """Persist every prediction/error and evaluate the same selected benchmark cases."""

    if split not in {"dev", "test", "all"}:
        raise ValueError(f"Unsupported benchmark split: {split}")
    benchmark_bytes = benchmark_path.read_bytes()
    benchmark = json.loads(benchmark_bytes)
    rows = [
        row for row in benchmark["cases"] if split == "all" or row["split"] == split
    ]
    if not rows:
        raise ValueError(f"No benchmark cases selected for split: {split}")
    model_id = (
        "fake"
        if fake
        else json.loads(model_config_path.read_text(encoding="utf-8"))["model_id"]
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
        "fake": fake,
        "model_config": str(model_config_path.resolve()),
        "model_id": model_id,
        "prompt_version": prompt_version,
        "benchmark": str(benchmark_path.resolve()),
        "benchmark_sha256": "sha256:" + hashlib.sha256(benchmark_bytes).hexdigest(),
        "benchmark_id": benchmark["benchmark_id"],
        "split": split,
        "parallel_slots": 1,
        "total": len(rows),
        "completed": 0,
        "generation_errors": 0,
        "status": "running",
    }
    started = time.perf_counter()

    def _write_runtime() -> None:
        runtime["elapsed_seconds"] = round(time.perf_counter() - started, 3)
        runtime_path.write_text(
            json.dumps(runtime, ensure_ascii=False, indent=2, default=str) + "\n",
            encoding="utf-8",
        )

    def _process(
        generate: Callable[[dict[str, Any], str, dict[str, Any]], str],
    ) -> None:
        with predictions_path.open("w", encoding="utf-8") as handle:
            for idx, row in enumerate(rows, start=1):
                case_started = time.perf_counter()
                raw = ""
                errors: list[str] = []
                calls_before = len(runtime.get("calls", []))
                try:
                    allowed = categories_for_mode(row["taxonomy_mode"])
                    raw = generate(
                        row,
                        format_user_message(row["query"], allowed),
                        build_json_schema(allowed),
                    )
                    if not isinstance(raw, str):
                        raise TypeError("Model output must be a string")
                except (
                    ValueError,
                    KeyError,
                    TypeError,
                    OSError,
                    TimeoutError,
                    RuntimeError,
                ) as error:
                    # Preserve case failures in the evaluation denominator; interrupts propagate.
                    raw = ""
                    errors.append(f"generation_error:{type(error).__name__}:{error}")
                    runtime["generation_errors"] += 1
                elapsed_ms = (time.perf_counter() - case_started) * 1000.0
                calls = runtime.get("calls", [])
                usage = calls[-1].get("usage") if len(calls) > calls_before else None
                record = {
                    "id": row["id"],
                    "query": row["query"],
                    "taxonomy_mode": row["taxonomy_mode"],
                    "raw_output": raw,
                    "latency_ms": round(elapsed_ms, 3),
                    "errors": errors,
                    "model_id": model_id,
                    "prompt_version": prompt_version,
                    "usage": usage,
                    "estimated_api_cost_usd": 0.0,
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                runtime["completed"] = idx
                runtime["last_case_id"] = row["id"]
                _write_runtime()
                print(
                    f"[{idx}/{len(rows)}] {row['id']} "
                    f"{'error' if errors else 'generated'} ({elapsed_ms:.0f} ms)",
                    flush=True,
                )

    _write_runtime()
    try:
        if fake:
            _process(
                lambda row, _msg, _schema: simulate_teacher_response(
                    row["query"],
                    categories_for_mode(row["taxonomy_mode"]),
                    expect_clarify=(row["expected_kind"] == "clarify"),
                )
            )
        else:
            print(
                f"Loading local GGUF model from {model_config_path} with one slot.",
                file=sys.stderr,
                flush=True,
            )
            with (
                demo.model_lock(),
                tempfile.TemporaryDirectory(dir=output_dir, prefix="llama-run-") as tmp,
                rtc.planner(
                    Path(tmp),
                    False,
                    runtime,
                    local_model=str(model_config_path),
                    parallel_slots=1,
                ) as generate,
            ):
                _process(
                    lambda _row, msg, schema: generate(
                        msg,
                        system=EXPANDER_SYSTEM_PROMPT,
                        response_format={"type": "json_object", "schema": schema},
                    )
                )
        # Evaluate persisted outputs even in fake mode, so serialization and failures are tested.
        report = evaluate_expander.evaluate_benchmark(
            benchmark_path=benchmark_path,
            predictions_path=predictions_path,
            output_path=output_dir / "eval-report.json",
            split=split,
            fake=False,
        )
        report["fake"] = fake
        (output_dir / "eval-report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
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
    parser.add_argument("--model-config", type=Path, default=DEFAULT_MODEL_CONFIG)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--fake", action="store_true")
    args = parser.parse_args()
    if args.preflight:
        print(json.dumps(preflight_local_teacher(args.model_config), indent=2))
        return 0
    report = run_evaluation(
        benchmark_path=args.benchmark,
        output_dir=args.output_dir,
        model_config_path=args.model_config,
        split=args.split,
        fake=args.fake,
    )
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
