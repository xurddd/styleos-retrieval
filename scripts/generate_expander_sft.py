"""Resumable teacher SFT data generator using local open-weights Qwen3-14B or --fake."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import run_transfer_comparison as rtc
import serve_retrieval as demo

from styleos.expander.contract import build_json_schema, validate_decision_against_query
from styleos.expander.prompts import EXPANDER_SYSTEM_PROMPT, format_user_message
from styleos.expander.synthetic_data import simulate_teacher_response
from styleos.query_expansion import require_memory_headroom

DEFAULT_MODEL_CONFIG = ROOT / "configs/evaluation/qwen3-14b-cultural-reader-r2.json"
DEFAULT_SEEDS = ROOT / "data/derived/expander-v1/seeds/seed-queries.jsonl"
DEFAULT_OUT = ROOT / "data/derived/expander-v1/teacher-qwen14b"


def preflight_local_teacher(model_config_path: Path) -> dict[str, Any]:
    """Verify GGUF model, llama-server binary checksums, and memory headroom without loading weights."""

    config = json.loads(model_config_path.read_text(encoding="utf-8"))
    binary_path = ROOT / config["binary_path"]
    model_path = ROOT / config["model_path"]
    if not binary_path.is_file():
        raise FileNotFoundError(f"Missing server binary: {binary_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"Missing teacher GGUF: {model_path}")

    binary_sha = "sha256:" + hashlib.file_digest(binary_path.open("rb"), "sha256").hexdigest()
    if binary_sha != config["binary_sha256"]:
        raise ValueError(f"Binary SHA-256 mismatch: {binary_sha}")

    model_sha = "sha256:" + hashlib.file_digest(model_path.open("rb"), "sha256").hexdigest()
    if model_sha != config["model_sha256"]:
        raise ValueError(f"Model SHA-256 mismatch: {model_sha}")

    min_gib = float(config.get("minimum_available_gib", 11.5))
    available_gib = require_memory_headroom(min_gib)
    return {
        "status": "preflight_ok",
        "model_loaded": False,
        "model_id": config["model_id"],
        "model_path": str(config["model_path"]),
        "binary_path": str(config["binary_path"]),
        "minimum_available_gib": min_gib,
        "available_gib": round(available_gib, 3),
    }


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


def run_generation(
    *,
    seeds_path: Path,
    output_dir: Path,
    model_config_path: Path,
    limit: int | None = None,
    fake: bool = False,
) -> dict[str, Any]:
    rows = [
        json.loads(line)
        for line in seeds_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if limit is not None:
        rows = rows[:limit]

    output_dir.mkdir(parents=True, exist_ok=True)
    accepted_path = output_dir / "accepted.jsonl"
    rejected_path = output_dir / "rejected.jsonl"
    progress_path = output_dir / "progress.json"
    runtime_path = output_dir / "runtime.json"

    accepted_ids = _load_done_ids((accepted_path,))
    rejected_ids = _load_done_ids((rejected_path,))
    done_ids = accepted_ids | rejected_ids
    pending = [row for row in rows if row["seed_id"] not in done_ids]
    already_done = sum(1 for row in rows if row["seed_id"] in done_ids)
    running_accepted = len(accepted_ids)
    running_rejected = len(rejected_ids)

    schema_cache: dict[tuple[str, ...] | None, dict[str, Any]] = {}
    runtime: dict[str, Any] = {"fake": fake}
    accepted_new = 0
    rejected_new = 0

    def _write_progress(
        completed: int, last_seed_id: str | None, last_status: str
    ) -> None:
        progress_path.write_text(
            json.dumps(
                {
                    "completed": completed,
                    "total": len(rows),
                    "accepted_total": running_accepted,
                    "rejected_total": running_rejected,
                    "last_seed_id": last_seed_id,
                    "last_status": last_status,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    def _process(generate_fn: Any) -> None:
        nonlocal accepted_new, rejected_new, running_accepted, running_rejected
        with (
            accepted_path.open("a", encoding="utf-8") as acc_handle,
            rejected_path.open("a", encoding="utf-8") as rej_handle,
        ):
            for idx, row in enumerate(pending, start=already_done + 1):
                allowed = row.get("allowed_categories")
                key = tuple(allowed) if isinstance(allowed, list) else None
                if key not in schema_cache:
                    schema_cache[key] = build_json_schema(key)
                user_msg = format_user_message(row["query"], key)
                started = time.perf_counter()
                raw = ""
                gen_error: Exception | None = None
                try:
                    raw = generate_fn(
                        row,
                        user_msg,
                        schema_cache[key],
                    )
                except (ValueError, KeyError, TypeError, OSError, TimeoutError) as error:
                    gen_error = error
                elapsed_ms = (time.perf_counter() - started) * 1000.0

                if gen_error is not None:
                    record = {
                        **row,
                        "raw_output": raw,
                        "errors": [f"generation_error:{gen_error}"],
                        "latency_ms": round(elapsed_ms, 3),
                    }
                    rej_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    rej_handle.flush()
                    rejected_new += 1
                    running_rejected += 1
                    last_status = "error"
                else:
                    report = validate_decision_against_query(
                        raw, row["query"], allowed_categories=key
                    )
                    kind_ok = (
                        report.decision is not None
                        and (report.decision.kind == "clarify")
                        == bool(row.get("expect_clarify"))
                    )
                    if report.valid and kind_ok and report.decision is not None:
                        record = {
                            **row,
                            "user_message": user_msg,
                            "assistant_json": report.decision.model_dump_json(),
                            "preservation_rate": report.preservation_rate,
                            "latency_ms": round(elapsed_ms, 3),
                        }
                        acc_handle.write(
                            json.dumps(record, ensure_ascii=False) + "\n"
                        )
                        acc_handle.flush()
                        accepted_new += 1
                        running_accepted += 1
                        last_status = "accepted"
                    else:
                        errs = list(report.errors)
                        if report.decision is not None and not kind_ok:
                            errs.append(f"unexpected_kind:{report.decision.kind}")
                        record = {
                            **row,
                            "raw_output": raw,
                            "errors": errs,
                            "latency_ms": round(elapsed_ms, 3),
                        }
                        rej_handle.write(
                            json.dumps(record, ensure_ascii=False) + "\n"
                        )
                        rej_handle.flush()
                        rejected_new += 1
                        running_rejected += 1
                        last_status = "rejected"

                _write_progress(idx, row["seed_id"], last_status)
                print(
                    f"[{idx}/{len(rows)}] {row['seed_id']} {last_status} ({elapsed_ms:.0f} ms)",
                    flush=True,
                )

    try:
        if pending:
            if fake:
                _process(
                    lambda row, _msg, _schema: simulate_teacher_response(
                        row["query"],
                        row.get("allowed_categories"),
                        expect_clarify=bool(row.get("expect_clarify")),
                    )
                )
            else:
                with (
                    demo.model_lock(),
                    tempfile.TemporaryDirectory(
                        dir=output_dir, prefix="llama-run-"
                    ) as tmp,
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
                            response_format={
                                "type": "json_object",
                                "schema": schema,
                            },
                        )
                    )
        elif not progress_path.exists():
            _write_progress(already_done, None, "complete")
    finally:
        runtime_path.write_text(
            json.dumps(runtime, ensure_ascii=False, indent=2, default=str) + "\n",
            encoding="utf-8",
        )

    total_accepted = len(_load_done_ids((accepted_path,)))
    total_rejected = len(_load_done_ids((rejected_path,)))
    resolved_cfg = model_config_path.resolve()
    cfg_label = (
        str(resolved_cfg.relative_to(ROOT))
        if resolved_cfg.is_relative_to(ROOT)
        else str(resolved_cfg)
    )
    summary = {
        "schema_version": "1",
        "fake": fake,
        "model_config": cfg_label,
        "requested_rows": len(rows),
        "accepted_total": total_accepted,
        "rejected_total": total_rejected,
        "accepted_this_run": accepted_new,
        "rejected_this_run": rejected_new,
        "acceptance_rate": total_accepted / max(total_accepted + total_rejected, 1),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=Path, default=DEFAULT_SEEDS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--model-config", type=Path, default=DEFAULT_MODEL_CONFIG)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--fake", action="store_true")
    args = parser.parse_args()

    if args.preflight:
        report = preflight_local_teacher(args.model_config)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    summary = run_generation(
        seeds_path=args.seeds,
        output_dir=args.output_dir,
        model_config_path=args.model_config,
        limit=args.limit,
        fake=args.fake,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
