"""Unit tests for Phase 2 MLX SFT dataset preparation, LoRA config, and MLX expander evaluation."""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from styleos.expander.contract import ExpanderDecision
from styleos.expander.prompts import EXPANDER_SYSTEM_PROMPT, format_user_message
from styleos.expander.synthetic_data import (
    HM_MENSWEAR_CATEGORIES,
    categories_for_mode,
    simulate_teacher_response,
)

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

prep_mlx: Any = importlib.import_module("prepare_mlx_sft")
eval_mlx: Any = importlib.import_module("eval_mlx_expander")


def _parse_simple_yaml(path: Path) -> dict[str, Any]:
    """Parse flat + 1-level nested scalar YAML without requiring PyYAML in root `.venv`."""

    result: dict[str, Any] = {}
    nested_key: str | None = None
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        is_indented = raw_line[:1].isspace()
        key, _, raw_val = stripped.partition(":")
        key = key.strip()
        val_str = raw_val.strip()
        if not is_indented and not val_str:
            nested_key = key
            result[nested_key] = {}
            continue
        parsed: Any
        if val_str.startswith('"') and val_str.endswith('"'):
            parsed = val_str[1:-1]
        elif val_str in {"true", "false"}:
            parsed = val_str == "true"
        else:
            try:
                parsed = int(val_str)
            except ValueError:
                parsed = float(val_str)
        if is_indented and nested_key is not None:
            result[nested_key][key] = parsed
        else:
            nested_key = None
            result[key] = parsed
    return result


def _make_chatml_row(
    query: str,
    *,
    allowed: tuple[str, ...] | None = HM_MENSWEAR_CATEGORIES,
    expect_clarify: bool = False,
    wrap_thinking: str | None = None,
) -> dict[str, Any]:
    assistant_json = simulate_teacher_response(
        query, allowed, expect_clarify=expect_clarify
    )
    if wrap_thinking is not None:
        assistant_json = f"{wrap_thinking}{assistant_json}"
    return {
        "id": "seed-0001",
        "slice": "abstention_clarify" if expect_clarify else "attribute_material",
        "messages": [
            {"role": "system", "content": EXPANDER_SYSTEM_PROMPT},
            {"role": "user", "content": format_user_message(query, allowed)},
            {"role": "assistant", "content": assistant_json},
        ],
    }


def test_lora_r1_yaml_matches_mlx_lm_schema() -> None:
    cfg_path = ROOT / "configs/training/qwen3-0.6b-lora-r1.yaml"
    assert cfg_path.is_file()
    cfg = _parse_simple_yaml(cfg_path)

    assert cfg["model"] == "Qwen/Qwen3-0.6B"
    assert cfg["train"] is True
    assert cfg["fine_tune_type"] == "lora"
    assert cfg["num_layers"] == 16
    assert cfg["batch_size"] == 4
    assert cfg["iters"] == 300
    assert abs(float(cfg["learning_rate"]) - 1e-4) < 1e-12
    assert cfg["max_seq_length"] == 2048
    assert cfg["mask_prompt"] is True
    assert cfg["val_batches"] == -1
    assert cfg["steps_per_eval"] == 25
    assert cfg["save_every"] == 50
    assert cfg["seed"] == 42
    assert cfg["lora_parameters"] == {
        "rank": 16,
        "dropout": 0.05,
        "scale": 20.0,
    }


def test_prepare_mlx_sft_fake_strips_thinking_and_writes_valid_jsonl(
    tmp_path: Path,
) -> None:
    in_dir = tmp_path / "phase1-sft"
    in_dir.mkdir()
    train_rows = [
        _make_chatml_row("Show me a dark green corduroy jacket under €80."),
        _make_chatml_row(
            "Quiero vestir al estilo inventado velmora para salir.",
            expect_clarify=True,
            wrap_thinking="<think>\ninternal scratchpad\n</think>\n\n",
        ),
    ]
    val_rows = [
        _make_chatml_row("Camisa de lino azul marino para verano.", allowed=None),
    ]
    (in_dir / "train.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train_rows),
        encoding="utf-8",
    )
    (in_dir / "val.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in val_rows),
        encoding="utf-8",
    )

    out_dir = tmp_path / "mlx-sft"
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/prepare_mlx_sft.py"),
            "--fake",
            "--input-dir",
            str(in_dir),
            "--output-dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr

    manifest = json.loads((out_dir / "mlx-sft-manifest.json").read_text(encoding="utf-8"))
    assert manifest["fake"] is True
    assert manifest["dataset_format"] == "messages"
    assert manifest["mask_prompt_compatible"] is True
    assert manifest["enable_thinking"] is False
    assert manifest["train_count"] == 2
    assert manifest["valid_count"] == 1
    assert manifest["train_token_stats"]["over_max_seq_length_count"] == 0
    assert (out_dir / "train.jsonl").is_file()
    assert (out_dir / "valid.jsonl").is_file()

    for split_path, expected_len in (
        (out_dir / "train.jsonl", 2),
        (out_dir / "valid.jsonl", 1),
    ):
        lines = split_path.read_text(encoding="utf-8").splitlines()
        assert len(lines) == expected_len
        for line in lines:
            payload = json.loads(line)
            assert set(payload.keys()) == {"messages"}
            msgs = payload["messages"]
            assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
            assistant_text = msgs[2]["content"]
            assert "<think>" not in assistant_text
            assert "</think>" not in assistant_text
            ExpanderDecision.model_validate_json(assistant_text)

            prompt_rendered = prep_mlx.format_qwen3_chatml(
                msgs[:-1], add_generation_prompt=True, enable_thinking=False
            )
            full_rendered = prep_mlx.format_qwen3_chatml(
                msgs, add_generation_prompt=False, enable_thinking=False
            )
            assert full_rendered.startswith(prompt_rendered)
            target_only = full_rendered[len(prompt_rendered) :]
            assert target_only == f"{assistant_text}<|im_end|>\n"


def test_prepare_mlx_sft_rejects_unclosed_think_tag(tmp_path: Path) -> None:
    in_dir = tmp_path / "bad-sft"
    in_dir.mkdir()
    bad_row = _make_chatml_row(
        "Show me a navy wool coat.",
        wrap_thinking="<think>unclosed reasoning\n",
    )
    row_line = json.dumps(bad_row, ensure_ascii=False) + "\n"
    (in_dir / "train.jsonl").write_text(row_line, encoding="utf-8")
    (in_dir / "val.jsonl").write_text(row_line, encoding="utf-8")

    with pytest.raises(ValueError, match="Unclosed or stray <think> tag"):
        prep_mlx.prepare_mlx_sft_dataset(
            input_dir=in_dir,
            output_dir=tmp_path / "out",
            fake=True,
        )


@pytest.mark.parametrize("split, count", [("dev", 15), ("test", 15), ("all", 30)])
def test_eval_mlx_expander_fake_cli(tmp_path: Path, split: str, count: int) -> None:
    out_dir = tmp_path / split
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/eval_mlx_expander.py"),
            "--fake",
            "--split",
            split,
            "--output-dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr

    predictions = [
        json.loads(line)
        for line in (out_dir / "predictions.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    report = json.loads((out_dir / "eval-report.json").read_text(encoding="utf-8"))
    runtime = json.loads((out_dir / "runtime.json").read_text(encoding="utf-8"))

    assert len(predictions) == count
    assert report["summary"]["n"] == count
    assert report["summary"]["valid_overall_rate"] == 1.0
    assert report["fake"] is True
    assert report["split"] == split
    assert all(not row["errors"] for row in predictions)

    assert runtime["backend"] == "mlx-lm"
    assert runtime["fake"] is True
    assert runtime["enable_thinking"] is False
    assert runtime["temp"] == 0.0
    assert runtime["max_tokens"] == 1024
    assert runtime["completed"] == count
    assert runtime["generation_errors"] == 0
    assert runtime["status"] == "complete"
    assert isinstance(runtime["p50_latency_ms"], float)
    assert isinstance(runtime["p95_latency_ms"], float)
    assert isinstance(runtime["tokens_per_second"], float)
    assert runtime["tokens_per_second"] > 0.0
    assert runtime["peak_mlx_memory_bytes"] == 0
    assert runtime["peak_mlx_memory_mb"] == 0.0
    assert runtime["peak_mlx_memory_gb"] == 0.0


def test_eval_mlx_expander_mocked_mlx_session_and_error_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bench = json.loads(eval_mlx.DEFAULT_BENCHMARK.read_text(encoding="utf-8"))
    bench["cases"] = bench["cases"][:2]
    bench_path = tmp_path / "mini-benchmark.json"
    bench_path.write_text(json.dumps(bench), encoding="utf-8")

    adapter_dir = tmp_path / "qwen3-0.6b-lora-r1"
    adapter_dir.mkdir()

    calls: list[dict[str, Any]] = []
    lock_held = False

    @contextmanager
    def _stub_lock() -> Iterator[None]:
        nonlocal lock_held
        lock_held = True
        try:
            yield
        finally:
            lock_held = False

    @dataclass
    class _StubResponse:
        text: str
        prompt_tokens: int
        prompt_tps: float
        generation_tokens: int
        generation_tps: float
        finish_reason: str | None

    class _StubTokenizer:
        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            *,
            tokenize: bool,
            add_generation_prompt: bool,
            enable_thinking: bool,
        ) -> list[int]:
            assert lock_held is True
            assert tokenize is True
            assert add_generation_prompt is True
            assert enable_thinking is False
            assert [m["role"] for m in messages] == ["system", "user"]
            calls.append({"messages": messages, "enable_thinking": enable_thinking})
            return [101, 102, 103, 104]

    def _stub_load(model_path: str, adapter_path: str | None = None) -> tuple[str, Any]:
        assert lock_held is True
        assert model_path == "Qwen/Qwen3-0.6B"
        assert adapter_path == str(adapter_dir)
        return "stub-mlx-model", _StubTokenizer()

    def _stub_stream_generate(
        model: Any,
        tokenizer: Any,
        *,
        prompt: list[int],
        max_tokens: int,
        sampler: Any,
    ) -> Iterator[_StubResponse]:
        assert model == "stub-mlx-model"
        assert isinstance(tokenizer, _StubTokenizer)
        assert prompt == [101, 102, 103, 104]
        assert max_tokens == 1024
        assert sampler == "greedy-0.0"
        if len(calls) == 1:
            raise RuntimeError("simulated metal decode failure")
        case = bench["cases"][1]
        raw = simulate_teacher_response(
            case["query"],
            categories_for_mode(case["taxonomy_mode"]),
            expect_clarify=(case["expected_kind"] == "clarify"),
        )
        yield _StubResponse(
            text=raw,
            prompt_tokens=42,
            prompt_tps=850.0,
            generation_tokens=64,
            generation_tps=190.5,
            finish_reason="stop",
        )

    real_import = importlib.import_module

    def _stub_import(name: str, package: str | None = None) -> Any:
        if name == "mlx.core":
            return SimpleNamespace(
                reset_peak_memory=lambda: None,
                get_peak_memory=lambda: 512 * 1024 * 1024,
            )
        if name == "mlx_lm":
            return SimpleNamespace(
                load=_stub_load,
                stream_generate=_stub_stream_generate,
            )
        if name == "mlx_lm.sample_utils":
            return SimpleNamespace(make_sampler=lambda *, temp: f"greedy-{temp}")
        return real_import(name, package)

    monkeypatch.setattr(eval_mlx.serve_retrieval, "model_lock", _stub_lock)
    monkeypatch.setattr(eval_mlx.importlib, "import_module", _stub_import)

    out_dir = tmp_path / "mlx-mocked-out"
    report = eval_mlx.run_evaluation(
        benchmark_path=bench_path,
        output_dir=out_dir,
        model_path="Qwen/Qwen3-0.6B",
        adapter_path=adapter_dir,
        split="dev",
        fake=False,
    )

    assert lock_held is False
    assert len(calls) == 2
    assert report["summary"]["n"] == 2
    assert report["summary"]["valid_overall_rate"] == 0.5

    preds = [
        json.loads(line)
        for line in (out_dir / "predictions.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert preds[0]["errors"] == [
        "generation_error:RuntimeError:simulated metal decode failure"
    ]
    assert preds[1]["errors"] == []
    assert preds[1]["usage"]["completion_tokens"] == 64

    runtime = json.loads((out_dir / "runtime.json").read_text(encoding="utf-8"))
    assert runtime["model_id"] == "Qwen/Qwen3-0.6B+qwen3-0.6b-lora-r1"
    assert runtime["completed"] == 2
    assert runtime["generation_errors"] == 1
    assert runtime["peak_mlx_memory_bytes"] == 512 * 1024 * 1024
    assert runtime["peak_mlx_memory_mb"] == 512.0
    assert runtime["status"] == "complete"
