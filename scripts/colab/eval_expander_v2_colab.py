"""Evaluate zero-shot or tuned StyleOS Expander v2 models on Colab GPUs via vLLM or --fake."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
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
for _extra_dir in (ROOT / "src", ROOT / "scripts"):
    if str(_extra_dir) not in sys.path:
        sys.path.insert(0, str(_extra_dir))

from evaluate_expander import _fake_response, evaluate_benchmark

from styleos.expander.contract import (
    build_json_schema,
    validate_decision_against_query,
)
from styleos.expander.cultural_glossary import (
    DEFAULT_GLOSSARY_PATH,
    CulturalStyleCard,
    format_runtime_glossary_context,
    load_cultural_glossary,
    match_cultural_glossary_cards,
)
from styleos.expander.guardrails import (
    _sha256_file,
    apply_serving_guardrails,
    build_eval_version_manifest,
    detect_generation_anomalies,
)
from styleos.expander.prompts import (
    EXPANDER_V2_SYSTEM_PROMPT,
    format_v2_user_message,
)
from styleos.expander.synthetic_data import (
    TaxonomyMode,
    categories_for_mode,
)

DEFAULT_BENCHMARK = ROOT / "configs/evaluation/studies/open-expander-benchmark-v2.json"

BackendMode = Literal["vllm-server", "openai-http"]

_CLOSED_THINK_RE = re.compile(r"<think>.*?</think>\s*", flags=re.DOTALL)
_CODE_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", flags=re.DOTALL | re.IGNORECASE
)

InferFn = Callable[[dict[str, Any], list[dict[str, str]], dict[str, Any]], dict[str, Any]]


def clean_model_json_output(raw_content: str) -> str:
    """Strip completed think blocks and markdown fences for evaluation without crashing."""

    cleaned = _CLOSED_THINK_RE.sub("", raw_content).strip()
    fence_match = _CODE_FENCE_RE.match(cleaned)
    if fence_match is not None:
        cleaned = fence_match.group(1).strip()
    return cleaned


def resolve_effective_context(
    case: dict[str, Any],
    *,
    use_external_glossary: bool,
    glossary_cards: tuple[CulturalStyleCard, ...] = (),
    apply_guardrails: bool = False,
) -> tuple[str | None, list[str]]:
    """Inject external glossary context only when the case lacks retrieved_context."""

    existing_raw = case.get("retrieved_context")
    existing = str(existing_raw).strip() if isinstance(existing_raw, str) else ""
    if existing:
        return existing, []
    if not use_external_glossary:
        return None, []
    matched = match_cultural_glossary_cards(str(case["query"]), glossary_cards)
    if not matched:
        return None, []
    return (
        format_runtime_glossary_context(
            matched, query=str(case["query"]) if apply_guardrails else None
        ),
        [card.style_id for card in matched],
    )


def _detect_gpu_info() -> str | None:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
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
                raise RuntimeError(f"vLLM exited early with code {rc}:\n{tail}")
        elapsed = time.monotonic() - started
        if elapsed - last_heartbeat >= 15.0:
            last_heartbeat = elapsed
            print(
                f"[vllm-eval] waiting for /health (elapsed={int(elapsed)}s)...",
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


def build_vllm_eval_command(
    *,
    model: str,
    host: str,
    port: int,
    dtype: str,
    gpu_memory_utilization: float,
    max_model_len: int,
    max_num_seqs: int,
) -> list[str]:
    """Build vLLM OpenAI server command with Qwen3 reasoning parser enabled."""

    return [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        model,
        "--host",
        host,
        "--port",
        str(port),
        "--dtype",
        dtype,
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
        "--max-model-len",
        str(max_model_len),
        "--max-num-seqs",
        str(max_num_seqs),
        "--reasoning-parser",
        "qwen3",
    ]


@contextmanager
def _vllm_eval_server_context(
    *,
    model: str,
    host: str,
    port: int,
    dtype: str,
    gpu_memory_utilization: float,
    max_model_len: int,
    max_num_seqs: int,
    startup_timeout: float,
    log_path: Path,
):
    cmd = build_vllm_eval_command(
        model=model,
        host=host,
        port=port,
        dtype=dtype,
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
        max_num_seqs=max_num_seqs,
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


def _call_openai_chat_eval(
    *,
    api_base: str,
    model: str,
    messages: list[dict[str, str]],
    schema: dict[str, Any],
    enable_thinking: bool,
    temperature: float,
    max_tokens: int,
    timeout_seconds: float,
    api_key: str | None,
    seed: int | None = None,
) -> dict[str, Any]:
    url = f"{api_base.rstrip('/')}/chat/completions"
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "styleos_expander_v2",
                "strict": True,
                "schema": schema,
            },
        },
    }
    if seed is not None:
        body["seed"] = seed
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    request = urllib.request.Request(
        url,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"HTTP {exc.code} from {url}: {detail[:600]}"
        ) from exc

    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError(f"Empty choices in completion response: {payload}")
    message = choices[0].get("message", {}) or {}
    content = message.get("content")
    raw_content = content if isinstance(content, str) else ""
    reasoning_raw = message.get("reasoning_content") or message.get("reasoning")
    reasoning_text = reasoning_raw if isinstance(reasoning_raw, str) else ""
    usage = payload.get("usage") or {}
    return {
        "raw_output": clean_model_json_output(raw_content),
        "finish_reason": choices[0].get("finish_reason"),
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "reasoning_chars": len(reasoning_text),
    }


def run_eval_v2_colab(
    *,
    benchmark_path: Path = DEFAULT_BENCHMARK,
    split: Literal["dev", "test", "all"] = "dev",
    model: str = "Qwen/Qwen3-1.7B",
    backend: BackendMode = "vllm-server",
    api_base: str = "http://127.0.0.1:8000/v1",
    host: str = "127.0.0.1",
    port: int = 8000,
    output_dir: Path,
    use_external_glossary: bool = False,
    apply_guardrails: bool = False,
    glossary_path: Path = DEFAULT_GLOSSARY_PATH,
    enable_thinking: bool = False,
    max_tokens: int = 1024,
    temperature: float = 0.0,
    request_timeout: float = 120.0,
    startup_timeout: float = 600.0,
    gpu_memory_utilization: float = 0.80,
    max_model_len: int = 4096,
    max_num_seqs: int = 4,
    dtype: str = "bfloat16",
    fake: bool = False,
) -> dict[str, Any]:
    """Run zero-shot/tuned Expander v2 evaluation and write predictions, metrics, runtime."""

    bench = json.loads(benchmark_path.read_text(encoding="utf-8"))
    all_cases: list[dict[str, Any]] = bench["cases"]
    selected = (
        all_cases
        if split == "all"
        else [row for row in all_cases if row["split"] == split]
    )
    if not selected:
        raise ValueError(f"No benchmark cases found for split={split!r}")

    glossary_cards = (
        load_cultural_glossary(glossary_path) if use_external_glossary else ()
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "predictions.jsonl"
    metrics_path = output_dir / "metrics.json"
    runtime_path = output_dir / "runtime.json"

    started_all = time.monotonic()

    def _run_cases(
        infer_fn: InferFn,
        retry_infer_fn: InferFn | None = None,
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        consecutive_errors = 0
        for idx, case in enumerate(selected, start=1):
            mode = cast(TaxonomyMode, case["taxonomy_mode"])
            allowed = categories_for_mode(mode)
            effective_context, matched_ids = resolve_effective_context(
                case,
                use_external_glossary=use_external_glossary,
                glossary_cards=glossary_cards,
                apply_guardrails=apply_guardrails,
            )
            user_taste = (
                str(case["user_taste_summary"])
                if isinstance(case.get("user_taste_summary"), str)
                else None
            )
            messages = [
                {"role": "system", "content": EXPANDER_V2_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": format_v2_user_message(
                        str(case["query"]),
                        allowed,
                        retrieved_context=effective_context,
                        user_taste_summary=user_taste,
                    ),
                },
            ]
            schema = build_json_schema(allowed, contract_version="v2")
            t0 = time.monotonic()
            error_msg: str | None = None
            result: dict[str, Any]
            try:
                result = infer_fn(case, messages, schema)
                consecutive_errors = 0
            except Exception as exc:
                consecutive_errors += 1
                error_msg = f"{type(exc).__name__}: {exc}"
                print(
                    f"[eval-v2] case={case['id']} ({idx}/{len(selected)}) ERROR: {error_msg}",
                    file=sys.stderr,
                    flush=True,
                )
                result = {
                    "raw_output": "",
                    "finish_reason": None,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "reasoning_chars": 0,
                }
                if consecutive_errors > 5:
                    rows.append(
                        {
                            "id": str(case["id"]),
                            "raw_output": result["raw_output"],
                            "latency_ms": round((time.monotonic() - t0) * 1000.0, 3),
                            "finish_reason": result["finish_reason"],
                            "prompt_tokens": result["prompt_tokens"],
                            "completion_tokens": result["completion_tokens"],
                            "reasoning_chars": result["reasoning_chars"],
                            "glossary_matched_ids": matched_ids,
                            "effective_retrieved_context": effective_context,
                            "error": error_msg,
                        }
                    )
                    raise RuntimeError(
                        f"Aborting after {consecutive_errors} consecutive generation errors; last={error_msg}"
                    ) from exc

            raw_out = str(result.get("raw_output") or "")
            finish_reason = (
                str(result["finish_reason"])
                if result.get("finish_reason") is not None
                else None
            )
            prompt_tokens = int(result.get("prompt_tokens") or 0)
            completion_tokens = int(result.get("completion_tokens") or 0)
            reasoning_chars = int(result.get("reasoning_chars") or 0)
            raw_anomalies = (
                detect_generation_anomalies(raw_out, finish_reason=finish_reason)
                if error_msg is None
                else ()
            )
            raw_truncated = bool(
                {"truncated_length", "repetition_loop"} & set(raw_anomalies)
            )
            final_raw_out = raw_out
            final_finish_reason = finish_reason
            guardrail_report_dict: dict[str, Any] | None = None
            final_truncated = raw_truncated

            if apply_guardrails and error_msg is None:
                g_state: Literal["none", "evidence", "no_results"] = (
                    (
                        "no_results"
                        if effective_context.upper() == "NO_RESULTS"
                        else "evidence"
                    )
                    if effective_context
                    else "none"
                )
                retry_finish_reason: str | None = None

                def _retry_once(
                    _case: dict[str, Any] = case,
                    _messages: list[dict[str, str]] = messages,
                    _schema: dict[str, Any] = schema,
                ) -> tuple[str, str | None]:
                    nonlocal prompt_tokens, completion_tokens, reasoning_chars, retry_finish_reason
                    active_retry = retry_infer_fn or infer_fn
                    retry_res = active_retry(_case, _messages, _schema)
                    prompt_tokens += int(retry_res.get("prompt_tokens") or 0)
                    completion_tokens += int(retry_res.get("completion_tokens") or 0)
                    reasoning_chars += int(retry_res.get("reasoning_chars") or 0)
                    r_finish = (
                        str(retry_res["finish_reason"])
                        if retry_res.get("finish_reason") is not None
                        else None
                    )
                    retry_finish_reason = r_finish
                    return str(retry_res.get("raw_output") or ""), r_finish

                final_raw_out, gr = apply_serving_guardrails(
                    raw_out,
                    str(case["query"]),
                    allowed_categories=allowed,
                    grounding_state=g_state,
                    user_taste_summary=user_taste,
                    finish_reason=finish_reason,
                    retry_fn=_retry_once,
                )
                guardrail_report_dict = gr.as_dict()
                if gr.retry_succeeded:
                    final_finish_reason = retry_finish_reason
                blocking_gr_anoms = [
                    a
                    for a in gr.anomalies
                    if a
                    in {
                        "truncated_length",
                        "repetition_loop",
                        "empty_output",
                        "invalid_json",
                        "invalid_envelope",
                    }
                ]
                final_truncated = bool(
                    {"truncated_length", "repetition_loop"} & set(gr.anomalies)
                ) and not gr.retry_succeeded
                if gr.fallback_used and blocking_gr_anoms:
                    error_msg = f"fallback_after_anomaly:{','.join(blocking_gr_anoms)}"
                elif final_truncated:
                    anom_labels = ",".join(
                        a
                        for a in gr.anomalies
                        if a in {"truncated_length", "repetition_loop"}
                    )
                    error_msg = f"generation_anomaly:{anom_labels}"
            elif error_msg is None:
                off_anoms = [
                    a
                    for a in raw_anomalies
                    if a in {"truncated_length", "repetition_loop", "empty_output", "invalid_json"}
                ]
                if not off_anoms:
                    off_g_state: Literal["none", "evidence", "no_results"] = (
                        (
                            "no_results"
                            if effective_context.upper() == "NO_RESULTS"
                            else "evidence"
                        )
                        if effective_context
                        else "none"
                    )
                    if (
                        validate_decision_against_query(
                            raw_out,
                            str(case["query"]),
                            allowed_categories=allowed,
                            contract_version="v2",
                            grounding_state=off_g_state,
                        ).decision
                        is None
                    ):
                        off_anoms.append("invalid_envelope")
                if off_anoms:
                    error_msg = f"generation_anomaly:{','.join(off_anoms)}"

            latency_ms = round((time.monotonic() - t0) * 1000.0, 3)
            row: dict[str, Any] = {
                "id": str(case["id"]),
                "raw_output": final_raw_out,
                "latency_ms": latency_ms,
                "finish_reason": final_finish_reason,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "reasoning_chars": reasoning_chars,
                "glossary_matched_ids": matched_ids,
                "effective_retrieved_context": effective_context,
                "raw_truncated": raw_truncated,
                "truncated": final_truncated,
                "raw_anomalies": list(raw_anomalies),
                "guardrail_report": guardrail_report_dict,
                "error": error_msg,
            }
            if final_finish_reason != finish_reason:
                row["raw_finish_reason"] = finish_reason
            if final_raw_out != raw_out:
                row["original_raw_output"] = raw_out
            rows.append(row)
            if idx % 10 == 0 or idx == len(selected):
                print(
                    f"[eval-v2] progress {idx}/{len(selected)} last={case['id']} ({latency_ms:.1f}ms)",
                    flush=True,
                )
        return rows

    def _fake_infer(
        case: dict[str, Any], _msgs: list[dict[str, str]], _schema: dict[str, Any]
    ) -> dict[str, Any]:
        mode = cast(TaxonomyMode, case["taxonomy_mode"])
        raw = _fake_response(case, categories_for_mode(mode))
        payload = json.loads(raw)
        payload.setdefault("lookup", None)
        return {
            "raw_output": json.dumps(payload, ensure_ascii=False),
            "finish_reason": "stop",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "reasoning_chars": 0,
        }

    def _http_infer(
        base: str,
        api_key: str | None,
        *,
        temp: float = temperature,
        seed: int | None = None,
    ) -> InferFn:
        return lambda _case, msgs, schema: _call_openai_chat_eval(
            api_base=base,
            model=model,
            messages=msgs,
            schema=schema,
            enable_thinking=enable_thinking,
            temperature=temp,
            max_tokens=max_tokens,
            timeout_seconds=request_timeout,
            api_key=api_key,
            seed=seed,
        )

    rows: list[dict[str, Any]] = []
    fatal_error: BaseException | None = None
    try:
        if fake:
            rows = _run_cases(_fake_infer)
        elif backend == "openai-http":
            key = os.environ.get("OPENAI_API_KEY") or os.environ.get("VLLM_API_KEY")
            rows = _run_cases(
                _http_infer(api_base, key),
                _http_infer(api_base, key, temp=max(temperature, 0.2), seed=42),
            )
        else:
            with _vllm_eval_server_context(
                model=model,
                host=host,
                port=port,
                dtype=dtype,
                gpu_memory_utilization=gpu_memory_utilization,
                max_model_len=max_model_len,
                max_num_seqs=max_num_seqs,
                startup_timeout=startup_timeout,
                log_path=output_dir / "vllm-server.log",
            ) as local_api_base:
                rows = _run_cases(
                    _http_infer(local_api_base, None),
                    _http_infer(local_api_base, None, temp=max(temperature, 0.2), seed=42),
                )
    except BaseException as exc:
        fatal_error = exc
        if rows:
            predictions_path.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                encoding="utf-8",
            )
        raise
    finally:
        if fatal_error is None:
            predictions_path.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                encoding="utf-8",
            )

    metrics = evaluate_benchmark(
        benchmark_path=benchmark_path,
        predictions_path=predictions_path,
        output_path=metrics_path,
        split=split,
        fake=False,
    )
    gr_reports = [r["guardrail_report"] for r in rows if r.get("guardrail_report")]
    guardrails_summary = (
        {
            "applied": apply_guardrails,
            "repaired_rows": sum(1 for g in gr_reports if g["actions"]),
            "retry_attempted_rows": sum(1 for g in gr_reports if g["retry_attempted"]),
            "retry_succeeded_rows": sum(1 for g in gr_reports if g["retry_succeeded"]),
            "fallback_used_rows": sum(1 for g in gr_reports if g["fallback_used"]),
        }
        if apply_guardrails
        else None
    )
    model_label = "fake-simulator" if fake else model
    backend_label = "fake" if fake else backend
    inf_params: dict[str, Any] = {
        "split": split,
        "enable_thinking": enable_thinking,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if apply_guardrails:
        inf_params["retry_params"] = {
            "temperature": max(temperature, 0.2),
            "seed": 42,
        }
    version_manifest = build_eval_version_manifest(
        evaluator_path=Path(__file__).resolve(),
        model=model_label,
        backend=backend_label,
        glossary_path=glossary_path if use_external_glossary else None,
        use_external_glossary=use_external_glossary,
        apply_guardrails=apply_guardrails,
        inference_params=inf_params,
    )
    version_manifest["evaluate_expander_sha256"] = _sha256_file(
        ROOT / "scripts" / "evaluate_expander.py"
    )
    runtime = {
        "schema_version": "1",
        "benchmark_id": bench["benchmark_id"],
        "model": model_label,
        "backend": backend_label,
        "split": split,
        "use_external_glossary": use_external_glossary,
        "apply_guardrails": apply_guardrails,
        "enable_thinking": enable_thinking,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "n_cases": len(selected),
        "glossary_hit_count": sum(1 for r in rows if r["glossary_matched_ids"]),
        "raw_truncated_count": sum(1 for r in rows if r.get("raw_truncated")),
        "truncated_count": sum(1 for r in rows if r.get("truncated")),
        "generation_errors": sum(1 for r in rows if r["error"] is not None),
        "prompt_tokens": sum(int(r["prompt_tokens"]) for r in rows),
        "completion_tokens": sum(int(r["completion_tokens"]) for r in rows),
        "elapsed_seconds": round(time.monotonic() - started_all, 3),
        "gpu": None if fake else _detect_gpu_info(),
        "guardrails_summary": guardrails_summary,
        "version_manifest": version_manifest,
        "summary": metrics["summary"],
    }
    runtime_path.write_text(
        json.dumps(runtime, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return runtime


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--split", choices=("dev", "test", "all"), default="dev")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-1.7B")
    parser.add_argument(
        "--backend", choices=("vllm-server", "openai-http"), default="vllm-server"
    )
    parser.add_argument("--api-base", type=str, default="http://127.0.0.1:8000/v1")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--use-external-glossary", action="store_true")
    parser.add_argument("--apply-guardrails", action="store_true")
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--request-timeout", type=float, default=120.0)
    parser.add_argument("--startup-timeout", type=float, default=600.0)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.80)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-num-seqs", type=int, default=4)
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--fake", action="store_true")
    args = parser.parse_args()
    runtime = run_eval_v2_colab(
        benchmark_path=args.benchmark,
        split=args.split,
        model=args.model,
        backend=args.backend,
        api_base=args.api_base,
        host=args.host,
        port=args.port,
        output_dir=args.output_dir,
        use_external_glossary=args.use_external_glossary,
        apply_guardrails=args.apply_guardrails,
        enable_thinking=args.enable_thinking,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        request_timeout=args.request_timeout,
        startup_timeout=args.startup_timeout,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        dtype=args.dtype,
        fake=args.fake,
    )
    print(json.dumps(runtime, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
