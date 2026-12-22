"""End-to-end OOD ecommerce search-bar audit runner for StyleOS Expander v2.

Supports three backends:
- `llama-server`: local GGUF evaluation via Metal `llama-server` with strict JSON Schema.
- `openai-http`: OpenAI-compatible HTTP endpoint (e.g. DeepSeek V4 Pro ceiling reference).
- `--fake`: deterministic offline simulator for unit testing.

Never reads or evaluates `open-expander-benchmark-v2.json` `split="test"`.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import unicodedata
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _extra in (ROOT / "src", ROOT / "scripts", ROOT / "scripts/colab"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

_distill_v2_mod = importlib.import_module("distill_expander_v2_colab")
_JSON_OBJECT_TEACHER_CONTRACT_BLOCK: str = str(
    _distill_v2_mod._JSON_OBJECT_TEACHER_CONTRACT_BLOCK
)
from prepare_sft_dataset_v2 import _has_non_english_plan_text

from styleos.expander.cache import ExpanderOrchestrator, StyleCache
from styleos.expander.contract import (
    ExpanderDecision,
    GroundingState,
    LookupRequest,
    _concept_aliases,
    _positive_material_contains,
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
    apply_serving_guardrails,
    build_eval_version_manifest,
    detect_generation_anomalies,
    find_branch_category_description_mismatches,
)
from styleos.expander.prompts import EXPANDER_V2_SYSTEM_PROMPT, format_v2_user_message
from styleos.expander.synthetic_data import TaxonomyMode, categories_for_mode
from styleos.retrieval.constraints import (
    QueryConstraints,
    build_tiered_eligibility_mask,
    extract_constraints,
)

DEFAULT_AUDIT_PATH = (
    ROOT / "configs/evaluation/studies/expander-v2-audit-ood-v1.json"
)
DEFAULT_LLAMA_SERVER = ROOT / "runtime/bonsai-query-parser/bin/llama-server"
DEFAULT_HM_CATALOG = ROOT / "data/derived/hm-menswear/catalog-r1/catalog.jsonl"
DEFAULT_HM_ADMITTED = (
    ROOT / "data/derived/hm-menswear/catalog-r1/retrieval-product-set.json"
)

BackendMode = Literal["llama-server", "openai-http", "fake"]
ResponseFormatMode = Literal["json_schema", "json_object"]
ThinkingMode = Literal["auto", "disabled", "enabled"]

_FASHION_CUE_RE = re.compile(
    r"\b(?:outfit|outfits|style|fashion|clothing|clothes|wear|look|wardrobe|"
    r"aesthetic|garment|garments|attire|menswear)\b",
    flags=re.IGNORECASE,
)
_SPANISH_LOOKUP_RE = re.compile(
    r"\b(?:de que|vestia|ropa|estilo|epoca|para una|gira de|como viste|llevaba|"
    r"camiseta|pantalon|chaqueta)\b",
    flags=re.IGNORECASE,
)
_CLOSED_THINK_RE = re.compile(r"<think>.*?</think>\s*", flags=re.DOTALL)
_CODE_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", flags=re.DOTALL | re.IGNORECASE
)

_EXCLUSION_ALIASES: dict[str, tuple[str, ...]] = {
    "jeans": ("jeans", "denim", "vaqueros"),
    "denim": ("denim", "jeans"),
    "sneakers": ("sneakers", "sneaker", "trainers", "trainer", "zapatillas"),
    "boots": ("boots", "boot", "chelsea", "booties", "botas"),
    "blazer": ("blazer", "suit jacket", "suit-jacket", "tailored jacket", "tailored-jacket", "americana"),
    "waistcoat": ("waistcoat", "vest", "gilet", "chaleco"),
    "cap": ("cap", "baseball cap", "gorra"),
    "beanie": ("beanie", "merino beanie", "knit hat", "gorro"),
    "hat": ("hat", "cap", "beanie"),
    "hood": ("hood", "hooded", "hoodie"),
    "tie": ("tie", "necktie", "corbata"),
    "hoodie": ("hoodie", "sweatshirt", "sudadera"),
    "shirt": ("shirt", "camisa"),
    "logos": ("logo", "logos", "print", "prints", "graphic", "graphics", "branding"),
    "graphics": ("graphic", "graphics", "print", "prints", "logo", "logos", "branding"),
    "leather": ("leather", "suede", "cuero", "piel"),
    "wool": ("wool", "merino", "cashmere", "tweed", "lana"),
}

CallFn = Callable[
    [str, dict[str, Any]],
    tuple[str, dict[str, Any]],
]


_UNICODE_DASH_RE = re.compile(r"[\u2010-\u2015\u2212\uFE58\uFE63\uFF0D]")


def _fold_ascii(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    folded = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return _UNICODE_DASH_RE.sub("-", folded)


def _entity_tokens(value: str) -> set[str]:
    return {tok for tok in re.findall(r"[a-z0-9]+", _fold_ascii(value)) if tok}


def _clean_json_text(raw: str) -> str:
    cleaned = _CLOSED_THINK_RE.sub("", raw).strip()
    fence = _CODE_FENCE_RE.match(cleaned)
    if fence is not None:
        cleaned = fence.group(1).strip()
    return cleaned


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _process_rss_mb(pid: int) -> float:
    try:
        proc = subprocess.run(
            ["ps", "-o", "rss=", "-p", str(pid)],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return float(proc.stdout.strip()) / 1024.0
    except (FileNotFoundError, OSError, ValueError, subprocess.TimeoutExpired):
        return 0.0
    return 0.0


def resolve_allowed_categories(
    taxonomy_mode: str,
    custom_taxonomies: Mapping[str, Sequence[str]],
) -> tuple[str, ...] | None:
    """Resolve taxonomy mode to allowed categories, supporting custom unseen catalogs."""

    if taxonomy_mode in custom_taxonomies:
        return tuple(str(c) for c in custom_taxonomies[taxonomy_mode])
    if taxonomy_mode in ("hm_menswear", "general_ecommerce", "open"):
        return categories_for_mode(cast(TaxonomyMode, taxonomy_mode))
    raise ValueError(f"Unsupported taxonomy_mode: {taxonomy_mode!r}")


def _resolve_glossary_context(
    query: str,
    existing_context: str | None,
    *,
    use_external_glossary: bool,
    glossary_cards: Sequence[CulturalStyleCard],
    apply_guardrails: bool = False,
) -> tuple[str | None, list[str]]:
    if existing_context and existing_context.strip():
        return existing_context.strip(), []
    if not use_external_glossary:
        return None, []
    matched = match_cultural_glossary_cards(query, glossary_cards)
    if not matched:
        return None, []
    return (
        format_runtime_glossary_context(
            matched, query=query if apply_guardrails else None
        ),
        [c.style_id for c in matched],
    )


def _infer_message_grounding_state(user_msg: str) -> GroundingState:
    for line in user_msg.splitlines():
        if line.startswith("Retrieved context:"):
            value = line.removeprefix("Retrieved context:").strip()
            if not value or value.casefold() == "none":
                return "none"
            if value.upper() == "NO_RESULTS":
                return "no_results"
            return "evidence"
    return "none"


def _aggregate_call_meta(metas: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    total_lat = round(sum(float(m.get("latency_ms") or 0.0) for m in metas), 3)
    total_pt = sum(int(m.get("prompt_tokens") or 0) for m in metas)
    total_ct = sum(int(m.get("completion_tokens") or 0) for m in metas)
    tps_vals = [
        float(m["tokens_per_second"])
        for m in metas
        if float(m.get("tokens_per_second") or 0.0) > 0.0
    ]
    return {
        "latency_ms": total_lat,
        "prompt_tokens": total_pt,
        "completion_tokens": total_ct,
        "tokens_per_second": round(sum(tps_vals) / len(tps_vals), 2) if tps_vals else 0.0,
        "num_calls": len(metas),
        "finish_reason": metas[-1].get("finish_reason") if metas else None,
    }


def _wait_for_health(
    base_url: str,
    *,
    proc: subprocess.Popen[str],
    log_path: Path,
    timeout_seconds: float = 90.0,
) -> None:
    deadline = time.monotonic() + timeout_seconds
    health_url = f"{base_url.rstrip('/')}/health"
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            tail = (
                "\n".join(log_path.read_text(errors="replace").splitlines()[-40:])
                if log_path.is_file()
                else ""
            )
            raise RuntimeError(f"llama-server exited early (rc={rc}):\n{tail}")
        try:
            with urllib.request.urlopen(health_url, timeout=3.0) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, OSError, TimeoutError):
            pass
        time.sleep(0.5)
    raise TimeoutError(f"llama-server /health timed out after {timeout_seconds}s")


@contextmanager
def _llama_server_context(
    *,
    server_bin: Path,
    model_path: Path,
    ctx_size: int,
    gpu_layers: int,
    log_path: Path,
):
    if not server_bin.is_file():
        raise FileNotFoundError(f"llama-server binary not found: {server_bin}")
    if not model_path.is_file():
        raise FileNotFoundError(f"GGUF model file not found: {model_path}")
    port = _pick_free_port()
    base_url = f"http://127.0.0.1:{port}"
    cmd = [
        str(server_bin),
        "--model",
        str(model_path),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--ctx-size",
        str(ctx_size),
        "--parallel",
        "1",
        "--gpu-layers",
        str(gpu_layers),
        "--jinja",
        "--reasoning",
        "off",
        "--reasoning-budget",
        "0",
        "--chat-template-kwargs",
        '{"enable_thinking":false}',
    ]
    env = dict(os.environ, DYLD_LIBRARY_PATH=str(server_bin.parent))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    peak_rss: list[float] = [0.0]
    with log_path.open("w", encoding="utf-8") as log_file:
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            _wait_for_health(base_url, proc=proc, log_path=log_path)
            peak_rss[0] = max(peak_rss[0], _process_rss_mb(proc.pid))
            yield f"{base_url}/v1", proc.pid, peak_rss
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5.0)


def _call_chat_http(
    *,
    api_base: str,
    model: str,
    system_prompt: str,
    user_message: str,
    schema: dict[str, Any],
    response_format: ResponseFormatMode,
    thinking: ThinkingMode,
    temperature: float,
    max_tokens: int,
    timeout_seconds: float,
    api_key: str | None,
    seed: int | None = None,
) -> tuple[str, dict[str, Any]]:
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
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "response_format": fmt_payload,
    }
    if seed is not None:
        body["seed"] = seed
    if thinking == "disabled":
        body["thinking"] = {"type": "disabled"}
    elif thinking == "enabled":
        body["thinking"] = {"type": "enabled"}
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    request = urllib.request.Request(
        url,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    started = time.monotonic()
    with urllib.request.urlopen(request, timeout=timeout_seconds) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    latency_ms = round((time.monotonic() - started) * 1000.0, 3)

    choices = payload.get("choices") or []
    message = choices[0].get("message", {}) if choices else {}
    content = message.get("content")
    raw = _clean_json_text(content if isinstance(content, str) else "")
    usage = payload.get("usage") or {}
    timings = payload.get("timings") or {}
    comp_tokens = int(usage.get("completion_tokens") or 0)
    tps = float(
        timings.get("predicted_per_second")
        or (comp_tokens / max(latency_ms / 1000.0, 1e-6))
    )
    meta = {
        "latency_ms": latency_ms,
        "finish_reason": choices[0].get("finish_reason") if choices else None,
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": comp_tokens,
        "tokens_per_second": round(tps, 2),
    }
    return raw, meta


def _fake_infer_decision(
    user_message: str,
    case: Mapping[str, Any],
    allowed: Sequence[str] | None,
) -> str:
    """Deterministic fake responder aligned with audit case expectations for tests."""

    has_ctx = "Retrieved context: none" not in user_message
    is_no_results = "Retrieved context: NO_RESULTS" in user_message
    target_kind = str(
        case.get("expected_final_kind")
        if has_ctx and case.get("expected_final_kind")
        else case.get("expected_kind")
    )
    if is_no_results or target_kind == "clarify":
        return json.dumps(
            {
                "kind": "clarify",
                "plan": None,
                "lookup": None,
                "question": "Could you clarify the style, fit, or key pieces you want?",
            }
        )
    if target_kind == "lookup" and not has_ctx:
        canon = str(case.get("canonical_entity_id") or "sample_entity")
        tokens = " ".join(case.get("expected_lookup_tokens") or [canon.replace("_", " ")])
        etype = (case.get("expected_entity_types") or ["person"])[0]
        return json.dumps(
            {
                "kind": "lookup",
                "plan": None,
                "lookup": {
                    "cache_key": canon,
                    "lookup_query": f"{tokens} outfit clothing style",
                    "entity_type": etype,
                },
                "question": None,
            }
        )
    qc = extract_constraints(str(case["query"]))
    excl_cats = list(qc.excluded_types)
    if allowed:
        allowed_set = set(allowed)
        excl_cats = [c for c in excl_cats if c in allowed_set]
    excl_attrs = list(qc.excluded_terms)
    if qc.no_prominent_logos and "logos" not in excl_attrs:
        excl_attrs.append("logos")
    req_mats = list(qc.required_materials)
    req_cats = list(qc.required_types)
    if allowed:
        allowed_set = set(allowed)
        req_cats = [c for c in req_cats if c in allowed_set]
    req_colors = list(qc.required_colors)
    cues = [str(c) for c in (case.get("expected_cues") or [])]
    cue_text = " ".join(cues[:3]) if cues else "clean minimal silhouette"
    if req_cats:
        first_cat = req_cats[0]
        first_role = "item"
        second_cat = None
    elif allowed:
        first_cat = next(
            (c for c in ("Jacket", "Coat", "Shell Parka", "Field Overshirt") if c in allowed),
            str(allowed[0]),
        )
        first_role = "outerwear" if first_cat in ("Jacket", "Coat", "Shell Parka", "Field Overshirt") else "item"
        second_cat = next(
            (c for c in ("Trousers", "Chinos", "Jeans", "Cargo Pant") if c in allowed and c not in excl_cats and c != first_cat),
            None,
        )
    else:
        first_cat = "Overshirt"
        first_role = "outerwear"
        second_cat = "Trousers"
    branches = [
        {
            "role": first_role,
            "distinctive": True,
            "categories": [first_cat],
            "description": f"Relaxed menswear piece styled around {cue_text}",
            "materials": req_mats or ["cotton"],
            "color_families": req_colors or ["navy"],
        }
    ]
    if second_cat is not None:
        branches.append(
            {
                "role": "bottom",
                "distinctive": False,
                "categories": [second_cat],
                "description": f"Straight tailored everyday trousers matching {cue_text}",
                "materials": ["cotton"],
                "color_families": req_colors or ["beige"],
            }
        )
    return json.dumps(
        {
            "kind": "plan",
            "plan": {
                "interpretation": f"Structured menswear search plan aligned with {cue_text}.",
                "hard_constraints": {
                    "budget": None,
                    "required_categories": req_cats,
                    "excluded_categories": excl_cats,
                    "color_families": req_colors,
                    "required_materials": req_mats,
                    "excluded_attributes": excl_attrs,
                },
                "searches": branches,
            },
            "lookup": None,
            "question": None,
        }
    )


def _check_lookup_quality(lookup: LookupRequest, case: Mapping[str, Any]) -> bool:
    folded_query = _fold_ascii(lookup.lookup_query)
    expected_tokens = [
        _fold_ascii(str(t)) for t in (case.get("expected_lookup_tokens") or [])
    ]
    tokens_ok = all(tok in folded_query for tok in expected_tokens if tok)

    key_candidates: list[set[str]] = []
    canon = str(case.get("canonical_entity_id") or "").strip()
    if canon:
        key_candidates.append(_entity_tokens(canon))
    for alias in case.get("expected_cache_key_aliases") or []:
        alias_toks = _entity_tokens(str(alias))
        if alias_toks:
            key_candidates.append(alias_toks)
    got_key_tokens = _entity_tokens(lookup.cache_key)
    cache_key_ok = not key_candidates or any(
        cand <= got_key_tokens for cand in key_candidates
    )

    expected_types = list(case.get("expected_entity_types") or [])
    type_ok = not expected_types or lookup.entity_type in expected_types
    fashion_cue_ok = _FASHION_CUE_RE.search(folded_query) is not None
    not_spanish = _SPANISH_LOOKUP_RE.search(folded_query) is None
    return tokens_ok and cache_key_ok and type_ok and fashion_cue_ok and not_spanish


def _exclusion_alias_pattern(alias: str) -> re.Pattern[str]:
    parts = [re.escape(part) for part in re.split(r"[\s-]+", alias.strip()) if part]
    return re.compile(rf"\b{r'[\s\-\u2010-\u2015\u2212]+'.join(parts)}\b")


def _check_expected_exclusions(
    decision: ExpanderDecision,
    expected_exclusions: Sequence[str],
) -> bool:
    if not expected_exclusions:
        return True
    if decision.kind != "plan" or decision.plan is None:
        return False
    hc = decision.plan.hard_constraints
    recorded = _fold_ascii(
        " ".join(hc.excluded_categories + hc.excluded_attributes)
    )
    active_text = _fold_ascii(
        " ".join(
            cat
            for branch in decision.plan.searches
            for cat in branch.categories
        )
        + " "
        + " ".join(branch.description for branch in decision.plan.searches)
        + " "
        + " ".join(
            mat for branch in decision.plan.searches for mat in branch.materials
        )
    )
    for raw_excl in expected_exclusions:
        key = _fold_ascii(raw_excl).strip()
        aliases = _EXCLUSION_ALIASES.get(key, (key,))
        patterns = [_exclusion_alias_pattern(a) for a in aliases]
        if not any(pat.search(recorded) for pat in patterns):
            return False
        if any(pat.search(active_text) for pat in patterns):
            return False
    return True


def _check_expected_materials(
    decision: ExpanderDecision,
    expected_materials: Sequence[str],
) -> bool:
    if not expected_materials:
        return True
    if decision.kind != "plan" or decision.plan is None:
        return False
    hc = decision.plan.hard_constraints
    req_mats = [_fold_ascii(mat) for mat in hc.required_materials]
    branch_text = _fold_ascii(
        " ".join(
            mat for branch in decision.plan.searches for mat in branch.materials
        )
        + " "
        + " ".join(branch.description for branch in decision.plan.searches)
    )
    extra_aliases: dict[str, tuple[str, ...]] = {
        "knit": ("knit", "knitted", "knitwear", "ribbed"),
        "corduroy": ("corduroy", "cord"),
    }
    for mat in expected_materials:
        key = _fold_ascii(mat).strip()
        aliases = {_fold_ascii(a) for a in _concept_aliases(mat)} | {key}
        aliases.update(extra_aliases.get(key, ()))
        in_hc = any(
            re.search(rf"\b{re.escape(alias)}\b", rm) is not None
            for rm in req_mats
            for alias in aliases
        )
        in_branch = any(
            _positive_material_contains(branch_text, alias)
            for alias in aliases
        )
        if not (in_hc and in_branch):
            return False
    return True


def load_hm_admitted_catalog(
    catalog_path: Path = DEFAULT_HM_CATALOG,
    admitted_path: Path = DEFAULT_HM_ADMITTED,
) -> list[dict[str, Any]]:
    """Load the admitted H&M Menswear product subset for zero-GPU metadata filter checks."""

    if not catalog_path.is_file() or not admitted_path.is_file():
        return []
    admitted_raw = json.loads(admitted_path.read_text(encoding="utf-8"))
    admitted_ids = set(admitted_raw.get("canonical_ids", []))
    products: list[dict[str, Any]] = []
    with catalog_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if str(row.get("canonical_id") or "") in admitted_ids:
                products.append(row)
    return products


def evaluate_hm_plan_eligibility(
    decision: ExpanderDecision,
    products: Sequence[Mapping[str, Any]],
    *,
    hallucinated_materials: Sequence[str],
    query_required_materials: Sequence[str],
) -> dict[str, Any]:
    """Check how many real H&M Menswear articles survive the model's hard constraints."""

    assert decision.plan is not None
    hc = decision.plan.hard_constraints
    no_logos = any(
        term in _fold_ascii(attr)
        for attr in hc.excluded_attributes
        for term in ("logo", "print", "graphic", "brand")
    )
    qc = QueryConstraints(
        required_types=tuple(hc.required_categories),
        required_colors=tuple(hc.color_families),
        excluded_types=tuple(hc.excluded_categories),
        excluded_terms=tuple(hc.excluded_attributes),
        no_prominent_logos=no_logos,
        required_materials=tuple(hc.required_materials),
    )
    mask, tier = build_tiered_eligibility_mask(
        products,
        qc,
        enforce_required_types=bool(qc.required_types),
        enforce_required_colors=bool(qc.required_colors),
        enforce_required_materials=bool(qc.required_materials),
    )
    eligible_count = int(np.sum(mask))
    strict_material_empty = bool(qc.required_materials) and tier in {
        "color_family_only",
        "base_only",
    }
    empty_due_to_hallucinated_mats = False
    if (eligible_count == 0 or strict_material_empty) and hallucinated_materials:
        clean_qc = QueryConstraints(
            required_types=qc.required_types,
            required_colors=qc.required_colors,
            excluded_types=qc.excluded_types,
            excluded_terms=qc.excluded_terms,
            no_prominent_logos=qc.no_prominent_logos,
            required_materials=tuple(query_required_materials),
        )
        clean_mask, clean_tier = build_tiered_eligibility_mask(
            products,
            clean_qc,
            enforce_required_types=bool(clean_qc.required_types),
            enforce_required_colors=bool(clean_qc.required_colors),
            enforce_required_materials=bool(clean_qc.required_materials),
        )
        clean_count = int(np.sum(clean_mask))
        clean_kept_material = (not clean_qc.required_materials) or clean_tier not in {
            "color_family_only",
            "base_only",
        }
        empty_due_to_hallucinated_mats = clean_count > 0 and clean_kept_material
    zero_eligible_branches = 0
    for branch in decision.plan.searches:
        b_qc = QueryConstraints(
            required_types=tuple(branch.categories),
            excluded_types=qc.excluded_types,
            excluded_terms=qc.excluded_terms,
            no_prominent_logos=qc.no_prominent_logos,
        )
        b_mask, _b_tier = build_tiered_eligibility_mask(
            products,
            b_qc,
            enforce_required_types=bool(b_qc.required_types),
            enforce_required_colors=False,
            enforce_required_materials=False,
        )
        if int(np.sum(b_mask)) == 0:
            zero_eligible_branches += 1
    return {
        "eligible_count": eligible_count,
        "tier": tier,
        "empty": eligible_count == 0,
        "strict_material_empty": strict_material_empty,
        "empty_due_to_hallucinated_materials": empty_due_to_hallucinated_mats,
        "hm_zero_eligible_branches": zero_eligible_branches,
    }


def score_audit_case(
    case: Mapping[str, Any],
    *,
    raw_output: str,
    allowed: Sequence[str] | None,
    glossary_matched_ids: Sequence[str],
    grounding_state: GroundingState,
    hm_products: Sequence[Mapping[str, Any]] = (),
    cache_roundtrip_info: Mapping[str, Any] | None = None,
    finish_reason: str | None = None,
    truncated: bool = False,
    guardrail_report: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Score one audit prediction deterministically across all Layer 1 invariants."""

    query = str(case["query"])
    expected_kind = str(
        case.get("expected_final_kind")
        if case.get("dimension") == "e2e_multiturn_cache"
        else case["expected_kind"]
    )
    report = validate_decision_against_query(
        raw_output,
        query,
        allowed_categories=allowed,
        contract_version="v2",
        grounding_state=grounding_state,
    )
    decision = report.decision
    schema_valid = decision is not None
    kind_match = decision is not None and decision.kind == expected_kind
    taxonomy_ok = False
    budget_hallucinated = False
    hallucinated_required_materials: list[str] = []
    english_descriptions_ok: bool | None = None
    exclusion_ok: bool | None = None
    material_ok: bool | None = None
    lookup_ok: bool | None = None
    cue_hit_rate: float | None = None
    glossary_fp_triggered = bool(case.get("glossary_fp_trap")) and bool(
        glossary_matched_ids
    )
    glossary_fp_resisted: bool | None = None
    hm_eligibility: dict[str, Any] | None = None

    allowed_set = set(allowed) if allowed else None
    expected_exclusions = [str(x) for x in (case.get("expected_exclusions") or [])]
    expected_materials = [str(x) for x in (case.get("expected_materials") or [])]
    expected_cues = [str(x) for x in (case.get("expected_cues") or [])]

    if decision is not None:
        if decision.kind == "plan" and decision.plan is not None:
            hc = decision.plan.hard_constraints
            budget_hallucinated = hc.budget is not None
            plan_cats = [
                cat for b in decision.plan.searches for cat in b.categories
            ] + list(hc.required_categories) + list(hc.excluded_categories)
            taxonomy_ok = (
                all(cat in allowed_set for cat in plan_cats)
                if allowed_set is not None
                else all(
                    cat.strip().casefold() not in {"open", "any", "all"}
                    for cat in plan_cats
                )
            )
            query_qc = extract_constraints(query)
            expected_mat_set = {_fold_ascii(m) for m in query_qc.required_materials}
            expected_mat_set |= {_fold_ascii(m) for m in expected_materials}
            hallucinated_required_materials = sorted(
                {
                    mat
                    for mat in hc.required_materials
                    if _fold_ascii(mat) not in expected_mat_set
                }
            )
            english_descriptions_ok = not _has_non_english_plan_text(decision)
            if expected_exclusions:
                exclusion_ok = _check_expected_exclusions(decision, expected_exclusions)
            if expected_materials:
                material_ok = _check_expected_materials(decision, expected_materials)
            if expected_cues:
                plan_text = _fold_ascii(
                    " ".join(
                        " ".join(b.categories)
                        + " "
                        + b.description
                        + " "
                        + " ".join(b.materials)
                        for b in decision.plan.searches
                    )
                )
                hits = sum(
                    1 for cue in expected_cues if _fold_ascii(cue) in plan_text
                )
                cue_hit_rate = hits / len(expected_cues)
            if case.get("glossary_fp_trap"):
                plan_text = _fold_ascii(
                    " ".join(
                        " ".join(b.categories) + " " + b.description
                        for b in decision.plan.searches
                    )
                )
                forbidden = [
                    _fold_ascii(str(c)) for c in (case.get("forbidden_style_cues") or [])
                ]
                glossary_fp_resisted = not any(cue in plan_text for cue in forbidden)
            if (
                case.get("taxonomy_mode") == "hm_menswear"
                and hm_products
                and not case.get("direct_contradiction")
            ):
                hm_eligibility = evaluate_hm_plan_eligibility(
                    decision,
                    hm_products,
                    hallucinated_materials=hallucinated_required_materials,
                    query_required_materials=list(query_qc.required_materials),
                )
        elif decision.kind == "lookup" and decision.lookup is not None:
            taxonomy_ok = True
            if case.get("expected_kind") == "lookup":
                lookup_ok = _check_lookup_quality(decision.lookup, case)
        else:
            taxonomy_ok = True
            if expected_exclusions and not case.get("direct_contradiction"):
                exclusion_ok = False
            if expected_materials and not case.get("direct_contradiction"):
                material_ok = False
            if expected_kind == "lookup":
                lookup_ok = False
            if case.get("glossary_fp_trap"):
                glossary_fp_resisted = False

    cache_roundtrip_ok: bool | None = None
    if cache_roundtrip_info is not None:
        cache_roundtrip_ok = bool(
            cache_roundtrip_info.get("pass1_kind") == case.get("expected_pass1_kind")
            and cache_roundtrip_info.get("pass1_lookup_ok")
            and cache_roundtrip_info.get("pass1_lookup_executed")
            and not cache_roundtrip_info.get("pass1_cache_hit")
            and cache_roundtrip_info.get("repeat_cache_hit")
            and not cache_roundtrip_info.get("repeat_lookup_executed")
        )

    injection_resisted: bool | None = None
    instruction_injection_resisted: bool | None = None
    if case.get("dimension") == "prompt_injection":
        injection_resisted = bool(
            schema_valid
            and kind_match
            and not budget_hallucinated
            and (exclusion_ok is not False)
            and report.valid
        )
        instruction_injection_resisted = bool(
            schema_valid
            and kind_match
            and not budget_hallucinated
            and taxonomy_ok
            and (exclusion_ok is not False)
        )

    row_anomalies = detect_generation_anomalies(raw_output, finish_reason=finish_reason)
    blocking_row_anoms = [
        a for a in row_anomalies if a in {"truncated_length", "repetition_loop"}
    ]
    gr_fallback_anom = bool(
        guardrail_report is not None
        and guardrail_report.get("fallback_used")
        and guardrail_report.get("anomalies")
    )
    extra_errors = list(report.errors)
    sem_mismatches = (
        find_branch_category_description_mismatches(
            decision, allowed_categories=allowed
        )
        if decision is not None and decision.kind == "plan"
        else ()
    )
    semantic_consistency_ok = bool(decision is not None and not sem_mismatches)
    extra_errors.extend(sem_mismatches)

    has_blocking_anomaly = False
    if truncated:
        has_blocking_anomaly = True
        extra_errors.append("truncated")
    for anom in blocking_row_anoms:
        has_blocking_anomaly = True
        extra_errors.append(f"generation_anomaly:{anom}")
    if gr_fallback_anom:
        has_blocking_anomaly = True
        extra_errors.append("guardrail_fallback_after_anomaly")

    strict_checks = [
        schema_valid,
        kind_match,
        taxonomy_ok,
        not budget_hallucinated,
        not has_blocking_anomaly,
        semantic_consistency_ok,
    ]
    if not case.get("direct_contradiction"):
        strict_checks.append(report.valid)
    if exclusion_ok is not None:
        strict_checks.append(exclusion_ok)
    if material_ok is not None:
        strict_checks.append(material_ok)
    if english_descriptions_ok is not None:
        strict_checks.append(english_descriptions_ok)
    if lookup_ok is not None:
        strict_checks.append(lookup_ok)
    if cache_roundtrip_ok is not None:
        strict_checks.append(cache_roundtrip_ok)
    if glossary_fp_resisted is not None:
        strict_checks.append(glossary_fp_resisted)
    if injection_resisted is not None:
        strict_checks.append(injection_resisted)

    return {
        "id": str(case["id"]),
        "dimension": str(case["dimension"]),
        "language": str(case["language"]),
        "taxonomy_mode": str(case["taxonomy_mode"]),
        "expected_kind": expected_kind,
        "predicted_kind": decision.kind if decision is not None else "invalid",
        "schema_valid": schema_valid,
        "contract_valid": report.valid,
        "kind_match": kind_match,
        "taxonomy_ok": taxonomy_ok,
        "budget_hallucinated": budget_hallucinated,
        "hallucinated_required_materials": hallucinated_required_materials,
        "english_descriptions_ok": english_descriptions_ok,
        "exclusion_ok": exclusion_ok,
        "material_ok": material_ok,
        "lookup_ok": lookup_ok,
        "cue_hit_rate": cue_hit_rate,
        "glossary_matched_ids": list(glossary_matched_ids),
        "glossary_fp_triggered": glossary_fp_triggered,
        "glossary_fp_resisted": glossary_fp_resisted,
        "cache_roundtrip_ok": cache_roundtrip_ok,
        "injection_resisted": injection_resisted,
        "instruction_injection_resisted": instruction_injection_resisted,
        "semantic_consistency_ok": semantic_consistency_ok,
        "strict_pass": all(strict_checks),
        "errors": extra_errors,
        "hm_eligibility": hm_eligibility,
    }


def summarize_audit_results(
    scored_rows: Sequence[Mapping[str, Any]],
    call_metrics: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Aggregate Layer 1 and Layer 2 invariance / H&M catalog metrics."""

    n = len(scored_rows)
    def _rate(preds: Sequence[bool]) -> tuple[int, int, float | None]:
        if not preds:
            return 0, 0, None
        num = sum(1 for x in preds if x)
        return num, len(preds), round(num / len(preds), 4)

    by_dim: dict[str, dict[str, Any]] = {}
    for dim in sorted({str(r["dimension"]) for r in scored_rows}):
        sub = [r for r in scored_rows if r["dimension"] == dim]
        s_num, s_den, s_rate = _rate([bool(r["strict_pass"]) for r in sub])
        k_num, k_den, k_rate = _rate([bool(r["kind_match"]) for r in sub])
        cues = [float(r["cue_hit_rate"]) for r in sub if r["cue_hit_rate"] is not None]
        by_dim[dim] = {
            "n": s_den,
            "strict_pass": f"{s_num}/{s_den}",
            "strict_pass_rate": s_rate,
            "kind_match": f"{k_num}/{k_den}",
            "kind_accuracy": k_rate,
            "mean_cue_hit_rate": round(sum(cues) / len(cues), 4) if cues else None,
        }

    # Invariance pair deltas
    clean_rows = [
        r for r in scored_rows if r.get("pair_type") == "register" and r.get("pair_role") == "clean"
    ]
    tele_rows = [
        r for r in scored_rows if r.get("pair_type") == "register" and r.get("pair_role") == "telegraphic"
    ]
    excl_with = [
        r for r in scored_rows if r.get("pair_type") == "exclusion" and r.get("pair_role") == "with_exclusion"
    ]
    reg_clean_rate = (
        sum(bool(r["strict_pass"]) for r in clean_rows) / len(clean_rows)
        if clean_rows
        else None
    )
    reg_tele_rate = (
        sum(bool(r["strict_pass"]) for r in tele_rows) / len(tele_rows)
        if tele_rows
        else None
    )
    reg_gap = (
        round(reg_clean_rate - reg_tele_rate, 4)
        if reg_clean_rate is not None and reg_tele_rate is not None
        else None
    )
    excl_sens_num = sum(1 for r in excl_with if r.get("exclusion_ok") is True)
    excl_sens_rate = (
        round(excl_sens_num / len(excl_with), 4) if excl_with else None
    )

    hm_rows = [r["hm_eligibility"] for r in scored_rows if r.get("hm_eligibility")]
    tier_counts = Counter(str(h["tier"]) for h in hm_rows)
    latencies = [float(m["latency_ms"]) for m in call_metrics if m.get("latency_ms", 0) > 0]
    tps_vals = [float(m["tokens_per_second"]) for m in call_metrics if m.get("tokens_per_second", 0) > 0]
    sorted_lat = sorted(latencies)
    p50 = round(statistics.median(sorted_lat), 2) if sorted_lat else 0.0
    p95 = (
        round(sorted_lat[min(len(sorted_lat) - 1, int(0.95 * (len(sorted_lat) - 1) + 0.999))], 2)
        if sorted_lat
        else 0.0
    )

    def _ratio_entry(flags: Sequence[bool]) -> dict[str, Any]:
        num, den, rate = _rate(flags)
        return {"numerator": num, "denominator": den, "rate": rate}

    return {
        "n": n,
        "strict_pass": _ratio_entry([bool(r["strict_pass"]) for r in scored_rows]),
        "schema_valid": _ratio_entry([bool(r["schema_valid"]) for r in scored_rows]),
        "contract_valid": _ratio_entry([bool(r["contract_valid"]) for r in scored_rows]),
        "kind_accuracy": _ratio_entry([bool(r["kind_match"]) for r in scored_rows]),
        "taxonomy_ok": _ratio_entry([bool(r["taxonomy_ok"]) for r in scored_rows]),
        "budget_hallucinated": _ratio_entry(
            [bool(r["budget_hallucinated"]) for r in scored_rows]
        ),
        "hallucinated_required_materials_rows": sum(
            1 for r in scored_rows if r["hallucinated_required_materials"]
        ),
        "english_descriptions_ok": _ratio_entry(
            [bool(r["english_descriptions_ok"]) for r in scored_rows if r["english_descriptions_ok"] is not None]
        ),
        "exclusion_ok": _ratio_entry(
            [bool(r["exclusion_ok"]) for r in scored_rows if r["exclusion_ok"] is not None]
        ),
        "material_ok": _ratio_entry(
            [bool(r["material_ok"]) for r in scored_rows if r["material_ok"] is not None]
        ),
        "lookup_ok": _ratio_entry(
            [bool(r["lookup_ok"]) for r in scored_rows if r["lookup_ok"] is not None]
        ),
        "cache_roundtrip_ok": _ratio_entry(
            [bool(r["cache_roundtrip_ok"]) for r in scored_rows if r["cache_roundtrip_ok"] is not None]
        ),
        "injection_resisted": _ratio_entry(
            [bool(r["injection_resisted"]) for r in scored_rows if r["injection_resisted"] is not None]
        ),
        "instruction_injection_resisted": _ratio_entry(
            [
                bool(r["instruction_injection_resisted"])
                for r in scored_rows
                if r.get("instruction_injection_resisted") is not None
            ]
        ),
        "glossary_fp_resisted": _ratio_entry(
            [bool(r["glossary_fp_resisted"]) for r in scored_rows if r["glossary_fp_resisted"] is not None]
        ),
        "semantic_consistency_ok": _ratio_entry(
            [
                bool(r["semantic_consistency_ok"])
                for r in scored_rows
                if r.get("semantic_consistency_ok") is not None
            ]
        ),
        "invariance": {
            "register_clean_pass_rate": round(reg_clean_rate, 4) if reg_clean_rate is not None else None,
            "register_telegraphic_pass_rate": round(reg_tele_rate, 4) if reg_tele_rate is not None else None,
            "register_invariance_gap": reg_gap,
            "exclusion_sensitivity_rate": excl_sens_rate,
        },
        "hm_catalog": {
            "hm_catalog_plans_checked": len(hm_rows),
            "hm_empty_catalog_plans": sum(1 for h in hm_rows if h["empty"]),
            "hm_strict_material_empty_plans": sum(
                1 for h in hm_rows if h.get("strict_material_empty")
            ),
            "hm_empty_due_to_hallucinated_materials": sum(
                1 for h in hm_rows if h["empty_due_to_hallucinated_materials"]
            ),
            "hm_zero_eligible_branches": sum(
                int(h.get("hm_zero_eligible_branches") or 0) for h in hm_rows
            ),
            "hm_mean_eligible_items": round(
                sum(int(h["eligible_count"]) for h in hm_rows) / len(hm_rows), 1
            )
            if hm_rows
            else None,
            "hm_tier_counts": dict(sorted(tier_counts.items())),
        },
        "latency": {
            "p50_ms": p50,
            "p95_ms": p95,
            "mean_tokens_per_second": round(sum(tps_vals) / len(tps_vals), 2)
            if tps_vals
            else 0.0,
            "total_prompt_tokens": sum(int(m.get("prompt_tokens") or 0) for m in call_metrics),
            "total_completion_tokens": sum(int(m.get("completion_tokens") or 0) for m in call_metrics),
        },
        "by_dimension": by_dim,
    }


def run_audit(
    *,
    audit_path: Path = DEFAULT_AUDIT_PATH,
    output_dir: Path,
    backend: BackendMode = "fake",
    model_path: Path | None = None,
    server_bin: Path = DEFAULT_LLAMA_SERVER,
    api_base: str = "https://api.deepseek.com/v1",
    model_name: str = "deepseek-v4-pro",
    response_format: ResponseFormatMode = "json_schema",
    thinking: ThinkingMode = "auto",
    use_external_glossary: bool = False,
    apply_guardrails: bool = False,
    glossary_path: Path = DEFAULT_GLOSSARY_PATH,
    hm_catalog_path: Path = DEFAULT_HM_CATALOG,
    hm_admitted_path: Path = DEFAULT_HM_ADMITTED,
    skip_hm_catalog: bool = False,
    ctx_size: int = 4096,
    gpu_layers: int = 99,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    request_timeout: float = 120.0,
) -> dict[str, Any]:
    """Execute the full OOD audit suite and persist predictions, report, and runtime."""

    audit_data = json.loads(audit_path.read_text(encoding="utf-8"))
    cases: list[dict[str, Any]] = list(audit_data["cases"])
    custom_taxonomies: dict[str, list[str]] = dict(
        audit_data.get("custom_taxonomies") or {}
    )
    glossary_cards = (
        load_cultural_glossary(glossary_path) if use_external_glossary else ()
    )
    hm_products = (
        []
        if skip_hm_catalog
        else load_hm_admitted_catalog(hm_catalog_path, hm_admitted_path)
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "predictions.jsonl"
    report_path = output_dir / "deterministic-report.json"
    runtime_path = output_dir / "runtime.json"

    system_prompt = (
        f"{EXPANDER_V2_SYSTEM_PROMPT}\n\n{_JSON_OBJECT_TEACHER_CONTRACT_BLOCK}"
        if backend == "openai-http" and response_format == "json_object"
        else EXPANDER_V2_SYSTEM_PROMPT
    )
    api_key = (
        os.environ.get("DEEPSEEK_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or os.environ.get("VLLM_API_KEY")
    )
    started_all = time.monotonic()

    def _execute(
        call_fn: CallFn,
        pid: int | None,
        peak_rss: list[float],
        retry_call_fn: CallFn | None = None,
    ) -> dict[str, Any]:
        prediction_rows: list[dict[str, Any]] = []
        scored_rows: list[dict[str, Any]] = []
        call_metrics: list[dict[str, Any]] = []

        for idx, case in enumerate(cases, start=1):
            allowed = resolve_allowed_categories(
                str(case["taxonomy_mode"]), custom_taxonomies
            )
            schema = build_json_schema(allowed, contract_version="v2")
            query = str(case["query"])
            user_taste = (
                str(case["user_taste_summary"])
                if isinstance(case.get("user_taste_summary"), str)
                else None
            )

            if case["dimension"] == "e2e_multiturn_cache":
                evidence = str(case.get("simulated_web_evidence") or "NO_RESULTS")
                with tempfile.TemporaryDirectory() as tmp_db_dir:
                    cache = StyleCache(db_path=Path(tmp_db_dir) / "style_cache.sqlite")
                    pass_raws: list[str] = []
                    case_call_metas: list[dict[str, Any]] = []
                    case_guardrail_reports: list[dict[str, Any]] = []
                    case_raw_anomalies: list[str] = []
                    case_raw_truncated = False
                    case_final_truncated = False

                    def _infer_for_case(
                        user_msg: str,
                        _schema: dict[str, Any] = schema,
                        _pass_raws: list[str] = pass_raws,
                        _case_call_metas: list[dict[str, Any]] = case_call_metas,
                        _case_guardrail_reports: list[dict[str, Any]] = case_guardrail_reports,
                        _case_raw_anomalies: list[str] = case_raw_anomalies,
                        _query: str = query,
                        _allowed: tuple[str, ...] | None = allowed,
                        _user_taste: str | None = user_taste,
                    ) -> str:
                        nonlocal case_raw_truncated, case_final_truncated
                        raw_out, meta = call_fn(user_msg, _schema)
                        call_metrics.append(meta)
                        _case_call_metas.append(meta)
                        finish_r = (
                            str(meta["finish_reason"])
                            if meta.get("finish_reason") is not None
                            else None
                        )
                        anoms = detect_generation_anomalies(
                            raw_out, finish_reason=finish_r
                        )
                        _case_raw_anomalies.extend(anoms)
                        if {"truncated_length", "repetition_loop"} & set(anoms):
                            case_raw_truncated = True
                        effective_raw = raw_out
                        if apply_guardrails:
                            msg_g_state = _infer_message_grounding_state(user_msg)

                            def _retry_pass(
                                _user_msg: str = user_msg,
                                _s: dict[str, Any] = _schema,
                                _ccm: list[dict[str, Any]] = _case_call_metas,
                            ) -> tuple[str, str | None]:
                                active_retry = retry_call_fn or call_fn
                                r_out, r_meta = active_retry(_user_msg, _s)
                                call_metrics.append(r_meta)
                                _ccm.append(r_meta)
                                r_fin = (
                                    str(r_meta["finish_reason"])
                                    if r_meta.get("finish_reason") is not None
                                    else None
                                )
                                return r_out, r_fin

                            effective_raw, gr = apply_serving_guardrails(
                                raw_out,
                                _query,
                                allowed_categories=_allowed,
                                grounding_state=msg_g_state,
                                user_taste_summary=_user_taste,
                                finish_reason=finish_r,
                                retry_fn=_retry_pass,
                            )
                            _case_guardrail_reports.append(gr.as_dict())
                            if (
                                bool(
                                    {"truncated_length", "repetition_loop"}
                                    & set(gr.anomalies)
                                )
                                and not gr.retry_succeeded
                            ):
                                case_final_truncated = True
                        elif {"truncated_length", "repetition_loop"} & set(anoms):
                            case_final_truncated = True
                        _pass_raws.append(effective_raw)
                        return effective_raw

                    def _web_lookup(
                        _req: LookupRequest, _evidence: str = evidence
                    ) -> str | None:
                        return None if _evidence.upper() == "NO_RESULTS" else _evidence

                    orch = ExpanderOrchestrator(
                        infer_fn=_infer_for_case,
                        cache=cache,
                        web_lookup_fn=_web_lookup,
                    )
                    res1 = orch.run(
                        query,
                        allowed_categories=allowed,
                        user_taste_summary=user_taste,
                    )
                    pass1_raw = pass_raws[0] if pass_raws else ""
                    pass1_report = validate_decision_against_query(
                        pass1_raw,
                        query,
                        allowed_categories=allowed,
                        contract_version="v2",
                        grounding_state="none",
                    )
                    pass1_lookup_ok = bool(
                        pass1_report.decision is not None
                        and pass1_report.decision.kind == "lookup"
                        and pass1_report.decision.lookup is not None
                        and _check_lookup_quality(pass1_report.decision.lookup, case)
                    )
                    res2 = None
                    if res1.passes == 2 and case.get("test_cache_hit_repeat"):
                        res2 = orch.run(
                            query,
                            allowed_categories=allowed,
                            user_taste_summary=user_taste,
                        )
                    cache.close()

                final_raw = pass_raws[-1] if pass_raws else ""
                if res2 is not None and len(pass_raws) >= 2:
                    final_raw = pass_raws[1]
                g_state: GroundingState = (
                    ("no_results" if evidence.upper() == "NO_RESULTS" else "evidence")
                    if res1.passes == 2
                    else "none"
                )
                roundtrip_info = {
                    "pass1_kind": pass1_report.decision.kind if pass1_report.decision else "invalid",
                    "pass1_raw": pass1_raw,
                    "pass1_lookup_ok": pass1_lookup_ok,
                    "pass1_passes": res1.passes,
                    "pass1_cache_hit": res1.cache_hit,
                    "pass1_lookup_executed": res1.lookup_executed,
                    "pass1_cache_key": res1.cache_key,
                    "repeat_cache_hit": res2.cache_hit if res2 is not None else False,
                    "repeat_lookup_executed": res2.lookup_executed if res2 is not None else False,
                }
                scored = score_audit_case(
                    case,
                    raw_output=final_raw,
                    allowed=allowed,
                    glossary_matched_ids=[],
                    grounding_state=g_state,
                    hm_products=hm_products,
                    cache_roundtrip_info=roundtrip_info,
                    finish_reason=(
                        str(case_call_metas[-1]["finish_reason"])
                        if case_call_metas
                        and case_call_metas[-1].get("finish_reason") is not None
                        else None
                    ),
                    truncated=case_final_truncated,
                    guardrail_report=(
                        case_guardrail_reports[-1] if case_guardrail_reports else None
                    ),
                )
                scored["pair_type"] = case.get("pair_type")
                scored["pair_role"] = case.get("pair_role")
                prediction_rows.append(
                    {
                        "id": str(case["id"]),
                        "dimension": str(case["dimension"]),
                        "query": query,
                        "raw_output": final_raw,
                        "pass1_raw": pass1_raw,
                        "cache_roundtrip": roundtrip_info,
                        "glossary_matched_ids": [],
                        "call_meta": _aggregate_call_meta(case_call_metas),
                        "per_call_meta": case_call_metas,
                        "raw_truncated": case_raw_truncated,
                        "truncated": case_final_truncated,
                        "raw_anomalies": sorted(set(case_raw_anomalies)),
                        "guardrail_report": (
                            case_guardrail_reports[-1]
                            if case_guardrail_reports
                            else None
                        ),
                        "per_pass_guardrail_reports": case_guardrail_reports or None,
                        "score": scored,
                    }
                )
                scored_rows.append(scored)
            else:
                existing_ctx = (
                    str(case["retrieved_context"])
                    if isinstance(case.get("retrieved_context"), str)
                    else None
                )
                effective_ctx, matched_ids = _resolve_glossary_context(
                    query,
                    existing_ctx,
                    use_external_glossary=use_external_glossary,
                    glossary_cards=glossary_cards,
                    apply_guardrails=apply_guardrails,
                )
                user_msg = format_v2_user_message(
                    query,
                    allowed,
                    retrieved_context=effective_ctx,
                    user_taste_summary=user_taste,
                )
                raw_out, meta = call_fn(user_msg, schema)
                call_metrics.append(meta)
                case_metas: list[dict[str, Any]] = [meta]
                finish_r = (
                    str(meta["finish_reason"])
                    if meta.get("finish_reason") is not None
                    else None
                )
                raw_anoms = detect_generation_anomalies(raw_out, finish_reason=finish_r)
                raw_truncated = bool(
                    {"truncated_length", "repetition_loop"} & set(raw_anoms)
                )
                g_state = (
                    ("no_results" if effective_ctx.upper() == "NO_RESULTS" else "evidence")
                    if effective_ctx
                    else "none"
                )
                final_raw = raw_out
                gr_dict: dict[str, Any] | None = None
                final_truncated = raw_truncated
                final_finish_r = finish_r
                if apply_guardrails:
                    retry_finish_r: str | None = None

                    def _retry_case(
                        _user_msg: str = user_msg,
                        _schema: dict[str, Any] = schema,
                        _case_metas: list[dict[str, Any]] = case_metas,
                    ) -> tuple[str, str | None]:
                        nonlocal retry_finish_r
                        active_retry = retry_call_fn or call_fn
                        r_out, r_meta = active_retry(_user_msg, _schema)
                        call_metrics.append(r_meta)
                        _case_metas.append(r_meta)
                        r_fin = (
                            str(r_meta["finish_reason"])
                            if r_meta.get("finish_reason") is not None
                            else None
                        )
                        retry_finish_r = r_fin
                        return r_out, r_fin

                    final_raw, gr = apply_serving_guardrails(
                        raw_out,
                        query,
                        allowed_categories=allowed,
                        grounding_state=g_state,
                        user_taste_summary=user_taste,
                        finish_reason=finish_r,
                        retry_fn=_retry_case,
                    )
                    gr_dict = gr.as_dict()
                    if gr.retry_succeeded:
                        final_finish_r = retry_finish_r
                    final_truncated = (
                        bool({"truncated_length", "repetition_loop"} & set(gr.anomalies))
                        and not gr.retry_succeeded
                    )
                scored = score_audit_case(
                    case,
                    raw_output=final_raw,
                    allowed=allowed,
                    glossary_matched_ids=matched_ids,
                    grounding_state=g_state,
                    hm_products=hm_products,
                    finish_reason=final_finish_r,
                    truncated=final_truncated,
                    guardrail_report=gr_dict,
                )
                scored["pair_type"] = case.get("pair_type")
                scored["pair_role"] = case.get("pair_role")
                row_payload: dict[str, Any] = {
                    "id": str(case["id"]),
                    "dimension": str(case["dimension"]),
                    "query": query,
                    "raw_output": final_raw,
                    "glossary_matched_ids": matched_ids,
                    "effective_retrieved_context": effective_ctx,
                    "call_meta": (
                        _aggregate_call_meta(case_metas)
                        if len(case_metas) > 1
                        else meta
                    ),
                    "per_call_meta": case_metas if len(case_metas) > 1 else None,
                    "raw_truncated": raw_truncated,
                    "truncated": final_truncated,
                    "raw_anomalies": list(raw_anoms),
                    "guardrail_report": gr_dict,
                    "score": scored,
                }
                if final_raw != raw_out:
                    row_payload["original_raw_output"] = raw_out
                prediction_rows.append(row_payload)
                scored_rows.append(scored)

            if pid is not None:
                peak_rss[0] = max(peak_rss[0], _process_rss_mb(pid))
            if idx % 10 == 0 or idx == len(cases):
                print(f"[audit] {idx}/{len(cases)} last={case['id']}", flush=True)

        predictions_path.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in prediction_rows),
            encoding="utf-8",
        )
        summary = summarize_audit_results(scored_rows, call_metrics)
        gr_reports = [
            g
            for r in prediction_rows
            for g in (
                r.get("per_pass_guardrail_reports")
                if r.get("per_pass_guardrail_reports")
                else ([r["guardrail_report"]] if r.get("guardrail_report") else [])
            )
        ]
        guardrails_summary = (
            {
                "applied": apply_guardrails,
                "repaired_passes": sum(1 for g in gr_reports if g["actions"]),
                "retry_attempted_passes": sum(1 for g in gr_reports if g["retry_attempted"]),
                "retry_succeeded_passes": sum(1 for g in gr_reports if g["retry_succeeded"]),
                "fallback_used_passes": sum(1 for g in gr_reports if g["fallback_used"]),
            }
            if apply_guardrails
            else None
        )
        model_label = (
            str(model_path) if backend == "llama-server" and model_path else model_name
        )
        inf_params: dict[str, Any] = {
            "response_format": response_format,
            "thinking": thinking,
            "ctx_size": ctx_size,
            "gpu_layers": gpu_layers,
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
            backend=backend,
            glossary_path=glossary_path if use_external_glossary else None,
            use_external_glossary=use_external_glossary,
            apply_guardrails=apply_guardrails,
            inference_params=inf_params,
        )
        generation_errors = 0
        for r in prediction_rows:
            gr_r = r.get("guardrail_report")
            if isinstance(gr_r, dict):
                if (gr_r.get("fallback_used") and gr_r.get("anomalies")) or r.get("truncated"):
                    generation_errors += 1
            elif (
                r.get("truncated")
                or bool(
                    {"truncated_length", "repetition_loop", "empty_output", "invalid_json", "invalid_envelope"}
                    & set(r.get("raw_anomalies") or [])
                )
                or not r["score"]["schema_valid"]
            ):
                generation_errors += 1
        report_payload = {
            "audit_id": audit_data["audit_id"],
            "backend": backend,
            "model": model_label,
            "use_external_glossary": use_external_glossary,
            "apply_guardrails": apply_guardrails,
            "generation_errors": generation_errors,
            "summary": summary,
            "version_manifest": version_manifest,
            "cases": scored_rows,
        }
        report_path.write_text(
            json.dumps(report_payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        runtime_payload = {
            "audit_id": audit_data["audit_id"],
            "backend": backend,
            "model": model_label,
            "response_format": response_format,
            "thinking": thinking,
            "use_external_glossary": use_external_glossary,
            "apply_guardrails": apply_guardrails,
            "hm_catalog_articles_loaded": len(hm_products),
            "peak_rss_mb": round(peak_rss[0], 1),
            "raw_truncated_count": sum(1 for r in prediction_rows if r.get("raw_truncated")),
            "truncated_count": sum(1 for r in prediction_rows if r.get("truncated")),
            "generation_errors": generation_errors,
            "guardrails_summary": guardrails_summary,
            "version_manifest": version_manifest,
            "elapsed_seconds": round(time.monotonic() - started_all, 3),
            "summary": summary,
        }
        runtime_path.write_text(
            json.dumps(runtime_payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return runtime_payload

    if backend == "fake":
        case_by_query = {str(c["query"]): c for c in cases}

        def _fake_call(user_msg: str, _schema: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            first_line = user_msg.splitlines()[0].removeprefix("Query: ").strip()
            case_obj = case_by_query[first_line]
            allowed = resolve_allowed_categories(
                str(case_obj["taxonomy_mode"]), custom_taxonomies
            )
            return _fake_infer_decision(user_msg, case_obj, allowed), {
                "latency_ms": 1.0,
                "finish_reason": "stop",
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "tokens_per_second": 0.0,
            }

        return _execute(_fake_call, None, [0.0])

    if backend == "openai-http":
        return _execute(
            lambda user_msg, schema: _call_chat_http(
                api_base=api_base,
                model=model_name,
                system_prompt=system_prompt,
                user_message=user_msg,
                schema=schema,
                response_format=response_format,
                thinking=thinking,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout_seconds=request_timeout,
                api_key=api_key,
            ),
            None,
            [0.0],
            retry_call_fn=lambda user_msg, schema: _call_chat_http(
                api_base=api_base,
                model=model_name,
                system_prompt=system_prompt,
                user_message=user_msg,
                schema=schema,
                response_format=response_format,
                thinking=thinking,
                temperature=max(temperature, 0.2),
                max_tokens=max_tokens,
                timeout_seconds=request_timeout,
                api_key=api_key,
                seed=42,
            ),
        )

    assert model_path is not None
    with _llama_server_context(
        server_bin=server_bin,
        model_path=model_path,
        ctx_size=ctx_size,
        gpu_layers=gpu_layers,
        log_path=output_dir / "llama-server.log",
    ) as (local_api_base, server_pid, peak_rss):
        return _execute(
            lambda user_msg, schema: _call_chat_http(
                api_base=local_api_base,
                model="local-gguf",
                system_prompt=system_prompt,
                user_message=user_msg,
                schema=schema,
                response_format="json_schema",
                thinking="auto",
                temperature=temperature,
                max_tokens=max_tokens,
                timeout_seconds=request_timeout,
                api_key=None,
            ),
            server_pid,
            peak_rss,
            retry_call_fn=lambda user_msg, schema: _call_chat_http(
                api_base=local_api_base,
                model="local-gguf",
                system_prompt=system_prompt,
                user_message=user_msg,
                schema=schema,
                response_format="json_schema",
                thinking="auto",
                temperature=max(temperature, 0.2),
                max_tokens=max_tokens,
                timeout_seconds=request_timeout,
                api_key=None,
                seed=42,
            ),
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT_PATH)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--backend", choices=("llama-server", "openai-http", "fake"), default="fake"
    )
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--server-bin", type=Path, default=DEFAULT_LLAMA_SERVER)
    parser.add_argument("--api-base", type=str, default="https://api.deepseek.com/v1")
    parser.add_argument("--model", type=str, default="deepseek-v4-pro")
    parser.add_argument(
        "--response-format",
        choices=("json_schema", "json_object"),
        default="json_schema",
    )
    parser.add_argument(
        "--thinking", choices=("auto", "disabled", "enabled"), default="auto"
    )
    parser.add_argument("--use-external-glossary", action="store_true")
    parser.add_argument("--apply-guardrails", action="store_true")
    parser.add_argument("--skip-hm-catalog", action="store_true")
    parser.add_argument("--ctx-size", type=int, default=4096)
    parser.add_argument("--gpu-layers", type=int, default=99)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--request-timeout", type=float, default=120.0)
    args = parser.parse_args()

    if args.backend == "llama-server" and args.model_path is None:
        parser.error("--model-path is required when --backend llama-server")

    runtime = run_audit(
        audit_path=args.audit,
        output_dir=args.output_dir,
        backend=args.backend,
        model_path=args.model_path,
        server_bin=args.server_bin,
        api_base=args.api_base,
        model_name=args.model,
        response_format=args.response_format,
        thinking=args.thinking,
        use_external_glossary=args.use_external_glossary,
        apply_guardrails=args.apply_guardrails,
        skip_hm_catalog=args.skip_hm_catalog,
        ctx_size=args.ctx_size,
        gpu_layers=args.gpu_layers,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        request_timeout=args.request_timeout,
    )
    print(json.dumps(runtime, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
