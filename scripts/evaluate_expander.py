"""Evaluate any expander prediction JSONL (or --fake) against v1/v2 expander benchmarks."""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any, Literal

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from styleos.expander.cache import StyleCache
from styleos.expander.contract import (
    GroundingState,
    LookupRequest,
    _category_roots,
    _free_form_category_matches,
    _positive_text_contains,
    _text_contains,
    validate_decision_against_query,
)
from styleos.expander.guardrails import (
    detect_generation_anomalies,
    find_branch_category_description_mismatches,
)
from styleos.expander.synthetic_data import (
    TaxonomyMode,
    categories_for_mode,
    simulate_teacher_response,
)

DEFAULT_BENCHMARK = ROOT / "configs/evaluation/studies/open-expander-benchmark-v1.json"


def _fold_ascii(value: str) -> str:
    decomposed = unicodedata.normalize("NFKD", value.casefold())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _entity_tokens(value: str) -> set[str]:
    stripped = re.sub(
        r"^(?:(?:v2|ent|gnd|nr|cult|aest|style):)+", "", value.strip().casefold()
    )
    return set(re.findall(r"[a-z0-9]+", _fold_ascii(stripped)))


def _fake_response(case: dict[str, Any], allowed: tuple[str, ...] | None) -> str:
    if case["expected_kind"] == "lookup":
        tokens = [str(token) for token in case.get("expected_lookup_tokens", [])]
        label = " ".join(tokens) or "external entity"
        key_source = str(case.get("canonical_entity_id") or label)
        lookup = LookupRequest.model_validate(
            {
                "cache_key": StyleCache.normalize_key(key_source),
                "lookup_query": f"{label} clothing style evidence",
                "entity_type": (case.get("expected_entity_types") or ["person"])[0],
            }
        )
        return json.dumps(
            {
                "kind": "lookup",
                "plan": None,
                "lookup": lookup.model_dump(),
                "question": None,
            }
        )
    return simulate_teacher_response(
        case["query"],
        allowed,
        expect_clarify=(case["expected_kind"] == "clarify"),
    )


def _evaluate_subset(
    rows: list[dict[str, Any]],
    predictions: dict[str, dict[str, Any]],
    *,
    fake: bool,
    contract_version: Literal["v1", "v2"] | None = None,
) -> dict[str, Any]:
    if contract_version is None:
        contract_version = (
            "v2"
            if any(
                "retrieved_context" in row
                or "user_taste_summary" in row
                or row.get("expected_kind") == "lookup"
                for row in rows
            )
            else "v1"
        )
    results: list[dict[str, Any]] = []
    for case in rows:
        cid = case["id"]
        mode: TaxonomyMode = case["taxonomy_mode"]
        allowed = categories_for_mode(mode)
        pred = predictions.get(cid, {})
        raw = (
            _fake_response(case, allowed)
            if fake
            else str(pred.get("raw_output") or pred.get("assistant_json") or "")
        )
        latency_ms = 0.1 if fake else pred.get("latency_ms")

        # The fake v1 teacher omits the lookup field; adapt only its v2 envelope.
        if fake and contract_version == "v2":
            payload = json.loads(raw)
            payload.setdefault("lookup", None)
            raw = json.dumps(payload)
        context = str(case.get("retrieved_context") or "").strip()
        state: GroundingState = (
            ("no_results" if context.upper() == "NO_RESULTS" else "evidence")
            if context
            else "none"
        )
        report = validate_decision_against_query(
            raw,
            case["query"],
            allowed_categories=allowed,
            contract_version=contract_version,
            grounding_state=state,
        )
        decision = report.decision
        kind_match = decision is not None and decision.kind == case["expected_kind"]

        lookup_ok: bool | None = None
        if case["expected_kind"] == "lookup":
            lookup_ok = False
            if (
                decision is not None
                and decision.kind == "lookup"
                and decision.lookup is not None
            ):
                lookup = decision.lookup
                lookup_text = lookup.lookup_query.casefold()
                folded_lookup = _fold_ascii(lookup_text)
                expected_types = case.get("expected_entity_types") or []
                canonical_entity = str(case.get("canonical_entity_id") or "").strip()
                key_candidates: list[set[str]] = []
                if canonical_entity:
                    canonical_tokens = _entity_tokens(canonical_entity)
                    if canonical_tokens:
                        key_candidates.append(canonical_tokens)
                for alias in case.get("expected_cache_key_aliases") or []:
                    alias_tokens = _entity_tokens(str(alias))
                    if alias_tokens:
                        key_candidates.append(alias_tokens)
                cache_key_tokens = _entity_tokens(lookup.cache_key)
                cache_key_ok = not key_candidates or any(
                    candidate <= cache_key_tokens for candidate in key_candidates
                )
                lookup_ok = (
                    all(
                        _fold_ascii(str(token)) in folded_lookup
                        for token in case.get("expected_lookup_tokens", [])
                    )
                    and cache_key_ok
                    and bool(
                        re.search(
                            r"\b(?:outfit|outfits|style|fashion|clothing|clothes|wear|look|wardrobe|vestimenta|ropa|estilo|estetica|aesthetic|garment|garments|attire)\b",
                            folded_lookup,
                        )
                    )
                    and (not expected_types or lookup.entity_type in expected_types)
                )

        taxonomy_ok = False
        # Applicability is a benchmark property, independent of prediction validity.
        budget_ok: bool | None = (
            False if case.get("expected_budget_max") is not None else None
        )
        exclusion_ok: bool | None = (
            False
            if (
                case.get("expected_excluded_categories", [])
                or case.get("expected_excluded_attributes", [])
            )
            else None
        )
        material_ok: bool | None = False if case.get("expected_materials", []) else None
        cues = case.get("expected_cues") or []
        cue_hit_rate: float | None = 0.0 if cues else None

        if decision is not None and kind_match:
            taxonomy_ok = not any(
                e.startswith(("invalid_taxonomy_category", "invalid_branch_category"))
                for e in report.errors
            )
            if decision.kind == "plan" and decision.plan is not None:
                hc = decision.plan.hard_constraints
                expected_budget_max = case.get("expected_budget_max")
                if expected_budget_max is not None:
                    budget_ok = (
                        hc.budget is not None
                        and hc.budget.max_amount is not None
                        and abs(hc.budget.max_amount - float(expected_budget_max))
                        < 1e-6
                        and hc.budget.currency.upper() == "EUR"
                    )
                if case.get("expected_excluded_categories", []) or case.get(
                    "expected_excluded_attributes", []
                ):
                    branch_cats = {
                        c for b in decision.plan.searches for c in b.categories
                    }

                    def matches(
                        category: str, expected: str, free_form: bool = allowed is None
                    ) -> bool:
                        return (
                            _free_form_category_matches(category, expected)
                            if free_form
                            else category == expected
                        )

                    expected_cats = [
                        c
                        for c in case.get("expected_excluded_categories", [])
                        if allowed is None or c in allowed
                    ]
                    branch_texts = [
                        text
                        for b in decision.plan.searches
                        for text in (b.description, *b.materials)
                    ]
                    cat_ok = all(
                        any(
                            matches(recorded, expected)
                            for recorded in hc.excluded_categories
                        )
                        and not any(
                            matches(category, expected) for category in branch_cats
                        )
                        and not (
                            allowed is None
                            and _category_roots(expected) & {"hat", "cap", "beanie"}
                            and any(
                                _text_contains(text, term)
                                for text in branch_texts
                                for term in ("hat", "cap", "beanie")
                            )
                        )
                        for expected in expected_cats
                    )
                    attr_ok = all(
                        (
                            any(
                                _text_contains(attr, expected)
                                for attr in hc.excluded_attributes
                            )
                            or (
                                expected.casefold() in {"jeans", "denim"}
                                and (allowed is None or "Jeans" in allowed)
                                and any(
                                    category.strip().casefold() in {"jeans", "denim"}
                                    for category in hc.excluded_categories
                                )
                            )
                        )
                        and not any(
                            _text_contains(text, term)
                            for text in (*branch_texts, *branch_cats)
                            for term in (
                                ("jeans", "denim")
                                if expected.casefold() in {"jeans", "denim"}
                                else (expected,)
                            )
                        )
                        for expected in case.get("expected_excluded_attributes", [])
                    )
                    exclusion_ok = cat_ok and attr_ok
                if case.get("expected_materials", []):
                    texts = [
                        *hc.required_materials,
                        *(m for b in decision.plan.searches for m in b.materials),
                        *(b.description for b in decision.plan.searches),
                    ]
                    material_ok = all(
                        any(_positive_text_contains(text, material) for text in texts)
                        for material in case.get("expected_materials", [])
                    )
                if cues:
                    text_blob = (
                        decision.plan.interpretation
                        + " "
                        + " ".join(b.description for b in decision.plan.searches)
                    ).casefold()
                    cue_hit_rate = sum(c.casefold() in text_blob for c in cues) / len(
                        cues
                    )

        schema_valid = decision is not None
        row_errors = list(report.errors)
        sem_mismatches = (
            find_branch_category_description_mismatches(
                decision, allowed_categories=allowed
            )
            if decision is not None and decision.kind == "plan"
            else ()
        )
        semantic_consistency_ok = bool(decision is not None and not sem_mismatches)
        row_errors.extend(sem_mismatches)
        has_blocking_error = False
        if not fake:
            pred_error = pred.get("error")
            pred_truncated = bool(pred.get("truncated"))
            pred_finish = (
                str(pred["finish_reason"])
                if pred.get("finish_reason") is not None
                else None
            )
            row_anomalies = detect_generation_anomalies(raw, finish_reason=pred_finish)
            blocking_anoms = [
                a for a in row_anomalies if a in {"truncated_length", "repetition_loop"}
            ]
            gr_rep = pred.get("guardrail_report")
            gr_fallback_anom = bool(
                isinstance(gr_rep, dict)
                and gr_rep.get("fallback_used")
                and gr_rep.get("anomalies")
            )
            if pred_error:
                has_blocking_error = True
                row_errors.append(f"pred_error:{pred_error}")
            if pred_truncated:
                has_blocking_error = True
                if "truncated" not in row_errors:
                    row_errors.append("truncated")
            for anom in blocking_anoms:
                has_blocking_error = True
                tag = f"generation_anomaly:{anom}"
                if tag not in row_errors:
                    row_errors.append(tag)
            if gr_fallback_anom:
                has_blocking_error = True
                row_errors.append("guardrail_fallback_after_anomaly")
        valid_overall = (
            report.valid
            and kind_match
            and not has_blocking_error
            and semantic_consistency_ok
        )
        strict_benchmark_pass = (
            schema_valid
            and report.valid
            and kind_match
            and taxonomy_ok
            and budget_ok is not False
            and exclusion_ok is not False
            and material_ok is not False
            and lookup_ok is not False
            and not has_blocking_error
            and semantic_consistency_ok
        )
        results.append(
            {
                "id": cid,
                "slice": case["slice"],
                "taxonomy_mode": mode,
                "schema_valid": schema_valid,
                "semantic_consistency_ok": semantic_consistency_ok,
                "expected_kind": case["expected_kind"],
                "predicted_kind": decision.kind if decision is not None else "invalid",
                "lookup_ok": lookup_ok,
                "strict_benchmark_pass": strict_benchmark_pass,
                "valid_overall": valid_overall,
                "kind_match": kind_match,
                "taxonomy_ok": taxonomy_ok,
                "budget_ok": budget_ok,
                "exclusion_ok": exclusion_ok,
                "material_ok": material_ok,
                "cue_hit_rate": cue_hit_rate,
                "cue_nonzero": cue_hit_rate > 0 if cue_hit_rate is not None else None,
                "errors": row_errors,
                "latency_ms": latency_ms,
            }
        )

    def _agg(items: list[dict[str, Any]]) -> dict[str, Any]:
        lats = sorted(
            float(i["latency_ms"]) for i in items if i["latency_ms"] is not None
        )
        rates: dict[str, Any] = {}
        counts: dict[str, dict[str, float | int]] = {}
        for metric, key in {
            "schema_valid_rate": "schema_valid",
            "semantic_consistency_rate": "semantic_consistency_ok",
            "strict_benchmark_pass_rate": "strict_benchmark_pass",
            "lookup_quality_rate": "lookup_ok",
            "valid_overall_rate": "valid_overall",
            "kind_accuracy": "kind_match",
            "taxonomy_compliance_rate": "taxonomy_ok",
            "budget_preservation_rate": "budget_ok",
            "exclusion_compliance_rate": "exclusion_ok",
            "material_preservation_rate": "material_ok",
            "mean_cue_hit_rate": "cue_hit_rate",
            "cue_nonzero_rate": "cue_nonzero",
        }.items():
            values = [i[key] for i in items if i[key] is not None]
            numerator = sum(values)
            denominator = len(values)
            counts[metric] = {"numerator": numerator, "denominator": denominator}
            rates[metric] = numerator / denominator if denominator else None
        classes = ("plan", "lookup", "clarify")
        confusion = {
            expected: {predicted: 0 for predicted in (*classes, "invalid")}
            for expected in classes
        }
        for item in items:
            confusion[item["expected_kind"]][item["predicted_kind"]] += 1
        per_class: dict[str, dict[str, float | int]] = {}
        for label in classes:
            tp = confusion[label][label]
            support = sum(confusion[label].values())
            predicted_count = sum(confusion[expected][label] for expected in classes)
            precision = tp / predicted_count if predicted_count else 0.0
            recall = tp / support if support else 0.0
            per_class[label] = {
                "precision": precision,
                "recall": recall,
                "f1": 2 * precision * recall / (precision + recall)
                if precision + recall
                else 0.0,
                "support": support,
            }
        supported_f1s = [
            float(metrics["f1"])
            for metrics in per_class.values()
            if metrics["support"] > 0
        ]
        for metric, applicable, failure in (
            ("hallucination_rate", {"lookup", "clarify"}, "plan"),
            ("unnecessary_lookup_rate", {"plan"}, "lookup"),
        ):
            values = [
                i["predicted_kind"] == failure
                for i in items
                if i["expected_kind"] in applicable
            ]
            counts[metric] = {"numerator": sum(values), "denominator": len(values)}
            rates[metric] = sum(values) / len(values) if values else None
        return {
            "n": len(items),
            **rates,
            "routing_confusion_matrix": confusion,
            "routing_per_class": per_class,
            "routing_macro_f1": statistics.mean(supported_f1s)
            if supported_f1s
            else None,
            "metric_counts": counts,
            "p50_latency_ms": round(statistics.median(lats), 3) if lats else None,
            "p95_latency_ms": (
                round(lats[math.ceil(0.95 * len(lats)) - 1], 3) if lats else None
            ),
        }

    by_slice: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in results:
        by_slice[item["slice"]].append(item)

    return {
        "summary": _agg(results),
        "by_slice": {name: _agg(items) for name, items in sorted(by_slice.items())},
        "cases": results,
    }


def evaluate_benchmark(
    *,
    benchmark_path: Path,
    predictions_path: Path | None,
    output_path: Path,
    split: str = "dev",
    fake: bool = False,
) -> dict[str, Any]:
    bench = json.loads(benchmark_path.read_text(encoding="utf-8"))
    all_cases: list[dict[str, Any]] = bench["cases"]
    selected = (
        all_cases
        if split == "all"
        else [row for row in all_cases if row["split"] == split]
    )
    preds: dict[str, dict[str, Any]] = {}
    if not fake:
        if predictions_path is None or not predictions_path.is_file():
            raise FileNotFoundError(
                "predictions JSONL is required unless --fake is set"
            )
        for line in predictions_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            preds[str(row["id"])] = row

    version: Literal["v1", "v2"] = (
        "v2"
        if bench.get("schema_version") == "2"
        or any(
            "retrieved_context" in row
            or "user_taste_summary" in row
            or row.get("expected_kind") == "lookup"
            for row in all_cases
        )
        else "v1"
    )
    metrics = _evaluate_subset(selected, preds, fake=fake, contract_version=version)
    report = {
        "schema_version": "1",
        "benchmark_id": bench["benchmark_id"],
        "split": split,
        "fake": fake,
        **metrics,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--predictions", type=Path, default=None)
    parser.add_argument("--split", choices=("dev", "test", "all"), default="dev")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fake", action="store_true")
    args = parser.parse_args()
    report = evaluate_benchmark(
        benchmark_path=args.benchmark,
        predictions_path=args.predictions,
        output_path=args.output,
        split=args.split,
        fake=args.fake,
    )
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
