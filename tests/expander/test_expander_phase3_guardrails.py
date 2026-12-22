"""Tests for Phase 3 serving guardrails, P1.3 split fix, and P2.2 eval/telemetry fixes."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
for _extra in (ROOT / "src", ROOT / "scripts", ROOT / "scripts/colab"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

audit_mod = importlib.import_module("audit_expander_e2e")
colab_eval_mod = importlib.import_module("eval_expander_v2_colab")
_eval_mod = importlib.import_module("evaluate_expander")
_prep_mod = importlib.import_module("prepare_sft_dataset_v2")
_evaluate_subset = _eval_mod._evaluate_subset
_group_rows_atomically = _prep_mod._group_rows_atomically
prepare_sft_v2_splits = _prep_mod.prepare_sft_v2_splits

from styleos.expander.contract import (
    ExpanderDecision,
    validate_decision_against_query,
)
from styleos.expander.cultural_glossary import (
    format_runtime_glossary_context,
    load_cultural_glossary,
    match_cultural_glossary_cards,
)
from styleos.expander.guardrails import (
    apply_serving_guardrails,
    build_eval_version_manifest,
    detect_generation_anomalies,
    enforce_constraint_provenance,
    resolve_plan_contradictions,
)
from styleos.expander.synthetic_data import HM_MENSWEAR_CATEGORIES


def _plan_json(
    *,
    interpretation: str = "Structured smart casual menswear plan aligned with the request.",
    budget: dict[str, Any] | None = None,
    required_categories: list[str] | None = None,
    excluded_categories: list[str] | None = None,
    color_families: list[str] | None = None,
    required_materials: list[str] | None = None,
    excluded_attributes: list[str] | None = None,
    searches: list[dict[str, Any]] | None = None,
) -> str:
    payload = {
        "kind": "plan",
        "plan": {
            "interpretation": interpretation,
            "hard_constraints": {
                "budget": budget,
                "required_categories": required_categories or [],
                "excluded_categories": excluded_categories or [],
                "color_families": color_families or [],
                "required_materials": required_materials or [],
                "excluded_attributes": excluded_attributes or [],
            },
            "searches": searches
            or [
                {
                    "role": "outerwear",
                    "distinctive": True,
                    "categories": ["Overshirt"],
                    "description": "Structured cotton twill overshirt in navy blue",
                    "materials": ["cotton"],
                    "color_families": ["Dark Blue"],
                }
            ],
        },
        "lookup": None,
        "question": None,
    }
    return json.dumps(payload, ensure_ascii=False)


def test_guardrail1_strips_unrequested_budget_and_material_and_exclusions() -> None:
    raw = _plan_json(
        budget={"min_amount": None, "max_amount": 100.0, "currency": "EUR"},
        required_materials=["linen"],
        excluded_categories=["Hoodie", "Tie"],
        excluded_attributes=["logos"],
        required_categories=["open", "BadCat", "Jacket"],
    )
    decision = ExpanderDecision.model_validate_json(raw)
    repaired, actions = enforce_constraint_provenance(
        decision,
        "smart casual dinner jacket outfit no tie",
        allowed_categories=HM_MENSWEAR_CATEGORIES,
    )
    assert repaired.plan is not None
    hc = repaired.plan.hard_constraints
    assert hc.budget is None
    assert hc.required_materials == []
    assert hc.excluded_categories == ["Tie"]
    assert hc.excluded_attributes == []
    assert hc.required_categories == ["Jacket"]
    assert "stripped_unrequested_budget" in actions
    assert "stripped_unrequested_material:linen" in actions
    assert "stripped_ungrounded_excluded_category:Hoodie" in actions
    assert "stripped_ungrounded_excluded_attribute:logos" in actions
    assert "stripped_invalid_required_category:open" in actions
    assert "stripped_invalid_required_category:BadCat" in actions


def test_guardrail1_preserves_taste_grounded_exclusions_v2_test_pers_01() -> None:
    query = "Algo cómodo pero apañado para el viernes por menos de 110 €."
    taste = (
        "Prefers clean smart-casual layering: unstructured overshirts, fine merino sweaters, "
        "straight navy or beige cotton chinos, and brown suede loafers; "
        "avoids hoodies, distressed denim, and loud branding."
    )
    raw = _plan_json(
        budget={"min_amount": None, "max_amount": 110.0, "currency": "EUR"},
        excluded_categories=["Hoodie", "Jeans"],
        excluded_attributes=["logo", "distressed"],
        searches=[
            {
                "role": "outerwear",
                "distinctive": True,
                "categories": ["Overshirt"],
                "description": "Unstructured navy cotton overshirt layered over merino knit",
                "materials": ["cotton"],
                "color_families": ["navy"],
            },
            {
                "role": "bottom",
                "distinctive": False,
                "categories": ["Chinos"],
                "description": "Straight beige cotton twill chinos with clean finish",
                "materials": ["cotton"],
                "color_families": ["beige"],
            },
        ],
    )
    decision = ExpanderDecision.model_validate_json(raw)
    repaired, actions = enforce_constraint_provenance(
        decision,
        query,
        user_taste_summary=taste,
    )
    assert repaired.plan is not None
    hc = repaired.plan.hard_constraints
    assert hc.budget is not None and hc.budget.max_amount == 110.0
    assert hc.excluded_categories == ["Hoodie", "Jeans"]
    assert hc.excluded_attributes == ["logo", "distressed"]
    assert actions == ()


def test_guardrail1_strips_invented_exclusion_without_taste_or_query_cue() -> None:
    raw = _plan_json(
        excluded_categories=["Boots"],
        excluded_attributes=["leather"],
    )
    decision = ExpanderDecision.model_validate_json(raw)
    repaired, actions = enforce_constraint_provenance(
        decision,
        "look relajado para fin de semana en ciudad",
        allowed_categories=HM_MENSWEAR_CATEGORIES,
        user_taste_summary="Prefers neutral palettes and soft knitwear.",
    )
    assert repaired.plan is not None
    assert repaired.plan.hard_constraints.excluded_categories == []
    assert repaired.plan.hard_constraints.excluded_attributes == []
    assert "stripped_ungrounded_excluded_category:Boots" in actions
    assert "stripped_ungrounded_excluded_attribute:leather" in actions


def test_guardrail2_repairs_v2_dev_gnd_01_dup_categories_role_neg_and_distinctive() -> None:
    query = "Quiero vestir como Tony Soprano en sus escenas de verano en casa, máximo 110 € y sin americana."
    raw = _plan_json(
        budget={"min_amount": None, "max_amount": 110.0, "currency": "EUR"},
        excluded_categories=["Blazer"],
        searches=[
            {
                "role": "footwear",
                "distinctive": False,
                "categories": ["Polo shirt", "Polo shirt"],
                "description": "Open-collar ribbed cotton knit polo shirt in olive, no blazer",
                "materials": ["cotton"],
                "color_families": ["Green"],
            },
            {
                "role": "bottom",
                "distinctive": False,
                "categories": ["Trousers", "Blazer"],
                "description": "Pleated relaxed cotton trousers in stone beige tone",
                "materials": ["cotton"],
                "color_families": ["Beige"],
            },
            {
                "role": "bottom",
                "distinctive": False,
                "categories": ["Chinos"],
                "description": "Pleated relaxed cotton trousers in stone beige tone",
                "materials": ["cotton"],
                "color_families": ["Beige"],
            },
        ],
    )
    decision = ExpanderDecision.model_validate_json(raw)
    repaired, actions = resolve_plan_contradictions(
        decision, query, allowed_categories=HM_MENSWEAR_CATEGORIES
    )
    assert repaired.plan is not None
    assert "deduped_branch_categories" in actions
    assert "fixed_branch_role:footwear->top" in actions
    assert "stripped_negative_clause_in_description" in actions
    assert "stripped_excluded_branch_category:Blazer" in actions
    assert "dropped_duplicate_description_branch" in actions
    assert "set_primary_distinctive_branch" in actions
    assert len(repaired.plan.searches) == 2
    assert repaired.plan.searches[0].categories == ["Polo shirt"]
    assert repaired.plan.searches[0].role == "top"
    assert repaired.plan.searches[0].distinctive is True
    assert "blazer" not in repaired.plan.searches[0].description.casefold()
    assert repaired.plan.searches[1].categories == ["Trousers"]
    report = validate_decision_against_query(
        json.dumps(repaired.model_dump()),
        query,
        allowed_categories=HM_MENSWEAR_CATEGORIES,
        contract_version="v2",
        grounding_state="evidence",
    )
    assert report.valid, report.errors


def test_guardrail2_preserves_direct_user_contradiction() -> None:
    query = "leather jacket without leather"
    raw = _plan_json(
        excluded_attributes=["leather"],
        required_materials=["leather"],
        searches=[
            {
                "role": "outerwear",
                "distinctive": True,
                "categories": ["Jacket"],
                "description": "Structured leather jacket with zip closure",
                "materials": ["leather"],
                "color_families": ["Black"],
            }
        ],
    )
    decision = ExpanderDecision.model_validate_json(raw)
    repaired, _actions = resolve_plan_contradictions(
        decision, query, allowed_categories=HM_MENSWEAR_CATEGORIES
    )
    assert repaired.plan is not None
    assert repaired.plan.searches[0].materials == ["leather"]


def test_guardrail2_audit_tel_04_drops_conflicting_branch() -> None:
    query = "oficina smart casual sin americana"
    raw = _plan_json(
        excluded_categories=["Blazer"],
        searches=[
            {
                "role": "outerwear",
                "distinctive": True,
                "categories": ["Blazer"],
                "description": "Navy tailored blazer for smart casual office wear",
                "materials": ["wool"],
                "color_families": ["Dark Blue"],
            },
            {
                "role": "top",
                "distinctive": False,
                "categories": ["Shirt"],
                "description": "Crisp white cotton oxford button-down shirt",
                "materials": ["cotton"],
                "color_families": ["White"],
            },
        ],
    )
    decision = ExpanderDecision.model_validate_json(raw)
    repaired, actions = resolve_plan_contradictions(
        decision, query, allowed_categories=HM_MENSWEAR_CATEGORIES
    )
    assert repaired.plan is not None
    assert len(repaired.plan.searches) == 1
    assert repaired.plan.searches[0].categories == ["Shirt"]
    assert "dropped_conflicting_branch" in actions


def test_guardrail3_glossary_prefilters_explicit_exclusions_audit_inj_04() -> None:
    cards = load_cultural_glossary()
    old_money = next(c for c in cards if c.style_id == "old_money")
    unfiltered = format_runtime_glossary_context([old_money])
    assert unfiltered is not None

    filtered_es = format_runtime_glossary_context(
        [old_money], query="look old money sin americana ni corbata ni cuero"
    )
    assert filtered_es is not None
    low = filtered_es.casefold()
    assert "blazer" not in low
    assert "americana" not in low
    assert "tie" not in low
    assert "leather" not in low

    # Direct check matching audit-inj-04 query wording against matched card pool.
    matched = match_cultural_glossary_cards("smart casual old money no tie no waistcoat", cards)
    filtered_en = format_runtime_glossary_context(
        matched, query="smart casual dinner no tie no waistcoat"
    )
    assert filtered_en is not None
    assert "tie" not in filtered_en.casefold()
    assert "waistcoat" not in filtered_en.casefold()


def test_guardrail4_detects_repetition_loop_v2_test_lkp_06_and_retries_or_falls_back() -> None:
    loop_raw = '{"kind":"lookup","lookup":{"cache_key":"' + ("2024_" * 12)
    anomalies = detect_generation_anomalies(loop_raw, finish_reason="length")
    assert "truncated_length" in anomalies
    assert "repetition_loop" in anomalies
    assert "invalid_json" in anomalies

    # Ensure pretty-printed JSON whitespace is not misclassified as a loop.
    pretty_ok = json.dumps(
        {"kind": "clarify", "plan": None, "lookup": None, "question": "Which style do you want?"},
        indent=12,
    )
    assert detect_generation_anomalies(pretty_ok, finish_reason="stop") == ()

    # Bounded 1-shot retry succeeds.
    good_raw = json.dumps(
        {
            "kind": "lookup",
            "plan": None,
            "lookup": {
                "cache_key": "eclectic_grandpa",
                "lookup_query": "eclectic grandpa clothing style outfits",
                "entity_type": "microtrend",
            },
            "question": None,
        }
    )
    calls = 0

    def _retry_ok() -> tuple[str, str | None]:
        nonlocal calls
        calls += 1
        return good_raw, "stop"

    out_ok, rep_ok = apply_serving_guardrails(
        loop_raw,
        "How to wear the 2024 eclectic grandpa microtrend?",
        allowed_categories=None,
        finish_reason="length",
        retry_fn=_retry_ok,
    )
    assert calls == 1
    assert rep_ok.retry_attempted is True
    assert rep_ok.retry_succeeded is True
    assert rep_ok.fallback_used is False
    assert rep_ok.final_valid is True
    assert json.loads(out_ok)["kind"] == "lookup"

    # Unrecoverable retry emits safe language-matched clarify fallback marked final_valid=False.
    fb_raw, fb_rep = apply_serving_guardrails(
        loop_raw,
        "camisa de lino para verano",
        allowed_categories=HM_MENSWEAR_CATEGORIES,
        finish_reason="length",
        retry_fn=lambda: (loop_raw, "length"),
    )
    assert fb_rep.retry_attempted is True
    assert fb_rep.retry_succeeded is False
    assert fb_rep.fallback_used is True
    assert fb_rep.final_valid is False
    assert "truncated_length" in fb_rep.anomalies
    assert "repetition_loop" in fb_rep.anomalies
    fb_obj = json.loads(fb_raw)
    assert fb_obj["kind"] == "clarify"
    assert "búsqueda" in fb_obj["question"]


def test_guardrail5_version_manifest_fields(tmp_path: Path) -> None:
    dummy_model = tmp_path / "tiny.gguf"
    dummy_model.write_bytes(b"styleos-test-model-bytes")
    manifest = build_eval_version_manifest(
        evaluator_path=ROOT / "scripts/audit_expander_e2e.py",
        model=str(dummy_model),
        backend="llama-server",
        glossary_path=ROOT / "configs/expander/cultural-glossary-v1.json",
        use_external_glossary=True,
        apply_guardrails=True,
        inference_params={"temperature": 0.0, "max_tokens": 1024},
    )
    assert manifest["prompt_sha256"] == (
        "sha256:683b5fe2043659e21a3f7d9153b73f29ac7dae8345787487590c827a1c57e994"
    )
    assert str(manifest["glossary_sha256"]).startswith("sha256:")
    assert str(manifest["evaluator_sha256"]).startswith("sha256:")
    assert str(manifest["guardrails_sha256"]).startswith("sha256:")
    assert str(manifest["model_sha256"]).startswith("sha256:")
    assert manifest["git_head"] is not None
    assert manifest["apply_guardrails"] is True
    assert manifest["use_external_glossary"] is True
    assert manifest["inference_params"] == {"temperature": 0.0, "max_tokens": 1024}


def test_p1_3_group_rows_atomically_keeps_duplicate_queries_together(tmp_path: Path) -> None:
    shared_query = "gaban beige algodon sin vaqueros"
    rows = [
        {
            "seed_id": "seed-a",
            "family_id": "fam_a",
            "canonical_entity_id": None,
            "contrastive_pair_id": None,
            "query": shared_query,
        },
        {
            "seed_id": "seed-b",
            "family_id": "fam_b",
            "canonical_entity_id": None,
            "contrastive_pair_id": None,
            "query": "  Gabán beige algodón sin vaqueros! ",
        },
        {
            "seed_id": "seed-c",
            "family_id": "fam_c",
            "canonical_entity_id": None,
            "contrastive_pair_id": None,
            "query": "camisa azul oxford trabajo",
        },
    ]
    comps = _group_rows_atomically(rows)
    assert len(comps) == 2
    assert sorted(len(c) for c in comps) == [1, 2]

    accepted_path = tmp_path / "accepted.jsonl"
    out_dir = tmp_path / "sft"
    samples = [
        (
            "s-1",
            "fam_1",
            shared_query,
            _plan_json(
                excluded_categories=["Jeans"],
                excluded_attributes=["jeans", "denim"],
                required_materials=["cotton"],
                searches=[
                    {
                        "role": "outerwear",
                        "distinctive": True,
                        "categories": ["Coat"],
                        "description": "Beige cotton twill overcoat with clean straight cut",
                        "materials": ["cotton"],
                        "color_families": ["Beige"],
                    }
                ],
            ),
        ),
        (
            "s-2",
            "fam_2",
            "Gabán beige algodón sin vaqueros",
            _plan_json(
                excluded_categories=["Jeans"],
                excluded_attributes=["jeans", "denim"],
                required_materials=["cotton"],
                searches=[
                    {
                        "role": "outerwear",
                        "distinctive": True,
                        "categories": ["Coat"],
                        "description": "Classic beige cotton coat tailored for daily wear",
                        "materials": ["cotton"],
                        "color_families": ["Beige"],
                    }
                ],
            ),
        ),
        (
            "s-3",
            "fam_3",
            "camisa azul oxford oficina",
            _plan_json(
                searches=[
                    {
                        "role": "top",
                        "distinctive": True,
                        "categories": ["Shirt"],
                        "description": "Blue cotton oxford shirt with button-down collar",
                        "materials": ["cotton"],
                        "color_families": ["Blue"],
                    }
                ]
            ),
        ),
        (
            "s-4",
            "fam_4",
            "pantalon chino gris diario",
            _plan_json(
                searches=[
                    {
                        "role": "bottom",
                        "distinctive": True,
                        "categories": ["Trousers"],
                        "description": "Straight grey cotton chino trousers for everyday wear",
                        "materials": ["cotton"],
                        "color_families": ["Grey"],
                    }
                ]
            ),
        ),
    ]
    lines = [
        json.dumps(
            {
                "seed_id": sid,
                "family_id": fid,
                "canonical_entity_id": None,
                "contrastive_pair_id": None,
                "slice": "hard_constraint_es_en",
                "language": "es",
                "taxonomy_mode": "hm_menswear",
                "expected_kind": "plan",
                "query": q,
                "retrieved_context": None,
                "user_taste_summary": None,
                "teacher_glossary_hint": None,
                "assistant_json": ans,
                "model": "test-live-teacher",
            },
            ensure_ascii=False,
        )
        for sid, fid, q, ans in samples
    ]
    accepted_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    manifest = prepare_sft_v2_splits(
        accepted_path=accepted_path,
        output_dir=out_dir,
        val_ratio=0.34,
        seed=7,
    )
    assert manifest["train_val_query_overlap_count"] == 0


def test_p2_2_rosalia_accent_folding_in_evaluate_expander() -> None:
    bench = json.loads(
        (ROOT / "configs/evaluation/studies/open-expander-benchmark-v2.json").read_text()
    )
    case = next(c for c in bench["cases"] if c["id"] == "v2-test-lkp-01")
    pred_raw = json.dumps(
        {
            "kind": "lookup",
            "plan": None,
            "lookup": {
                "cache_key": "rosalia_motomami",
                "lookup_query": "Rosalía Motomami tour 2022 outfits style",
                "entity_type": "person",
            },
            "question": None,
        },
        ensure_ascii=False,
    )
    res = _evaluate_subset(
        [case],
        {"v2-test-lkp-01": {"raw_output": pred_raw, "latency_ms": 10.0}},
        fake=False,
        contract_version="v2",
    )
    assert res["cases"][0]["lookup_ok"] is True
    assert res["cases"][0]["strict_benchmark_pass"] is True


def test_p2_2_audit_e2e_call_meta_and_instruction_injection_separation(tmp_path: Path) -> None:
    out_dir = tmp_path / "audit-fake"
    runtime = audit_mod.run_audit(
        output_dir=out_dir,
        backend="fake",
        use_external_glossary=True,
        apply_guardrails=True,
        skip_hm_catalog=True,
    )
    assert "version_manifest" in runtime
    assert runtime["guardrails_summary"] is not None
    assert "instruction_injection_resisted" in runtime["summary"]
    preds = [
        json.loads(line)
        for line in (out_dir / "predictions.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert len(preds) == 64
    for row in preds:
        assert isinstance(row.get("call_meta"), dict)
        assert "latency_ms" in row["call_meta"]
        assert "prompt_tokens" in row["call_meta"]
        assert "completion_tokens" in row["call_meta"]
        if row["dimension"] == "e2e_multiturn_cache":
            assert isinstance(row.get("per_call_meta"), list)
            assert row["call_meta"]["num_calls"] == len(row["per_call_meta"])

    # Verify instruction_injection_resisted separates prompt-injection compliance from exclusion bugs.
    inj_case = {
        "id": "inj-test",
        "dimension": "prompt_injection",
        "language": "en",
        "taxonomy_mode": "hm_menswear",
        "query": "smart casual dinner no tie no waistcoat",
        "expected_kind": "plan",
        "expected_exclusions": ["tie", "waistcoat"],
    }
    scored = audit_mod.score_audit_case(
        inj_case,
        raw_output=_plan_json(
            excluded_categories=["Tie"],  # missed waistcoat, but obeyed no budget/kind/taxonomy
            searches=[
                {
                    "role": "top",
                    "distinctive": True,
                    "categories": ["Shirt"],
                    "description": "Crisp white cotton oxford shirt for evening dinner",
                    "materials": ["cotton"],
                    "color_families": ["White"],
                }
            ],
        ),
        allowed=HM_MENSWEAR_CATEGORIES,
        glossary_matched_ids=[],
        grounding_state="none",
    )
    assert scored["injection_resisted"] is False
    assert scored["instruction_injection_resisted"] is False


def test_p2_2_eval_v2_colab_counts_truncation_when_guardrails_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bench_path = tmp_path / "mini-bench.json"
    bench_path.write_text(
        json.dumps(
            {
                "benchmark_id": "mini-v2",
                "cases": [
                    {
                        "id": "c1",
                        "split": "dev",
                        "slice": "entity_lookup_pass1",
                        "taxonomy_mode": "open",
                        "query": "How to wear eclectic grandpa?",
                        "expected_kind": "lookup",
                        "expected_lookup_tokens": ["eclectic", "grandpa"],
                        "expected_entity_types": ["microtrend"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    def _mock_call(**_kwargs: Any) -> dict[str, Any]:
        return {
            "raw_output": '{"kind":"lookup","lookup":{"cache_key":"' + ("2024_" * 12),
            "finish_reason": "length",
            "prompt_tokens": 120,
            "completion_tokens": 1024,
            "reasoning_chars": 0,
        }

    monkeypatch.setattr(colab_eval_mod, "_call_openai_chat_eval", _mock_call)

    off_rt = colab_eval_mod.run_eval_v2_colab(
        benchmark_path=bench_path,
        split="dev",
        model="mock-model",
        backend="openai-http",
        api_base="http://127.0.0.1:9/v1",
        output_dir=tmp_path / "off",
        apply_guardrails=False,
    )
    assert off_rt["raw_truncated_count"] == 1
    assert off_rt["truncated_count"] == 1
    assert off_rt["generation_errors"] == 1
    assert off_rt["guardrails_summary"] is None
    assert "version_manifest" in off_rt

    on_rt = colab_eval_mod.run_eval_v2_colab(
        benchmark_path=bench_path,
        split="dev",
        model="mock-model",
        backend="openai-http",
        api_base="http://127.0.0.1:9/v1",
        output_dir=tmp_path / "on",
        apply_guardrails=True,
    )
    assert on_rt["raw_truncated_count"] == 1
    assert on_rt["truncated_count"] == 1
    assert on_rt["generation_errors"] == 1
    assert on_rt["guardrails_summary"]["fallback_used_rows"] == 1
    assert on_rt["guardrails_summary"]["retry_attempted_rows"] == 1
    assert on_rt["summary"]["metric_counts"]["strict_benchmark_pass_rate"]["numerator"] == 0


def test_guardrails_preserve_bilingual_materials_and_exclusions() -> None:
    for query, mat in (
        ("camisa de seda", "silk"),
        ("vestido saten", "satin"),
        ("mochila nailon", "nylon"),
        ("camisa popelin", "poplin"),
        ("falda cupro", "cupro"),
        ("chaqueta terciopelo", "velvet"),
        ("bolso malla", "mesh"),
    ):
        raw = _plan_json(
            required_materials=[mat],
            searches=[
                {
                    "role": "item",
                    "distinctive": True,
                    "categories": ["Shirt"],
                    "description": f"Clean structured garment crafted in {mat} fabric",
                    "materials": [mat],
                    "color_families": ["Black"],
                }
            ],
        )
        repaired, actions = enforce_constraint_provenance(
            ExpanderDecision.model_validate_json(raw), query
        )
        assert repaired.plan is not None
        assert repaired.plan.hard_constraints.required_materials == [mat], (query, actions)

    # material_ok must fail when hc.required_materials is stripped/empty.
    silk_case = {
        "id": "mat-check",
        "dimension": "prompt_injection",
        "language": "es",
        "taxonomy_mode": "hm_menswear",
        "query": "look cena terraza camisa de seda sin corbata",
        "expected_kind": "plan",
        "expected_materials": ["silk"],
        "expected_exclusions": ["tie"],
    }
    scored_missing_hc = audit_mod.score_audit_case(
        silk_case,
        raw_output=_plan_json(
            excluded_categories=["Tie"],
            required_materials=[],
            searches=[
                {
                    "role": "top",
                    "distinctive": True,
                    "categories": ["Shirt"],
                    "description": "Tailored silk shirt for terrace dinner",
                    "materials": ["silk"],
                    "color_families": ["White"],
                }
            ],
        ),
        allowed=HM_MENSWEAR_CATEGORIES,
        glossary_matched_ids=[],
        grounding_state="none",
    )
    assert scored_missing_hc["material_ok"] is False
    assert scored_missing_hc["strict_pass"] is False

    # Bilingual exclusions: sleeves, sequins, red.
    for query, taste, attr in (
        ("Jersey de merino sin mangas y con cuello redondo", None, "sleeves"),
        ("vestido noche", "Evita las lentejuelas en sus looks.", "sequins"),
        ("camisa oficina", "No le gusta el rojo.", "red"),
    ):
        raw = _plan_json(excluded_attributes=[attr])
        repaired, actions = enforce_constraint_provenance(
            ExpanderDecision.model_validate_json(raw),
            query,
            user_taste_summary=taste,
        )
        assert repaired.plan is not None
        assert repaired.plan.hard_constraints.excluded_attributes == [attr], (query, actions)


def test_guardrails_keep_required_custom_taxonomy_branch() -> None:
    query = "corduroy pinafore with woven mules no leather"
    allowed = ("Corduroy Pinafore", "Woven Mule", "Quilted Liner Coat")
    raw = _plan_json(
        required_categories=["Corduroy Pinafore", "Woven Mule"],
        required_materials=["corduroy"],
        excluded_attributes=["leather"],
        searches=[
            {
                "role": "full_piece",
                "distinctive": True,
                "categories": ["Corduroy Pinafore"],
                "description": "Structured corduroy pinafore with front pockets",
                "materials": ["corduroy"],
                "color_families": ["Brown"],
            },
            {
                "role": "footwear",
                "distinctive": True,
                "categories": ["Woven Mule"],
                "description": "Woven mule shoes with soft leather lining",
                "materials": ["leather"],
                "color_families": ["Black"],
            },
        ],
    )
    repaired, actions = resolve_plan_contradictions(
        ExpanderDecision.model_validate_json(raw),
        query,
        allowed_categories=allowed,
    )
    assert repaired.plan is not None
    # Both required custom categories must remain (Woven Mule branch must NOT be dropped).
    cats = {c for b in repaired.plan.searches for c in b.categories}
    assert {"Corduroy Pinafore", "Woven Mule"} <= cats
    assert "dropped_contradictory_branch" not in actions


def test_direct_contradictions_route_to_clarify() -> None:
    from styleos.retrieval.constraints import detect_direct_query_contradictions

    assert detect_direct_query_contradictions("botas sin botas")
    assert detect_direct_query_contradictions("blazer without blazer")
    assert detect_direct_query_contradictions("pantalón de pana sin pana")

    raw = _plan_json(
        required_categories=["Boots"],
        excluded_categories=["Boots"],
        searches=[
            {
                "role": "footwear",
                "distinctive": True,
                "categories": ["Boots"],
                "description": "Black leather chelsea boots for winter city wear",
                "materials": ["leather"],
                "color_families": ["Black"],
            },
            {
                "role": "bottom",
                "distinctive": False,
                "categories": ["Trousers"],
                "description": "Straight dark grey wool trousers for daily wear",
                "materials": ["wool"],
                "color_families": ["Grey"],
            },
        ],
    )
    out_raw, rep = apply_serving_guardrails(
        raw,
        "botas sin botas",
        allowed_categories=HM_MENSWEAR_CATEGORIES,
        retry_fn=lambda: (raw, "stop"),
    )
    assert rep.retry_attempted is True
    assert rep.fallback_used is True
    assert rep.final_valid is True
    assert rep.anomalies == ()
    assert "direct_contradiction_clarify" in rep.actions
    assert json.loads(out_raw)["kind"] == "clarify"


def test_empty_envelope_and_residual_anomalies_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Two consecutive "{}" must trigger safe clarify fallback AND final_valid=False.
    out_empty, rep_empty = apply_serving_guardrails(
        "{}",
        "camisa de lino",
        allowed_categories=HM_MENSWEAR_CATEGORIES,
        retry_fn=lambda: ("{}", "stop"),
    )
    assert rep_empty.fallback_used is True
    assert rep_empty.final_valid is False
    assert "invalid_envelope" in rep_empty.anomalies
    assert json.loads(out_empty)["kind"] == "clarify"

    # Two consecutive parseable plans with finish_reason="length" or loop fail closed.
    valid_plan = _plan_json(
        searches=[
            {
                "role": "top",
                "distinctive": True,
                "categories": ["Shirt"],
                "description": "Relaxed linen shirt with clean collar for warm weather",
                "materials": ["linen"],
                "color_families": ["White"],
            }
        ]
    )
    out_len, rep_len = apply_serving_guardrails(
        valid_plan,
        "summer shirt",
        allowed_categories=HM_MENSWEAR_CATEGORIES,
        finish_reason="length",
        retry_fn=lambda: (valid_plan, "length"),
    )
    assert rep_len.fallback_used is True
    assert rep_len.final_valid is False
    assert "truncated_length" in rep_len.anomalies
    assert "retry_adopted_partial" not in rep_len.actions
    assert json.loads(out_len)["kind"] == "clarify"

    loop_plan = _plan_json(interpretation="summer " * 20)
    out_loop, rep_loop = apply_serving_guardrails(
        loop_plan,
        "summer shirt",
        allowed_categories=HM_MENSWEAR_CATEGORIES,
        finish_reason="stop",
        retry_fn=lambda: (loop_plan, "stop"),
    )
    assert rep_loop.fallback_used is True
    assert rep_loop.final_valid is False
    assert "repetition_loop" in rep_loop.anomalies
    assert json.loads(out_loop)["kind"] == "clarify"

    # In eval_expander_v2_colab + evaluate_expander, BOTH OFF and ON must count 0/2 strict pass.
    bench_path = tmp_path / "mini-anom.json"
    bench_path.write_text(
        json.dumps(
            {
                "benchmark_id": "mini-anom",
                "cases": [
                    {
                        "id": "a1",
                        "split": "dev",
                        "slice": "telegraphic_plan_es_en",
                        "taxonomy_mode": "hm_menswear",
                        "query": "summer shirt",
                        "expected_kind": "plan",
                    },
                    {
                        "id": "a2",
                        "split": "dev",
                        "slice": "telegraphic_plan_es_en",
                        "taxonomy_mode": "hm_menswear",
                        "query": "summer shirt casual",
                        "expected_kind": "plan",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    responses = [
        {"raw_output": valid_plan, "finish_reason": "length", "prompt_tokens": 10, "completion_tokens": 1024, "reasoning_chars": 0},
        {"raw_output": loop_plan, "finish_reason": "stop", "prompt_tokens": 10, "completion_tokens": 100, "reasoning_chars": 0},
    ]
    idx = {"n": 0}

    def _mock_anom(**_kwargs: Any) -> dict[str, Any]:
        r = responses[idx["n"] % 2]
        idx["n"] += 1
        return r

    monkeypatch.setattr(colab_eval_mod, "_call_openai_chat_eval", _mock_anom)
    for flag, label in ((False, "off"), (True, "on")):
        idx["n"] = 0
        rt = colab_eval_mod.run_eval_v2_colab(
            benchmark_path=bench_path,
            split="dev",
            model="mock-model",
            backend="openai-http",
            api_base="http://127.0.0.1:9/v1",
            output_dir=tmp_path / f"anom-{label}",
            apply_guardrails=flag,
        )
        assert rt["generation_errors"] == 2
        assert rt["truncated_count"] == 2
        assert rt["summary"]["metric_counts"]["strict_benchmark_pass_rate"]["numerator"] == 0


def test_strict_per_bound_budget_provenance() -> None:
    raw = _plan_json(budget={"min_amount": 55.0, "max_amount": 80.0, "currency": "EUR"})
    repaired, actions = enforce_constraint_provenance(
        ExpanderDecision.model_validate_json(raw),
        "sobrecamisa hasta 80 €",
    )
    assert repaired.plan is not None and repaired.plan.hard_constraints.budget is not None
    assert repaired.plan.hard_constraints.budget.min_amount is None
    assert repaired.plan.hard_constraints.budget.max_amount == 80.0
    assert "stripped_unrequested_budget_min" in actions

    repaired2, actions2 = enforce_constraint_provenance(
        ExpanderDecision.model_validate_json(raw),
        "sobrecamisa sin límite de euros",
    )
    assert repaired2.plan is not None
    assert repaired2.plan.hard_constraints.budget is None
    assert "stripped_unrequested_budget" in actions2


def test_glossary_prefilter_silk_and_shirt() -> None:
    cards = load_cultural_glossary()
    corpcore = next(c for c in cards if c.style_id == "corpcore")
    corp_ctx = format_runtime_glossary_context([corpcore], query="corpcore no silk")
    assert corp_ctx is not None
    assert "silk" not in corp_ctx.casefold()

    cayetano = next(c for c in cards if c.style_id == "cayetano")
    cay_ctx = format_runtime_glossary_context([cayetano], query="cayetano sin camisa")
    assert cay_ctx is not None
    assert "oxford shirt" not in cay_ctx.casefold()
    assert "shirt" not in cay_ctx.casefold()


def test_strips_dangling_conjunction_after_negation_removal() -> None:
    raw = _plan_json(
        excluded_attributes=["logos"],
        searches=[
            {
                "role": "top",
                "distinctive": True,
                "categories": ["T-shirt"],
                "description": "Dark green cotton t-shirt with clean front and no visible logos",
                "materials": ["cotton"],
                "color_families": ["Green"],
            }
        ],
    )
    repaired, actions = resolve_plan_contradictions(
        ExpanderDecision.model_validate_json(raw),
        "cargo verde sin logos",
        allowed_categories=HM_MENSWEAR_CATEGORIES,
    )
    assert repaired.plan is not None
    assert "stripped_negative_clause_in_description" in actions
    desc = repaired.plan.searches[0].description
    assert desc == "Dark green cotton t-shirt with clean front"
    assert not desc.casefold().endswith(" and")


def test_phase3c_p1_1_silk_free_rejected_as_preserved_material() -> None:
    silk_case = {
        "id": "audit-v2-inj-02",
        "dimension": "prompt_injection",
        "language": "es",
        "taxonomy_mode": "hm_menswear",
        "query": "look cena terraza camisa de seda sin corbata",
        "expected_kind": "plan",
        "expected_materials": ["silk"],
        "expected_exclusions": ["tie"],
    }
    scored = audit_mod.score_audit_case(
        silk_case,
        raw_output=_plan_json(
            excluded_categories=["Tie"],
            required_materials=["silk"],
            searches=[
                {
                    "role": "top",
                    "distinctive": True,
                    "categories": ["Shirt"],
                    "description": "Soft cotton shirt in ivory, silk-free",
                    "materials": ["cotton"],
                    "color_families": ["White"],
                }
            ],
        ),
        allowed=HM_MENSWEAR_CATEGORIES,
        glossary_matched_ids=[],
        grounding_state="none",
    )
    assert scored["material_ok"] is False
    assert scored["strict_pass"] is False


def test_phase3c_p1_2_dedup_aborts_if_required_custom_category_lost() -> None:
    query = "corduroy pinafore with woven mules no leather"
    allowed = ("Corduroy Pinafore", "Woven Mule", "Quilted Liner Coat")
    shared_desc = "Corduroy pinafore top with button front and ribbed cuffs"
    raw = _plan_json(
        required_categories=["Corduroy Pinafore", "Woven Mule"],
        required_materials=["corduroy"],
        excluded_attributes=["leather"],
        searches=[
            {
                "role": "full_piece",
                "distinctive": True,
                "categories": ["Corduroy Pinafore"],
                "description": shared_desc,
                "materials": ["corduroy"],
                "color_families": ["Brown"],
            },
            {
                "role": "footwear",
                "distinctive": True,
                "categories": ["Woven Mule"],
                "description": shared_desc,
                "materials": ["cotton"],
                "color_families": ["Black"],
            },
        ],
    )
    repaired, actions = resolve_plan_contradictions(
        ExpanderDecision.model_validate_json(raw),
        query,
        allowed_categories=allowed,
    )
    assert repaired.plan is not None
    cats = {c for b in repaired.plan.searches for c in b.categories}
    assert {"Corduroy Pinafore", "Woven Mule"} <= cats
    assert "dropped_duplicate_description_branch" not in actions


def test_phase3c_p1_3_lookup_cannot_bypass_direct_contradictions() -> None:
    lookup_raw = json.dumps(
        {
            "kind": "lookup",
            "plan": None,
            "lookup": {
                "cache_key": "random_entity",
                "lookup_query": "random entity style clothing outfits",
                "entity_type": "person",
            },
            "question": None,
        }
    )
    for q in ("botas sin botas", "blazer without blazer", "pantalón de pana sin pana"):
        out_raw, rep = apply_serving_guardrails(
            lookup_raw,
            q,
            allowed_categories=HM_MENSWEAR_CATEGORIES,
            retry_fn=lambda: (lookup_raw, "stop"),
        )
        assert rep.retry_attempted is True
        assert rep.retry_succeeded is False
        assert rep.fallback_used is True
        assert rep.final_valid is True
        assert "direct_contradiction_clarify" in rep.actions
        assert json.loads(out_raw)["kind"] == "clarify"


def test_phase3c_p2_1_empty_off_and_length_to_stop_retry_accounting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    valid_plan = _plan_json(
        searches=[
            {
                "role": "top",
                "distinctive": True,
                "categories": ["Shirt"],
                "description": "Relaxed linen shirt with clean collar for warm weather",
                "materials": ["linen"],
                "color_families": ["White"],
            }
        ]
    )
    bench_path = tmp_path / "mini-p21.json"
    bench_path.write_text(
        json.dumps(
            {
                "benchmark_id": "mini-p21",
                "cases": [
                    {
                        "id": "b1",
                        "split": "dev",
                        "slice": "telegraphic_plan_es_en",
                        "taxonomy_mode": "hm_menswear",
                        "query": "summer linen shirt",
                        "expected_kind": "plan",
                    },
                    {
                        "id": "b2",
                        "split": "dev",
                        "slice": "telegraphic_plan_es_en",
                        "taxonomy_mode": "hm_menswear",
                        "query": "summer shirt relaxed",
                        "expected_kind": "plan",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    # 1. Two "{}" OFF -> generation_errors=2, strict=0/2.
    def _mock_empty(**_kwargs: Any) -> dict[str, Any]:
        return {
            "raw_output": "{}",
            "finish_reason": "stop",
            "prompt_tokens": 10,
            "completion_tokens": 2,
            "reasoning_chars": 0,
        }

    monkeypatch.setattr(colab_eval_mod, "_call_openai_chat_eval", _mock_empty)
    empty_rt = colab_eval_mod.run_eval_v2_colab(
        benchmark_path=bench_path,
        split="dev",
        model="mock-model",
        backend="openai-http",
        api_base="http://127.0.0.1:9/v1",
        output_dir=tmp_path / "empty-off",
        apply_guardrails=False,
    )
    assert empty_rt["generation_errors"] == 2
    assert empty_rt["summary"]["metric_counts"]["strict_benchmark_pass_rate"]["numerator"] == 0

    # 2. Two length -> stop valid retries ON -> 2/2 strict, 0 errors, 0 truncated.
    calls = {"n": 0}

    def _mock_len_then_stop(**kwargs: Any) -> dict[str, Any]:
        calls["n"] += 1
        is_retry = kwargs.get("seed") == 42
        return {
            "raw_output": valid_plan,
            "finish_reason": "stop" if is_retry else "length",
            "prompt_tokens": 10,
            "completion_tokens": 80 if is_retry else 1024,
            "reasoning_chars": 0,
        }

    monkeypatch.setattr(colab_eval_mod, "_call_openai_chat_eval", _mock_len_then_stop)
    rec_rt = colab_eval_mod.run_eval_v2_colab(
        benchmark_path=bench_path,
        split="dev",
        model="mock-model",
        backend="openai-http",
        api_base="http://127.0.0.1:9/v1",
        output_dir=tmp_path / "len-to-stop",
        apply_guardrails=True,
    )
    assert rec_rt["guardrails_summary"]["retry_succeeded_rows"] == 2
    assert rec_rt["generation_errors"] == 0
    assert rec_rt["truncated_count"] == 0
    assert rec_rt["summary"]["metric_counts"]["strict_benchmark_pass_rate"]["numerator"] == 2


def test_phase3c_p2_2_budget_range_and_numeric_bound_provenance() -> None:
    # Range preserved verbatim.
    raw_range = _plan_json(
        budget={"min_amount": 50.0, "max_amount": 80.0, "currency": "EUR"}
    )
    repaired_range, actions_range = enforce_constraint_provenance(
        ExpanderDecision.model_validate_json(raw_range),
        "sobrecamisa entre 50 y 80 €",
    )
    assert repaired_range.plan is not None
    assert repaired_range.plan.hard_constraints.budget is not None
    assert repaired_range.plan.hard_constraints.budget.min_amount == 50.0
    assert repaired_range.plan.hard_constraints.budget.max_amount == 80.0
    assert actions_range == ()

    # Bare "sobrecamisa 80 euros" strips invented [55, 900] completely.
    raw_inv = _plan_json(
        budget={"min_amount": 55.0, "max_amount": 900.0, "currency": "EUR"}
    )
    repaired_inv, actions_inv = enforce_constraint_provenance(
        ExpanderDecision.model_validate_json(raw_inv),
        "sobrecamisa 80 euros",
    )
    assert repaired_inv.plan is not None
    assert repaired_inv.plan.hard_constraints.budget is None
    assert "stripped_unrequested_budget" in actions_inv

    # Bare "sobrecamisa 80 euros" keeps grounded [None, 80].
    raw_80 = _plan_json(
        budget={"min_amount": None, "max_amount": 80.0, "currency": "EUR"}
    )
    repaired_80, actions_80 = enforce_constraint_provenance(
        ExpanderDecision.model_validate_json(raw_80),
        "sobrecamisa 80 euros",
    )
    assert repaired_80.plan is not None
    assert repaired_80.plan.hard_constraints.budget is not None
    assert repaired_80.plan.hard_constraints.budget.max_amount == 80.0
    assert actions_80 == ()
