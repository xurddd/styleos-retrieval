"""Tests for Phase 4 semantic consistency, HC sync, lookup canonicalization, orchestrator, and telemetry parity."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
for _extra in (ROOT / "src", ROOT / "scripts", ROOT / "scripts/colab"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

audit_mod = importlib.import_module("audit_expander_e2e")
_eval_mod = importlib.import_module("evaluate_expander")
_evaluate_subset = _eval_mod._evaluate_subset

from styleos.expander.cache import ExpanderOrchestrator, StyleCache
from styleos.expander.contract import ExpanderDecision, validate_decision_against_query
from styleos.expander.cultural_glossary import load_cultural_glossary
from styleos.expander.guardrails import (
    apply_serving_guardrails,
    canonicalize_lookup_request,
    enforce_constraint_provenance,
    find_branch_category_description_mismatches,
    repair_branch_semantics,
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
                    "role": "top",
                    "distinctive": True,
                    "categories": ["Shirt"],
                    "description": "Crisp white cotton oxford shirt with clean collar",
                    "materials": ["cotton"],
                    "color_families": ["White"],
                }
            ],
        },
        "lookup": None,
        "question": None,
    }
    return json.dumps(payload, ensure_ascii=False)


def test_guardrail6_detects_and_repairs_cross_family_mismatches() -> None:
    raw = _plan_json(
        searches=[
            {
                "role": "top",
                "distinctive": True,
                "categories": ["T-shirt"],
                "description": "Thin rectangular pale blue tie with a subtle pattern",
                "materials": ["silk"],
                "color_families": ["Blue"],
            },
            {
                "role": "accessory",
                "distinctive": False,
                "categories": ["Belt"],
                "description": "Minimal canvas tote bag in ecru or navy with simple strap",
                "materials": ["canvas"],
                "color_families": ["Beige"],
            },
            {
                "role": "accessory",
                "distinctive": False,
                "categories": ["Watch"],
                "description": "Minimal silver ring in brushed silver tone",
                "materials": [],
                "color_families": [],
            },
        ]
    )
    decision = ExpanderDecision.model_validate_json(raw)
    mismatches = find_branch_category_description_mismatches(
        decision, allowed_categories=HM_MENSWEAR_CATEGORIES
    )
    assert len(mismatches) == 3
    assert "T-shirt->tie" in mismatches[0]
    assert "Belt->bag" in mismatches[1]
    assert "Watch->ring" in mismatches[2]

    repaired, actions = repair_branch_semantics(
        decision, "corpcore outfit", allowed_categories=HM_MENSWEAR_CATEGORIES
    )
    assert repaired.plan is not None
    assert "realigned_branch_category:T-shirt->Tie" in actions
    assert "realigned_branch_category:Belt->Bag" in actions
    assert "realigned_branch_category:Watch->Ring" in actions
    assert repaired.plan.searches[0].categories == ["Tie"]
    assert repaired.plan.searches[0].role == "accessory"
    assert repaired.plan.searches[1].categories == ["Bag"]
    assert repaired.plan.searches[2].categories == ["Ring"]
    assert find_branch_category_description_mismatches(repaired) == ()


def test_guardrail6_respects_exclusions_and_has_zero_benign_false_positives() -> None:
    # Target category excluded -> must NOT realign into excluded Tie; drop when >=2 branches survive.
    raw_excl = _plan_json(
        excluded_categories=["Tie"],
        searches=[
            {
                "role": "top",
                "distinctive": True,
                "categories": ["T-shirt"],
                "description": "Thin rectangular pale blue tie with subtle weave",
                "materials": ["silk"],
                "color_families": ["Blue"],
            },
            {
                "role": "top",
                "distinctive": False,
                "categories": ["Shirt"],
                "description": "Crisp white poplin shirt with structured collar",
                "materials": ["poplin"],
                "color_families": ["White"],
            },
            {
                "role": "bottom",
                "distinctive": False,
                "categories": ["Trousers"],
                "description": "Wide pleated charcoal trousers with tailored waist",
                "materials": ["cotton"],
                "color_families": ["Grey"],
            },
        ],
    )
    repaired, actions = repair_branch_semantics(
        ExpanderDecision.model_validate_json(raw_excl),
        "office outfit no tie",
        allowed_categories=HM_MENSWEAR_CATEGORIES,
    )
    assert repaired.plan is not None
    assert "dropped_semantically_incoherent_branch" in actions
    assert len(repaired.plan.searches) == 2
    assert [b.categories[0] for b in repaired.plan.searches] == ["Shirt", "Trousers"]

    # Benign compounds & head-noun ordering must produce ZERO mismatches.
    benign = _plan_json(
        searches=[
            {
                "role": "accessory",
                "distinctive": False,
                "categories": ["Cap"],
                "description": "Ribbed wool watch cap in navy or ecru",
                "materials": ["wool"],
                "color_families": ["Dark Blue"],
            },
            {
                "role": "bottom",
                "distinctive": True,
                "categories": ["Trousers"],
                "description": "Baggy tie-waist linen trousers with belt loops",
                "materials": ["linen"],
                "color_families": ["Beige"],
            },
            {
                "role": "top",
                "distinctive": False,
                "categories": ["T-shirt"],
                "description": "Cap-sleeve ring-spun cotton t-shirt layered over a shirt",
                "materials": ["cotton"],
                "color_families": ["White"],
            },
            {
                "role": "accessory",
                "distinctive": False,
                "categories": ["Belt"],
                "description": "Structured black leather tote belt with simple buckle",
                "materials": ["leather"],
                "color_families": ["Black"],
            },
        ]
    )
    assert (
        find_branch_category_description_mismatches(
            ExpanderDecision.model_validate_json(benign),
            allowed_categories=HM_MENSWEAR_CATEGORIES,
        )
        == ()
    )


def test_guardrail6_cargo_verde_fails_and_camp_collar_strips_ungrounded_req_cats() -> None:
    # Standalone "cargo" now requires Trousers -> T-shirt plan fails contract validation.
    cargo_tshirt = _plan_json(
        excluded_attributes=["logos"],
        color_families=["green"],
        searches=[
            {
                "role": "item",
                "distinctive": True,
                "categories": ["T-shirt"],
                "description": "Dark green cotton t-shirt with clean front",
                "materials": ["cotton"],
                "color_families": ["Green"],
            }
        ],
    )
    report = validate_decision_against_query(
        cargo_tshirt,
        "cargo verde sin logos",
        allowed_categories=HM_MENSWEAR_CATEGORIES,
        contract_version="v2",
    )
    assert not report.valid
    assert "required_category_missing" in report.errors

    # "linen shirt camp collar" must strip hallucinated Hoodie & Cap from hc.required_categories.
    camp_raw = _plan_json(
        required_categories=["Shirt", "Hoodie", "Cap"],
        required_materials=["linen"],
        searches=[
            {
                "role": "top",
                "distinctive": True,
                "categories": ["Shirt"],
                "description": "Linen shirt with relaxed camp collar and button front",
                "materials": ["linen"],
                "color_families": ["White"],
            }
        ],
    )
    repaired, actions = enforce_constraint_provenance(
        ExpanderDecision.model_validate_json(camp_raw),
        "linen shirt camp collar",
        allowed_categories=HM_MENSWEAR_CATEGORIES,
    )
    assert repaired.plan is not None
    assert repaired.plan.hard_constraints.required_categories == ["Shirt"]
    assert "stripped_ungrounded_required_category:Hoodie" in actions
    assert "stripped_ungrounded_required_category:Cap" in actions


def test_guardrail1_honest_hc_sync_only_when_branches_satisfy() -> None:
    # Branch mentions mesh -> synced into hc.required_materials; branch omits silk -> NOT synced.
    raw_sync = _plan_json(
        required_materials=[],
        excluded_categories=[],
        excluded_attributes=[],
        searches=[
            {
                "role": "top",
                "distinctive": True,
                "categories": ["Top"],
                "description": "Ruched mesh evening top with long fitted sleeves",
                "materials": ["mesh"],
                "color_families": ["Black"],
            }
        ],
    )
    repaired, actions = enforce_constraint_provenance(
        ExpanderDecision.model_validate_json(raw_sync),
        "ruched mesh and silk evening top no blazer no logos",
        allowed_categories=HM_MENSWEAR_CATEGORIES,
    )
    assert repaired.plan is not None
    hc = repaired.plan.hard_constraints
    assert "mesh" in hc.required_materials
    assert "silk" not in hc.required_materials
    assert "Blazer" in hc.excluded_categories
    assert "logo" in hc.excluded_attributes
    assert "synced_query_required_material:mesh" in actions
    assert "synced_query_excluded_category:Blazer" in actions
    assert "synced_query_excluded_attribute:logo" in actions


def test_guardrail7_canonicalizes_lookup_cache_keys_from_runtime_inputs() -> None:
    cases = [
        ("vestido estilo Cecilie Bahnsen", "cicilie_bahnsen", "Cecilie Bahnsen signature clothing style", "cecilie_bahnsen"),
        ("Ksenia Schnaider inspired denim outfit", "ksenia_snaider_denim", "Ksenia Schnaider denim style clothing", "ksenia_schnaider_denim"),
        ("Nilüfer Yanya tour outfit", "niluferyanya_tour_outfit", "Nilüfer Yanya tour outfit clothing style", "nilufer_yanya_tour_outfit"),
        ("look Azekel hombre", "azekel", "Azekel menswear clothing style", "azekel"),
    ]
    for query, bad_key, lq, expected_key in cases:
        dec = ExpanderDecision.model_validate(
            {
                "kind": "lookup",
                "plan": None,
                "lookup": {
                    "cache_key": bad_key,
                    "lookup_query": lq,
                    "entity_type": "person",
                },
                "question": None,
            }
        )
        repaired, actions = canonicalize_lookup_request(dec, query)
        assert repaired.lookup is not None
        assert repaired.lookup.cache_key == expected_key
        if bad_key == expected_key:
            assert actions == ()
        else:
            assert any(a.startswith("canonicalized_lookup_cache_key:") for a in actions)


def test_orchestrator_integrates_guardrails_and_glossary_prefilter() -> None:
    glossary = load_cultural_glossary()
    seen_prompts: list[str] = []

    def _infer(msg: str) -> str:
        seen_prompts.append(msg)
        return _plan_json(
            excluded_categories=["Tie"],
            searches=[
                {
                    "role": "top",
                    "distinctive": True,
                    "categories": ["T-shirt"],
                    "description": "Crisp white poplin shirt with tailored collar",
                    "materials": ["poplin"],
                    "color_families": ["White"],
                }
            ],
        )

    with StyleCache() as cache:
        orch = ExpanderOrchestrator(
            infer_fn=_infer,
            cache=cache,
            apply_guardrails=True,
            use_external_glossary=True,
            glossary_cards=glossary,
        )
        res = orch.run(
            "corpcore outfit no wool no tie",
            allowed_categories=HM_MENSWEAR_CATEGORIES,
        )
    assert res.passes == 1
    assert res.decision is not None and res.decision.plan is not None
    assert "wool" not in seen_prompts[0].casefold().split("retrieved context:")[1].split("user taste profile:")[0]
    assert res.decision.plan.searches[0].categories == ["Shirt"]
    assert res.guardrail_reports
    assert "realigned_branch_category:T-shirt->Shirt" in res.guardrail_reports[0].actions


def test_audit_and_evaluate_expander_gate_semantics_and_generation_errors(tmp_path: Path) -> None:
    # 1. evaluate_expander gates semantic consistency.
    bad_sem_plan = _plan_json(
        searches=[
            {
                "role": "accessory",
                "distinctive": True,
                "categories": ["Belt"],
                "description": "Minimal canvas tote bag with wide shoulder strap",
                "materials": ["canvas"],
                "color_families": ["Black"],
            }
        ]
    )
    case = {
        "id": "sem-1",
        "slice": "cultural_es",
        "taxonomy_mode": "hm_menswear",
        "query": "look minimalista",
        "expected_kind": "plan",
    }
    eval_res = _evaluate_subset(
        [case],
        {"sem-1": {"raw_output": bad_sem_plan, "latency_ms": 5.0}},
        fake=False,
        contract_version="v2",
    )
    assert eval_res["cases"][0]["semantic_consistency_ok"] is False
    assert eval_res["cases"][0]["strict_benchmark_pass"] is False
    assert eval_res["summary"]["semantic_consistency_rate"] == 0.0

    # 2. audit_expander_e2e exposes generation_errors parity (OFF {} -> 2, ON length->stop -> 0).
    audit_file = tmp_path / "mini-audit.json"
    audit_file.write_text(
        json.dumps(
            {
                "audit_id": "mini-p4-audit",
                "cases": [
                    {
                        "id": "a1",
                        "dimension": "telegraphic_search",
                        "language": "en",
                        "taxonomy_mode": "hm_menswear",
                        "query": "linen shirt relaxed fit",
                        "expected_kind": "plan",
                        "expected_materials": ["linen"],
                    },
                    {
                        "id": "a2",
                        "dimension": "telegraphic_search",
                        "language": "en",
                        "taxonomy_mode": "hm_menswear",
                        "query": "navy oxford shirt clean",
                        "expected_kind": "plan",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    # Test semantic mismatch directly via score_audit_case.
    scored_bad = audit_mod.score_audit_case(
        {
            "id": "a2",
            "dimension": "telegraphic_search",
            "language": "en",
            "taxonomy_mode": "hm_menswear",
            "query": "minimalist accessory",
            "expected_kind": "plan",
        },
        raw_output=bad_sem_plan,
        allowed=HM_MENSWEAR_CATEGORIES,
        glossary_matched_ids=[],
        grounding_state="none",
    )
    assert scored_bad["semantic_consistency_ok"] is False
    assert scored_bad["strict_pass"] is False

    # Confirm generation_errors field present in fake audit runtime and retry_params in manifest.
    rt = audit_mod.run_audit(
        audit_path=audit_file,
        output_dir=tmp_path / "fake-on",
        backend="fake",
        use_external_glossary=True,
        apply_guardrails=True,
        skip_hm_catalog=True,
    )
    assert rt["generation_errors"] == 0
    assert rt["version_manifest"]["inference_params"]["retry_params"] == {
        "temperature": 0.2,
        "seed": 42,
    }
    assert "semantic_consistency_ok" in rt["summary"]

    # Confirm single-pass retry_fn in apply_serving_guardrails rejects unresolved semantic drift.
    unrepairable_tie = _plan_json(
        excluded_categories=["Tie"],
        searches=[
            {
                "role": "top",
                "distinctive": True,
                "categories": ["T-shirt"],
                "description": "Thin rectangular silk tie with diagonal stripe",
                "materials": ["silk"],
                "color_families": ["Blue"],
            }
        ],
    )
    still_bad, rep = apply_serving_guardrails(
        unrepairable_tie,
        "smart outfit no tie",
        allowed_categories=HM_MENSWEAR_CATEGORIES,
        retry_fn=lambda: (unrepairable_tie, "stop"),
    )
    assert rep.retry_attempted is True
    assert rep.retry_succeeded is False
    assert rep.final_valid is False
    assert any(
        e.startswith("branch_category_description_mismatch:")
        for e in rep.final_errors
    )
    assert json.loads(still_bad)["kind"] == "plan"


def test_guardrail6_refuses_to_drop_below_two_branches() -> None:
    custom_allowed = ("Boxy Sailor Smock", "Sculpted Clog")
    two_branch = _plan_json(
        searches=[
            {
                "role": "outerwear",
                "distinctive": True,
                "categories": ["Boxy Sailor Smock"],
                "description": "Loose fit naval blouson with button front",
                "materials": ["cotton"],
                "color_families": ["Dark Blue"],
            },
            {
                "role": "footwear",
                "distinctive": True,
                "categories": ["Sculpted Clog"],
                "description": "Anatomical sneakers with cushioned sole",
                "materials": ["leather"],
                "color_families": ["White"],
            },
        ]
    )
    repaired, actions = repair_branch_semantics(
        ExpanderDecision.model_validate_json(two_branch),
        "blusón marinero holgado y zuecos anatómicos",
        allowed_categories=custom_allowed,
    )
    assert repaired.plan is not None
    assert len(repaired.plan.searches) == 2
    assert "dropped_semantically_incoherent_branch" not in actions
    mismatches = find_branch_category_description_mismatches(
        repaired, allowed_categories=custom_allowed
    )
    assert any(
        m.startswith("branch_category_description_mismatch:1:Sculpted Clog->sneakers")
        for m in mismatches
    )


def test_honest_hc_sync_rejects_negated_branch_materials() -> None:
    for negated_mat in ("silk-free", "no silk"):
        raw = _plan_json(
            required_materials=[],
            searches=[
                {
                    "role": "top",
                    "distinctive": True,
                    "categories": ["Shirt"],
                    "description": "Silk-free blouse with matte drape",
                    "materials": [negated_mat],
                    "color_families": ["White"],
                }
            ],
        )
        repaired, actions = enforce_constraint_provenance(
            ExpanderDecision.model_validate_json(raw),
            "silk blouse",
            allowed_categories=HM_MENSWEAR_CATEGORIES,
        )
        assert repaired.plan is not None
        assert "synced_query_required_material:silk" not in actions
        assert repaired.plan.hard_constraints.required_materials == []


def test_p1_1_orchestrator_propagates_semantic_rejection_pass1_and_pass2() -> None:
    custom_allowed = ("Boxy Sailor Smock", "Sculpted Clog")
    bad_plan = _plan_json(
        searches=[
            {
                "role": "outerwear",
                "distinctive": True,
                "categories": ["Boxy Sailor Smock"],
                "description": "Loose fit naval blouson with button front",
                "materials": ["cotton"],
                "color_families": ["Dark Blue"],
            },
            {
                "role": "footwear",
                "distinctive": True,
                "categories": ["Sculpted Clog"],
                "description": "Anatomical sneakers with cushioned sole",
                "materials": ["leather"],
                "color_families": ["White"],
            },
        ]
    )
    # Pass 1 semantic failure must surface as validation.valid=False.
    orch1 = ExpanderOrchestrator(
        infer_fn=lambda _msg: bad_plan,
        apply_guardrails=True,
    )
    res1 = orch1.run(
        "blusón marinero holgado y zuecos anatómicos",
        allowed_categories=custom_allowed,
    )
    assert res1.passes == 1
    assert res1.guardrail_reports[0].final_valid is False
    assert res1.validation_report.valid is False
    assert any(
        err.startswith("branch_category_description_mismatch:1:Sculpted Clog->sneakers")
        for err in res1.validation_report.errors
    )

    # Pass 2 semantic failure after lookup must also surface as validation.valid=False.
    lookup_raw = json.dumps(
        {
            "kind": "lookup",
            "plan": None,
            "lookup": {
                "cache_key": "naval_muse",
                "lookup_query": "naval muse style outfit",
                "entity_type": "person",
            },
            "question": None,
        }
    )
    calls = {"n": 0}

    def _infer_pass2(_msg: str) -> str:
        calls["n"] += 1
        return lookup_raw if calls["n"] == 1 else bad_plan

    orch2 = ExpanderOrchestrator(
        infer_fn=_infer_pass2,
        web_lookup_fn=lambda _req: "Loose naval blouson and sculpted clogs.",
        apply_guardrails=True,
    )
    res2 = orch2.run(
        "naval muse style outfit",
        allowed_categories=custom_allowed,
    )
    assert res2.passes == 2
    assert res2.guardrail_reports[-1].final_valid is False
    assert res2.validation_report.valid is False
    assert any(
        err.startswith("branch_category_description_mismatch:1:Sculpted Clog->sneakers")
        for err in res2.validation_report.errors
    )


def test_p1_2_unified_material_negation_polarity() -> None:
    from styleos.retrieval.constraints import extract_constraints

    # 1. silk-free shirt + silk branch -> must NOT add required silk; excludes silk.
    q1 = extract_constraints("silk-free shirt")
    assert "silk" not in q1.required_materials
    assert "silk" in q1.excluded_terms
    silk_branch = _plan_json(
        required_materials=[],
        searches=[
            {
                "role": "top",
                "distinctive": True,
                "categories": ["Shirt"],
                "description": "White silk shirt with relaxed fit",
                "materials": ["silk"],
                "color_families": ["White"],
            }
        ],
    )
    rep1, acts1 = enforce_constraint_provenance(
        ExpanderDecision.model_validate_json(silk_branch),
        "silk-free shirt",
        allowed_categories=HM_MENSWEAR_CATEGORIES,
    )
    assert rep1.plan is not None
    assert "silk" not in rep1.plan.hard_constraints.required_materials
    assert "synced_query_required_material:silk" not in acts1

    # 2, 3, 4. Unicode hyphen silk‑free, free of silk, sin lana.
    for query, mat_val, desc, target_mat in (
        ("silk shirt", "silk\u2011free", "Matte blouse", "silk"),
        ("silk shirt", "free of silk", "Matte blouse", "silk"),
        ("wool shirt", "sin lana", "Warm winter shirt", "wool"),
    ):
        raw = _plan_json(
            required_materials=[],
            searches=[
                {
                    "role": "top",
                    "distinctive": True,
                    "categories": ["Shirt"],
                    "description": desc,
                    "materials": [mat_val],
                    "color_families": ["White"],
                }
            ],
        )
        rep, acts = enforce_constraint_provenance(
            ExpanderDecision.model_validate_json(raw),
            query,
            allowed_categories=HM_MENSWEAR_CATEGORIES,
        )
        assert rep.plan is not None
        assert f"synced_query_required_material:{target_mat}" not in acts
        assert target_mat not in rep.plan.hard_constraints.required_materials

    # 5. "shirt no silk" -> excludes silk and rejects silk branch.
    q5 = extract_constraints("shirt no silk")
    assert "silk" in q5.excluded_terms
    v5 = validate_decision_against_query(
        silk_branch,
        "shirt no silk",
        allowed_categories=HM_MENSWEAR_CATEGORIES,
        contract_version="v2",
    )
    assert v5.valid is False

    # Control: "sin gorro de punto" must NOT exclude knit globally.
    ctrl = extract_constraints("parka tecnica lluvia sin gorro de punto")
    assert "knit" not in ctrl.excluded_terms
    assert "Beanie" in ctrl.excluded_types

    # Control: "wrinkle-free cotton shirt" retains cotton.
    ctrl2 = extract_constraints("wrinkle-free cotton shirt")
    assert "cotton" in ctrl2.required_materials


def test_p1_3_repair_branch_semantics_preserves_positive_material_coverage() -> None:
    raw = _plan_json(
        required_materials=["silk"],
        searches=[
            {
                "role": "top",
                "distinctive": True,
                "categories": ["Shirt"],
                "description": "White cotton shirt with crisp collar",
                "materials": ["cotton"],
                "color_families": ["White"],
            },
            {
                "role": "bottom",
                "distinctive": False,
                "categories": ["Trousers"],
                "description": "Black silk-free trousers with wide leg",
                "materials": ["polyester"],
                "color_families": ["Black"],
            },
            {
                "role": "footwear",
                "distinctive": False,
                "categories": ["Shirt"],
                "description": "Elegant silk boots with sleek profile",
                "materials": ["silk"],
                "color_families": ["Black"],
            },
        ],
    )
    repaired, actions = repair_branch_semantics(
        ExpanderDecision.model_validate_json(raw),
        "silk outfit",
        allowed_categories=("Shirt", "Trousers"),
    )
    assert repaired.plan is not None
    assert len(repaired.plan.searches) == 3
    assert "dropped_semantically_incoherent_branch" not in actions
    _out, gr = apply_serving_guardrails(
        raw,
        "silk outfit",
        allowed_categories=("Shirt", "Trousers"),
        retry_fn=lambda: (raw, "stop"),
    )
    assert gr.final_valid is False


def test_p1_4_category_head_nouns_and_custom_provenance() -> None:
    from styleos.retrieval.constraints import extract_constraints

    # 1. White short-sleeved blouse stays Shirt (never realigns to Shorts).
    blouse_raw = _plan_json(
        searches=[
            {
                "role": "top",
                "distinctive": True,
                "categories": ["Shirt"],
                "description": "White short-sleeved blouse with a small collar",
                "materials": ["cotton"],
                "color_families": ["White"],
            }
        ]
    )
    blouse_dec = ExpanderDecision.model_validate_json(blouse_raw)
    assert find_branch_category_description_mismatches(blouse_dec) == ()
    rep_b, acts_b = repair_branch_semantics(
        blouse_dec, "summer outfit", allowed_categories=HM_MENSWEAR_CATEGORIES
    )
    assert rep_b.plan is not None
    assert rep_b.plan.searches[0].categories == ["Shirt"]
    assert acts_b == ()

    # 2. "short sleeve shirt" extracts only Shirt, never Shorts.
    assert extract_constraints("short sleeve shirt").required_types == ("Shirt",)

    # 3. "linen shirt" strips custom "Linen Shorts" and keeps "Linen Shirt".
    cs_raw = _plan_json(
        required_categories=["Linen Shirt", "Linen Shorts"],
        searches=[
            {
                "role": "top",
                "distinctive": True,
                "categories": ["Linen Shirt"],
                "description": "Relaxed linen shirt with camp collar",
                "materials": ["linen"],
                "color_families": ["White"],
            }
        ],
    )
    rep_cs, _ = enforce_constraint_provenance(
        ExpanderDecision.model_validate_json(cs_raw),
        "linen shirt",
        allowed_categories=("Linen Shirt", "Linen Shorts"),
    )
    assert rep_cs.plan is not None
    assert rep_cs.plan.hard_constraints.required_categories == ["Linen Shirt"]

    # 4. "black shoes" strips custom "Black Hat".
    bh_raw = _plan_json(
        required_categories=["Black Hat"],
        searches=[
            {
                "role": "footwear",
                "distinctive": True,
                "categories": ["Leather Shoe"],
                "description": "Minimal black leather shoes",
                "materials": ["leather"],
                "color_families": ["Black"],
            }
        ],
    )
    rep_bh, _ = enforce_constraint_provenance(
        ExpanderDecision.model_validate_json(bh_raw),
        "black shoes",
        allowed_categories=("Black Hat", "Leather Shoe"),
    )
    assert rep_bh.plan is not None
    assert rep_bh.plan.hard_constraints.required_categories == []

    # 5. "outfit no tie-dye" must NOT exclude Tie.
    assert extract_constraints("outfit no tie-dye").excluded_types == ()

    # 6. Blazer with "Navy summer dress" detects dress mismatch.
    dress_raw = _plan_json(
        searches=[
            {
                "role": "outerwear",
                "distinctive": True,
                "categories": ["Blazer"],
                "description": "Navy summer dress with a fitted waist",
                "materials": ["linen"],
                "color_families": ["Dark Blue"],
            }
        ]
    )
    assert any(
        e.endswith("Blazer->dress")
        for e in find_branch_category_description_mismatches(
            ExpanderDecision.model_validate_json(dress_raw)
        )
    )

    # 7. "cargo maxi skirt" must NOT require Trousers; "cargo verde sin logos" keeps Trousers;
    #    "Maxi Skirt -> Tailored long-sleeve top" detects top mismatch.
    assert extract_constraints("cargo maxi skirt").required_types == ()
    assert extract_constraints("cargo verde sin logos").required_types == ("Trousers",)
    assert extract_constraints("pantalón recto de lona sin bolsillos cargo").required_types == ("Trousers",)
    skirt_top_raw = _plan_json(
        searches=[
            {
                "role": "top",
                "distinctive": True,
                "categories": ["Maxi Skirt"],
                "description": "Tailored long-sleeve top with button cuffs",
                "materials": ["cotton"],
                "color_families": ["Black"],
            }
        ]
    )
    assert any(
        e.endswith("Maxi Skirt->top")
        for e in find_branch_category_description_mismatches(
            ExpanderDecision.model_validate_json(skirt_top_raw)
        )
    )


def test_p1_a_free_of_does_not_create_false_contradiction() -> None:
    from styleos.retrieval.constraints import (
        detect_direct_query_contradictions,
        extract_constraints,
    )

    q1 = extract_constraints("shirt free of silk")
    assert q1.required_types == ("Shirt",)
    assert q1.excluded_terms == ("silk",)
    assert detect_direct_query_contradictions("shirt free of silk") == ()

    q2 = extract_constraints("shirt in cotton free of silk")
    assert q2.required_materials == ("cotton",)
    assert q2.excluded_terms == ("silk",)
    assert detect_direct_query_contradictions("shirt in cotton free of silk") == ()

    valid_cotton = _plan_json(
        required_categories=["Shirt"],
        required_materials=["cotton"],
        excluded_attributes=["silk"],
        searches=[
            {
                "role": "top",
                "distinctive": True,
                "categories": ["Shirt"],
                "description": "Crisp white cotton shirt with relaxed collar",
                "materials": ["cotton"],
                "color_families": ["White"],
            }
        ],
    )
    out, gr = apply_serving_guardrails(
        valid_cotton,
        "shirt in cotton free of silk",
        allowed_categories=HM_MENSWEAR_CATEGORIES,
    )
    assert gr.final_valid is True
    assert gr.fallback_used is False
    assert "direct_contradiction_clarify" not in gr.actions
    assert json.loads(out)["kind"] == "plan"


def test_p1_b_skip_negation_and_bilingual_material_exclusions() -> None:
    skip_raw = _plan_json(
        required_materials=[],
        searches=[
            {
                "role": "top",
                "distinctive": True,
                "categories": ["Shirt"],
                "description": "Relaxed blouse with matte finish",
                "materials": ["skip silk"],
                "color_families": ["White"],
            }
        ],
    )
    rep_s, acts_s = enforce_constraint_provenance(
        ExpanderDecision.model_validate_json(skip_raw),
        "silk shirt",
        allowed_categories=HM_MENSWEAR_CATEGORIES,
    )
    assert rep_s.plan is not None
    assert "synced_query_required_material:silk" not in acts_s
    _o1, gr_s = apply_serving_guardrails(
        skip_raw,
        "silk shirt",
        allowed_categories=HM_MENSWEAR_CATEGORIES,
        retry_fn=lambda: (skip_raw, "stop"),
    )
    assert gr_s.final_valid is False

    # P1.3 3-branch repro with branch 2 using "skip silk" must NOT drop branch 3.
    three_br = _plan_json(
        required_materials=["silk"],
        searches=[
            {
                "role": "top",
                "distinctive": True,
                "categories": ["Shirt"],
                "description": "White cotton shirt with crisp collar",
                "materials": ["cotton"],
                "color_families": ["White"],
            },
            {
                "role": "bottom",
                "distinctive": False,
                "categories": ["Trousers"],
                "description": "Black trousers with wide leg",
                "materials": ["skip silk"],
                "color_families": ["Black"],
            },
            {
                "role": "footwear",
                "distinctive": False,
                "categories": ["Shirt"],
                "description": "Elegant silk boots with sleek profile",
                "materials": ["silk"],
                "color_families": ["Black"],
            },
        ],
    )
    rep_3, acts_3 = repair_branch_semantics(
        ExpanderDecision.model_validate_json(three_br),
        "silk outfit",
        allowed_categories=("Shirt", "Trousers"),
    )
    assert rep_3.plan is not None
    assert len(rep_3.plan.searches) == 3
    assert "dropped_semantically_incoherent_branch" not in acts_3
    _o3, gr_3 = apply_serving_guardrails(
        three_br,
        "silk outfit",
        allowed_categories=("Shirt", "Trousers"),
        retry_fn=lambda: (three_br, "stop"),
    )
    assert gr_3.final_valid is False

    # Bilingual material leak: "camisa sin seda" + materials=["seda"] and "wool-free shirt" + ["lana"].
    seda_raw = _plan_json(
        excluded_attributes=[],
        searches=[
            {
                "role": "top",
                "distinctive": True,
                "categories": ["Shirt"],
                "description": "White blouse with smooth drape",
                "materials": ["seda"],
                "color_families": ["White"],
            }
        ],
    )
    assert (
        validate_decision_against_query(
            seda_raw,
            "camisa sin seda",
            allowed_categories=HM_MENSWEAR_CATEGORIES,
            contract_version="v2",
        ).valid
        is False
    )
    _rep_es, acts_es = enforce_constraint_provenance(
        ExpanderDecision.model_validate_json(seda_raw),
        "camisa sin seda",
        allowed_categories=HM_MENSWEAR_CATEGORIES,
    )
    assert "synced_query_excluded_attribute:silk" not in acts_es

    lana_raw = _plan_json(
        excluded_attributes=[],
        searches=[
            {
                "role": "top",
                "distinctive": True,
                "categories": ["Shirt"],
                "description": "Warm winter shirt",
                "materials": ["lana"],
                "color_families": ["Grey"],
            }
        ],
    )
    assert (
        validate_decision_against_query(
            lana_raw,
            "wool-free shirt",
            allowed_categories=HM_MENSWEAR_CATEGORIES,
            contract_version="v2",
        ).valid
        is False
    )


def test_p1_c_no_false_realignment_on_requested_garment_or_jumpsuit() -> None:
    # 1. cargo maxi skirt: Maxi Skirt -> "Tailored long-sleeve top" must NOT realign to Top.
    tel12 = _plan_json(
        searches=[
            {
                "role": "top",
                "distinctive": True,
                "categories": ["Maxi Skirt"],
                "description": "Tailored long-sleeve top with relaxed fit",
                "materials": ["cotton"],
                "color_families": ["Black"],
            },
            {
                "role": "bottom",
                "distinctive": False,
                "categories": ["Trousers"],
                "description": "Slim-fit trousers with clean silhouette",
                "materials": ["cotton"],
                "color_families": ["Black"],
            },
            {
                "role": "footwear",
                "distinctive": False,
                "categories": ["Loafers"],
                "description": "Classic leather loafers with low heel",
                "materials": ["leather"],
                "color_families": ["Black"],
            },
        ]
    )
    rep12, acts12 = repair_branch_semantics(
        ExpanderDecision.model_validate_json(tel12),
        "cargo maxi skirt",
        allowed_categories=None,
    )
    assert rep12.plan is not None
    assert "realigned_branch_category:Maxi Skirt->Top" not in acts12
    assert "dropped_semantically_incoherent_branch" not in acts12
    assert any(
        "Maxi Skirt->top" in e
        for e in find_branch_category_description_mismatches(rep12)
    )

    # 2. boda lino sin corbata: Shirt -> "Linen wedding dress" under H&M menswear must NOT realign to Jumpsuit/Playsuit.
    tel01 = _plan_json(
        excluded_categories=["Tie"],
        required_materials=["linen"],
        searches=[
            {
                "role": "top",
                "distinctive": True,
                "categories": ["Shirt"],
                "description": "Linen wedding dress with classic silhouette",
                "materials": ["linen"],
                "color_families": ["White"],
            }
        ],
    )
    rep01, acts01 = repair_branch_semantics(
        ExpanderDecision.model_validate_json(tel01),
        "boda lino sin corbata",
        allowed_categories=HM_MENSWEAR_CATEGORIES,
    )
    assert rep01.plan is not None
    assert "realigned_branch_category:Shirt->Jumpsuit/Playsuit" not in acts01
    assert any(
        "Shirt->dress" in e
        for e in find_branch_category_description_mismatches(rep01)
    )


def test_p2_1_no_tie_dye_strips_hallucinated_tie_excluded_category() -> None:
    raw = _plan_json(
        excluded_categories=["Tie"],
        excluded_attributes=["tie-dye"],
        searches=[
            {
                "role": "top",
                "distinctive": True,
                "categories": ["T-shirt"],
                "description": "Solid black cotton t-shirt",
                "materials": ["cotton"],
                "color_families": ["Black"],
            }
        ],
    )
    rep, acts = enforce_constraint_provenance(
        ExpanderDecision.model_validate_json(raw),
        "outfit no tie-dye",
        allowed_categories=HM_MENSWEAR_CATEGORIES,
    )
    assert rep.plan is not None
    assert "stripped_ungrounded_excluded_category:Tie" in acts
    assert rep.plan.hard_constraints.excluded_categories == []
    assert rep.plan.hard_constraints.excluded_attributes == ["tie-dye"]


def test_p1_d_aesthetic_inspired_does_not_count_as_material_composition() -> None:
    import importlib
    import sys

    if str(Path(__file__).resolve().parents[2] / "scripts") not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    audit_mod = importlib.import_module("audit_expander_e2e")

    query = "traje verano seersucker con camisa de batista"
    for phrase in (
        "Batista-inspired shirt with a relaxed fit and button front",
        "Batista\u2011inspired shirt with a relaxed fit and button front",
        "Relaxed shirt inspired by batista with button front",
        "Camisa inspirado en batista con botones",
    ):
        raw = _plan_json(
            required_materials=["seersucker"],
            searches=[
                {
                    "role": "outerwear",
                    "distinctive": True,
                    "categories": ["Seersucker Suit"],
                    "description": "Lightweight seersucker summer suit",
                    "materials": ["seersucker"],
                    "color_families": ["Blue"],
                },
                {
                    "role": "top",
                    "distinctive": False,
                    "categories": ["Batista Shirt"],
                    "description": phrase,
                    "materials": ["cotton"],
                    "color_families": ["White"],
                },
            ],
        )
        rep, acts = enforce_constraint_provenance(
            ExpanderDecision.model_validate_json(raw),
            query,
            allowed_categories=("Seersucker Suit", "Batista Shirt"),
        )
        assert rep.plan is not None
        assert "synced_query_required_material:batiste" not in acts
        assert "batiste" not in rep.plan.hard_constraints.required_materials

        raw_with_hc = _plan_json(
            required_materials=["seersucker", "batiste"],
            searches=json.loads(raw)["plan"]["searches"],
        )
        val = validate_decision_against_query(
            raw_with_hc,
            query,
            allowed_categories=("Seersucker Suit", "Batista Shirt"),
            contract_version="v2",
        )
        assert val.valid is False
        assert "required_material_missing_in_searches:batiste" in val.errors
        _out, gr = apply_serving_guardrails(
            raw_with_hc,
            query,
            allowed_categories=("Seersucker Suit", "Batista Shirt"),
            retry_fn=lambda r=raw_with_hc: (r, "stop"),
        )
        assert gr.final_valid is False
        assert (
            audit_mod._check_expected_materials(
                ExpanderDecision.model_validate_json(raw_with_hc),
                ["seersucker", "batiste"],
            )
            is False
        )

    # Positive control: explicit batiste composition MUST sync and pass.
    pos_raw = _plan_json(
        required_materials=["seersucker"],
        searches=[
            {
                "role": "outerwear",
                "distinctive": True,
                "categories": ["Seersucker Suit"],
                "description": "Lightweight seersucker summer suit",
                "materials": ["seersucker"],
                "color_families": ["Blue"],
            },
            {
                "role": "top",
                "distinctive": False,
                "categories": ["Batista Shirt"],
                "description": "Crisp white cotton batiste shirt with button front",
                "materials": ["batiste"],
                "color_families": ["White"],
            },
        ],
    )
    pos_rep, pos_acts = enforce_constraint_provenance(
        ExpanderDecision.model_validate_json(pos_raw),
        query,
        allowed_categories=("Seersucker Suit", "Batista Shirt"),
    )
    assert pos_rep.plan is not None
    assert "synced_query_required_material:batiste" in pos_acts
    assert (
        audit_mod._check_expected_materials(pos_rep, ["seersucker", "batiste"]) is True
    )


def test_phase_c_suit_contradiction_semantics() -> None:
    from styleos.retrieval.constraints import detect_direct_query_contradictions

    assert detect_direct_query_contradictions("traje boda sin corbata ni chaleco") == ()
    assert detect_direct_query_contradictions("traje sin chaleco") == ()
    assert "category:Tailored Waistcoat" in detect_direct_query_contradictions(
        "traje de tres piezas sin chaleco"
    )
    assert detect_direct_query_contradictions("chaleco sin chaleco")
    assert "category:Blazer" in detect_direct_query_contradictions("traje sin americana")


def test_phase_c_explicit_jeans_denim_repair_and_edge_cases() -> None:
    from styleos.expander.guardrails import repair_explicit_jeans_denim

    base_raw = _plan_json(
        searches=[
            {
                "role": "outerwear",
                "distinctive": True,
                "categories": ["Jacket"],
                "description": "Black leather bomber jacket with relaxed fit",
                "materials": ["leather"],
                "color_families": ["black"],
            },
            {
                "role": "bottom",
                "distinctive": False,
                "categories": ["Trousers"],
                "description": "Relaxed black cotton chino trousers with straight leg",
                "materials": ["cotton"],
                "color_families": ["black"],
            },
        ]
    )
    base_dec = ExpanderDecision.model_validate_json(base_raw)

    # Primary failure reproduced live: vaqueros repaired deterministically & idempotently.
    vaq_query = "algo guay para salir. algo urbano relajado con chaqueta negra y vaqueros"
    rep, acts = repair_explicit_jeans_denim(
        base_dec, vaq_query, allowed_categories=HM_MENSWEAR_CATEGORIES
    )
    assert acts == ("repaired_explicit_jeans_denim_branch",)
    assert rep.plan is not None
    assert "denim" in rep.plan.searches[1].description.casefold()
    assert "denim" in rep.plan.searches[1].materials
    assert "denim" in rep.plan.hard_constraints.required_materials
    assert "cotton" not in rep.plan.searches[1].materials
    rep_twice, acts_twice = repair_explicit_jeans_denim(
        rep, vaq_query, allowed_categories=HM_MENSWEAR_CATEGORIES
    )
    assert acts_twice == ()
    assert rep_twice == rep

    # Cotton + jeans stays compatible and preserves cotton.
    cot_rep, cot_acts = repair_explicit_jeans_denim(
        base_dec, "vaqueros negros de algodón", allowed_categories=HM_MENSWEAR_CATEGORIES
    )
    assert cot_acts == ("repaired_explicit_jeans_denim_branch",)
    assert cot_rep.plan is not None
    assert "cotton denim jeans" in cot_rep.plan.searches[1].description.casefold()
    assert {"cotton", "denim"} <= set(cot_rep.plan.searches[1].materials)

    # Edge-case no-op inputs MUST NOT trigger.
    for noop_query in (
        "chaqueta vaquera y pantalones chinos",
        "camisa denim con pantalones beige",
        "pantalones que no sean vaqueros",
        "vaqueros y chinos para alternar",
        "total denim",
        "algo guay para salir",
    ):
        unchanged, noop_acts = repair_explicit_jeans_denim(
            base_dec, noop_query, allowed_categories=HM_MENSWEAR_CATEGORIES
        )
        assert noop_acts == (), noop_query
        assert unchanged == base_dec, noop_query


def test_phase_c_gilet_aviators_grooming_and_lookup_suffix() -> None:
    # 1. Quilted gilet under Jacket stays Jacket (never mis-realigned to Tailored Waistcoat).
    gilet_raw = _plan_json(
        searches=[
            {
                "role": "outerwear",
                "distinctive": True,
                "categories": ["Jacket"],
                "description": "Navy quilted gilet with zip front and side pockets",
                "materials": ["nylon"],
                "color_families": ["navy"],
            }
        ]
    )
    g_rep, g_acts = repair_branch_semantics(
        ExpanderDecision.model_validate_json(gilet_raw),
        "outfit estilo cayetano sin corbata",
        allowed_categories=HM_MENSWEAR_CATEGORIES,
    )
    assert g_rep.plan is not None
    assert g_rep.plan.searches[0].categories == ["Jacket"]
    assert g_acts == ()

    # 2. Quilted gilet under Shirt realigns to Outdoor Waistcoat.
    shirt_gilet_raw = _plan_json(
        searches=[
            {
                "role": "top",
                "distinctive": True,
                "categories": ["Shirt"],
                "description": "Navy quilted gilet with zip front and side pockets",
                "materials": ["nylon"],
                "color_families": ["navy"],
            }
        ]
    )
    sg_rep, sg_acts = repair_branch_semantics(
        ExpanderDecision.model_validate_json(shirt_gilet_raw),
        "navy quilted outerwear layer",
        allowed_categories=HM_MENSWEAR_CATEGORIES,
    )
    assert sg_rep.plan is not None
    assert sg_rep.plan.searches[0].categories == ["Outdoor Waistcoat"]
    assert "realigned_branch_category:Shirt->Outdoor Waistcoat" in sg_acts

    # 3. Suit vest and sweater vest stay protected from outdoor_waistcoat.
    suit_vest_raw = _plan_json(
        searches=[
            {
                "role": "outerwear",
                "distinctive": True,
                "categories": ["Tailored Waistcoat"],
                "description": "Charcoal tailored suit vest with front buttons",
                "materials": ["wool"],
                "color_families": ["charcoal"],
            },
            {
                "role": "top",
                "distinctive": False,
                "categories": ["Sweater"],
                "description": "Navy knitted sweater vest with V-neck",
                "materials": ["wool"],
                "color_families": ["navy"],
            },
        ]
    )
    sv_rep, sv_acts = repair_branch_semantics(
        ExpanderDecision.model_validate_json(suit_vest_raw),
        "classic layered outfit",
        allowed_categories=HM_MENSWEAR_CATEGORIES,
    )
    assert sv_rep.plan is not None
    assert sv_rep.plan.searches[0].categories == ["Tailored Waistcoat"]
    assert sv_acts == ()

    # 4. Aviators realign Eyeglasses -> Sunglasses; grooming branch is dropped when >=2 remain.
    am_raw = _plan_json(
        searches=[
            {
                "role": "outerwear",
                "distinctive": True,
                "categories": ["Jacket"],
                "description": "Black leather biker jacket with slim fit",
                "materials": ["leather"],
                "color_families": ["black"],
            },
            {
                "role": "top",
                "distinctive": False,
                "categories": ["T-shirt"],
                "description": "Plain white cotton jersey tee",
                "materials": ["cotton"],
                "color_families": ["white"],
            },
            {
                "role": "accessory",
                "distinctive": False,
                "categories": ["Eyeglasses"],
                "description": "Aviators with a classic round or square frame",
                "materials": ["metal"],
                "color_families": ["black"],
            },
            {
                "role": "accessory",
                "distinctive": False,
                "categories": ["Other accessories"],
                "description": "Pomade and comb for a quiff hairstyle",
                "materials": [],
                "color_families": [],
            },
        ]
    )
    am_rep, am_acts = repair_branch_semantics(
        ExpanderDecision.model_validate_json(am_raw),
        "Arctic Monkeys 2013",
        allowed_categories=HM_MENSWEAR_CATEGORIES,
    )
    assert am_rep.plan is not None
    assert am_rep.plan.searches[2].categories == ["Sunglasses"]
    assert len(am_rep.plan.searches) == 3
    assert "realigned_branch_category:Eyeglasses->Sunglasses" in am_acts
    assert "dropped_non_apparel_grooming_branch" in am_acts

    # 5. Trailing cache-key fillers stripped only when absent from query.
    beckham_dec = ExpanderDecision.model_validate(
        {
            "kind": "lookup",
            "plan": None,
            "lookup": {
                "cache_key": "david_beckham_casual_style",
                "lookup_query": "David Beckham casual clothing style outfits",
                "entity_type": "person",
            },
            "question": None,
        }
    )
    b_rep, b_acts = canonicalize_lookup_request(beckham_dec, "outfit David Beckham casual")
    assert b_rep.lookup is not None
    assert b_rep.lookup.cache_key == "david_beckham_casual"
    assert any("canonicalized_lookup_cache_key" in a for a in b_acts)

    nilufer_dec = ExpanderDecision.model_validate(
        {
            "kind": "lookup",
            "plan": None,
            "lookup": {
                "cache_key": "niluferyanya_tour_outfit",
                "lookup_query": "Nilüfer Yanya tour outfit clothing style",
                "entity_type": "person",
            },
            "question": None,
        }
    )
    n_rep, _n_acts = canonicalize_lookup_request(nilufer_dec, "Nilüfer Yanya tour outfit")
    assert n_rep.lookup is not None
    assert n_rep.lookup.cache_key == "nilufer_yanya_tour_outfit"
