"""Unit and synthetic end-to-end tests for StyleOS Phase 1 open expander pipeline."""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from styleos.expander import (
    GENERAL_ECOMMERCE_CATEGORIES,
    HM_MENSWEAR_CATEGORIES,
    ExpanderDecision,
    build_json_schema,
    generate_seed_queries,
    normalize_for_dedup,
    validate_decision_against_query,
)
from styleos.expander.prompts import EXPANDER_SYSTEM_PROMPT, format_user_message
from styleos.retrieval.constraints import (
    build_tiered_eligibility_mask,
    evaluate_product_constraints,
    extract_constraints,
)

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

seeds_mod = importlib.import_module("build_sft_seed_queries")
gen_mod = importlib.import_module("generate_expander_sft")
prep_mod = importlib.import_module("prepare_sft_dataset")
eval_mod = importlib.import_module("evaluate_expander")


def _sample_plan_payload(**overrides: Any) -> dict[str, Any]:
    hc = {
        "budget": {"min_amount": None, "max_amount": 80.0, "currency": "EUR"},
        "required_categories": [],
        "excluded_categories": ["Blazer"],
        "color_families": ["Dark Green"],
        "required_materials": ["corduroy"],
        "excluded_attributes": ["logo"],
    }
    if "hard_constraints" in overrides:
        hc.update(overrides.pop("hard_constraints"))
    searches = overrides.pop(
        "searches",
        [
            {
                "role": "outerwear",
                "distinctive": True,
                "categories": ["Jacket"],
                "description": "Dark green corduroy zip workwear jacket with clean collar",
                "materials": ["corduroy"],
                "color_families": ["Dark Green"],
            },
            {
                "role": "bottom",
                "distinctive": False,
                "categories": ["Trousers"],
                "description": "Relaxed beige woven cotton chinos with clean straight front",
                "materials": ["cotton"],
                "color_families": ["Beige"],
            },
        ],
    )
    return {
        "kind": "plan",
        "plan": {
            "interpretation": "Structured corduroy outerwear look without blazers or visible logos.",
            "hard_constraints": hc,
            "searches": searches,
        },
        "question": None,
        **overrides,
    }


def test_contract_schema_valid_and_rejection_cases() -> None:
    open_schema = build_json_schema()
    closed_schema = build_json_schema(HM_MENSWEAR_CATEGORIES)
    assert open_schema["properties"]["kind"]["enum"] == ["plan", "clarify"]
    assert closed_schema["properties"]["plan"]["anyOf"][0]["properties"]["searches"][
        "items"
    ]["properties"]["categories"]["items"]["enum"] == sorted(
        set(HM_MENSWEAR_CATEGORIES)
    )

    query = "Dark green corduroy jacket under €80, no blazer, without prominent logos"
    valid_raw = json.dumps(_sample_plan_payload())
    valid_report = validate_decision_against_query(
        valid_raw, query, allowed_categories=HM_MENSWEAR_CATEGORIES
    )
    assert valid_report.valid is True
    assert valid_report.decision is not None
    assert valid_report.decision.kind == "plan"
    assert valid_report.preservation_rate == 1.0

    clarify_raw = json.dumps(
        {
            "kind": "clarify",
            "plan": None,
            "question": "¿Puedes describir qué prendas o materiales buscas exactamente?",
        }
    )
    clarify_report = validate_decision_against_query(
        clarify_raw,
        "Estilo inventado velmora",
        allowed_categories=HM_MENSWEAR_CATEGORIES,
    )
    assert clarify_report.valid is True
    assert clarify_report.decision is not None
    assert clarify_report.decision.kind == "clarify"

    dropped_budget = validate_decision_against_query(
        json.dumps(_sample_plan_payload(hard_constraints={"budget": None})),
        query,
        allowed_categories=HM_MENSWEAR_CATEGORIES,
    )
    assert dropped_budget.valid is False
    assert "budget_max_not_preserved:80.0" in dropped_budget.errors

    leaked_category = validate_decision_against_query(
        json.dumps(
            _sample_plan_payload(
                searches=[
                    {
                        "role": "outerwear",
                        "distinctive": True,
                        "categories": ["Blazer"],
                        "description": "Tailored dark green corduroy blazer without logos",
                        "materials": ["corduroy"],
                        "color_families": ["Dark Green"],
                    }
                ]
            )
        ),
        query,
        allowed_categories=HM_MENSWEAR_CATEGORIES,
    )
    assert leaked_category.valid is False
    assert any(
        e.startswith("excluded_category_violation:") for e in leaked_category.errors
    )

    leaked_logo = validate_decision_against_query(
        json.dumps(
            _sample_plan_payload(
                searches=[
                    {
                        "role": "outerwear",
                        "distinctive": True,
                        "categories": ["Jacket"],
                        "description": "Dark green corduroy jacket with chest logo patch",
                        "materials": ["corduroy"],
                        "color_families": ["Dark Green"],
                    }
                ]
            )
        ),
        query,
        allowed_categories=HM_MENSWEAR_CATEGORIES,
    )
    assert leaked_logo.valid is False
    assert any(
        e.startswith("excluded_attribute_violation:") for e in leaked_logo.errors
    )

    out_of_taxonomy = validate_decision_against_query(
        json.dumps(
            _sample_plan_payload(
                searches=[
                    {
                        "role": "outerwear",
                        "distinctive": True,
                        "categories": ["Overshirt"],
                        "description": "Dark green corduroy overshirt with clean buttons",
                        "materials": ["corduroy"],
                        "color_families": ["Dark Green"],
                    }
                ]
            )
        ),
        query,
        allowed_categories=HM_MENSWEAR_CATEGORIES,
    )
    assert out_of_taxonomy.valid is False
    assert "invalid_branch_category:Overshirt" in out_of_taxonomy.errors

    missing_material = validate_decision_against_query(
        json.dumps(
            _sample_plan_payload(
                hard_constraints={"required_materials": []},
                searches=[
                    {
                        "role": "outerwear",
                        "distinctive": True,
                        "categories": ["Jacket"],
                        "description": "Dark green brushed cotton work jacket clean collar",
                        "materials": ["cotton"],
                        "color_families": ["Dark Green"],
                    }
                ],
            )
        ),
        query,
        allowed_categories=HM_MENSWEAR_CATEGORIES,
    )
    assert missing_material.valid is False
    assert "required_material_missing:corduroy" in missing_material.errors

    invalid_envelope = validate_decision_against_query(
        json.dumps(_sample_plan_payload(question="Should not exist")),
        query,
        allowed_categories=HM_MENSWEAR_CATEGORIES,
    )
    assert invalid_envelope.valid is False
    assert invalid_envelope.decision is None
    assert any(e.startswith("schema:") for e in invalid_envelope.errors)


@pytest.mark.parametrize("allowed", [None, HM_MENSWEAR_CATEGORIES])
def test_schema_array_bounds_match_pydantic(allowed: tuple[str, ...] | None) -> None:
    plan = build_json_schema(allowed)["properties"]["plan"]["anyOf"][0]["properties"]
    hard = plan["hard_constraints"]["properties"]
    for field, limit in {
        "required_categories": 8,
        "excluded_categories": 16,
        "color_families": 12,
        "required_materials": 8,
        "excluded_attributes": 12,
    }.items():
        assert hard[field]["maxItems"] == limit
    branch = plan["searches"]["items"]["properties"]
    assert branch["materials"]["maxItems"] == 6
    assert branch["color_families"]["maxItems"] == 6


@pytest.mark.parametrize("category", ["open", "ANY", "All", "none", "N/A", "free-form"])
@pytest.mark.parametrize(
    "location", ["required_categories", "excluded_categories", "searches"]
)
def test_placeholder_categories_are_rejected(category: str, location: str) -> None:
    payload = _sample_plan_payload()
    if location == "searches":
        payload["plan"]["searches"][0]["categories"] = [category]
    else:
        payload["plan"]["hard_constraints"][location] = [category]
    report = validate_decision_against_query(json.dumps(payload), "An everyday outfit")
    assert not report.valid
    assert f"invalid_placeholder_category:{category}" in report.errors


@pytest.mark.parametrize(
    ("query", "recorded", "leaked"),
    [
        ("Un look sin corbata", ["Ties"], "Tie"),
        ("An outfit without hats or caps", ["Hat", "Cap"], "Hat/brim"),
        ("An outfit without hats or caps", ["Hats", "Caps"], "Cap/peaked"),
        ("An outfit without hats or caps", ["Hat/brim", "Cap"], "Bucket hats"),
        ("An outfit without boots", ["Boot"], "Boots"),
        ("An outfit without sneakers", ["Sneaker"], "Sneakers"),
    ],
)
def test_free_form_excluded_categories_match_roots(
    query: str, recorded: list[str], leaked: str
) -> None:
    payload = _sample_plan_payload(hard_constraints={"excluded_categories": recorded})
    valid = validate_decision_against_query(json.dumps(payload), query)
    assert valid.valid, valid.errors
    assert valid.preservation_rate == 1.0

    payload["plan"]["searches"][0]["categories"] = [leaked]
    invalid = validate_decision_against_query(json.dumps(payload), query)
    assert not invalid.valid
    assert any(e.startswith("excluded_category_violation:") for e in invalid.errors)


@pytest.mark.parametrize("recorded", [[], ["Belt"], ["corbata"]])
def test_free_form_missing_excluded_category_is_rejected(recorded: list[str]) -> None:
    payload = _sample_plan_payload(hard_constraints={"excluded_categories": recorded})
    report = validate_decision_against_query(json.dumps(payload), "Un look sin corbata")
    assert not report.valid
    assert any(e.startswith("excluded_category_violation:") for e in report.errors)


def test_open_user_message_uses_free_form_category_guidance() -> None:
    assert format_user_message("  An everyday\n outfit  ", None) == (
        "Query: An everyday outfit\nAllowed categories: free-form English garment "
        "category names (never output the word 'open' as a category)."
    )


def test_closed_categories_keep_exact_taxonomy_validation() -> None:
    payload = _sample_plan_payload(
        hard_constraints={"excluded_categories": ["Sneaker"]}
    )
    report = validate_decision_against_query(
        json.dumps(payload), "No sneakers", allowed_categories=HM_MENSWEAR_CATEGORIES
    )
    assert not report.valid
    assert "invalid_taxonomy_category:Sneaker" in report.errors


@pytest.mark.parametrize("split, count", [("dev", 15), ("test", 15), ("all", 30)])
def test_local_expander_eval_fake_cli(tmp_path: Path, split: str, count: int) -> None:
    output_dir = tmp_path / split
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/run_local_expander_eval.py"),
            "--fake",
            "--split",
            split,
            "--output-dir",
            str(output_dir),
            "--model-config",
            str(tmp_path / "nonexistent-model-config.json"),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    predictions = [
        json.loads(line)
        for line in (output_dir / "predictions.jsonl").read_text().splitlines()
    ]
    report = json.loads((output_dir / "eval-report.json").read_text())
    runtime = json.loads((output_dir / "runtime.json").read_text())
    benchmark = json.loads(eval_mod.DEFAULT_BENCHMARK.read_text())
    expected_ids = {
        row["id"]
        for row in benchmark["cases"]
        if split == "all" or row["split"] == split
    }
    assert {row["id"] for row in predictions} == expected_ids
    assert len(predictions) == report["summary"]["n"] == count
    assert report["summary"]["valid_overall_rate"] == 1.0
    assert report["fake"] is True
    assert report["split"] == split
    assert all(not row["errors"] for row in predictions)
    assert runtime["fake"] is True
    assert runtime["status"] == "complete"
    assert runtime["parallel_slots"] == 1
    assert runtime["completed"] == count
    assert runtime["generation_errors"] == 0
    assert runtime["model_id"] == "fake"
    assert "server_command" not in runtime


def test_local_expander_eval_single_slot_error_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = importlib.import_module("run_local_expander_eval")
    benchmark = json.loads(eval_mod.DEFAULT_BENCHMARK.read_text())
    benchmark["cases"] = benchmark["cases"][:2]
    benchmark_path = tmp_path / "benchmark.json"
    benchmark_path.write_text(json.dumps(benchmark))
    config_path = tmp_path / "model.json"
    config_path.write_text(json.dumps({"model_id": "stub-model"}))
    lock_active = False
    generated = 0

    @contextmanager
    def lock() -> Iterator[None]:
        nonlocal lock_active
        lock_active = True
        try:
            yield
        finally:
            lock_active = False

    @contextmanager
    def planner(
        directory: Path,
        fake: bool,
        runtime: dict[str, Any],
        *,
        local_model: str,
        parallel_slots: int,
    ) -> Iterator[Any]:
        assert lock_active
        assert directory.is_dir()
        assert not fake
        assert local_model == str(config_path)
        assert parallel_slots == 1

        def generate(msg: str, *, system: str, response_format: dict[str, Any]) -> str:
            nonlocal generated
            case = benchmark["cases"][generated]
            allowed = runner.categories_for_mode(case["taxonomy_mode"])
            assert lock_active
            assert msg == format_user_message(case["query"], allowed)
            assert system == EXPANDER_SYSTEM_PROMPT
            assert response_format == {
                "type": "json_object",
                "schema": build_json_schema(allowed),
            }
            generated += 1
            if generated == 1:
                raise TimeoutError("stub timeout")
            runtime.setdefault("calls", []).append(
                {"usage": {"prompt_tokens": 30, "completion_tokens": 10}}
            )
            return runner.simulate_teacher_response(case["query"], allowed)

        yield generate

    monkeypatch.setattr(runner.demo, "model_lock", lock)
    monkeypatch.setattr(runner.rtc, "planner", planner)
    output_dir = tmp_path / "results"
    report = runner.run_evaluation(
        benchmark_path=benchmark_path,
        output_dir=output_dir,
        model_config_path=config_path,
    )
    predictions = [
        json.loads(line)
        for line in (output_dir / "predictions.jsonl").read_text().splitlines()
    ]
    runtime = json.loads((output_dir / "runtime.json").read_text())
    assert not lock_active
    assert generated == 2
    assert predictions[0]["errors"] == ["generation_error:TimeoutError:stub timeout"]
    assert predictions[0]["usage"] is None
    assert predictions[1]["errors"] == []
    assert predictions[1]["usage"] == {"prompt_tokens": 30, "completion_tokens": 10}
    assert runtime["completed"] == 2
    assert runtime["generation_errors"] == 1
    assert runtime["status"] == "complete"
    assert report["summary"]["n"] == 2
    assert report["summary"]["valid_overall_rate"] == 0.5


def test_local_expander_eval_preflight_does_not_start_inference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    runner = importlib.import_module("run_local_expander_eval")
    config_path = tmp_path / "model.json"

    def preflight(path: Path) -> dict[str, Any]:
        assert path == config_path
        return {"status": "preflight_ok", "model_loaded": False}

    def forbidden(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Preflight must never start model inference")

    monkeypatch.setattr(runner, "preflight_local_teacher", preflight)
    monkeypatch.setattr(runner, "run_evaluation", forbidden)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_local_expander_eval.py",
            "--preflight",
            "--model-config",
            str(config_path),
        ],
    )
    assert runner.main() == 0
    assert json.loads(capsys.readouterr().out)["model_loaded"] is False


def test_tiered_eligibility_mask_and_sneaker_exclusion() -> None:
    sneaker_constraints = extract_constraints(
        "Smart-casual dinner under €120, no jeans and no sneakers"
    )
    assert "Sneakers" in sneaker_constraints.excluded_types
    assert sneaker_constraints.excluded_terms == ("jeans", "denim")

    catalog_relaxed = [
        {
            "canonical_id": "p-green-plain",
            "product_type_name": "Trousers",
            "colour_group_name": "Dark Green",
            "perceived_colour_master_name": "Green",
            "graphical_appearance_name": "Solid",
            "detail_description": "Slim tailored cotton twill trousers.",
        },
        {
            "canonical_id": "p-khaki-cord",
            "product_type_name": "Trousers",
            "colour_group_name": "Greenish Khaki",
            "perceived_colour_master_name": "Khaki green",
            "graphical_appearance_name": "Solid",
            "detail_description": "Wide-wale cotton corduroy 5-pocket trousers.",
        },
    ]
    cord_constraints = extract_constraints("Show me dark green corduroy trousers.")
    assert cord_constraints.required_materials == ("corduroy",)
    assert cord_constraints.required_colors == ("Dark Green",)

    mask_relaxed, tier_relaxed = build_tiered_eligibility_mask(
        catalog_relaxed,
        cord_constraints,
        enforce_required_types=True,
        enforce_required_colors=True,
        enforce_required_materials=True,
    )
    assert tier_relaxed == "color_family_relaxed"
    assert mask_relaxed.tolist() == [False, True]
    audit_relaxed = evaluate_product_constraints(
        catalog_relaxed[1],
        cord_constraints,
        check_required=True,
        allow_color_family=True,
    )
    assert audit_relaxed.violations == ()

    catalog_exact = [
        *catalog_relaxed,
        {
            "canonical_id": "p-dark-green-cord",
            "product_type_name": "Trousers",
            "colour_group_name": "Dark Green",
            "perceived_colour_master_name": "Green",
            "graphical_appearance_name": "Solid",
            "detail_description": "Dark green cotton corduroy trousers.",
        },
    ]
    mask_exact, tier_exact = build_tiered_eligibility_mask(
        catalog_exact,
        cord_constraints,
        enforce_required_types=True,
        enforce_required_colors=True,
        enforce_required_materials=True,
    )
    assert tier_exact == "exact"
    assert mask_exact.tolist() == [False, False, True]


def test_benchmark_integrity_and_zero_leakage() -> None:
    bench_path = ROOT / "configs/evaluation/studies/open-expander-benchmark-v1.json"
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    cases = bench["cases"]
    assert len(cases) == 30
    assert Counter(c["split"] for c in cases) == {"dev": 15, "test": 15}
    assert Counter(c["slice"] for c in cases) == {
        "cultural_reference": 6,
        "aesthetic_style": 6,
        "attribute_material": 6,
        "budget_and_exclusions": 6,
        "abstention_clarify": 6,
    }
    ids = [c["id"] for c in cases]
    assert len(set(ids)) == 30
    norm_queries = [normalize_for_dedup(c["query"]) for c in cases]
    assert len(set(norm_queries)) == 30

    seeds = generate_seed_queries(
        count=600,
        seed=42,
        forbidden_queries=[c["query"] for c in cases],
    )
    seed_norms = {normalize_for_dedup(s.query) for s in seeds}
    assert len(seeds) == 600
    assert seed_norms.isdisjoint(norm_queries)
    assert set(GENERAL_ECOMMERCE_CATEGORIES) - set(HM_MENSWEAR_CATEGORIES) == {
        "Chinos",
        "Jeans",
        "Loafers",
        "Overshirt",
    }


def test_synthetic_end_to_end_pipeline(tmp_path: Path) -> None:
    seeds_dir = tmp_path / "seeds"
    seed_manifest = seeds_mod.build_seeds(
        output_dir=seeds_dir,
        count=40,
        seed=7,
    )
    assert seed_manifest["count"] == 40
    assert seed_manifest["leakage_count"] == 0
    seeds_path = seeds_dir / "seed-queries.jsonl"
    assert seeds_path.is_file()

    teacher_dir = tmp_path / "teacher-fake"
    first_run = gen_mod.run_generation(
        seeds_path=seeds_path,
        output_dir=teacher_dir,
        model_config_path=gen_mod.DEFAULT_MODEL_CONFIG,
        limit=25,
        fake=True,
    )
    assert first_run["accepted_total"] == 25
    assert first_run["rejected_total"] == 0
    assert first_run["accepted_this_run"] == 25

    second_run = gen_mod.run_generation(
        seeds_path=seeds_path,
        output_dir=teacher_dir,
        model_config_path=gen_mod.DEFAULT_MODEL_CONFIG,
        limit=30,
        fake=True,
    )
    assert second_run["accepted_total"] == 30
    assert second_run["rejected_total"] == 0
    assert second_run["accepted_this_run"] == 5
    assert (teacher_dir / "progress.json").is_file()
    assert (teacher_dir / "runtime.json").is_file()
    progress = json.loads((teacher_dir / "progress.json").read_text(encoding="utf-8"))
    assert progress["completed"] == 30
    assert progress["total"] == 30
    assert progress["accepted_total"] == 30

    sft_dir = tmp_path / "sft"
    sft_manifest = prep_mod.prepare_sft_splits(
        accepted_path=teacher_dir / "accepted.jsonl",
        output_dir=sft_dir,
        val_ratio=0.1,
        seed=42,
    )
    assert sft_manifest["train_count"] + sft_manifest["val_count"] == 30
    assert sft_manifest["val_count"] >= 1
    for split_file in (sft_dir / "train.jsonl", sft_dir / "val.jsonl"):
        for line in split_file.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            assert [m["role"] for m in row["messages"]] == [
                "system",
                "user",
                "assistant",
            ]
            ExpanderDecision.model_validate_json(row["messages"][2]["content"])

    eval_out = tmp_path / "eval-fake.json"
    eval_report = eval_mod.evaluate_benchmark(
        benchmark_path=eval_mod.DEFAULT_BENCHMARK,
        predictions_path=None,
        output_path=eval_out,
        split="all",
        fake=True,
    )
    summary = eval_report["summary"]
    assert summary["n"] == 30
    assert summary["schema_valid_rate"] == 1.0
    assert summary["valid_overall_rate"] == 1.0
    assert summary["kind_accuracy"] == 1.0
    assert summary["taxonomy_compliance_rate"] == 1.0
    assert summary["budget_preservation_rate"] == 1.0
    assert summary["exclusion_compliance_rate"] == 1.0
    assert summary["material_preservation_rate"] == 1.0


@pytest.mark.parametrize("raw", ["{}", "not JSON"])
def test_invalid_decision_never_reports_perfect_preservation(raw: str) -> None:
    report = validate_decision_against_query(raw, "Jacket under €80")
    assert not report.valid
    assert report.preservation_rate == 0.0


@pytest.mark.parametrize(
    "query",
    ["An outfit without logos", "An outfit no jeans", "An outfit no team shirt"],
)
def test_unrelated_excluded_attributes_are_rejected(query: str) -> None:
    payload = _sample_plan_payload(
        hard_constraints={"excluded_attributes": ["unrelated"]}
    )
    report = validate_decision_against_query(json.dumps(payload), query)
    assert not report.valid
    assert any(e.startswith("excluded_attribute_violation") for e in report.errors)


@pytest.mark.parametrize("allowed", [None, HM_MENSWEAR_CATEGORIES])
def test_every_distinct_excluded_garment_must_be_recorded(
    allowed: tuple[str, ...] | None,
) -> None:
    payload = _sample_plan_payload(hard_constraints={"excluded_categories": ["Blazer"]})
    query = "Un look sin corbata ni americana"
    report = validate_decision_against_query(
        json.dumps(payload), query, allowed_categories=allowed
    )
    assert not report.valid
    assert any(e.startswith("excluded_category_violation") for e in report.errors)
    payload["plan"]["hard_constraints"]["excluded_categories"].append("Tie")
    assert validate_decision_against_query(
        json.dumps(payload), query, allowed_categories=allowed
    ).valid


def test_conflicting_required_and_excluded_categories_are_rejected() -> None:
    payload = _sample_plan_payload(hard_constraints={"required_categories": ["Blazer"]})
    report = validate_decision_against_query(json.dumps(payload), "An outfit")
    assert "conflicting_required_excluded_categories" in report.errors


def test_budget_currency_must_match_query() -> None:
    payload = _sample_plan_payload(
        hard_constraints={
            "budget": {"min_amount": None, "max_amount": 80.0, "currency": "USD"}
        }
    )
    report = validate_decision_against_query(json.dumps(payload), "An outfit under €80")
    assert not report.valid
    assert any(e.startswith("budget_currency_not_preserved") for e in report.errors)
    payload["plan"]["hard_constraints"]["budget"]["currency"] = "eur"
    assert validate_decision_against_query(
        json.dumps(payload), "An outfit under €80"
    ).valid


@pytest.mark.parametrize("field", ["description", "materials"])
@pytest.mark.parametrize(
    "negative", ["no blazer", "without linen", "non-denim", "no logos"]
)
def test_negative_clauses_never_enter_positive_branch_text(
    field: str, negative: str
) -> None:
    payload = _sample_plan_payload()
    branch = payload["plan"]["searches"][0]
    branch[field] = (
        f"Polyester shirt {negative}" if field == "description" else [negative]
    )
    report = validate_decision_against_query(json.dumps(payload), "An outfit")
    assert "negative_clause_in_description" in report.errors


def test_negated_material_does_not_count_as_positive_preservation() -> None:
    payload = _sample_plan_payload(
        hard_constraints={"required_materials": ["without linen"]}
    )
    payload["plan"]["searches"][0].update(
        categories=["Shirt"],
        role="top",
        description="Polyester shirt without linen",
        materials=["polyester"],
    )
    report = validate_decision_against_query(json.dumps(payload), "Camisa de lino")
    assert "required_material_missing:linen" in report.errors


@pytest.mark.parametrize(
    "category,role",
    [
        ("Sneakers", "accessory"),
        ("Bootie", "top"),
        ("Loafers", "outerwear"),
        ("Trousers", "footwear"),
        ("Chinos", "top"),
        ("Jacket", "bottom"),
        ("Tailored Waistcoat", "footwear"),
        ("Garment Set", "outerwear"),
        ("Jumpsuit/Playsuit", "top"),
    ],
)
def test_obvious_category_role_mismatches_are_rejected(
    category: str, role: str
) -> None:
    payload = _sample_plan_payload()
    payload["plan"]["searches"][0].update(categories=[category], role=role)
    report = validate_decision_against_query(json.dumps(payload), "An outfit")
    assert any(e.startswith("incompatible_role_category") for e in report.errors)
    payload["plan"]["searches"][0]["role"] = "item"
    assert validate_decision_against_query(json.dumps(payload), "An outfit").valid


def test_duplicate_categories_inside_branch_are_rejected() -> None:
    payload = _sample_plan_payload()
    payload["plan"]["searches"][0]["categories"] = ["Jacket", " jacket "]
    report = validate_decision_against_query(json.dumps(payload), "An outfit")
    assert "duplicate_branch_categories" in report.errors


@pytest.mark.parametrize(
    "location",
    [
        "required_categories",
        "excluded_categories",
        "color_families",
        "required_materials",
        "excluded_attributes",
        "categories",
        "materials",
        "branch_colors",
    ],
)
def test_whitespace_list_values_are_rejected(location: str) -> None:
    payload = _sample_plan_payload()
    if location in {"categories", "materials", "branch_colors"}:
        field = "color_families" if location == "branch_colors" else location
        payload["plan"]["searches"][0][field] = ["   "]
    else:
        payload["plan"]["hard_constraints"][location] = ["   "]
    report = validate_decision_against_query(json.dumps(payload), "An outfit")
    assert "empty_list_value" in report.errors


def test_required_color_and_category_must_survive_in_search_plan() -> None:
    payload = _sample_plan_payload(hard_constraints={"color_families": []})
    for branch in payload["plan"]["searches"]:
        branch["color_families"] = []
    report = validate_decision_against_query(json.dumps(payload), "Red sneakers")
    assert "required_color_missing" in report.errors
    assert "required_category_missing" in report.errors
    payload["plan"]["searches"][0].update(
        role="footwear",
        categories=["Sneakers"],
        description="Classic red low-top sneakers with woven panels",
    )
    assert validate_decision_against_query(json.dumps(payload), "Red sneakers").valid


def test_prompt_requires_positive_unique_role_coherent_catalog_phrases() -> None:
    assert "12-180 chars" in EXPANDER_SYSTEM_PROMPT
    assert "never invent exclusions" in EXPANDER_SYSTEM_PROMPT
    assert "Never duplicate categories" in EXPANDER_SYSTEM_PROMPT
    assert (
        'Never map generic "outfit" or "conjunto" to "Garment Set"'
        in EXPANDER_SYSTEM_PROMPT
    )
    schema = build_json_schema()["properties"]["plan"]["anyOf"][0]["properties"]
    assert schema["searches"]["items"]["properties"]["description"]["maxLength"] == 180


def test_seed_families_remove_held_out_aesthetics_and_abstention_morphology() -> None:
    synthetic = importlib.import_module("styleos.expander.synthetic_data")
    aesthetics = synthetic._build_aesthetic_pool()
    abstentions = synthetic._build_abstention_pool()
    benchmark = json.loads(eval_mod.DEFAULT_BENCHMARK.read_text())["cases"]
    held_out_aesthetics = {
        "gorpcore",
        "japanese cityboy",
        "cityboy japones",
        "scandi minimalism",
        "minimalismo escandinavo",
        "british terrace",
        "finbro",
        "ivy league",
    }
    aesthetic_queries = [normalize_for_dedup(query) for _, query, _ in aesthetics]
    assert all(
        not any(style in query for style in held_out_aesthetics)
        for query in aesthetic_queries
    )
    family_ids = {family for _, _, family in aesthetics}
    assert {
        "aest:western-workwear",
        "aest:mediterranean-resort-linen",
        "aest:milanese-knitwear",
    } <= family_ids
    benchmark_abs = " ".join(
        case["query"].casefold()
        for case in benchmark
        if case["slice"] == "abstention_clarify"
    )
    for _, query, family in abstentions:
        prefix, suffix = family.removeprefix("abs:").split("-")
        assert prefix not in benchmark_abs
        assert suffix not in benchmark_abs
        assert not any(
            token in family for token in ("zolv", "flux", "wave", "line", "shift")
        )
        assert "inventado" not in query
    templates = {
        query.replace(family.removeprefix("abs:").replace("-", ""), "{token}")
        for _, query, family in abstentions
    }
    assert len(templates) == 6
    seeds = generate_seed_queries(count=600)
    assert all(seed.as_dict()["family_id"] == seed.family_id for seed in seeds)
    # Family identity survives language, color, budget and taxonomy variations.
    families: dict[str, list[Any]] = {}
    for item in seeds:
        families.setdefault(item.family_id, []).append(item)
    assert any(len({s.language for s in group}) == 2 for group in families.values())
    assert any(len({s.taxonomy_mode for s in group}) > 1 for group in families.values())


def test_all_600_fake_outputs_satisfy_strengthened_contract() -> None:
    synthetic = importlib.import_module("styleos.expander.synthetic_data")
    for item in generate_seed_queries(count=600):
        raw = synthetic.simulate_teacher_response(
            item.query, item.allowed_categories, expect_clarify=item.expect_clarify
        )
        report = validate_decision_against_query(
            raw, item.query, allowed_categories=item.allowed_categories
        )
        assert report.valid, (item.query, report.errors)
        assert report.decision is not None
        assert (report.decision.kind == "clarify") == item.expect_clarify
        assert report.preservation_rate == 1.0


@pytest.mark.parametrize("stage", ["seeds", "prepare"])
@pytest.mark.parametrize("reference_name", ["benchmark_path", "m1_path"])
@pytest.mark.parametrize(
    "contents", [None, '{"cases": []}', '{"cases": [{"query": "   "}]}']
)
def test_required_reference_files_fail_closed(
    tmp_path: Path, stage: str, reference_name: str, contents: str | None
) -> None:
    reference = tmp_path / "reference.json"
    if contents is not None:
        reference.write_text(contents)
    expected_error = FileNotFoundError if contents is None else ValueError
    with pytest.raises(expected_error):
        if stage == "seeds":
            seeds_mod.build_seeds(
                output_dir=tmp_path / "out", count=10, **{reference_name: reference}
            )
        else:
            prep_mod.prepare_sft_splits(
                accepted_path=tmp_path / "unused.jsonl",
                output_dir=tmp_path / "out",
                **{reference_name: reference},
            )
    assert not (tmp_path / "out").exists()


def test_seed_manifest_records_reference_checksums_and_counts(tmp_path: Path) -> None:
    import hashlib

    manifest = seeds_mod.build_seeds(output_dir=tmp_path, count=10)
    for name, path in (
        ("benchmark", seeds_mod.DEFAULT_BENCHMARK),
        ("m1", seeds_mod.DEFAULT_M1_CASES),
    ):
        reference = manifest["references"][name]
        assert (
            reference["sha256"]
            == "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
        )
        assert (
            reference["query_count"]
            == len(seeds_mod.load_forbidden_queries((path,)))
            > 0
        )


def _accepted_fake_rows() -> list[dict[str, Any]]:
    synthetic = importlib.import_module("styleos.expander.synthetic_data")
    return [
        {
            **item.as_dict(),
            "user_message": "Obsolete prompt text",
            "assistant_json": synthetic.simulate_teacher_response(
                item.query, item.allowed_categories, expect_clarify=item.expect_clarify
            ),
        }
        for item in generate_seed_queries(count=100)
    ]


@pytest.mark.parametrize("fallback", [None, "entity", "query"])
def test_sft_splits_keep_families_disjoint_and_regenerate_user_messages(
    tmp_path: Path, fallback: str | None
) -> None:
    rows = _accepted_fake_rows()
    if fallback:
        for index, row in enumerate(rows):
            row.pop("family_id")
            if fallback == "entity":
                row["entity"] = f"ENTITY {index // 4}"
    accepted = tmp_path / "accepted.jsonl"
    accepted.write_text("".join(json.dumps(row) + "\n" for row in rows))
    manifest = prep_mod.prepare_sft_splits(
        accepted_path=accepted, output_dir=tmp_path / "sft", val_ratio=0.2
    )
    by_id = {row["seed_id"]: row for row in rows}
    families_by_split: list[set[str]] = []
    for name in ("train", "val"):
        split_rows = [
            json.loads(line)
            for line in (tmp_path / f"sft/{name}.jsonl").read_text().splitlines()
        ]
        assert split_rows
        families_by_split.append({row["family_id"] for row in split_rows})
        for row in split_rows:
            source = by_id[row["id"]]
            assert row["messages"][1]["content"] == format_user_message(
                source["query"], source["allowed_categories"]
            )
    assert families_by_split[0].isdisjoint(families_by_split[1])
    assert manifest["family_overlap_count"] == 0
    assert manifest["train_count"] + manifest["val_count"] == len(rows)


@pytest.mark.parametrize("failure", ["schema", "contract", "kind"])
def test_sft_revalidates_accepted_rows_before_writing(
    tmp_path: Path, failure: str
) -> None:
    rows = _accepted_fake_rows()
    if failure == "schema":
        rows[0]["assistant_json"] = "{}"
    elif failure == "contract":
        rows[0]["query"] = "Camisa de lino por menos de 17 €"
        rows[0]["assistant_json"] = json.dumps(_sample_plan_payload())
    else:
        rows[0]["expect_clarify"] = not rows[0]["expect_clarify"]
    accepted = tmp_path / "accepted.jsonl"
    accepted.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="Invalid accepted row|kind does not match"):
        prep_mod.prepare_sft_splits(accepted_path=accepted, output_dir=tmp_path / "sft")
    assert not (tmp_path / "sft").exists()


def _metric_case(cid: str = "case-1", **overrides: Any) -> dict[str, Any]:
    return {
        "id": cid,
        "slice": "audit",
        "taxonomy_mode": "open",
        "query": "Red linen shirt under €80, no blazer and no logos",
        "expected_kind": "plan",
        "expected_budget_max": 80.0,
        "expected_excluded_categories": ["Blazer"],
        "expected_excluded_attributes": ["logo"],
        "expected_materials": ["linen"],
        "expected_cues": ["linen", "shirt"],
        **overrides,
    }


def test_evaluation_denominators_include_missing_invalid_and_wrong_clarify() -> None:
    synthetic = importlib.import_module("styleos.expander.synthetic_data")
    cases = [_metric_case(cid) for cid in ("missing", "invalid", "clarify", "valid")]
    predictions = {
        "invalid": {"raw_output": "{}"},
        "clarify": {
            "raw_output": synthetic.simulate_teacher_response(
                "Unknown style", None, expect_clarify=True
            )
        },
        "valid": {
            "raw_output": synthetic.simulate_teacher_response(cases[-1]["query"], None)
        },
    }
    report = eval_mod._evaluate_subset(cases, predictions, fake=False)
    for aggregate in (report["summary"], report["by_slice"]["audit"]):
        for metric in (
            "budget_preservation_rate",
            "exclusion_compliance_rate",
            "material_preservation_rate",
            "mean_cue_hit_rate",
        ):
            assert aggregate[metric] == 0.25
            assert aggregate["metric_counts"][metric] == {
                "numerator": 1,
                "denominator": 4,
            }
    for row in report["cases"][:3]:
        assert row["budget_ok"] is False
        assert row["material_ok"] is False
        assert row["exclusion_ok"] is False
        assert row["cue_hit_rate"] == 0.0
    non_applicable = eval_mod._evaluate_subset(
        [
            _metric_case(
                expected_budget_max=None,
                expected_excluded_categories=[],
                expected_excluded_attributes=[],
                expected_materials=[],
                expected_cues=[],
            )
        ],
        {},
        fake=False,
    )
    assert non_applicable["summary"]["budget_preservation_rate"] is None
    assert (
        non_applicable["summary"]["metric_counts"]["budget_preservation_rate"][
            "denominator"
        ]
        == 0
    )


@pytest.mark.parametrize(
    "failure", ["attributes", "material", "currency", "attribute_leak"]
)
def test_evaluation_checks_specific_attributes_positive_materials_and_currency(
    failure: str,
) -> None:
    case = _metric_case()
    payload = _sample_plan_payload(
        hard_constraints={"required_materials": [], "excluded_attributes": ["logo"]}
    )
    payload["plan"]["searches"][0].update(
        categories=["Shirt"],
        role="top",
        description="Red linen shirt with a straight collar",
        materials=["linen"],
    )
    if failure == "attributes":
        payload["plan"]["hard_constraints"]["excluded_attributes"] = ["unrelated"]
    elif failure == "material":
        payload["plan"]["searches"][0].update(
            description="Polyester shirt without linen", materials=["polyester"]
        )
    elif failure == "currency":
        payload["plan"]["hard_constraints"]["budget"]["currency"] = "USD"
    else:
        payload["plan"]["searches"][0]["materials"] = ["linen", "logo"]
    report = eval_mod._evaluate_subset(
        [case], {case["id"]: {"raw_output": json.dumps(payload)}}, fake=False
    )
    metric = {
        "attributes": "exclusion_compliance_rate",
        "material": "material_preservation_rate",
        "currency": "budget_preservation_rate",
        "attribute_leak": "exclusion_compliance_rate",
    }[failure]
    assert report["summary"][metric] == 0.0


def test_evaluation_open_exclusion_matching_normalizes_category_roots() -> None:
    case = _metric_case(
        query="An outfit without a tie",
        expected_budget_max=None,
        expected_excluded_categories=["Tie"],
        expected_excluded_attributes=[],
        expected_materials=[],
        expected_cues=[],
    )
    payload = _sample_plan_payload(hard_constraints={"excluded_categories": ["Ties"]})
    prediction = {case["id"]: {"raw_output": json.dumps(payload)}}
    assert (
        eval_mod._evaluate_subset([case], prediction, fake=False)["summary"][
            "exclusion_compliance_rate"
        ]
        == 1.0
    )
    payload["plan"]["searches"][0]["categories"] = ["Tie"]
    prediction[case["id"]]["raw_output"] = json.dumps(payload)
    assert (
        eval_mod._evaluate_subset([case], prediction, fake=False)["summary"][
            "exclusion_compliance_rate"
        ]
        == 0.0
    )


@pytest.mark.parametrize("role", ["bottom", "full_piece", "item", "top"])
def test_dungarees_support_bottom_and_full_piece_roles(role: str) -> None:
    payload = _sample_plan_payload()
    payload["plan"]["searches"][1].update(categories=["Dungarees"], role=role)
    report = validate_decision_against_query(json.dumps(payload), "An outfit")
    assert report.valid is (role != "top")


@pytest.mark.parametrize(
    "mode,recorded",
    [("open", "Jeans"), ("open", "Denim"), ("general_ecommerce", "Jeans")],
)
@pytest.mark.parametrize("leak", [None, "description", "materials", "categories"])
def test_denim_category_exclusion_covers_attributes_without_leaks(
    recorded: str, mode: str, leak: str | None
) -> None:
    allowed = eval_mod.categories_for_mode(mode)
    case = _metric_case(
        query="An outfit with no jeans",
        taxonomy_mode=mode,
        expected_budget_max=None,
        expected_excluded_categories=[],
        expected_excluded_attributes=["jeans", "denim"],
        expected_materials=[],
        expected_cues=[],
    )
    payload = _sample_plan_payload(
        hard_constraints={"excluded_categories": [recorded], "excluded_attributes": []}
    )
    if leak is not None:
        payload["plan"]["searches"][1][leak] = (
            "Straight blue denim trousers" if leak == "description" else ["Jeans"]
        )
    raw = json.dumps(payload)
    validation = validate_decision_against_query(
        raw, case["query"], allowed_categories=allowed
    )
    assert validation.valid is (leak is None)
    report = eval_mod._evaluate_subset(
        [case], {case["id"]: {"raw_output": raw}}, fake=False
    )
    assert report["summary"]["exclusion_compliance_rate"] == float(leak is None)


def test_denim_category_credit_requires_jeans_in_closed_taxonomy() -> None:
    payload = _sample_plan_payload(
        hard_constraints={"excluded_categories": ["Denim"], "excluded_attributes": []}
    )
    report = validate_decision_against_query(
        json.dumps(payload),
        "An outfit with no jeans",
        allowed_categories=["Jacket", "Trousers", "Denim"],
    )
    assert any(e.startswith("excluded_attribute_violation") for e in report.errors)


@pytest.mark.parametrize("headwear", ["Hat", "Cap", "Beanie"])
@pytest.mark.parametrize("leak", [None, "description", "materials", "categories"])
def test_open_headwear_exclusion_matches_synonyms_without_leaks(
    headwear: str, leak: str | None
) -> None:
    case = _metric_case(
        query="An outfit without a cap",
        expected_budget_max=None,
        expected_excluded_categories=["Cap"],
        expected_excluded_attributes=[],
        expected_materials=[],
        expected_cues=[],
    )
    payload = _sample_plan_payload(
        hard_constraints={"excluded_categories": ["Hat"], "excluded_attributes": []}
    )
    if leak is not None:
        payload["plan"]["searches"][0][leak] = (
            f"Cotton jacket with a matching {headwear.lower()}"
            if leak == "description"
            else [headwear]
        )
    raw = json.dumps(payload)
    assert validate_decision_against_query(raw, case["query"]).valid is (leak is None)
    report = eval_mod._evaluate_subset(
        [case], {case["id"]: {"raw_output": raw}}, fake=False
    )
    assert report["summary"]["exclusion_compliance_rate"] == float(leak is None)


def test_logo_exclusion_requires_logo_and_rejects_plural_leaks() -> None:
    payload = _sample_plan_payload(hard_constraints={"excluded_attributes": ["print"]})
    report = validate_decision_against_query(
        json.dumps(payload), "An outfit without logos"
    )
    assert any(e.startswith("excluded_attribute_violation") for e in report.errors)
    payload["plan"]["hard_constraints"]["excluded_attributes"] = ["logo"]
    payload["plan"]["searches"][0]["description"] = (
        "Cotton jacket with prominent logos on the chest"
    )
    report = validate_decision_against_query(
        json.dumps(payload), "An outfit without logos"
    )
    assert any(e.startswith("excluded_attribute_violation") for e in report.errors)


@pytest.mark.parametrize(
    "text", ["Cotton jacket with logos", "Cotton jacket with no logos"]
)
def test_evaluation_exclusions_forbid_negated_and_plural_attribute_leaks(
    text: str,
) -> None:
    case = _metric_case(expected_materials=[], expected_cues=[])
    payload = _sample_plan_payload()
    payload["plan"]["searches"][0]["description"] = text
    report = eval_mod._evaluate_subset(
        [case], {case["id"]: {"raw_output": json.dumps(payload)}}, fake=False
    )
    assert report["summary"]["exclusion_compliance_rate"] == 0.0


def test_sft_revalidates_even_duplicate_queries(tmp_path: Path) -> None:
    rows = _accepted_fake_rows()
    rows.append({**rows[0], "assistant_json": "{}"})
    accepted = tmp_path / "accepted.jsonl"
    accepted.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="Invalid accepted row"):
        prep_mod.prepare_sft_splits(accepted_path=accepted, output_dir=tmp_path / "sft")
    assert not (tmp_path / "sft").exists()
