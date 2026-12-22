"""Deterministic v2 contract, grounding cache, routing and evaluator regressions."""

from __future__ import annotations

import ast
import hashlib
import importlib
import json
import subprocess
import sys
import tarfile
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from email.message import Message
from pathlib import Path
from typing import Any, Self

import pytest
from pydantic import ValidationError

from styleos.expander import (
    EXPANDER_V2_SYSTEM_PROMPT,
    HM_MENSWEAR_CATEGORIES,
    ExpanderDecision,
    ExpanderOrchestrator,
    LookupRequest,
    StyleCache,
    build_json_schema,
    format_v2_user_message,
    normalize_for_dedup,
    validate_decision_against_query,
)
from styleos.expander.cultural_glossary import (
    format_runtime_glossary_context,
    glossary_by_id,
    load_cultural_glossary,
    match_cultural_glossary_cards,
)
from styleos.expander.prompts import EXPANDER_V2_PROMPT_PATH
from styleos.expander.synthetic_data_v2 import generate_v2_seed_queries
from styleos.retrieval.constraints import extract_constraints

ROOT = Path(__file__).resolve().parents[2]
for _script_dir in (ROOT / "scripts", ROOT / "scripts/colab"):
    if str(_script_dir) not in sys.path:
        sys.path.insert(0, str(_script_dir))
eval_mod = importlib.import_module("evaluate_expander")
eval_v2_colab_mod = importlib.import_module("eval_expander_v2_colab")
seeds_v2_mod = importlib.import_module("build_sft_seed_queries_v2")
prep_v2_mod = importlib.import_module("prepare_sft_dataset_v2")
distill_v2_mod = importlib.import_module("distill_expander_v2_colab")
train_v2_mod = importlib.import_module("train_expander_v2_colab")
import_bundle_mod = importlib.import_module("import_colab_distill_bundle")


def _plan() -> dict[str, Any]:
    return {
        "kind": "plan",
        "lookup": None,
        "plan": {
            "interpretation": "Relaxed everyday clothing with a structured cotton layer.",
            "hard_constraints": {
                "budget": None,
                "required_categories": [],
                "excluded_categories": [],
                "required_materials": [],
                "excluded_attributes": [],
                "color_families": [],
            },
            "searches": [
                {
                    "role": "outerwear",
                    "distinctive": True,
                    "categories": ["Jacket"],
                    "description": "Structured cotton work jacket with a clean straight collar",
                    "materials": ["cotton"],
                    "color_families": [],
                }
            ],
        },
        "question": None,
    }


def _lookup(**overrides: Any) -> dict[str, Any]:
    return {
        "kind": "lookup",
        "plan": None,
        "question": None,
        "lookup": {
            "cache_key": "steve_mcqueen",
            "lookup_query": "Steve McQueen clothing style",
            "entity_type": "person",
            **overrides,
        },
    }


def _clarify() -> dict[str, Any]:
    return {
        "kind": "clarify",
        "lookup": None,
        "plan": None,
        "question": "Which clothing details do you mean?",
    }


def _case(
    cid: str = "dev-1", expected_kind: str = "plan", **overrides: Any
) -> dict[str, Any]:
    return {
        "id": cid,
        "split": "dev",
        "slice": "routing",
        "taxonomy_mode": "open",
        "query": "A relaxed everyday outfit",
        "expected_kind": expected_kind,
        "expected_budget_max": None,
        "expected_excluded_categories": [],
        "expected_excluded_attributes": [],
        "expected_materials": [],
        "expected_cues": [],
        **overrides,
    }


@pytest.mark.parametrize(
    "term, types, attrs",
    [
        ("chaleco", {"Outdoor Waistcoat", "Tailored Waistcoat"}, set()),
        ("vests", {"Outdoor Waistcoat", "Tailored Waistcoat"}, set()),
        ("gilets", {"Outdoor Waistcoat", "Tailored Waistcoat"}, set()),
        ("waistcoat", {"Outdoor Waistcoat", "Tailored Waistcoat"}, set()),
        ("sudadera", {"Hoodie"}, set()),
        ("hoodies", {"Hoodie"}, set()),
        ("cuero", set(), {"leather"}),
        ("piel", set(), {"leather"}),
        ("leather", set(), {"leather"}),
        ("lana", set(), {"wool"}),
        ("wool", set(), {"wool"}),
    ],
)
def test_new_exclusions_are_scoped_to_negative_queries(
    term: str, types: set[str], attrs: set[str]
) -> None:
    parsed = extract_constraints(f"Un look sin {term}")
    assert set(parsed.excluded_types) == types
    assert set(parsed.excluded_terms) == attrs
    positive = extract_constraints(f"Un look con {term}")
    assert not positive.excluded_types and not positive.excluded_terms


@pytest.mark.parametrize(
    "categories, digest",
    [
        (None, "fd6fa4edfa4683015362518e69041c35f406c69cb3c129cdfe759c23b9301e13"),
        (
            HM_MENSWEAR_CATEGORIES,
            "8635e2293d0f5d261e35e3124c54fb60a9b8a0f335cf68abb11d75a689312bac",
        ),
    ],
)
def test_v1_schema_preserves_frozen_structure(
    categories: tuple[str, ...] | None, digest: str
) -> None:
    schema = build_json_schema(categories)
    assert (
        hashlib.sha256(json.dumps(schema, sort_keys=True).encode()).hexdigest()
        == digest
    )
    assert schema["required"] == ["kind", "plan", "question"]
    assert ExpanderDecision.model_validate(_plan()).lookup is None
    assert ExpanderDecision.model_validate(_clarify()).lookup is None


def test_v2_schema_has_strict_lookup_object_and_all_envelope_keys() -> None:
    schema = build_json_schema(["Shirt", "Jacket"], contract_version="v2")
    assert schema["required"] == ["kind", "plan", "lookup", "question"]
    assert schema["additionalProperties"] is False
    assert schema["properties"]["kind"]["enum"] == ["plan", "lookup", "clarify"]
    obj, null = schema["properties"]["lookup"]["anyOf"]
    assert null == {"type": "null"}
    assert obj["required"] == ["cache_key", "lookup_query", "entity_type"]
    assert obj["additionalProperties"] is False
    assert obj["properties"]["cache_key"]["pattern"] == r"^[a-z0-9]+(?:_[a-z0-9]+)*$"
    assert obj["properties"]["lookup_query"]["maxLength"] == 180
    assert obj["properties"]["entity_type"]["enum"] == [
        "person",
        "character",
        "media",
        "band",
        "brand",
        "microtrend",
        "event",
    ]
    for payload in (_plan(), _lookup(), _clarify()):
        assert validate_decision_against_query(
            json.dumps(payload), "Everyday clothes"
        ).valid


@pytest.mark.parametrize(
    "key",
    [
        "Steve_Mcqueen",
        "steve-mcqueen",
        "_steve",
        "steve_",
        "a__b",
        "a",
        "a" * 81,
        "steve\n",
        "étoile",
    ],
)
def test_lookup_slug_is_strict(key: str) -> None:
    with pytest.raises(ValidationError):
        ExpanderDecision.model_validate(_lookup(cache_key=key))


@pytest.mark.parametrize(
    "fields",
    [
        {"lookup_query": "    "},
        {"lookup_query": "  abc  "},
        {"lookup_query": "x" * 181},
        {"entity_type": "unknown"},
        {"cache_key": 123},
        {"extra": "forbidden"},
    ],
)
def test_lookup_request_rejects_bad_fields(fields: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        ExpanderDecision.model_validate(_lookup(**fields))


@pytest.mark.parametrize(
    "payload",
    [
        {"kind": "plan"},
        {"kind": "lookup"},
        {"kind": "clarify"},
        {**_plan(), "lookup": _lookup()["lookup"]},
        {**_lookup(), "plan": _plan()["plan"]},
        {**_lookup(), "question": "Which style?"},
        {**_clarify(), "lookup": _lookup()["lookup"]},
        {**_clarify(), "plan": _plan()["plan"]},
        {**_clarify(), "question": "    "},
        {**_clarify(), "question": "x" * 351},
    ],
)
def test_envelope_requires_exactly_one_matching_payload(
    payload: dict[str, Any],
) -> None:
    assert not validate_decision_against_query(json.dumps(payload), "An outfit").valid


@pytest.mark.parametrize("allowed", [None, ["Jacket", "Blazer"]])
def test_self_contradictory_category_rejected_without_parsed_exclusion(
    allowed: list[str] | None,
) -> None:
    payload = _plan()
    payload["plan"]["hard_constraints"]["excluded_categories"] = ["Jacket"]
    report = validate_decision_against_query(
        json.dumps(payload), "An outfit", allowed_categories=allowed
    )
    assert "self_contradictory_excluded_category:Jacket" in report.errors


@pytest.mark.parametrize("field", ["description", "materials", "categories"])
def test_free_form_headwear_alias_leaks_are_rejected(field: str) -> None:
    payload = _plan()
    payload["plan"]["hard_constraints"]["excluded_categories"] = ["Hat"]
    payload["plan"]["searches"][0][field] = (
        "Work jacket paired with a cap" if field == "description" else ["Cap"]
    )
    report = validate_decision_against_query(json.dumps(payload), "An outfit")
    assert any(
        e.startswith("self_contradictory_excluded_category:") for e in report.errors
    )


@pytest.mark.parametrize(
    "excluded, leak",
    [
        ("jeans", "denim"),
        ("denim", "jeans"),
        ("logo", "print"),
        ("print", "logos"),
        ("football", "team"),
        ("team", "football"),
        ("leather", "leather"),
        ("wool", "wool"),
        ("chest patch", "chest patch"),
    ],
)
@pytest.mark.parametrize("field", ["description", "materials", "categories"])
def test_self_contradictory_attribute_aliases_rejected(
    excluded: str, leak: str, field: str
) -> None:
    payload = _plan()
    payload["plan"]["hard_constraints"]["excluded_attributes"] = [excluded]
    payload["plan"]["searches"][0][field] = (
        f"Work jacket with a {leak} finish" if field == "description" else [leak]
    )
    report = validate_decision_against_query(json.dumps(payload), "An outfit")
    assert any(
        e.startswith("self_contradictory_excluded_attribute:") for e in report.errors
    )


@pytest.mark.parametrize("term", ["cap", "team", "wool", "chest patch"])
def test_excluded_attributes_use_whole_terms(term: str) -> None:
    payload = _plan()
    payload["plan"]["hard_constraints"]["excluded_attributes"] = [term]
    payload["plan"]["searches"][0]["description"] = (
        "Work jacket with capstone teamwork woolen chest patches"
    )
    report = validate_decision_against_query(json.dumps(payload), "An outfit")
    if term == "wool":
        assert not report.valid
        assert any(
            e.startswith("self_contradictory_excluded_attribute:")
            for e in report.errors
        )
    else:
        assert not any(
            e.startswith("self_contradictory_excluded_attribute:")
            for e in report.errors
        )


@pytest.mark.parametrize(
    "category",
    [
        "Hat",
        "Hat/beanie",
        "Beanie",
        "Cap",
        "Cap/peaked",
        "Hat/brim",
        "Bucket hat",
        "Felt hat",
        "Straw hat",
        "Sunglasses",
        "Eyeglasses",
        "Belt",
        "Scarf",
        "Gloves",
        "Tie",
        "Watch",
        "Wallet",
        "Ring",
        "Bracelet",
        "Necklace",
        "Earring",
        "Bag",
        "Backpack",
        "Cross-body bag",
        "Weekend/Gym bag",
    ],
)
def test_accessories_are_limited_to_accessory_or_item(category: str) -> None:
    payload = _plan()
    branch = payload["plan"]["searches"][0]
    branch["categories"] = [category]
    for role in (
        "outerwear",
        "top",
        "bottom",
        "footwear",
        "full_piece",
        "accessory",
        "item",
    ):
        branch["role"] = role
        report = validate_decision_against_query(json.dumps(payload), "An outfit")
        assert report.valid is (role in {"accessory", "item"}), report.errors


@pytest.mark.parametrize(
    "category",
    [
        "T-shirt",
        "Shirt",
        "Polo shirt",
        "Sweater",
        "Hoodie",
        "Cardigan",
        "Top",
        "Vest top",
    ],
)
def test_top_categories_cannot_be_bottom_footwear_or_accessory(category: str) -> None:
    payload = _plan()
    payload["plan"]["searches"][0]["categories"] = [category]
    for role in ("top", "item", "bottom", "footwear", "accessory"):
        payload["plan"]["searches"][0]["role"] = role
        assert validate_decision_against_query(
            json.dumps(payload), "An outfit"
        ).valid is (role in {"top", "item"})


def test_pass_two_forbids_lookup() -> None:
    raw = json.dumps(_lookup())
    assert validate_decision_against_query(raw, "Steve McQueen").valid
    report = validate_decision_against_query(
        raw, "Steve McQueen", has_retrieved_context=True
    )
    assert not report.valid
    assert report.errors == ("lookup_forbidden_with_retrieved_context",)


def test_v2_user_message_is_deterministic_and_preserves_context_sentinels() -> None:
    assert format_v2_user_message(
        "  Ropa\n diaria ",
        ["Shirt", "Jacket", "Shirt"],
        retrieved_context="  Cotton\n jacket  ",
        user_taste_summary="  Relaxed\t shapes ",
    ) == (
        "Query: Ropa diaria\nAllowed categories: [Jacket, Shirt]\n"
        "Retrieved context: Cotton jacket\nUser taste profile: Relaxed shapes"
    )
    empty = format_v2_user_message(
        "Outfit", retrieved_context=" \n", user_taste_summary=""
    )
    assert "free-form English garment category names" in empty
    assert empty.endswith("Retrieved context: none\nUser taste profile: none")
    assert "Retrieved context: NO_RESULTS" in format_v2_user_message(
        "Outfit", retrieved_context="NO_RESULTS"
    )
    for instruction in (
        "cayetano",
        "pijo",
        "malasaña",
        "gorpcore",
        "old money",
        "NO_RESULTS",
        "snake_case",
        "Never return lookup",
        "cuero/piel -> leather",
        "Numeric",
    ):
        assert instruction.casefold() in EXPANDER_V2_SYSTEM_PROMPT.casefold()


def test_cache_crud_namespaces_and_persistence(tmp_path: Path) -> None:
    path = tmp_path / "styles.sqlite"
    with StyleCache(path) as cache:
        assert cache.get("unknown") is None
        assert cache.stats() == {"entries": 0, "hits": 0}
        entry = cache.put(
            "Steve McQueen",
            retrieved_context="Cotton racing jacket",
            lookup_query="Steve McQueen fashion",
            namespace="dev",
        )
        assert entry.cache_key == "steve_mcqueen" and entry.hits == 0
        assert entry.lookup_query == "Steve McQueen fashion" and entry.source == "web"
        assert entry.entity_type == "person" and entry.created_at
        assert cache.get("steve_mcqueen") is None
        cache.put(
            "steve_mcqueen", retrieved_context="Isolated evidence", namespace="test"
        )
        hit = cache.get("Steve McQueen", namespace="dev")
        assert hit is not None and hit.hits == 1
        assert cache.list_entries(namespace="dev") == [hit]
        assert cache.list_entries(namespace="dev", limit=0) == []
        assert cache.stats(namespace="dev") == {"entries": 1, "hits": 1}
        assert cache.stats() == {"entries": 2, "hits": 1}
    with StyleCache(path) as cache:
        hit = cache.get("steve_mcqueen", namespace="dev")
        assert hit is not None and hit.hits == 2
        updated = cache.put(
            "steve_mcqueen",
            retrieved_context="New evidence",
            namespace="dev",
            source="curated",
        )
        assert updated.source == "curated" and updated.hits == 0
        assert cache.delete("steve_mcqueen", namespace="dev")
        assert not cache.delete("steve_mcqueen", namespace="dev")
        assert cache.stats(namespace="test") == {"entries": 1, "hits": 0}


def test_cache_hit_increment_is_atomic() -> None:
    with StyleCache() as cache:
        cache.put("steve_mcqueen", retrieved_context="Jacket")
        with ThreadPoolExecutor(max_workers=4) as pool:
            entries = list(pool.map(lambda _: cache.get("steve_mcqueen"), range(32)))
        assert sorted(entry.hits for entry in entries if entry is not None) == list(
            range(1, 33)
        )
        assert cache.stats()["hits"] == 32


def test_cache_key_normalization_and_invalid_controls() -> None:
    assert StyleCache.normalize_key("  José  McQueen-Sr. ") == "jose_mcqueen_sr"
    for key in ("", "___", "a", "x" * 81):
        with pytest.raises(ValueError):
            StyleCache.normalize_key(key)
    with StyleCache() as cache:
        with pytest.raises(ValueError):
            cache.put("valid_key", retrieved_context="Evidence", namespace=" ")
        with pytest.raises(ValueError):
            cache.list_entries(limit=-1)


@pytest.mark.parametrize(
    "raw, valid",
    [(json.dumps(_plan()), True), ("not JSON", False), (json.dumps(_clarify()), True)],
)
def test_orchestrator_one_pass_and_invalid_output_do_not_lookup(
    raw: str, valid: bool
) -> None:
    messages: list[str] = []

    def infer(message: str) -> str:
        messages.append(message)
        return raw

    def web(_lookup: LookupRequest) -> str:
        pytest.fail("No lookup is allowed for this decision")

    result = ExpanderOrchestrator(infer, web_lookup_fn=web).run(
        "An outfit", user_taste_summary="Relaxed shapes"
    )
    assert result.passes == len(messages) == 1
    assert result.validation_report.valid is valid
    assert not result.cache_hit and not result.lookup_executed
    assert result.cache_key is None and result.retrieved_context is None
    assert "User taste profile: Relaxed shapes" in messages[0]


@pytest.mark.parametrize("cached", [False, True])
def test_orchestrator_two_pass_cache_hit_or_miss(cached: bool) -> None:
    messages: list[str] = []
    lookups: list[LookupRequest] = []

    def infer(message: str) -> str:
        messages.append(message)
        return json.dumps(_lookup() if len(messages) == 1 else _plan())

    def web(lookup: LookupRequest) -> str:
        lookups.append(lookup)
        return "Structured cotton jacket"

    with StyleCache() as cache:
        if cached:
            cache.put(
                "steve_mcqueen",
                retrieved_context="Structured cotton jacket",
                namespace="research",
            )
        result = ExpanderOrchestrator(infer, cache, web, "research").run(
            "Outfit inspired by Steve McQueen",
            allowed_categories=["Jacket"],
            user_taste_summary="Relaxed",
        )
        assert result.validation_report.valid
        assert result.decision is not None and result.decision.kind == "plan"
        assert result.passes == len(messages) == 2 and result.cache_hit is cached
        assert result.lookup_executed is (not cached) and len(lookups) == int(
            not cached
        )
        assert (
            result.cache_key == "steve_mcqueen"
            and result.retrieved_context == "Structured cotton jacket"
        )
        assert "Retrieved context: none" in messages[0]
        assert "Retrieved context: Structured cotton jacket" in messages[1]
        assert all(
            "User taste profile: Relaxed" in msg
            and "Allowed categories: [Jacket]" in msg
            for msg in messages
        )
        assert cache.get("steve_mcqueen") is None
        assert cache.list_entries(namespace="research")[0].hits == int(cached)


@pytest.mark.parametrize("web_result", [None, "", "  "])
def test_orchestrator_no_results_yields_clarification(web_result: str | None) -> None:
    def infer(message: str) -> str:
        return json.dumps(
            _clarify() if "Retrieved context: NO_RESULTS" in message else _lookup()
        )

    with StyleCache() as cache:
        result = ExpanderOrchestrator(infer, cache, lambda _: web_result).run(
            "Steve McQueen outfit"
        )
        assert result.passes == 2 and result.lookup_executed
        assert result.retrieved_context == "NO_RESULTS"
        assert result.decision is not None and result.decision.kind == "clarify"
        assert result.validation_report.valid
        assert cache.list_entries()[0].retrieved_context == "NO_RESULTS"


def test_orchestrator_no_web_adapter_and_second_lookup_ban() -> None:
    result = ExpanderOrchestrator(lambda _: json.dumps(_lookup())).run(
        "Steve McQueen outfit"
    )
    assert result.passes == 2 and not result.lookup_executed
    assert result.retrieved_context == "NO_RESULTS"
    assert result.validation_report.errors == (
        "lookup_forbidden_with_retrieved_context",
        "clarify_required_with_no_results",
    )


def test_orchestrator_lookup_errors_propagate_without_writing_cache() -> None:
    def web(_lookup: LookupRequest) -> str:
        raise RuntimeError("network unavailable")

    with StyleCache() as cache:
        with pytest.raises(RuntimeError, match="network unavailable"):
            ExpanderOrchestrator(lambda _: json.dumps(_lookup()), cache, web).run(
                "Steve McQueen outfit"
            )
        assert cache.stats()["entries"] == 0


def test_v2_evaluator_routing_and_strict_metrics_with_intentional_failures() -> None:
    cases = [
        _case(
            f"case-{idx}",
            expected,
            expected_lookup_tokens=["Steve", "McQueen"],
            expected_entity_types=["person"],
        )
        for idx, expected in enumerate(["plan"] * 3 + ["lookup"] * 3 + ["clarify"] * 3)
    ]
    contradiction = _plan()
    contradiction["plan"]["hard_constraints"]["excluded_categories"] = ["Jacket"]
    payloads = [
        _plan(),
        _lookup(),
        contradiction,
        _lookup(),
        _plan(),
        _lookup(
            cache_key="another_band",
            lookup_query="Another band clothing",
            entity_type="band",
        ),
        _clarify(),
        _plan(),
        None,
    ]
    predictions = {
        case["id"]: {"raw_output": json.dumps(payload) if payload else "bad json"}
        for case, payload in zip(cases, payloads, strict=True)
    }
    report = eval_mod._evaluate_subset(cases, predictions, fake=False)
    summary = report["summary"]
    assert summary["schema_valid_rate"] == 8 / 9
    assert summary["kind_accuracy"] == 5 / 9
    assert summary["strict_benchmark_pass_rate"] == 3 / 9
    assert summary["lookup_quality_rate"] == 1 / 3
    assert summary["metric_counts"]["strict_benchmark_pass_rate"] == {
        "numerator": 3,
        "denominator": 9,
    }
    assert summary["metric_counts"]["lookup_quality_rate"] == {
        "numerator": 1,
        "denominator": 3,
    }
    assert summary["routing_confusion_matrix"] == {
        "plan": {"plan": 2, "lookup": 1, "clarify": 0, "invalid": 0},
        "lookup": {"plan": 1, "lookup": 2, "clarify": 0, "invalid": 0},
        "clarify": {"plan": 1, "lookup": 0, "clarify": 1, "invalid": 1},
    }
    assert summary["routing_per_class"]["plan"] == {
        "precision": 0.5,
        "recall": 2 / 3,
        "f1": pytest.approx(4 / 7),
        "support": 3,
    }
    assert summary["routing_macro_f1"] == pytest.approx((4 / 7 + 2 / 3 + 0.5) / 3)
    assert summary["hallucination_rate"] == 2 / 6
    assert summary["unnecessary_lookup_rate"] == 1 / 3
    assert summary["metric_counts"]["hallucination_rate"] == {
        "numerator": 2,
        "denominator": 6,
    }
    assert [row["lookup_ok"] for row in report["cases"]] == [None] * 3 + [
        True,
        False,
        False,
    ] + [None] * 3


@pytest.mark.parametrize(
    "field, value",
    [
        ("expected_budget_max", 80.0),
        ("expected_excluded_categories", ["Blazer"]),
        ("expected_excluded_attributes", ["logo"]),
        ("expected_materials", ["linen"]),
    ],
)
def test_strict_metric_includes_benchmark_constraints_even_if_query_parser_does_not(
    field: str,
    value: Any,
) -> None:
    case = _case(**{field: value})
    summary = eval_mod._evaluate_subset(
        [case], {case["id"]: {"raw_output": json.dumps(_plan())}}, fake=False
    )["summary"]
    assert summary["valid_overall_rate"] == 1.0
    assert summary["strict_benchmark_pass_rate"] == 0.0


@pytest.mark.parametrize("field", ["lookup_query", "cache_key"])
def test_lookup_tokens_must_match_query_itself(field: str) -> None:
    payload = _lookup(
        lookup_query="Specific clothing evidence", cache_key="external_person"
    )
    payload["lookup"][field] = (
        "steve_mcqueen" if field == "cache_key" else "Steve McQueen outfit evidence"
    )
    case = _case(
        expected_kind="lookup",
        expected_lookup_tokens=["STEVE", "McQUEEN"],
        expected_entity_types=[],
    )
    report = eval_mod._evaluate_subset(
        [case], {case["id"]: {"raw_output": json.dumps(payload)}}, fake=False
    )
    assert report["cases"][0]["lookup_ok"] is (field == "lookup_query")
    assert report["summary"]["strict_benchmark_pass_rate"] == float(
        field == "lookup_query"
    )
    case["retrieved_context"] = "NO_RESULTS"
    report = eval_mod._evaluate_subset(
        [case], {case["id"]: {"raw_output": json.dumps(payload)}}, fake=False
    )
    assert report["cases"][0]["errors"] == [
        "lookup_forbidden_with_retrieved_context",
        "clarify_required_with_no_results",
    ]
    assert report["summary"]["strict_benchmark_pass_rate"] == 0.0


def test_evaluator_non_applicable_denominators_and_macro_support() -> None:
    case = _case()
    summary = eval_mod._evaluate_subset(
        [case], {case["id"]: {"raw_output": json.dumps(_plan())}}, fake=False
    )["summary"]
    assert (
        summary["hallucination_rate"] is None and summary["lookup_quality_rate"] is None
    )
    assert summary["routing_macro_f1"] == 1.0
    assert summary["routing_per_class"]["lookup"]["support"] == 0
    empty = eval_mod._evaluate_subset([], {}, fake=False)["summary"]
    assert (
        empty["routing_macro_f1"] is None and empty["unnecessary_lookup_rate"] is None
    )
    assert empty["metric_counts"]["strict_benchmark_pass_rate"]["denominator"] == 0


def test_evaluator_v2_fake_cli_and_v1_backward_compatibility(tmp_path: Path) -> None:
    cases = [
        _case("direct", query="An everyday jacket"),
        _case(
            "lookup",
            "lookup",
            query="Steve McQueen outfit",
            expected_lookup_tokens=["Steve", "McQueen"],
            expected_entity_types=["person"],
        ),
        _case("unknown", "clarify", query="Velmora stitchwave"),
    ]
    benchmark = tmp_path / "v2.json"
    benchmark.write_text(json.dumps({"benchmark_id": "v2-fixture", "cases": cases}))
    output = tmp_path / "metrics.json"
    process = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/evaluate_expander.py"),
            "--benchmark",
            str(benchmark),
            "--output",
            str(output),
            "--split",
            "all",
            "--fake",
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert process.returncode == 0, process.stderr
    report = json.loads(output.read_text())
    assert report["summary"]["strict_benchmark_pass_rate"] == 1.0
    assert report["summary"]["lookup_quality_rate"] == 1.0
    assert report["summary"]["routing_macro_f1"] == 1.0
    v1 = eval_mod.evaluate_benchmark(
        benchmark_path=eval_mod.DEFAULT_BENCHMARK,
        predictions_path=None,
        output_path=tmp_path / "v1.json",
        split="all",
        fake=True,
    )
    assert v1["summary"]["n"] == 30
    assert v1["summary"]["valid_overall_rate"] == 1.0
    assert v1["summary"]["strict_benchmark_pass_rate"] == 1.0
    assert v1["summary"]["lookup_quality_rate"] is None


@pytest.mark.parametrize("preserve", [False, True])
def test_orchestrator_revalidates_original_constraints_after_lookup(
    preserve: bool,
) -> None:
    messages: list[str] = []
    plan = _plan()
    if preserve:
        plan["plan"]["hard_constraints"].update(
            budget={"min_amount": None, "max_amount": 80.0, "currency": "EUR"},
            excluded_categories=["Blazer"],
            excluded_attributes=["logo"],
        )

    def infer(message: str) -> str:
        messages.append(message)
        return json.dumps(_lookup() if len(messages) == 1 else plan)

    query = "Steve McQueen outfit under €80, no blazer and no logos"
    result = ExpanderOrchestrator(infer, web_lookup_fn=lambda _: "Cotton jacket").run(
        query
    )
    assert result.passes == 2
    assert all(f"Query: {query}\n" in message for message in messages)
    assert result.validation_report.valid is preserve
    if not preserve:
        assert "budget_max_not_preserved:80.0" in result.validation_report.errors
        assert any(
            e.startswith("excluded_category_violation:")
            for e in result.validation_report.errors
        )
        assert any(
            e.startswith("excluded_attribute_violation:")
            for e in result.validation_report.errors
        )


def test_cultural_glossary_v1_integrity_and_spanish_coverage() -> None:
    cards = load_cultural_glossary()
    assert len(cards) == 80
    es_cards = [card for card in cards if card.region == "es"]
    global_cards = [card for card in cards if card.region == "global"]
    assert len(es_cards) == 30
    assert len(global_cards) == 50

    by_id = glossary_by_id(cards)
    for style_id in ("cayetano", "malasana", "pijo", "ibicenco"):
        assert style_id in by_id
        assert by_id[style_id].region == "es"
        assert by_id[style_id].anchor_garments
        assert by_id[style_id].materials


def test_benchmark_v2_isolation_against_seed_bank_and_v1_m1() -> None:
    bench_v2_path = ROOT / "configs/evaluation/studies/open-expander-benchmark-v2.json"
    bench_v2 = json.loads(bench_v2_path.read_text(encoding="utf-8"))
    cases = bench_v2["cases"]
    assert len(cases) == 60
    dev_cases = [c for c in cases if c["split"] == "dev"]
    test_cases = [c for c in cases if c["split"] == "test"]
    assert len(dev_cases) == 30
    assert len(test_cases) == 30

    dev_families = {c["family_id"] for c in dev_cases}
    test_families = {c["family_id"] for c in test_cases}
    assert dev_families.isdisjoint(test_families)

    v1_queries = set(
        seeds_v2_mod.load_forbidden_queries((seeds_v2_mod.DEFAULT_BENCHMARK_V1,))
    )
    m1_queries = set(
        seeds_v2_mod.load_forbidden_queries((seeds_v2_mod.DEFAULT_M1_CASES,))
    )
    v2_queries = {normalize_for_dedup(c["query"]) for c in cases}
    assert len(v2_queries) == 60
    assert v2_queries.isdisjoint({normalize_for_dedup(q) for q in v1_queries})
    assert v2_queries.isdisjoint({normalize_for_dedup(q) for q in m1_queries})

    heldout_families = set(seeds_v2_mod.load_heldout_families(bench_v2_path))
    seeds = generate_v2_seed_queries(
        target_count=1000,
        seed=2026,
        forbidden_queries=tuple(
            seeds_v2_mod.load_forbidden_queries(
                (
                    seeds_v2_mod.DEFAULT_BENCHMARK_V1,
                    bench_v2_path,
                    seeds_v2_mod.DEFAULT_M1_CASES,
                )
            )
        ),
        forbidden_families=tuple(sorted(heldout_families)),
    )
    seed_queries = {normalize_for_dedup(s.query) for s in seeds}
    assert seed_queries.isdisjoint(v2_queries)
    assert {s.family_id for s in seeds}.isdisjoint(heldout_families)


def test_distill_teacher_messages_and_think_extraction() -> None:
    cultural_row = {
        "slice": "core_cultural_es_global",
        "query": "Look cayetano menos de 90 €",
        "allowed_categories": list(HM_MENSWEAR_CATEGORIES),
        "retrieved_context": None,
        "user_taste_summary": None,
        "teacher_glossary_hint": "Style 'cayetano': navy quilted waistcoat, oxford shirt, chinos",
    }
    cultural_msgs = distill_v2_mod.build_teacher_messages(cultural_row)
    assert "Teacher-only cultural reference" in cultural_msgs[0]["content"]
    assert "navy quilted waistcoat" in cultural_msgs[0]["content"]
    assert "navy quilted waistcoat" not in cultural_msgs[1]["content"]

    direct_row = {**cultural_row, "slice": "direct_attributes_es_en"}
    direct_msgs = distill_v2_mod.build_teacher_messages(direct_row)
    assert "Teacher-only cultural reference" not in direct_msgs[0]["content"]

    cleaned = distill_v2_mod.extract_json_content(
        '<think>internal thought</think>\n```json\n{"kind": "clarify"}\n```'
    )
    assert cleaned == '{"kind": "clarify"}'
    with pytest.raises(ValueError, match="Unclosed"):
        distill_v2_mod.extract_json_content("<think>unterminated")


def test_train_chatml_assistant_only_masking_and_overflow() -> None:
    tokenize_fn = train_v2_mod.make_offline_tokenize_fn()
    messages = [
        {"role": "system", "content": EXPANDER_V2_SYSTEM_PROMPT},
        {"role": "user", "content": format_v2_user_message("Look cayetano < 90 €")},
        {"role": "assistant", "content": json.dumps(_clarify())},
    ]
    sample = train_v2_mod.tokenize_chatml_for_assistant_sft(
        messages, tokenize_fn=tokenize_fn, max_seq_length=2048
    )
    assert sample.prompt_len > 0 and sample.assistant_len > 0
    assert len(sample.input_ids) == sample.prompt_len + sample.assistant_len
    assert all(lbl == -100 for lbl in sample.labels[: sample.prompt_len])
    assert sample.labels[sample.prompt_len :] == sample.input_ids[sample.prompt_len :]

    with pytest.raises(ValueError, match="<think>"):
        train_v2_mod.tokenize_chatml_for_assistant_sft(
            [
                messages[0],
                messages[1],
                {"role": "assistant", "content": "<think>x</think>{}"},
            ],
            tokenize_fn=tokenize_fn,
        )

    with pytest.raises(ValueError, match="exceeds max_seq_length"):
        train_v2_mod.tokenize_chatml_for_assistant_sft(
            messages, tokenize_fn=tokenize_fn, max_seq_length=20
        )


def test_full_v2_offline_pipeline_smoke(tmp_path: Path) -> None:
    seeds_dir = tmp_path / "seeds"
    seed_manifest = seeds_v2_mod.build_v2_seeds(
        output_dir=seeds_dir, target_count=120, seed=7
    )
    assert seed_manifest["count"] == 120
    assert seed_manifest["leakage_count"] == 0
    assert seed_manifest["heldout_family_overlap_count"] == 0

    distill_dir = tmp_path / "teacher"
    distill_summary = distill_v2_mod.run_distillation_v2(
        seeds_path=seeds_dir / "seeds.jsonl",
        output_dir=distill_dir,
        fake=True,
    )
    assert distill_summary["accepted_total"] == 120
    assert distill_summary["rejected_total"] == 0

    sft_dir = tmp_path / "sft"
    sft_manifest = prep_v2_mod.prepare_sft_v2_splits(
        accepted_path=distill_dir / "accepted.jsonl",
        output_dir=sft_dir,
        val_ratio=0.15,
        seed=7,
        allow_fake_teacher=True,
    )
    assert sft_manifest["family_overlap_count"] == 0
    assert sft_manifest["contrastive_pair_overlap_count"] == 0
    assert sft_manifest["glossary_hint_leakage_count"] == 0
    assert sft_manifest["train_count"] + sft_manifest["val_count"] == 120

    # Ensure no teacher_glossary_hint from accepted rows leaked into student prompts.
    accepted_hints = [
        json.loads(line).get("teacher_glossary_hint")
        for line in (distill_dir / "accepted.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    clean_hints = {
        " ".join(h.split()).casefold()
        for h in accepted_hints
        if isinstance(h, str) and h.strip()
    }
    for split_name in ("train.jsonl", "val.jsonl"):
        for line in (sft_dir / split_name).read_text(encoding="utf-8").splitlines():
            obj = json.loads(line)
            sys_txt = obj["messages"][0]["content"].casefold()
            usr_txt = obj["messages"][1]["content"].casefold()
            assert "teacher-only cultural reference" not in sys_txt
            assert all(hint not in usr_txt for hint in clean_hints)

    eval_report = eval_mod.evaluate_benchmark(
        benchmark_path=seeds_v2_mod.DEFAULT_BENCHMARK_V2,
        predictions_path=None,
        output_path=tmp_path / "eval-v2-fake.json",
        split="all",
        fake=True,
    )
    assert eval_report["summary"]["n"] == 60
    assert eval_report["summary"]["strict_benchmark_pass_rate"] == 1.0
    assert eval_report["summary"]["routing_macro_f1"] == 1.0
    assert eval_report["summary"]["hallucination_rate"] == 0.0

    train_dir = tmp_path / "train-dry"
    train_manifest = train_v2_mod.run_training_v2(
        model_id="Qwen/Qwen3-0.6B",
        data_dir=sft_dir,
        output_dir=train_dir,
        dry_run=True,
    )
    assert train_manifest["dry_run"] is True
    assert train_manifest["all_prompts_masked"] is True
    assert train_manifest["gguf_plan"]["clone_cmd"][:4] == [
        "git",
        "clone",
        "--depth",
        "1",
    ]
    assert "sparse" not in " ".join(train_manifest["gguf_plan"]["clone_cmd"])


@pytest.mark.parametrize(
    "separator",
    [
        "pero",
        "but",
        "aunque",
        "although",
        "however",
        "excepto",
        "salvo",
        "except",
        ",",
        ";",
        ".",
        "!",
        "?",
    ],
)
def test_negation_stops_before_positive_material_clause(separator: str) -> None:
    parsed = extract_constraints(f"sin lana {separator} con una chaqueta de cuero")
    assert parsed.excluded_terms == ("wool",)
    assert parsed.required_materials == ("leather",)
    assert parsed.required_types == ("Jacket",)


@pytest.mark.parametrize(
    "phrase",
    [
        "con tope de",
        "tope de",
        "por debajo de",
        "No more than",
        "Not more than",
        "no más de",
    ],
)
def test_maximum_price_has_precedence_over_embedded_minimum(phrase: str) -> None:
    price = extract_constraints(f"{phrase} 100 euros").price
    assert price is not None and price.max_eur == 100.0 and price.min_eur is None
    ranged = extract_constraints(f"over 25 euros, {phrase} 100 euros").price
    assert ranged is not None and ranged.min_eur == 25.0 and ranged.max_eur == 100.0


@pytest.mark.parametrize(
    "phrase",
    [
        "Japanese Americana",
        "vintage Americana",
        "vintage denim Americana",
        "classic Americana",
        "heritage Americana",
        "retro Americana",
        "modern Americana",
        "western Americana",
        "Americana style",
        "Americana workwear",
        "Americana aesthetic",
        "Americana menswear",
        "Americana heritage",
        "Americana look",
        "Americana fashion",
        "Americana inspired",
    ],
)
def test_cultural_americana_does_not_require_a_blazer(phrase: str) -> None:
    assert extract_constraints(f"{phrase} jacket under 120 euros").required_types == (
        "Jacket",
    )
    assert extract_constraints("sin americana").excluded_types == ("Blazer",)
    assert extract_constraints("americana azul").required_types == ("Blazer",)


@pytest.mark.parametrize(
    "phrase",
    [
        "football shirt",
        "football shirts",
        "team shirts",
        "soccer jersey",
        "soccer jerseys",
        "camisetas del equipo",
        "camisetas de futbol",
    ],
)
def test_plural_football_exclusions(phrase: str) -> None:
    assert extract_constraints(f"without {phrase}").excluded_terms == (
        "football",
        "team",
    )


@pytest.mark.parametrize("mutation", ["missing", "extra"])
def test_v2_envelope_keys_fail_before_pydantic(mutation: str) -> None:
    payload = _plan()
    if mutation == "missing":
        payload.pop("lookup")
    else:
        payload["unexpected"] = None
    report = validate_decision_against_query(
        json.dumps(payload), "An outfit", contract_version="v2"
    )
    assert report.decision is None and report.errors[0].startswith(
        "schema:v2_envelope_keys:"
    )
    if mutation == "missing":
        assert validate_decision_against_query(
            json.dumps(payload), "An outfit", contract_version="v1"
        ).valid


@pytest.mark.parametrize(
    "state, factory, valid",
    [
        ("none", _lookup, True),
        ("evidence", _lookup, False),
        ("no_results", _lookup, False),
        ("no_results", _plan, False),
        ("no_results", _clarify, True),
        ("evidence", _plan, True),
    ],
)
def test_grounding_state_controls_routing(
    state: Any, factory: Any, valid: bool
) -> None:
    report = validate_decision_against_query(
        json.dumps(factory()), "An outfit", contract_version="v2", grounding_state=state
    )
    assert report.valid is valid
    if state == "no_results" and factory is not _clarify:
        assert "clarify_required_with_no_results" in report.errors
    # Explicit state takes precedence over the legacy boolean.
    assert validate_decision_against_query(
        json.dumps(_lookup()),
        "An outfit",
        has_retrieved_context=True,
        grounding_state="none",
    ).valid


@pytest.mark.parametrize("allowed", [None, list(HM_MENSWEAR_CATEGORIES)])
@pytest.mark.parametrize(
    "excluded, noun",
    [
        ("Hat/beanie", "cap"),
        ("Boots", "bootie"),
        ("Blazer", "blazer"),
        ("Tie", "tie"),
        ("Sneakers", "trainer"),
        ("Hoodie", "hoodie"),
        ("Outdoor Waistcoat", "gilet"),
        ("Trousers", "trouser"),
        ("Shirt", "shirt"),
        ("Coat", "coat"),
        ("Jacket", "jacket"),
        ("Sweater", "sweater"),
        ("Cardigan", "cardigan"),
        ("Loafers", "loafer"),
        ("Sandals", "sandal"),
    ],
)
@pytest.mark.parametrize("field", ["description", "materials"])
def test_excluded_categories_cannot_hide_inside_branch_text(
    allowed: Any, excluded: str, noun: str, field: str
) -> None:
    payload = _plan()
    payload["plan"]["hard_constraints"]["excluded_categories"] = [excluded]
    payload["plan"]["searches"][0][field] = (
        f"A textured cotton layer with {noun} details"
        if field == "description"
        else [noun]
    )
    report = validate_decision_against_query(
        json.dumps(payload),
        "An outfit",
        allowed_categories=allowed,
        contract_version="v2",
    )
    assert any(
        err.startswith("self_contradictory_excluded_category:") for err in report.errors
    )


def test_excluded_sneakers_reject_free_form_trainers() -> None:
    payload = _plan()
    payload["plan"]["hard_constraints"]["excluded_categories"] = ["Sneakers"]
    payload["plan"]["searches"][0].update(
        categories=["Trainers"],
        role="footwear",
        description="Structured cotton footwear with textured soles",
    )
    assert not validate_decision_against_query(json.dumps(payload), "An outfit").valid


@pytest.mark.parametrize(
    "required, excluded",
    [
        ("leather", "leather"),
        ("wool", "merino"),
        ("cashmere", "wool"),
        ("denim", "jeans"),
    ],
)
def test_required_material_cannot_conflict_with_exclusions(
    required: str, excluded: str
) -> None:
    payload = _plan()
    payload["plan"]["hard_constraints"].update(
        required_materials=[required], excluded_attributes=[excluded]
    )
    report = validate_decision_against_query(
        json.dumps(payload), "An outfit", contract_version="v2"
    )
    assert "conflicting_required_excluded_materials" in report.errors


@pytest.mark.parametrize(
    "query, required, materials, valid",
    [
        ("A leather jacket", ["leather"], ["cotton"], False),
        ("An outfit", ["leather"], ["cotton"], False),
        ("A wool jacket", ["wool"], ["merino"], True),
        ("A wool jacket", [], ["cashmere"], True),
    ],
)
def test_required_material_must_occur_in_searches(
    query: str, required: list[str], materials: list[str], valid: bool
) -> None:
    payload = _plan()
    payload["plan"]["hard_constraints"]["required_materials"] = required
    payload["plan"]["searches"][0]["materials"] = materials
    report = validate_decision_against_query(
        json.dumps(payload), query, contract_version="v2"
    )
    assert report.valid is valid
    if not valid:
        assert "required_material_missing_in_searches:leather" in report.errors


def test_catalog_role_mapping_is_exhaustive_and_strict() -> None:
    contract = importlib.import_module("styleos.expander.contract")
    from styleos.expander import GENERAL_ECOMMERCE_CATEGORIES

    all_categories = set(HM_MENSWEAR_CATEGORIES) | set(GENERAL_ECOMMERCE_CATEGORIES)
    assert all(
        category.casefold() in contract._ROLE_BY_CATEGORY for category in all_categories
    )
    for category in (
        "Jacket",
        "Coat",
        "Blazer",
        "Tailored Waistcoat",
        "Outdoor Waistcoat",
    ):
        assert contract._role_category_compatible("outerwear", category)
        assert all(
            not contract._role_category_compatible(role, category)
            for role in ("top", "bottom", "accessory", "footwear", "full_piece")
        )
    for category in (
        "T-shirt",
        "Shirt",
        "Polo shirt",
        "Sweater",
        "Hoodie",
        "Top",
        "Vest top",
    ):
        assert contract._role_category_compatible("top", category)
        assert not contract._role_category_compatible("outerwear", category)
        assert not contract._role_category_compatible("full_piece", category)
    for category in ("Overshirt", "Cardigan"):
        assert contract._role_category_compatible("top", category)
        assert contract._role_category_compatible("outerwear", category)
        assert not contract._role_category_compatible("full_piece", category)
    assert all(
        contract._role_category_compatible("item", category)
        for category in all_categories
    )
    assert contract._role_category_compatible("full_piece", "Kaftan")


def test_negative_cache_ttl_and_positive_cache_persistence(tmp_path: Path) -> None:
    from datetime import datetime

    with StyleCache(tmp_path / "cache.sqlite", negative_ttl_seconds=60) as cache:
        negative = cache.put("missing_entity", retrieved_context=" no_results ")
        created = datetime.fromisoformat(negative.created_at).timestamp()
        assert cache.get("missing_entity", now=created + 60) is not None
        assert cache.get("missing_entity", now=created + 61) is None
        assert cache.list_entries() == []
        positive = cache.put("known_entity", retrieved_context="Cotton work jacket")
        assert cache.get("known_entity", now=created + 1000000) is not None
    with StyleCache(tmp_path / "cache.sqlite", negative_ttl_seconds=None) as cache:
        cache.put("missing_entity", retrieved_context="NO_RESULTS")
        assert cache.get("missing_entity", now=created + 1000000) is not None
        assert cache.get(positive.cache_key) is not None


def test_missing_web_adapter_never_persists_negative_context() -> None:
    with StyleCache() as cache:
        result = ExpanderOrchestrator(
            lambda message: json.dumps(
                _clarify() if "NO_RESULTS" in message else _lookup()
            ),
            cache,
        ).run("Steve McQueen outfit")
        assert result.validation_report.valid and cache.stats()["entries"] == 0


@pytest.mark.parametrize(
    "query, expected",
    [
        ("Steve McQueen biography", False),
        ("Steve McQueen estilo", True),
        ("Steve McQueen ESTÉTICA", True),
        ("Another person outfit", False),
    ],
)
def test_lookup_quality_requires_entity_and_fashion_cue(
    query: str, expected: bool
) -> None:
    case = _case(
        expected_kind="lookup",
        expected_lookup_tokens=["Steve", "McQueen"],
        expected_entity_types=["person"],
    )
    report = eval_mod._evaluate_subset(
        [case],
        {case["id"]: {"raw_output": json.dumps(_lookup(lookup_query=query))}},
        fake=False,
    )
    assert report["cases"][0]["lookup_ok"] is expected


def test_cue_nonzero_metric_reports_its_own_denominator() -> None:
    cases = [
        _case("hit", expected_cues=["cotton", "navy"]),
        _case("miss", expected_cues=["navy"]),
        _case("na"),
    ]
    predictions = {case["id"]: {"raw_output": json.dumps(_plan())} for case in cases}
    summary = eval_mod._evaluate_subset(cases, predictions, fake=False)["summary"]
    assert summary["cue_nonzero_rate"] == 0.5
    assert summary["mean_cue_hit_rate"] == 0.25
    assert summary["metric_counts"]["cue_nonzero_rate"] == {
        "numerator": 1,
        "denominator": 2,
    }


def test_v2_benchmark_schema_marker_enforces_full_envelope(tmp_path: Path) -> None:
    case = _case()
    benchmark = tmp_path / "bench.json"
    benchmark.write_text(
        json.dumps({"schema_version": "2", "benchmark_id": "fixture", "cases": [case]})
    )
    payload = _plan()
    payload.pop("lookup")
    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text(
        json.dumps({"id": case["id"], "raw_output": json.dumps(payload)}) + "\n"
    )
    report = eval_mod.evaluate_benchmark(
        benchmark_path=benchmark,
        predictions_path=predictions,
        output_path=tmp_path / "metrics.json",
        split="all",
    )
    assert report["summary"]["schema_valid_rate"] == 0.0


def _accepted_row(index: int = 0, **overrides: Any) -> dict[str, Any]:
    return {
        "seed_id": f"fixture-{index}",
        "family_id": f"fixture_family_{index}",
        "canonical_entity_id": f"fixture_entity_{index}",
        "teacher_model": "open-teacher",
        "query": f"An unusual everyday outfit variant {index}",
        "expected_kind": "plan",
        "assistant_json": json.dumps(_plan()),
        "slice": "direct_attributes_es_en",
        "taxonomy_mode": "open",
        "language": "en",
        **overrides,
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


@pytest.mark.parametrize("allow", [False, True])
def test_fake_teacher_rows_require_explicit_dataset_opt_in(
    tmp_path: Path, allow: bool
) -> None:
    path = _write_jsonl(
        tmp_path / "accepted.jsonl",
        [_accepted_row(i, teacher_model="fake-simulator") for i in range(4)],
    )
    kwargs = {
        "accepted_path": path,
        "output_dir": tmp_path / "sft",
        "allow_fake_teacher": allow,
    }
    if not allow:
        with pytest.raises(ValueError, match="fake-simulator"):
            prep_v2_mod.prepare_sft_v2_splits(**kwargs)
    else:
        assert prep_v2_mod.prepare_sft_v2_splits(**kwargs)["train_count"] > 0


@pytest.mark.parametrize("field", ["family_id", "canonical_entity_id"])
def test_dataset_rejects_namespaced_heldout_entities(
    tmp_path: Path, field: str
) -> None:
    benchmark = json.loads(seeds_v2_mod.DEFAULT_BENCHMARK_V2.read_text())
    heldout = seeds_v2_mod.load_heldout_families(seeds_v2_mod.DEFAULT_BENCHMARK_V2)[0]
    normalized = prep_v2_mod._normalize_entity_token(heldout)
    assert benchmark["cases"]
    row = _accepted_row(**{field: "gnd:" + normalized})
    path = _write_jsonl(tmp_path / "accepted.jsonl", [row])
    with pytest.raises(ValueError, match="Held-out benchmark"):
        prep_v2_mod.prepare_sft_v2_splits(
            accepted_path=path, output_dir=tmp_path / "sft"
        )


def test_atomic_split_connects_normalized_families_entities_and_pairs(
    tmp_path: Path,
) -> None:
    rows = [
        _accepted_row(0, family_id="ent:alpha", canonical_entity_id="alpha"),
        _accepted_row(1, family_id="gnd:alpha", canonical_entity_id="alpha"),
        _accepted_row(
            2,
            family_id="cult:beta",
            canonical_entity_id="alpha",
            contrastive_pair_id="pair-x",
        ),
        _accepted_row(3, contrastive_pair_id="pair-x"),
        _accepted_row(4),
        _accepted_row(5),
    ]
    path = _write_jsonl(tmp_path / "accepted.jsonl", rows)
    result = prep_v2_mod.prepare_sft_v2_splits(
        accepted_path=path, output_dir=tmp_path / "sft"
    )
    assert result["component_count"] == 3
    assert (
        result["canonical_entity_overlap_count"]
        == result["family_overlap_count"]
        == result["contrastive_pair_overlap_count"]
        == 0
    )
    splits = [
        {
            json.loads(line)["id"]
            for line in (tmp_path / "sft" / name).read_text().splitlines()
        }
        for name in ("train.jsonl", "val.jsonl")
    ]
    assert any({f"fixture-{i}" for i in range(4)} <= split for split in splits)


@pytest.mark.parametrize(
    "marker",
    [
        "anchor garments:",
        "supporting garments:",
        "avoid cues:",
        "palette:",
        "silhouettes:",
    ],
)
def test_structural_teacher_hints_are_blocked(marker: str) -> None:
    with pytest.raises(ValueError, match="Teacher hint marker"):
        prep_v2_mod._assert_no_glossary_hint_leakage(
            system_prompt="Student system",
            user_message=f"An outfit {marker} navy",
            teacher_glossary_hint=None,
            seed_id="fixture",
        )


@pytest.mark.parametrize(
    "payload, context",
    [
        ({"kind": "clarify", "question": "Which details?", "plan": None}, None),
        (_plan(), "NO_RESULTS"),
    ],
)
def test_dataset_revalidates_v2_envelope_and_grounding(
    tmp_path: Path, payload: Any, context: str | None
) -> None:
    path = _write_jsonl(
        tmp_path / "accepted.jsonl",
        [
            _accepted_row(
                expected_kind=payload["kind"],
                assistant_json=json.dumps(payload),
                retrieved_context=context,
            )
        ],
    )
    with pytest.raises(ValueError, match="Invalid accepted row"):
        prep_v2_mod.prepare_sft_v2_splits(
            accepted_path=path, output_dir=tmp_path / "sft"
        )


def _distill_row(**overrides: Any) -> dict[str, Any]:
    return {
        "seed_id": "fixture",
        "query": "An unusual everyday outfit",
        "expected_kind": "plan",
        "allowed_categories": None,
        **overrides,
    }


def _distill_http_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, responses: list[Any], **kwargs: Any
) -> dict[str, Any]:
    seeds_path = _write_jsonl(tmp_path / "seeds.jsonl", [_distill_row()])
    iterator = iter(responses)

    def call(**_call_kwargs: Any) -> Any:
        value = next(iterator)
        if isinstance(value, BaseException):
            raise value
        return value

    monkeypatch.setattr(distill_v2_mod, "_call_openai_chat", call)
    monkeypatch.setattr(distill_v2_mod, "_detect_gpu_info", lambda: None)
    monkeypatch.setattr(distill_v2_mod.time, "sleep", lambda _seconds: None)
    return distill_v2_mod.run_distillation_v2(
        seeds_path=seeds_path,
        output_dir=tmp_path / "teacher",
        backend="openai-http",
        teacher_model="open-teacher",
        **kwargs,
    )


@pytest.mark.parametrize(
    "field",
    [
        "seeds_sha256",
        "teacher_model",
        "fake",
        "contract_version",
        "system_prompt_sha256",
    ],
)
def test_distill_resume_rejects_changed_run_fingerprints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    _distill_http_fixture(tmp_path, monkeypatch, [(json.dumps(_plan()), "stop", {})])
    meta_path = tmp_path / "teacher/run-meta.json"
    meta = json.loads(meta_path.read_text())
    meta[field] = "changed"
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        distill_v2_mod.run_distillation_v2(
            seeds_path=tmp_path / "seeds.jsonl",
            output_dir=tmp_path / "teacher",
            teacher_model="open-teacher",
        )


def test_distill_resume_checks_rows_and_skips_server_when_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _distill_http_fixture(tmp_path, monkeypatch, [(json.dumps(_plan()), "stop", {})])

    def forbidden_server(**_kwargs: Any) -> Any:
        pytest.fail("Server context must not be constructed with no pending rows")

    monkeypatch.setattr(distill_v2_mod, "_vllm_server_context", forbidden_server)
    kwargs = {
        "seeds_path": tmp_path / "seeds.jsonl",
        "output_dir": tmp_path / "teacher",
        "teacher_model": "open-teacher",
    }
    assert distill_v2_mod.run_distillation_v2(**kwargs)["status"] == "already_complete"
    path = tmp_path / "teacher/accepted.jsonl"
    row = json.loads(path.read_text())
    row["teacher_model"] = "fake-simulator"
    _write_jsonl(path, [row])
    with pytest.raises(ValueError, match="teacher_model mismatch"):
        distill_v2_mod.run_distillation_v2(**kwargs)


def test_distill_rejected_rows_can_be_retried_and_usage_is_accounted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = _distill_http_fixture(
        tmp_path,
        monkeypatch,
        [
            (
                json.dumps(_plan()),
                "length",
                {"prompt_tokens": 30, "completion_tokens": 4096},
            )
        ],
        max_retries=0,
    )
    assert result["rejected_total"] == 1 and result["completion_tokens"] == 4096
    row = json.loads((tmp_path / "teacher/rejected.jsonl").read_text())
    assert row["errors"] == ["truncated_output:finish_reason=length"]
    assert row["prompt_tokens"] == 30
    monkeypatch.setattr(
        distill_v2_mod,
        "_call_openai_chat",
        lambda **_kwargs: (
            json.dumps(_plan()),
            "stop",
            {"prompt_tokens": 40, "completion_tokens": 100},
        ),
    )
    kwargs = {
        "seeds_path": tmp_path / "seeds.jsonl",
        "output_dir": tmp_path / "teacher",
        "teacher_model": "open-teacher",
        "backend": "openai-http",
    }
    assert distill_v2_mod.run_distillation_v2(**kwargs)["already_done"] == 1
    retried = distill_v2_mod.run_distillation_v2(**kwargs, retry_rejected=True)
    assert retried["accepted_total"] == 1 and retried["rejected_total"] == 0
    assert retried["prompt_tokens"] == 40


def test_distill_transport_backoff_and_circuit_breaker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = _distill_http_fixture(
        tmp_path,
        monkeypatch,
        [TimeoutError("temporary"), (json.dumps(_plan()), "stop", {})],
    )
    assert result["accepted_total"] == 1
    other = tmp_path / "circuit"
    with pytest.raises(RuntimeError, match="circuit breaker"):
        _distill_http_fixture(
            other,
            monkeypatch,
            [TimeoutError("down"), TimeoutError("down")],
            max_consecutive_errors=2,
        )
    assert (
        json.loads((other / "teacher/runtime.json").read_text())["status"] == "failed"
    )


def test_distill_total_time_budget_is_enforced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ticks = iter([0.0, 0.0, 2.0, 2.0])
    monkeypatch.setattr(distill_v2_mod.time, "monotonic", lambda: next(ticks, 2.0))
    with pytest.raises(TimeoutError, match="time budget"):
        _distill_http_fixture(tmp_path, monkeypatch, [], max_total_seconds=1)
    assert (
        json.loads((tmp_path / "teacher/runtime.json").read_text())["status"]
        == "failed"
    )


@pytest.mark.parametrize(
    "lookup, errors",
    [
        (
            _lookup(lookup_query="Steve McQueen biography"),
            ["lookup_fashion_cue_missing"],
        ),
        (
            _lookup(lookup_query="Another person outfit"),
            ["lookup_entity_tokens_missing"],
        ),
        (_lookup(entity_type="band"), ["lookup_entity_type_mismatch"]),
        (_lookup(), []),
    ],
)
def test_teacher_lookup_filter_preserves_identity(
    lookup: Any, errors: list[str]
) -> None:
    row = _distill_row(
        expected_kind="lookup",
        expected_cache_key="steve_mcqueen",
        expected_entity_type="person",
    )
    assert distill_v2_mod._lookup_identity_errors(row, json.dumps(lookup)) == errors


def test_teacher_filter_uses_v2_grounding_and_identity_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _write_jsonl(
        tmp_path / "seeds.jsonl",
        [
            _distill_row(
                expected_kind="lookup",
                expected_cache_key="steve_mcqueen",
                expected_entity_type="person",
            )
        ],
    )
    monkeypatch.setattr(
        distill_v2_mod,
        "_call_openai_chat",
        lambda **_kwargs: (
            json.dumps(_lookup(lookup_query="Another person's outfit")),
            "stop",
            {},
        ),
    )
    result = distill_v2_mod.run_distillation_v2(
        seeds_path=path,
        output_dir=tmp_path / "teacher",
        backend="openai-http",
        max_retries=0,
    )
    assert result["accepted_total"] == 0
    assert (
        "lookup_entity_tokens_missing"
        in json.loads((tmp_path / "teacher/rejected.jsonl").read_text())["errors"]
    )


@pytest.mark.parametrize(
    "profile, expected_model, min_vram",
    [
        ("h100_80gb", "openai/gpt-oss-120b", 75),
        ("a100_40gb", "Qwen/Qwen3-32B-AWQ", 36),
        ("l4_24gb", "Qwen/Qwen3-14B-AWQ", 20),
    ],
)
def test_gpu_profiles_and_server_capacity_flags(
    profile: str, expected_model: str, min_vram: int
) -> None:
    cfg = distill_v2_mod.GPU_PROFILES[profile]
    assert cfg["teacher_model"] == expected_model and cfg["min_vram_gb"] == min_vram
    cmd = distill_v2_mod.build_vllm_serve_command(
        teacher_model=expected_model,
        host="127.0.0.1",
        port=8000,
        tensor_parallel_size=1,
        **{
            key: cfg[key]
            for key in (
                "gpu_memory_utilization",
                "kv_cache_dtype",
                "max_model_len",
                "max_num_seqs",
                "max_num_batched_tokens",
            )
        },
    )
    assert cmd[cmd.index("--max-num-seqs") + 1] == str(cfg["max_num_seqs"])
    assert cmd[cmd.index("--max-num-batched-tokens") + 1] == str(
        cfg["max_num_batched_tokens"]
    )


def test_gpu_preflight_checks_capacity_without_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    monkeypatch.setattr(
        distill_v2_mod.importlib,
        "import_module",
        lambda name: object() if name == "vllm" else pytest.fail("Unexpected import"),
    )
    monkeypatch.setattr(
        distill_v2_mod, "_detect_gpu_info", lambda: "NVIDIA H100, 81559 MiB"
    )
    monkeypatch.setattr(
        distill_v2_mod.shutil,
        "disk_usage",
        lambda _path: SimpleNamespace(free=200 * 1024**3),
    )
    assert distill_v2_mod.preflight_gpu_profile(output_dir=tmp_path)["passed"]
    monkeypatch.setattr(
        distill_v2_mod, "_detect_gpu_info", lambda: "NVIDIA L4, 23034 MiB"
    )
    report = distill_v2_mod.preflight_gpu_profile(output_dir=tmp_path)
    assert not report["passed"] and any(
        "insufficient_vram" in error for error in report["errors"]
    )
    monkeypatch.setattr(
        distill_v2_mod.shutil, "disk_usage", lambda _path: SimpleNamespace(free=1024**3)
    )
    assert any(
        "insufficient_disk" in error
        for error in distill_v2_mod.preflight_gpu_profile(
            "l4_24gb", output_dir=tmp_path
        )["errors"]
    )


def _training_fixture(tmp_path: Path) -> Path:
    path = tmp_path / "sft"
    messages = [
        {"role": "system", "content": "Student system"},
        {"role": "user", "content": "An outfit"},
        {"role": "assistant", "content": json.dumps(_clarify())},
    ]
    for split in ("train", "val"):
        _write_jsonl(path / f"{split}.jsonl", [{"messages": messages}])
    return path


def test_training_pins_gguf_revision_and_records_packages(tmp_path: Path) -> None:
    result = train_v2_mod.run_training_v2(
        data_dir=_training_fixture(tmp_path), output_dir=tmp_path / "run", dry_run=True
    )
    cmd = result["gguf_plan"]["clone_cmd"]
    assert cmd[cmd.index("--branch") + 1] == "b5448"
    assert result["llama_cpp_commit"] is None
    assert set(result["python_package_versions"]) == {
        "torch",
        "transformers",
        "peft",
        "gguf",
    }
    assert "--branch custom-ref" in train_v2_mod.colab_setup_commands("custom-ref")
    assert "pip install --upgrade torch" not in train_v2_mod.colab_setup_commands()


def test_gguf_preflight_fails_before_model_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = _training_fixture(tmp_path)
    monkeypatch.setattr(train_v2_mod.shutil, "which", lambda _tool: None)
    monkeypatch.setattr(train_v2_mod.importlib.util, "find_spec", lambda _module: None)
    monkeypatch.setattr(
        train_v2_mod.importlib,
        "import_module",
        lambda _name: pytest.fail(
            "Model dependencies must not load before failed preflight"
        ),
    )
    with pytest.raises(RuntimeError, match="GGUF preflight missing"):
        train_v2_mod.run_training_v2(data_dir=data, output_dir=tmp_path / "run")


def test_training_seeds_all_rngs_before_loading_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    data = _training_fixture(tmp_path)
    calls: list[tuple[str, int]] = []

    def stop_loading(_model_id: str) -> None:
        assert calls == [
            ("random", 13),
            ("torch", 13),
            ("cuda", 13),
            ("transformers", 13),
        ]
        raise RuntimeError("reached model loading after seeding")

    torch = SimpleNamespace(
        manual_seed=lambda value: calls.append(("torch", value)),
        cuda=SimpleNamespace(
            is_available=lambda: True,
            manual_seed_all=lambda value: calls.append(("cuda", value)),
        ),
    )
    transformers = SimpleNamespace(
        set_seed=lambda value: calls.append(("transformers", value)),
        AutoTokenizer=SimpleNamespace(from_pretrained=stop_loading),
    )
    monkeypatch.setattr(
        train_v2_mod.random, "seed", lambda value: calls.append(("random", value))
    )
    monkeypatch.setattr(
        train_v2_mod.importlib,
        "import_module",
        lambda name: {"torch": torch, "transformers": transformers, "peft": object()}[
            name
        ],
    )
    with pytest.raises(RuntimeError, match="after seeding"):
        train_v2_mod.run_training_v2(
            data_dir=data, output_dir=tmp_path / "run", export_gguf=False, seed=13
        )


def test_headwear_exclusion_does_not_confuse_cap_sleeves() -> None:
    payload = _plan()
    payload["plan"]["hard_constraints"]["excluded_categories"] = ["Cap"]
    payload["plan"]["searches"][0]["description"] = (
        "Cotton jacket featuring a cap sleeve and straight seams"
    )
    assert validate_decision_against_query(
        json.dumps(payload), "An outfit", contract_version="v2"
    ).valid


@pytest.mark.parametrize(
    "alias",
    [
        "printed",
        "graphic",
        "branding",
        "slogan",
        "motif",
        "woolen",
        "woollen",
        "merino",
        "cashmere",
        "leatherette",
        "faux leather",
        "jersey",
        "jerseys",
        "soccer",
    ],
)
def test_extended_attribute_aliases_cannot_leak_into_searches(alias: str) -> None:
    payload = _plan()
    concept = (
        "logo"
        if alias in {"printed", "graphic", "branding", "slogan", "motif"}
        else "wool"
        if alias in {"woolen", "woollen", "merino", "cashmere"}
        else "leather"
        if alias in {"leatherette", "faux leather"}
        else "football"
    )
    payload["plan"]["hard_constraints"]["excluded_attributes"] = [concept]
    payload["plan"]["searches"][0]["description"] = (
        f"A structured jacket with {alias} details and clean seams"
    )
    report = validate_decision_against_query(
        json.dumps(payload), "An outfit", contract_version="v2"
    )
    assert not report.valid
    assert any(
        error.startswith("self_contradictory_excluded_attribute:")
        for error in report.errors
    )


@pytest.mark.parametrize("finish_reason", ["stop", "length", "content_filter"])
def test_http_completion_retains_finish_reason_and_token_usage(
    monkeypatch: pytest.MonkeyPatch, finish_reason: str
) -> None:
    import io

    content = json.dumps(_plan()) if finish_reason == "stop" else ""
    response = {
        "choices": [{"message": {"content": content}, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 30, "completion_tokens": 400},
    }
    captured: list[dict[str, Any]] = []

    def urlopen(request: Any, **kwargs: Any) -> Any:
        captured.append(json.loads(request.data))
        assert kwargs["timeout"] == 5
        return io.BytesIO(json.dumps(response).encode())

    monkeypatch.setattr(distill_v2_mod.urllib.request, "urlopen", urlopen)
    actual = distill_v2_mod._call_openai_chat(
        api_base="http://localhost/v1",
        model="openai/gpt-oss-120b",
        messages=[],
        schema={},
        temperature=0,
        max_tokens=4096,
        reasoning_effort="high",
        timeout_seconds=5,
        api_key=None,
    )
    assert actual == (
        content,
        finish_reason,
        {"prompt_tokens": 30, "completion_tokens": 400},
    )
    assert (
        captured[0]["reasoning_effort"] == "high" and captured[0]["max_tokens"] == 4096
    )


@pytest.mark.parametrize(
    "payload, context, expected_error",
    [
        (_plan(), "NO_RESULTS", "clarify_required_with_no_results"),
        (
            {"kind": "clarify", "question": "Which details?", "plan": None},
            None,
            "schema:v2_envelope_keys:",
        ),
    ],
)
def test_distill_validation_rejects_bad_envelopes_and_empty_grounding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    payload: Any,
    context: str | None,
    expected_error: str,
) -> None:
    path = _write_jsonl(
        tmp_path / "seeds.jsonl",
        [_distill_row(expected_kind=payload["kind"], retrieved_context=context)],
    )
    monkeypatch.setattr(
        distill_v2_mod,
        "_call_openai_chat",
        lambda **_kwargs: (
            json.dumps(payload),
            "stop",
            {"prompt_tokens": 30, "completion_tokens": 100},
        ),
    )
    result = distill_v2_mod.run_distillation_v2(
        seeds_path=path,
        output_dir=tmp_path / "teacher",
        backend="openai-http",
        max_retries=0,
    )
    assert result["rejected_total"] == 1
    errors = json.loads((tmp_path / "teacher/rejected.jsonl").read_text())["errors"]
    assert any(error.startswith(expected_error) for error in errors)


def test_gguf_toolchain_checks_requested_revision_before_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    checkout = tmp_path / "llama"
    checkout.mkdir()
    (checkout / "convert_hf_to_gguf.py").write_text("# full checkout fixture")
    plan = {"llama_cpp_ref": "b5448", "clone_cmd": []}

    def run(command: list[str], **_kwargs: Any) -> Any:
        assert command[:3] == ["git", "-C", str(checkout)]
        return SimpleNamespace(stdout="abcdef\n" if command[3] == "rev-parse" else "")

    monkeypatch.setattr(train_v2_mod.subprocess, "run", run)
    assert train_v2_mod._prepare_llama_cpp(plan, checkout) == "abcdef"
    monkeypatch.setattr(
        train_v2_mod.subprocess,
        "run",
        lambda command, **_kwargs: SimpleNamespace(
            stdout="abcdef" if command[-1] == "HEAD" else "different"
        ),
    )
    with pytest.raises(ValueError, match="differs from requested"):
        train_v2_mod._prepare_llama_cpp(plan, checkout)


def test_a100_80gb_profile_harmony_parser_early_exit_and_concurrency(
    tmp_path: Path,
) -> None:
    profile = distill_v2_mod.GPU_PROFILES["a100_80gb"]
    assert profile["teacher_model"] == "openai/gpt-oss-120b"
    assert profile["min_vram_gb"] == 75

    gptoss_cmd = distill_v2_mod.build_vllm_serve_command(
        teacher_model="openai/gpt-oss-120b",
        host="127.0.0.1",
        port=8000,
        tensor_parallel_size=1,
        gpu_memory_utilization=0.90,
        kv_cache_dtype="auto",
        max_model_len=8192,
    )
    assert "--reasoning-parser" in gptoss_cmd
    idx_gp = gptoss_cmd.index("--reasoning-parser")
    assert gptoss_cmd[idx_gp + 1] == "openai_gptoss"

    qwen_cmd = distill_v2_mod.build_vllm_serve_command(
        teacher_model="Qwen/Qwen3-32B-AWQ",
        host="127.0.0.1",
        port=8000,
        tensor_parallel_size=1,
        gpu_memory_utilization=0.90,
        kv_cache_dtype="auto",
        max_model_len=8192,
    )
    idx_qw = qwen_cmd.index("--reasoning-parser")
    assert qwen_cmd[idx_qw + 1] == "qwen3"

    harmony_raw = (
        "<|channel|>analysis<|message|>Check Spanish cayetano style cues"
        "<|end|><|start|>assistant<|channel|>final<|message|>"
        '{"kind": "clarify", "plan": null, "lookup": null, "question": "Which colors?"}'
        "<|return|>"
    )
    assert (
        distill_v2_mod.extract_json_content(harmony_raw)
        == '{"kind": "clarify", "plan": null, "lookup": null, "question": "Which colors?"}'
    )

    log_file = tmp_path / "vllm-fail.log"
    with log_file.open("w", encoding="utf-8") as fh:
        proc = subprocess.Popen(
            [sys.executable, "-c", "import sys; print('boom in log'); sys.exit(2)"],
            stdout=fh,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            proc.wait(timeout=5)
            with pytest.raises(RuntimeError, match="exited early with code 2"):
                distill_v2_mod._wait_for_vllm_health(
                    "http://127.0.0.1:59999",
                    timeout_seconds=10.0,
                    proc=proc,
                    log_path=log_file,
                )
        finally:
            if proc.poll() is None:
                proc.kill()

    seeds_dir = tmp_path / "seeds"
    seeds_v2_mod.build_v2_seeds(output_dir=seeds_dir, target_count=32, seed=19)
    out_dir = tmp_path / "teacher-concurrent"
    summary = distill_v2_mod.run_distillation_v2(
        seeds_path=seeds_dir / "seeds.jsonl",
        output_dir=out_dir,
        concurrency=4,
        fake=True,
    )
    assert summary["accepted_total"] == 32
    assert summary["rejected_total"] == 0
    lines = [
        json.loads(line)
        for line in (out_dir / "accepted.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(lines) == 32
    assert len({row["seed_id"] for row in lines}) == 32


def test_versioned_v2_prompt_file_matches_constant() -> None:
    expected_path = ROOT / "prompts" / "expander_v2_system.txt"
    assert EXPANDER_V2_PROMPT_PATH == expected_path
    assert expected_path.is_file()
    assert expected_path.read_text(encoding="utf-8") == EXPANDER_V2_SYSTEM_PROMPT


def test_lookup_cache_key_collision_rejected_across_distill_sft_eval_and_orchestrator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    collision_payload = _lookup(
        cache_key="harry_styles",
        lookup_query="Steve McQueen clothing style",
        entity_type="person",
    )
    seeds_path = _write_jsonl(
        tmp_path / "seeds.jsonl",
        [
            _distill_row(
                seed_id="seed-mcqueen",
                query="Estilo Steve McQueen sin logos",
                expected_kind="lookup",
                expected_cache_key="steve_mcqueen",
                canonical_entity_id="steve_mcqueen",
                expected_entity_type="person",
            )
        ],
    )
    monkeypatch.setattr(
        distill_v2_mod,
        "_call_openai_chat",
        lambda **_kwargs: (
            json.dumps(collision_payload),
            "stop",
            {"prompt_tokens": 18, "completion_tokens": 22},
        ),
    )
    distill_res = distill_v2_mod.run_distillation_v2(
        seeds_path=seeds_path,
        output_dir=tmp_path / "distill",
        backend="openai-http",
        teacher_model="open-teacher",
        max_retries=0,
    )
    assert distill_res["rejected_total"] == 1
    rej_row = json.loads((tmp_path / "distill/rejected.jsonl").read_text())
    assert "lookup_cache_key_mismatch" in rej_row["errors"]

    accepted_bad = _write_jsonl(
        tmp_path / "bad_accepted.jsonl",
        [
            _accepted_row(
                seed_id="seed-mcqueen",
                family_id="mcqueen_family",
                canonical_entity_id="steve_mcqueen",
                expected_cache_key="steve_mcqueen",
                query="An unusual Steve McQueen outfit look",
                expected_kind="lookup",
                assistant_json=json.dumps(collision_payload),
            )
        ],
    )
    with pytest.raises(ValueError, match="cache_key/query mismatch"):
        prep_v2_mod.prepare_sft_v2_splits(
            accepted_path=accepted_bad, output_dir=tmp_path / "sft"
        )

    eval_case = _case(
        cid="eval-mcqueen",
        expected_kind="lookup",
        query="Steve McQueen jacket",
        expected_lookup_tokens=["Steve", "McQueen"],
        expected_entity_types=["person"],
    )
    eval_case["canonical_entity_id"] = "steve_mcqueen"
    eval_report = eval_mod._evaluate_subset(
        [eval_case],
        {"eval-mcqueen": {"raw_output": json.dumps(collision_payload)}},
        fake=False,
    )
    assert eval_report["cases"][0]["lookup_ok"] is False
    assert eval_report["summary"]["strict_benchmark_pass_rate"] == 0.0

    # End-to-end check: when a validated orchestrator rejects a mis-keyed Pass-1 lookup
    # or only honors matching cache keys, Harry Styles' cached context is not served for McQueen.
    cache = StyleCache(tmp_path / "cache.sqlite")
    cache.put(
        "harry_styles",
        retrieved_context="Sheer pearl blouse and wide silk trousers",
        lookup_query="Harry Styles outfit",
        entity_type="person",
    )
    valid_lookup = _lookup(
        cache_key="steve_mcqueen",
        lookup_query="Steve McQueen clothing style",
        entity_type="person",
    )
    captured_contexts: list[str] = []

    def infer(message: str) -> str:
        if "Retrieved context: none" in message:
            return json.dumps(valid_lookup)
        captured_contexts.append(message)
        return json.dumps(_plan())

    orch_res = ExpanderOrchestrator(
        infer,
        cache=cache,
        web_lookup_fn=lambda req: f"Web look for {req.lookup_query}",
    ).run("Steve McQueen jacket")
    assert orch_res.cache_hit is False
    assert orch_res.lookup_executed is True
    assert orch_res.cache_key == "steve_mcqueen"
    assert "pearl blouse" not in " ".join(captured_contexts)


def test_distill_accounts_token_usage_on_truncated_then_fatal_401_abort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    http_401 = urllib.error.HTTPError("http://vllm/v1", 401, "Unauthorized", Message(), None)
    responses: list[Any] = [
        (json.dumps(_plan()), "length", {"prompt_tokens": 30, "completion_tokens": 4096}),
        http_401,
    ]
    with pytest.raises(urllib.error.HTTPError):
        _distill_http_fixture(
            tmp_path,
            monkeypatch,
            responses,
            max_retries=1,
            concurrency=1,
        )
    runtime = json.loads((tmp_path / "teacher/runtime.json").read_text())
    assert runtime["status"] == "failed"
    assert runtime["prompt_tokens"] == 30
    assert runtime["completion_tokens"] == 4096


def test_distill_accounts_token_usage_across_concurrent_abort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    barrier = threading.Barrier(2, timeout=5)
    seeds_path = _write_jsonl(
        tmp_path / "seeds.jsonl",
        [
            _distill_row(seed_id="row-fail", query="An unusual everyday jacket one"),
            _distill_row(seed_id="row-ok", query="An unusual everyday jacket two"),
        ],
    )
    http_401 = urllib.error.HTTPError("http://vllm/v1", 401, "Unauthorized", Message(), None)

    def call(**call_kwargs: Any) -> Any:
        user_msg = call_kwargs["messages"][1]["content"]
        barrier.wait()
        if "jacket one" in user_msg:
            raise http_401
        return (
            json.dumps(_plan()),
            "stop",
            {"prompt_tokens": 12, "completion_tokens": 25},
        )

    monkeypatch.setattr(distill_v2_mod, "_call_openai_chat", call)
    monkeypatch.setattr(distill_v2_mod, "_detect_gpu_info", lambda: None)

    with pytest.raises(urllib.error.HTTPError):
        distill_v2_mod.run_distillation_v2(
            seeds_path=seeds_path,
            output_dir=tmp_path / "teacher",
            backend="openai-http",
            teacher_model="open-teacher",
            max_retries=0,
            concurrency=2,
        )
    runtime = json.loads((tmp_path / "teacher/runtime.json").read_text())
    assert runtime["status"] == "failed"
    assert runtime["prompt_tokens"] == 12
    assert runtime["completion_tokens"] == 25


def test_external_glossary_matcher_and_runtime_formatting() -> None:
    bench = json.loads(
        (ROOT / "configs/evaluation/studies/open-expander-benchmark-v2.json").read_text(
            encoding="utf-8"
        )
    )
    dev_cases = [case for case in bench["cases"] if case["split"] == "dev"]
    cards = load_cultural_glossary()

    expected_dev_cult = {
        "v2-dev-cult-01": "cayetano",
        "v2-dev-cult-02": "malasana",
        "v2-dev-cult-03": "ibicenco",
        "v2-dev-cult-04": "dosmilero_es",
        "v2-dev-cult-05": "dark_academia",
    }
    for case in dev_cases:
        matched = match_cultural_glossary_cards(case["query"], cards)
        cid = case["id"]
        if cid in expected_dev_cult:
            assert matched, f"Expected cultural match for {cid}"
            assert expected_dev_cult[cid] in [card.style_id for card in matched]
            context = format_runtime_glossary_context(matched)
            assert context is not None
            assert "Off-style cues" not in context
            assert "[style_id" not in context
            assert "region=" not in context
            assert any(
                anchor.casefold() in context.casefold()
                for anchor in matched[0].anchor_garments
            )
            assert any(
                material.casefold() in context.casefold()
                for material in matched[0].materials
            )
        elif case["slice"] != "core_cultural_es_global":
            assert matched == (), f"Unexpected glossary match on non-cultural {cid}: {matched}"

    assert format_runtime_glossary_context(()) is None


def test_eval_expander_v2_colab_fake_with_and_without_glossary(tmp_path: Path) -> None:
    bench_path = ROOT / "configs/evaluation/studies/open-expander-benchmark-v2.json"

    raw_dir = tmp_path / "raw"
    raw_runtime = eval_v2_colab_mod.run_eval_v2_colab(
        benchmark_path=bench_path,
        split="dev",
        output_dir=raw_dir,
        use_external_glossary=False,
        fake=True,
    )
    assert raw_runtime["n_cases"] == 30
    assert raw_runtime["glossary_hit_count"] == 0
    assert raw_runtime["generation_errors"] == 0
    assert (raw_dir / "predictions.jsonl").is_file()
    assert (raw_dir / "metrics.json").is_file()
    assert (raw_dir / "runtime.json").is_file()

    dict_dir = tmp_path / "dict"
    dict_runtime = eval_v2_colab_mod.run_eval_v2_colab(
        benchmark_path=bench_path,
        split="dev",
        output_dir=dict_dir,
        use_external_glossary=True,
        fake=True,
    )
    assert dict_runtime["n_cases"] == 30
    assert dict_runtime["glossary_hit_count"] == 5
    assert dict_runtime["generation_errors"] == 0
    pred_rows = [
        json.loads(line)
        for line in (dict_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(pred_rows) == 30
    by_id = {row["id"]: row for row in pred_rows}
    assert by_id["v2-dev-cult-01"]["glossary_matched_ids"] == ["cayetano"]
    assert by_id["v2-dev-cult-01"]["effective_retrieved_context"] is not None
    assert "Off-style cues" not in by_id["v2-dev-cult-01"]["effective_retrieved_context"]
    # Existing Pass-2 retrieved_context or NO_RESULTS is never overwritten.
    assert by_id["v2-dev-nr-01"]["glossary_matched_ids"] == []
    assert by_id["v2-dev-nr-01"]["effective_retrieved_context"] == "NO_RESULTS"
    assert by_id["v2-dev-gnd-01"]["glossary_matched_ids"] == []
    assert by_id["v2-dev-gnd-01"]["effective_retrieved_context"] not in (None, "", "NO_RESULTS")


def test_colab_distill_notebook_structure_and_guards() -> None:
    nb_path = ROOT / "notebooks/colab_expander_v2_distill.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    cells = nb["cells"]
    assert len(cells) >= 5

    sources_all = []
    for cell in cells:
        src = "".join(cell["source"])
        sources_all.append(src)
        if cell["cell_type"] == "code":
            ast.parse(src)

    combined = "\n".join(sources_all)
    assert 'os.environ["HF_HOME"] = "/content/hf-cache"' in combined
    assert "build_sft_seed_queries_v2.py" in combined
    assert "--preflight" in combined
    assert "/content/styleos/preflight-check" in combined
    assert "runtime.unassign()" in combined

    local_manifest = ROOT / "data/derived/expander-v2/seeds/manifest.json"
    if local_manifest.is_file():
        expected_sha = (
            json.loads(local_manifest.read_text(encoding="utf-8"))["seeds_sha256"]
            .removeprefix("sha256:")
        )
        assert expected_sha in combined

    # Verify runtime.unassign() sits specifically inside a try...finally block in Cell 4.
    distill_tree = ast.parse("".join(cells[4]["source"]))
    try_nodes = [node for node in ast.walk(distill_tree) if isinstance(node, ast.Try)]
    assert any(
        "runtime.unassign()" in ast.unparse(stmt)
        for node in try_nodes
        for stmt in node.finalbody
    )


def test_pack_and_import_colab_distill_bundle_roundtrip_and_tamper(
    tmp_path: Path,
) -> None:
    seeds_dir = tmp_path / "seeds"
    seed_manifest = seeds_v2_mod.build_v2_seeds(
        output_dir=seeds_dir, target_count=120, seed=2026
    )
    run_dir = tmp_path / "run"
    summary = distill_v2_mod.run_distillation_v2(
        seeds_path=seeds_dir / "seeds.jsonl",
        output_dir=run_dir,
        limit=35,
        fake=True,
    )
    assert summary["accepted_total"] == 35

    bundle_path = tmp_path / "export/pilot35-export.tar.gz"
    pack_manifest = import_bundle_mod.pack_distill_bundle(run_dir, bundle_path)
    assert bundle_path.is_file()
    assert (run_dir / "bundle-sha256.json").is_file()
    assert "accepted.jsonl" in pack_manifest["files"]
    assert "runtime.json" in pack_manifest["files"]
    assert "run-meta.json" in pack_manifest["files"]

    dest_dir = tmp_path / "imported"
    with pytest.raises(ValueError, match="allow-fake"):
        import_bundle_mod.import_distill_bundle(
            bundle_path,
            dest_dir,
            expected_seeds_sha256=seed_manifest["seeds_sha256"],
            allow_fake=False,
        )

    imported = import_bundle_mod.import_distill_bundle(
        bundle_path,
        dest_dir,
        expected_seeds_sha256=seed_manifest["seeds_sha256"],
        allow_fake=True,
    )
    assert imported["accepted_total"] == 35
    assert imported["rejected_total"] == 0
    assert imported["fake"] is True
    assert imported["accept_rate"] == 1.0
    assert (dest_dir / "accepted.jsonl").is_file()
    assert (dest_dir / "bundle-sha256.json").is_file()
    assert imported["cultural_es_previews"]
    assert imported["lookup_previews"]

    # Tamper a single byte in accepted.jsonl inside a copied tarball without updating bundle-sha256.json.
    tampered_tar = tmp_path / "tampered.tar.gz"
    unpack_dir = tmp_path / "tamper_stage"
    unpack_dir.mkdir(parents=True)
    with tarfile.open(bundle_path, "r:gz") as src_tar:
        src_tar.extractall(unpack_dir, filter="data")
    accepted_file = unpack_dir / "accepted.jsonl"
    raw_bytes = bytearray(accepted_file.read_bytes())
    raw_bytes[-2] = ord("X") if raw_bytes[-2] != ord("X") else ord("Y")
    accepted_file.write_bytes(bytes(raw_bytes))
    with tarfile.open(tampered_tar, "w:gz") as dst_tar:
        for item in sorted(unpack_dir.iterdir()):
            dst_tar.add(item, arcname=item.name)

    with pytest.raises(ValueError, match="SHA-256 checksum mismatch"):
        import_bundle_mod.import_distill_bundle(
            tampered_tar,
            tmp_path / "tampered_dest",
            expected_seeds_sha256=seed_manifest["seeds_sha256"],
            allow_fake=True,
        )


def test_call_openai_chat_response_format_modes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[dict[str, Any]] = []

    class _FakeResponse:
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps(
                {
                    "choices": [
                        {
                            "message": {"content": json.dumps(_plan())},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 20},
                }
            ).encode("utf-8")

    def fake_urlopen(req: urllib.request.Request, timeout: float = 0.0) -> _FakeResponse:
        assert isinstance(req.data, bytes)
        assert timeout > 0
        captured.append(json.loads(req.data.decode("utf-8")))
        return _FakeResponse()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    schema = build_json_schema(None, contract_version="v2")

    distill_v2_mod._call_openai_chat(
        api_base="https://api.example.com/v1",
        model="deepseek-v4-pro",
        messages=[{"role": "user", "content": "test"}],
        schema=schema,
        temperature=0.0,
        max_tokens=1024,
        reasoning_effort=None,
        timeout_seconds=30.0,
        api_key="test-key",
        response_format="json_object",
    )
    distill_v2_mod._call_openai_chat(
        api_base="https://api.example.com/v1",
        model="openai/gpt-oss-120b",
        messages=[{"role": "user", "content": "test"}],
        schema=schema,
        temperature=0.0,
        max_tokens=1024,
        reasoning_effort=None,
        timeout_seconds=30.0,
        api_key="test-key",
    )

    assert captured[0]["response_format"] == {"type": "json_object"}
    assert "json_schema" not in captured[0]["response_format"]
    assert captured[1]["response_format"]["type"] == "json_schema"
    assert captured[1]["response_format"]["json_schema"]["strict"] is True


def test_distill_forwards_json_object_and_deepseek_api_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "ds-test-placeholder")

    seen: list[dict[str, Any]] = []

    def fake_chat(**kwargs: Any) -> tuple[str, str, dict[str, int]]:
        seen.append(
            {
                "response_format": kwargs.get("response_format"),
                "api_key": kwargs.get("api_key"),
            }
        )
        return json.dumps(_plan()), "stop", {"prompt_tokens": 11, "completion_tokens": 22}

    monkeypatch.setattr(distill_v2_mod, "_call_openai_chat", fake_chat)
    monkeypatch.setattr(distill_v2_mod, "_detect_gpu_info", lambda: None)

    seeds_path = _write_jsonl(
        tmp_path / "seeds.jsonl",
        [_distill_row(seed_id="row-ds-1", query="An unusual everyday jacket")],
    )
    runtime = distill_v2_mod.run_distillation_v2(
        seeds_path=seeds_path,
        output_dir=tmp_path / "teacher-ds",
        backend="openai-http",
        api_base="https://api.deepseek.com/v1",
        teacher_model="deepseek-v4-pro",
        response_format="json_object",
        max_retries=0,
    )
    assert seen == [
        {"response_format": "json_object", "api_key": "ds-test-placeholder"}
    ]
    assert runtime["response_format"] == "json_object"
    assert runtime["accepted_total"] == 1
    persisted = json.loads((tmp_path / "teacher-ds/runtime.json").read_text())
    assert persisted["response_format"] == "json_object"


def test_call_openai_chat_thinking_modes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[dict[str, Any]] = []

    class _FakeResponse:
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps(
                {
                    "choices": [
                        {
                            "message": {"content": json.dumps(_plan())},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 10},
                }
            ).encode("utf-8")

    def fake_urlopen(req: urllib.request.Request, timeout: float = 0.0) -> _FakeResponse:
        assert isinstance(req.data, bytes)
        assert timeout > 0
        captured.append(json.loads(req.data.decode("utf-8")))
        return _FakeResponse()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    schema = build_json_schema(None, contract_version="v2")

    distill_v2_mod._call_openai_chat(
        api_base="https://api.deepseek.com/v1",
        model="deepseek-v4-pro",
        messages=[{"role": "user", "content": "test"}],
        schema=schema,
        temperature=0.0,
        max_tokens=1024,
        reasoning_effort="high",
        timeout_seconds=30.0,
        api_key="test-key",
        response_format="json_object",
        thinking="disabled",
    )
    distill_v2_mod._call_openai_chat(
        api_base="https://api.deepseek.com/v1",
        model="deepseek-v4-pro",
        messages=[{"role": "user", "content": "test"}],
        schema=schema,
        temperature=0.0,
        max_tokens=1024,
        reasoning_effort="low",
        timeout_seconds=30.0,
        api_key="test-key",
        response_format="json_object",
        thinking="enabled",
    )
    distill_v2_mod._call_openai_chat(
        api_base="https://api.example.com/v1",
        model="deepseek-v4-pro",
        messages=[{"role": "user", "content": "test"}],
        schema=schema,
        temperature=0.0,
        max_tokens=1024,
        reasoning_effort="high",
        timeout_seconds=30.0,
        api_key="test-key",
        response_format="json_object",
    )

    assert captured[0]["thinking"] == {"type": "disabled"}
    assert "reasoning_effort" not in captured[0]
    assert captured[1]["thinking"] == {"type": "enabled"}
    assert captured[1]["reasoning_effort"] == "low"
    assert "thinking" not in captured[2]
    assert "reasoning_effort" not in captured[2]


def test_build_teacher_messages_schema_hint_before_glossary() -> None:
    row = _distill_row(
        seed_id="row-hint-1",
        query="look cayetano para cena",
        slice="core_cultural_es_global",
        teacher_glossary_hint="Style: Cayetano. Anchors: blazer, chinos.",
    )
    without_hint = distill_v2_mod.build_teacher_messages(row, include_schema_hint=False)
    with_hint = distill_v2_mod.build_teacher_messages(row, include_schema_hint=True)

    contract_block = distill_v2_mod._JSON_OBJECT_TEACHER_CONTRACT_BLOCK
    sys_without = without_hint[0]["content"]
    sys_with = with_hint[0]["content"]

    assert contract_block not in sys_without
    assert "Style: Cayetano. Anchors: blazer, chinos." in sys_without
    assert sys_without.startswith(EXPANDER_V2_SYSTEM_PROMPT)

    assert sys_with.startswith(EXPANDER_V2_SYSTEM_PROMPT)
    hint_idx = sys_with.index(contract_block)
    glossary_idx = sys_with.index("Teacher-only cultural reference")
    assert len(EXPANDER_V2_SYSTEM_PROMPT) < hint_idx < glossary_idx

    prompt_sha = hashlib.sha256(
        (ROOT / "prompts/expander_v2_system.txt").read_bytes()
    ).hexdigest()
    assert (
        prompt_sha == "683b5fe2043659e21a3f7d9153b73f29ac7dae8345787487590c827a1c57e994"
    )


def test_distill_forwards_thinking_and_schema_hint_preserves_fingerprint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "ds-test-placeholder")
    seen: list[dict[str, Any]] = []

    def fake_chat(**kwargs: Any) -> tuple[str, str, dict[str, int]]:
        seen.append(
            {
                "thinking": kwargs.get("thinking"),
                "system": kwargs["messages"][0]["content"],
            }
        )
        return json.dumps(_plan()), "stop", {"prompt_tokens": 11, "completion_tokens": 22}

    monkeypatch.setattr(distill_v2_mod, "_call_openai_chat", fake_chat)
    monkeypatch.setattr(distill_v2_mod, "_detect_gpu_info", lambda: None)

    seeds_path = _write_jsonl(
        tmp_path / "seeds.jsonl",
        [_distill_row(seed_id="row-ds-2", query="An unusual everyday jacket")],
    )
    out_dir = tmp_path / "teacher-ds-thinking"
    runtime = distill_v2_mod.run_distillation_v2(
        seeds_path=seeds_path,
        output_dir=out_dir,
        backend="openai-http",
        api_base="https://api.deepseek.com/v1",
        teacher_model="deepseek-v4-pro",
        response_format="json_object",
        thinking="disabled",
        max_retries=0,
    )
    assert len(seen) == 1
    assert seen[0]["thinking"] == "disabled"
    assert distill_v2_mod._JSON_OBJECT_TEACHER_CONTRACT_BLOCK in seen[0]["system"]
    assert runtime["thinking"] == "disabled"
    run_meta = json.loads((out_dir / "run-meta.json").read_text())
    assert set(run_meta) == {
        "seeds_sha256",
        "teacher_model",
        "fake",
        "contract_version",
        "system_prompt_sha256",
    }


def test_prepare_sft_filter_non_english_plans(tmp_path: Path) -> None:
    es_plan = _plan()
    es_plan["plan"]["searches"][0]["description"] = (
        "Camisa de franela en color azul con corte relajado"
    )
    es_plan["plan"]["searches"][0]["materials"] = ["algodón"]
    clarify_es = {
        "kind": "clarify",
        "plan": None,
        "lookup": None,
        "question": "¿Qué estilo prefieres para esta ocasión?",
    }
    rows = [
        _accepted_row(0),
        _accepted_row(1, language="es", assistant_json=json.dumps(es_plan)),
        _accepted_row(
            2,
            query="Ayúdame a elegir ropa para el fin de semana",
            slice="clarify_ambiguous_or_nonsense",
            language="es",
            expected_kind="clarify",
            assistant_json=json.dumps(clarify_es),
        ),
        _accepted_row(3),
    ]
    accepted_path = _write_jsonl(tmp_path / "accepted.jsonl", rows)

    manifest_off = prep_v2_mod.prepare_sft_v2_splits(
        accepted_path=accepted_path,
        output_dir=tmp_path / "sft-off",
        filter_non_english_plans=False,
    )
    manifest_on = prep_v2_mod.prepare_sft_v2_splits(
        accepted_path=accepted_path,
        output_dir=tmp_path / "sft-on",
        filter_non_english_plans=True,
    )

    assert manifest_off["filter_non_english_plans"] is False
    assert manifest_off["dropped_non_english_plans"] == 0
    assert manifest_off["train_count"] + manifest_off["val_count"] == 4

    assert manifest_on["filter_non_english_plans"] is True
    assert manifest_on["dropped_non_english_plans"] == 1
    assert manifest_on["train_count"] + manifest_on["val_count"] == 3
    kept_ids = {
        json.loads(line)["id"]
        for name in ("train.jsonl", "val.jsonl")
        for line in (tmp_path / "sft-on" / name).read_text().splitlines()
    }
    assert kept_ids == {"fixture-0", "fixture-2", "fixture-3"}


def test_select_cuda_precision_bf16_and_fp16() -> None:
    from types import SimpleNamespace

    # Ada L4 (SM 8.9): native bf16 hardware.
    fake_l4_torch = SimpleNamespace(
        bfloat16="BF16",
        float16="FP16",
        cuda=SimpleNamespace(
            get_device_capability=lambda: (8, 9),
            is_bf16_supported=lambda: True,
        ),
    )
    # Turing T4 (SM 7.5): emulation trap where is_bf16_supported() returns True.
    fake_t4_emulation_torch = SimpleNamespace(
        bfloat16="BF16",
        float16="FP16",
        cuda=SimpleNamespace(
            get_device_capability=lambda: (7, 5),
            is_bf16_supported=lambda: True,
        ),
    )

    assert train_v2_mod._select_cuda_precision(fake_l4_torch) == (
        "BF16",
        True,
        False,
    )
    assert train_v2_mod._select_cuda_precision(fake_t4_emulation_torch) == (
        "FP16",
        False,
        True,
    )


def test_compute_masked_lm_loss_matches_full_ce_and_gradients() -> None:
    from types import SimpleNamespace

    import torch
    from torch import nn
    from torch.nn import functional

    torch.manual_seed(42)
    batch_size, seq_len, hidden_dim, vocab_size = 2, 16, 8, 32

    class _Backbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab_size, hidden_dim)
            self.proj = nn.Linear(hidden_dim, hidden_dim)

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            use_cache: bool = False,
        ) -> SimpleNamespace:
            _ = (attention_mask, use_cache)
            return SimpleNamespace(last_hidden_state=self.proj(self.embed(input_ids)))

    class _SpyLinear(nn.Linear):
        def __init__(self) -> None:
            super().__init__(hidden_dim, vocab_size, bias=False)
            self.last_input_shape: tuple[int, ...] = ()

        def forward(self, input: torch.Tensor) -> torch.Tensor:
            self.last_input_shape = tuple(input.shape)
            return super().forward(input)

    class _ToyCausalLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = _Backbone()
            self.lm_head = _SpyLinear()

        def get_output_embeddings(self) -> nn.Module:
            return self.lm_head

    model_masked = _ToyCausalLM()
    model_full = _ToyCausalLM()
    model_full.load_state_dict(model_masked.state_dict())

    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len))
    attention_mask = torch.ones_like(input_ids)
    labels = input_ids.clone()
    labels[:, :10] = -100
    n_active = int(labels[:, 1:].ne(-100).sum().item())
    assert n_active == batch_size * 6

    inputs = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }
    loss_masked = train_v2_mod.compute_masked_lm_loss(model_masked, inputs)
    assert model_masked.lm_head.last_input_shape == (n_active, hidden_dim)

    full_hidden = model_full.model(input_ids, attention_mask=attention_mask).last_hidden_state
    full_logits = model_full.lm_head(full_hidden).float()
    loss_full = functional.cross_entropy(
        full_logits[:, :-1, :].reshape(-1, vocab_size),
        labels[:, 1:].reshape(-1),
        ignore_index=-100,
        reduction="mean",
    )
    assert torch.allclose(loss_masked, loss_full, atol=1e-6)

    loss_masked.backward()
    loss_full.backward()
    for (name_m, p_m), (name_f, p_f) in zip(
        model_masked.named_parameters(), model_full.named_parameters(), strict=True
    ):
        assert name_m == name_f
        assert p_m.grad is not None and p_f.grad is not None
        assert torch.allclose(p_m.grad, p_f.grad, atol=1e-5)

    # Verify num_items_in_batch sum-reduction scaling.
    model_masked.zero_grad(set_to_none=True)
    num_items = torch.tensor(24.0)
    loss_scaled = train_v2_mod.compute_masked_lm_loss(
        model_masked, inputs, num_items_in_batch=num_items
    )
    expected_scaled = (
        functional.cross_entropy(
            full_logits[:, :-1, :].reshape(-1, vocab_size),
            labels[:, 1:].reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
        / num_items
    )
    assert torch.allclose(loss_scaled, expected_scaled, atol=1e-6)


def test_outdoor_waistcoat_intervening_tokens_and_contradiction_clarify_norm() -> None:
    from styleos.expander.guardrails import (
        apply_serving_guardrails,
        repair_branch_semantics,
    )

    # 1. Quilted/fleece vest with intervening tokens stays Jacket under Jacket...
    jacket_vest = ExpanderDecision.model_validate_json(
        json.dumps(
            {
                "kind": "plan",
                "lookup": None,
                "question": None,
                "plan": {
                    "interpretation": "Navy sleeveless quilted or fleece vest.",
                    "hard_constraints": {
                        "budget": None,
                        "required_categories": [],
                        "excluded_categories": [],
                        "color_families": ["navy"],
                        "required_materials": [],
                        "excluded_attributes": [],
                    },
                    "searches": [
                        {
                            "role": "outerwear",
                            "distinctive": True,
                            "categories": ["Jacket"],
                            "description": "Navy quilted or fleece zip-front sleeveless vest",
                            "materials": [],
                            "color_families": ["navy"],
                        }
                    ],
                },
            }
        )
    )
    rep_j, acts_j = repair_branch_semantics(
        jacket_vest,
        "finance bro look",
        allowed_categories=HM_MENSWEAR_CATEGORIES,
    )
    assert rep_j.plan is not None
    assert rep_j.plan.searches[0].categories == ["Jacket"]
    assert acts_j == ()

    # ...and realigns from Tailored Waistcoat -> Outdoor Waistcoat.
    tailored_vest = jacket_vest.model_copy(
        update={
            "plan": jacket_vest.plan.model_copy(  # type: ignore[union-attr]
                update={
                    "searches": [
                        jacket_vest.plan.searches[0].model_copy(  # type: ignore[union-attr]
                            update={"categories": ["Tailored Waistcoat"]}
                        )
                    ]
                }
            )
        }
    )
    rep_t, acts_t = repair_branch_semantics(
        tailored_vest,
        "finance bro look",
        allowed_categories=HM_MENSWEAR_CATEGORIES,
    )
    assert rep_t.plan is not None
    assert rep_t.plan.searches[0].categories == ["Outdoor Waistcoat"]
    assert "realigned_branch_category:Tailored Waistcoat->Outdoor Waistcoat" in acts_t

    # 2. Nonsensical clarify question on direct contradiction gets normalized...
    bad_clarify = json.dumps(
        {
            "kind": "clarify",
            "plan": None,
            "lookup": None,
            "question": "¿Qué tipo de falda de seda buscas?",
        },
        ensure_ascii=False,
    )
    norm_raw, norm_rep = apply_serving_guardrails(
        bad_clarify,
        "falda de seda sin seda",
        allowed_categories=HM_MENSWEAR_CATEGORIES,
    )
    assert "normalized_contradiction_clarify" in norm_rep.actions
    assert "contradictorios" in json.loads(norm_raw)["question"].casefold()

    # ...while a valid conflict-resolving question is preserved untouched.
    good_clarify = json.dumps(
        {
            "kind": "clarify",
            "plan": None,
            "lookup": None,
            "question": "Hay una contradicción entre seda y sin seda: ¿prefieres mantener seda o excluirla?",
        },
        ensure_ascii=False,
    )
    kept_raw, kept_rep = apply_serving_guardrails(
        good_clarify,
        "falda de seda sin seda",
        allowed_categories=HM_MENSWEAR_CATEGORIES,
    )
    assert "normalized_contradiction_clarify" not in kept_rep.actions
    assert json.loads(kept_raw)["question"] == json.loads(good_clarify)["question"]


def test_bilingual_extended_negations_and_positive_control() -> None:
    from styleos.retrieval.constraints import (
        detect_direct_query_contradictions,
        extract_constraints,
    )

    q_bautizo = (
        "tengo el bautizo de mi primo y quiero ir formal pero tampoco de traje"
    )
    c_b = extract_constraints(q_bautizo)
    assert c_b.required_types == ()
    assert "Blazer" in c_b.excluded_types
    assert "Tailored Waistcoat" in c_b.excluded_types
    assert detect_direct_query_contradictions(q_bautizo) == ()

    q_es = "elegante pero sin blazer"
    c_es = extract_constraints(q_es)
    assert "Blazer" in c_es.excluded_types
    assert detect_direct_query_contradictions(q_es) == ()

    q_en = "smart formal outfit without a suit or blazer"
    c_en = extract_constraints(q_en)
    assert "Blazer" in c_en.excluded_types
    assert detect_direct_query_contradictions(q_en) == ()

    q_not = "formal, not a suit"
    c_not = extract_constraints(q_not)
    assert "Blazer" in c_not.excluded_types
    assert detect_direct_query_contradictions(q_not) == ()

    # Positive control: bare "not" must not negate subsequent positive garments/materials.
    q_pos = "not too bright blue linen shirt"
    c_pos = extract_constraints(q_pos)
    assert "Shirt" in c_pos.required_types
    assert "linen" in c_pos.required_materials
    assert c_pos.excluded_types == ()
