"""Benchmark retrieval parity against Dec 1-5 Terra Gold plans and top-10 H&M outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import serve_styleos as ss
from attribute_ranker import AttributeRanker, repair_padded_vests
from audit_expander_e2e import _llama_server_context
from run_cultural_demo_r19 import demo
from run_owner_query_gallery import gallery_products

from styleos.expander.cache import ExpanderOrchestrator, StyleCache
from styleos.expander.contract import build_json_schema
from styleos.expander.cultural_glossary import load_cultural_glossary
from styleos.retrieval.constraints import (
    _LOGO_APPEARANCES,
    _LOGO_TEXT_PATTERN,
    _MATERIAL_TEXT_PATTERNS,
)

DEFAULT_STUDY = (
    demo.ROOT / "configs/evaluation/studies/gold-retrieval-parity-r1.json"
)
DEFAULT_OUTPUT_ROOT = demo.ROOT / "data/derived/expander-v2/retrieval-parity"
FILLER_RE = re.compile(
    r"\b(?:suitable for|ideal for|perfect for|in a neutral tone|versatile neutral shade)\b",
    re.IGNORECASE,
)
ROLE_BY_TYPE: dict[str, str] = {
    "Jacket": "outerwear",
    "Coat": "outerwear",
    "Blazer": "outerwear",
    "Outdoor Waistcoat": "outerwear",
    "Tailored Waistcoat": "outerwear",
    "Shirt": "top",
    "T-shirt": "top",
    "Polo shirt": "top",
    "Sweater": "top",
    "Cardigan": "top",
    "Hoodie": "top",
    "Top": "top",
    "Vest top": "top",
    "Trousers": "bottom",
    "Jeans": "bottom",
    "Shorts": "bottom",
    "Boots": "footwear",
    "Bootie": "footwear",
    "Flat shoes": "footwear",
    "Flat shoe": "footwear",
    "Other shoe": "footwear",
    "Sneakers": "footwear",
}
ARM_DEFAULT_DIRS = {
    "terra-dec4": "arm0a-terra-dec4",
    "terra-a81c5b3": "arm0b-terra-a81c5b3",
    "slm-live": "arm0c-slm-v3-a81c5b3",
}


def _adapt_terra_plan(
    raw_plan: dict[str, Any], vocabulary: set[str]
) -> dict[str, Any]:
    searches: list[dict[str, Any]] = []
    for idx, search in enumerate(raw_plan.get("searches", [])):
        raw_types = list(search.get("types") or ())
        mapped_types: list[str] = []
        for t in raw_types:
            if t in vocabulary:
                mapped_types.append(t)
            elif t == "Flat shoe" and "Flat shoes" in vocabulary:
                mapped_types.append("Flat shoes")
            elif t == "Cross-body bag" and "Bag" in vocabulary:
                mapped_types.append("Bag")
            elif t == "Necklace" and "Necklace" in vocabulary:
                mapped_types.append("Necklace")
            elif t in vocabulary:
                mapped_types.append(t)
        if not mapped_types:
            mapped_types = raw_types
        first = mapped_types[0] if mapped_types else ""
        searches.append(
            {
                "role": ROLE_BY_TYPE.get(first, "accessory"),
                "distinctive": idx < 2,
                "description": str(search.get("description") or ""),
                "types": mapped_types,
                "categories": mapped_types,
                "materials": [],
                "color_families": [],
            }
        )
    return {
        "interpretation": str(raw_plan.get("interpretation") or ""),
        "hard_constraints": {
            "budget": None,
            "required_categories": [],
            "excluded_categories": [],
            "color_families": [],
            "required_materials": [],
            "excluded_attributes": [],
        },
        "searches": searches,
    }


def _count_fillers(plan: dict[str, Any] | None) -> int:
    if not plan:
        return 0
    return sum(
        len(FILLER_RE.findall(str(branch.get("description") or "")))
        for branch in plan.get("searches", [])
    )


def _check_signatures(
    products: list[dict[str, Any]], checks: list[dict[str, Any]]
) -> tuple[int, int, dict[str, bool]]:
    if not checks:
        return 0, 0, {}
    details: dict[str, bool] = {}
    hits = 0
    for chk in checks:
        name = str(chk["name"])
        types = {str(t).casefold() for t in chk.get("types") or ()}
        colors = {str(c).casefold() for c in chk.get("colors") or ()}
        keywords = [str(k).casefold() for k in chk.get("keywords") or ()]
        matched = False
        for prod in products:
            ptype = str(prod.get("type") or "").casefold()
            pcolor = str(prod.get("color") or "").casefold()
            text = f"{prod.get('name', '')} {prod.get('description', '')}".casefold()
            if types and ptype not in types:
                continue
            if colors and pcolor not in colors:
                continue
            if keywords and not any(kw in text for kw in keywords):
                continue
            matched = True
            break
        details[name] = matched
        if matched:
            hits += 1
    return hits, len(checks), details


def _check_constraint_violations(
    products: list[dict[str, Any]],
    catalogue: dict[str, dict[str, Any]],
    case: dict[str, Any],
) -> list[str]:
    violations: list[str] = []
    excluded_types = {str(t).casefold() for t in case.get("excluded_types") or ()}
    req_mats = [str(m).casefold() for m in case.get("required_materials") or ()]
    no_logos = bool(case.get("no_logos"))
    for prod in products:
        cid = f"hm:{prod['id']}"
        row = catalogue.get(cid, prod)
        ptype = str(row.get("product_type_name") or prod.get("type") or "")
        blob = (
            f"{row.get('product_name', '')} {row.get('graphical_appearance_name', '')} "
            f"{row.get('detail_description', '')}"
        )
        if ptype.casefold() in excluded_types:
            violations.append(f"excluded_type:{prod['id']}:{ptype}")
        if no_logos and (
            str(row.get("graphical_appearance_name") or "") in _LOGO_APPEARANCES
            or _LOGO_TEXT_PATTERN.search(blob) is not None
        ):
            violations.append(f"logo_violation:{prod['id']}")
        if req_mats and (
            ROLE_BY_TYPE.get(ptype) in {"outerwear", "top", "bottom"}
            or ptype in {"Dress", "Skirt", "Suit", "Jumpsuit", "Garment Set", "Dungarees"}
        ):
            has_any = any(
                (
                    _MATERIAL_TEXT_PATTERNS[m].search(blob) is not None
                    if m in _MATERIAL_TEXT_PATTERNS
                    else m in blob.casefold()
                )
                for m in req_mats
            )
            if not has_any:
                violations.append(f"missing_material:{prod['id']}:{','.join(req_mats)}")
    return violations


def _build_combined_vectors(matrices: Any) -> dict[str, np.ndarray]:
    combined = 0.5 * (matrices.text + matrices.image)
    norms = np.linalg.norm(combined, axis=1, keepdims=True)
    norms = np.where(norms > 1e-8, norms, 1.0)
    normalized = combined / norms
    return {
        cid: normalized[idx]
        for idx, cid in enumerate(matrices.canonical_ids)
    }


def _greedy_bipartite_cosine(
    ids_a: list[str], ids_b: list[str], vec_map: dict[str, np.ndarray]
) -> float:
    va = [vec_map[cid] for cid in ids_a if cid in vec_map]
    vb = [vec_map[cid] for cid in ids_b if cid in vec_map]
    if not va or not vb:
        return 0.0
    mat = np.asarray(va, dtype=np.float32) @ np.asarray(vb, dtype=np.float32).T
    pairs: list[tuple[float, int, int]] = []
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            pairs.append((float(mat[i, j]), i, j))
    pairs.sort(key=lambda item: item[0], reverse=True)
    used_a: set[int] = set()
    used_b: set[int] = set()
    scores: list[float] = []
    target = min(len(va), len(vb))
    for score, i, j in pairs:
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        scores.append(score)
        if len(scores) >= target:
            break
    return round(sum(scores) / len(scores), 4) if scores else 0.0


def _attach_parity_metrics(
    arm_report: dict[str, Any],
    ref_report: dict[str, Any] | None,
    vec_map: dict[str, np.ndarray],
) -> None:
    if ref_report is None:
        return
    ref_by_id = {c["id"]: c for c in ref_report["cases"] if not c.get("skipped")}
    for case in arm_report["cases"]:
        if case.get("skipped") or case["id"] not in ref_by_id:
            continue
        ref_case = ref_by_id[case["id"]]
        ids_a = [f"hm:{p['id']}" for p in case["products"]]
        ids_b = [f"hm:{p['id']}" for p in ref_case["products"]]
        set_a, set_b = set(ids_a), set(ids_b)
        types_a = {str(p.get("type") or "") for p in case["products"]}
        types_b = {str(p.get("type") or "") for p in ref_case["products"]}
        case["id_overlap_at_10"] = len(set_a & set_b)
        union_types = types_a | types_b
        case["type_jaccard"] = (
            round(len(types_a & types_b) / len(union_types), 4) if union_types else 0.0
        )
        case["mean_embedding_cosine_to_terra_top10"] = _greedy_bipartite_cosine(
            ids_a, ids_b, vec_map
        )

    gold_cases = [
        c for c in arm_report["cases"] if c["category"].startswith("gold_") and not c.get("skipped")
    ]
    if gold_cases:
        with_ref = [c for c in gold_cases if "mean_embedding_cosine_to_terra_top10" in c]
        if with_ref:
            arm_report["summary"]["gold_mean_id_overlap_at_10"] = round(
                sum(c["id_overlap_at_10"] for c in with_ref) / len(with_ref), 3
            )
            arm_report["summary"]["gold_mean_type_jaccard"] = round(
                sum(c["type_jaccard"] for c in with_ref) / len(with_ref), 4
            )
            arm_report["summary"]["gold_mean_embedding_cosine_to_terra"] = round(
                sum(c["mean_embedding_cosine_to_terra_top10"] for c in with_ref)
                / len(with_ref),
                4,
            )


def _format_products(catalogue: dict[str, dict[str, Any]], ids: list[str]) -> list[dict[str, Any]]:
    products = gallery_products(catalogue, ids)
    for key, row in zip(ids, products, strict=True):
        row["image"] = f"/images/{row['id']}.jpg"
        row["description"] = catalogue[key].get("detail_description") or ""
    return products


def _write_arm_outputs(out_dir: Path, report: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    lines = [
        f"# Retrieval Parity Report — `{report['arm']}`",
        "",
        f"- **Model:** `{report.get('model_path') or 'terra-dec4-ledger'}`",
        f"- **Fake:** `{report['fake']}` | **Cases:** `{len(report['cases'])}`",
        f"- **Summary:** `{json.dumps(report['summary'], ensure_ascii=False)}`",
        "",
        "| Case | Kind | Prods | Types | Codes | Sig | Fillers | Viol | ID@10 | Jaccard | Cos | Latency ms |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c in report["cases"]:
        if c.get("skipped"):
            continue
        lines.append(
            f"| `{c['id']}` | `{c['kind']}` | {c['product_count']} | "
            f"{c['distinct_product_types']} | {c['distinct_product_codes']} | "
            f"{c['signature_hits']}/{c['signature_total']} | {c['filler_count']} | "
            f"{len(c['constraint_violations'])} | {c.get('id_overlap_at_10', '-')} | "
            f"{c.get('type_jaccard', '-')} | {c.get('mean_embedding_cosine_to_terra_top10', '-')} | "
            f"{c['latency_ms']} |"
        )
    lines.append("")
    for c in report["cases"]:
        if c.get("skipped"):
            continue
        lines.append(f"## {c['id']} — `{c['query']}`")
        if c.get("error"):
            lines.append(f"- **ERROR:** {c['error']} `{c.get('validation_errors')}`")
        if c.get("question"):
            lines.append(f"- **QUESTION:** {c['question']}")
        if c.get("guardrail_actions"):
            lines.append(f"- **GUARDRAILS:** `{c['guardrail_actions']}`")
        if c.get("plan"):
            for i, s in enumerate(c["plan"].get("searches", []), 1):
                lines.append(
                    f"  {i}. `{s.get('role', '-')}` `{s.get('types')}` — {s.get('description')}"
                )
        for p in c["products"]:
            lines.append(f"  - `{p['id']}` | **{p['name']}** | {p['type']} | {p['color']}")
        lines.append("")
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def _build_fake_fixture() -> tuple[Any, dict[str, dict[str, Any]]]:
    enc = ss._WarmEncoder(fake=True)
    dim = int(enc.encode(["probe"]).shape[1])
    catalogue = {
        "hm:0000000001": {
            "article_id": "0000000001",
            "product_code": "0000001",
            "product_name": "Beige Harrington Jacket",
            "product_type_name": "Jacket",
            "colour_group_name": "Beige",
            "perceived_colour_master_name": "Beige",
            "graphical_appearance_name": "Solid",
            "detail_description": "Lightweight beige Harrington jacket.",
        },
        "hm:0000000002": {
            "article_id": "0000000002",
            "product_code": "0000002",
            "product_name": "Navy Cotton Shirt",
            "product_type_name": "Shirt",
            "colour_group_name": "Dark Blue",
            "perceived_colour_master_name": "Blue",
            "graphical_appearance_name": "Solid",
            "detail_description": "Classic navy cotton oxford shirt.",
        },
        "hm:0000000003": {
            "article_id": "0000000003",
            "product_code": "0000003",
            "product_name": "Beige Linen Trousers",
            "product_type_name": "Trousers",
            "colour_group_name": "Beige",
            "perceived_colour_master_name": "Beige",
            "graphical_appearance_name": "Solid",
            "detail_description": "Straight beige linen chino trousers.",
        },
        "hm:0000000004": {
            "article_id": "0000000004",
            "product_code": "0000004",
            "product_name": "Brown Suede Desert Boot",
            "product_type_name": "Boots",
            "colour_group_name": "Yellowish Brown",
            "perceived_colour_master_name": "Brown",
            "graphical_appearance_name": "Solid",
            "detail_description": "Brown suede lace-up desert boot.",
        },
    }
    ids = list(catalogue)
    rng = np.random.default_rng(42)
    mat = rng.normal(size=(len(ids), dim)).astype(np.float32)
    mat /= np.linalg.norm(mat, axis=1, keepdims=True)
    matrices = type(
        "FakeMatrices",
        (),
        {
            "canonical_ids": ids,
            "text": mat,
            "image": mat,
            "generation_signature": "fake-parity",
        },
    )()
    return matrices, catalogue


def _summarize_arm(cases: list[dict[str, Any]]) -> dict[str, Any]:
    gold = [c for c in cases if c["category"].startswith("gold_") and not c.get("skipped")]
    probes = [c for c in cases if c["category"].startswith("probe_") and not c.get("skipped")]
    summary: dict[str, Any] = {
        "gold_total": len(gold),
        "gold_plan_ok": sum(1 for c in gold if c["kind"] == "plan" and c["valid"]),
        "gold_sig_hits": sum(c["signature_hits"] for c in gold),
        "gold_sig_total": sum(c["signature_total"] for c in gold),
        "gold_total_fillers": sum(c["filler_count"] for c in gold),
        "gold_avg_distinct_types": round(
            sum(c["distinct_product_types"] for c in gold) / len(gold), 2
        )
        if gold
        else 0.0,
        "gold_avg_distinct_codes": round(
            sum(c["distinct_product_codes"] for c in gold) / len(gold), 2
        )
        if gold
        else 0.0,
        "gold_avg_product_count": round(
            sum(c["product_count"] for c in gold) / len(gold), 2
        )
        if gold
        else 0.0,
        "gold_constraint_violations": sum(
            len(c["constraint_violations"]) for c in gold
        ),
        "gold_median_latency_ms": round(
            float(np.median([c["latency_ms"] for c in gold])), 1
        )
        if gold
        else 0.0,
        "probe_total": len(probes),
        "probe_expected_kind_ok": sum(
            1 for c in probes if c["kind"] == c["expected_kind"]
        ),
        "probe_constraint_violations": sum(
            len(c["constraint_violations"]) for c in probes
        ),
    }
    return summary


def run_benchmark(
    *,
    study_path: Path,
    arms: list[str],
    output_root: Path,
    fake: bool,
    model_path: Path,
    server_bin: Path,
    slm_out_name: str | None = None,
    cache_path: Path | None = None,
) -> dict[str, dict[str, Any]]:
    search_provider_name, search_api_key = ss._resolve_search_provider()
    study = json.loads(study_path.read_text(encoding="utf-8"))
    study_cases = list(study["cases"])

    if fake:
        matrices, catalogue = _build_fake_fixture()
    else:
        job = demo.load_embedding_job_config(demo.JOB)
        matrices = demo.official_products(job)
        catalogue = demo.catalog()

    vocabulary = ss._allowed_menswear_vocabulary(catalogue)
    vocab_set = set(vocabulary)
    shared_schema = build_json_schema(vocabulary, contract_version="v2")
    schema_sha256 = (
        "sha256:"
        + hashlib.sha256(
            json.dumps(shared_schema, sort_keys=True, separators=(",", ":")).encode(
                "utf-8"
            )
        ).hexdigest()
    )
    ranker = AttributeRanker(matrices, catalogue)
    catalog_index = ss._CatalogIndex(matrices, catalogue)
    encoder = ss._WarmEncoder(fake=fake)
    vec_map = _build_combined_vectors(matrices)

    reports: dict[str, dict[str, Any]] = {}
    ref_report: dict[str, Any] | None = None
    ref_file = output_root / ARM_DEFAULT_DIRS["terra-dec4"] / "report.json"
    if ref_file.is_file() and "terra-dec4" not in arms:
        ref_report = json.loads(ref_file.read_text(encoding="utf-8"))

    for arm in arms:
        out_name = (
            slm_out_name
            if arm == "slm-live" and slm_out_name
            else ARM_DEFAULT_DIRS[arm]
        )
        out_dir = output_root / out_name
        out_dir.mkdir(parents=True, exist_ok=True)
        arm_cases: list[dict[str, Any]] = []

        if arm in {"terra-dec4", "terra-a81c5b3"}:
            for case in study_cases:
                if "terra_gold_plan" not in case:
                    arm_cases.append({"id": case["id"], "category": case["category"], "skipped": True})
                    continue
                t0 = time.monotonic()
                plan = _adapt_terra_plan(case["terra_gold_plan"], vocab_set)
                raw_texts = [b["description"] for b in plan["searches"]]
                enc_texts = (
                    [ss._clean_embedding_description(t) for t in raw_texts]
                    if arm == "terra-a81c5b3" and hasattr(ss, "_clean_embedding_description")
                    else raw_texts
                )
                vectors = encoder.encode(enc_texts)
                if arm == "terra-dec4":
                    ids = demo.rank_branches(
                        matrices, catalogue, plan["searches"], vectors
                    )
                    ids = ranker.repair(ids, plan["searches"], vectors)
                    ids = repair_padded_vests(
                        matrices,
                        catalogue,
                        ranker,
                        ids,
                        plan["searches"],
                        vectors,
                        case["query"],
                    )
                else:
                    ids = ss._rank_local_expander_branches(
                        matrices,
                        catalogue,
                        catalog_index,
                        ranker,
                        plan,
                        vectors,
                        case["query"],
                        automatic=True,
                        ranking="r26",
                    )
                latency_ms = round((time.monotonic() - t0) * 1000.0, 1)
                products = _format_products(catalogue, ids)
                sig_hits, sig_total, sig_details = _check_signatures(
                    products, case.get("signature_checks") or []
                )
                violations = _check_constraint_violations(products, catalogue, case)
                arm_cases.append(
                    {
                        "id": case["id"],
                        "query": case["query"],
                        "category": case["category"],
                        "expected_kind": case["expected_kind"],
                        "kind": "plan",
                        "valid": True,
                        "errors": [],
                        "validation_errors": [],
                        "guardrail_actions": [],
                        "latency_ms": latency_ms,
                        "plan": plan,
                        "products": products,
                        "product_count": len(products),
                        "distinct_product_types": len({p["type"] for p in products}),
                        "distinct_product_codes": len(
                            {catalog_index.product_codes.get(f"hm:{p['id']}", p["id"]) for p in products}
                        ),
                        "filler_count": _count_fillers(plan),
                        "signature_hits": sig_hits,
                        "signature_total": sig_total,
                        "signature_details": sig_details,
                        "constraint_violations": violations,
                    }
                )
        elif arm == "slm-live":
            active_cache_path = (
                cache_path if cache_path is not None else out_dir / "cache.sqlite"
            )
            if active_cache_path.exists() and cache_path is None:
                active_cache_path.unlink()
            with ExitStack() as stack:
                if fake:
                    infer_fn = ss._make_fake_local_infer(vocabulary)
                    retry_infer_fn = infer_fn
                    web_lookup_fn = None
                    namespace = "parity-fake"
                else:
                    api_base, _pid, _peak_rss = stack.enter_context(
                        _llama_server_context(
                            server_bin=server_bin,
                            model_path=model_path,
                            ctx_size=4096,
                            gpu_layers=99,
                            log_path=out_dir / "llama-server.log",
                        )
                    )
                    schema = shared_schema
                    import threading

                    llama_lock = threading.Lock()
                    infer_fn = ss._make_llama_infer(
                        api_base=api_base,
                        schema=schema,
                        temperature=0.0,
                        seed=None,
                        lock=llama_lock,
                    )
                    retry_infer_fn = ss._make_llama_infer(
                        api_base=api_base,
                        schema=schema,
                        temperature=0.2,
                        seed=42,
                        lock=llama_lock,
                    )
                    web_lookup_fn = ss._build_web_lookup_fn(
                        search_provider_name, search_api_key
                    )
                    namespace = "parity-eval"
                cache = stack.enter_context(StyleCache(active_cache_path))
                glossary_cards = load_cultural_glossary()
                orchestrator = ExpanderOrchestrator(
                    infer_fn,
                    cache=cache,
                    web_lookup_fn=web_lookup_fn,
                    namespace=namespace,
                    apply_guardrails=True,
                    use_external_glossary=True,
                    glossary_cards=glossary_cards,
                    retry_infer_fn=retry_infer_fn,
                )
                search_fn = ss.make_search(
                    matrices,
                    catalogue,
                    None,
                    out_dir,
                    fake=fake,
                    ranking="r26",
                    planner="local-expander",
                    orchestrator=orchestrator,
                    encoder=encoder,
                )
                for case in study_cases:
                    t0 = time.monotonic()
                    res = search_fn("ideas", case["query"], True, 0)
                    latency_ms = round((time.monotonic() - t0) * 1000.0, 1)
                    products = res.get("products") or []
                    plan = res.get("plan")
                    kind = (
                        "plan"
                        if plan is not None
                        else "clarify"
                        if res.get("question")
                        else "error"
                    )
                    sig_hits, sig_total, sig_details = _check_signatures(
                        products, case.get("signature_checks") or []
                    )
                    violations = (
                        _check_constraint_violations(products, catalogue, case)
                        if products
                        else []
                    )
                    arm_cases.append(
                        {
                            "id": case["id"],
                            "query": case["query"],
                            "category": case["category"],
                            "expected_kind": case["expected_kind"],
                            "kind": kind,
                            "valid": kind != "error",
                            "error": res.get("error"),
                            "question": res.get("question"),
                            "errors": list(res.get("validation_errors") or ()),
                            "validation_errors": list(res.get("validation_errors") or ()),
                            "guardrail_actions": list(res.get("guardrail_actions") or ()),
                            "latency_ms": latency_ms,
                            "plan": plan,
                            "products": products,
                            "product_count": len(products),
                            "distinct_product_types": len({p["type"] for p in products}),
                            "distinct_product_codes": len(
                                {catalog_index.product_codes.get(f"hm:{p['id']}", p["id"]) for p in products}
                            ),
                            "filler_count": _count_fillers(plan),
                            "signature_hits": sig_hits,
                            "signature_total": sig_total,
                            "signature_details": sig_details,
                            "constraint_violations": violations,
                        }
                    )
        else:
            raise ValueError(f"Unsupported arm: {arm}")

        report: dict[str, Any] = {
            "arm": arm,
            "out_name": out_name,
            "fake": fake,
            "web_lookup": search_provider_name,
            "model_path": str(model_path) if arm == "slm-live" else None,
            "eval_metric_version": "2-apparel-scoped-materials",
            "vocabulary_count": len(vocabulary),
            "schema_sha256": schema_sha256,
            "summary": _summarize_arm(arm_cases),
            "cases": arm_cases,
        }
        if arm == "terra-dec4":
            ref_report = report
        _attach_parity_metrics(report, ref_report, vec_map)
        _write_arm_outputs(out_dir, report)
        reports[arm] = report
        print(
            f"[{arm}] -> {out_dir / 'summary.md'} | {json.dumps(report['summary'], ensure_ascii=False)}",
            flush=True,
        )
    return reports


def main() -> int:
    os.environ.pop("OPENAI_API_KEY", None)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=DEFAULT_STUDY)
    parser.add_argument(
        "--arms",
        default="terra-dec4,terra-a81c5b3,slm-live",
        help="Comma-separated arms from: terra-dec4, terra-a81c5b3, slm-live",
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--slm-out-name", default=None)
    parser.add_argument("--cache-path", type=Path, default=None)
    parser.add_argument("--model-path", type=Path, default=ss.DEFAULT_EXPANDER_MODEL)
    parser.add_argument("--server-bin", type=Path, default=ss.DEFAULT_LLAMA_SERVER)
    parser.add_argument("--fake", action="store_true")
    args = parser.parse_args()
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for arm in arms:
        if arm not in ARM_DEFAULT_DIRS:
            raise SystemExit(f"Unsupported arm: {arm}")
    run_benchmark(
        study_path=args.study,
        arms=arms,
        output_root=args.output_root,
        fake=args.fake,
        model_path=args.model_path,
        server_bin=args.server_bin,
        slm_out_name=args.slm_out_name,
        cache_path=args.cache_path,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
