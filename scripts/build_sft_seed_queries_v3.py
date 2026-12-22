"""Generate price-free, leakage-free bilingual v3 delta seeds for search-bar SFT."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from build_sft_seed_queries_v2 import (
    DEFAULT_BENCHMARK_V1,
    DEFAULT_BENCHMARK_V2,
    DEFAULT_M1_CASES,
    load_forbidden_queries,
    load_heldout_families,
)

from styleos.expander.synthetic_data import normalize_for_dedup
from styleos.expander.synthetic_data_v2 import normalize_family_id
from styleos.expander.synthetic_data_v3 import (
    ATELIER_CATALOG_CATEGORIES,
    contains_price_token,
    generate_v3_seed_queries,
)

DEFAULT_AUDIT_OOD = ROOT / "configs/evaluation/studies/expander-v2-audit-ood-v1.json"
DEFAULT_OUT = ROOT / "data/derived/expander-v2/seeds-v3"


def _fold_token(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    ascii_text = decomposed.encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", " ", ascii_text).strip()


def load_audit_ood_guards(
    audit_ood_path: Path,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], frozenset[str]]:
    """Fail-closed extraction of queries, canonical IDs, entity tokens, and custom categories."""

    if not audit_ood_path.is_file():
        raise FileNotFoundError(f"Audit OOD suite not found: {audit_ood_path}")
    payload = json.loads(audit_ood_path.read_text(encoding="utf-8"))
    cases = payload.get("cases") if isinstance(payload, dict) else None
    if not isinstance(cases, list) or not cases:
        raise ValueError(f"Audit OOD suite contains zero cases: {audit_ood_path}")

    queries: list[str] = []
    families: set[str] = set()
    tokens: set[str] = set()
    for case in cases:
        if not isinstance(case, dict):
            continue
        q = case.get("query")
        if isinstance(q, str) and normalize_for_dedup(q):
            queries.append(q)
        cid = case.get("canonical_entity_id")
        if isinstance(cid, str) and cid.strip():
            families.add(cid.strip())
        for field in ("expected_lookup_tokens", "expected_cache_key_aliases"):
            raw = case.get(field)
            if isinstance(raw, list):
                for item in raw:
                    if isinstance(item, str):
                        tok = _fold_token(item)
                        if len(tok) >= 4:
                            tokens.add(tok)

    custom_cats: set[str] = set()
    custom_taxonomies = payload.get("custom_taxonomies")
    if isinstance(custom_taxonomies, dict):
        for cats in custom_taxonomies.values():
            if isinstance(cats, list):
                custom_cats.update(str(c).strip().casefold() for c in cats)

    if not queries or not tokens:
        raise ValueError(f"Audit OOD guard extraction empty for: {audit_ood_path}")
    return (
        tuple(queries),
        tuple(sorted(families)),
        tuple(sorted(tokens)),
        frozenset(custom_cats),
    )


def build_v3_seeds(
    *,
    output_dir: Path = DEFAULT_OUT,
    target_count: int = 1400,
    seed: int = 202603,
    benchmark_v1_path: Path = DEFAULT_BENCHMARK_V1,
    benchmark_v2_path: Path = DEFAULT_BENCHMARK_V2,
    m1_path: Path = DEFAULT_M1_CASES,
    audit_ood_path: Path = DEFAULT_AUDIT_OOD,
) -> dict[str, Any]:
    """Generate v3 delta SFT seeds with fail-closed zero-leakage assertions vs 4 studies."""

    reference_paths = (
        ("benchmark_v1", benchmark_v1_path),
        ("benchmark_v2", benchmark_v2_path),
        ("m1", m1_path),
    )
    forbidden_queries = list(
        load_forbidden_queries(tuple(path for _, path in reference_paths))
    )
    forbidden_families = set(load_heldout_families(benchmark_v2_path))

    # Also include canonical_entity_id across ALL v2 cases without printing any query text.
    v2_payload = json.loads(benchmark_v2_path.read_text(encoding="utf-8"))
    for case in v2_payload.get("cases", []):
        if isinstance(case, dict) and case.get("canonical_entity_id"):
            forbidden_families.add(str(case["canonical_entity_id"]).strip())

    audit_queries, audit_families, audit_tokens, audit_custom_cats = (
        load_audit_ood_guards(audit_ood_path)
    )
    forbidden_queries.extend(audit_queries)
    forbidden_families.update(audit_families)

    atelier_overlap = {
        c.strip().casefold() for c in ATELIER_CATALOG_CATEGORIES
    } & audit_custom_cats
    if atelier_overlap:
        raise AssertionError(
            f"atelier_catalog overlaps audit-ood-v1 custom_boutique: {sorted(atelier_overlap)}"
        )

    seeds = generate_v3_seed_queries(
        target_count=target_count,
        seed=seed,
        forbidden_queries=tuple(forbidden_queries),
        forbidden_families=tuple(sorted(forbidden_families)),
        forbidden_entity_tokens=audit_tokens,
    )

    forbidden_q_norm = {normalize_for_dedup(q) for q in forbidden_queries}
    forbidden_fam_norm = {
        normalize_family_id(f) for f in forbidden_families if normalize_family_id(f)
    }

    query_leaks = [
        s.seed_id for s in seeds if normalize_for_dedup(s.query) in forbidden_q_norm
    ]
    family_leaks = [
        s.seed_id for s in seeds if normalize_family_id(s.family_id) in forbidden_fam_norm
    ]
    canonical_leaks = [
        s.seed_id
        for s in seeds
        if s.canonical_entity_id
        and normalize_family_id(s.canonical_entity_id) in forbidden_fam_norm
    ]
    token_leaks: list[tuple[str, str]] = []
    for s in seeds:
        haystack = _fold_token(f"{s.query} {(s.expected_cache_key or '').replace('_', ' ')}")
        for tok in audit_tokens:
            if re.search(rf"(?<![a-z0-9]){re.escape(tok)}(?![a-z0-9])", haystack):
                token_leaks.append((s.seed_id, tok))
                break
    price_leaks = [s.seed_id for s in seeds if contains_price_token(s.query)]

    if query_leaks:
        raise AssertionError(f"Query leakage detected in v3 seeds: {query_leaks[:10]}")
    if family_leaks:
        raise AssertionError(f"Family leakage detected in v3 seeds: {family_leaks[:10]}")
    if canonical_leaks:
        raise AssertionError(
            f"Canonical entity leakage detected in v3 seeds: {canonical_leaks[:10]}"
        )
    if token_leaks:
        raise AssertionError(
            f"Audit entity token leakage detected in v3 seeds: {token_leaks[:10]}"
        )
    if price_leaks:
        raise AssertionError(f"Price tokens detected in v3 seeds: {price_leaks[:10]}")

    # Word-length diagnostics including <=6 word distribution by expected_kind.
    le6_by_kind = Counter(
        s.expected_kind for s in seeds if len(s.query.split()) <= 6
    )
    total_le6 = sum(le6_by_kind.values())

    output_dir.mkdir(parents=True, exist_ok=True)
    seeds_path = output_dir / "seeds.jsonl"
    jsonl = "".join(
        json.dumps(item.as_dict(), ensure_ascii=False) + "\n" for item in seeds
    )
    seeds_path.write_text(jsonl, encoding="utf-8")

    manifest: dict[str, Any] = {
        "schema_version": "3",
        "target_count": target_count,
        "count": len(seeds),
        "seed": seed,
        "forbidden_reference_count": len(forbidden_queries),
        "forbidden_family_count": len(forbidden_families),
        "forbidden_audit_entity_token_count": len(audit_tokens),
        "query_leakage_count": 0,
        "family_overlap_count": 0,
        "canonical_overlap_count": 0,
        "audit_entity_token_leakage_count": 0,
        "audit_custom_boutique_category_overlap": 0,
        "price_token_count": 0,
        "by_slice": dict(sorted(Counter(s.slice for s in seeds).items())),
        "by_expected_kind": dict(sorted(Counter(s.expected_kind for s in seeds).items())),
        "by_language": dict(sorted(Counter(s.language for s in seeds).items())),
        "by_taxonomy_mode": dict(sorted(Counter(s.taxonomy_mode for s in seeds).items())),
        "le_6_words_total": total_le6,
        "le_6_words_by_kind": dict(sorted(le6_by_kind.items())),
        "clarify_share_of_le_6_words": round(le6_by_kind["clarify"] / total_le6, 4)
        if total_le6
        else 0.0,
        "seeds_sha256": "sha256:" + hashlib.sha256(jsonl.encode("utf-8")).hexdigest(),
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-count", type=int, default=1400)
    parser.add_argument("--seed", type=int, default=202603)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    manifest = build_v3_seeds(
        output_dir=args.output_dir,
        target_count=args.target_count,
        seed=args.seed,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
