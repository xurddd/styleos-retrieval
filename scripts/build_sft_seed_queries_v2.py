"""Generate balanced, leakage-free bilingual v2 seed queries for 3-way expander SFT."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from styleos.expander.synthetic_data import normalize_for_dedup
from styleos.expander.synthetic_data_v2 import (
    generate_v2_seed_queries,
    normalize_family_id,
)

DEFAULT_BENCHMARK_V1 = ROOT / "configs/evaluation/studies/open-expander-benchmark-v1.json"
DEFAULT_BENCHMARK_V2 = ROOT / "configs/evaluation/studies/open-expander-benchmark-v2.json"
DEFAULT_M1_CASES = ROOT / "configs/evaluation/studies/vinted-m1-eval-cases.json"
DEFAULT_OUT = ROOT / "data/derived/expander-v2/seeds"

HELDOUT_FAMILY_SLICES: frozenset[str] = frozenset(
    {
        "entity_lookup_pass1",
        "grounded_lookup_pass2",
        "clarify_ambiguous_or_nonsense",
        "grounded_no_results_pass2",
    }
)


def _load_cases(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required reference benchmark file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    cases = data.get("cases") if isinstance(data, dict) else None
    if not isinstance(cases, list) or not cases:
        raise ValueError(f"Reference file contains zero cases: {path}")
    return [row for row in cases if isinstance(row, dict)]


def load_forbidden_queries(paths: tuple[Path, ...]) -> tuple[str, ...]:
    """Fail-closed extraction of all benchmark queries that must never appear in training."""

    queries: list[str] = []
    for path in paths:
        rows = _load_cases(path)
        reference_queries = [
            row["query"]
            for row in rows
            if isinstance(row.get("query"), str) and normalize_for_dedup(row["query"])
        ]
        if not reference_queries:
            raise ValueError(f"Reference file contains zero queries: {path}")
        queries.extend(reference_queries)
    return tuple(queries)


def load_heldout_families(benchmark_v2_path: Path) -> tuple[str, ...]:
    """Fail-closed extraction of held-out entity/nonsense family_ids and canonical IDs."""

    rows = _load_cases(benchmark_v2_path)
    families: list[str] = []
    for row in rows:
        slice_name = row.get("slice")
        family_id = row.get("family_id")
        if slice_name in HELDOUT_FAMILY_SLICES:
            if not isinstance(family_id, str) or not family_id.strip():
                raise ValueError(
                    f"Benchmark v2 case {row.get('id')} in slice '{slice_name}' is missing family_id"
                )
            families.append(family_id.strip())
            canonical_id = row.get("canonical_entity_id")
            if isinstance(canonical_id, str) and canonical_id.strip():
                families.append(canonical_id.strip())
    if not families:
        raise ValueError(
            f"Benchmark v2 contains zero held-out family_ids: {benchmark_v2_path}"
        )
    return tuple(sorted(set(families)))


def build_v2_seeds(
    *,
    output_dir: Path = DEFAULT_OUT,
    target_count: int = 3000,
    seed: int = 2026,
    benchmark_v1_path: Path = DEFAULT_BENCHMARK_V1,
    benchmark_v2_path: Path = DEFAULT_BENCHMARK_V2,
    m1_path: Path = DEFAULT_M1_CASES,
) -> dict[str, object]:
    """Build v2 SFT seeds and write seeds.jsonl + manifest.json with isolation assertions."""

    reference_paths = (
        ("benchmark_v1", benchmark_v1_path),
        ("benchmark_v2", benchmark_v2_path),
        ("m1", m1_path),
    )
    forbidden_queries = load_forbidden_queries(
        tuple(path for _, path in reference_paths)
    )
    forbidden_families = load_heldout_families(benchmark_v2_path)

    seeds = generate_v2_seed_queries(
        target_count=target_count,
        seed=seed,
        forbidden_queries=forbidden_queries,
        forbidden_families=forbidden_families,
    )

    forbidden_q_norm = {normalize_for_dedup(q) for q in forbidden_queries}
    query_leaks = [
        item.seed_id
        for item in seeds
        if normalize_for_dedup(item.query) in forbidden_q_norm
    ]
    if query_leaks:
        raise AssertionError(f"Query leakage detected in v2 seeds: {query_leaks[:10]}")

    forbidden_family_set = set(forbidden_families)
    forbidden_family_norm = {
        normalize_family_id(fam)
        for fam in forbidden_families
        if normalize_family_id(fam)
    }
    family_leaks = [
        item.seed_id
        for item in seeds
        if item.family_id in forbidden_family_set
        or normalize_family_id(item.family_id) in forbidden_family_norm
    ]
    if family_leaks:
        raise AssertionError(
            f"Held-out family_id overlap detected in v2 seeds: {family_leaks[:10]}"
        )

    canonical_leaks = [
        item.seed_id
        for item in seeds
        if item.canonical_entity_id is not None
        and (
            item.canonical_entity_id in forbidden_family_set
            or normalize_family_id(item.canonical_entity_id) in forbidden_family_norm
        )
    ]
    if canonical_leaks:
        raise AssertionError(
            f"Held-out canonical_entity_id overlap detected in v2 seeds: {canonical_leaks[:10]}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    seeds_path = output_dir / "seeds.jsonl"
    jsonl = "".join(
        json.dumps(item.as_dict(), ensure_ascii=False) + "\n" for item in seeds
    )
    seeds_path.write_text(jsonl, encoding="utf-8")

    pair_ids = {
        item.contrastive_pair_id
        for item in seeds
        if item.contrastive_pair_id is not None
    }
    contrastive_seed_count = sum(
        1 for item in seeds if item.contrastive_pair_id is not None
    )
    canonical_entities = {
        normalize_family_id(item.canonical_entity_id)
        for item in seeds
        if item.canonical_entity_id is not None
        and normalize_family_id(item.canonical_entity_id)
    }

    manifest: dict[str, object] = {
        "schema_version": "2",
        "target_count": target_count,
        "count": len(seeds),
        "seed": seed,
        "forbidden_reference_count": len(forbidden_queries),
        "forbidden_family_count": len(forbidden_families),
        "canonical_entity_count": len(canonical_entities),
        "references": {
            name: {
                "path": str(path),
                "sha256": "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest(),
                "query_count": len(load_forbidden_queries((path,))),
            }
            for name, path in reference_paths
        },
        "leakage_count": 0,
        "heldout_family_overlap_count": 0,
        "heldout_canonical_overlap_count": 0,
        "by_slice": dict(sorted(Counter(item.slice for item in seeds).items())),
        "by_expected_kind": dict(
            sorted(Counter(item.expected_kind for item in seeds).items())
        ),
        "by_language": dict(sorted(Counter(item.language for item in seeds).items())),
        "by_taxonomy_mode": dict(
            sorted(Counter(item.taxonomy_mode for item in seeds).items())
        ),
        "contrastive_pair_count": len(pair_ids),
        "contrastive_seed_count": contrastive_seed_count,
        "seeds_sha256": "sha256:" + hashlib.sha256(jsonl.encode("utf-8")).hexdigest(),
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-count", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    manifest = build_v2_seeds(
        output_dir=args.output_dir,
        target_count=args.target_count,
        seed=args.seed,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
