"""Convert validated teacher generations into leakage-free ChatML SFT train/val splits."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from styleos.expander.contract import validate_decision_against_query
from styleos.expander.prompts import EXPANDER_SYSTEM_PROMPT, format_user_message
from styleos.expander.synthetic_data import normalize_for_dedup

DEFAULT_ACCEPTED = ROOT / "data/derived/expander-v1/teacher-qwen14b/accepted.jsonl"
DEFAULT_BENCHMARK = ROOT / "configs/evaluation/studies/open-expander-benchmark-v1.json"
DEFAULT_M1_CASES = ROOT / "configs/evaluation/studies/vinted-m1-eval-cases.json"
DEFAULT_OUT = ROOT / "data/derived/expander-v1/sft"


def _load_forbidden(paths: tuple[Path, ...]) -> set[str]:
    forbidden: set[str] = set()
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        cases = payload.get("cases") if isinstance(payload, dict) else None
        reference_rows = cases if isinstance(cases, list) else []
        reference_queries = {
            normalize_for_dedup(row["query"])
            for row in reference_rows
            if isinstance(row, dict)
            and isinstance(row.get("query"), str)
            and normalize_for_dedup(row["query"])
        }
        if not reference_queries:
            raise ValueError(f"Reference file contains zero queries: {path}")
        forbidden.update(reference_queries)
    return forbidden


def prepare_sft_splits(
    *,
    accepted_path: Path,
    output_dir: Path,
    val_ratio: float = 0.1,
    seed: int = 42,
    benchmark_path: Path = DEFAULT_BENCHMARK,
    m1_path: Path = DEFAULT_M1_CASES,
) -> dict[str, Any]:
    if not 0.0 < val_ratio < 0.5:
        raise ValueError("val_ratio must be in (0, 0.5)")
    forbidden = _load_forbidden((benchmark_path, m1_path))
    rows = [
        json.loads(line)
        for line in accepted_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError("accepted.jsonl is empty")

    seen_queries: set[str] = set()
    by_slice: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        allowed = row.get("allowed_categories")
        report = validate_decision_against_query(
            row["assistant_json"], row["query"], allowed_categories=allowed
        )
        if not report.valid or report.decision is None:
            raise ValueError(
                f"Invalid accepted row {row.get('seed_id')}: {report.errors}"
            )
        if (report.decision.kind == "clarify") != bool(row.get("expect_clarify")):
            raise ValueError(
                f"Accepted row kind does not match expect_clarify: {row.get('seed_id')}"
            )
        row["user_message"] = format_user_message(row["query"], allowed)
        row["family_id"] = row.get("family_id") or normalize_for_dedup(
            str(row.get("entity") or row["query"])
        )
        norm = normalize_for_dedup(row["query"])
        if norm in forbidden:
            raise ValueError(f"Leakage detected against benchmark: {row['query']}")
        if norm in seen_queries:
            continue
        seen_queries.add(norm)
        by_slice[str(row.get("slice", "unknown"))].append(row)

    rng = random.Random(seed)
    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    family_assignment: dict[str, bool] = {}
    for slice_name in sorted(by_slice):
        families: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in by_slice[slice_name]:
            families[row["family_id"]].append(row)
        family_ids = sorted(families)
        rng.shuffle(family_ids)
        n_val = (
            max(1, round(len(family_ids) * val_ratio)) if len(family_ids) >= 2 else 0
        )
        for index, family_id in enumerate(family_ids):
            is_val = family_assignment.setdefault(family_id, index < n_val)
            (val_rows if is_val else train_rows).extend(families[family_id])

    train_families = {row["family_id"] for row in train_rows}
    val_families = {row["family_id"] for row in val_rows}
    assert train_families.isdisjoint(val_families), (
        "Family leakage between train and val"
    )

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    def _to_chatml(row: dict[str, Any]) -> dict[str, Any]:
        allowed = row.get("allowed_categories")
        user_msg = format_user_message(row["query"], allowed)
        return {
            "id": row["seed_id"],
            "family_id": row["family_id"],
            "slice": row.get("slice"),
            "language": row.get("language"),
            "taxonomy_mode": row.get("taxonomy_mode"),
            "messages": [
                {"role": "system", "content": EXPANDER_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": row["assistant_json"]},
            ],
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    train_text = "".join(
        json.dumps(_to_chatml(r), ensure_ascii=False) + "\n" for r in train_rows
    )
    val_text = "".join(
        json.dumps(_to_chatml(r), ensure_ascii=False) + "\n" for r in val_rows
    )
    (output_dir / "train.jsonl").write_text(train_text, encoding="utf-8")
    (output_dir / "val.jsonl").write_text(val_text, encoding="utf-8")

    manifest = {
        "schema_version": "1",
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "leakage_checked_against": len(forbidden),
        "train_family_count": len(train_families),
        "val_family_count": len(val_families),
        "family_overlap_count": len(train_families & val_families),
        "train_by_slice": dict(Counter(r.get("slice") for r in train_rows)),
        "val_by_slice": dict(Counter(r.get("slice") for r in val_rows)),
        "train_sha256": "sha256:"
        + hashlib.sha256(train_text.encode("utf-8")).hexdigest(),
        "val_sha256": "sha256:" + hashlib.sha256(val_text.encode("utf-8")).hexdigest(),
    }
    (output_dir / "dataset-manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--accepted", type=Path, default=DEFAULT_ACCEPTED)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    manifest = prepare_sft_splits(
        accepted_path=args.accepted,
        output_dir=args.output_dir,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
