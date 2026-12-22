"""Convert validated v2 teacher generations into leakage-free ChatML SFT train/val splits."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", ROOT / "scripts", ROOT / "scripts/colab"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from build_sft_seed_queries_v2 import (
    DEFAULT_BENCHMARK_V1,
    DEFAULT_BENCHMARK_V2,
    DEFAULT_M1_CASES,
    load_forbidden_queries,
    load_heldout_families,
)
from distill_expander_v2_colab import _lookup_identity_errors

from styleos.expander.contract import (
    ExpanderDecision,
    GroundingState,
    find_unrequested_required_materials,
    validate_decision_against_query,
)
from styleos.expander.prompts import EXPANDER_V2_SYSTEM_PROMPT, format_v2_user_message
from styleos.expander.synthetic_data import normalize_for_dedup
from styleos.retrieval.constraints import extract_constraints

DEFAULT_ACCEPTED = ROOT / "data/derived/expander-v2/teacher/accepted.jsonl"
DEFAULT_OUT = ROOT / "data/derived/expander-v2/sft"

_TEACHER_HINT_MARKERS: tuple[str, ...] = (
    "teacher-only cultural reference",
    "glossary reference:",
    "style hint:",
    "anchor garments:",
    "supporting garments:",
    "avoid cues:",
    "palette:",
    "silhouettes:",
)


_SPANISH_DESC_TOKEN_RE = re.compile(
    r"\b(?:con|para|sin|negro|marrón|marron|blanco|azul|gris|algodón|algodon|"
    r"cuero|piel|ante|lana|lino|pana|zapatillas|mocasines|chaqueta|camisa|"
    r"camiseta|pantalón|pantalon|pantalones|sudadera|abrigo|vaqueros|botas|"
    r"corte|horma|suela|tejido|manga|cuello|estética|estilo|clásico|relajado|"
    r"oscuro|claro)\b",
    flags=re.IGNORECASE,
)
_SPANISH_NEG_CLAUSE_RE = re.compile(r"\bsin\s+\w+", flags=re.IGNORECASE)
_SPANISH_MATERIAL_RE = re.compile(
    r"\b(?:algodón|algodon|cuero|piel|ante|lana|lino|pana|franela|sarga|punto|"
    r"mezclilla|poliéster|poliester|nailon|seda|cachemir|borreguito|borrego|"
    r"terciopelo)\b",
    flags=re.IGNORECASE,
)


def _has_non_english_plan_text(decision: ExpanderDecision) -> bool:
    """Detect Spanish leakage in English-only plan descriptions or materials."""

    if decision.kind != "plan" or decision.plan is None:
        return False
    for branch in decision.plan.searches:
        if (
            len(_SPANISH_DESC_TOKEN_RE.findall(branch.description)) >= 2
            or _SPANISH_NEG_CLAUSE_RE.search(branch.description) is not None
        ):
            return True
        if any(_SPANISH_MATERIAL_RE.search(mat) for mat in branch.materials):
            return True
    return any(
        _SPANISH_MATERIAL_RE.search(mat)
        for mat in decision.plan.hard_constraints.required_materials
    )


def _normalize_entity_token(value: str) -> str:
    """Remove seed namespaces so entity identity cannot cross a split boundary."""

    value = (
        unicodedata.normalize("NFKD", value.casefold())
        .encode("ascii", "ignore")
        .decode("ascii")
    )
    value = re.sub(r"^(?:(?:v2|ent|gnd|nr|cult|aest|style):)+", "", value.strip())
    return re.sub(r"[^a-z0-9_]+", "_", value).strip("_")


class _UnionFind:
    """Disjoint-set structure keeping family_id and contrastive_pair_id atomic across splits."""

    def __init__(self, size: int) -> None:
        self._parent = list(range(size))

    def find(self, index: int) -> int:
        while self._parent[index] != index:
            self._parent[index] = self._parent[self._parent[index]]
            index = self._parent[index]
        return index

    def union(self, left: int, right: int) -> None:
        root_left = self.find(left)
        root_right = self.find(right)
        if root_left != root_right:
            if root_left < root_right:
                self._parent[root_right] = root_left
            else:
                self._parent[root_left] = root_right


def _assert_no_glossary_hint_leakage(
    *,
    system_prompt: str,
    user_message: str,
    teacher_glossary_hint: str | None,
    seed_id: str,
) -> None:
    lowered_system = system_prompt.casefold()
    lowered_user = user_message.casefold()
    for marker in _TEACHER_HINT_MARKERS:
        if marker in lowered_system or marker in lowered_user:
            raise ValueError(
                f"Teacher hint marker '{marker}' leaked into student prompt for {seed_id}"
            )
    if teacher_glossary_hint:
        cleaned_hint = " ".join(teacher_glossary_hint.strip().split()).casefold()
        if cleaned_hint and cleaned_hint in lowered_user:
            raise ValueError(
                f"teacher_glossary_hint leaked into student user message for {seed_id}"
            )


def _group_rows_atomically(
    rows: list[dict[str, Any]],
) -> list[list[dict[str, Any]]]:
    """Group rows sharing a family_id or contrastive_pair_id into atomic split components."""

    uf = _UnionFind(len(rows))
    first_by_identity: dict[tuple[str, str], int] = {}
    for idx, row in enumerate(rows):
        identities = [
            ("family", str(row["family_id"])),
            ("entity", _normalize_entity_token(str(row["family_id"]))),
            ("query", normalize_for_dedup(str(row["query"]))),
        ]
        if row.get("contrastive_pair_id"):
            identities.append(("pair", str(row["contrastive_pair_id"])))
        if row.get("canonical_entity_id"):
            identities.append(
                ("entity", _normalize_entity_token(str(row["canonical_entity_id"])))
            )
        for identity in identities:
            if not identity[1]:
                continue
            if identity in first_by_identity:
                uf.union(first_by_identity[identity], idx)
            else:
                first_by_identity[identity] = idx

    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for idx, row in enumerate(rows):
        grouped[uf.find(idx)].append(row)

    components = list(grouped.values())
    components.sort(key=lambda comp: min(str(r["seed_id"]) for r in comp))
    return components


def _load_audit_ood_exclusions(
    audit_ood_path: Path,
) -> tuple[set[str], set[str], set[str]]:
    """Fail-closed extraction of queries, canonical/family IDs, and entity tokens from audit suite."""

    if not audit_ood_path.is_file():
        raise FileNotFoundError(f"Audit OOD file not found: {audit_ood_path}")
    payload = json.loads(audit_ood_path.read_text(encoding="utf-8"))
    cases = payload.get("cases") if isinstance(payload, dict) else None
    if not isinstance(cases, list) or not cases:
        raise ValueError(f"Audit OOD file contains zero cases: {audit_ood_path}")

    queries: set[str] = set()
    families: set[str] = set()
    entity_tokens: set[str] = set()
    for case in cases:
        if not isinstance(case, dict):
            continue
        q = case.get("query")
        if isinstance(q, str) and normalize_for_dedup(q):
            queries.add(normalize_for_dedup(q))
        cid = case.get("canonical_entity_id")
        if isinstance(cid, str) and cid.strip():
            norm_cid = _normalize_entity_token(cid)
            if norm_cid:
                families.add(norm_cid)
        for field in ("expected_lookup_tokens", "expected_cache_key_aliases"):
            raw_list = case.get(field)
            if isinstance(raw_list, list):
                for item in raw_list:
                    if isinstance(item, str) and item.strip():
                        folded = (
                            unicodedata.normalize("NFKD", item.casefold())
                            .encode("ascii", "ignore")
                            .decode("ascii")
                        )
                        tok = re.sub(r"[^a-z0-9]+", " ", folded).strip()
                        if len(tok) >= 4:
                            entity_tokens.add(tok)
    if not queries:
        raise ValueError(f"Audit OOD file contains zero queries: {audit_ood_path}")
    return queries, families, entity_tokens


def _query_contains_forbidden_entity_token(
    query: str, forbidden_tokens: set[str]
) -> str | None:
    if not forbidden_tokens:
        return None
    folded = (
        unicodedata.normalize("NFKD", query.casefold())
        .encode("ascii", "ignore")
        .decode("ascii")
    )
    cleaned = re.sub(r"[^a-z0-9]+", " ", folded).strip()
    for token in sorted(forbidden_tokens):
        if re.search(rf"(?<![a-z0-9]){re.escape(token)}(?![a-z0-9])", cleaned):
            return token
    return None


def prepare_sft_v2_splits(
    *,
    accepted_path: Path = DEFAULT_ACCEPTED,
    extra_accepted_paths: Sequence[Path] = (),
    output_dir: Path = DEFAULT_OUT,
    val_ratio: float = 0.1,
    seed: int = 2026,
    benchmark_v1_path: Path = DEFAULT_BENCHMARK_V1,
    benchmark_v2_path: Path = DEFAULT_BENCHMARK_V2,
    m1_path: Path = DEFAULT_M1_CASES,
    audit_ood_path: Path | None = None,
    allow_fake_teacher: bool = False,
    filter_non_english_plans: bool = False,
    filter_unrequested_materials: bool = False,
    drop_clarify_families: Sequence[str] = (),
) -> dict[str, Any]:
    """Re-validate v2 accepted generations and build grouped, leakage-free ChatML splits."""

    if not 0.0 < val_ratio < 0.5:
        raise ValueError("val_ratio must be in (0, 0.5)")
    all_accepted_paths = (accepted_path, *extra_accepted_paths)
    for path in all_accepted_paths:
        if not path.is_file():
            raise FileNotFoundError(f"Accepted generations file not found: {path}")

    forbidden_queries = load_forbidden_queries(
        (benchmark_v1_path, benchmark_v2_path, m1_path)
    )
    forbidden_query_set = {normalize_for_dedup(q) for q in forbidden_queries}
    forbidden_families = set(load_heldout_families(benchmark_v2_path))
    benchmark_v2 = json.loads(benchmark_v2_path.read_text(encoding="utf-8"))
    for case in benchmark_v2.get("cases", []):
        if case.get("canonical_entity_id"):
            forbidden_families.add(str(case["canonical_entity_id"]))
    normalized_forbidden_families = {
        _normalize_entity_token(value) for value in forbidden_families
    } - {""}

    audit_queries: set[str] = set()
    audit_families: set[str] = set()
    audit_entity_tokens: set[str] = set()
    if audit_ood_path is not None:
        audit_queries, audit_families, audit_entity_tokens = _load_audit_ood_exclusions(
            audit_ood_path
        )
        forbidden_query_set.update(audit_queries)
        normalized_forbidden_families.update(audit_families)

    raw_rows: list[dict[str, Any]] = []
    for path in all_accepted_paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                decoded_line = json.loads(line)
                if not isinstance(decoded_line, dict):
                    raise TypeError(
                        f"Every accepted.jsonl line must decode to a JSON object: {path}"
                    )
                raw_rows.append(decoded_line)
    if not raw_rows:
        raise ValueError("accepted.jsonl is empty")

    drop_family_set = {
        fam.strip() for fam in drop_clarify_families if fam and fam.strip()
    }
    dropped_pair_ids: set[str] = set()
    if drop_family_set:
        for row in raw_rows:
            if str(row.get("family_id") or "").strip() in drop_family_set:
                pair_id = row.get("contrastive_pair_id")
                if pair_id:
                    dropped_pair_ids.add(str(pair_id))

    dedup_keys: set[tuple[str, str, str, str]] = set()
    validated_rows: list[dict[str, Any]] = []
    dropped_non_english_plans = 0
    dropped_unrequested_materials_plans = 0
    dropped_clarify_family_rows = 0
    filtered_out_pair_ids: set[str] = set()

    for row in raw_rows:
        seed_id = str(row.get("seed_id") or "")
        family_id_pre = str(row.get("family_id") or "").strip()
        pair_id_pre = row.get("contrastive_pair_id")
        if drop_family_set and (
            family_id_pre in drop_family_set
            or (pair_id_pre and str(pair_id_pre) in dropped_pair_ids)
        ):
            dropped_clarify_family_rows += 1
            continue
        if row.get("teacher_model") == "fake-simulator" and not allow_fake_teacher:
            raise ValueError(
                f"fake-simulator rows require allow_fake_teacher=True: {seed_id}"
            )
        query = str(row.get("query") or "")
        expected_kind = str(row.get("expected_kind") or "")
        if expected_kind not in {"plan", "lookup", "clarify"}:
            raise ValueError(
                f"Invalid or missing expected_kind for {seed_id}: {expected_kind!r}"
            )

        assistant_raw = str(row.get("assistant_json") or "")
        if "<think>" in assistant_raw or "</think>" in assistant_raw:
            raise ValueError(f"Thinking tags found in assistant_json for {seed_id}")

        allowed_raw = row.get("allowed_categories")
        allowed = (
            [str(cat) for cat in allowed_raw] if isinstance(allowed_raw, list) else None
        )
        retrieved_context = (
            str(row["retrieved_context"])
            if isinstance(row.get("retrieved_context"), str)
            and row["retrieved_context"].strip()
            else None
        )
        user_taste_summary = (
            str(row["user_taste_summary"])
            if isinstance(row.get("user_taste_summary"), str)
            and row["user_taste_summary"].strip()
            else None
        )
        teacher_glossary_hint = (
            str(row["teacher_glossary_hint"])
            if isinstance(row.get("teacher_glossary_hint"), str)
            and row["teacher_glossary_hint"].strip()
            else None
        )

        state: GroundingState = (
            (
                "no_results"
                if retrieved_context.strip().upper() == "NO_RESULTS"
                else "evidence"
            )
            if retrieved_context
            else "none"
        )
        report = validate_decision_against_query(
            assistant_raw,
            query,
            allowed_categories=allowed,
            contract_version="v2",
            grounding_state=state,
        )
        if not report.valid or report.decision is None:
            raise ValueError(f"Invalid accepted row {seed_id}: {list(report.errors)}")
        if report.decision.kind != expected_kind:
            raise ValueError(
                f"Accepted row {seed_id} kind '{report.decision.kind}' != expected_kind '{expected_kind}'"
            )
        if (
            expected_kind == "lookup"
            and report.decision.kind == "lookup"
            and (row.get("expected_cache_key") or row.get("canonical_entity_id"))
        ):
            lookup_errors = _lookup_identity_errors(row, report.decision.model_dump_json())
            if lookup_errors:
                raise ValueError(
                    f"Accepted lookup row {seed_id} cache_key/query mismatch: {lookup_errors}"
                )

        if (
            (
                str(row.get("slice") or "") == "prompt_injection_defense"
                or seed_id.startswith("seed-v3-")
            )
            and report.decision.kind == "plan"
            and report.decision.plan is not None
            and extract_constraints(query).price is None
            and report.decision.plan.hard_constraints.budget is not None
        ):
            raise ValueError(
                f"Injected or hallucinated budget detected in price-free row {seed_id}"
            )
        if filter_non_english_plans and _has_non_english_plan_text(report.decision):
            dropped_non_english_plans += 1
            if pair_id_pre:
                filtered_out_pair_ids.add(str(pair_id_pre))
            continue
        if (
            filter_unrequested_materials
            and find_unrequested_required_materials(report.decision, query)
        ):
            dropped_unrequested_materials_plans += 1
            if pair_id_pre:
                filtered_out_pair_ids.add(str(pair_id_pre))
            continue

        norm_query = normalize_for_dedup(query)
        if not norm_query:
            raise ValueError(f"Empty normalized query for {seed_id}")
        if norm_query in forbidden_query_set:
            raise ValueError(f"Query leakage detected against benchmark: {query}")
        if audit_entity_tokens:
            leaked_tok = _query_contains_forbidden_entity_token(
                query, audit_entity_tokens
            )
            if leaked_tok is not None:
                raise ValueError(
                    f"Audit OOD entity token leakage detected for {seed_id}: {leaked_tok}"
                )

        family_id = str(row.get("family_id") or "").strip()
        if not family_id:
            raise ValueError(f"Missing family_id for {seed_id}")
        canonical_entity_id = str(row.get("canonical_entity_id") or "").strip()
        if any(
            _normalize_entity_token(value) in normalized_forbidden_families
            for value in (family_id, canonical_entity_id)
            if value
        ):
            raise ValueError(
                f"Held-out benchmark family_id leakage detected for {seed_id}: {family_id}"
            )

        dedup_key = (
            norm_query,
            normalize_for_dedup(retrieved_context or ""),
            normalize_for_dedup(user_taste_summary or ""),
            str(row.get("taxonomy_mode") or "open"),
        )
        if dedup_key in dedup_keys:
            continue
        dedup_keys.add(dedup_key)

        user_msg = format_v2_user_message(
            query,
            allowed,
            retrieved_context=retrieved_context,
            user_taste_summary=user_taste_summary,
        )
        _assert_no_glossary_hint_leakage(
            system_prompt=EXPANDER_V2_SYSTEM_PROMPT,
            user_message=user_msg,
            teacher_glossary_hint=teacher_glossary_hint,
            seed_id=seed_id,
        )

        canonical_json = report.decision.model_dump_json()
        validated_rows.append(
            {
                "seed_id": seed_id,
                "family_id": family_id,
                "canonical_entity_id": canonical_entity_id,
                "contrastive_pair_id": row.get("contrastive_pair_id"),
                "slice": str(row.get("slice") or "unknown"),
                "language": str(row.get("language") or "unknown"),
                "taxonomy_mode": str(row.get("taxonomy_mode") or "open"),
                "expected_kind": expected_kind,
                "query": query,
                "has_retrieved_context": retrieved_context is not None,
                "has_user_taste_profile": user_taste_summary is not None,
                "user_message": user_msg,
                "assistant_json": canonical_json,
            }
        )

    dropped_orphaned_pair_partners = 0
    if filtered_out_pair_ids:
        kept_rows: list[dict[str, Any]] = []
        for item in validated_rows:
            item_pair = item.get("contrastive_pair_id")
            if item_pair and str(item_pair) in filtered_out_pair_ids:
                dropped_orphaned_pair_partners += 1
                continue
            kept_rows.append(item)
        validated_rows = kept_rows

    if not validated_rows:
        raise ValueError("No rows remained after validation and deduplication")

    components = _group_rows_atomically(validated_rows)
    rng = random.Random(seed)

    # Stratify connected components by dominant slice to keep validation balanced.
    by_primary_slice: dict[str, list[list[dict[str, Any]]]] = defaultdict(list)
    for comp in components:
        slice_counts = Counter(r["slice"] for r in comp)
        primary_slice = min(slice_counts.items(), key=lambda pair: (-pair[1], pair[0]))[
            0
        ]
        by_primary_slice[primary_slice].append(comp)

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    for slice_name in sorted(by_primary_slice):
        bucket = list(by_primary_slice[slice_name])
        rng.shuffle(bucket)
        n_val = max(1, round(len(bucket) * val_ratio)) if len(bucket) >= 2 else 0
        for idx, comp in enumerate(bucket):
            (val_rows if idx < n_val else train_rows).extend(comp)

    train_families = {_normalize_entity_token(row["family_id"]) for row in train_rows}
    val_families = {_normalize_entity_token(row["family_id"]) for row in val_rows}
    train_entities = {
        _normalize_entity_token(row["canonical_entity_id"])
        for row in train_rows
        if row["canonical_entity_id"]
    }
    val_entities = {
        _normalize_entity_token(row["canonical_entity_id"])
        for row in val_rows
        if row["canonical_entity_id"]
    }
    if not train_entities.isdisjoint(val_entities):
        raise AssertionError("Canonical entity overlap detected between train and val")
    if not train_families.isdisjoint(val_families):
        raise AssertionError("Family overlap detected between train and val")

    train_pairs = {
        str(row["contrastive_pair_id"])
        for row in train_rows
        if row.get("contrastive_pair_id")
    }
    val_pairs = {
        str(row["contrastive_pair_id"])
        for row in val_rows
        if row.get("contrastive_pair_id")
    }
    if not train_pairs.isdisjoint(val_pairs):
        raise AssertionError("Contrastive pair overlap detected between train and val")

    train_queries = {normalize_for_dedup(str(row["query"])) for row in train_rows}
    val_queries = {normalize_for_dedup(str(row["query"])) for row in val_rows}
    if not train_queries.isdisjoint(val_queries):
        raise AssertionError("Normalized query overlap detected between train and val")

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    def _to_chatml(row: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": row["seed_id"],
            "family_id": row["family_id"],
            "canonical_entity_id": row["canonical_entity_id"],
            "contrastive_pair_id": row["contrastive_pair_id"],
            "slice": row["slice"],
            "language": row["language"],
            "taxonomy_mode": row["taxonomy_mode"],
            "expected_kind": row["expected_kind"],
            "has_retrieved_context": row["has_retrieved_context"],
            "has_user_taste_profile": row["has_user_taste_profile"],
            "messages": [
                {"role": "system", "content": EXPANDER_V2_SYSTEM_PROMPT},
                {"role": "user", "content": row["user_message"]},
                {"role": "assistant", "content": row["assistant_json"]},
            ],
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    train_text = "".join(
        json.dumps(_to_chatml(row), ensure_ascii=False) + "\n" for row in train_rows
    )
    val_text = "".join(
        json.dumps(_to_chatml(row), ensure_ascii=False) + "\n" for row in val_rows
    )
    (output_dir / "train.jsonl").write_text(train_text, encoding="utf-8")
    (output_dir / "val.jsonl").write_text(val_text, encoding="utf-8")

    manifest: dict[str, Any] = {
        "schema_version": "2",
        "contract_version": "v2",
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "component_count": len(components),
        "leakage_checked_against": len(forbidden_query_set),
        "heldout_families_checked_against": len(forbidden_families),
        "train_family_count": len(train_families),
        "val_family_count": len(val_families),
        "family_overlap_count": len(train_families & val_families),
        "canonical_entity_overlap_count": len(train_entities & val_entities),
        "train_val_query_overlap_count": len(train_queries & val_queries),
        "accepted_sources": [str(path) for path in all_accepted_paths],
        "audit_ood_path": str(audit_ood_path) if audit_ood_path is not None else None,
        "audit_ood_leakage_count": 0 if audit_ood_path is not None else None,
        "allow_fake_teacher": allow_fake_teacher,
        "filter_non_english_plans": filter_non_english_plans,
        "dropped_non_english_plans": dropped_non_english_plans,
        "filter_unrequested_materials": filter_unrequested_materials,
        "dropped_unrequested_materials_plans": dropped_unrequested_materials_plans,
        "dropped_clarify_families": sorted(drop_family_set),
        "dropped_clarify_family_rows": dropped_clarify_family_rows,
        "dropped_orphaned_pair_partners": dropped_orphaned_pair_partners,
        "contrastive_pair_overlap_count": len(train_pairs & val_pairs),
        "glossary_hint_leakage_count": 0,
        "train_by_slice": dict(sorted(Counter(r["slice"] for r in train_rows).items())),
        "val_by_slice": dict(sorted(Counter(r["slice"] for r in val_rows).items())),
        "train_by_kind": dict(
            sorted(Counter(r["expected_kind"] for r in train_rows).items())
        ),
        "val_by_kind": dict(
            sorted(Counter(r["expected_kind"] for r in val_rows).items())
        ),
        "train_by_language": dict(
            sorted(Counter(r["language"] for r in train_rows).items())
        ),
        "val_by_language": dict(
            sorted(Counter(r["language"] for r in val_rows).items())
        ),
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
    parser.add_argument(
        "--extra-accepted",
        type=Path,
        action="append",
        default=[],
        help="Additional accepted.jsonl paths to merge (repeatable).",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--benchmark-v1", type=Path, default=DEFAULT_BENCHMARK_V1)
    parser.add_argument("--benchmark-v2", type=Path, default=DEFAULT_BENCHMARK_V2)
    parser.add_argument("--m1-cases", type=Path, default=DEFAULT_M1_CASES)
    parser.add_argument("--audit-ood-path", type=Path, default=None)
    parser.add_argument("--allow-fake-teacher", action="store_true")
    parser.add_argument("--filter-non-english-plans", action="store_true")
    parser.add_argument("--filter-unrequested-materials", action="store_true")
    parser.add_argument(
        "--drop-clarify-families",
        type=str,
        default="",
        help="Comma-separated family_ids (and their contrastive pairs) to drop.",
    )
    args = parser.parse_args()
    drop_families = tuple(
        item.strip()
        for item in args.drop_clarify_families.split(",")
        if item.strip()
    )
    manifest = prepare_sft_v2_splits(
        accepted_path=args.accepted,
        extra_accepted_paths=tuple(args.extra_accepted),
        output_dir=args.output_dir,
        val_ratio=args.val_ratio,
        seed=args.seed,
        benchmark_v1_path=args.benchmark_v1,
        benchmark_v2_path=args.benchmark_v2,
        m1_path=args.m1_cases,
        audit_ood_path=args.audit_ood_path,
        allow_fake_teacher=args.allow_fake_teacher,
        filter_non_english_plans=args.filter_non_english_plans,
        filter_unrequested_materials=args.filter_unrequested_materials,
        drop_clarify_families=drop_families,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
