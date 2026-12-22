"""Build and validate the leakage-free SFT v4 Retrieval Craft dataset.

Merges curated high-craft bilingual shards with `sft-deepseek-v4-pro-v3`, pruning
unpaired occasion-filler and multi-category `hm_menswear` mush rows from `train`
only, enforcing strict schema/guardrail/brand/filler/richness checks on all new
craft rows, and asserting zero leakage against all held-out/gold/OOD/val sources.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts" / "colab") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "colab"))

from train_expander_v2_colab import (
    make_offline_tokenize_fn,
    tokenize_chatml_for_assistant_sft,
)

from styleos.expander.contract import (
    ExpanderDecision,
    validate_decision_against_query,
)
from styleos.expander.guardrails import apply_serving_guardrails
from styleos.expander.prompts import (
    EXPANDER_V2_PROMPT_PATH,
    EXPANDER_V2_SYSTEM_PROMPT,
    format_v2_user_message,
)
from styleos.expander.synthetic_data_v2 import (
    GENERAL_ECOMMERCE_CATEGORIES,
    HM_MENSWEAR_CATEGORIES,
)

DEFAULT_BASE_V3_DIR = ROOT / "data/derived/expander-v2/sft-deepseek-v4-pro-v3"
DEFAULT_SHARDS_GLOB = "data/derived/expander-v2/sft-v4-shards/shard_*.jsonl"
DEFAULT_OUTPUT_DIR = ROOT / "data/derived/expander-v2/sft-v4-retrieval-craft"

FILLER_RE = re.compile(
    r"\b(?:suitable for|ideal for|perfect for|great for|designed for|"
    r"in a (?:solid |versatile |classic )?neutral (?:tone|shade|color)|"
    r"in a (?:light|dark|complementary) (?:tone|shade|color))\b",
    re.IGNORECASE,
)

BRAND_RE = re.compile(
    r"\b(?:"
    r"nike|adidas|patagonia|baracuta|persol|carrera|gucci|prada|zara|uniqlo|"
    r"saint laurent|ralph lauren|lacoste|levi'?s|dr\.?\s*martens|doc martens|"
    r"converse|vans|new balance|stone island|carhartt|acne studios|balenciaga|"
    r"burberry|barbour|rolex|ray[- ]?ban|air max|timberland|north face|"
    r"arc'?teryx|salomon|moncler|supreme|stussy|dickies|fred perry|ben sherman|"
    r"celine|dior|hermes|fendi|versace|armani|boss|tommy hilfiger|calvin klein|"
    r"chanel|louis vuitton"
    r")\b",
    re.IGNORECASE,
)

ACCESSORY_CATEGORIES: frozenset[str] = frozenset(
    {
        "Sunglasses",
        "Belt",
        "Cross-body bag",
        "Bracelet",
        "Scarf",
        "Beanie",
        "Cap",
        "Cap/peaked",
        "Bucket hat",
        "Felt hat",
        "Straw hat",
        "Hat/beanie",
        "Hat/brim",
        "Watch",
        "Necklace",
        "Ring",
        "Earring",
        "Eyeglasses",
        "Bag",
        "Backpack",
        "Weekend/Gym bag",
        "Tie",
        "Gloves",
        "Wallet",
        "Braces",
    }
)

PROTECTED_V3_SLICES: frozenset[str] = frozenset(
    {
        "prompt_injection_defense",
        "glossary_fp_resistance",
        "grounded_no_results_pass2",
        "personalized_with_taste_profile",
    }
)

OUTFIT_CRAFT_SLICES: frozenset[str] = frozenset(
    {
        "v4_weather_occasion_craft",
        "v4_glossary_anchor_fidelity",
        "v4_pass2_rich_web_distillation",
        "v4_subculture_occasion_and_es_constraints",
        "v4_hm_accessories_craft",
        "v4_terra_craft_calibration",
    }
)

DESTRUCTIVE_GUARDRAIL_PREFIXES: tuple[str, ...] = (
    "dropped_",
    "realigned_",
    "stripped_",
    "safe_clarify_fallback",
    "direct_contradiction_clarify",
    "normalized_contradiction_clarify",
)

BLOCKED_SUBSTRING_PHRASES: tuple[str, ...] = (
    "steve mcqueen",
    "mcqueen",
    "lenny kravitz",
    "kravitz",
    "c tangana",
    "tangana",
    "cayetano",
    "barrio salamanca",
    "pepero",
    "punki vasco",
    "punk vasco",
    "punki",
    "finance bro",
    "hardtechno",
    "hard techno",
    "berlin rave",
    "zolven",
    "patioflux",
    "modern art gallery in madrid",
    "gallery opening in madrid",
    "boda de verano de lino",
    "falda de seda sin seda",
    "conil",
    "paul weller",
    "estudio de arquitectura",
    "rainy autumn commute in london",
)

HELD_OUT_SOURCES: tuple[tuple[str, Path], ...] = (
    ("gold_parity_r1", ROOT / "configs/evaluation/studies/gold-retrieval-parity-r1.json"),
    ("ood_v1", ROOT / "configs/evaluation/studies/expander-v2-audit-ood-v1.json"),
    ("ood_v2", ROOT / "configs/evaluation/studies/expander-v2-audit-ood-v2.json"),
    ("ood_v3", ROOT / "configs/evaluation/studies/expander-v2-audit-ood-v3.json"),
    ("benchmark_v2", ROOT / "configs/evaluation/studies/open-expander-benchmark-v2.json"),
    ("benchmark_v1", ROOT / "configs/evaluation/studies/open-expander-benchmark-v1.json"),
)


def _norm(val: str) -> str:
    txt = (
        unicodedata.normalize("NFKD", str(val))
        .encode("ascii", "ignore")
        .decode("ascii")
        .casefold()
    )
    txt = re.sub(r"[^a-z0-9]+", " ", txt)
    return re.sub(r"\s+", " ", txt).strip()


def _norm_family(val: str) -> str:
    v = _norm(val)
    for pref in ("v4 ", "v3 ", "v2 ", "hm ", "audit ", "ood "):
        v = v.removeprefix(pref)
    return v.strip()


def _sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return "sha256:" + hashlib.file_digest(handle, "sha256").hexdigest()


def _extract_user_fields(user_content: str) -> tuple[str, list[str] | None, str | None, str | None]:
    q_match = re.search(r"^Query:\s*(.+)$", user_content, re.MULTILINE)
    query = q_match.group(1).strip() if q_match else ""

    allowed_cats: list[str] | None = None
    ac_match = re.search(r"^Allowed categories:\s*(.+)$", user_content, re.MULTILINE)
    if ac_match:
        raw_ac = ac_match.group(1).strip()
        if raw_ac.startswith("[") and raw_ac.endswith("]"):
            inner = raw_ac[1:-1].strip()
            allowed_cats = [part.strip() for part in inner.split(",") if part.strip()]

    retrieved_context: str | None = None
    rc_match = re.search(
        r"^Retrieved context:\s*(.+?)\nUser taste profile:",
        user_content,
        re.MULTILINE | re.DOTALL,
    )
    if rc_match:
        raw_rc = rc_match.group(1).strip()
        if raw_rc and raw_rc.casefold() != "none":
            retrieved_context = raw_rc

    user_taste: str | None = None
    ut_match = re.search(r"^User taste profile:\s*(.+)$", user_content, re.MULTILINE | re.DOTALL)
    if ut_match:
        raw_ut = ut_match.group(1).strip()
        if raw_ut and raw_ut.casefold() != "none":
            user_taste = raw_ut

    return query, allowed_cats, retrieved_context, user_taste


def _infer_grounding_state(retrieved_context: str | None) -> str:
    if retrieved_context is None:
        return "none"
    if retrieved_context.strip() == "NO_RESULTS":
        return "no_results"
    return "evidence"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _build_blocklist(base_val_rows: list[dict[str, Any]]) -> dict[str, set[str]]:
    queries: set[str] = set()
    families: set[str] = set()
    entities: set[str] = set()

    for _name, path in HELD_OUT_SOURCES:
        if not path.is_file():
            raise FileNotFoundError(f"Missing held-out source for leakage check: {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        rows = data.get("cases") or data.get("queries") or (data if isinstance(data, list) else [])
        for item in rows:
            q = item.get("query") or ""
            if q:
                queries.add(_norm(q))
            if item.get("family_id"):
                families.add(_norm_family(item["family_id"]))
            for key in ("canonical_entity_id", "entity_name", "expected_cache_key"):
                if item.get(key):
                    entities.add(_norm(item[key]))

    for row in base_val_rows:
        q, _, _, _ = _extract_user_fields(row["messages"][1]["content"])
        if q:
            queries.add(_norm(q))
        if row.get("family_id"):
            families.add(_norm_family(row["family_id"]))
        if row.get("canonical_entity_id"):
            entities.add(_norm(row["canonical_entity_id"]))

    return {
        "queries": queries,
        "families": families,
        "entities": entities,
    }


def _check_craft_row_leakage(
    row: dict[str, Any],
    query: str,
    blocklist: dict[str, set[str]],
) -> str | None:
    nq = _norm(query)
    if nq in blocklist["queries"]:
        return f"leak_query:{nq}"
    nf = _norm_family(str(row.get("family_id") or ""))
    if nf and nf in blocklist["families"]:
        return f"leak_family:{nf}"
    ce = _norm(str(row.get("canonical_entity_id") or ""))
    if ce and ce in blocklist["entities"]:
        return f"leak_entity:{ce}"
    padded_q = f" {nq} "
    padded_f = f" {nf} "
    padded_ce = f" {ce} "
    for ent in blocklist["entities"]:
        if len(ent) >= 6 and (f" {ent} " in padded_q or f" {ent} " in padded_ce):
            return f"leak_entity_token:{ent}"
    for phrase in BLOCKED_SUBSTRING_PHRASES:
        p = _norm(phrase)
        if not p:
            continue
        if (
            f" {p} " in padded_q
            or f" {p} " in padded_f
            or f" {p} " in padded_ce
        ):
            return f"leak_blocked_phrase:{p}"
    # Specific combined traps from gold-retrieval-parity-r1.json
    if "malasana" in padded_q and "primera cita" in padded_q:
        return "leak_blocked_combo:malasana+primera_cita"
    return None


def _allowed_categories_for_mode(mode: str) -> list[str] | None:
    if mode == "hm_menswear":
        return list(HM_MENSWEAR_CATEGORIES)
    if mode == "general_ecommerce":
        return list(GENERAL_ECOMMERCE_CATEGORIES)
    if mode == "open":
        return None
    raise ValueError(f"Unsupported taxonomy_mode in craft shard: {mode}")


def _canonicalize_craft_row(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize a compact or full shard row into the exact v3 ChatML schema."""

    if "messages" in raw:
        messages = raw["messages"]
        if len(messages) != 3:
            raise ValueError("Expected 3 ChatML messages")
        q, allowed_cats, retrieved_context, user_taste = _extract_user_fields(
            messages[1]["content"]
        )
        assistant_raw = str(messages[2]["content"])
        if raw.get("taxonomy_mode") == "open":
            allowed_cats = None
        canonical_user = format_v2_user_message(
            q,
            allowed_cats,
            retrieved_context=retrieved_context,
            user_taste_summary=user_taste,
        )
    else:
        q = str(raw["query"]).strip()
        mode = str(raw["taxonomy_mode"]).strip()
        allowed_cats = raw.get("allowed_categories") or _allowed_categories_for_mode(mode)
        retrieved_context = raw.get("retrieved_context")
        if isinstance(retrieved_context, str) and not retrieved_context.strip():
            retrieved_context = None
        user_taste = raw.get("user_taste_summary")
        if isinstance(user_taste, str) and not user_taste.strip():
            user_taste = None
        canonical_user = format_v2_user_message(
            q,
            allowed_cats,
            retrieved_context=retrieved_context,
            user_taste_summary=user_taste,
        )
        target = raw["assistant"]
        assistant_raw = (
            target if isinstance(target, str) else json.dumps(target, ensure_ascii=False)
        )

    parsed_asst = json.loads(assistant_raw)
    canonical_asst = json.dumps(parsed_asst, ensure_ascii=False, separators=(",", ":"))
    expected_kind = str(raw.get("expected_kind") or parsed_asst.get("kind") or "")
    mode = str(raw["taxonomy_mode"])
    retrieved_flag = bool(
        raw.get(
            "has_retrieved_context",
            _extract_user_fields(canonical_user)[2] is not None,
        )
    )
    taste_flag = bool(
        raw.get(
            "has_user_taste_profile",
            _extract_user_fields(canonical_user)[3] is not None,
        )
    )
    row_id = str(raw.get("id") or "")
    if not row_id:
        digest = hashlib.sha256(
            f"{raw.get('slice','')}|{mode}|{q}|{canonical_user}".encode()
        ).hexdigest()[:12]
        row_id = f"craft-v4-{digest}"

    return {
        "id": row_id,
        "family_id": str(raw["family_id"]).strip(),
        "canonical_entity_id": raw.get("canonical_entity_id"),
        "contrastive_pair_id": raw.get("contrastive_pair_id"),
        "slice": str(raw["slice"]).strip(),
        "language": str(raw["language"]).strip(),
        "taxonomy_mode": mode,
        "expected_kind": expected_kind,
        "has_retrieved_context": retrieved_flag,
        "has_user_taste_profile": taste_flag,
        "messages": [
            {"role": "system", "content": EXPANDER_V2_SYSTEM_PROMPT},
            {"role": "user", "content": canonical_user},
            {"role": "assistant", "content": canonical_asst},
        ],
    }


def _validate_craft_row(
    row: dict[str, Any],
    *,
    blocklist: dict[str, set[str]],
    tokenize_fn: Any,
) -> tuple[bool, str | None]:
    if row["messages"][0]["content"] != EXPANDER_V2_SYSTEM_PROMPT:
        return False, "system_prompt_mismatch"
    user_text = row["messages"][1]["content"]
    asst_text = row["messages"][2]["content"]
    if "<think>" in user_text or "</think>" in user_text or "<think>" in asst_text or "</think>" in asst_text:
        return False, "forbidden_think_tag"

    query, allowed_cats, retrieved_context, user_taste = _extract_user_fields(user_text)
    if not query:
        return False, "empty_query"
    if row["language"] not in {"en", "es"}:
        return False, "invalid_language"
    if row["taxonomy_mode"] not in {"hm_menswear", "general_ecommerce", "open"}:
        return False, "invalid_taxonomy_mode"
    if not row["family_id"]:
        return False, "empty_family_id"

    # Leakage check against ALL held-out/gold/OOD/v3-val sources
    leak = _check_craft_row_leakage(row, query, blocklist)
    if leak is not None:
        return False, leak

    # Strict schema & contract validation
    try:
        decision = ExpanderDecision.model_validate_json(asst_text)
    except (ValueError, TypeError) as exc:
        return False, f"schema_error:{type(exc).__name__}"
    if decision.kind != row["expected_kind"]:
        return False, f"kind_mismatch:{decision.kind}!={row['expected_kind']}"

    grounding_state = _infer_grounding_state(retrieved_context)
    report = validate_decision_against_query(
        asst_text,
        query,
        allowed_categories=allowed_cats,
        contract_version="v2",
        grounding_state=grounding_state,  # type: ignore[arg-type]
    )
    if not report.valid:
        return False, f"contract_invalid:{','.join(report.errors[:3])}"

    # Serving guardrail check (zero destructive rewrites allowed in training targets!)
    _, gr = apply_serving_guardrails(
        asst_text,
        query,
        allowed_categories=allowed_cats,
        grounding_state=grounding_state,  # type: ignore[arg-type]
        user_taste_summary=user_taste,
    )
    if not gr.final_valid or gr.final_errors or gr.anomalies:
        return False, f"guardrail_invalid:{','.join(gr.final_errors or gr.anomalies)}"
    for action in gr.actions:
        if any(action.startswith(pref) for pref in DESTRUCTIVE_GUARDRAIL_PREFIXES):
            return False, f"destructive_guardrail:{action}"

    # Outfit craft quality gates
    if decision.kind == "plan" and decision.plan is not None:
        searches = decision.plan.searches
        for s in searches:
            if FILLER_RE.search(s.description):
                return False, "filler_phrase"
            if BRAND_RE.search(s.description):
                return False, f"brand_name:{BRAND_RE.search(s.description).group(0)}"  # type: ignore[union-attr]
            if row["taxonomy_mode"] == "hm_menswear" and len(s.categories) != 1:
                return False, f"hm_multi_cat:{s.categories}"
        if row["slice"] in OUTFIT_CRAFT_SLICES:
            if not (5 <= len(searches) <= 6):
                return False, f"branch_count_out_of_range:{len(searches)}"
            has_acc = any(
                s.role == "accessory" or any(c in ACCESSORY_CATEGORIES for c in s.categories)
                for s in searches
            )
            if not has_acc:
                return False, "missing_accessory_branch"
            descs = [s.description.strip().casefold() for s in searches]
            if len(set(descs)) != len(descs):
                return False, "duplicate_branch_description"
            distinct_cats = {c for s in searches for c in s.categories}
            if len(distinct_cats) < 4:
                return False, f"low_distinct_categories:{len(distinct_cats)}"

    # Token length check
    try:
        tokenize_chatml_for_assistant_sft(
            row["messages"],
            tokenize_fn=tokenize_fn,
            max_seq_length=1850,
        )
    except ValueError as exc:
        return False, f"token_len:{exc}"

    return True, None


def _is_noisy_v3_train_row(row: dict[str, Any]) -> str | None:
    if row.get("expected_kind") != "plan":
        return None
    if row.get("contrastive_pair_id") is not None:
        return None
    if row.get("slice") in PROTECTED_V3_SLICES or row.get("taxonomy_mode") == "atelier_catalog":
        return None
    d = json.loads(row["messages"][2]["content"])
    searches = (d.get("plan") or {}).get("searches") or []
    if any(FILLER_RE.search(str(s.get("description") or "")) for s in searches):
        return "v3_unpaired_filler"
    if row.get("taxonomy_mode") == "hm_menswear" and any(
        len(s.get("categories") or []) > 1 for s in searches
    ):
        return "v3_unpaired_hm_multi_cat"
    return None


def _split_craft_rows_by_component(
    rows: list[dict[str, Any]],
    *,
    val_fraction: float = 0.10,
    seed: int = 2026,
    pinned_train_entities: set[str] | None = None,
    pinned_train_families: set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    row_keys: list[str] = []
    for idx, row in enumerate(rows):
        rk = f"row:{idx}"
        row_keys.append(rk)
        fk = f"fam:{_norm_family(row['family_id'])}"
        union(rk, fk)
        if row.get("canonical_entity_id"):
            union(rk, f"ent:{_norm(row['canonical_entity_id'])}")
        if row.get("contrastive_pair_id"):
            union(rk, f"pair:{row['contrastive_pair_id']}")

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rk, row in zip(row_keys, rows, strict=True):
        groups[find(rk)].append(row)

    comp_ids = sorted(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(comp_ids)

    pinned_ents = pinned_train_entities or set()
    pinned_fams = pinned_train_families or set()
    target_val = max(1, round(len(rows) * val_fraction)) if rows else 0
    val_rows: list[dict[str, Any]] = []
    train_rows: list[dict[str, Any]] = []
    for cid in comp_ids:
        grp = groups[cid]
        is_pinned = any(
            (r.get("canonical_entity_id") and _norm(r["canonical_entity_id"]) in pinned_ents)
            or _norm_family(r["family_id"]) in pinned_fams
            for r in grp
        )
        if not is_pinned and len(val_rows) < target_val and len(grp) <= max(6, target_val):
            val_rows.extend(grp)
        else:
            train_rows.extend(grp)
    return train_rows, val_rows


def _compute_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_slice = Counter(r["slice"] for r in rows)
    by_kind = Counter(r["expected_kind"] for r in rows)
    by_lang = Counter(r["language"] for r in rows)
    by_mode = Counter(r["taxonomy_mode"] for r in rows)

    hm_outfits = 0
    hm_5_6 = 0
    hm_acc = 0
    plan_rows = 0
    filler_rows = 0
    brand_rows = 0
    multi_cat_hm = 0
    for r in rows:
        if r["expected_kind"] != "plan":
            continue
        plan_rows += 1
        d = json.loads(r["messages"][2]["content"])
        searches = (d.get("plan") or {}).get("searches") or []
        if any(FILLER_RE.search(str(s.get("description") or "")) for s in searches):
            filler_rows += 1
        if any(BRAND_RE.search(str(s.get("description") or "")) for s in searches):
            brand_rows += 1
        if r["taxonomy_mode"] == "hm_menswear":
            if any(len(s.get("categories") or []) > 1 for s in searches):
                multi_cat_hm += 1
            if len(searches) >= 3:
                hm_outfits += 1
                if 5 <= len(searches) <= 6:
                    hm_5_6 += 1
                if any(
                    s.get("role") == "accessory"
                    or any(c in ACCESSORY_CATEGORIES for c in s.get("categories") or [])
                    for s in searches
                ):
                    hm_acc += 1

    return {
        "total": len(rows),
        "by_slice": dict(sorted(by_slice.items())),
        "by_kind": dict(sorted(by_kind.items())),
        "by_language": dict(sorted(by_lang.items())),
        "by_mode": dict(sorted(by_mode.items())),
        "plan_rows": plan_rows,
        "filler_plan_rows": filler_rows,
        "filler_rate": round(filler_rows / plan_rows, 4) if plan_rows else 0.0,
        "brand_plan_rows": brand_rows,
        "hm_multi_cat_plan_rows": multi_cat_hm,
        "hm_outfit_rows_ge3": hm_outfits,
        "hm_outfit_5_6_count": hm_5_6,
        "hm_outfit_5_6_share": round(hm_5_6 / hm_outfits, 4) if hm_outfits else 0.0,
        "hm_outfit_accessory_count": hm_acc,
        "hm_outfit_accessory_share": round(hm_acc / hm_outfits, 4) if hm_outfits else 0.0,
    }


def _check_train_val_overlap(
    train_rows: list[dict[str, Any]], val_rows: list[dict[str, Any]]
) -> dict[str, int]:
    def _sets(rows: list[dict[str, Any]]) -> dict[str, set[str]]:
        qs: set[str] = set()
        fams: set[str] = set()
        ents: set[str] = set()
        pairs: set[str] = set()
        for r in rows:
            q, _, _, _ = _extract_user_fields(r["messages"][1]["content"])
            if q:
                qs.add(_norm(q))
            if r.get("family_id"):
                fams.add(_norm_family(r["family_id"]))
            if r.get("canonical_entity_id"):
                ents.add(_norm(r["canonical_entity_id"]))
            if r.get("contrastive_pair_id"):
                pairs.add(str(r["contrastive_pair_id"]))
        return {"q": qs, "fam": fams, "ent": ents, "pair": pairs}

    tr = _sets(train_rows)
    va = _sets(val_rows)
    return {
        "query_overlap_count": len(tr["q"] & va["q"]),
        "family_overlap_count": len(tr["fam"] & va["fam"]),
        "canonical_entity_overlap_count": len(tr["ent"] & va["ent"]),
        "contrastive_pair_overlap_count": len(tr["pair"] & va["pair"]),
    }


def build_dataset(
    *,
    base_v3_dir: Path,
    craft_shards: list[Path],
    output_dir: Path,
    val_fraction: float,
    seed: int,
    dry_run: bool,
    audit_only: bool,
) -> dict[str, Any]:
    if audit_only:
        train_rows = _load_jsonl(output_dir / "train.jsonl")
        val_rows = _load_jsonl(output_dir / "val.jsonl")
        overlap = _check_train_val_overlap(train_rows, val_rows)
        report = {
            "audit_only": True,
            "train_stats": _compute_stats(train_rows),
            "val_stats": _compute_stats(val_rows),
            "overlap": overlap,
        }
        return report

    base_train = _load_jsonl(base_v3_dir / "train.jsonl")
    base_val = _load_jsonl(base_v3_dir / "val.jsonl")
    blocklist = _build_blocklist(base_val)
    tokenize_fn = make_offline_tokenize_fn()

    # 1. Load, canonicalize, dedup, and validate craft shards
    seen_craft_keys: set[str] = set()
    accepted_craft: list[dict[str, Any]] = []
    rejected_reasons: Counter[str] = Counter()
    shard_counts: dict[str, dict[str, int]] = {}
    total_raw_craft = 0

    for shard_path in craft_shards:
        raw_rows = _load_jsonl(shard_path)
        s_acc = 0
        s_rej = 0
        for idx, raw in enumerate(raw_rows):
            total_raw_craft += 1
            try:
                row = _canonicalize_craft_row(raw)
            except (KeyError, ValueError, TypeError, json.JSONDecodeError) as exc:
                s_rej += 1
                rejected_reasons[f"canonicalize:{type(exc).__name__}"] += 1
                continue
            q, _, rc, ut = _extract_user_fields(row["messages"][1]["content"])
            dedup_key = f"{row['taxonomy_mode']}|{_norm(q)}|{rc or ''}|{ut or ''}"
            if dedup_key in seen_craft_keys:
                s_rej += 1
                rejected_reasons["duplicate_craft_row"] += 1
                continue
            ok, reason = _validate_craft_row(
                row, blocklist=blocklist, tokenize_fn=tokenize_fn
            )
            if not ok:
                s_rej += 1
                rejected_reasons[reason or "unknown"] += 1
                print(
                    f"[REJECT] {shard_path.name}:{idx} id={row.get('id')} reason={reason}",
                    file=sys.stderr,
                )
                continue
            seen_craft_keys.add(dedup_key)
            accepted_craft.append(row)
            s_acc += 1
        shard_counts[shard_path.name] = {
            "raw": len(raw_rows),
            "accepted": s_acc,
            "rejected": s_rej,
        }

    # 2. Prune unpaired filler, hm_menswear multi-cat mush, and legacy v3 train/val exact-query collisions from base v3 train ONLY
    base_val_norm_qs = {
        _norm(_extract_user_fields(r["messages"][1]["content"])[0]) for r in base_val
    }
    kept_v3_train: list[dict[str, Any]] = []
    dropped_v3_reasons: Counter[str] = Counter()
    for row in base_train:
        reason = _is_noisy_v3_train_row(row)
        if reason is None:
            nq_row = _norm(_extract_user_fields(row["messages"][1]["content"])[0])
            if nq_row in base_val_norm_qs:
                reason = "v3_legacy_query_overlap_with_val"
        if reason is not None:
            dropped_v3_reasons[reason] += 1
        else:
            kept_v3_train.append(row)

    # Deduplicate against base v3 train/val queries
    existing_norm_qs = {
        _norm(_extract_user_fields(r["messages"][1]["content"])[0])
        for r in (kept_v3_train + base_val)
    }
    unique_craft: list[dict[str, Any]] = []
    for row in accepted_craft:
        nq = _norm(_extract_user_fields(row["messages"][1]["content"])[0])
        if nq in existing_norm_qs:
            rejected_reasons["duplicate_against_v3"] += 1
            continue
        unique_craft.append(row)

    # 3. Split craft rows atomically by component & merge (pinning v3-train entities/families to train)
    pinned_ents = {
        _norm(r["canonical_entity_id"])
        for r in kept_v3_train
        if r.get("canonical_entity_id")
    }
    pinned_fams = {_norm_family(r["family_id"]) for r in kept_v3_train if r.get("family_id")}
    craft_train, craft_val = _split_craft_rows_by_component(
        unique_craft,
        val_fraction=val_fraction,
        seed=seed,
        pinned_train_entities=pinned_ents,
        pinned_train_families=pinned_fams,
    )
    final_train = list(kept_v3_train) + list(craft_train)
    final_val = list(base_val) + list(craft_val)

    rng = random.Random(seed)
    rng.shuffle(final_train)

    overlap = _check_train_val_overlap(final_train, final_val)
    if any(v > 0 for v in overlap.values()):
        raise RuntimeError(f"Non-zero train/val overlap detected: {overlap}")

    # Verify ZERO leakage of new craft rows against held-out sources
    craft_leakage_hits = 0
    for row in craft_train + craft_val:
        q, _, _, _ = _extract_user_fields(row["messages"][1]["content"])
        if _check_craft_row_leakage(row, q, blocklist) is not None:
            craft_leakage_hits += 1
    if craft_leakage_hits > 0:
        raise RuntimeError(f"Craft leakage check failed: {craft_leakage_hits}")

    # Audit inherited v3 replay rows honestly so manifest never overstates full isolation
    inherited_by_reason: Counter[str] = Counter()
    inherited_families: set[str] = set()
    inherited_rows = 0
    for row in kept_v3_train:
        q, _, _, _ = _extract_user_fields(row["messages"][1]["content"])
        hit = _check_craft_row_leakage(row, q, blocklist)
        if hit is not None:
            inherited_rows += 1
            inherited_by_reason[hit] += 1
            if hit.startswith("leak_family:"):
                inherited_families.add(hit.split(":", 1)[1])
    inherited_v3_overlaps = {
        "total_rows": inherited_rows,
        "overlapping_families": sorted(inherited_families),
        "by_reason": dict(sorted(inherited_by_reason.items())),
    }

    manifest: dict[str, Any] = {
        "schema_version": "4",
        "contract_version": "v2",
        "prompt_path": str(EXPANDER_V2_PROMPT_PATH.relative_to(ROOT)),
        "prompt_sha256": _sha256_file(EXPANDER_V2_PROMPT_PATH),
        "seed": seed,
        "val_fraction_craft": val_fraction,
        "base_v3_train_count": len(base_train),
        "base_v3_val_count": len(base_val),
        "kept_v3_train_count": len(kept_v3_train),
        "dropped_v3_train_reasons": dict(sorted(dropped_v3_reasons.items())),
        "craft_raw_total": total_raw_craft,
        "craft_accepted_total": len(unique_craft),
        "craft_train_count": len(craft_train),
        "craft_val_count": len(craft_val),
        "craft_rejected_total": sum(rejected_reasons.values()),
        "craft_rejected_reasons": dict(sorted(rejected_reasons.items())),
        "craft_shards": shard_counts,
        "held_out_sources_checked": [name for name, _ in HELD_OUT_SOURCES] + ["sft_v3_val"],
        "craft_leakage_violations": craft_leakage_hits,
        "inherited_v3_replay_overlaps": inherited_v3_overlaps,
        "full_dataset_family_isolated": (
            craft_leakage_hits == 0 and inherited_v3_overlaps["total_rows"] == 0
        ),
        "overlap": overlap,
        "train_stats": _compute_stats(final_train),
        "val_stats": _compute_stats(final_val),
    }

    if not dry_run:
        train_path = output_dir / "train.jsonl"
        val_path = output_dir / "val.jsonl"
        _write_jsonl(train_path, final_train)
        _write_jsonl(val_path, final_val)
        manifest["train_sha256"] = _sha256_file(train_path)
        manifest["val_sha256"] = _sha256_file(val_path)
        (output_dir / "dataset-manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-v3-dir", type=Path, default=DEFAULT_BASE_V3_DIR)
    parser.add_argument("--craft-shards-glob", default=DEFAULT_SHARDS_GLOB)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--val-fraction", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()

    shard_paths = sorted(Path(ROOT).glob(args.craft_shards_glob))
    if not args.audit_only and not shard_paths:
        raise SystemExit(f"No shard files matched glob: {args.craft_shards_glob}")

    manifest = build_dataset(
        base_v3_dir=args.base_v3_dir,
        craft_shards=shard_paths,
        output_dir=args.output_dir,
        val_fraction=args.val_fraction,
        seed=args.seed,
        dry_run=args.dry_run,
        audit_only=args.audit_only,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
