# StyleOS Open Expander · Phase 1 (Contract, Benchmark & SFT Pipeline)

Phase 1 transforms StyleOS's query planner into a standalone, catalog-agnostic **Query Expander + Hard Constraints** package (`styleos.expander`) with a frozen 30-query benchmark, deterministic schema/constraint validation, tiered catalogue eligibility filtering, and a resumable open-weight teacher distillation pipeline.

No local Qwen weights were loaded and no external API calls were made during Phase 1 implementation and verification.

---

## 1. Architecture & Open Contract (`src/styleos/expander/`)

- **Schema & Validator (`src/styleos/expander/contract.py`)**:
  - `ExpanderDecision`: strict Pydantic v2 union envelope (`kind: "plan" | "clarify"`, `plan: ExpansionPlan | None`, `question: str | None`).
  - `HardConstraints`: explicit `budget` (`min_amount`, `max_amount`, `currency`), `required_categories`, `excluded_categories`, `color_families`, `required_materials`, and `excluded_attributes`.
  - `SearchBranch`: `1..6` retrieval branches carrying `role`, `distinctive`, `categories` (`1..3`), English `description` (`12..240` chars), `materials`, and `color_families`.
  - `build_json_schema(allowed_categories=...)`: emits strict JSON Schema compatible with `llama-server` GBNF (`anyOf` nullable fields), vLLM, and structured JSON endpoints across three taxonomy modes:
    - `hm_menswear` (`61` H&M product types),
    - `general_ecommerce` (`24` canonical fashion categories),
    - `open` (unconstrained category strings).
  - `validate_decision_against_query(raw_text, query, allowed_categories=...)`: strips optional `<think></think>` wrappers, validates JSON + strict Pydantic fields, enforces taxonomy compliance, checks distinctive branch / non-duplicate rules, and verifies zero loss of explicit query constraints (budget, excluded categories, excluded attributes/logos, required materials).
- **Shared Prompts (`src/styleos/expander/prompts.py`)**:
  - `EXPANDER_SYSTEM_PROMPT` and `format_user_message` used uniformly across teacher generation, SFT formatting, and evaluation.

---

## 2. Tiered Constraint Filtering Fix (`src/styleos/retrieval/constraints.py`)

In the initial Milestone 1 baseline, `m1-dark-green-corduroy` (`"Show me dark green corduroy trousers."`) lost `corduroy` items (`0.50` `cue@5`) because H&M stores all green corduroy trousers under `colour_group_name = "Greenish Khaki"`, which failed an exact `"Dark Green"` equality filter.

Phase 1 adds:
- `required_materials` extraction (e.g. `corduroy`/`pana`, `linen`/`lino`, `suede`/`ante`, `wool`/`lana`, `leather`/`cuero`, `denim`, `cotton`, `twill`, `flannel`, `knit`),
- `Sneakers` / `zapatillas` / `trainers` negative type rules,
- `expand_color_family` perceptual neighbour mapping (`Dark Green` ↔ `Green`, `Greenish Khaki`, `Other Green`),
- `build_tiered_eligibility_mask`: prioritises exclusions + garment type + material before relaxing exact commercial colour sub-codes to perceptual colour families (`exact` → `color_family_relaxed` → `material_preserved` → `color_family_only` → `base_only`).

### Verified Impact on `vinted-m1-eval-cases.json` (12,109 H&M Items)

| Subset / Case | Arm | Before Tiered Mask | After Tiered Mask | Violations (Top-10) |
| --- | --- | ---: | ---: | ---: |
| `m1-dark-green-corduroy` (`filter_tier = "color_family_relaxed"`) | `semantic_expanded` | 0.500 `cue@5` | **1.000** `cue@5` / `cue@10` | **0** |
| `m1-dark-green-corduroy` (`filter_tier = "color_family_relaxed"`) | `lexical_bm25_filtered` | 0.500 `cue@5` | **1.000** `cue@5` / `cue@10` | **0** |
| Matched 3-way cohort (`n = 9`) | `semantic_expanded` | 0.833 `cue@5` | **0.889** `cue@5` | **0** |
| Matched 3-way cohort (`n = 9`) | `lexical_bm25_filtered` | 0.444 `cue@5` | **0.500** `cue@5` | **0** |
| All cases (`n = 16`) | `semantic_expanded` | 0.906 `cue@5` | **0.938** (`0.9375`) `cue@5` | **0** |

On `m1-dark-green-corduroy`, both `semantic_expanded` and `lexical_bm25_filtered` now surface the four `Greenish Khaki` corduroy trousers (`Slim Straight 5Pkt Cord`, `Kristoff Cord`, `Mike Cord jogger`, `Jacob Cord 5-pkt`) with zero constraint violations.

---

## 3. Frozen 30-Query Benchmark (`configs/evaluation/studies/open-expander-benchmark-v1.json`)

- **30 queries** split evenly into **15 `dev`** and **15 held-out `test`**.
- **6 queries per slice** across 5 capabilities (`cultural_reference`, `aesthetic_style`, `attribute_material`, `budget_and_exclusions`, `abstention_clarify`), bilingual Spanish/English, distributed evenly across `hm_menswear`, `general_ecommerce`, and `open`.
- Zero overlap against all training seeds enforced via NFKD ASCII normalization (`normalize_for_dedup`, `filter_leakage`).

---

## 4. Phase 1 CLI Pipeline & Verified Dry Runs

### 4.1 Commands Executed (No Local Model Weights Loaded)

```sh
PATH="$PWD/.venv/bin:$PATH" .venv/bin/python scripts/run_quality_checks.py

.venv/bin/python scripts/build_sft_seed_queries.py \
  --output-dir data/derived/expander-v1/seeds --count 600 --seed 42

.venv/bin/python scripts/generate_expander_sft.py \
  --seeds data/derived/expander-v1/seeds/seed-queries.jsonl \
  --output-dir data/derived/expander-v1/teacher-fake --fake --limit 30

.venv/bin/python scripts/prepare_sft_dataset.py \
  --accepted data/derived/expander-v1/teacher-fake/accepted.jsonl \
  --output-dir data/derived/expander-v1/sft-fake

.venv/bin/python scripts/evaluate_expander.py \
  --split dev --fake --output data/derived/expander-v1/eval-dev-fake.json

.venv/bin/python scripts/evaluate_expander.py \
  --split test --fake --output data/derived/expander-v1/eval-test-fake.json
```

### 4.2 Observed Results

- **Quality suite**: `ruff check .` passed (`0` errors), `pyright` passed (`0` errors, `0` warnings, `0` informations), `pytest` passed (`258 passed in 3.37s`).
- **Seed generation (`count=600, seed=42`)**: `600` unique normalized seeds (`321` `es`, `279` `en`; `207` `open`, `198` `general_ecommerce`, `195` `hm_menswear`), `leakage_count: 0` against `46` benchmark + M1 reference queries.
- **Resumable generator (`--fake --limit 30`)**: `30/30` accepted (`acceptance_rate: 1.0`), append-only JSONL resume tested in unit tests.
- **ChatML dataset split (`sft-fake`)**: `train_count: 25`, `val_count: 5`, stratified across all 5 slices, `leakage_checked_against: 46`.
- **Benchmark evaluator (`--fake` plumbing)**: `1.0` across `schema_valid_rate`, `valid_overall_rate`, `kind_accuracy`, `taxonomy_compliance_rate`, `budget_preservation_rate`, `exclusion_compliance_rate`, and `material_preservation_rate` on both `dev` (`n=15`) and `test` (`n=15`) (`mean_cue_hit_rate` `0.296` dev / `0.265` test since `--fake` emits generic template phrasing).

### 4.3 Local Teacher Preflight Status (Checksums + Live RAM Headroom Only)

- **`Qwen/Qwen3-14B-GGUF` (`configs/evaluation/qwen3-14b-cultural-reader-r2.json`)**:
  - `llama-server` and `models/cultural-reader/Qwen3-14B-Q4_K_M.gguf` SHA-256 checksums passed.
  - Stopped cleanly at memory gate without loading weights: `9.31 GiB available; 11.5 GiB required`. Free `>= 11.5 GiB` RAM (e.g. closing heavy desktop apps) before running `Qwen3-14B`.
- **`Qwen/Qwen3-8B-GGUF` (`configs/evaluation/qwen3-cultural-reader-r1.json`)**:
  - Passed SHA-256 and memory gate (`status: "preflight_ok"`, `available_gib: 9.329`, `minimum_available_gib: 9.0`, `model_loaded: false`).

---

## 5. Next Human Gate & Phase 2 Preview

Prepared commands for an owner-controlled terminal once ready to run real local teacher distillation (start with a 30-query pilot, then omit `--limit` for all 600 seeds):

```sh
# Primary teacher (requires closing unused apps until available RAM >= 11.5 GiB)
.venv/bin/python scripts/generate_expander_sft.py \
  --seeds data/derived/expander-v1/seeds/seed-queries.jsonl \
  --output-dir data/derived/expander-v1/teacher-qwen14b \
  --model-config configs/evaluation/qwen3-14b-cultural-reader-r2.json \
  --limit 30

# Lighter teacher fallback if RAM headroom stays around 9–11 GiB
.venv/bin/python scripts/generate_expander_sft.py \
  --seeds data/derived/expander-v1/seeds/seed-queries.jsonl \
  --output-dir data/derived/expander-v1/teacher-qwen8b \
  --model-config configs/evaluation/qwen3-cultural-reader-r1.json \
  --limit 30
```

**Phase 2 scope (after real teacher corpus passes gate):** baseline zero-shot `Qwen3-0.6B` on `open-expander-benchmark-v1.json` vs LoRA-finetuned `Qwen3-0.6B` trained on `train.jsonl` / `val.jsonl`, quantized to GGUF (`Q4_K_M` / `Q8_0`), plus optional Phase 3 compact fashion embedding study (`150M–600M`).
