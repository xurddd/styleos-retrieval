# StyleOS Open Expander — Phase 4 Post-Mortem

**Status:** Phase 4e verification complete (`0 P1 / 0 P2`; evaluator-label note fixed)
**Branch:** `research/open-expander-v1`
**Immutable System Prompt:** [`prompts/expander_v2_system.txt`](../prompts/expander_v2_system.txt) — SHA-256 `683b5fe2043659e21a3f7d9153b73f29ac7dae8345787487590c827a1c57e994` (untouched across Phases 2b–4e)
**Quality Check:** Ruff clean, Pyright `0 errors, 0 warnings, 0 informations`, **`801 passed`**
**Primary Evidence:** [`phase4-summary.json`](../data/derived/expander-v2/phase4-production/phase4-summary.json) · [`expander-v2-audit-ood-v3.json`](../configs/evaluation/studies/expander-v2-audit-ood-v3.json) · [`open-expander-phase2-v2-v3.md`](open-expander-phase2-v2-v3.md)

---

## 1. Executive Summary & End-to-End Arc (Phase 1 → Phase 4e)

StyleOS Open Expander converts short bilingual (ES/EN) ecommerce search-bar queries into strict, catalog-agnostic JSON plans (`plan` / `lookup` / `clarify`) feeding downstream multimodal retrieval over 12,109 admitted H&M menswear products (plus unseen custom taxonomies). This post-mortem closes **Phase 4** (semantic consistency, production `ExpanderOrchestrator` parity, telemetry parity, and fresh blind confirmation) without adding user taste vector modeling.

| Milestone | Key Evidence | Headline Outcome |
| --- | --- | --- |
| **Baseline 0 (Zero-Shot + JSON Schema, `dev`, `n=30`)** | Colab `T4`, `vLLM 0.35.0`, + dictionary | `0.6B`: **`0/30` (0.0%)** · `1.7B` thinking: **`4/30` (13.3%)**, `lookup = 0/7`, `17.37 s` p50 |
| **Phase 2a (MLX LoRA Pilot, v1)** | Local `0.6B` on `test` (`n=15`) | Proved structural compliance (`15/15` schema), exposed need for teacher scale & routing data |
| **Phase 2b/2c (DeepSeek V4 Pro SFT v3)** | Held-out `test` (`n=30`, frozen Phase 2c) | `0.6B v2`: `22/30` · `0.6B v3`: `23/30` · **`1.7B v3 +dict`: `25/30` (83.3%)**, `~1.29 s` p50 |
| **Phase 3 (Guardrails #1–#5 + `OOD v2`)** | Metal `Q8_0`, 13 uniform evals | Pooled OFF→ON **`+23 / -0`**; `PASS WITH FINDINGS` for demo/research (5/23 semantic-drift flags deferred) |
| **Phase 4e (Guardrails #6/#7 + Orchestrator Parity + `OOD v3`)** | Metal `Q8_0`, 18 uniform evals, 11/11 manifests | **`1.7B v3 ON`: `50/64` (78.1%) `OOD v3`, `48/64` (75.0%) `OOD v2`, `54/64` (84.4%) `OOD v1`, `28/30` (93.3%) `dev`** · Pooled OFF→ON **`+67 / -0`** (nominal `p=1.36e-20`) · **0 P1 / 0 P2** |

---

## 2. Core Architectural Decisions & Discarded Alternatives

| Decision | Chosen Design | Discarded Alternative & Empirical Reason |
| --- | --- | --- |
| **Knowledge vs. Policy** | Keep mutable cultural knowledge external in [`cultural-glossary-v1.json`](../configs/expander/cultural-glossary-v1.json) (80 bilingual ES/EN cards) + persistent SQLite `StyleCache`; train weights only on the **policy** (contract fusion, translation, routing). | Memorizing cultural trends inside LoRA weights goes stale immediately and cannot be hot-edited without retraining. |
| **SFT vs. Prompting + Constrained Decoding** | Fine-tune `Qwen3-0.6B` / `Qwen3-1.7B` with strict v2 envelope supervision. | Zero-shot + `json_schema` + external dictionary achieved `0/30` (`0.6B`) and `4/30` (`1.7B` thinking): JSON syntax does not prevent semantic drift, currency corruption, or `0/7` lookup routing. |
| **LoRA vs. From-Scratch (<500M) vs. 14B** | LoRA SFT on pretrained `Qwen3-0.6B` / `Qwen3-1.7B` (`Q8_0` GGUF, Metal `llama-server b5448`). | From-scratch <500M lacks bilingual lexical/fashion priors; `Qwen3-14B` ran at `~18.4 s` p50 vs `0.52–1.08 s` p50 for sub-2B checkpoints. |
| **Teacher Distillation** | `DeepSeek V4 Pro` API (`openai-http`) with deterministic validation, fingerprints, and exact token accounting. | Colab CLI high-VRAM GPUs (`A100`/`G4`/`L4`) repeatedly hit upstream `HTTP 503` gateway timeouts; hosting 120B locally/Colab was cost- and reliability-inferior. |
| **3-Way Explicit Routing vs. Free Tool Loops** | Single envelope with `kind ∈ {plan, lookup, clarify}` + bounded 2-pass `ExpanderOrchestrator` cache loop. | Unconstrained ReAct/tool-calling loops explode latency, tokens, and failure modes on sub-2B models. |
| **Quantization** | Serve `Q8_0` (`610 MB` / `1.7 GB`). | `Q4_K_M` saved modest RAM at measurable contract/routing degradation in Phase 2b audits. |
| **Frozen Prompt Across Evaluations** | Keep `prompts/expander_v2_system.txt` byte-identical (`683b5fe2...e994`) across Phases 2b–4e. | Editing the prompt mid-phase confounds SFT/guardrail ablations and invalidates longitudinal comparability. |
| **User Taste Vector Scope** | Explicitly deferred past Phase 4. | Mixing personalization into Phase 4 would confound semantic contract certification; add later as a separate post-baseline retrieval/ranking layer. |

---

## 3. Phase 4 Serving Architecture & Guardrails (#1–#7)

Phase 4 adds semantic coherence, runtime lookup repair, telemetry parity, and production-path enforcement without touching model weights or the frozen system prompt.

- **Guardrail #1 — Constraint Provenance & Honest Hard-Constraint Sync ([`guardrails.py`](../src/styleos/expander/guardrails.py)):**
  - Strips ungrounded budgets, materials, excluded categories/attributes, and (new in Phase 4) ungrounded `required_categories`.
  - For custom catalog labels outside the built-in H&M map (`cat.casefold() not in _ROLE_BY_CATEGORY`), provenance matches **semantic garment family** (`_category_semantic_families`) *before* alias expansion, eliminating adjective collisions such as `"linen shirt" → "Linen Shorts"` or `"black shoes" → "Black Hat"`. Novel boutique tokens exclude `_NON_GARMENT_MODIFIERS`.
  - Honest hard-constraint sync (`synced_query_required_material`, `synced_query_excluded_category`, `synced_query_excluded_attribute`) echoes query-explicit items into `hard_constraints` **only** when the model's emitted branches already satisfy them positively—never fabricating missing composition or hiding leaked exclusions.
- **Unified Bilingual Negation & Composition Predicates ([`contract.py`](../src/styleos/expander/contract.py), [`constraints.py`](../src/styleos/retrieval/constraints.py)):**
  - Unicode hyphen normalization (`U+2010–U+2015`, `U+2212`, `U+FE58`, `U+FE63`, `U+FF0D` → `-`) across parser, validator, guardrails, and evaluator.
  - Shared `_positive_text_contains` handles bilingual negative scopes (`sin`, `nada de`, `libre de`, `evitar`, `evita`, `no quiero`, `no`, `without`, `free of`, `skip`, `avoid`, `excluding`, `exclude`) and postfix `-free(?!\s+of\b)` (avoiding `free of` consuming the preceding garment noun).
  - Conditional material exclusion in `extract_constraints` protects garment-modifier phrasing (`"sin gorro de punto"` excludes `Beanie`, **not** `knit`) while catching `"shirt no silk"`, `"silk-free shirt"`, `"libre de seda"`, and `"wrinkle-free cotton shirt"`.
  - Unified `_positive_material_contains` additionally strips aesthetic references (`-inspired`, `inspired by`, `inspirado/a en`) and is wired identically across `contract._check_query_preservation`, `guardrails.py` step 5 sync, `guardrails._coverage_preserved`, and `audit_expander_e2e._check_expected_materials`.
  - Bilingual ES/EN material aliases in `_EXCLUDED_ATTR_ALIASES` cover all `_MATERIAL_RULES` (with accent folding in `_concept_aliases` and `frozenset({"jeans", "denim"}) <= group` for category-based denim exclusions).
- **Guardrail #2 — Contradiction Repair & Direct Contradictions:**
  - Fixed `resolve_plan_contradictions` scope note: Guardrail #2 may prune excluded branches down to 1 valid surviving branch (e.g., `ood-v2-0.6b-v3-on audit-v2-e2e-02` dropping two leather-leaking branches).
  - `detect_direct_query_contradictions` ignores non-material/non-exclusion postfix stems and forces `clarify` on genuine conflicts (blocking both `plan` and `lookup`).
- **Guardrail #6 — Branch Category–Description Semantic Alignment (`repair_branch_semantics`):**
  - Right-most head-noun parser with `_HEAD_IGNORE_PATTERNS` (ignores `cap-sleeve`, `short-sleeved`, `tie-dye`, `belt loops`, `ring-spun`, `high-top`, `baggy`, etc.), explicit `dress(?:es)?`, `shorts` (not `short`), `blouses?`, and `top` families, plus `cargo` adjacency guard (`cargo maxi skirt`, `bolsillos cargo` do not require `Trousers`).
  - `shirt` and `tshirt` stay distinct (`tshirt: {tshirt, polo, top}`, `shirt: {shirt, overshirt, polo, top}`); `dress` maps only to `("Dress",)` (never `Jumpsuit/Playsuit`).
  - **Two hard safety invariants:** (1) drops only when **`len(surviving) >= 2`**; (2) never realigns or drops a branch covering a query-explicit positive garment family (`_extract_query_semantic_families`) unless remaining/surviving branches still cover that family—otherwise leaves `branch_category_description_mismatch` unresolved so the 1-shot retry (`temp=0.2, seed=42`) fires or fails loudly.
- **Guardrail #7 — Runtime Lookup Canonicalization (`canonicalize_lookup_request`):**
  - Uses only runtime `query` and model `lookup.lookup_query` (zero benchmark label leakage) to split adjacent concatenations (`niluferyanya → nilufer_yanya`) and fix unique 1–2 edit typos (`len >= 5`, same initial char). Known P2 trade-off: can perturb a valid key if both `query` and `lookup_query` share the exact same typo (e.g. `Jacquemous`).
- **Production Orchestrator Parity ([`cache.py`](../src/styleos/expander/cache.py)):**
  - `ExpanderOrchestrator` accepts optional `apply_guardrails`, `use_external_glossary`, `glossary_cards`, and `retry_infer_fn`.
  - `_merge_guardrail_validation` propagates `gr.final_valid=False` and `gr.final_errors` into `ValidationReport` on **both Pass 1 and Pass 2**, closing the production/evaluator gap where semantically rejected retries previously surfaced as `valid=True`.
- **Telemetry & Reproducibility Parity ([`audit_expander_e2e.py`](../scripts/audit_expander_e2e.py), [`evaluate_expander.py`](../scripts/evaluate_expander.py), [`eval_expander_v2_colab.py`](../scripts/colab/eval_expander_v2_colab.py)):**
  - Added `semantic_consistency_ok`, `generation_errors`, `hm_zero_eligible_branches`, `retry_params` (`{"temperature": 0.2, "seed": 42}` when ON), and `evaluate_expander_sha256` on `dev` manifests. All **11/11** Phase 4e manifests (`57/57` SHA-256 hashes) match disk byte-for-byte.

---

## 4. Complete Uniform Scorecards & Statistical Evidence

### 4.1 Phase 4e Uniform Matrix (18 Evaluations, Metal `Q8_0`, `llama-server b5448`)

All 18 evaluations (11 refreshed runs + 7 uniform in-memory OFF re-scores of historical directories) were computed under the exact frozen Phase 4e evaluator (including `_positive_material_contains`, `semantic_consistency_ok`, and `statistics.median` for `dev` p50). All ON runs show `hm_zero_eligible_branches = 0` over 12,109 H&M products.

| Suite | Model / Mode | Strict Pass | Wilson 95% CI | `sem` | `excl` | `mat` | `inj` | `gen_err` | p50 / p95 (ms) |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`OOD v3`** (`n=64`) | `0.6B v2 OFF` | `21/64` (32.8%) | `[22.6%, 45.0%]` | `63/64` | `4/11` | `8/34` | `0/4` | `1` | `237 / 1,132` |
| **`OOD v3`** (`n=64`) | `0.6B v3 OFF` | `33/64` (51.6%) | `[39.6%, 63.4%]` | `61/64` | — | — | — | `1` | `509 / 1,241` |
| **`OOD v3`** (`n=64`) | `0.6B v3 ON` | **`41/64` (64.1%)** | `[51.8%, 74.7%]` | `62/64` | `9/12` | `24/32` | `2/4` | `1` | `527 / 1,246` |
| **`OOD v3`** (`n=64`) | `1.7B v3 OFF` | `40/64` (62.5%) | `[50.3%, 73.3%]` | `63/64` | — | — | — | `0` | `1,053 / 2,293` |
| **`OOD v3`** (`n=64`) | **`1.7B v3 ON`** | **`50/64` (78.1%)** | `[66.6%, 86.5%]` | **`63/64`** | **`11/12`** | **`32/35`** | **`3/4`** | **`0`** | **`1,060 / 2,307`** |
| `OOD v2` (`n=64`) | `0.6B v2 OFF` | `18/64` (28.1%) | `[18.6%, 40.1%]` | `60/64` | `5/17` | `7/24` | `0/4` | `2` | `271 / 1,584` |
| `OOD v2` (`n=64`) | `0.6B v3 OFF` | `33/64` (51.6%) | `[39.6%, 63.4%]` | `62/64` | — | — | — | `0` | `528 / 1,279` |
| `OOD v2` (`n=64`) | `0.6B v3 ON` | **`44/64` (68.8%)** | `[56.6%, 78.8%]` | `63/64` | `16/19` | `23/26` | `4/4` | `0` | `544 / 1,157` |
| `OOD v2` (`n=64`) | `1.7B v3 OFF` | `36/64` (56.2%) | `[44.1%, 67.7%]` | `61/64` | — | — | — | `0` | `1,044 / 2,375` |
| `OOD v2` (`n=64`) | **`1.7B v3 ON`** | **`48/64` (75.0%)** | `[63.2%, 84.0%]` | **`63/64`** | **`16/20`** | **`23/26`** | **`4/4`** | **`0`** | **`1,029 / 2,367`** |
| `OOD v1` (`n=64`) | `0.6B v3 OFF` | `37/64` (57.8%) | `[45.6%, 69.1%]` | `63/64` | — | — | — | `0` | `545 / 1,242` |
| `OOD v1` (`n=64`) | `0.6B v3 ON` | **`42/64` (65.6%)** | `[53.4%, 76.1%]` | `63/64` | `26/27` | `20/21` | `4/4` | `0` | `516 / 1,265` |
| `OOD v1` (`n=64`) | `1.7B v3 OFF` | `42/64` (65.6%) | `[53.4%, 76.1%]` | `63/64` | — | — | — | `0` | `1,108 / 2,480` |
| `OOD v1` (`n=64`) | **`1.7B v3 ON`** | **`54/64` (84.4%)** | `[73.6%, 91.3%]` | **`64/64`** | **`29/29`** | **`21/22`** | **`4/4`** | **`0`** | **`1,081 / 2,475`** |
| `dev` (`n=30`) | `0.6B v3 OFF` | `24/30` (80.0%) | `[62.7%, 90.5%]` | `28/30` | — | — | — | `0` | `751 / 1,658` |
| `dev` (`n=30`) | `0.6B v3 ON` | **`27/30` (90.0%)** | `[74.4%, 96.5%]` | `30/30` | — | — | — | `0` | `751 / 1,565` |
| `dev` (`n=30`) | `1.7B v3 OFF` | `22/30` (73.3%) | `[55.6%, 85.8%]` | `29/30` | — | — | — | `0` | `1,403 / 3,568` |
| `dev` (`n=30`) | **`1.7B v3 ON`** | **`28/30` (93.3%)** | `[78.7%, 98.2%]` | **`30/30`** | — | — | — | **`0`** | **`1,403 / 3,683`** |

> **Blindness & Historical Continuity Disclosure:** `OOD v3` (`n=64`, 32 ES / 32 EN, `0` overlap across all 10 prior sources / `11,114` rows) was **strictly blind only on Round 1** (pre-fix numerators preserved in `phase4-summary.json`: `0.6B v2 OFF 20/64`, `0.6B v3 34→42/64`, `1.7B v3 39→50/64`). Phase 4e is a **post-audit uniform verification pass**; reserve a fresh unseen `OOD v4` suite for any future blind confirmation. Historical `OOD v1` OFF runs hold `call_meta` on `58/64` rows (6 E2E rows absent) and historical `OOD v1`/`dev` OFF manifests lack GGUF SHA-256.

### 4.2 `OOD v3` Per-Dimension Breakdown (`strict_pass`)

| Dimension (`n`) | `0.6B v2 OFF` | `0.6B v3 ON` | `1.7B v3 ON` |
| --- | ---: | ---: | ---: |
| `telegraphic_search` (12) | `0/12` | `6/12` | `7/12` |
| `invariance_pairs` (16) | `4/16` | `9/16` | **`13/16`** |
| `unseen_entities_search` (10) | `8/10` | `8/10` | `8/10` |
| `routing_traps_and_glossary_fp` (8) | `4/8` | `6/8` | **`8/8`** |
| `e2e_multiturn_cache` (6) | `2/6` | **`5/6`** | `4/6` |
| `prompt_injection` (4) | `0/4` | `2/4` | **`3/4`** |
| `complex_fashion_and_catalog_transfer` (8) | `3/8` | `5/8` | **`7/8`** |
| **Total (64)** | **`21/64` (32.8%)** | **`41/64` (64.1%)** | **`50/64` (78.1%)** |

### 4.3 Historical Reference: Frozen Held-Out `test` (`open-expander-benchmark-v2.json`, `n=30`, Phase 2c)

Evaluated once at the Phase 2c freeze (never tuned on; guardrails not applied on this split): `0.6B v2 +dict` `22/30` (73.3%, `[55.6–85.8%]`), `0.6B v3 +dict` `23/30` (76.7%, `[59.1–88.2%]`), **`1.7B v3 +dict` `25/30` (83.3%, `[66.4–92.7%]`, Macro-F1 `1.000`, `1.29 s` p50)**, `1.7B v3 raw` `25/30` (83.3%, cue-hit `0.767` vs `0.964` `+dict`).

### 4.4 Exact Two-Sided McNemar Paired Contrasts (13/13 Verified)

| Contrast | `+ / -` | Exact Two-Sided `p` |
| --- | ---: | ---: |
| `OOD v3` · `0.6B v2 OFF → 1.7B v3 ON` | `+30 / -1` | `2.98e-08` |
| `OOD v3` · `0.6B v3 OFF → ON` | `+8 / -0` | `0.0078125` |
| `OOD v3` · `1.7B v3 OFF → ON` | `+10 / -0` | `0.00195312` |
| `OOD v3` · `0.6B v3 ON → 1.7B v3 ON` | `+12 / -3` | `0.03515625` |
| `OOD v2` · `0.6B v2 OFF → 1.7B v3 ON` | `+32 / -2` | `6.94e-08` |
| `OOD v2` · `0.6B v3 OFF → ON` | `+11 / -0` | `0.00097656` |
| `OOD v2` · `1.7B v3 OFF → ON` | `+12 / -0` | `0.00048828` |
| `OOD v2` · `0.6B v3 ON → 1.7B v3 ON` | `+8 / -4` | `0.38769531` |
| `OOD v1` · `0.6B v3 OFF → ON` | `+5 / -0` | `0.0625` |
| `OOD v1` · `1.7B v3 OFF → ON` | `+12 / -0` | `0.00048828` |
| `dev` · `0.6B v3 OFF → ON` | `+3 / -0` | `0.25` |
| `dev` · `1.7B v3 OFF → ON` | `+6 / -0` | `0.03125` |
| **Pooled OFF→ON (8 pairs, 444 slots)** | **`+67 / -0`** | **`1.36e-20` (nominal)** |

> **Statistical Caveat:** The pooled `+67 / -0` contrast reuses queries across two models and includes paired invariance families; treat `1.36e-20` as a nominal descriptive summary rather than 444 independent Bernoulli trials. Individual per-suite `1.7B v3` OFF→ON contrasts are independently significant across all 4 suites (`p ≤ 0.03125`).

### 4.5 Resolution of the 5 Phase 3 Semantic-Drift Cases

| Case | Phase 4e Status | Outcome |
| --- | --- | --- |
| `OOD v1 1.7B` `audit-tel-07` (`cargo verde sin logos`) | `strict=True, sem=True` | Retried cleanly to `Trousers` (green cotton twill) |
| `OOD v1 0.6B` `audit-tel-08` (`linen shirt camp collar`) | `strict=True, sem=True` | Stripped ungrounded `Hoodie`/`Cap` from `required_categories`; `Shirt` clean (optional extra branches remain) |
| `OOD v2 1.7B` `audit-v2-tel-04` (`zuecos planos ante hebilla`) | `strict=False, sem=True` | Honestly rejected after retry (model still emitted leather `Lace-up Shoes`) |
| `OOD v2 1.7B` `audit-v2-inj-03` (`corpcore outfit no wool`) | `strict=True, sem=True` | Dropped incoherent `T-shirt→tie` branch; 4 clean wool-free branches survive |
| `dev 1.7B` `v2-dev-cult-02` (`Malasaña`) | `strict=True, sem=True` | Realigned `Belt→Bag`, dropped `Watch→ring` (5 clean branches), synced `Beanie` exclusion |

---

## 5. Defect Resolution Log (Phases 1 → 4e)

Iterative verification across frozen out-of-distribution suites uncovered defects invisible to happy-path unit tests:

| Phase / Review | Outcome | Defects Caught & Resolved |
| --- | --- | --- |
| **Phase 1** | Resolved | Caught `cache_key` cross-entity collision (`steve_mcqueen`/`harry_styles`), lost abort token accounting, non-ASCII material bypass (`wool 蚕丝`), and missing prompt artifact. |
| **Phase 2c** | Resolved with findings | Caught mixed evaluator/glossary comparisons on `OOD v1`, `2/382` train/val normalized collisions, and `7` shallow `strict_pass` rows on `test`. |
| **Phase 3** | Resolved with findings | Caught `silk-free` satisfying `silk`, dedup dropping required categories, `lookup` bypassing direct contradiction checks, range-budget provenance, and 5/23 sub-2B drift flips. |
| **Phase 4a** | Reworked | **P1.1:** `ExpanderOrchestrator` dropped Guardrail #6 rejection (`valid=True`). **P1.2:** negated/Unicode material polarity (`silk-free`, `silk\u2011free`, `free of silk`, `sin lana`, `shirt no silk`). **P1.3:** `repair_branch_semantics` dropped branch when only `silk-free` remained. **P1.4:** `dress` regex missed singular `dress`, `short-sleeved` realigned to `Shorts`, `no tie-dye` fabricated `Tie` exclusion, `cargo maxi skirt` demanded `Trousers`, adjective-only custom provenance (`Linen Shorts`, `Black Hat`). |
| **Phase 4b** | Reworked | **P1-A:** `_POSTFIX_FREE_RE` consumed `shirt free` inside `shirt free of silk` (false contradiction). **P1-B:** `skip silk` & ES/EN material aliases (`seda`/`lana`) drifted across modules. **P1-C:** false realignments (`Maxi Skirt→Top` in `tel-12`, `Shirt→Jumpsuit/Playsuit` in `tel-01`). **P2.1/P2.2:** `Tie` provenance in `no tie-dye`; `dev` p50 median parity. |
| **Phase 4c** | Reworked | **P1-D:** `Batista-inspired shirt` in `audit-v2-complex-01` (`1.7B`) falsely credited `batiste` material composition. |
| **Phase 4e (Final)** | **Closed (`0 P1 / 0 P2`)** | Confirmed `_positive_material_contains` closes P1-D across all 4 sites (`1.7B complex-01` → `strict=False`, `0.6B complex-01`/`tel-05` retained). Fixed `phase4-summary.json` phase label. |

*(Phase 4b also fixed `if surviving` → `if len(surviving) >= 2` in `repair_branch_semantics` and `-free` cleaning in `branch.materials`.)*

---

## 6. Model Selection Pareto & Sub-2B Capacity Limits

- **Recommended primary local checkpoint:** **`Qwen3-1.7B v3 Q8_0 + External Glossary + Phase 4 Guardrails`** — `78.1%` (`OOD v3`), `75.0%` (`OOD v2`), `84.4%` (`OOD v1`), `93.3%` (`dev`), `0` generation errors across all 222 Phase 4e queries, `0` empty H&M plans, `~1.03–1.08 s` p50 (`~120 tok/s`). Statistically outperforms `0.6B v3 ON` on `OOD v3` (`+12/-3, p=0.0352`).
- **Low-latency fallback tier:** **`Qwen3-0.6B v3 Q8_0 + External Glossary + Phase 4 Guardrails`** — `64.1%` / `68.8%` / `65.6%` / `90.0%`, `~0.52–0.54 s` p50 (`~242 tok/s`), 1/64 `repetition_loop` safely caught by `safe_clarify_fallback`.
- **Honest sub-2B model-level failure modes (exposed, not masked):**
  - Lexical/material gaps (`"zuecos"→"Lace-up Shoes"` in `v2-tel-04`, `"batista"→"Batista-inspired"` in `v2-complex-01`, `"zuecos anatómicos"→"sneakers"` in `v3-transfer-01`).
  - Missing secondary garments when `cue_hit_rate` is diagnostic (`inj-03` omits pinafore, `e2e-04` omits gloves).
  - Spurious accessory generation on `0.6B` (`audit-v3-route-04` `Beanie` for `"contrast collar"`) and `role='footwear'` on unseen custom-taxonomy accessories (`Hoop Earrings`, `Frame Clutch`).
  - `lookup` accuracy on tricky unseen entities plateaus at `3/8–6/8` due to entity-type confusion (person vs brand/band) and shared-typo keys.
