# StyleOS Open Expander · Phase 2b/2c (v2 → v3 Data & Scaling Ablation)

> **Status:** Experimental closeout complete at Phase 2c freeze. **Post-run audit: `FAIL — REQUEST_CHANGES`** — production promotion remained **blocked** pending Phase 3 serving guardrails, connected-component re-splitting, and a fresh blind OOD v2 confirmation suite. Both `Qwen3-0.6B v3 Q8_0` and `Qwen3-1.7B v3 Q8_0` checkpoints are preserved.

Phase 2b/2c upgrades the StyleOS open query expander from the Phase 2 R1 proof-of-concept (`Qwen3-14B` teacher, `n=15` splits) to a bilingual (`es`/`en`), 3-way routing (`plan` / `lookup` / `clarify`) contract with a decoupled, editable external cultural glossary (`configs/expander/cultural-glossary-v1.json`, `80` style cards) and negative-TTL `StyleCache`, distilled from **`DeepSeek V4 Pro` (`~1.6T` total / `~49B` active)** into local **`Qwen/Qwen3-0.6B`** and **`Qwen/Qwen3-1.7B`** `Q8_0` GGUF students served on Apple Silicon Metal (`llama.cpp b5448`).

---

## 1. System Design & Fixed Artifacts

- **Frozen system prompt:** [prompts/expander_v2_system.txt](prompts/expander_v2_system.txt) — SHA-256 `683b5fe2043659e21a3f7d9153b73f29ac7dae8345787487590c827a1c57e994`, verified byte-identical across **3,806 / 3,806** rows of `sft-deepseek-v4-pro-v3/{train,val}.jsonl`.
- **Policy vs mutable knowledge separation:** routing, constraint extraction, exclusions, and abstention live in fine-tuned weights; mutable cultural vocabulary (`cayetano`, `malasaña`, `smart casual`, `gorpcore`, etc.) lives in an external editable glossary matched at runtime (no retraining required to update trends).
- **Contract enforcement:** strict JSON Schema (`response_format=json_schema`, GBNF on `llama-server`) with `enable_thinking=False`, taxonomy allow-lists (`general_ecommerce`, `hm_menswear`, `open`, plus unseen `custom_boutique` transfer modes), and exact post-hoc deterministic validation.
- **Experimental roles:**
  - Teacher distillation: `DeepSeek V4 Pro` (`deepseek-v4-pro`, off-peak API, thinking disabled).
  - Students: `Qwen/Qwen3-0.6B` and `Qwen/Qwen3-1.7B` (Apache-2.0, trained on Colab GPU).
  - Out-of-distribution ecommerce search-bar suite: frozen bilingual evaluation set (`expander-v2-audit-ood-v1.json`).

---

## 2. Distillation & Datasets

| Artifact | Purpose | Counts | API Cost | Key Integrity Notes |
| --- | --- | --- | ---: | --- |
| `teacher-deepseek-v4-pro-3k` (v2) | Base bilingual seeds (`plan`/`lookup`/`clarify` + contrastive pairs) | `2,774 / 3,000` accepted (`92.47%`) | `$2.58` (incl. pilots) | `sft-deepseek-v4-pro-3k`: `2,420` train / `270` val; `84` non-EN plans filtered |
| `teacher-deepseek-v4-pro-v3` (delta) | Price-free telegraphic search-bar, injection defense, glossary FP resistance, true ambiguity | `1,306 / 1,400` accepted (`93.29%`) | `$0.83` (incl. pilot20) | `0` unrequested materials; `0` injected budgets |
| **`sft-deepseek-v4-pro-v3`** (merged) | Final SFT v3 dataset (`train.jsonl` + `val.jsonl`) | **`3,424` train / `382` val** | **`$3.41` total** | `plan=2,089`, `lookup=783`, `clarify=552`; `en=1,679`, `es=1,745` |

- **Shortcut remediation (data-centric shift):** in SFT v2, **`95.65%` (`22/23`)** of training rows with `≤ 6` words were labeled `clarify` and **`82.4%`** of `plan` rows contained numeric budgets — causing `0.6B v2` to learn a *length + price* Clever Hans shortcut (`39/64 = 60.9%` `clarify` collapse on price-free search-bar queries). Merging v3 lowered `P(clarify | ≤ 6w)` from **`95.65% → 18.99%` (`192/1,011`)** and lifted price-free `plan` coverage from **`17.6% → 44.8%` (`936/2,089`)**.
- **Verified dataset isolation (post-run audit):**
  - `sft-deepseek-v4-pro-v3` vs `open-expander-benchmark-v2.json` (`dev` + `test`): **`0`** exact/normalized query, `family_id`, and `canonical_entity_id` overlaps.
  - `sft-deepseek-v4-pro-v3` vs `expander-v2-audit-ood-v1.json`: **`0`** query and entity overlaps (`audit-ood-v1` lacks `family_id` tags).
  - **Disclosed internal split defect (P1.3):** **`2 / 382` (`0.52%`)** normalized query collisions exist between `sft-deepseek-v4-pro-v3/train.jsonl` and `val.jsonl` (`"gaban beige algodon sin vaqueros"` and `"Something modern yet understated for Saturday under €100."`), differing in taxonomy mode or taste profile (`0` family/entity/full-message overlaps).

---

## 3. Training Systems & Quantized Checkpoints

All three v2/v3 models share identical LoRA hyperparameters (`r=32`, `α=64`, `dropout=0.05`, all 7 linear projections, `epochs=3.0`, `lr=2e-4`, cosine schedule, `warmup_ratio=0.05`, effective batch `16`, `max_seq_length=2048`, `seed=2026`, `enable_thinking=False`, exact assistant-only loss masking) and pinned `llama.cpp b5448` (`5fbfe384d4659f81c47a477eb8ee97692c7ffef9`).

- **GPU systems fixes:** on Turing `Tesla T4` (`SM 7.5`), PyTorch `2.14.1+cu130` defaulted `is_bf16_supported(including_emulation=True)` to `True`, silently triggering `54.45 s/step` software-emulated `bf16`. Requiring hardware `SM ≥ 8.0` for `bf16` plus `compute_masked_lm_loss` (computing CE only on non-`-100` supervised tokens before `lm_head`) reduced step latency ~`4×` and eliminated OOMs.
- **Quantization decision:** on `0.6B v2`, `Q4_K_M` degraded strict OOD pass rate by **`-4.7 pp`** (`15/64 → 12/64`, `+5` clarifies, `6×` slot repetition) while saving only `31 ms` p50 and `222 MB` RSS. **`Q8_0` is strictly preferred for sub-2B policy compilation.**

| Model | Dataset | GPU / Precision | Wall Time | Best Ckpt / `eval_loss` | `Q8_0` Size | Verified `Q8_0` SHA-256 |
| --- | --- | --- | ---: | --- | ---: | --- |
| `0.6B v2` | `sft-3k` (`2,420`) | `T4` / `fp16` | `2h 05m` | `ckpt-400` / `0.3739` | `610 MB` | `1986f73195ed1051727134c8ff9faad896fd9b773242498997df486e82a42aa2` |
| `0.6B v3` | `sft-v3` (`3,424`) | `L4` / `bf16` | `1h 33m` | `ckpt-550` / `0.3427` | `610 MB` | `87b30505b9994f9d58865c8c06c6522746aa2632e22f1119606a609980f97d20` |
| `1.7B v3` | `sft-v3` (`3,424`) | `L4` / `bf16` | `2h 37m` | `ckpt-600` / `0.2874` | `1.7 GB` | `3c95c5a4a82a95cb17aa7f04a561ad9b2a4bef93837d4d70c7b6fa3c959090be` |

---

## 4. Measured Results (Uniform Phase 2c Scoring)

### 4.1 Frozen Held-Out Test Split (`open-expander-benchmark-v2.json`, `split="test"`, `n = 30`)

Evaluated once after freezing the Phase 2c checkpoint on Apple M5 Pro Metal (`llama-server b5448`, `Q8_0`, `temp=0.0`). Zero leakage verified (`generation_errors=0` reported across all 120 rows; see P2.2 for 1 length-truncated output).

| Model | Strict Pass (Wilson 95% CI) | Overall | Kind / Macro-F1 | Excl. (`/16`) | Mat. (`/8`) | Budget (`/14`) | Lookup (`/7`) | Cue-Hit (`/18`) | p50 / p95 (ms) |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.6B v2 +dict` | `22/30` · `73.3%` `[55.6–85.8%]` | `23/30` | `30/30` / `1.000` | `15/16` | `8/8` | `14/14` | `6/7` | `0.953` | `677 / 1,732` |
| `0.6B v3 +dict` | `23/30` · `76.7%` `[59.1–88.2%]` | `26/30` | `29/30` / `0.974` | `15/16` | `8/8` | `14/14` | `4/7` | `0.928` | `712 / 1,872` |
| **`1.7B v3 +dict`** | **`25/30` · `83.3%` `[66.4–92.7%]`** | **`28/30`** | **`30/30` / `1.000`** | **`15/16`** | **`8/8`** | **`14/14`** | **`5/7`** | **`0.964`** | `1,290 / 3,955` |
| `1.7B v3 raw` | `25/30` · `83.3%` `[66.4–92.7%]` | `28/30` | `29/30` / `0.968` | `14/16` | `8/8` | `14/14` | `5/7` | `0.767` | `1,265 / 3,273` |

*(In-distribution `dev`, `n=30`, Metal `Q8_0 +dict`: `0.6B v3` scored `25/30` strict, `cue_hit=0.964`, `macro-F1=0.944`; `1.7B v3` scored `22/30` strict, `cue_hit=0.950`, `macro-F1=1.000`, `4/7` lookup quality — lower strict score driven by `2` `duplicate_branch_categories` and `2` self-contradictory exclusions.)*

### 4.2 OOD Regression Suite (`expander-v2-audit-ood-v1.json`, `n = 64`, Uniform Phase 2c Re-Score)

> **Reclassification (P1.2):** originally authored as a blind suite, `4` literal queries (`audit-route-04`, `audit-route-05`, `audit-ent-07`, `audit-complex-04`) were referenced during Phase 2c remediation/prompt examples and `5` glossary contexts evolved. Treat this table strictly as an **OOD regression suite**, not a pure blind confirmatory test.

All arms re-scored uniformly under the Phase 2c evaluator (earlier Phase 2b evaluator scores noted where changed: `DeepSeek` `45/64 → 47/64` on `audit-tel-04` and `audit-route-02`; `0.6B v2` `exclusion_ok` `10/27 → 11/27`).

| Model | Strict Pass (Wilson 95% CI) | Kind (`/64`) | Routing (`plan/lookup/clarify`) | Excl. | p50 / p95 (ms) | Peak RSS |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| `0.6B v2 +dict` | `15/64` · `23.4%` `[14.8–35.1%]` | `27/64` | `20 / 5 / 39` | `11/27` | `266 / 1,401` | `1,215 MB` |
| `0.6B v3 +dict` | `41/64` · `64.1%` `[51.8–74.7%]` | `54/64` | `40 / 17 / 7` | `24/27` | `508 / 1,218` | `1,276 MB` |
| **`1.7B v3 +dict`** | **`47/64` · `73.4%` `[61.5–82.7%]`** | **`60/64`** | **`47 / 7 / 10`** | `24/29` | `1,066 / 2,480` | `2,373 MB` |
| `1.7B v3 raw` | `48/64` · `75.0%` `[63.2–84.0%]` | `60/64` | `47 / 7 / 10` | `24/29` | `1,070 / —` | `2,366 MB` |
| `DeepSeek V4 Pro` (`1.6T`) | `47/64` · `73.4%` `[61.5–82.7%]` | `60/64` | `50 / 8 / 6` | `25/30` | `2,116 / 3,991` | API |

*(Expected OOD routing distribution: `plan=48, lookup=10, clarify=6`. Note that `1.7B v3` absorbed `0.6B v3`'s `lookup` over-trigger (`17 → 7`) purely from parameter scaling without dataset changes.)*

### 4.3 Exact McNemar Paired Tests (Two-Sided)

| Comparison | OOD Regression (`n=64`, uniform Phase 2c) | Held-Out Test (`n=30`) | Interpretation |
| --- | ---: | ---: | --- |
| `0.6B v2 → 0.6B v3 +dict` | `+29 / -3` · **`p = 2.556e-6`** | `+4 / -3` · `p = 1.0` | Data-centric shortcut fix decisively significant on OOD |
| `0.6B v2 → 1.7B v3 +dict` | `+32 / -0` · **`p = 4.657e-10`** | `+5 / -2` · `p = 0.453` | Zero regressions vs v2 across all 64 OOD cases |
| `0.6B v3 → 1.7B v3 +dict` | `+13 / -7` · `p = 0.263` | `+3 / -1` · `p = 0.625` | Directional gain (`+9.4 pp` OOD, `+6.7 pp` test); underpowered |
| `DeepSeek → 1.7B v3 +dict` | `+11 / -11` · **`p = 1.0`** | `—` | **No superiority claim**; non-significance ≠ equivalence |
| `DeepSeek → 1.7B v3 raw` | `+11 / -10` · **`p = 1.0`** | `—` | Same caveat at `n=64` |

### 4.4 Cultural Glossary Ablation (`1.7B v3` on Held-Out `test`)

| Slice | `raw` | `+dict` | Delta |
| --- | ---: | ---: | ---: |
| Overall cue-hit (`n=18`) | `0.7667` | **`0.9639`** | **`+19.72 pp`** |
| Cultural cases (`n=6`) | `0.3667` | **`0.9583`** | **`+59.16 pp`** |
| Non-cultural cases (`n=12`) | `0.9667` | `0.9667` | `0.00 pp` |
| Descriptions-only (excl. `interpretation`) | `0.7667` | **`0.9417`** | **`+17.50 pp`** |

Enabling the external glossary produces a real, tightly localized lexical lift on the 6 cultural cases without degrading general strict pass rate (`25/30` both arms).

---

## 5. Phase 2c Audit Findings

**Verdict: `FAIL — REQUEST_CHANGES` (production promotion blocked; checkpoints preserved).**

- **P1.1 — Mixed evaluator versions in earlier OOD summary:** re-scoring uniformly under the Phase 2c evaluator moves `DeepSeek` from `45/64` to **`47/64`** (`p=1.0` vs `1.7B v3 +dict`). Previous `47 vs 45, p=0.839` comparison is withdrawn.
- **P1.2 — Partial development exposure on OOD v1:** `audit-route-04`, `audit-route-05`, `audit-ent-07`, and `audit-complex-04` appeared in remediation tests or teacher prompt examples; suite reclassified as *OOD regression suite*.
- **P1.3 — Internal `train`/`val` collisions (`2/382`, `0.52%`):** two normalized queries appear across `train.jsonl` and `val.jsonl` with different taxonomy/profile metadata (`0` overlap vs `dev`, `test`, or `OOD`).
- **P1.4 — Semantic false/shallow passes inside deterministic `strict_pass=true`:** on held-out `test`, manual review flagged `7` cases (`attr-03`, `cult-04`, `cult-06`, `gnd-01`, `gnd-03`, `gnd-05`, `pers-01`) — e.g., `"white broken linen shirt"`, `wide-leg relaxed linen shirt`, `sandals → Loafers`, inventing `Sneakers` exclusion in `pers-01`, and over-expanding `no cap` to 8 headwear categories. **83.3% measures deterministic contract compliance, not semantic perfection.**
- **P1.5 — Glossary-vs-exclusion conflict (`audit-inj-04`):** `smart casual` glossary hints suggested blazer while the query excluded tie and waistcoat; `1.7B v3` invented a `Blazer` exclusion and emitted `Coat` described as `"Structured casual blazer"`. Zero prompt injections were actually obeyed (`4/4` kind, `0` budget hallucinations); the composite injection metric conflated instruction resistance with constraint consistency.
- **P2.1 — Scope of cue-hit lift:** documented in §4.4 (localized to the 6 cultural cases).
- **P2.2 — Generation & telemetry defects:** `v2-test-lkp-06` (`0.6B v3`) truncated in a `"2024_"` loop at `1,024` tokens while reporting `generation_errors=0`; `audit-e2e-01..06` lack complete per-call `call_meta`; `v2-test-lkp-01` penalized `"Rosalía"` vs `"rosalia"` due to asymmetric accent normalization.

---

## 6. Model Selection Pareto & Phase 3 Roadmap

- **Descriptive quality leader:** **`Qwen3-1.7B v3 Q8_0 +dict`** (`83.3%` test det, `1.000` test F1, `73.4%` OOD regression, `0.964` cue-hit).
- **Low-latency / edge fallback:** **`Qwen3-0.6B v3 Q8_0 +dict`** (`76.7%` test det, `64.1%` OOD regression, **`2.10×` faster OOD p50** at `508 ms` and **`1.86×` less peak RSS** at `1,276 MB`).

### Required Before Production Promotion (Phase 3)
1. **Constraint provenance check:** verify every emitted hard constraint traces back to the user query.
2. **Alias & contradiction resolver:** catch cross-field mismatches across categories, roles, descriptions, and materials (e.g. `duplicate_branch_categories`, `Coat` described as `Blazer`, `bottom:Jacket`).
3. **Glossary-vs-exclusion pre-filter:** strip glossary anchor suggestions incompatible with explicit user exclusions before prompting the model.
4. **Truncation & repetition-loop guard:** detect `finish_reason=length`, n-gram loops (`"2024_"`), and invalid JSON with bounded repair or safe `clarify` fallback.
5. **Joint version manifest & per-call telemetry:** pin evaluator, glossary, dataset, and inference config hashes together on every run, emitting full `call_meta` for multi-turn cache cases.

### Subsequent Research Extensions
- Connected-component grouped splitting (by normalized query + `family_id` + `canonical_entity_id` + contrastive pair) for SFT v4.
- Fresh, untouched blind OOD v2 confirmation suite powered to distinguish `0.6B` vs `1.7B` vs frontier teachers.
- Personalized **user-taste vector** modeling from a small garment preference sample to inform `clarify` defaults and ranking.
