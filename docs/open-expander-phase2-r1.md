# StyleOS Open Expander · Phase 2 R1 (Qwen3-0.6B MLX LoRA SFT & Post-Run Audit)

Phase 2 R1 distills the Phase 1 teacher planner (`Qwen/Qwen3-14B-GGUF` `Q4_K_M`) into a local **`Qwen/Qwen3-0.6B`** student via MLX LoRA on Apple M5 Pro (24 GB unified memory), evaluated unconstrained on [open-expander-benchmark-v1.json](configs/evaluation/studies/open-expander-benchmark-v1.json) (`15 dev` / `15 test`) and followed by an independent post-run audit.

---

## 1. Dataset & Training Configuration

- **Seed generation (`data/derived/expander-v1/seeds-v2`)**: `600` bilingual queries (`seed=42`), `0` normalized overlap against the `46` frozen benchmark + M1 reference queries (`seed_queries_sha256: sha256:e25095ad26506d1c3c3f66ef797afa42ee6220888541c3a84b020448bcb33806`).
- **Teacher distillation (`data/derived/expander-v1/teacher-qwen14b-v3`, `limit=300`)**: `232 / 300` accepted (**`77.33%`**) under the calibrated strict validator across slices (`attribute_material`: 64, `aesthetic_style`: 58, `cultural_reference`: 49, `budget_and_exclusions`: 47, `abstention_clarify`: 14), taxonomy modes (`general_ecommerce`: 85, `hm_menswear`: 75, `open`: 72), and languages (`en`: 118, `es`: 114).
- **Grouped ChatML split (`data/derived/expander-v1/sft-v3`)**: **`209` train** (`96` families) / **`23` val** (`11` families), **`family_overlap_count: 0`**, `leakage_checked_against: 46`.
- **MLX SFT formatting (`data/derived/expander-v1/mlx-sft-v3`)**: `messages` format (`mask_prompt_compatible: true`, `enable_thinking: false`), max sequence length **`1,436` tokens** (`0` samples exceeding `2,048`).
- **LoRA run ([qwen3-0.6b-lora-r1.yaml](configs/training/qwen3-0.6b-lora-r1.yaml))**:
  - Model: `Qwen/Qwen3-0.6B` (`5.767M / 596.050M` trainable parameters = **`0.968%`**)
  - Hyperparameters: `lora`, `num_layers=16`, `rank=16`, `scale=20.0`, `dropout=0.05`, `batch_size=4`, `lr=1.0e-4`, `iters=300`, `max_seq_length=2048`, `mask_prompt=true`, `val_batches=-1`
  - Wall time: **`5m57s`** (`~1,060–1,194 tok/s`, `train_loss 1.140 -> 0.071`)
  - Validation cross-entropy curve: `iter 1: 1.698` → `iter 50: 0.514` → `iter 100: 0.466` → **`iter 150: 0.463` (lowest val loss)** → `iter 200: 0.480` → `iter 250: 0.523` → `iter 300: 0.540`
  - **Checkpoint selection (strictly on `dev`)**: despite lower cross-entropy at `iter 150`, `iter 300` substantially outperformed `iter 150` on `dev` contract compliance (`9/15` vs `5/15` overall; `15/15` vs `14/15` schema; `3/4` vs `1/4` exclusions), so `iter 300` was fused into `models/expander-qwen3-0.6b-r1-fused`.
  - **GGUF conversion note**: sparse checkout of `llama.cpp`'s `convert_hf_to_gguf.py` failed on missing `conversion` module dependency; therefore `Qwen3-0.6B` R1 was evaluated strictly unconstrained via `mlx-lm` (no GBNF grammar), establishing that **`15/15` JSON schema validity was learned end-to-end by SFT weights**.

---

## 2. Measured Evaluation Scorecards (`open-expander-benchmark-v1.json`)

*(With `n=15` per split, each query shifts aggregate rates by `6.67` percentage points; exclusions have `n=4` in `dev` and `n=5` in `test`; `generation_errors=0` across all 7 runs.)*

### 2.1 Development Split (`dev`, `n = 15`)

| Model / Condition | Decoding | Schema | Contract Overall (`valid_overall`) | Kind | Taxonomy | Budget | Exclusions | Material | Cue-Hit (`/12`) | p50 / p95 (ms) | Peak MLX RAM |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3-0.6B` zero-shot | MLX (free) | `0/15` (0.0%) | `0/15` (0.0%) | `0/15` | `0/15` | `0/7` | `0/4` | `0/3` | `0.000` (`0.0`) | `1,695 / 3,593` | `1.98 GB` |
| `Qwen3-0.6B` LoRA `iter 150` | MLX (free) | `14/15` (93.3%) | `5/15` (33.3%) | `12/15` | `12/15` | `7/7` | `1/4` | `3/3` | `0.421` (`5.05`) | `2,431 / 6,989` | `2.70 GB` |
| **`Qwen3-0.6B` LoRA `iter 300`** | **MLX (free)** | **`15/15` (100%)** | **`9/15` (60.0%)** | **`13/15`** | **`13/15`** | **`7/7`** | **`3/4`** | **`3/3`** | **`0.438` (`5.25`)** | **`2,313 / 3,329`** | **`2.61 GB`** |
| `Qwen3-14B` teacher | `llama-server` GBNF | `15/15` (100%) | `11/15` (73.3%) | `14/15` | `14/15` | `7/7` | `4/4` | `3/3` | `0.535` (`6.42`) | `18,280 / 21,397` | `—` |

### 2.2 Held-Out Test Split (`test`, `n = 15`, Run Once After `dev` Selection)

| Model / Condition | Decoding | Schema | Contract Overall (`valid_overall`) | Kind | Taxonomy | Budget | Exclusions | Material | Cue-Hit (`/12`) | p50 / p95 (ms) | Peak MLX RAM |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3-0.6B` zero-shot | MLX (free) | `0/15` (0.0%) | `0/15` (0.0%) | `0/15` | `0/15` | `0/6` | `0/5` | `0/3` | `0.000` (`0.0`) | `1,457 / 3,154` | `1.98 GB` |
| **`Qwen3-0.6B` LoRA fused (`iter 300`)** | **MLX (free)** | **`15/15` (100%)** | **`7/15` (46.7%)** | **`13/15`** | **`10/15`** | **`6/6`** | **`0/5`** | **`2/3`** | **`0.417` (`5.0`)** | **`1,874 / 2,591`** | **`1.98 GB`** |
| `Qwen3-14B` teacher | `llama-server` GBNF | `15/15` (100%) | `12/15` (80.0%) | `14/15` | `14/15` | `6/6` | `2/5` | `3/3` | `0.536` (`6.43`) | `18,473 / 22,629` | `—` |

On held-out `test`, distilled **`Qwen3-0.6B` R1** runs **~9.9× faster (`1.87 s` vs `18.47 s` p50)** at **`1.98 GB` peak RAM**, moves **schema validity from `0/15` to `15/15` (unconstrained)** and **budget preservation from `0/6` to `6/6`**, while surfacing sharp transfer gaps on **held-out exclusions (`0/5`)** and **taxonomy precision (`10/15`)**.

---

## 3. Post-Run Audit Findings

**Audit verdict:** **`PASS WITH FINDINGS`** to close R1 honestly; **does NOT approve production promotion**.

1. **P1 — Evaluator `valid_overall` vs strict benchmark conjunction:** [evaluate_expander.py](scripts/evaluate_expander.py) defines `valid_overall` via `validate_decision_against_query` + `kind_match`, not requiring every expected benchmark sub-field (`exclusion_ok != False`). On `Qwen3-14B` `test`, `3` cases (`test-aest-01`, `test-ex-01`, `test-ex-02`) satisfied the relaxed validator (`12/15`) while missing complete benchmark exclusion arrays (`9/15` under strict conjunction). Both definitions should be reported explicitly rather than rewriting R1 scores.
2. **P1 — Why `Qwen3-0.6B` scored `0/5` on `test` exclusions:**
   - `test-aest-01`: dropped `football`/`team` and invented unrequested `Tie`, `Costumes`, `Giftbox` exclusions.
   - `test-attr-03`: over-abstained (`kind="clarify"`) on `"punto gris claro"`, simultaneously losing `kind`, `material`, and `logo` exclusion.
   - `test-ex-01`: hallucinated `Denim` and `Leather` as categories while dropping `Tie`.
   - `test-ex-02`: emitted out-of-taxonomy `Hat` in `general_ecommerce` while omitting `Cap` and `Beanie`.
   - `test-ex-03`: mistranslated `"sin americana"` as `"American"`, added `Denim`, and omitted `Blazer`/`Boots`.
3. **P1 — `10/15` taxonomy rate mixes two distinct failure types:** `3` genuine out-of-taxonomy errors (`Overshirt` outside H&M, `Denim/Leather` as categories, `Hat` in `general_ecommerce`) plus `2` `kind` errors (`test-attr-03`, `test-abs-01`) where `taxonomy_ok` is penalized mechanically.
4. **P1 — Contradictory teacher labels & silent semantic bugs:** `sft-v3/train.jsonl` row 1 (minimalist office without logos) teaches hallucinated exclusions `["Jeans", "Sneakers", "Boots"]` while simultaneously returning `Sneakers` inside `searches`. On `test`, accepted `0.6B` outputs also include silent semantic errors (e.g., `test-cult-03` leather shirt + contradicting blazer cut, `test-cult-01` hats inside a `top` branch).
5. **P2 — Traceability caveats:** `open-expander-benchmark-v1.json` lacks explicit `family_id` tags so semantic isolation from `test` is not formally proven (only exact normalized query disjointness and `train`/`val` `family_overlap_count=0` are proven), and `iter 300` fusion lacked a cryptographic selection manifest. Furthermore, because `test` cases have now been inspected qualitatively, **Phase 2b requires a newly frozen held-out test split**.

---

## 4. Phase 2b Next Steps (Colab GPU CLI + Clean Supervision)

1. Add self-consistency and anti-contradiction validator checks (`contract.py`: forbid `excluded_categories` appearing in `searches`, tighten accessory/top role mapping, detect contradicting attributes).
2. Curate clean supervision targets specifically for bilingual negations, closed taxonomy conformance, and abstention without hallucinated exclusions.
3. Freeze a fresh unseen `test-v2` split so `test` remains uncontaminated.
4. Run a controlled `Qwen3-0.6B` vs `Qwen3-1.7B` LoRA scaling ablation under identical clean data and GGUF+GBNF serving conditions (optionally leveraging Colab top GPUs via CLI) before Phase 3 compact fashion embeddings.
