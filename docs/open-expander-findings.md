# Open Expander Study: Closing Findings (Phases 1–7b)

This report summarizes the local query-expansion research arc on the
`research/open-expander-v1` branch. The goal was to test whether a small,
locally served language model could replace the hosted GPT-6.1 Terra planner
used by `main`, while keeping catalogue retrieval on the same 12,109 H&M
menswear articles and local `Qwen3-VL-Embedding-2B` embeddings.

## 1. Contract and Experimental Setup

The expander uses a catalog-agnostic 3-way routing contract (`plan`, `lookup`,
`clarify`) defined in [`prompts/expander_v2_system.txt`](../prompts/expander_v2_system.txt)
(SHA-256 `683b5fe2043659e21a3f7d9153b73f29ac7dae8345787487590c827a1c57e994`).
Mutable cultural knowledge is kept outside model weights in
[`configs/expander/cultural-glossary-v1.json`](../configs/expander/cultural-glossary-v1.json)
(80 bilingual style cards) and a namespaced SQLite `StyleCache`, so LoRA
fine-tuning targets only contract compilation, bilingual constraint preservation,
and routing policy.

All local student checkpoints (`Qwen3-0.6B` and `Qwen3-1.7B`) were quantized
to `Q8_0` GGUF and served on Apple Silicon Metal with `llama-server b5448` and
strict JSON Schema decoding (`enable_thinking=False`). Earlier quantization
checks showed `Q4_K_M` degraded strict out-of-distribution compliance by 4.7 pp
on `0.6B v2`, so `Q8_0` was used throughout.

## 2. SFT Policy Compilation and Deterministic Guardrails (Phases 1–4e)

Constrained JSON decoding alone did not produce valid plans. On the 30-query
`dev` split of `open-expander-benchmark-v2.json` with the external glossary
enabled, zero-shot `Qwen3-0.6B` scored `0/30` strict pass (0.0%), and zero-shot
`Qwen3-1.7B` with thinking enabled scored `4/30` (13.3%, `lookup = 0/7`,
17.37 s median latency).

Distilling 3,424 training and 382 validation rows from `DeepSeek V4 Pro`
(`plan=2,089`, `lookup=783`, `clarify=552`; USD 3.41 total API cost) moved
policy compliance into usable territory. Fixing a length-and-price shortcut
present in SFT v2 (`P(clarify | <= 6 words)` dropped from 95.65% to 18.99%)
eliminated the `clarify` collapse on price-free ecommerce queries.

On the frozen held-out `test` split (`n=30`, Phase 2c, without guardrails):

| Model | Strict Pass | Wilson 95% CI | Macro-F1 | Cue-Hit (`/18`) | p50 (ms) |
| --- | ---: | --- | ---: | ---: | ---: |
| `Qwen3-0.6B v2 +dict` | `22/30` (73.3%) | `[55.6%, 85.8%]` | `1.000` | `0.953` | `677` |
| `Qwen3-0.6B v3 +dict` | `23/30` (76.7%) | `[59.1%, 88.2%]` | `0.974` | `0.928` | `712` |
| `Qwen3-1.7B v3 +dict` | `25/30` (83.3%) | `[66.4%, 92.7%]` | `1.000` | `0.964` | `1,290` |

Enabling the external glossary lifted cultural-slice cue-hit on `1.7B v3` from
`0.367` (`raw`) to `0.958` (`+dict`) with zero change on non-cultural queries
(`0.967` on both).

Adding deterministic serving guardrails #1–#7 (constraint provenance, bilingual
negation polarity, direct-contradiction routing, glossary-vs-exclusion
pre-filtering, category–description alignment, repetition/truncation recovery,
and runtime lookup canonicalization) produced consistent paired gains in the
Phase 4e uniform matrix (`n=64` per OOD suite, `n=30` on `dev`):

| Suite | `0.6B v3 ON` | `1.7B v3 OFF` | `1.7B v3 ON` | Wilson 95% CI (`1.7B ON`) | McNemar `1.7B OFF→ON` | p50 (`1.7B ON`) |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| `dev` (`n=30`) | `27/30` (90.0%) | `22/30` (73.3%) | `28/30` (93.3%) | `[78.7%, 98.2%]` | `+6/-0` (`p=0.0313`) | `1,403 ms` |
| `OOD v1` (`n=64`) | `42/64` (65.6%) | `42/64` (65.6%) | `54/64` (84.4%) | `[73.6%, 91.3%]` | `+12/-0` (`p=0.0005`) | `1,081 ms` |
| `OOD v2` (`n=64`) | `44/64` (68.8%) | `36/64` (56.2%) | `48/64` (75.0%) | `[63.2%, 84.0%]` | `+12/-0` (`p=0.0005`) | `1,029 ms` |
| `OOD v3` (`n=64`) | `41/64` (64.1%) | `40/64` (62.5%) | `50/64` (78.1%) | `[66.6%, 86.5%]` | `+10/-0` (`p=0.0020`) | `1,060 ms` |

Across all 222 Phase 4e queries, `1.7B v3 ON` produced `0` generation errors
and `0` empty H&M catalogue plans. On `OOD v3`, `1.7B v3 ON` outperformed
`0.6B v3 ON` (`+12/-3`, exact two-sided McNemar `p=0.0352`). Across the eight
model-suite pairs, pooled OFF→ON moved `+67/-0` (nominal `p=1.36e-20`, treated
strictly as descriptive because queries are reused across models and invariance
pairs are correlated).

Note on suite blindness: `OOD v1` had four literal queries referenced during
Phase 2c remediation, and `OOD v3` was strictly blind only on Round 1 prior to
Phase 4 post-audit fixes. Full details are documented in
[`docs/open-expander-phase2-v2-v3.md`](open-expander-phase2-v2-v3.md) and
[`docs/open-expander-phase4-postmortem.md`](open-expander-phase4-postmortem.md).

## 3. Retrieval-Craft Fine-Tuning and Parity (Phase 5)

To close the gap in catalogue-facing garment descriptions, Stage-2 SFT (`v4`)
and a weight-space merge (`WiSE-FT`, `alpha=0.12`) were evaluated against the
`gold-retrieval-parity-r1` suite (`8` cultural looks, `42` signature garment
cues) and the four contract suites:

| Model | Gold Cues (`/42`) | Fillers | Local E2E p50 (ms) | `dev` (`/30`) | `OOD v1` (`/64`) | `OOD v2` (`/64`) | `OOD v3` (`/64`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `GPT-6.1 Terra` (`main` ref) | `42/42` | `0` | `183` (saved plan) | — | — | — | — |
| `1.7B v3` (unified) | `28/42` | `5` | `3,743` | `28/30` | `54/64` | `48/64` | `50/64` |
| `1.7B v4` | `33/42` | `0` | `4,232` | `28/30` | `52/64` | `48/64` | `49/64` |
| `1.7B v4 WiSE-FT 1.2` | `34/42` | `1` | `5,072` | `28/30` | `53/64` | `47/64` | `49/64` |

Stage-2 retrieval-craft training improved signature cue coverage and removed
filler results without breaking `dev` or `OOD v1/v2/v3` contract stability
(`1,326–1,403 ms` median planner latency across OOD suites).

## 4. Web-Lookup and Evidence-Pipeline Ablations (Phases 6 / 6b)

All Phase 6 and 6b ablations ran with `--glossary off`, isolated `:memory:`
cache, and local `Qwen3-VL-Embedding-2B` + `AttributeRanker` over the 12,109
H&M items.

On initial search-engine probes across six cultural queries, DuckDuckGo HTML
returned bot/CAPTCHA gates (`0` results) and Wikipedia REST summaries carried
`0` garment cues. Tavily, Serper.dev (Google SERP), and Brave Search returned
usable pages; `serve_styleos.py` implements all three adapters, and Phase 6b
benchmarked Tavily vs Serper on `n=10` cultural queries (`1.7B v3`):

| Pipeline Arm (`glossary=OFF`) | Plans | Concrete Color | Zero-Vague | 1-Category | p50 (ms) | Visual Mean (`/5`) | Excl. `q07` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tavily_v3_arm2b_hybrid` (+ palette guard) | `9/10` | `76.2%` | `95.2%` | `100.0%` | `2,886` | `3.70` | `4.00` |
| `serper_v3_s2_fetched` (Google + fetch + distill) | `9/10` | `52.4%` | `92.9%` | `100.0%` | `2,795` | `3.55` | `3.83` |
| `serper_v3_s1_snippets` | `9/10` | `78.9%` | `94.7%` | `100.0%` | `2,586` | `3.20` | `3.44` |
| `serper_v3_s3_raw` (un-distilled snippets) | `8/10` | `39.4%` | `81.8%` | `97.0%` | `2,589` | `3.00` | `3.22` |

Key findings from Phases 6 / 6b:

- **Palette guard (`len(palette) >= 2`):** eliminated single-color bleed
  (`q06_cayetano` rose from `2.5` to `4.5/5` on `v3`; `q10_alex_turner` rose
  from `1.5` to `4.5/5` on `WiSE-FT 1.2`).
- **Multimodal image fusion rejected:** weighting retrieved street photos
  against studio flat-lay catalogue embeddings (`w_vis` in `{0.20, 0.35,
  0.25q}`) hurt ranking due to domain mismatch and low verified-image recall
  (`3/10` queries). Default remains `0.0`.
- **Evidence noise dominates:** editorial anecdotes leaked literal outliers
  (for example, `"pink parka"` appearing inside a top Google result for Liam
  Gallagher), and regional slang (`q07_punki_vasco`) clarified on `4/4`
  end-to-end arms even though a direct Pass-2 probe over Serper scored `4.5/5`.

## 5. Scale Probe: Local SFT vs Zero-Shot Larger Models vs Frontier (Phases 7 / 7b)

Phase 7 / 7b tested 24 queries across 6 slices (`classic_rock_icons`,
`ood_icons`, `spanish_slang_niche`, `global_tribes`, `compound_occasion`,
`negations_contradictions`), with 16 web-eligible cultural queries and
`--glossary off`. Strict color excludes vague palette terms (`neutral`,
`earth`, `monochrome`, `pastel`), and footwear miscategorizations are checked
against valid H&M shoe types.

`Qwen3-1.7B v3 (SFT)` ran on Apple Silicon Metal (`Q8_0`), `Qwen3-8B` and
`Qwen3-14B-AWQ` ran zero-shot on an NVIDIA L4 (23 GB VRAM), and `DeepSeek V4
Pro` ran via API (full 4-arm probe: 52.4 s wall time, estimated USD
0.019–0.098):

| Model / Tier | Arm (`n=16` cultural; `n=24` Pass-1) | Raw Valid | Serving Valid | Strict Color | Miscat | p50 (ms) | Visual (`/5`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3-1.7B v3 (SFT)` | `pass1_free` (`n=24`: 14 lkp / 7 clr / 3 pln) | `24/24` | `24/24` | — | — | `483` | — |
| `Qwen3-1.7B v3 (SFT)` | `0-web parametric` | `15/16` | `16/16` | `85.5%` | `0` | `2,170` | `3.1` |
| `Qwen3-1.7B v3 (SFT)` | `Serper S2` | `14/16` | `14/14` | `95.2%` | `0` | `2,702` | — |
| `Qwen3-1.7B v3 (SFT)` | `Serper S3 raw` | `13/16` | `14/14` | `91.7%` | `0` | `2,764` | `4.0` |
| `Qwen3-8B (zero-shot)` | `pass1_free` (`n=24`: 6 lkp / 18 inv) | `6/24` | `7/24` | — | — | `5,007` | — |
| `Qwen3-8B (zero-shot)` | `0-web parametric`\* | `5/16` | `10/16` | `60.7%` | `0` | `36,861` | `2.5` |
| `Qwen3-8B (zero-shot)` | `Serper S3 raw`\* | `8/16` | `12/14` | `71.2%` | `1` | `41,590` | `4.0` |
| `Qwen3-14B-AWQ (zero-shot)` | `pass1_free` (`n=24`: 24 lkp / 0 pln) | `24/24` | `24/24` | — | — | `3,512` | — |
| `Qwen3-14B-AWQ (zero-shot)` | `0-web parametric`\* | `1/16` | `1/16` | `92.9%` | `0` | `29,857` | `2.4` |
| `Qwen3-14B-AWQ (zero-shot)` | `Serper S3 raw`\* | `2/16` | `2/14` | `91.4%` | `4` | `33,137` | `3.5` |
| `DeepSeek V4 Pro` | `pass1_free` (`n=24`: 12 pln / 11 lkp / 1 clr) | `23/24` | `23/24` | — | — | `2,960` | — |
| `DeepSeek V4 Pro` | `0-web unlocked` (cultural `n=16`) | `12/16` | `16/16` | `96.3%` | `0` | `6,667` | `4.81` |
| `GPT-6.1 Terra` (`main`) | Gold parity ref (not in 24q probe) | — | — | — | — | `4,270` | `42/42` cues |

*\*Zero-shot `8B` and `14B-AWQ` color, miscat, and visual metrics reflect
diagnostic normalization of empty `{"min": null, "max": null}` budget objects
solely to inspect H&M thumbnails; raw and serving valid counts retain strict
validation. Across all 24 queries, DeepSeek V4 Pro `0-web unlocked` scored
`19/24` raw valid and `23/24` serving valid.*

## 6. Conclusion

1. **Fine-tuning compiles policy, not open-world knowledge.** At `1.7B`
   parameters, SFT plus deterministic guardrails outperformed zero-shot `8B` and
   `14B-AWQ` on contract validity, routing calibration, taxonomy accuracy, and
   latency (`2.2–2.8 s` vs `26–42 s` p50). Zero-shot `14B-AWQ` collapsed to
   `24/24` `lookup` on Pass-1 and drifted on nullable budget schemas.
2. **Cultural recall and web noise set the real ceiling.** Without external
   evidence, `1.7B v3` scored `3.1/5` visually versus `4.81/5` for `DeepSeek V4
   Pro` (`0-web unlocked`). Adding raw Google snippets narrowed part of that gap
   (`4.0/5` on `n=14`), but single-event articles and editorial outliers still
   contaminated plans.
3. **Why `main` stays on hosted Terra + local `Qwen3-VL-Embedding-2B`.** At
   roughly USD 0.00164 per original style plan and `4.27 s` median planner
   latency, keeping open-world expansion on hosted GPT-6.1 Terra while running
   embeddings, ranking, and product photos locally delivers the strongest
   quality, reliability, and cost trade-off for the public demo.
