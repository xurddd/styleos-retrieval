# StyleOS

I built StyleOS as a side project to explore a fairly practical question. Can a
search system turn an idea about how someone wants to dress into useful results
from a real clothing catalogue?

The demo searches 12,109 H&M menswear article/colourways. You can ask for a
specific item, such as “show me grey sweatshirts”, or describe a style or occasion,
such as “an everyday look inspired by Steve McQueen”. It returns up to ten
catalogue products, each with its photograph, name and colour.

The project covers data preparation, local multimodal embeddings, query
expansion, retrieval and evaluation.

## Running the demo locally

The demo uses Python 3.12 and uv. Running the test suite only requires the
Python dependencies. The web demo also needs the prepared H&M catalogue,
product images and embeddings. The catalogue contains 12,109 rows, each
with one image vector and one text vector, both 2,048-dimensional.

The tested live setup uses Apple Silicon, Metal and Qwen3-VL-Embedding-2B.
Style and occasion searches also need an OpenAI API key with access to
the hosted planner, GPT-6.1 Terra. A simulated mode exercises the interface
with real catalogue assets and simulated inference.

```bash
git clone https://github.com/xurddd/styleos-retrieval.git
cd styleos-retrieval
uv sync --locked
uv run --locked python scripts/run_quality_checks.py
```

The quality script runs Ruff, Pyright and the synthetic unit test suite without
catalogue files, model weights or API keys. Once the H&M catalogue, images and
embeddings are prepared locally, the web demo starts in either mode:

```bash
# Simulated inference with local catalogue assets
uv run --locked python scripts/serve_styleos.py --fake

# Live mode (local Qwen3-VL-Embedding-2B and hosted GPT-6.1 Terra)
OPENAI_API_KEY=... uv run --locked python scripts/serve_styleos.py
```

## How search works

The search box routes recognized garment requests directly to local retrieval.
Qwen encodes the request, and the ranker compares it with the catalogue's image
and text embeddings. Product types, explicit colours and selected description
checks narrow the eligible products.

For a style or occasion, the hosted planner produces four to six garment, shoe
or accessory searches with catalogue types and English product descriptions.
Each search runs through local retrieval. The application interleaves the lists,
removes repeated article IDs and applies the current attribute corrections before
returning up to ten products. If the planner cannot resolve a reference, it can
return a clarification message.

The planner receives the request and the available product-type vocabulary.
Product photos and embeddings stay local. The server records hosted responses,
token usage and estimated cost in a local ledger, and caches successful searches.
The current demo uses the planner's existing knowledge for references. Automatic
web lookup was explored in later experiments and is outside this release.

The results are individual product suggestions. Matching them into a complete
outfit, checking stock and evaluating personal taste would each require further
work. Preference profiles built from likes and dislikes exist in the research
code, while the public demo evaluates the query on its own.

## Evaluation

The current release has a small metadata audit and recorded timing measurements.
Eight direct searches check product type, colour and selected description fields.
Three additional style requests check completion, local retrieval latency and
planner usage. The measurements below were recorded on 30 November 2026 against
12,109 catalogue articles.

| Check | Recorded result |
| --- | --- |
| Metadata compliance in eight direct searches | 71 of 71 returned articles met the rules |
| Requests returning products | 11 of 11 |
| Median local direct-search latency, eight requests | 3.46 s |
| Median local style-search latency with a saved plan, three requests | 3.64 s |
| Median original planner-call latency, three calls | 4.27 s |
| Mean estimated API cost per original style plan, three calls | USD 0.00164 |

The metadata audit is useful for catching the wrong garment type or colour.
Its criteria overlap with the filters applied during retrieval, so the perfect
compliance score provides limited evidence about the quality of the ranking.
Selecting matching catalogue records in article-ID order, using the audit's
metadata rules, reproduces its precision and recall scores without embeddings.

I originally reported mean Recall@5 of 37.65% and Recall@10 of 57.45% for those
eight requests. The latter equals their average ceiling under a ten-result cap.
Those calculations are valid for the defined relevance sets, but I removed them
from the headline table because they mainly reflect how many matching products
each query has. A useful first page of clothing suggestions needs additional
judgments about the products and their order.

The latency measurements cover in-process search, excluding HTTP, image loading
and browser rendering. Style-search timing reuses a saved plan. The original
planner timing is recorded separately. API costs use the token rates recorded
for the experiment and exclude hardware, electricity and catalogue preparation.
Returning products also leaves their suitability for the requested style open
to review.

### Extending the evaluation

The next benchmark should cover ordinary garment, occasion and style requests,
with explicit expectations written before examining the results. I would report
how many of the first five products are clearly relevant, whether explicit
constraints are respected, and how many defining features of the request survive
into the final ten. Each product judgment should use its photo and source
metadata, with an explicit unknown label for properties the evidence cannot
establish.

For diagnosis, the same request needs a trace through expansion, eligible
products, candidate ranking and final selection. Candidate recall is useful when
there is a separately judged set of catalogue references, with coverage of that
reference set reported alongside it. Plan judgments should also be checked
against the original request, since good retrieval can faithfully execute a weak
plan.

A 30-query pilot, split into development and a reserved comparison set, would be
a manageable next step. It should include a simple baseline, blinded judgments,
human checks of any LLM judge, and fresh end-to-end timings with cache state
recorded. This is the proposed follow-up evaluation. Its results have yet to be
measured.

## Project history

### Choosing a catalogue

I started with Amazon Fashion and also considered GLAMI. Reviewing sample images
changed the direction. H&M offered more consistent product photography and a
selection that better suited the style queries I wanted to explore. I narrowed
the scope to menswear, including accessories, and kept each article/colourway as
a separate result because colour matters in retrieval. Missing images and the
exclusion of underwear reduced the usable catalogue to 12,109 articles.

### Making local inference practical

Qwen3-VL-Embedding-2B let me represent images and descriptions in the same vector
space while running locally. The first feasibility run exceeded the memory
budget on a 24 GB Mac. Reducing the visual input budget and processing one item
at a time made the catalogue job manageable. I settled on 256 visual tokens per
image after quality and resource comparisons, retaining the native
2,048-dimensional embeddings. The quality sample left statistical uncertainty
around that resolution choice, which I treated as an operating trade-off.

I also compared metadata representations. A compact document built from useful
source fields avoided much of the internal taxonomy noise in the full catalogue
record. The generated matrices carry manifests, row IDs and checksums so their
alignment can be checked before retrieval.

### Testing text, images and fusion

I compared text-only retrieval, image-only retrieval and combinations of the two
using blinded human relevance judgments. An image-heavy reciprocal-rank fusion
won on Development. On twelve held-out Test queries, text-only scored 0.8848
mean nDCG@10, image-only 0.8590 and the selected fusion 0.8478. That experiment
gave me no evidence of a general fusion improvement, and I left the Test result
as recorded.

The later application uses a separate typed-search pipeline with standardized
text/image scores and attribute checks. The earlier Test scores describe that
frozen retrieval comparison. The table above measures the shipped demo.

### Adding query expansion

Direct embeddings struggled with requests whose meaning needed translating into
clothing details. I tried local parsers and planners, then compared hosted
planners. The current demo uses Terra to produce a structured set of product
searches while keeping catalogue ranking local. Product descriptions are written
in English to match the retrieval setup. Persistent response records make it
possible to replay a plan and examine ranking changes independently.

### Learning to evaluate each layer

A plausible search plan can still miss a defining garment, and a good garment
query can still retrieve a poor match. I started separating expansion coverage,
product eligibility, ranking and final list selection in the audits. Controlled
replays held plans and query vectors fixed so I could identify where an expected
item disappeared. LLM-assisted judgments helped review plans against explicit
criteria, while product photos and human review exposed errors in both the
retrieval results and the evaluation proxies.

Several attempts were left out. A local multimodal reranker was too slow for the
interactive path under the measured setup. Deeper candidate lists recovered more
reference items without necessarily improving the visible ten. More elaborate
prompts also produced mixed results. The useful changes were often narrower,
such as checking descriptions to distinguish padded gilets from suit waistcoats
or testing an attribute correction against existing control queries.

### Testing local query-expansion models

I also ran a follow-up research study to test whether a
small local model could replace the hosted planner. I distilled a 3-way
routing contract (`plan`, `lookup` and `clarify`) with explicit hard
constraints from DeepSeek V4 Pro into local Qwen3-0.6B and Qwen3-1.7B
checkpoints (`Q8_0` GGUF), paired them with deterministic post-validation
guardrails and an editable external cultural glossary, and evaluated them
across bilingual out-of-distribution search suites.

The fine-tuned Qwen3-1.7B model compiled output schema, constraint preservation
and routing policy reliably, reaching 75.0% to 84.4% strict compliance across
the three out-of-distribution suites (48/64, 50/64 and 54/64) at roughly
1.03–1.08 s median latency. In follow-up ablations, I tested external
web-lookup pipelines (Tavily, Serper and Brave, plus multimodal image fusion)
and ran zero-shot scale probes comparing the fine-tuned 1.7B student against
Qwen3-8B, Qwen3-14B-AWQ and frontier planners.

The empirical takeaway was straightforward: supervised fine-tuning solves
contract compliance and routing on sub-2B hardware, but open-world cultural
recall and noisy web-search evidence remain the real quality bottleneck.
Because of that gap, `main` keeps the hosted GPT-6.1 Terra planner paired with
local Qwen3-VL-Embedding-2B retrieval, while the full local-expander code,
evaluations and closing report are archived on the `research/open-expander-v1`
branch (see [docs/open-expander-findings.md](docs/open-expander-findings.md)).

### Returning to a usable demo

Later experiments added web lookup for unfamiliar people and styles. They also
exposed a harder problem of source selection. A description of someone's beach
clothes could be accurate for that appearance and still give a poor answer to a
general request for their style. Further changes introduced regressions in
previously useful searches, so I restored the earlier demo and kept those
experiments as research history.

The release builds on that restored version. The final interface work widened
the search bar to accommodate longer occasion queries and added an inline
clarification reply flow so follow-up answers refine the query in place.
Broader style coverage, representative web evidence and combined query/profile
evaluation remain open questions.

---

StyleOS is an independent research project. The H&M name and wordmark identify
the source catalogue. The wordmark vector is credited to Afrank99 on
Wikimedia Commons.
