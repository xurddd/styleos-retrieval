"""Run the local StyleOS demo with Terra (gpt-6.1-terra, default) or Qwen3-1.7B v3 / v4 WiSE-FT planning and Qwen ranking."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import threading
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from collections import OrderedDict
from contextlib import ExitStack
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import zip_longest
from pathlib import Path
from subprocess import TimeoutExpired
from typing import Any

import numpy as np
from attribute_ranker import AttributeRanker, repair_padded_vests
from audit_expander_e2e import _call_chat_http, _llama_server_context
from catalog_recall_ranker import CatalogRecallRanker
from run_cultural_demo_r19 import (
    CONFIG,
    PROMPT,
    StylistLedger,
    demo,
    experiment,
    fake_transport,
    payload_for,
    provider_result,
)
from run_owner_query_gallery import gallery_products

from styleos.expander.cache import ExpanderOrchestrator, StyleCache
from styleos.expander.contract import (
    _EXCLUDED_ATTR_ALIASES,
    LookupRequest,
    _concept_aliases,
    _positive_material_contains,
    build_json_schema,
)
from styleos.expander.cultural_glossary import load_cultural_glossary
from styleos.expander.evidence_distiller import (
    DISTILLED_BRIEF_MARKER,
    SearchImageItem,
    SearchResultItem,
    build_google_menswear_query,
    build_menswear_search_query,
    distill_fashion_evidence,
    fetch_clean_editorial_text,
    filter_serper_results,
    format_raw_serp_snippets,
    is_spanish_lookup,
)
from styleos.expander.prompts import EXPANDER_V2_SYSTEM_PROMPT
from styleos.expander.synthetic_data import HM_MENSWEAR_CATEGORIES
from styleos.retrieval.constraints import (
    _LOGO_APPEARANCES,
    _LOGO_TEXT_PATTERN,
    _MATERIAL_TEXT_PATTERNS,
    build_tiered_eligibility_mask,
    detect_direct_query_contradictions,
    expand_color_family,
    extract_constraints,
)

STYLE_PROMPT = (
    PROMPT
    + """
Write every product search description in English catalogue language, regardless
of the request language. Write the interpretation and any clarification in the
language of the request. Preserve named cultural references and all constraints.
"""
)
LANDING = Path(__file__).with_name("templates") / "styleos.html"
DEFAULT_EXPANDER_MODEL = (
    demo.ROOT
    / "data/derived/expander-v2/runs/qwen3-1.7b-v3/gguf"
    / "styleos-expander-v2-qwen-qwen3-1-7b-q8_0.gguf"
)
DEFAULT_LLAMA_SERVER = demo.ROOT / "runtime/bonsai-query-parser/bin/llama-server"
LOCAL_PLANNER_LABEL = "Qwen3-1.7B v3 Q8_0 + Phase 4 Guardrails"
_SEARCH_TIMEOUT_SECONDS = 15.0
_EXCLUDED_DOMAINS: tuple[str, ...] = (
    "pinterest.com",
    "pinterest.es",
    "pinterest.co.uk",
    "pinterest.ca",
    "youtube.com",
    "youtu.be",
    "tiktok.com",
    "instagram.com",
    "facebook.com",
    "x.com",
    "twitter.com",
    "redbubble.com",
    "amazon.com",
    "amazon.es",
    "ebay.com",
    "etsy.com",
    "poshmark.com",
    "grailed.com",
    "depop.com",
    "vinted.es",
    "vinted.com",
    "civitai.com",
    "shopfront.app",
)
_EXCLUDED_DOMAIN_RE = re.compile(
    r"(?:^|\.)(?:"
    r"pinterest|tiktok|instagram|youtube|youtu\.be|facebook|twitter|x\.com|"
    r"redbubble|amazon|ebay|etsy|poshmark|grailed|depop|vinted|civitai|shopfront"
    r")(?:\.[a-z]{2,})*$",
    re.IGNORECASE,
)
_EDITORIAL_DOMAINS: frozenset[str] = frozenset(
    {
        "gq.com",
        "revistagq.com",
        "esquire.com",
        "vogue.com",
        "vogue.es",
        "therake.com",
        "highsnobiety.com",
        "permanentstyle.com",
        "gentlemansgazette.com",
        "iconicalternatives.com",
        "bamfstyle.com",
        "hespokestyle.com",
        "elpais.com",
        "lavanguardia.com",
        "eldebate.com",
        "neo2.com",
        "diariovasco.com",
        "wwd.com",
        "manofmany.com",
    }
)
_SOCIAL_UI_NOISE_RE = re.compile(
    r"(?:@[a-z0-9._-]+|\b(?:Facebook|Twitter|Flipboard|E-mail|Pinterest|Instagram)\b(?:\s+(?:Twitter|Flipboard|E-mail|Pinterest|Instagram)){0,4})",
    re.IGNORECASE,
)
_SPANISH_LOOKUP_RE = re.compile(
    r"[áéíóúñü]|\b(?:estilo|ropa|hombre|prendas?|vestir|moda|calle|urbano|"
    r"vasc[oa]|espa[ñn]ol[ae]?|madrile[ñn][oa]|madrid|barcelona|sevilla|del|de|la|el)\b",
    re.IGNORECASE,
)
_DECADE_ALIASES: dict[str, tuple[str, ...]] = {
    "60s": ("60s", "1960s"),
    "1960s": ("1960s", "60s"),
    "70s": ("70s", "1970s"),
    "1970s": ("1970s", "70s"),
    "80s": ("80s", "1980s"),
    "1980s": ("1980s", "80s"),
    "90s": ("90s", "1990s"),
    "1990s": ("1990s", "90s"),
}
_EN_QUERY_TEMPLATE = (
    "{cleaned} signature menswear outfit breakdown garments colors silhouette style guide"
)
_ES_QUERY_TEMPLATE = (
    "{cleaned} estilo personal prendas clave silueta colores guía de estilo hombre"
)
_MAX_EVIDENCE_CHARS = 1400
_VERIFIED_REF_IMAGES: OrderedDict[str, tuple[str, ...]] = OrderedDict()
_VERIFIED_REF_IMAGES_LOCK = threading.Lock()
_MAX_REF_IMAGES_CACHE = 128
_MAX_REF_IMAGE_BYTES = 5 * 1024 * 1024
_EXTRACTOR_VERSION = hashlib.sha256(
    json.dumps(
        {
            "v": 6,
            "evidence_mode_default": "distilled",
            "excluded_domains": _EXCLUDED_DOMAINS,
            "editorial_domains": sorted(_EDITORIAL_DOMAINS),
            "en_template": _EN_QUERY_TEMPLATE,
            "es_template": _ES_QUERY_TEMPLATE,
            "max_chars": _MAX_EVIDENCE_CHARS,
        },
        sort_keys=True,
    ).encode("utf-8")
).hexdigest()[:8]
_OUTERWEAR_VEST_QUALIFIER_RE = re.compile(
    r"\bgilets?\b"
    r"|\b(?:quilted|padded|puffer|down[- ]filled|insulated|fleece|outdoor|utility|liner)"
    r"(?:[\s-]+(?:or|and|[a-z]+)){0,4}\s+(?:waistcoats?|vests?|gilets?)\b"
    r"|\bdown\s+(?:vests?|gilets?)\b",
    re.IGNORECASE,
)
_SECONDARY_CLAUSE_STRIP_RE = re.compile(
    r"(?:,\s*|\s+)\b(?:paired|worn|styled|layered|matched|combined|"
    r"complementing|complemented|featuring|topped|with\s+a|with\s+an)\b.*$",
    re.IGNORECASE,
)
_PRIMARY_NOUN_TYPES: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = (
    (re.compile(r"\b(?:t-shirts?|tees?)\b", re.IGNORECASE), ("T-shirt",)),
    (re.compile(r"\bpolo(?:\s+shirts?)?\b", re.IGNORECASE), ("Polo shirt",)),
    (re.compile(r"\bshirts?\b", re.IGNORECASE), ("Shirt",)),
    (re.compile(r"\bblazers?\b|\bsuit\s+jackets?\b", re.IGNORECASE), ("Blazer",)),
    (re.compile(r"\bjackets?\b|\bparkas?\b|\bbombers?\b", re.IGNORECASE), ("Jacket",)),
    (re.compile(r"\bcoats?\b|\btrench(?:es)?\b", re.IGNORECASE), ("Coat",)),
    (re.compile(r"\bsweaters?\b|\bjumpers?\b|\bknitwear\b", re.IGNORECASE), ("Sweater",)),
    (re.compile(r"\bcardigans?\b", re.IGNORECASE), ("Cardigan",)),
    (re.compile(r"\bhoodies?\b", re.IGNORECASE), ("Hoodie",)),
    (re.compile(r"\b(?:trousers|pants|jeans|chinos)\b", re.IGNORECASE), ("Trousers",)),
    (re.compile(r"\bshorts?\b", re.IGNORECASE), ("Shorts",)),
    (re.compile(r"\bboots?\b", re.IGNORECASE), ("Boots",)),
    (re.compile(r"\b(?:sneakers?|trainers?)\b", re.IGNORECASE), ("Sneakers",)),
    (
        re.compile(r"\b(?:loafers?|derbies|derby|oxfords?|boat\s+shoes?|flat\s+shoes?|shoes?)\b", re.IGNORECASE),
        ("Flat shoe", "Flat shoes", "Other shoe"),
    ),
    (re.compile(r"\bsunglasses\b", re.IGNORECASE), ("Sunglasses",)),
    (re.compile(r"\bbelts?\b", re.IGNORECASE), ("Belt",)),
    (re.compile(r"\bscarf|scarves\b", re.IGNORECASE), ("Scarf",)),
    (re.compile(r"\bwatch(?:es)?\b", re.IGNORECASE), ("Watch",)),
    (re.compile(r"\bbracelets?\b", re.IGNORECASE), ("Bracelet",)),
    (re.compile(r"\bbackpacks?\b", re.IGNORECASE), ("Backpack",)),
    (re.compile(r"\bbeanies?\b", re.IGNORECASE), ("Beanie",)),
    (re.compile(r"\bcaps?\b", re.IGNORECASE), ("Cap", "Cap/peaked")),
)
_EXCLUDED_MENSWEAR_TYPES: frozenset[str] = frozenset(
    {
        "Bra",
        "Bikini top",
        "Swimwear top",
        "Night gown",
        "Underwear body",
        "Unknown",
    }
)
_TAVILY_TRAILING_WORDS_RE = re.compile(
    r"\b(?:evidence|outfits?|clothing|clothes|style|fashion|aesthetic|wear|wardrobe|looks?|signature|iconic)\b",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\s+\|\s+")
_GARMENT_DENSITY_RE = re.compile(
    r"\b(?:harrington|biker|perfecto|moto|leather|suede|denim|jeans|chino|chinos|"
    r"trench|parka|raincoat|shell|field jacket|bomber|sport coat|blazer|cardigan|"
    r"turtleneck|roll[- ]?neck|mockneck|sweater|jumper|polo|oxford|button[- ]?down|"
    r"camp[- ]?collar|resort|mesh|sheer|t[- ]?shirt|tee|graphic|tartan|plaid|cargo|"
    r"trousers|pants|shorts|desert boot|chelsea|combat boot|loafer|penny loafer|"
    r"boat shoe|deck shoe|sneaker|runner|sunglasses|tortoiseshell|aviator|scarf|"
    r"necklace|bracelet|studded|belt|cross[- ]?body|vest|gilet|quilted|fleece|"
    r"quarter[- ]?zip|half[- ]?zip|puffer|black|navy|beige|khaki|brown|olive|"
    r"cream|white|grey|charcoal|red)\b",
    re.IGNORECASE,
)
_FILLER_CLAUSE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r",?\s*\b(?:suitable|ideal|perfect|great|designed|appropriate)\s+for\s+[^.,;]+",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bin\s+a\s+(?:versatile\s+|classic\s+|clean\s+|soft\s+)?(?:neutral|light|dark|muted)\s+(?:tone|shade|color|colour)s?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r",?\s*\bwith\s+a\s+vintage\s+\d{4}s\s+aesthetic\b",
        re.IGNORECASE,
    ),
)
_ACCESSORY_RELAX_TYPES: frozenset[str] = frozenset(
    {
        "Sunglasses",
        "Bracelet",
        "Scarf",
        "Belt",
        "Cross-body bag",
        "Bag",
        "Watch",
        "Necklace",
    }
)
_FASHION_EVIDENCE_RE = re.compile(
    r"\b(?:jacket|jackets|coat|coats|blazer|blazers|shirt|shirts|tee|tees|t-shirt|"
    r"sweater|sweaters|cardigan|cardigans|hoodie|hoodies|trousers|pants|jeans|chinos|"
    r"shorts|boots|boot|shoes|shoe|loafers|loafer|sneakers|sneaker|hat|hats|cap|caps|"
    r"sunglasses|leather|suede|denim|linen|wool|silk|cotton|corduroy|tailor|tailored|"
    r"tailoring|suit|suits|outfit|outfits|wardrobe|wear|wore|wearing|clothing|garment|"
    r"garments|dress|vest|gilet|parka|style|aesthetic|fashion|chaqueta|camisa|traje|"
    r"pantalon|pantalones|vaqueros|botas|zapatos|mocasines|prenda|prendas|ropa|moda|"
    r"estetica)\b"
)
_GLOSSARY_CONTEXT_MARKERS = (
    "Style card [",
    "anchor garments include",
    "supporting garments include",
    "suggested fabrics (optional context",
)
_REQUEST_STATE = threading.local()
_LOCK_WAIT_SECONDS = 30.0
DEMO_CONFIG = replace(CONFIG, max_calls=100, max_total_usd=1.09)
SWEATSHIRTS = "sudadera sudaderas suadera suaderas sweatshirt sweatshirts"
ITEM_TYPES = {
    word: kinds
    for names, kinds in (
        (SWEATSHIRTS, ("Hoodie", "Sweater")),
        ("jersey jerseis sweater sweaters jumper jumpers", ("Sweater",)),
        ("hoodie hoodies", ("Hoodie",)),
        ("cardigan cardigans", ("Cardigan",)),
        ("abrigo abrigos coat coats", ("Coat",)),
        ("americana americanas blazer blazers", ("Blazer",)),
        ("camisa camisas shirt shirts", ("Shirt",)),
        ("camiseta camisetas tee tees t-shirt t-shirts", ("T-shirt",)),
        ("chaleco chalecos", ("Outdoor Waistcoat", "Tailored Waistcoat")),
        ("chaqueta chaquetas jacket jackets", ("Jacket",)),
        (
            "chino chinos jeans pantalon pantalones vaquero vaqueros trousers pants",
            ("Trousers",),
        ),
        ("gorra gorras", ("Cap", "Cap/peaked")),
        ("gorro gorros beanie beanies", ("Beanie", "Hat/beanie")),
        ("polo polos", ("Polo shirt",)),
        ("bota botas boot boots", ("Boots", "Bootie")),
        ("zapatilla zapatillas sneaker sneakers trainers", ("Sneakers",)),
    )
    for word in names.split()
}
ITEM_COLORS = {
    word: color
    for names, color in (
        ("gris grises grey gray", "Grey"),
        ("azul azules blue", "Blue"),
        ("beige beis", "Beige"),
        ("blanca blancas blanco blancos white", "White"),
        ("marron marrones brown", "Brown"),
        ("negra negras negro negros black", "Black"),
        ("roja rojas rojo rojos red", "Red"),
        ("rosa rosas pink", "Pink"),
        ("verde verdes green", "Green"),
    )
    for word in names.split()
}
ITEM_DETAILS = ITEM_COLORS.keys() | {
    "crema",
    "marino",
    "marina",
    "claro",
    "clara",
    "claros",
    "claras",
    "oscuro",
    "oscura",
    "oscuros",
    "oscuras",
    "de",
    "del",
    "algodon",
    "ante",
    "capucha",
    "cremallera",
    "cuero",
    "lana",
    "lino",
    "pana",
    "punto",
    "sin",
    "con",
    "lisa",
    "lisas",
    "liso",
    "lisos",
    "ancha",
    "anchas",
    "ancho",
    "anchos",
    "holgada",
    "holgadas",
    "holgado",
    "holgados",
    "corta",
    "cortas",
    "corto",
    "cortos",
    "larga",
    "largas",
    "largo",
    "largos",
    "recta",
    "rectas",
    "recto",
    "rectos",
}


def direct_item_words(query):
    normalized = unicodedata.normalize("NFKD", query.casefold())
    plain = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    phrase = plain.strip(" ¿?¡!.")
    phrase = re.sub(
        r"^(?:dame|busco|quiero|busca|muestrame|ensename|show me|find me|give me|i want|i need)\s+",
        "",
        phrase,
    )
    phrase = re.sub(r"^(?:un|una|unos|unas|el|la|los|las|a|an|some|the)\s+", "", phrase)
    words = phrase.split()
    if len(words) == 2 and words[0] in ITEM_COLORS and words[1] in ITEM_TYPES:
        return words[::-1]
    if words and words[0] in ITEM_TYPES and all(w in ITEM_DETAILS for w in words[1:]):
        return words
    return []


def rank_catalogue_item(matrices, catalogue, words, vector):
    rows = [catalogue[key] for key in matrices.canonical_ids]
    color = ITEM_COLORS.get(words[1]) if len(words) == 2 else None
    sweatshirt = words[0] in SWEATSHIRTS.split()
    return [
        hit.canonical_id
        for hit in demo.search_product_types(
            identifiers=matrices.canonical_ids,
            product_types=[row["product_type_name"] for row in rows],
            allowed_types=ITEM_TYPES[words[0]],
            eligibility=np.array(
                [
                    (not color or row["colour_group_name"].endswith(color))
                    and (
                        not sweatshirt
                        or "sweatshirt" in (row.get("detail_description") or "").lower()
                    )
                    for row in rows
                ],
                dtype=bool,
            ),
            query=vector,
            text=matrices.text,
            image=matrices.image,
            limit=demo.LIMIT,
        )
    ]


def style_request(query, vocabulary, automatic):
    prompt = STYLE_PROMPT
    if automatic:
        prompt += "\nFor the English website, write any interpretation or clarification in English."
    payload = payload_for(DEMO_CONFIG, query, prompt, vocabulary, web=False)
    key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return key, payload


def search_request(request):
    automatic = isinstance(request, dict) and "mode" not in request
    if automatic:
        request = request | {"mode": "ideas"}
    mode, query = demo.validate_request(request)
    if automatic:
        mode = "item" if direct_item_words(query) else "ideas"
    return mode, query, automatic


def extract_clarification_followup(
    request: object,
) -> tuple[str | None, str | None, int]:
    """Validate optional multi-turn clarification reply fields and turn counter."""

    if not isinstance(request, dict):
        return None, None, 0
    raw_turn = request.get("clarify_turn", 0)
    if isinstance(raw_turn, bool) or not isinstance(raw_turn, int):
        raise TypeError("Invalid clarify_turn.")
    if not 0 <= raw_turn <= 3:
        raise ValueError("clarify_turn must be between 0 and 3.")
    raw_answer = request.get("clarification_answer")
    if raw_answer is None:
        return None, None, raw_turn
    if not isinstance(raw_answer, str):
        raise TypeError("Invalid clarification answer.")
    answer = raw_answer.strip()
    if not 1 <= len(answer) <= 300:
        raise ValueError("Clarification answer must be between 1 and 300 characters.")
    effective_turn = 1 if raw_turn == 0 else raw_turn
    raw_prev = request.get("previous_question")
    if raw_prev is None:
        return answer, None, effective_turn
    if not isinstance(raw_prev, str) or len(raw_prev.strip()) > 400:
        raise ValueError("Invalid previous question.")
    return answer, raw_prev.strip() or None, effective_turn


class _WarmEncoder:
    """Keep the query encoder resident in process for low-latency local demos."""

    def __init__(self, *, fake: bool) -> None:
        self._fake = fake
        self._lock = threading.Lock()
        if fake:
            self._adapter = demo.DeterministicFakeEncoder()
        else:
            from styleos.embeddings.adapters import Qwen3VLEmbeddingAdapter

            demo.require_memory_headroom(6)
            self._adapter = Qwen3VLEmbeddingAdapter(
                demo.load_encoder_config(demo.ENCODER),
                batch_size=1,
                project_root=demo.ROOT,
                visual_token_budget=256,
            )

    def encode(self, texts: list[str]) -> np.ndarray:
        if not self._lock.acquire(timeout=_LOCK_WAIT_SECONDS):
            raise BlockingIOError("Encoder busy; please retry.")
        try:
            return np.asarray(
                demo.validate_embedding_batch(
                    self._adapter.encode_queries(texts), len(texts)
                ),
                dtype=np.float32,
            )
        finally:
            if not self._fake:
                try:
                    import torch

                    if torch.backends.mps.is_available():
                        torch.mps.empty_cache()
                except (ImportError, RuntimeError, AttributeError) as error:
                    print(
                        f"MPS cache cleanup skipped: {type(error).__name__}",
                        file=sys.stderr,
                        flush=True,
                    )
            self._lock.release()

    def encode_images(
        self, paths: list[Path], *, use_query_prompt: bool = False
    ) -> np.ndarray:
        if not paths:
            return np.zeros((0, 0), dtype=np.float32)
        if not self._lock.acquire(timeout=_LOCK_WAIT_SECONDS):
            raise BlockingIOError("Encoder busy; please retry.")
        try:
            if self._fake:
                raw = self._adapter.encode_queries([str(path.name) for path in paths])
            elif use_query_prompt:
                raw = self._adapter._encode(
                    tuple(str(path.resolve()) for path in paths),
                    self._adapter._config.prompts["query"],
                    modality="image",
                )
            else:
                raw = self._adapter.encode_product_images(paths)
            return np.asarray(
                demo.validate_embedding_batch(raw, len(paths)),
                dtype=np.float32,
            )
        finally:
            if not self._fake:
                try:
                    import torch

                    if torch.backends.mps.is_available():
                        torch.mps.empty_cache()
                except (ImportError, RuntimeError, AttributeError) as error:
                    print(
                        f"MPS cache cleanup skipped: {type(error).__name__}",
                        file=sys.stderr,
                        flush=True,
                    )
            self._lock.release()


def _record_verified_images(cache_key: str, urls: tuple[str, ...]) -> None:
    if not cache_key:
        return
    with _VERIFIED_REF_IMAGES_LOCK:
        if urls:
            _VERIFIED_REF_IMAGES[cache_key] = urls
            _VERIFIED_REF_IMAGES.move_to_end(cache_key)
            while len(_VERIFIED_REF_IMAGES) > _MAX_REF_IMAGES_CACHE:
                _VERIFIED_REF_IMAGES.popitem(last=False)
        else:
            _VERIFIED_REF_IMAGES.pop(cache_key, None)


def get_verified_reference_images(cache_key: str | None) -> tuple[str, ...]:
    if not cache_key:
        return ()
    with _VERIFIED_REF_IMAGES_LOCK:
        return _VERIFIED_REF_IMAGES.get(cache_key, ())


def _download_verified_reference_images(
    urls: list[str] | tuple[str, ...],
    tmp_dir: Path,
    max_images: int = 3,
) -> list[Path]:
    """Download verified HTTPS reference photos safely in memory/tmp for visual fusion."""

    from io import BytesIO

    from PIL import Image, UnidentifiedImageError

    saved: list[Path] = []
    for idx, url in enumerate(urls):
        if len(saved) >= max_images:
            break
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme != "https" or not parsed.netloc:
            continue
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (compatible; StyleOSResearch/1.0)"},
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                ctype = str(resp.headers.get("Content-Type") or "").lower()
                if ctype and "image/" not in ctype:
                    continue
                data = resp.read(_MAX_REF_IMAGE_BYTES + 1)
            if not data or len(data) > _MAX_REF_IMAGE_BYTES:
                continue
            with Image.open(BytesIO(data)) as img:
                rgb = img.convert("RGB")
                rgb.thumbnail((1024, 1024))
                out_path = tmp_dir / f"ref_{idx}.jpg"
                rgb.save(out_path, format="JPEG", quality=90)
            saved.append(out_path)
        except (
            urllib.error.HTTPError,
            urllib.error.URLError,
            TimeoutError,
            OSError,
            UnidentifiedImageError,
            ValueError,
        ):
            continue
    return saved


def _fold_ascii_lower(value: str) -> str:
    normalized_quotes = (
        value.replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u2032", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
    )
    decomposed = unicodedata.normalize("NFKD", normalized_quotes.casefold())
    return decomposed.encode("ascii", "ignore").decode("ascii")


def _resolve_search_provider(preferred: str = "auto") -> tuple[str, str | None]:
    """Read and immediately scrub search API keys so child processes never inherit them."""

    serper_key = os.environ.pop("SERPER_API_KEY", "").strip()
    tavily_key = os.environ.pop("TAVILY_API_KEY", "").strip()
    brave_key = os.environ.pop("BRAVE_SEARCH_API_KEY", "").strip()
    generic_key = os.environ.pop("STYLEOS_SEARCH_API_KEY", "").strip()
    available: dict[str, str] = {}
    if serper_key:
        available["serper"] = serper_key
    if tavily_key:
        available["tavily"] = tavily_key
    if brave_key:
        available["brave"] = brave_key
    if generic_key:
        if generic_key.startswith("tvly-"):
            available.setdefault("tavily", generic_key)
        else:
            available.setdefault("brave", generic_key)
    if preferred != "auto":
        key = available.get(preferred)
        return (preferred, key) if key else ("disabled", None)
    for name in ("serper", "tavily", "brave"):
        if name in available:
            return name, available[name]
    return "disabled", None


def _is_relevant_fashion_evidence(request: LookupRequest, text: str) -> bool:
    """Require both target entity identity match and clothing/fashion cue words."""

    folded = _fold_ascii_lower(text)
    if not folded or not _FASHION_EVIDENCE_RE.search(folded):
        return False
    raw_tokens = [
        tok for tok in _fold_ascii_lower(request.cache_key).split("_") if tok
    ]
    if not raw_tokens:
        return False
    distinctive = [tok for tok in raw_tokens if len(tok) >= 3] or raw_tokens
    matched = {
        tok
        for tok in distinctive
        if any(
            re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", folded)
            for alias in _DECADE_ALIASES.get(tok, (tok,))
        )
    }
    if len(distinctive) <= 2:
        return len(matched) == len(distinctive)
    return len(matched) >= 2


def _clean_evidence_text(value: object) -> str:
    if not isinstance(value, str):
        return ""
    cleaned = _SOCIAL_UI_NOISE_RE.sub(" ", value)
    return " ".join(cleaned.split())


def _format_evidence_packet(
    request: LookupRequest,
    answer: str,
    snippets: list[tuple[str, str]],
) -> str | None:
    parts: list[str] = []
    cleaned_answer = _clean_evidence_text(answer)
    if cleaned_answer:
        parts.append(cleaned_answer)
    for title, content in snippets:
        clean_title = _clean_evidence_text(title)
        clean_content = _clean_evidence_text(content)
        if not clean_content:
            continue
        entry = f"{clean_title}: {clean_content}" if clean_title else clean_content
        parts.append(entry)
    if not parts:
        return None
    joined = " | ".join(parts)
    if len(joined) > _MAX_EVIDENCE_CHARS:
        packet = joined[:_MAX_EVIDENCE_CHARS].rsplit(" ", 1)[0].rstrip(" |,.;:-")
        if not packet:
            packet = joined[:_MAX_EVIDENCE_CHARS]
    else:
        packet = joined
    if not _is_relevant_fashion_evidence(request, packet):
        return None
    return packet


def _is_excluded_domain(url_or_domain: str) -> bool:
    if not url_or_domain:
        return False
    parsed = urllib.parse.urlparse(url_or_domain)
    host = (parsed.netloc or parsed.path).lower().removeprefix("www.").strip("/")
    return bool(host and _EXCLUDED_DOMAIN_RE.search(host))


def _is_editorial_domain(url_or_domain: str) -> bool:
    if not url_or_domain:
        return False
    parsed = urllib.parse.urlparse(url_or_domain)
    host = (parsed.netloc or parsed.path).lower().removeprefix("www.").strip("/")
    return any(host == dom or host.endswith("." + dom) for dom in _EDITORIAL_DOMAINS)


def _build_tavily_query(request: LookupRequest) -> str:
    """Build a native-language editorial menswear query focused on garments and silhouettes."""

    cleaned = _TAVILY_TRAILING_WORDS_RE.sub(" ", request.lookup_query)
    cleaned = " ".join(cleaned.split()).strip(" ,.-")
    if len(cleaned) < 2:
        cleaned = request.cache_key.replace("_", " ")
    if _SPANISH_LOOKUP_RE.search(request.lookup_query) or _SPANISH_LOOKUP_RE.search(
        request.cache_key.replace("_", " ")
    ):
        return _ES_QUERY_TEMPLATE.format(cleaned=cleaned)
    return _EN_QUERY_TEMPLATE.format(cleaned=cleaned)


def _extract_fashion_evidence(
    request: LookupRequest,
    answer: str,
    snippets: list[tuple[str, str]] | list[tuple[str, str, str]],
) -> str | None:
    """Select dense, deduplicated fashion sentences across Tavily answer and snippets."""

    raw_tokens = [
        tok for tok in _fold_ascii_lower(request.cache_key).split("_") if tok
    ]
    entity_tokens = [tok for tok in raw_tokens if len(tok) >= 3] or raw_tokens
    parts: list[str] = []
    seen_norms: set[str] = set()

    def _add_if_new(text: str) -> None:
        clean = _clean_evidence_text(text)
        if not clean:
            return
        norm = re.sub(r"[^a-z0-9]+", " ", _fold_ascii_lower(clean)).strip()
        if len(norm) < 12 or norm in seen_norms:
            return
        # Skip near-duplicates sharing >80% token overlap with an already chosen line.
        toks = set(norm.split())
        if any(
            len(toks & prev) / max(1, min(len(toks), len(prev))) > 0.8
            for prev in (set(s.split()) for s in seen_norms)
            if prev
        ):
            return
        seen_norms.add(norm)
        parts.append(clean)

    cleaned_answer = _clean_evidence_text(answer)
    if cleaned_answer:
        _add_if_new(cleaned_answer)

    scored: list[tuple[float, str]] = []
    for entry in snippets:
        if len(entry) == 3:
            title, content, url = entry
        else:
            title, content = entry
            url = ""
        if url and _is_excluded_domain(url):
            continue
        clean_title = _clean_evidence_text(title)
        clean_content = _clean_evidence_text(content)
        if not clean_content:
            continue
        title_hit = any(tok in _fold_ascii_lower(clean_title) for tok in entity_tokens)
        editorial_boost = 2.5 if (url and _is_editorial_domain(url)) else 0.0
        for sent in _SENTENCE_SPLIT_RE.split(clean_content):
            sent_clean = sent.strip(" |,.;:-")
            if len(sent_clean) < 25:
                continue
            cues = len({m.group(0).casefold() for m in _GARMENT_DENSITY_RE.finditer(sent_clean)})
            if cues == 0:
                continue
            sent_low = _fold_ascii_lower(sent_clean)
            ent_hits = sum(1 for tok in entity_tokens if tok in sent_low)
            score = cues * 2.0 + ent_hits * 1.5 + (1.0 if title_hit else 0.0) + editorial_boost
            scored.append((score, sent_clean))

    scored.sort(key=lambda item: item[0], reverse=True)
    for _score, sent in scored[:12]:
        candidate = " | ".join([*parts, sent])
        if len(candidate) > _MAX_EVIDENCE_CHARS and parts:
            continue
        _add_if_new(sent)
        if len(" | ".join(parts)) >= _MAX_EVIDENCE_CHARS:
            break

    if not parts:
        return None
    joined = " | ".join(parts)
    if len(joined) > _MAX_EVIDENCE_CHARS:
        packet = joined[:_MAX_EVIDENCE_CHARS].rsplit(" ", 1)[0].rstrip(" |,.;:-")
        if not packet:
            packet = joined[:_MAX_EVIDENCE_CHARS]
    else:
        packet = joined
    if not _is_relevant_fashion_evidence(request, packet):
        return None
    return packet


def _allowed_menswear_vocabulary(catalogue: dict[str, dict[str, Any]]) -> list[str]:
    """Exclude stray non-menswear or unknown H&M product types from planner schema."""

    raw = {
        str(item["product_type_name"])
        for item in catalogue.values()
        if item.get("product_type_name")
    }
    allowed = set(HM_MENSWEAR_CATEGORIES) - _EXCLUDED_MENSWEAR_TYPES
    filtered = sorted(raw & allowed)
    return filtered if filtered else sorted(raw - _EXCLUDED_MENSWEAR_TYPES)


def _tavily_web_lookup_detailed(
    request: LookupRequest,
    api_key: str,
    *,
    evidence_mode: str = "distilled",
) -> tuple[str | None, tuple[str, ...]]:
    """Run Tavily search returning either distilled multimodal brief or legacy prose."""

    if evidence_mode == "distilled":
        payload_body: dict[str, Any] = {
            "query": build_menswear_search_query(request),
            "search_depth": "advanced",
            "chunks_per_source": 3,
            "include_answer": "advanced",
            "include_images": True,
            "include_image_descriptions": True,
            "max_results": 8,
            "exclude_domains": list(_EXCLUDED_DOMAINS),
        }
    else:
        payload_body = {
            "query": _build_tavily_query(request),
            "search_depth": "advanced",
            "include_answer": "advanced",
            "max_results": 6,
            "exclude_domains": list(_EXCLUDED_DOMAINS),
        }
    body = json.dumps(payload_body).encode("utf-8")
    req = urllib.request.Request(
        "https://api.tavily.com/search",
        data=body,
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    payload: Any = None
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req, timeout=_SEARCH_TIMEOUT_SECONDS) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as error:
            print(f"Tavily lookup HTTP {error.code}", file=sys.stderr, flush=True)
            if (error.code == 429 or error.code >= 500) and attempt == 0:
                time.sleep(1.0)
                continue
            return None, ()
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            print(
                f"Tavily lookup error: {type(error).__name__}",
                file=sys.stderr,
                flush=True,
            )
            if attempt == 0:
                time.sleep(1.0)
                continue
            return None, ()
        except (json.JSONDecodeError, ValueError) as error:
            print(
                f"Tavily lookup error: {type(error).__name__}",
                file=sys.stderr,
                flush=True,
            )
            return None, ()
    if not isinstance(payload, dict):
        return None, ()
    results = payload.get("results")
    if evidence_mode == "distilled":
        items: list[SearchResultItem] = []
        if isinstance(results, list):
            for entry in results[:8]:
                if not isinstance(entry, dict):
                    continue
                url = str(entry.get("url") or "")
                raw_score = entry.get("score")
                score = float(raw_score) if isinstance(raw_score, (int, float)) else 0.0
                items.append(
                    SearchResultItem(
                        title=str(entry.get("title") or ""),
                        url=url,
                        content=str(entry.get("content") or ""),
                        score=score,
                    )
                )
        raw_images = payload.get("images")
        image_items: list[SearchImageItem] = []
        if isinstance(raw_images, list):
            for img in raw_images[:8]:
                if isinstance(img, dict):
                    image_items.append(
                        SearchImageItem(
                            url=str(img.get("url") or ""),
                            description=str(img.get("description") or ""),
                        )
                    )
                elif isinstance(img, str):
                    image_items.append(SearchImageItem(url=img))
        distilled = distill_fashion_evidence(
            request,
            items,
            image_items,
            synthesized_answer=str(payload.get("answer") or ""),
            mode="hybrid",
        )
        if distilled is None:
            return None, ()
        return distilled.packet, distilled.verified_image_urls

    snippets: list[tuple[str, str, str]] = []
    if isinstance(results, list):
        for item in results[:6]:
            if isinstance(item, dict):
                url = str(item.get("url") or "")
                if url and _is_excluded_domain(url):
                    continue
                snippets.append(
                    (
                        str(item.get("title") or ""),
                        str(item.get("content") or ""),
                        url,
                    )
                )
    answer = str(payload.get("answer") or "")
    return _extract_fashion_evidence(request, answer, snippets), ()


def _tavily_web_lookup(
    request: LookupRequest,
    api_key: str,
    *,
    evidence_mode: str = "distilled",
) -> str | None:
    """Run a Tavily advanced search and side-cache verified image URLs when distilled."""

    packet, verified_urls = _tavily_web_lookup_detailed(
        request, api_key, evidence_mode=evidence_mode
    )
    if evidence_mode == "distilled":
        _record_verified_images(request.cache_key, verified_urls)
    return packet


def _brave_web_lookup(request: LookupRequest, api_key: str) -> str | None:
    """Run a Brave Search query and return gated clothing evidence, else None."""

    params = urllib.parse.urlencode({"q": request.lookup_query, "count": 5})
    req = urllib.request.Request(
        f"https://api.search.brave.com/res/v1/web/search?{params}",
        headers={
            "Accept": "application/json",
            "X-Subscription-Token": api_key,
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=_SEARCH_TIMEOUT_SECONDS) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        print(f"Brave lookup HTTP {error.code}", file=sys.stderr, flush=True)
        return None
    except (
        urllib.error.URLError,
        TimeoutError,
        json.JSONDecodeError,
        ValueError,
        OSError,
    ) as error:
        print(f"Brave lookup error: {type(error).__name__}", file=sys.stderr, flush=True)
        return None
    web_section = payload.get("web") if isinstance(payload, dict) else None
    results = web_section.get("results") if isinstance(web_section, dict) else None
    snippets: list[tuple[str, str]] = []
    if isinstance(results, list):
        for item in results[:5]:
            if not isinstance(item, dict):
                continue
            parts = [str(item.get("description") or "")]
            extras = item.get("extra_snippets")
            if isinstance(extras, list):
                parts.extend(str(extra) for extra in extras[:2] if isinstance(extra, str))
            snippets.append((str(item.get("title") or ""), " ".join(parts)))
    return _format_evidence_packet(request, "", snippets)


def _extract_serper_answer_box(payload: dict[str, Any]) -> str:
    box = payload.get("answerBox")
    if not isinstance(box, dict):
        return ""
    for key in ("answer", "snippet"):
        val = box.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    highlighted = box.get("snippetHighlighted")
    if isinstance(highlighted, list):
        joined = " ".join(str(x).strip() for x in highlighted if isinstance(x, str) and x.strip())
        if joined:
            return joined
    return ""


def _serper_web_lookup(
    request: LookupRequest,
    api_key: str,
    *,
    serper_mode: str = "s2_fetched_distilled",
) -> str | None:
    """Run a Google SERP lookup via Serper.dev with clean domain/locale filtering."""

    is_es = is_spanish_lookup(request)
    body = json.dumps(
        {
            "q": build_google_menswear_query(request),
            "num": 10,
            "gl": "es" if is_es else "us",
            "hl": "es" if is_es else "en",
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        "https://google.serper.dev/search",
        data=body,
        headers={
            "Content-Type": "application/json",
            "X-API-KEY": api_key,
        },
        method="POST",
    )
    payload: Any = None
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req, timeout=_SEARCH_TIMEOUT_SECONDS) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as error:
            print(f"Serper lookup HTTP {error.code}", file=sys.stderr, flush=True)
            if (error.code == 429 or error.code >= 500) and attempt == 0:
                time.sleep(1.0)
                continue
            return None
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            print(
                f"Serper lookup error: {type(error).__name__}",
                file=sys.stderr,
                flush=True,
            )
            if attempt == 0:
                time.sleep(1.0)
                continue
            return None
        except (json.JSONDecodeError, ValueError) as error:
            print(
                f"Serper lookup error: {type(error).__name__}",
                file=sys.stderr,
                flush=True,
            )
            return None
    if not isinstance(payload, dict):
        return None
    organic = payload.get("organic")
    items: list[SearchResultItem] = []
    if isinstance(organic, list):
        for entry in organic[:10]:
            if not isinstance(entry, dict):
                continue
            link = str(entry.get("link") or "")
            pos = entry.get("position")
            score = max(0.3, 1.0 - (int(pos) - 1) * 0.06) if isinstance(pos, int) else 0.7
            # Preserve snippet text on Google redirect URLs while skipping HTTP fetches on them.
            items.append(
                SearchResultItem(
                    title=str(entry.get("title") or ""),
                    url="" if "google.com/goto" in link else link,
                    content=str(entry.get("snippet") or ""),
                    score=score,
                )
            )
    answer_box = _extract_serper_answer_box(payload)
    if serper_mode == "s3_raw_snippets":
        return format_raw_serp_snippets(request, items, answer_box)
    if serper_mode == "s2_fetched_distilled":
        enriched: list[SearchResultItem] = list(items)
        fetchable = [item for item in filter_serper_results(items, max_items=6) if item.url.startswith("https://")]
        fetched_count = 0
        for item in fetchable:
            if fetched_count >= 3:
                break
            page_text = fetch_clean_editorial_text(
                item.url, timeout=6.0, max_bytes=1_200_000, max_chars=5000
            )
            if page_text:
                enriched.append(
                    SearchResultItem(
                        title=item.title,
                        url=item.url,
                        content=f"{item.content}\n{page_text}",
                        score=item.score,
                    )
                )
                fetched_count += 1
        items = enriched
    distilled = distill_fashion_evidence(
        request,
        items,
        synthesized_answer=answer_box,
        mode="hybrid",
    )
    return distilled.packet if distilled is not None else None


def _build_web_lookup_fn(
    provider: str,
    api_key: str | None,
    *,
    evidence_mode: str = "distilled",
    serper_mode: str = "s2_fetched_distilled",
):
    if provider == "serper" and api_key:
        return lambda req: _serper_web_lookup(req, api_key, serper_mode=serper_mode)
    if provider == "tavily" and api_key:
        return lambda req: _tavily_web_lookup(req, api_key, evidence_mode=evidence_mode)
    if provider == "brave" and api_key:
        return lambda req: _brave_web_lookup(req, api_key)
    return None


def _build_routing_schemas(
    schema_all: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    schema_no_lookup = copy.deepcopy(schema_all)
    schema_no_lookup["properties"]["kind"]["enum"] = ["plan", "clarify"]
    schema_no_lookup["properties"]["lookup"] = {"type": "null"}

    schema_plan_only = copy.deepcopy(schema_all)
    schema_plan_only["properties"]["kind"]["enum"] = ["plan"]
    schema_plan_only["properties"]["lookup"] = {"type": "null"}
    schema_plan_only["properties"]["question"] = {"type": "null"}
    return schema_no_lookup, schema_plan_only


def _build_clarify_only_schema(schema_all: dict[str, Any]) -> dict[str, Any]:
    schema_clarify_only = copy.deepcopy(schema_all)
    schema_clarify_only["properties"]["kind"]["enum"] = ["clarify"]
    schema_clarify_only["properties"]["plan"] = {"type": "null"}
    schema_clarify_only["properties"]["lookup"] = {"type": "null"}
    return schema_clarify_only


def _extract_prompt_field(user_message: str, label: str) -> str:
    prefix = f"{label}:"
    lines = user_message.splitlines()
    for index, line in enumerate(lines):
        if line.startswith(prefix):
            value = line[len(prefix) :].strip()
            if value:
                return value
            collected: list[str] = []
            for next_line in lines[index + 1 :]:
                if next_line.startswith(("Query:", "Allowed categories:", "Retrieved context:", "User taste profile:")):
                    break
                collected.append(next_line.strip())
            return " ".join(part for part in collected if part)
    return ""


def _select_llama_schema(
    user_message: str,
    schema_all: dict[str, Any],
    schema_no_lookup: dict[str, Any],
    schema_plan_only: dict[str, Any],
    schema_clarify_only: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Constrain allowed decision kinds structurally based on grounding context."""

    retrieved_context = _extract_prompt_field(user_message, "Retrieved context")
    if retrieved_context.strip().upper() == "NO_RESULTS":
        return (
            schema_clarify_only
            if schema_clarify_only is not None
            else _build_clarify_only_schema(schema_all)
        )
    raw_query = _extract_prompt_field(user_message, "Query")
    has_direct_contradiction = bool(detect_direct_query_contradictions(raw_query))
    if (
        getattr(_REQUEST_STATE, "force_plan_if_no_contradiction", False)
        and not has_direct_contradiction
    ):
        return schema_plan_only
    if not retrieved_context or retrieved_context.casefold() == "none":
        return schema_all
    is_glossary_grounded = any(
        marker in retrieved_context for marker in _GLOSSARY_CONTEXT_MARKERS
    )
    is_distilled_grounded = retrieved_context.strip().startswith(DISTILLED_BRIEF_MARKER)
    if (is_glossary_grounded or is_distilled_grounded) and not has_direct_contradiction:
        return schema_plan_only
    return schema_no_lookup


def _make_llama_infer(
    *,
    api_base: str,
    schema: dict[str, Any],
    temperature: float,
    seed: int | None,
    lock: threading.Lock | None = None,
):
    schema_no_lookup, schema_plan_only = _build_routing_schemas(schema)
    schema_clarify_only = _build_clarify_only_schema(schema)

    def infer(user_message: str) -> str:
        active_schema = _select_llama_schema(
            user_message,
            schema,
            schema_no_lookup,
            schema_plan_only,
            schema_clarify_only,
        )
        if lock is not None and not lock.acquire(timeout=_LOCK_WAIT_SECONDS):
            raise BlockingIOError("Planner busy; please retry.")
        try:
            raw, _meta = _call_chat_http(
                api_base=api_base,
                model="local-gguf",
                system_prompt=EXPANDER_V2_SYSTEM_PROMPT,
                user_message=user_message,
                schema=active_schema,
                response_format="json_schema",
                thinking="auto",
                temperature=temperature,
                max_tokens=1024,
                timeout_seconds=45.0,
                api_key=None,
                seed=seed,
            )
            return raw
        finally:
            if lock is not None:
                lock.release()

    return infer


def _make_fake_local_infer(vocabulary: list[str]):
    preferred = [cat for cat in ("Shirt", "Trousers") if cat in vocabulary]
    first_cat = preferred[0] if preferred else vocabulary[0]
    second_cat = (
        preferred[1]
        if len(preferred) > 1
        else vocabulary[1]
        if len(vocabulary) > 1
        else vocabulary[0]
    )

    def infer(_user_message: str) -> str:
        return json.dumps(
            {
                "kind": "plan",
                "plan": {
                    "interpretation": (
                        "Deterministic fake local expander plan for smoke testing."
                    ),
                    "hard_constraints": {
                        "budget": None,
                        "required_categories": [],
                        "excluded_categories": [],
                        "color_families": [],
                        "required_materials": [],
                        "excluded_attributes": [],
                    },
                    "searches": [
                        {
                            "role": "top",
                            "distinctive": True,
                            "categories": [first_cat],
                            "description": (
                                f"Classic navy cotton {first_cat.lower()} with clean finish"
                            ),
                            "materials": [],
                            "color_families": [],
                        },
                        {
                            "role": "bottom",
                            "distinctive": False,
                            "categories": [second_cat],
                            "description": (
                                f"Relaxed beige cotton {second_cat.lower()} for daily wear"
                            ),
                            "materials": [],
                            "color_families": [],
                        },
                    ],
                },
                "lookup": None,
                "question": None,
            }
        )

    return infer


def _safe_invalid_message(query: str) -> str:
    lowered = f" {query.casefold()} "
    spanish_markers = (
        " sin ",
        " con ",
        " para ",
        " estilo ",
        " quiero ",
        " busco ",
        " dame ",
        " camisa",
        " pantalon",
        " pantalón",
        " boda",
        " ropa",
        " look ",
        " outfit ",
        "ñ",
        "¿",
    )
    if any(marker in lowered for marker in spanish_markers):
        return (
            "No pude generar un plan válido con todas tus restricciones. "
            "Prueba a reformular la búsqueda con otros detalles."
        )
    return (
        "I couldn't generate a valid plan matching all your constraints. "
        "Try rephrasing your search with different details."
    )


_COLOR_SYNONYMS: dict[str, tuple[str, ...]] = {
    "stone": ("Beige", "Light Beige", "Greyish Beige", "Off White"),
    "oatmeal": ("Beige", "Light Beige", "Greyish Beige", "Off White"),
    "sand": ("Beige", "Light Beige", "Greyish Beige", "Off White"),
    "cream": ("Off White", "White", "Light Beige"),
    "ecru": ("Off White", "White", "Light Beige"),
    "ivory": ("Off White", "White", "Light Beige"),
    "camel": ("Beige", "Dark Beige", "Yellowish Brown"),
    "tan": ("Beige", "Dark Beige", "Yellowish Brown"),
    "caramel": ("Beige", "Dark Beige", "Yellowish Brown"),
    "tobacco": ("Beige", "Dark Beige", "Yellowish Brown"),
    "olive": ("Greenish Khaki", "Dark Green", "Green"),
    "khaki": ("Greenish Khaki", "Dark Green", "Green"),
    "moss": ("Greenish Khaki", "Dark Green", "Green"),
    "sage": ("Greenish Khaki", "Dark Green", "Green"),
    "oxblood": ("Dark Red", "Red"),
    "burgundy": ("Dark Red", "Red"),
    "wine": ("Dark Red", "Red"),
    "bordeaux": ("Dark Red", "Red"),
    "charcoal": ("Dark Grey", "Grey"),
    "slate": ("Dark Grey", "Grey"),
    "sky blue": ("Light Blue", "Blue"),
    "pale blue": ("Light Blue", "Blue"),
    "espresso": ("Yellowish Brown", "Dark Beige"),
    "chocolate": ("Yellowish Brown", "Dark Beige"),
    "washed black": ("Black", "Dark Grey"),
}
_GENERIC_COLOR_TOKENS: frozenset[str] = frozenset(
    {"neutral", "earth tones", "earth", "muted", "dark", "light", "pastel", "monochrome"}
)
_LOGO_EXCL_TOKENS: frozenset[str] = frozenset(
    {
        "logo",
        "logos",
        "logotipo",
        "logotipos",
        "print",
        "prints",
        "printed",
        "graphic",
        "graphics",
        "branding",
        "slogan",
        "motif",
        "unbranded",
        "logo-free",
        "no-logo",
    }
)


class _CatalogIndex:
    """Precomputed catalog arrays and lazy memoized boolean masks for fast pre-filtering."""

    def __init__(self, matrices: Any, catalogue: dict[str, dict[str, Any]]) -> None:
        self.canonical_ids: tuple[str, ...] = tuple(matrices.canonical_ids)
        self.types_list: list[str] = []
        colors: list[str] = []
        master_colors: list[str] = []
        appearances: list[str] = []
        product_codes: list[str] = []
        text_blobs: list[str] = []
        material_blobs: list[str] = []
        logo_violations: list[bool] = []
        for cid in self.canonical_ids:
            row = catalogue[cid]
            ptype = str(row.get("product_type_name") or "")
            color = str(row.get("colour_group_name") or "")
            master_color = str(row.get("perceived_colour_master_name") or "")
            appearance = str(row.get("graphical_appearance_name") or "")
            article_id = str(row.get("article_id") or "")
            pcode = str(row.get("product_code") or article_id[:7] or cid)
            name = str(row.get("product_name") or "")
            detail = str(row.get("detail_description") or "")
            text_blob = f"{name} {ptype} {detail}".casefold()
            mat_blob = f"{name} {appearance} {detail}"
            self.types_list.append(ptype)
            colors.append(color)
            master_colors.append(master_color)
            appearances.append(appearance)
            product_codes.append(pcode)
            text_blobs.append(text_blob)
            material_blobs.append(mat_blob)
            logo_violations.append(
                appearance in _LOGO_APPEARANCES
                or _LOGO_TEXT_PATTERN.search(text_blob) is not None
            )
        self.types_arr = np.asarray(self.types_list, dtype=object)
        self.colors_arr = np.asarray(colors, dtype=object)
        self.master_colors_arr = np.asarray(master_colors, dtype=object)
        self.appearances_arr = np.asarray(appearances, dtype=object)
        self.product_codes: dict[str, str] = dict(
            zip(self.canonical_ids, product_codes, strict=True)
        )
        self.text_blobs_lower: tuple[str, ...] = tuple(text_blobs)
        self.material_blobs: tuple[str, ...] = tuple(material_blobs)
        self.logo_violation_mask = np.asarray(logo_violations, dtype=bool)
        self._lock = threading.Lock()
        self._material_masks: dict[str, np.ndarray] = {}
        self._term_masks: dict[str, np.ndarray] = {}
        self._type_masks: dict[str, np.ndarray] = {}

    def type_mask(self, allowed_types: tuple[str, ...]) -> np.ndarray:
        key = "|".join(sorted(set(allowed_types)))
        with self._lock:
            cached = self._type_masks.get(key)
        if cached is not None:
            return cached
        mask = np.isin(self.types_arr, allowed_types)
        with self._lock:
            self._type_masks[key] = mask
        return mask

    def material_mask(self, material: str) -> np.ndarray:
        norm = material.strip().casefold()
        with self._lock:
            cached = self._material_masks.get(norm)
        if cached is not None:
            return cached
        pattern = _MATERIAL_TEXT_PATTERNS.get(norm)
        if pattern is None:
            for alias in _concept_aliases(norm):
                alias_pat = _MATERIAL_TEXT_PATTERNS.get(alias.casefold())
                if alias_pat is not None:
                    pattern = alias_pat
                    break
        if pattern is None:
            pattern = re.compile(rf"\b{re.escape(norm)}\b", re.IGNORECASE)
        mask = np.fromiter(
            (pattern.search(blob) is not None for blob in self.material_blobs),
            dtype=bool,
            count=len(self.canonical_ids),
        )
        with self._lock:
            self._material_masks[norm] = mask
        return mask

    def term_mask(self, term: str) -> np.ndarray:
        norm = term.strip().casefold()
        with self._lock:
            cached = self._term_masks.get(norm)
        if cached is not None:
            return cached
        pattern = re.compile(rf"\b{re.escape(norm)}\b")
        mask = np.fromiter(
            (pattern.search(blob) is not None for blob in self.text_blobs_lower),
            dtype=bool,
            count=len(self.canonical_ids),
        )
        with self._lock:
            self._term_masks[norm] = mask
        return mask

    def color_mask(self, allowed_colors: tuple[str, ...]) -> np.ndarray:
        allowed_set = set(allowed_colors)
        exact = np.isin(self.colors_arr, list(allowed_set))
        if "Yellowish Brown" in allowed_set:
            exact = exact | (self.master_colors_arr == "Brown")
        return exact


def _build_global_exclusion_mask(
    index: _CatalogIndex,
    query: str,
    excluded_categories: list[str],
    excluded_attributes: list[str],
) -> tuple[np.ndarray, set[str], Any]:
    constraints = extract_constraints(query)
    excluded_cat_set = {c.casefold() for c in excluded_categories} | {
        c.casefold() for c in constraints.excluded_types
    }
    mask = np.ones(len(index.canonical_ids), dtype=bool)
    if excluded_cat_set:
        banned_types = tuple(
            sorted({t for t in index.types_list if t.casefold() in excluded_cat_set})
        )
        if banned_types:
            mask &= ~index.type_mask(banned_types)

    banned_terms: set[str] = {t.strip().casefold() for t in constraints.excluded_terms if t.strip()}
    if "jeans" in excluded_cat_set:
        banned_terms.update(("jeans", "denim"))
    no_logos = bool(constraints.no_prominent_logos)
    for attr in excluded_attributes:
        norm = attr.strip().casefold()
        if not norm:
            continue
        if norm in _LOGO_EXCL_TOKENS:
            no_logos = True
            continue
        for canon_key, aliases in _EXCLUDED_ATTR_ALIASES.items():
            alias_set = {a.casefold() for a in aliases}
            if norm == canon_key or norm in alias_set:
                if canon_key == "logo":
                    no_logos = True
                elif canon_key == "jeans":
                    banned_terms.update(("jeans", "denim"))
                elif canon_key == "football":
                    banned_terms.update(("football", "team"))
                elif canon_key in _MATERIAL_TEXT_PATTERNS:
                    banned_terms.add(canon_key)
                break

    for term in sorted(banned_terms):
        if term in {"logo", "print"}:
            no_logos = True
            continue
        mask &= ~index.term_mask(term)
    if no_logos:
        mask &= ~index.logo_violation_mask
    return mask, excluded_cat_set, constraints


def _clean_embedding_description(description: str) -> str:
    """Strip non-visual occasion filler before dense catalog embedding lookup."""

    cleaned = description
    for pattern in _FILLER_CLAUSE_PATTERNS:
        cleaned = pattern.sub("", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,.;:-")
    cleaned = re.sub(r",\s*,+", ",", cleaned)
    if len(cleaned.split()) < 2:
        return description.strip()
    return cleaned


def _resolve_branch_color_groups(branch: dict[str, Any]) -> tuple[str, ...]:
    """Extract colors strictly from the branch description, never catch-all plan palettes."""

    desc = str(branch["description"])
    colors: list[str] = list(demo.explicit_color_groups(desc))
    folded = _fold_ascii_lower(desc)
    for key, vals in _COLOR_SYNONYMS.items():
        if re.search(rf"(?<![a-z0-9]){re.escape(key)}(?![a-z0-9])", folded):
            colors.extend(vals)
    return tuple(dict.fromkeys(colors))


def _interleave_dedup_models(
    branch_hits: list[list[str]],
    product_codes: dict[str, str],
    limit: int,
) -> list[str]:
    selected: list[str] = []
    seen_ids: set[str] = set()
    seen_codes: set[str] = set()
    # Pass 1: one colorway per distinct product_code, round-robin across branches.
    for level in zip_longest(*branch_hits):
        for cid in level:
            if cid is None or cid in seen_ids:
                continue
            code = product_codes.get(cid, cid)
            if code in seen_codes:
                continue
            seen_ids.add(cid)
            seen_codes.add(code)
            selected.append(cid)
            if len(selected) >= limit:
                return selected
    # Pass 2: eligible colorway backfill only if < limit distinct models exist.
    for level in zip_longest(*branch_hits):
        for cid in level:
            if cid is None or cid in seen_ids:
                continue
            seen_ids.add(cid)
            selected.append(cid)
            if len(selected) >= limit:
                return selected
    return selected


def _resolve_primary_branch_types(
    description: str, proposed: list[str] | tuple[str, ...]
) -> tuple[str, ...]:
    """Resolve branch category from its primary noun before secondary styling clauses."""

    primary_clause = _SECONDARY_CLAUSE_STRIP_RE.sub("", description).strip(" ,.;:-")
    if not primary_clause:
        primary_clause = description
    resolved = demo.resolve_product_types(primary_clause, proposed)
    if len(resolved) <= 1:
        return resolved
    # Narrow multi-category guesses when the leading head noun matches exactly one proposed type.
    head_span = re.split(r"[,.;]|\b(?:with|for|featuring|offering|enhancing|complementing)\b", primary_clause, maxsplit=1)[0]
    matches: list[str] = []
    for pattern, candidates in _PRIMARY_NOUN_TYPES:
        if pattern.search(head_span):
            hit = [cat for cat in resolved if cat in candidates]
            if hit:
                matches.extend(hit)
    unique_matches = tuple(dict.fromkeys(matches))
    if len(unique_matches) == 1:
        return unique_matches
    return resolved


def _fuse_hits_with_reference_images(
    hits: tuple[Any, ...],
    id_to_row: dict[str, int],
    image_matrix: np.ndarray,
    ref_image_vectors: np.ndarray,
    visual_ref_weight: float,
    limit: int,
) -> list[str]:
    """Fuse standardized branch text/image scores with max similarity to verified web photos."""

    if not hits:
        return []
    if visual_ref_weight <= 0.0 or ref_image_vectors.size == 0:
        return [hit.canonical_id for hit in hits[:limit]]
    rows = np.asarray([id_to_row[hit.canonical_id] for hit in hits], dtype=np.int64)
    base_scores = np.asarray([hit.score for hit in hits], dtype=np.float32)
    img_block = image_matrix[rows]
    ref_sims = (img_block @ ref_image_vectors.T).max(axis=1).astype(np.float32)
    base_std = (base_scores - base_scores.mean()) / max(float(base_scores.std()), 1e-6)
    ref_std = (ref_sims - ref_sims.mean()) / max(float(ref_sims.std()), 1e-6)
    fused = (1.0 - visual_ref_weight) * base_std + visual_ref_weight * ref_std
    ids = np.asarray([hit.canonical_id for hit in hits], dtype=str)
    order = np.lexsort((ids, -fused))[:limit]
    return [str(ids[idx]) for idx in order]


def _rank_local_expander_branches(
    matrices: Any,
    catalogue: dict[str, dict[str, Any]],
    index: _CatalogIndex,
    ranker: Any,
    plan: dict[str, Any],
    vectors: np.ndarray,
    query: str,
    *,
    automatic: bool,
    ranking: str,
    ref_image_vectors: np.ndarray | None = None,
    visual_ref_weight: float = 0.0,
) -> list[str]:
    if not 0.0 <= visual_ref_weight <= 1.0:
        raise ValueError("visual_ref_weight must be between 0 and 1.")
    use_visual_fusion = (
        ref_image_vectors is not None
        and ref_image_vectors.ndim == 2
        and ref_image_vectors.shape[0] > 0
        and visual_ref_weight > 0.0
    )
    id_to_row = (
        {cid: idx for idx, cid in enumerate(index.canonical_ids)}
        if use_visual_fusion
        else {}
    )
    hc = plan["hard_constraints"]
    global_mask, excluded_cat_set, constraints = _build_global_exclusion_mask(
        index,
        query,
        hc.get("excluded_categories") or [],
        hc.get("excluded_attributes") or [],
    )
    if not bool(global_mask.any()):
        return []
    global_allowed_set = {
        cid
        for cid, keep in zip(index.canonical_ids, global_mask.tolist(), strict=True)
        if keep
    }
    searches = plan["searches"]
    single_branch = len(searches) == 1
    branch_limit_cap = max(demo.LIMIT * 3, math.ceil(demo.LIMIT / max(len(searches), 1)) + 20)
    branch_hits: list[list[str]] = []
    branch_explicit_allowed: list[set[str] | None] = []

    for branch, vector in zip(searches, vectors, strict=True):
        description = str(branch["description"])
        allowed_types = tuple(
            t
            for t in _resolve_primary_branch_types(description, branch["types"])
            if t.casefold() not in excluded_cat_set
        )
        # H&M labels padded/fleece vests inconsistently across Outdoor Waistcoat, Jacket, or Sweater.
        # Outer-layer qualifiers override stray "vest top" phrasing emitted by SLMs.
        has_outerwear_vest_qualifier = bool(
            _OUTERWEAR_VEST_QUALIFIER_RE.search(description)
        )
        is_top_tank = (not has_outerwear_vest_qualifier) and bool(
            re.search(
                r"\b(?:vest\s+top|tank\s+top|singlet|undershirt|muscle\s+tee)\b",
                description,
                re.IGNORECASE,
            )
        )
        if (
            not is_top_tank
            and has_outerwear_vest_qualifier
            and any(
                vest_cat in allowed_types
                for vest_cat in (
                    "Outdoor Waistcoat",
                    "Jacket",
                    "Tailored Waistcoat",
                    "Vest top",
                    "Sweater",
                )
            )
        ):
            expanded_types = [t for t in allowed_types if t != "Vest top"]
            vest_candidates: list[str] = ["Outdoor Waistcoat", "Jacket"]
            if re.search(r"\b(?:fleece|sweater|quilted)\b", description, re.IGNORECASE):
                vest_candidates.append("Sweater")
            for candidate_vest_type in vest_candidates:
                if (
                    candidate_vest_type in index.types_list
                    and candidate_vest_type not in expanded_types
                    and candidate_vest_type.casefold() not in excluded_cat_set
                ):
                    expanded_types.append(candidate_vest_type)
            allowed_types = tuple(expanded_types)
        if not allowed_types:
            branch_hits.append([])
            branch_explicit_allowed.append(None)
            continue
        type_mask = index.type_mask(allowed_types) & global_mask
        if not bool(type_mask.any()):
            branch_hits.append([])
            branch_explicit_allowed.append(None)
            continue

        # Distinguish query-explicit positive materials from model-inferred ones.
        branch_mats = list(branch.get("materials") or ())
        if single_branch:
            explicit_mats = list(constraints.required_materials)
        else:
            explicit_mats = [
                mat
                for mat in constraints.required_materials
                if any(
                    _positive_material_contains(txt, alias)
                    for txt in (description, *branch_mats)
                    for alias in _concept_aliases(mat)
                )
            ]

        branch_mask = type_mask.copy()
        explicit_set: set[str] | None = None
        if explicit_mats:
            explicit_mat_mask = np.ones(len(index.canonical_ids), dtype=bool)
            for mat in explicit_mats:
                explicit_mat_mask &= index.material_mask(mat)
            branch_mask &= explicit_mat_mask
            if not bool(branch_mask.any()):
                # Never silently substitute another material for an explicit requirement.
                branch_hits.append([])
                branch_explicit_allowed.append(set())
                continue
            explicit_set = {
                cid
                for cid, keep in zip(
                    index.canonical_ids, branch_mask.tolist(), strict=True
                )
                if keep
            }
        branch_explicit_allowed.append(explicit_set)

        # Branch colors: exact -> perceptual color family -> unfiltered.
        # Only query-explicit materials hard-filter; model-inferred materials are never
        # intersected with noisy H&M text labels. For accessories, relax color if <2 hits
        # exist so iconic pieces (tortoiseshell sunglasses, woven bracelets) survive.
        is_accessory_branch = any(t in _ACCESSORY_RELAX_TYPES for t in allowed_types)
        min_color_hits = 2 if is_accessory_branch else 1
        branch_colors = (
            tuple(constraints.required_colors)
            if single_branch and constraints.required_colors
            else _resolve_branch_color_groups(branch)
        )
        if branch_colors:
            exact_color_mask = branch_mask & index.color_mask(branch_colors)
            if int(exact_color_mask.sum()) >= min_color_hits:
                branch_mask = exact_color_mask
            else:
                family_colors = expand_color_family(branch_colors)
                family_mask = branch_mask & index.color_mask(family_colors)
                if int(family_mask.sum()) >= min_color_hits:
                    branch_mask = family_mask
                elif int(exact_color_mask.sum()) >= 1 and not is_accessory_branch:
                    branch_mask = exact_color_mask
                elif int(family_mask.sum()) >= 1 and not is_accessory_branch:
                    branch_mask = family_mask

        eligible_count = int(branch_mask.sum())
        if eligible_count == 0:
            branch_hits.append([])
            continue
        hits = demo.search_product_types(
            identifiers=matrices.canonical_ids,
            product_types=index.types_list,
            allowed_types=allowed_types,
            eligibility=branch_mask,
            query=vector,
            text=matrices.text,
            image=matrices.image,
            limit=eligible_count if use_visual_fusion else min(eligible_count, branch_limit_cap),
        )
        if use_visual_fusion:
            assert ref_image_vectors is not None
            branch_hits.append(
                _fuse_hits_with_reference_images(
                    hits,
                    id_to_row,
                    matrices.image,
                    ref_image_vectors,
                    visual_ref_weight,
                    min(eligible_count, branch_limit_cap),
                )
            )
        else:
            branch_hits.append([hit.canonical_id for hit in hits])

    baseline = _interleave_dedup_models(branch_hits, index.product_codes, demo.LIMIT)
    if not baseline:
        return []

    item_explicit_guards: dict[str, set[str]] = {}
    for b_idx, hits in enumerate(branch_hits):
        guard = branch_explicit_allowed[b_idx]
        if guard is not None:
            for cid in hits:
                item_explicit_guards[cid] = guard

    repaired = ranker.repair(baseline, searches, vectors)
    repaired_after_ranker = list(repaired)
    if automatic and ranking == "r26":
        repaired = repair_padded_vests(
            matrices,
            catalogue,
            ranker,
            repaired_after_ranker,
            searches,
            vectors,
            query,
        )

    # Identify items genuinely swapped out by ranker (not merely shifted by vest insertion).
    baseline_set = set(baseline)
    repaired_set = set(repaired)
    removed_from_baseline = [cid for cid in baseline if cid not in repaired_set]
    vest_insertions = (
        set(repaired) - set(repaired_after_ranker)
        if automatic and ranking == "r26"
        else set()
    )
    dropped_guarded_by_ranker = [
        cid for cid in removed_from_baseline if cid in item_explicit_guards
    ]

    validated: list[str] = []
    seen_ids: set[str] = set()
    seen_codes: set[str] = set()
    for cid in repaired:
        if cid not in global_allowed_set or cid in seen_ids:
            continue
        # If ranker swapped out a guarded explicit-material item for a new item that
        # violates that slot's explicit material, reject the swap and keep the original.
        if (
            cid not in baseline_set
            and cid not in vest_insertions
            and dropped_guarded_by_ranker
        ):
            violated_orig = next(
                (
                    orig
                    for orig in dropped_guarded_by_ranker
                    if cid not in item_explicit_guards[orig]
                ),
                None,
            )
            if violated_orig is not None:
                dropped_guarded_by_ranker.remove(violated_orig)
                cid = violated_orig
                if cid not in global_allowed_set or cid in seen_ids:
                    continue
        code = index.product_codes.get(cid, cid)
        if code in seen_codes:
            continue
        seen_ids.add(cid)
        seen_codes.add(code)
        validated.append(cid)
        if len(validated) >= demo.LIMIT:
            break

    # Backfill strictly from eligible branch_hits if repairs dropped duplicates or violations.
    if len(validated) < demo.LIMIT:
        for cid in _interleave_dedup_models(branch_hits, index.product_codes, demo.LIMIT * 2):
            if cid not in global_allowed_set or cid in seen_ids:
                continue
            code = index.product_codes.get(cid, cid)
            if code in seen_codes:
                continue
            seen_ids.add(cid)
            seen_codes.add(code)
            validated.append(cid)
            if len(validated) >= demo.LIMIT:
                break
    if len(validated) < demo.LIMIT:
        for level in zip_longest(*branch_hits):
            for cid in level:
                if cid is None or cid not in global_allowed_set or cid in seen_ids:
                    continue
                seen_ids.add(cid)
                validated.append(cid)
                if len(validated) >= demo.LIMIT:
                    break
            if len(validated) >= demo.LIMIT:
                break
    # Keep any padded-vest insertion visible in row 1 (index <= 4) if eligible.
    for vest_cid in sorted(vest_insertions):
        if vest_cid not in global_allowed_set:
            continue
        if vest_cid in validated:
            pos = validated.index(vest_cid)
            if pos > 4:
                validated.pop(pos)
                validated.insert(min(4, len(validated)), vest_cid)
        elif len(validated) >= 5:
            validated.insert(4, vest_cid)
            validated = validated[: demo.LIMIT]
        else:
            validated.append(vest_cid)
    return [cid for cid in validated if cid in global_allowed_set][: demo.LIMIT]


def _filter_ranked_ids(
    ids: list[str],
    catalogue: dict[str, dict[str, object]],
    query: str,
    excluded_categories: list[str],
) -> list[str]:
    """Filter IDs strictly against negative exclusions; never fall back to violating items."""

    if not ids:
        return ids
    excluded = {category.casefold() for category in excluded_categories}
    remaining = [
        item
        for item in ids
        if str(catalogue[item].get("product_type_name") or "").casefold()
        not in excluded
    ]
    if not remaining:
        return []
    constraints = extract_constraints(query)
    mask, _tier = build_tiered_eligibility_mask(
        [catalogue[item] for item in remaining],
        constraints,
        enforce_required_types=False,
        enforce_required_colors=False,
        enforce_required_materials=False,
    )
    return [item for item, keep in zip(remaining, mask.tolist(), strict=True) if keep]


def make_search(
    matrices,
    catalogue,
    ledger,
    work,
    *,
    fake,
    ranking="r26",
    planner="terra",
    orchestrator=None,
    encoder=None,
    visual_ref_weight: float = 0.0,
    visual_ref_prompt: str = "product_image",
):
    if planner == "local-expander" and (orchestrator is None or encoder is None):
        raise ValueError("local-expander requires both orchestrator and encoder.")
    ranker = (
        AttributeRanker(matrices, catalogue)
        if ranking == "r26"
        else CatalogRecallRanker(matrices, catalogue)
    )
    catalog_index = _CatalogIndex(matrices, catalogue)
    vocabulary = _allowed_menswear_vocabulary(catalogue)
    planner_label = LOCAL_PLANNER_LABEL if planner == "local-expander" else "Terra"
    cache_lock = threading.Lock()
    result_cache: OrderedDict[tuple[str, str, bool, int], dict[str, Any]] = OrderedDict()

    def search(mode, query, automatic, clarify_turn=0):
        cache_key = (mode, query, automatic, clarify_turn)
        with cache_lock:
            cached = result_cache.get(cache_key)
            if cached is not None:
                result_cache.move_to_end(cache_key)
                return copy.deepcopy(cached)
        started = time.monotonic()
        effective_mode = "ideas" if planner == "local-expander" else mode
        plan = None
        guardrail_actions: list[str] = []
        result = {
            "mode": effective_mode,
            "query": query,
            "fake": fake,
            "planner": planner_label,
            "ranking": ranking.upper() if effective_mode == "ideas" else "direct",
            "catalogue_size": len(matrices.canonical_ids),
            "revision": matrices.generation_signature,
        }
        if planner == "local-expander":
            assert orchestrator is not None and encoder is not None
            _REQUEST_STATE.force_plan_if_no_contradiction = clarify_turn >= 2
            try:
                res = orchestrator.run(query, allowed_categories=vocabulary)
            finally:
                _REQUEST_STATE.force_plan_if_no_contradiction = False
            guardrail_actions = [
                action for gr in res.guardrail_reports for action in gr.actions
            ]
            decision = res.decision
            if (
                res.validation_report.valid
                and decision is not None
                and decision.kind == "clarify"
                and decision.question
            ):
                payload_out = result | {
                    "products": [],
                    "question": decision.question,
                    "original_query": query,
                    "clarify_turn": clarify_turn + 1,
                    "latency_ms": round((time.monotonic() - started) * 1000.0, 1),
                    "guardrail_actions": guardrail_actions,
                }
                with cache_lock:
                    result_cache[cache_key] = copy.deepcopy(payload_out)
                    result_cache.move_to_end(cache_key)
                    while len(result_cache) > 32:
                        result_cache.popitem(last=False)
                return payload_out
            if (
                not res.validation_report.valid
                or decision is None
                or decision.plan is None
            ):
                # Do NOT cache transient or validation error responses.
                return result | {
                    "products": [],
                    "error": _safe_invalid_message(query),
                    "validation_errors": list(res.validation_report.errors),
                    "latency_ms": round((time.monotonic() - started) * 1000.0, 1),
                    "guardrail_actions": guardrail_actions,
                }
            dec_plan = decision.plan
            plan = {
                "interpretation": dec_plan.interpretation,
                "hard_constraints": dec_plan.hard_constraints.model_dump(),
                "searches": [
                    {
                        "role": branch.role,
                        "distinctive": branch.distinctive,
                        "description": branch.description,
                        "types": list(branch.categories),
                        "categories": list(branch.categories),
                        "materials": list(branch.materials),
                        "color_families": list(branch.color_families),
                    }
                    for branch in dec_plan.searches
                ],
            }
            texts = [
                _clean_embedding_description(branch["description"])
                for branch in plan["searches"]
            ]
            vectors = encoder.encode(texts)
            ref_urls = get_verified_reference_images(res.cache_key)
            ref_image_vectors: np.ndarray | None = None
            if visual_ref_weight > 0.0 and ref_urls and not fake:
                with tempfile.TemporaryDirectory(dir=work) as ref_dir:
                    ref_paths = _download_verified_reference_images(
                        ref_urls, Path(ref_dir), max_images=3
                    )
                    if ref_paths:
                        ref_image_vectors = encoder.encode_images(
                            ref_paths,
                            use_query_prompt=(visual_ref_prompt == "query"),
                        )
            ids = _rank_local_expander_branches(
                matrices,
                catalogue,
                catalog_index,
                ranker,
                plan,
                vectors,
                query,
                automatic=automatic,
                ranking=ranking,
                ref_image_vectors=ref_image_vectors,
                visual_ref_weight=visual_ref_weight,
            )
        else:
            with experiment.model_lock():
                if mode == "ideas":
                    key, payload = style_request(query, vocabulary, automatic)
                    state = provider_result(
                        ledger,
                        {"id": key},
                        {
                            "requests": {key: payload},
                            "vocabulary": vocabulary,
                        },
                    )
                    if "question" in state:
                        payload_out = result | {
                            "products": [],
                            "question": state["question"],
                            "original_query": query,
                            "clarify_turn": clarify_turn + 1,
                            "latency_ms": round((time.monotonic() - started) * 1000.0, 1),
                        }
                        with cache_lock:
                            result_cache[cache_key] = copy.deepcopy(payload_out)
                            result_cache.move_to_end(cache_key)
                            while len(result_cache) > 32:
                                result_cache.popitem(last=False)
                        return payload_out
                    if "plan" not in state:
                        raise RuntimeError(
                            "We couldn’t interpret that search. Try describing it differently."
                        )
                    plan = state["plan"]
                if encoder is not None:
                    texts = (
                        [s["description"] for s in plan["searches"]]
                        if plan
                        else [query]
                    )
                    vectors = encoder.encode(texts)
                    ids = (
                        demo.rank_branches(
                            matrices, catalogue, plan["searches"], vectors
                        )
                        if plan
                        else demo.rank_direct(matrices, vectors[0])
                    )
                    if plan:
                        ids = ranker.repair(ids, plan["searches"], vectors)
                        if automatic and ranking == "r26":
                            ids = repair_padded_vests(
                                matrices,
                                catalogue,
                                ranker,
                                ids,
                                plan["searches"],
                                vectors,
                                query,
                            )
                    if automatic and mode == "item":
                        ids = rank_catalogue_item(
                            matrices, catalogue, direct_item_words(query), vectors[0]
                        )
                else:
                    with tempfile.TemporaryDirectory(dir=work) as path:
                        directory = Path(path)
                        ids, _, _ = experiment.rank_isolated(
                            directory, {"mode": mode, "query": query}, plan, fake
                        )
                        if plan:
                            vectors = np.load(
                                directory / "vectors.npy", allow_pickle=False
                            )
                            ids = ranker.repair(ids, plan["searches"], vectors)
                            if automatic and ranking == "r26":
                                ids = repair_padded_vests(
                                    matrices,
                                    catalogue,
                                    ranker,
                                    ids,
                                    plan["searches"],
                                    vectors,
                                    query,
                                )
                        if automatic and mode == "item":
                            vector = np.load(
                                directory / "vectors.npy", allow_pickle=False
                            )[0]
                            ids = rank_catalogue_item(
                                matrices, catalogue, direct_item_words(query), vector
                            )
        products = gallery_products(catalogue, ids)
        for key, row in zip(ids, products, strict=True):
            row["image"] = f"/images/{row['id']}.jpg"
            row["description"] = catalogue[key].get("detail_description") or ""
        payload_out = result | {
            "products": products,
            "plan": plan,
            "latency_ms": round((time.monotonic() - started) * 1000.0, 1),
        }
        if planner == "local-expander":
            payload_out["guardrail_actions"] = guardrail_actions
            payload_out["cache_key"] = res.cache_key
            payload_out["lookup_executed"] = res.lookup_executed
            payload_out["cache_hit"] = res.cache_hit
            payload_out["verified_image_count"] = len(ref_urls)
        if "error" not in payload_out:
            with cache_lock:
                result_cache[cache_key] = copy.deepcopy(payload_out)
                result_cache.move_to_end(cache_key)
                while len(result_cache) > 32:
                    result_cache.popitem(last=False)
        return payload_out

    return search


def _merge_clarification_query(original_query: str, answer: str) -> str:
    """Resolve direct query contradictions in one turn instead of concatenating forever."""

    contradictions = detect_direct_query_contradictions(original_query)
    if not contradictions:
        return f"{original_query}. {answer}"[:500].strip()

    ans_folded = _fold_ascii_lower(answer)
    remove_intent = bool(
        re.search(
            r"\b(?:quitar(?:lo|la|me)?|quita|sin|elimina(?:r)?|descarta(?:r)?|evitar|"
            r"remove|drop|exclude|without|skip|ditch)\b",
            ans_folded,
        )
    )
    keep_intent = bool(
        re.search(r"\b(?:mantener(?:lo|la)?|manten|con|keep|include|with)\b", ans_folded)
    )
    is_es = bool(
        re.search(
            r"[áéíóúñü]|\b(?:sin|con|quitar|mantener|quiero|pero|para|de|la|el)\b",
            _fold_ascii_lower(f"{original_query} {answer}"),
        )
    )

    if remove_intent and not keep_intent:
        terms: list[str] = []
        for item in contradictions:
            val = item.split(":", 1)[1] if ":" in item else item
            terms.extend(t.casefold() for t in _EXCLUDED_ATTR_ALIASES.get(val.casefold(), (val,)))
        rewritten = original_query
        for item in contradictions:
            val = item.split(":", 1)[1] if ":" in item else item
            if val.casefold() == "blazer":
                terms.extend(("americana", "americanas", "blazer", "blazers", "traje", "suit"))
            elif val.casefold() == "leather":
                terms.extend(("cuero", "piel", "leather"))
            elif val.casefold() == "wool":
                terms.extend(("lana", "wool"))
            elif val.casefold() == "silk":
                terms.extend(("seda", "silk"))
            elif val.casefold() == "linen":
                terms.extend(("lino", "linen"))
        uniq_terms = sorted({t for t in terms if t}, key=len, reverse=True)
        for term in uniq_terms:
            rewritten = re.sub(
                rf"\b(?:de|en|in|con|with|sin|without|nada\s+de|no)\s+{re.escape(term)}\b",
                " ",
                rewritten,
                flags=re.IGNORECASE,
            )
            rewritten = re.sub(rf"\b{re.escape(term)}\b", " ", rewritten, flags=re.IGNORECASE)
        rewritten = " ".join(rewritten.split()).strip(" ,.-")
        excl_label = answer.strip().rstrip(".")
        return f"{rewritten}. {excl_label}"[:500].strip() if rewritten else answer[:500].strip()

    if keep_intent and not remove_intent:
        # Remove negative clauses mentioning conflicting terms, preserving the positive request.
        rewritten = re.sub(
            r"\b(?:sin|nada\s+de|libre\s+de|without|free\s+of|no|skip|avoid|excluding|exclude)\s+[^.,;!?\n]+",
            " ",
            original_query,
            flags=re.IGNORECASE,
        )
        rewritten = " ".join(rewritten.split()).strip(" ,.-")
        suffix = f"con {answer}" if is_es else f"with {answer}"
        return f"{rewritten}. {suffix}"[:500].strip() if rewritten else answer[:500].strip()

    return f"{original_query}. {answer}"[:500].strip()


def serve(
    port,
    fake,
    ranking="r26",
    *,
    planner="terra",
    expander_model=DEFAULT_EXPANDER_MODEL,
    server_bin=DEFAULT_LLAMA_SERVER,
    glossary="off",
    evidence_mode="distilled",
    visual_ref_weight=0.0,
    visual_ref_prompt="product_image",
    search_provider="auto",
    serper_mode="s2_fetched_distilled",
):
    job = demo.load_embedding_job_config(demo.JOB)
    matrices = demo.official_products(job)
    catalogue = demo.catalog()
    vocabulary = _allowed_menswear_vocabulary(catalogue)
    admitted = {item.removeprefix("hm:") for item in matrices.canonical_ids}
    photo_dir = job.resolve_paths(demo.ROOT)["image_dir"]
    work = demo.ROOT / "data/derived/evaluation/styleos-local-demo"
    work.mkdir(parents=True, exist_ok=True)
    planner_label = LOCAL_PLANNER_LABEL if planner == "local-expander" else "Terra"
    search_provider_name, search_api_key = _resolve_search_provider(search_provider)

    with ExitStack() as stack:
        ledger = None
        orchestrator = None
        encoder = None
        if planner == "local-expander":
            os.environ.pop("OPENAI_API_KEY", None)
            if fake:
                infer_fn = _make_fake_local_infer(vocabulary)
                retry_infer_fn = infer_fn
                web_lookup_fn = None
                cache_path = work / "styleos-expander-cache-fake.sqlite"
                namespace = "local-demo-fake"
            else:
                api_base, _pid, _peak_rss = stack.enter_context(
                    _llama_server_context(
                        server_bin=Path(server_bin),
                        model_path=Path(expander_model),
                        ctx_size=4096,
                        gpu_layers=99,
                        log_path=work / "llama-server.log",
                    )
                )
                schema = build_json_schema(vocabulary, contract_version="v2")
                llama_lock = threading.Lock()
                infer_fn = _make_llama_infer(
                    api_base=api_base,
                    schema=schema,
                    temperature=0.0,
                    seed=None,
                    lock=llama_lock,
                )
                retry_infer_fn = _make_llama_infer(
                    api_base=api_base,
                    schema=schema,
                    temperature=0.2,
                    seed=42,
                    lock=llama_lock,
                )
                web_lookup_fn = _build_web_lookup_fn(
                    search_provider_name,
                    search_api_key,
                    evidence_mode=evidence_mode,
                    serper_mode=serper_mode,
                )
                cache_path = work / "styleos-expander-cache.sqlite"
                mode_tag = serper_mode if search_provider_name == "serper" else evidence_mode
                namespace = f"local-demo-v7-{search_provider_name}-{mode_tag}-{_EXTRACTOR_VERSION}"
            cache = stack.enter_context(StyleCache(cache_path))
            use_glossary = glossary == "generic"
            glossary_cards = load_cultural_glossary() if use_glossary else ()
            orchestrator = ExpanderOrchestrator(
                infer_fn,
                cache=cache,
                web_lookup_fn=web_lookup_fn,
                namespace=namespace,
                apply_guardrails=True,
                use_external_glossary=use_glossary,
                glossary_cards=glossary_cards,
                retry_infer_fn=retry_infer_fn,
            )
            encoder = _WarmEncoder(fake=fake)
        else:
            ledger_name = "fake" if fake else "official"
            if ranking == "r26":
                ledger_name += "-r26"
            ledger_dir = work / ledger_name
            ledger_dir.mkdir(parents=True, exist_ok=True)
            ledger = StylistLedger(
                ledger_dir, DEMO_CONFIG, transport=fake_transport if fake else None
            )
            os.environ.pop("OPENAI_API_KEY", None)
            encoder = _WarmEncoder(fake=fake)

        search = make_search(
            matrices,
            catalogue,
            ledger,
            work,
            fake=fake,
            ranking=ranking,
            planner=planner,
            orchestrator=orchestrator,
            encoder=encoder,
            visual_ref_weight=visual_ref_weight,
            visual_ref_prompt=visual_ref_prompt,
        )

        class Handler(BaseHTTPRequestHandler):
            def setup(self):
                self.request.settimeout(60)
                super().setup()

            def send(self, status, body, content_type):
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header(
                    "Cache-Control",
                    "private, max-age=86400"
                    if content_type == "image/jpeg"
                    else "no-store",
                )
                self.end_headers()
                self.wfile.write(body)

            def json(self, status, value):
                self.send(
                    status, json.dumps(value).encode(), "application/json; charset=utf-8"
                )

            def local_origin(self):
                port = self.server.server_port
                allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
                host = self.headers.get("Host")
                if host not in allowed_hosts:
                    return False
                origin = self.headers.get("Origin")
                return origin in (None, f"http://{host}")

            def do_GET(self):
                if not self.local_origin():
                    self.send_error(403)
                    return
                if self.path == "/":
                    self.send(200, LANDING.read_bytes(), "text/html; charset=utf-8")
                    return
                if self.path == "/api/status":
                    self.json(
                        200,
                        {
                            "fake": fake,
                            "planner": planner_label,
                            "products": len(admitted),
                            "web_lookup": (
                                search_provider_name
                                if planner == "local-expander"
                                else "none"
                            ),
                        },
                    )
                    return
                match = re.fullmatch(r"/images/([0-9]{10})\.jpg", self.path)
                if match and match[1] in admitted:
                    photo = photo_dir / (match[1] + ".jpg")
                    if photo.is_file():
                        self.send(200, photo.read_bytes(), "image/jpeg")
                        return
                self.send_error(404)

            def do_POST(self):
                if self.path != "/api/search":
                    self.send_error(404)
                    return
                if not self.local_origin():
                    self.send_error(403)
                    return
                try:
                    size = int(self.headers.get("Content-Length", "0"))
                    if (
                        not 0 < size <= 8192
                        or self.headers.get_content_type() != "application/json"
                    ):
                        raise ValueError("Invalid search format.")
                    request = json.loads(self.rfile.read(size))
                    mode, query, automatic = search_request(request)
                    clarification_answer, _previous_question, clarify_turn = (
                        extract_clarification_followup(request)
                    )
                except (TypeError, ValueError):
                    self.json(
                        400,
                        {"error": "Enter a search between 1 and 500 characters."},
                    )
                    return
                effective_query = (
                    _merge_clarification_query(query, clarification_answer)
                    if clarification_answer is not None
                    else query
                )
                try:
                    response = search(mode, effective_query, automatic, clarify_turn)
                except BlockingIOError:
                    self.json(409, {"error": "A search is already in progress."})
                except TimeoutExpired:
                    self.json(503, {"error": "The search timed out."})
                except ValueError as error:
                    message = (
                        "The demo has reached its search limit."
                        if "budget exhausted" in str(error)
                        else "We couldn’t complete your search."
                    )
                    self.json(503, {"error": message})
                except (RuntimeError, OSError) as error:
                    self.json(503, {"error": str(error)})
                else:
                    self.json(200, response)

        with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
            print(
                f"StyleOS {'simulado' if fake else 'local'} ({planner_label}) "
                f"http://127.0.0.1:{server.server_port}",
                flush=True,
            )
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fake", action="store_true")
    parser.add_argument("--port", default=8780, type=int)
    parser.add_argument("--ranking", choices=("r26", "r22"), default="r26")
    parser.add_argument(
        "--planner",
        choices=("terra", "local-expander"),
        default="terra",
    )
    parser.add_argument(
        "--expander-model",
        type=Path,
        default=DEFAULT_EXPANDER_MODEL,
    )
    parser.add_argument(
        "--server-bin",
        type=Path,
        default=DEFAULT_LLAMA_SERVER,
    )
    parser.add_argument(
        "--glossary",
        choices=("off", "generic"),
        default="off",
    )
    parser.add_argument(
        "--evidence-mode",
        choices=("distilled", "legacy"),
        default="distilled",
    )
    parser.add_argument(
        "--visual-ref-weight",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--visual-ref-prompt",
        choices=("product_image", "query"),
        default="product_image",
    )
    parser.add_argument(
        "--search-provider",
        choices=("auto", "serper", "tavily", "brave"),
        default="auto",
    )
    parser.add_argument(
        "--serper-mode",
        choices=("s1_snippets_distilled", "s2_fetched_distilled", "s3_raw_snippets"),
        default="s2_fetched_distilled",
    )
    args = parser.parse_args()
    serve(
        args.port,
        args.fake,
        args.ranking,
        planner=args.planner,
        expander_model=args.expander_model,
        server_bin=args.server_bin,
        glossary=args.glossary,
        evidence_mode=args.evidence_mode,
        visual_ref_weight=args.visual_ref_weight,
        visual_ref_prompt=args.visual_ref_prompt,
        search_provider=args.search_provider,
        serper_mode=args.serper_mode,
    )


if __name__ == "__main__":
    main()
