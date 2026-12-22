"""Bilingual explicit-constraint extraction and deterministic eligibility auditing."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

_UNICODE_HYPHENS_RE = re.compile(r"[\u2010-\u2015\u2212\ufe58\ufe63\uff0d]")
_POSTFIX_FREE_RE = re.compile(r"\b([a-z0-9]+)[- ]free\b(?!\s+of\b)", re.IGNORECASE)
_THREE_PIECE_SUIT_RE = re.compile(
    r"\b(?:tres\s+piezas|3\s+piezas|three[- ]piece|3[- ]piece)\b", re.IGNORECASE
)
_NEGATION_SCOPE = re.compile(
    r"\b(?:"
    r"sin|nada\s+de|libre\s+de|tampoco(?:\s+de)?|ni(?:\s+de)?|"
    r"quitar(?:me)?|quitame|elimina(?:r)?|descarta(?:r)?|fuera|"
    r"no\s+quiero|no\s+busco|no\s+llevar|no\s+me\s+pongas|"
    r"en\s+vez\s+de|en\s+lugar\s+de|evitar|evita|"
    r"without|free\s+of|neither|nor|"
    r"don'?t\s+want|do\s+not\s+want|don'?t\s+like|do\s+not\s+like|don'?t\s+wear|"
    r"not\s+(?:in\s+)?(?:a|an)(?=\s+(?:suit|blazer|jacket|tie|coat|vest|waistcoat)\b)|"
    r"not\s+wearing|instead\s+of|rather\s+than|"
    r"drop(?:\s+the)?|remove(?:\s+the)?|ditch(?:\s+the)?|hold\s+the|other\s+than|"
    r"skip|avoid|excluding|exclude|no"
    r")\b"
    r"\s+((?:(?!\b(?:pero|but|aunque|although|however|excepto|salvo|except)\b)[^.,;!?\n])+)",
    re.IGNORECASE,
)
_CARGO_OTHER_GARMENTS: frozenset[str] = frozenset(
    {
        "jacket",
        "jackets",
        "vest",
        "vests",
        "shirt",
        "shirts",
        "overshirt",
        "overshirts",
        "shorts",
        "bag",
        "bags",
        "skirt",
        "skirts",
        "dress",
        "dresses",
        "pinafore",
        "pinafores",
        "coat",
        "coats",
        "backpack",
        "backpacks",
        "tote",
        "totes",
        "pouch",
        "pouches",
        "chaqueta",
        "chaquetas",
        "cazadora",
        "cazadoras",
        "chaleco",
        "chalecos",
        "camisa",
        "camisas",
        "bermuda",
        "bermudas",
        "bolso",
        "bolsos",
        "mochila",
        "mochilas",
        "falda",
        "faldas",
        "vestido",
        "vestidos",
        "abrigo",
        "abrigos",
        "bolsillo",
        "bolsillos",
    }
)

_RANGE_PRICE_PATTERN = re.compile(
    r"\b(?:entre|between)\s*(?:€|eur|euros?)?\s*(\d+(?:[.,]\d+)?)\s*"
    r"(?:y|and|-)\s*(?:€|eur|euros?)?\s*(\d+(?:[.,]\d+)?)\s*(?:€|eur|euros?)?",
    re.IGNORECASE,
)

_MAX_PRICE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?:por\s+)?(?:menos\s+de|bajo|debajo\s+de|hasta|como\s+mucho|max(?:imo)?|"
        r"no\s+mas\s+de|con\s+tope\s+de|tope\s+de|por\s+debajo\s+de|no\s+more\s+than|not\s+more\s+than|under|below|less\s+than|up\s+to|at\s+most|max(?:imum)?)"
        r"\s*(?:€|eur|euros?)?\s*(\d+(?:[.,]\d+)?)\s*(?:€|eur|euros?)?",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:<=|<)\s*(?:€|eur|euros?)?\s*(\d+(?:[.,]\d+)?)\s*(?:€|eur|euros?)?",
        re.IGNORECASE,
    ),
    re.compile(
        r"(\d+(?:[.,]\d+)?)\s*(?:€|eur|euros?)\s*(?:o\s+menos|or\s+less|max(?:imo)?)",
        re.IGNORECASE,
    ),
)

_MIN_PRICE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?:mas\s+de|por\s+encima\s+de|desde|min(?:imo)?|over|above|more\s+than|"
        r"at\s+least|from|min(?:imum)?)"
        r"\s*(?:€|eur|euros?)?\s*(\d+(?:[.,]\d+)?)\s*(?:€|eur|euros?)?",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:>=|>)\s*(?:€|eur|euros?)?\s*(\d+(?:[.,]\d+)?)\s*(?:€|eur|euros?)?",
        re.IGNORECASE,
    ),
)

_TYPE_RULES: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = (
    (re.compile(r"\b(?:americanas?|blazers?|suit\s+jackets?)\b"), ("Blazer",)),
    (re.compile(r"\b(?:trajes?|suits?)\b"), ("Blazer", "Tailored Waistcoat")),
    (re.compile(r"\b(?:chaquetas?|cazadoras?|jackets?|harrington)\b"), ("Jacket",)),
    (re.compile(r"\b(?:abrigos?|gabardinas?|coats?|overcoats?)\b"), ("Coat",)),
    (
        re.compile(r"\b(?:chalecos?|vests?|gilets?|waistcoats?)\b"),
        ("Outdoor Waistcoat", "Tailored Waistcoat"),
    ),
    (re.compile(r"\b(?:sudaderas?|hoodies?|sweatshirts?)\b"), ("Hoodie", "Sweater")),
    (re.compile(r"\b(?:jerseis?|jersey|sweaters?|jumpers?)\b"), ("Sweater",)),
    (re.compile(r"\b(?:cardigans?)\b"), ("Cardigan",)),
    (re.compile(r"\b(?:polo\s+shirts?|polos?)\b"), ("Polo shirt",)),
    (re.compile(r"\b(?:camisetas?|t-?shirts?|tees?)\b"), ("T-shirt",)),
    (re.compile(r"\b(?:camisas?|shirts?)\b"), ("Shirt",)),
    (
        re.compile(r"\b(?:pantalon(?:es)?|trousers?|chinos?|vaqueros?|jeans?)\b"),
        ("Trousers",),
    ),
    (re.compile(r"\bcargos?\b"), ("Trousers",)),
    (re.compile(r"\b(?:bermudas?|shorts)\b"), ("Shorts",)),
    (re.compile(r"\b(?:mocasin(?:es)?|loafers?)\b"), ("Loafers",)),
    (re.compile(r"\b(?:mochilas?|backpacks?)\b"), ("Backpack",)),
    (
        re.compile(r"\b(?:bolsos?|tote(?:\s+bags?)?)\b"),
        ("Bag", "Cross-body bag", "Weekend/Gym bag"),
    ),
    (
        re.compile(r"\b(?:zuecos?|clogs?|mules?)\b"),
        ("Flat shoe", "Flat shoes", "Sandals", "Other shoe"),
    ),
    (re.compile(r"\b(?:zapatillas?|sneakers?|trainers?)\b"), ("Sneakers",)),
    (re.compile(r"\b(?:botas?|botines?|boots?|booties?)\b"), ("Boots", "Bootie")),
    (re.compile(r"\b(?:cinturon(?:es)?|belts?)\b"), ("Belt",)),
    (re.compile(r"\b(?:gorras?|caps?)\b"), ("Cap", "Cap/peaked")),
    (re.compile(r"\b(?:gorros?|beanies?)\b"), ("Beanie", "Hat/beanie")),
    (
        re.compile(r"\b(?:sombreros?|hats?)\b"),
        (
            "Hat/beanie",
            "Beanie",
            "Cap",
            "Cap/peaked",
            "Hat/brim",
            "Bucket hat",
            "Felt hat",
            "Straw hat",
        ),
    ),
    (re.compile(r"\b(?:corbatas?|ties?(?![- ]?(?:dye|waist|front|neck|back|strap|up)))\b"), ("Tie",)),
    (re.compile(r"\b(?:gafas(?:\s+de\s+sol)?|sunglasses)\b"), ("Sunglasses",)),
    (re.compile(r"\b(?:bufandas?|scarves?|scarf)\b"), ("Scarf",)),
)

_EXCLUSION_TYPE_RULES: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = (
    (
        re.compile(r"\b(?:chalecos?|vests?|gilets?|waistcoats?)\b"),
        ("Outdoor Waistcoat", "Tailored Waistcoat"),
    ),
    (re.compile(r"\b(?:sudaderas?|hoodies?)\b"), ("Hoodie",)),
    (re.compile(r"\b(?:americanas?|blazers?)\b"), ("Blazer",)),
    (re.compile(r"\b(?:trajes?|suits?)\b"), ("Blazer", "Tailored Waistcoat")),
    (re.compile(r"\b(?:corbatas?|ties?(?![- ]?(?:dye|waist|front|neck|back|strap|up)))\b"), ("Tie",)),
    (
        re.compile(r"\b(?:sombreros?|gorras?|gorros?|hats?|caps?|beanies?)\b"),
        (
            "Hat/beanie",
            "Beanie",
            "Cap",
            "Cap/peaked",
            "Hat/brim",
            "Bucket hat",
            "Felt hat",
            "Straw hat",
        ),
    ),
    (re.compile(r"\b(?:zapatillas?|sneakers?|trainers?)\b"), ("Sneakers",)),
    (re.compile(r"\b(?:botas?|botines?|boots?)\b"), ("Boots", "Bootie")),
    (re.compile(r"\b(?:faldas?|skirts?)\b"), ()),
)

_EXCLUSION_TERM_RULES: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = (
    (re.compile(r"\b(?:cuero|piel|leather)\b"), ("leather",)),
    (re.compile(r"\b(?:lana|wool)\b"), ("wool",)),
    (re.compile(r"\b(?:vaqueros?|jeans?|denim)\b"), ("jeans", "denim")),
    (
        re.compile(r"\b(?:logos?|logotipos?|branding|graficos?|prints?)\b"),
        ("logo", "print"),
    ),
    (
        re.compile(
            r"\b(?:camisetas?\s+del?\s+equipo|camisetas?\s+de\s+futbol|team\s+shirts?|football\s+shirts?|soccer\s+jerseys?)\b"
        ),
        ("football", "team"),
    ),
)

_LOGO_EXCLUSION_PATTERN = re.compile(
    r"\b(?:sin|no|without|avoid)\s+(?:large\s+|prominent\s+|llamativos?\s+|grandes?\s+|visibles?\s+)?"
    r"(?:logos?|logotipos?|branding)\b",
    re.IGNORECASE,
)

# Specific multi-word colour rules run before single-word fallbacks.
_COLOR_RULES: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = (
    (re.compile(r"\b(?:verde\s+oscuro|dark\s+green)\b"), ("Dark Green",)),
    (re.compile(r"\b(?:verde\s+claro|light\s+green)\b"), ("Light Green",)),
    (re.compile(r"\b(?:azul\s+marino|navy|dark\s+blue)\b"), ("Dark Blue",)),
    (re.compile(r"\b(?:azul\s+claro|pale\s+blue|light\s+blue)\b"), ("Light Blue",)),
    (re.compile(r"\b(?:gris\s+oscuro|charcoal|dark\s+gr[ae]y)\b"), ("Dark Grey",)),
    (re.compile(r"\b(?:gris\s+claro|light\s+gr[ae]y)\b"), ("Light Grey",)),
    (
        re.compile(r"\b(?:marron(?:es)?\s+oscuro|dark\s+brown)\b"),
        ("Yellowish Brown", "Dark Beige"),
    ),
    (re.compile(r"\b(?:beige\s+oscuro|dark\s+beige)\b"), ("Dark Beige",)),
    (re.compile(r"\b(?:beige\s+claro|light\s+beige)\b"), ("Light Beige",)),
    (re.compile(r"\b(?:rosa\s+claro|light\s+pink)\b"), ("Light Pink",)),
    (re.compile(r"\b(?:off[- ]?white|blanco\s+roto|crudo)\b"), ("Off White",)),
    (
        re.compile(r"\b(?:pastel(?:es)?)\b"),
        (
            "Light Pink",
            "Light Blue",
            "Light Green",
            "Light Beige",
            "Light Yellow",
            "Light Purple",
            "Light Turquoise",
        ),
    ),
    (re.compile(r"\b(?:negr[oa]s?|black)\b"), ("Black",)),
    (re.compile(r"\b(?:blanc[oa]s?|white)\b"), ("White", "Off White")),
    (re.compile(r"\b(?:gris(?:es)?|gr[ae]y)\b"), ("Grey", "Dark Grey", "Light Grey")),
    (re.compile(r"\b(?:azul(?:es)?|blue)\b"), ("Blue", "Dark Blue", "Light Blue")),
    (
        re.compile(r"\b(?:verdes?|green)\b"),
        ("Green", "Dark Green", "Light Green", "Greenish Khaki"),
    ),
    (re.compile(r"\b(?:roj[oa]s?|red)\b"), ("Red", "Dark Red", "Light Red")),
    (re.compile(r"\b(?:rosas?|pink)\b"), ("Pink", "Dark Pink", "Light Pink")),
    (
        re.compile(r"\b(?:beige|beis)\b"),
        ("Beige", "Dark Beige", "Light Beige", "Greyish Beige"),
    ),
    (re.compile(r"\b(?:marron(?:es)?|brown)\b"), ("Yellowish Brown", "Dark Beige")),
)

_MATERIAL_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:pana|corduroy)\b"), "corduroy"),
    (re.compile(r"\b(?:lino|linen)\b"), "linen"),
    (re.compile(r"\b(?:cuero|piel|leather)\b"), "leather"),
    (re.compile(r"\b(?:ante|suede)\b"), "suede"),
    (re.compile(r"\b(?:lana|merino|wool)\b"), "wool"),
    (re.compile(r"\b(?:denim|vaquer[oa]s?|jeans?)\b"), "denim"),
    (re.compile(r"\b(?:algodon|cotton)\b"), "cotton"),
    (re.compile(r"\b(?:sarga|twill)\b"), "twill"),
    (re.compile(r"\b(?:franela|flannel)\b"), "flannel"),
    (re.compile(r"\b(?:punto|knit(?:ted)?)\b"), "knit"),
    (re.compile(r"\b(?:seda|silk)\b"), "silk"),
    (re.compile(r"\b(?:saten|satin|raso)\b"), "satin"),
    (re.compile(r"\b(?:nailon|nylon)\b"), "nylon"),
    (re.compile(r"\b(?:popelin|poplin)\b"), "poplin"),
    (re.compile(r"\bcupro\b"), "cupro"),
    (re.compile(r"\b(?:terciopelo|velvet|velour)\b"), "velvet"),
    (re.compile(r"\b(?:cachemir|cashmere)\b"), "cashmere"),
    (re.compile(r"\b(?:lona|canvas)\b"), "canvas"),
    (re.compile(r"\b(?:forro\s+polar|fleece)\b"), "fleece"),
    (re.compile(r"\b(?:malla|rejilla|mesh)\b"), "mesh"),
    (re.compile(r"\b(?:poliester|polyester)\b"), "polyester"),
    (re.compile(r"\b(?:viscosa|viscose|rayon)\b"), "viscose"),
    (re.compile(r"\b(?:lyocell|tencel)\b"), "lyocell"),
    (re.compile(r"\bmodal\b"), "modal"),
    (re.compile(r"\b(?:canamo|hemp)\b"), "hemp"),
    (re.compile(r"\b(?:encaje|lace)\b"), "lace"),
    (re.compile(r"\b(?:ganchillo|crochet)\b"), "crochet"),
    (re.compile(r"\btweed\b"), "tweed"),
    (re.compile(r"\bmohair\b"), "mohair"),
    (re.compile(r"\balpaca\b"), "alpaca"),
    (re.compile(r"\bchambray\b"), "chambray"),
    (re.compile(r"\bseersucker\b"), "seersucker"),
    (re.compile(r"\b(?:borreguito|borrego|shearling)\b"), "shearling"),
    (re.compile(r"\bchiffon\b"), "chiffon"),
    (re.compile(r"\borganza\b"), "organza"),
    (re.compile(r"\b(?:elastano|spandex|elastane)\b"), "spandex"),
    (re.compile(r"\bgabardine\b"), "gabardine"),
    (re.compile(r"\b(?:bambu|bamboo)\b"), "bamboo"),
    (re.compile(r"\bramie\b"), "ramie"),
    (re.compile(r"\b(?:acrilico|acrylic)\b"), "acrylic"),
    (re.compile(r"\b(?:poliamida|polyamide)\b"), "polyamide"),
    (re.compile(r"\b(?:neopreno|neoprene)\b"), "neoprene"),
    (re.compile(r"\bterry\b"), "terry"),
    (re.compile(r"\b(?:brocado|brocade)\b"), "brocade"),
    (re.compile(r"\bangora\b"), "angora"),
    (re.compile(r"\b(?:caucho|goma|rubber)\b"), "rubber"),
    (re.compile(r"\b(?:batista|batiste)\b"), "batiste"),
)

_MATERIAL_TEXT_PATTERNS: dict[str, re.Pattern[str]] = {
    "corduroy": re.compile(r"\bcorduroy\b|\bcord\b", re.IGNORECASE),
    "linen": re.compile(r"\blinen\b", re.IGNORECASE),
    "leather": re.compile(r"\bleather\b|\bfaux leather\b", re.IGNORECASE),
    "suede": re.compile(r"\bsuede\b", re.IGNORECASE),
    "wool": re.compile(r"\bwool\b|\bmerino\b|\bcashmere\b", re.IGNORECASE),
    "denim": re.compile(r"\bdenim\b|\bjeans\b", re.IGNORECASE),
    "cotton": re.compile(r"\bcotton\b", re.IGNORECASE),
    "twill": re.compile(r"\btwill\b", re.IGNORECASE),
    "flannel": re.compile(r"\bflannel\b", re.IGNORECASE),
    "knit": re.compile(r"\bknit(?:ted)?\b|\bribbed\b", re.IGNORECASE),
    "silk": re.compile(r"\bsilk\b", re.IGNORECASE),
    "satin": re.compile(r"\bsatin\b", re.IGNORECASE),
    "nylon": re.compile(r"\bnylon\b", re.IGNORECASE),
    "poplin": re.compile(r"\bpoplin\b", re.IGNORECASE),
    "cupro": re.compile(r"\bcupro\b", re.IGNORECASE),
    "velvet": re.compile(r"\bvelvet\b|\bvelour\b", re.IGNORECASE),
    "cashmere": re.compile(r"\bcashmere\b", re.IGNORECASE),
    "canvas": re.compile(r"\bcanvas\b", re.IGNORECASE),
    "fleece": re.compile(r"\bfleece\b", re.IGNORECASE),
    "mesh": re.compile(r"\bmesh\b", re.IGNORECASE),
    "polyester": re.compile(r"\bpolyester\b", re.IGNORECASE),
    "viscose": re.compile(r"\bviscose\b|\brayon\b", re.IGNORECASE),
    "lyocell": re.compile(r"\blyocell\b|\btencel\b", re.IGNORECASE),
    "modal": re.compile(r"\bmodal\b", re.IGNORECASE),
    "hemp": re.compile(r"\bhemp\b", re.IGNORECASE),
    "lace": re.compile(r"\blace\b", re.IGNORECASE),
    "crochet": re.compile(r"\bcrochet\b", re.IGNORECASE),
    "tweed": re.compile(r"\btweed\b", re.IGNORECASE),
    "mohair": re.compile(r"\bmohair\b", re.IGNORECASE),
    "alpaca": re.compile(r"\balpaca\b", re.IGNORECASE),
    "chambray": re.compile(r"\bchambray\b", re.IGNORECASE),
    "seersucker": re.compile(r"\bseersucker\b", re.IGNORECASE),
    "shearling": re.compile(r"\bshearling\b", re.IGNORECASE),
    "chiffon": re.compile(r"\bchiffon\b", re.IGNORECASE),
    "organza": re.compile(r"\borganza\b", re.IGNORECASE),
    "spandex": re.compile(r"\bspandex\b|\belastane\b", re.IGNORECASE),
    "gabardine": re.compile(r"\bgabardine\b", re.IGNORECASE),
    "bamboo": re.compile(r"\bbamboo\b", re.IGNORECASE),
    "ramie": re.compile(r"\bramie\b", re.IGNORECASE),
    "acrylic": re.compile(r"\bacrylic\b", re.IGNORECASE),
    "polyamide": re.compile(r"\bpolyamide\b", re.IGNORECASE),
    "neoprene": re.compile(r"\bneoprene\b", re.IGNORECASE),
    "terry": re.compile(r"\bterry\b", re.IGNORECASE),
    "brocade": re.compile(r"\bbrocade\b", re.IGNORECASE),
    "angora": re.compile(r"\bangora\b", re.IGNORECASE),
    "rubber": re.compile(r"\brubber\b", re.IGNORECASE),
    "batiste": re.compile(r"\bbatiste\b", re.IGNORECASE),
}

_CONTRADICTION_STOPWORDS: frozenset[str] = frozenset(
    {
        "para",
        "pero",
        "como",
        "algo",
        "ropa",
        "look",
        "looks",
        "outfit",
        "outfits",
        "estilo",
        "rollo",
        "estetica",
        "moda",
        "prenda",
        "prendas",
        "conjunto",
        "conjuntos",
        "with",
        "without",
        "avoid",
        "skip",
        "that",
        "this",
        "what",
        "wear",
        "from",
        "sobre",
        "todo",
        "nada",
        "limite",
        "euros",
        "euro",
        "color",
        "colores",
        "corto",
        "corte",
        "tipo",
        "style",
        "vibe",
        "very",
        "more",
        "less",
        "also",
        "just",
        "some",
        "only",
        "clean",
        "smart",
        "casual",
        "dark",
        "light",
        "soft",
        "wide",
        "slim",
        "free",
        "size",
        "negro",
        "negra",
        "blanco",
        "blanca",
        "azul",
        "verde",
        "gris",
        "beige",
        "marron",
        "black",
        "white",
        "blue",
        "green",
        "grey",
        "gray",
        "brown",
        "cuello",
        "largo",
        "larga",
    }
)

_COLOR_NEIGHBORS: dict[str, tuple[str, ...]] = {
    "Dark Green": ("Green", "Greenish Khaki", "Other Green"),
    "Green": ("Dark Green", "Greenish Khaki", "Light Green"),
    "Light Green": ("Green", "Greenish Khaki"),
    "Light Grey": ("Grey", "Off White"),
    "Grey": ("Light Grey", "Dark Grey"),
    "Dark Grey": ("Grey", "Black"),
    "Dark Blue": ("Blue", "Other Blue"),
    "Blue": ("Dark Blue", "Light Blue"),
    "Light Blue": ("Blue", "Off White"),
    "Yellowish Brown": ("Dark Beige", "Beige", "Dark Orange"),
    "Dark Beige": ("Yellowish Brown", "Beige", "Greyish Beige"),
    "Beige": ("Light Beige", "Dark Beige", "Off White", "Greyish Beige"),
    "Light Beige": ("Beige", "Off White"),
    "White": ("Off White",),
    "Off White": ("White", "Light Beige"),
    "Dark Red": ("Red", "Other Red"),
    "Red": ("Dark Red", "Light Red"),
    "Light Pink": ("Pink", "Off White"),
    "Pink": ("Light Pink", "Dark Pink"),
}

_LOGO_APPEARANCES = frozenset({"Front print", "Placement print", "All over pattern"})
_LOGO_TEXT_PATTERN = re.compile(
    r"\b(?:logo|text\s+print|printed\s+motif|slogan)\b", re.IGNORECASE
)


@dataclass(frozen=True, slots=True)
class PriceConstraint:
    """Explicit monetary budget bounds extracted from a user request."""

    max_eur: float | None = None
    min_eur: float | None = None
    currency: str = "EUR"


@dataclass(frozen=True, slots=True)
class QueryConstraints:
    """Structured explicit requirements and exclusions parsed from a query."""

    price: PriceConstraint | None = None
    required_types: tuple[str, ...] = ()
    required_colors: tuple[str, ...] = ()
    excluded_types: tuple[str, ...] = ()
    excluded_terms: tuple[str, ...] = ()
    no_prominent_logos: bool = False
    required_materials: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class FilterAudit:
    """Per-product deterministic constraint evaluation outcome."""

    checked: int
    satisfied: int
    violations: tuple[str, ...]
    unchecked: tuple[str, ...]


def _fold_ascii(text: str) -> str:
    normalized = _UNICODE_HYPHENS_RE.sub("-", text)
    decomposed = unicodedata.normalize("NFKD", normalized.casefold())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _strip_negated_clauses(text: str) -> str:
    stripped = _NEGATION_SCOPE.sub(" ", text)
    return _POSTFIX_FREE_RE.sub(" ", stripped)


def _cargo_modifies_other_garment(type_text: str, start: int, end: int) -> bool:
    before_tokens = re.findall(r"[a-z0-9]+", type_text[:start])[-2:]
    after_tokens = re.findall(r"[a-z0-9]+", type_text[end:])[:2]
    # Spanish modifier order: "falda cargo", "bolsillos cargo".
    if before_tokens and before_tokens[-1] in _CARGO_OTHER_GARMENTS:
        return True
    if len(before_tokens) == 2 and before_tokens[-2] in _CARGO_OTHER_GARMENTS and before_tokens[-1] in {
        "de",
        "con",
    }:
        return False
    # English modifier order with up to 1 intervening adjective: "cargo maxi skirt", "cargo jacket".
    return any(tok in _CARGO_OTHER_GARMENTS for tok in after_tokens)


def _extract_bound(text: str, patterns: tuple[re.Pattern[str], ...]) -> float | None:
    for pattern in patterns:
        match = pattern.search(text)
        if match is not None:
            return float(match.group(1).replace(",", "."))
    return None


def extract_constraints(query: str) -> QueryConstraints:
    """Parse explicit price bounds, garment types, colours, and exclusions."""

    folded = _fold_ascii(query)
    range_match = _RANGE_PRICE_PATTERN.search(folded)
    range_min: float | None = None
    range_max: float | None = None
    if range_match is not None:
        left_val = float(range_match.group(1).replace(",", "."))
        right_val = float(range_match.group(2).replace(",", "."))
        if left_val <= right_val:
            range_min = left_val
            range_max = right_val
    max_price = range_max if range_max is not None else _extract_bound(folded, _MAX_PRICE_PATTERNS)
    # Prevent "more than" inside a maximum phrase from becoming a minimum.
    max_spans = [
        match.span()
        for pattern in _MAX_PRICE_PATTERNS
        for match in pattern.finditer(folded)
    ]
    min_text = list(folded)
    for start, end in max_spans:
        min_text[start:end] = " " * (end - start)
    min_price = (
        range_min
        if range_min is not None
        else _extract_bound("".join(min_text), _MIN_PRICE_PATTERNS)
    )
    price = (
        PriceConstraint(max_eur=max_price, min_eur=min_price)
        if max_price is not None or min_price is not None
        else None
    )

    excluded_types: list[str] = []
    excluded_terms: list[str] = []
    for neg_match in _NEGATION_SCOPE.finditer(folded):
        clause = neg_match.group(1)
        clause_has_excl_type = False
        for pattern, types in _EXCLUSION_TYPE_RULES:
            if pattern.search(clause):
                excluded_types.extend(types)
                clause_has_excl_type = True
        for pattern, terms in _EXCLUSION_TERM_RULES:
            if pattern.search(clause):
                excluded_terms.extend(terms)
        for pattern, material in _MATERIAL_RULES:
            mat_match = pattern.search(clause)
            if mat_match is None:
                continue
            if clause_has_excl_type and re.search(
                rf"\b(?:de|en|in)\s+{re.escape(mat_match.group(0))}\b", clause
            ):
                continue
            excluded_terms.append(material)
    after_neg_scope = _NEGATION_SCOPE.sub(" ", folded)
    for free_match in _POSTFIX_FREE_RE.finditer(after_neg_scope):
        stem = free_match.group(1)
        for pattern, terms in _EXCLUSION_TERM_RULES:
            if pattern.search(stem):
                excluded_terms.extend(terms)
        for pattern, material in _MATERIAL_RULES:
            if pattern.search(stem):
                excluded_terms.append(material)

    no_logos = bool(_LOGO_EXCLUSION_PATTERN.search(folded))
    positive_text = _strip_negated_clauses(folded)

    # Cultural Americana is an aesthetic, while Spanish "americana" is a blazer.
    type_text = re.sub(
        r"\b(?:japanese americana|vintage(?:\s+denim)?\s+americana|"
        r"(?:classic|heritage|retro|modern|western) americana|"
        r"americana\s+(?:style|workwear|aesthetic|menswear|heritage|look|fashion|inspired))\b",
        " ",
        positive_text,
    )
    required_types: list[str] = []
    type_spans: list[tuple[int, int]] = []
    for pattern, types in _TYPE_RULES:
        for match in pattern.finditer(type_text):
            start, end = match.span()
            if any(
                start < prev_end and end > prev_start
                for prev_start, prev_end in type_spans
            ):
                continue
            if types == ("Trousers",) and "cargo" in match.group(0) and _cargo_modifies_other_garment(type_text, start, end):
                continue
            type_spans.append((start, end))
            required_types.extend(types)

    required_colors: list[str] = []
    covered_spans: list[tuple[int, int]] = []
    for pattern, colors in _COLOR_RULES:
        for match in pattern.finditer(positive_text):
            start, end = match.span()
            if any(
                start < prev_end and end > prev_start
                for prev_start, prev_end in covered_spans
            ):
                continue
            covered_spans.append((start, end))
            required_colors.extend(colors)

    required_materials: list[str] = []
    for pattern, material in _MATERIAL_RULES:
        if pattern.search(positive_text):
            required_materials.append(material)

    excluded_type_set = set(excluded_types)
    dedup_required_types = tuple(
        item for item in dict.fromkeys(required_types) if item not in excluded_type_set
    )
    return QueryConstraints(
        price=price,
        required_types=dedup_required_types,
        required_colors=tuple(dict.fromkeys(required_colors)),
        excluded_types=tuple(dict.fromkeys(excluded_types)),
        excluded_terms=tuple(dict.fromkeys(excluded_terms)),
        no_prominent_logos=no_logos,
        required_materials=tuple(dict.fromkeys(required_materials)),
    )


def detect_direct_query_contradictions(query: str) -> tuple[str, ...]:
    """Detect explicit self-contradictions before positive/negative pruning drops them."""

    folded = _fold_ascii(query)
    neg_clauses = [m.group(1) for m in _NEGATION_SCOPE.finditer(folded)]
    after_neg_scope = _NEGATION_SCOPE.sub(" ", folded)
    for free_match in _POSTFIX_FREE_RE.finditer(after_neg_scope):
        stem = free_match.group(1)
        if any(p.search(stem) for p, _ in _MATERIAL_RULES) or any(
            p.search(stem) for p, _ in _EXCLUSION_TERM_RULES
        ):
            neg_clauses.append(stem)
    if not neg_clauses:
        return ()

    excluded_types: set[str] = set()
    excluded_materials: set[str] = set()
    excluded_terms: set[str] = set()
    for clause in neg_clauses:
        for pattern, types in _EXCLUSION_TYPE_RULES:
            if pattern.search(clause):
                excluded_types.update(types)
        for pattern, terms in _EXCLUSION_TERM_RULES:
            if pattern.search(clause):
                excluded_terms.update(terms)
        for pattern, material in _MATERIAL_RULES:
            if pattern.search(clause):
                excluded_materials.add(material)

    positive_text = _strip_negated_clauses(folded)
    type_text = re.sub(
        r"\b(?:japanese americana|vintage(?:\s+denim)?\s+americana|"
        r"(?:classic|heritage|retro|modern|western) americana|"
        r"americana\s+(?:style|workwear|aesthetic|menswear|heritage|look|fashion|inspired))\b",
        " ",
        positive_text,
    )
    positive_types: set[str] = set()
    type_spans: list[tuple[int, int]] = []
    has_three_piece_suit = _THREE_PIECE_SUIT_RE.search(positive_text) is not None
    for pattern, types in _TYPE_RULES:
        for match in pattern.finditer(type_text):
            start, end = match.span()
            if any(
                start < prev_end and end > prev_start
                for prev_start, prev_end in type_spans
            ):
                continue
            if types == ("Trousers",) and "cargo" in match.group(0) and _cargo_modifies_other_garment(type_text, start, end):
                continue
            type_spans.append((start, end))
            if types == ("Blazer", "Tailored Waistcoat") and not has_three_piece_suit:
                # A standard two-piece suit does not mandate a waistcoat unless specified.
                positive_types.add("Blazer")
            else:
                positive_types.update(types)

    positive_materials: set[str] = {
        material for pattern, material in _MATERIAL_RULES if pattern.search(positive_text)
    }

    contradictions: set[str] = set()
    for cat in positive_types & excluded_types:
        contradictions.add(f"category:{cat}")
    for mat in positive_materials & (excluded_materials | excluded_terms):
        contradictions.add(f"material:{mat}")
    if "denim" in positive_materials and "jeans" in excluded_terms:
        contradictions.add("material:denim")

    pos_words = {
        tok
        for tok in re.findall(r"[a-z]{4,}", positive_text)
        if tok not in _CONTRADICTION_STOPWORDS
    }
    neg_words = {
        tok
        for clause in neg_clauses
        for tok in re.findall(r"[a-z]{4,}", clause)
        if tok not in _CONTRADICTION_STOPWORDS
    }
    for tok in pos_words & neg_words:
        # Ignore sleeve/fit qualifiers like "manga larga sin manga corta".
        if tok in {"manga", "mangas", "sleeve", "sleeves"}:
            continue
        contradictions.add(f"lexical:{tok}")

    return tuple(sorted(contradictions))


def expand_color_family(colors: Sequence[str]) -> tuple[str, ...]:
    """Expand exact commercial colours to close perceptual neighbours."""

    expanded = list(colors)
    for color in colors:
        expanded.extend(_COLOR_NEIGHBORS.get(color, ()))
    return tuple(dict.fromkeys(expanded))


def _matches_color(product: Mapping[str, Any], allowed_colors: Sequence[str]) -> bool:
    colour_group = str(product.get("colour_group_name") or "")
    master_colour = str(product.get("perceived_colour_master_name") or "")
    return colour_group in allowed_colors or (
        "Yellowish Brown" in allowed_colors and master_colour == "Brown"
    )


def _matches_materials(product: Mapping[str, Any], materials: Sequence[str]) -> bool:
    if not materials:
        return True
    blob = " ".join(
        str(product.get(field) or "")
        for field in (
            "product_name",
            "graphical_appearance_name",
            "detail_description",
        )
    )
    return all(
        (pattern := _MATERIAL_TEXT_PATTERNS.get(mat)) is not None
        and pattern.search(blob) is not None
        for mat in materials
    )


def evaluate_product_constraints(
    product: Mapping[str, Any],
    constraints: QueryConstraints,
    *,
    check_required: bool = False,
    allow_color_family: bool = False,
) -> FilterAudit:
    """Audit one product record against parsed constraints without inventing missing fields."""

    checked = 0
    satisfied = 0
    violations: list[str] = []
    unchecked: list[str] = []

    if constraints.price is not None:
        raw_price = product.get("price_eur")
        if constraints.price.max_eur is not None:
            if isinstance(raw_price, (int, float)) and not isinstance(raw_price, bool):
                checked += 1
                if float(raw_price) <= constraints.price.max_eur:
                    satisfied += 1
                else:
                    violations.append(
                        f"price_eur={raw_price:.2f}>max_{constraints.price.max_eur:.2f}"
                    )
            else:
                unchecked.append("price_max_eur")
        if constraints.price.min_eur is not None:
            if isinstance(raw_price, (int, float)) and not isinstance(raw_price, bool):
                checked += 1
                if float(raw_price) >= constraints.price.min_eur:
                    satisfied += 1
                else:
                    violations.append(
                        f"price_eur={raw_price:.2f}<min_{constraints.price.min_eur:.2f}"
                    )
            else:
                unchecked.append("price_min_eur")

    product_type = str(product.get("product_type_name") or "")
    colour_group = str(product.get("colour_group_name") or "")
    appearance = str(product.get("graphical_appearance_name") or "")
    text_blob = " ".join(
        str(product.get(field) or "")
        for field in ("product_name", "product_type_name", "detail_description")
    ).casefold()

    if constraints.excluded_types:
        checked += 1
        if product_type in constraints.excluded_types:
            violations.append(f"excluded_type:{product_type}")
        else:
            satisfied += 1

    if constraints.excluded_terms:
        checked += 1
        hit_terms = [
            term
            for term in constraints.excluded_terms
            if re.search(rf"\b{re.escape(term)}\b", text_blob)
        ]
        if hit_terms:
            violations.append(f"excluded_term:{','.join(hit_terms)}")
        else:
            satisfied += 1

    if constraints.no_prominent_logos:
        checked += 1
        if appearance in _LOGO_APPEARANCES or _LOGO_TEXT_PATTERN.search(text_blob):
            violations.append(f"prominent_logo_or_print:{appearance or 'text'}")
        else:
            satisfied += 1

    if check_required and constraints.required_types:
        checked += 1
        if product_type in constraints.required_types:
            satisfied += 1
        else:
            violations.append(f"required_type_mismatch:{product_type}")

    if check_required and constraints.required_colors:
        checked += 1
        allowed_colors = (
            expand_color_family(constraints.required_colors)
            if allow_color_family
            else constraints.required_colors
        )
        if _matches_color(product, allowed_colors):
            satisfied += 1
        else:
            violations.append(f"required_color_mismatch:{colour_group}")

    if check_required and constraints.required_materials:
        checked += 1
        if _matches_materials(product, constraints.required_materials):
            satisfied += 1
        else:
            violations.append(
                f"required_material_mismatch:{','.join(constraints.required_materials)}"
            )

    return FilterAudit(
        checked=checked,
        satisfied=satisfied,
        violations=tuple(violations),
        unchecked=tuple(unchecked),
    )


def build_exclusion_mask(
    products: Sequence[Mapping[str, Any]],
    constraints: QueryConstraints,
    *,
    enforce_required_types: bool = False,
    enforce_required_colors: bool = False,
) -> NDArray[np.bool_]:
    """Return a boolean eligibility mask enforcing exclusions and optional positive filters."""

    mask = np.ones(len(products), dtype=bool)
    for index, product in enumerate(products):
        audit = evaluate_product_constraints(
            product,
            constraints,
            check_required=False,
        )
        if audit.violations:
            mask[index] = False
            continue
        if (
            enforce_required_types
            and constraints.required_types
            and str(product.get("product_type_name") or "")
            not in constraints.required_types
        ):
            mask[index] = False
            continue
        if (
            enforce_required_colors
            and constraints.required_colors
            and not _matches_color(product, constraints.required_colors)
        ):
            mask[index] = False
    return mask


def build_tiered_eligibility_mask(
    products: Sequence[Mapping[str, Any]],
    constraints: QueryConstraints,
    *,
    enforce_required_types: bool = False,
    enforce_required_colors: bool = False,
    enforce_required_materials: bool = False,
) -> tuple[NDArray[np.bool_], str]:
    """Preserve materials before relaxing strict colour sub-codes into colour families."""

    base_mask = build_exclusion_mask(
        products,
        constraints,
        enforce_required_types=enforce_required_types,
        enforce_required_colors=False,
    )
    use_colors = enforce_required_colors and bool(constraints.required_colors)
    use_materials = enforce_required_materials and bool(constraints.required_materials)
    if not use_colors and not use_materials:
        return base_mask, "exact"

    material_mask = (
        np.array(
            [
                _matches_materials(product, constraints.required_materials)
                for product in products
            ],
            dtype=bool,
        )
        if use_materials
        else np.ones(len(products), dtype=bool)
    )
    exact_color_mask = (
        np.array(
            [
                _matches_color(product, constraints.required_colors)
                for product in products
            ],
            dtype=bool,
        )
        if use_colors
        else np.ones(len(products), dtype=bool)
    )

    exact = base_mask & material_mask & exact_color_mask
    if bool(exact.any()):
        return exact, "exact"

    if use_colors:
        family = expand_color_family(constraints.required_colors)
        family_mask = np.array(
            [_matches_color(product, family) for product in products], dtype=bool
        )
        relaxed = base_mask & material_mask & family_mask
        if bool(relaxed.any()):
            return relaxed, "color_family_relaxed"

    if use_materials:
        material_only = base_mask & material_mask
        if bool(material_only.any()):
            return material_only, "material_preserved"

    if use_colors:
        family = expand_color_family(constraints.required_colors)
        color_only = base_mask & np.array(
            [_matches_color(product, family) for product in products], dtype=bool
        )
        if bool(color_only.any()):
            return color_only, "color_family_only"

    return base_mask, "base_only"
