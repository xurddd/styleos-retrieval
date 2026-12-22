"""Pre-production serving guardrails and eval provenance helpers for StyleOS Expander v2."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from styleos.bonsai_expansion import strip_empty_thinking_wrapper
from styleos.expander.contract import (
    _NEGATIVE_CLAUSE,
    _ROLE_BY_CATEGORY,
    ExpanderDecision,
    GroundingState,
    _category_noun_present,
    _category_nouns,
    _concept_aliases,
    _free_form_category_matches,
    _positive_material_contains,
    _positive_text_contains,
    sanitize_unrequested_required_materials,
    validate_decision_against_query,
)
from styleos.retrieval.constraints import (
    QueryConstraints,
    detect_direct_query_contradictions,
    extract_constraints,
)

REPO_ROOT: Path = Path(__file__).resolve().parents[3]
DEFAULT_V2_PROMPT_PATH: Path = REPO_ROOT / "prompts" / "expander_v2_system.txt"

_PLACEHOLDER_VALUES: frozenset[str] = frozenset(
    {"open", "any", "all", "none", "n/a", "free-form"}
)
_BLOCKING_ANOMALIES: frozenset[str] = frozenset(
    {
        "truncated_length",
        "repetition_loop",
        "empty_output",
        "invalid_json",
        "invalid_envelope",
    }
)
_NEGATED_BUDGET_RE = re.compile(
    r"\b(?:sin\s+limite\s+de\s+(?:euros?|precio|presupuesto)|"
    r"no\s+(?:budget|price)\s+limit|unlimited\s+budget|any\s+price)\b",
    re.IGNORECASE,
)
_PRICE_CUE_RE = re.compile(
    r"(?:[€$£]\s*\d+|\d+\s*(?:€|eur|euros?|usd|dollars?|gbp|pounds?)\b|"
    r"\b(?:under|below|up\s+to|over|above|from|menos\s+de|hasta|desde|"
    r"tope(?:\s+de)?|max(?:imo|imum)?|min(?:imo|imum)?)\s*(?:€|\$|£)?\s*\d+)",
    re.IGNORECASE,
)
_QUERY_NEGATIVE_SPAN_RE = re.compile(
    r"\b(?:"
    r"sin|nada\s+de|libre\s+de|tampoco(?:\s+de)?|ni(?:\s+de)?|"
    r"quitar(?:me)?|quitame|elimina(?:r)?|descarta(?:r)?|fuera|"
    r"evitar|evita|evitando|no\s+quiero|no\s+busco|no\s+llevar|no\s+me\s+pongas|"
    r"no\s+me\s+gusta|odio|prefiero\s+sin|en\s+vez\s+de|en\s+lugar\s+de|"
    r"without|avoid(?:ing)?|skip|excluding|exclude|free\s+of|neither|nor|"
    r"don'?t\s+want|do\s+not\s+want|don'?t\s+like|do\s+not\s+like|don'?t\s+wear|"
    r"not\s+(?:in\s+)?(?:a|an)(?=\s+(?:suit|blazer|jacket|tie|coat|vest|waistcoat)\b)|"
    r"not\s+wearing|instead\s+of|rather\s+than|"
    r"drop(?:\s+the)?|remove(?:\s+the)?|ditch(?:\s+the)?|hold\s+the|other\s+than|no"
    r")\b\s+"
    r"((?:(?!\b(?:pero|but|aunque|although|however|excepto|salvo|except)\b)[^.;!?\n])+)",
    re.IGNORECASE,
)
_TRAILING_DANGLING_WORDS: frozenset[str] = frozenset(
    {
        "and",
        "or",
        "with",
        "featuring",
        "plus",
        "but",
        "in",
        "for",
        "of",
        "y",
        "con",
        "de",
    }
)
_LOOKUP_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "of", "in", "on", "for", "and", "or", "by", "to", "with", "at", "from",
        "de", "del", "la", "el", "los", "las", "un", "una", "en", "para", "con", "y", "por",
        "clothing", "clothes", "style", "outfit", "outfits", "fashion", "wear", "wearing",
        "look", "looks", "wardrobe", "brand", "signature", "mens", "men", "menswear", "hombre",
        "women", "womens", "womenswear", "mujer", "members", "member", "elements", "pieces",
        "piece", "evidence", "tour", "stage", "aesthetic", "estetica", "estilo", "rollo",
        "inspired", "inspirado", "inspirada", "band", "microtrend", "garment", "garments",
        "attire", "ropa", "conjunto", "vestido", "dress", "street", "modern", "vintage",
    }
)
_SUBJECT_CUT_RE = re.compile(
    r"\s+(?:with|over|under|paired\s+with|layered\s+(?:over|under)|worn\s+with|"
    r"styled\s+with|trimmed\s+with|lined\s+in|featuring|suitable\s+for|ideal\s+for|"
    r"designed\s+for|for|in|that)\b|[,;]",
    re.IGNORECASE,
)
_UNICODE_HYPHENS_RE = re.compile(r"[\u2010-\u2015\u2212\ufe58\ufe63\uff0d]")
_NON_GARMENT_MODIFIERS: frozenset[str] = frozenset(
    {
        "black", "white", "grey", "gray", "blue", "navy", "red", "green", "olive",
        "beige", "brown", "tan", "camel", "cream", "ecru", "ivory", "pink", "purple",
        "yellow", "orange", "gold", "silver", "dark", "light", "pale", "charcoal",
        "linen", "cotton", "wool", "silk", "satin", "velvet", "denim", "leather",
        "suede", "cashmere", "mohair", "nylon", "polyester", "poplin", "corduroy",
        "twill", "flannel", "canvas", "mesh", "lace", "knit", "jersey", "viscose",
        "lyocell", "tencel", "hemp", "fleece", "crochet", "brocade", "angora", "rubber",
        "batiste", "cupro", "alpaca", "modal",
        "cropped", "oversized", "relaxed", "boxy", "slim", "wide", "straight",
        "tapered", "pleated", "ribbed", "woven", "braided", "sculpted", "draped",
        "tiered", "quilted", "tailored", "structured", "smart", "casual", "minimal",
        "modern", "classic", "vintage", "heavy", "lightweight", "long", "short",
        "mini", "midi", "maxi", "sleeve", "sleeved", "collar", "neck", "high", "low",
        "flat", "round", "front", "back", "zip", "button", "zipper", "loose",
        "fitted", "soft", "clean", "retro", "sheer", "chunky", "beaded",
        "negro", "negra", "blanco", "blanca", "gris", "azul", "verde", "rojo", "roja",
        "marron", "rosa", "lino", "algodon", "lana", "seda", "pana", "cuero",
        "ante", "lona", "malla", "punto", "corto", "corta", "largo", "larga",
        "ancho", "ancha", "holgado", "holgada", "recto", "recta",
    }
)
_HEAD_IGNORE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bcap[- ]sleeves?\b", re.IGNORECASE),
    re.compile(r"\b(?:short|long|three[- ]quarter|half)[- ]sleeved?\b", re.IGNORECASE),
    re.compile(r"\b(?:high|low|mid|flat)[- ]?tops?\b|\btop[- ]?stitch(?:ed|ing)?\b", re.IGNORECASE),
    re.compile(r"\bbelt[- ]loops?\b", re.IGNORECASE),
    re.compile(r"\bbelted\b", re.IGNORECASE),
    re.compile(r"\btie[- ]?(?:waist|front|dye|neck|back|strap|up)\b", re.IGNORECASE),
    re.compile(r"\bring[- ]spun\b|\b(?:key|d|o)[- ]?rings?\b", re.IGNORECASE),
    re.compile(r"\bshirt[- ](?:collar|tail|dress)\b", re.IGNORECASE),
    re.compile(r"\bvest[- ]top\b", re.IGNORECASE),
    re.compile(r"\bbaggy\b", re.IGNORECASE),
)
# Order matters: compound patterns checked and matched by right-most span end.
_HEAD_NOUN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("headwear", re.compile(r"\b(?:watch\s+caps?|baseball\s+caps?|peaked\s+caps?|dad\s+caps?|bucket\s+hats?|felt\s+hats?|straw\s+hats?|knit\s+hats?|beanies?|caps?|hats?)\b", re.IGNORECASE)),
    ("polo", re.compile(r"\bpolo\s+shirts?\b|\bpolos?\b", re.IGNORECASE)),
    ("tshirt", re.compile(r"\b(?:t[- ]?shirts?|tees?)\b", re.IGNORECASE)),
    ("hoodie", re.compile(r"\b(?:hoodies?|sweatshirts?)\b", re.IGNORECASE)),
    ("overshirt", re.compile(r"\b(?:overshirts?|shackets?)\b", re.IGNORECASE)),
    ("top", re.compile(r"\b(?:crop\s+tops?|tank\s+tops?|vest\s+tops?|shell\s+tops?|jersey\s+tops?|mesh\s+tops?|long[- ]?sleeve\s+tops?|short[- ]?sleeve\s+tops?|sleeveless\s+tops?|tops?)\b", re.IGNORECASE)),
    ("backpack", re.compile(r"\b(?:backpacks?|rucksacks?)\b", re.IGNORECASE)),
    ("bag", re.compile(r"\b(?:tote\s+bags?|cross[- ]?body\s+bags?|shoulder\s+bags?|messenger\s+bags?|duffel\s+bags?|gym\s+bags?|weekend\s+bags?|clutches|clutch|bags?|totes?)\b", re.IGNORECASE)),
    ("blazer", re.compile(r"\b(?:suit\s+jackets?|tailored\s+jackets?|sports?\s+coats?|sport\s+jackets?|blazers?)\b", re.IGNORECASE)),
    (
        "outdoor_waistcoat",
        re.compile(
            r"\bgilets?\b"
            r"|\b(?:quilted|padded|puffer|down[- ]filled|insulated|fleece|outdoor|utility|liner|sleeveless)"
            r"(?:[\s-]+(?:or|and|[a-z]+)){0,4}\s+(?:waistcoats?|vests?|gilets?)\b"
            r"|\bdown\s+(?:vests?|gilets?)\b",
            re.IGNORECASE,
        ),
    ),
    ("waistcoat", re.compile(r"\b(?:waistcoats?|gilets?|vests?)\b", re.IGNORECASE)),
    ("coat", re.compile(r"\b(?:trench\s+coats?|overcoats?|parkas?|coats?|liners?)\b", re.IGNORECASE)),
    ("jacket", re.compile(r"\b(?:jackets?|bombers?|anoraks?|blousons?)\b", re.IGNORECASE)),
    ("cardigan", re.compile(r"\bcardigans?\b", re.IGNORECASE)),
    ("sweater", re.compile(r"\b(?:(?:sweater|knitted|knit)\s+vests?|sweaters?|jumpers?|knitwear|pullovers?|turtlenecks?|knits?)\b", re.IGNORECASE)),
    ("shirt", re.compile(r"\b(?:dress\s+shirts?|oxford\s+shirts?|button[- ]?down\s+shirts?|camp[- ]?collar\s+shirts?|shirts?|blouses?)\b", re.IGNORECASE)),
    ("jeans", re.compile(r"\b(?:jeans?|denim\s+pants?)\b", re.IGNORECASE)),
    ("trousers", re.compile(r"\b(?:trousers?|pants?|chinos?|slacks?|culottes?|joggers?)\b", re.IGNORECASE)),
    ("shorts", re.compile(r"\b(?:bermuda\s+shorts|bermudas?|shorts)\b", re.IGNORECASE)),
    ("skirt", re.compile(r"\bskirts?\b", re.IGNORECASE)),
    ("dress", re.compile(r"\bdress(?:es)?\b", re.IGNORECASE)),
    ("sneakers", re.compile(r"\b(?:sneakers?|trainers?|runners?)\b", re.IGNORECASE)),
    ("loafers", re.compile(r"\b(?:loafers?|moccasins?|boat\s+shoes?|deck\s+shoes?)\b", re.IGNORECASE)),
    ("boots", re.compile(r"\b(?:chelsea\s+boots?|booties?|boots?)\b", re.IGNORECASE)),
    ("sandals", re.compile(r"\b(?:sandals?|slides?|flip[- ]?flops?)\b", re.IGNORECASE)),
    ("flat_shoe", re.compile(r"\b(?:mules?|clogs?|ballet\s+flats?|derbies|derby|brogues?|oxford\s+shoes?)\b", re.IGNORECASE)),
    ("footwear_generic", re.compile(r"\bshoes?\b", re.IGNORECASE)),
    ("tie", re.compile(r"\b(?:neckties?|bow\s+ties?|ties?)\b", re.IGNORECASE)),
    ("belt", re.compile(r"\bbelts?\b", re.IGNORECASE)),
    ("watch", re.compile(r"\b(?:wristwatches?|watches?|watch)\b", re.IGNORECASE)),
    ("ring", re.compile(r"\brings?\b", re.IGNORECASE)),
    ("necklace", re.compile(r"\b(?:necklaces?|pendants?|chains?)\b", re.IGNORECASE)),
    ("bracelet", re.compile(r"\b(?:bracelets?|bangles?)\b", re.IGNORECASE)),
    ("earring", re.compile(r"\bearrings?\b", re.IGNORECASE)),
    ("sunglasses", re.compile(r"\b(?:sunglasses|aviators?|wayfarers?)\b", re.IGNORECASE)),
    ("eyeglasses", re.compile(r"\b(?:eyeglasses|glasses)\b", re.IGNORECASE)),
    ("scarf", re.compile(r"\b(?:scarves?|scarf)\b", re.IGNORECASE)),
    ("gloves", re.compile(r"\bgloves?\b", re.IGNORECASE)),
    ("wallet", re.compile(r"\b(?:wallets?|cardholders?)\b", re.IGNORECASE)),
    ("socks", re.compile(r"\bsocks?\b", re.IGNORECASE)),
)
_FAMILY_TARGET_CATEGORIES: dict[str, tuple[str, ...]] = {
    "headwear": ("Cap", "Cap/peaked", "Beanie", "Hat/beanie", "Bucket hat", "Felt hat", "Straw hat", "Hat/brim"),
    "polo": ("Polo shirt", "Top"),
    "tshirt": ("T-shirt", "Top", "Vest top"),
    "hoodie": ("Hoodie", "Sweater"),
    "overshirt": ("Overshirt", "Shirt", "Jacket"),
    "top": ("Top", "T-shirt", "Shirt", "Vest top"),
    "backpack": ("Backpack", "Bag"),
    "bag": ("Bag", "Cross-body bag", "Weekend/Gym bag", "Frame Clutch", "Backpack"),
    "blazer": ("Blazer", "Jacket"),
    "outdoor_waistcoat": ("Outdoor Waistcoat", "Jacket"),
    "waistcoat": ("Tailored Waistcoat", "Outdoor Waistcoat"),
    "coat": ("Coat", "Quilted Liner Coat", "Shell Parka", "Jacket"),
    "jacket": ("Jacket", "Coat", "Overshirt"),
    "cardigan": ("Cardigan", "Sweater"),
    "sweater": ("Sweater", "Cardigan"),
    "shirt": ("Shirt", "Overshirt", "Polo shirt"),
    "jeans": ("Jeans", "Trousers"),
    "trousers": ("Trousers", "Chinos", "Cargo Pant", "Pleated Culotte"),
    "shorts": ("Shorts",),
    "skirt": ("Skirt", "Wrap Midi Skirt"),
    "dress": ("Dress",),
    "sneakers": ("Sneakers", "Trail Runner", "Other shoe"),
    "loafers": ("Loafers", "Flat shoe", "Flat shoes", "Other shoe"),
    "boots": ("Boots", "Bootie"),
    "sandals": ("Sandals", "Flip flop", "Slippers", "Woven Mule"),
    "flat_shoe": ("Flat shoe", "Flat shoes", "Loafers", "Woven Mule", "Mesh Ballet Flat", "Other shoe"),
    "footwear_generic": ("Flat shoe", "Flat shoes", "Other shoe", "Loafers", "Sneakers", "Boots", "Sandals"),
    "tie": ("Tie",),
    "belt": ("Belt",),
    "watch": ("Watch",),
    "ring": ("Ring",),
    "necklace": ("Necklace",),
    "bracelet": ("Bracelet",),
    "earring": ("Earring",),
    "sunglasses": ("Sunglasses",),
    "eyeglasses": ("Eyeglasses",),
    "scarf": ("Scarf",),
    "gloves": ("Gloves",),
    "wallet": ("Wallet",),
    "socks": ("Socks",),
}
_FAMILY_COMPATIBILITY: dict[str, frozenset[str]] = {
    "headwear": frozenset({"headwear"}),
    "polo": frozenset({"polo", "shirt", "tshirt", "top"}),
    "tshirt": frozenset({"tshirt", "polo", "top"}),
    "hoodie": frozenset({"hoodie", "sweater", "cardigan", "top"}),
    "overshirt": frozenset({"overshirt", "shirt", "jacket", "coat", "top"}),
    "top": frozenset({"top", "tshirt", "shirt", "polo", "sweater", "hoodie", "cardigan", "overshirt"}),
    "backpack": frozenset({"backpack", "bag"}),
    "bag": frozenset({"bag", "backpack"}),
    "blazer": frozenset({"blazer", "jacket", "coat", "outerwear"}),
    "outdoor_waistcoat": frozenset({"outdoor_waistcoat", "waistcoat", "jacket", "outerwear"}),
    "waistcoat": frozenset({"waistcoat", "outdoor_waistcoat", "outerwear"}),
    "coat": frozenset({"coat", "jacket", "blazer", "overshirt", "outerwear"}),
    "jacket": frozenset({"jacket", "coat", "blazer", "overshirt", "outerwear"}),
    "cardigan": frozenset({"cardigan", "sweater", "hoodie", "top"}),
    "sweater": frozenset({"sweater", "cardigan", "hoodie", "top"}),
    "shirt": frozenset({"shirt", "overshirt", "polo", "top"}),
    "jeans": frozenset({"jeans", "trousers"}),
    "trousers": frozenset({"trousers", "jeans"}),
    "shorts": frozenset({"shorts"}),
    "skirt": frozenset({"skirt", "dress"}),
    "dress": frozenset({"dress", "skirt"}),
    "sneakers": frozenset({"sneakers", "footwear_generic"}),
    "loafers": frozenset({"loafers", "flat_shoe", "footwear_generic"}),
    "boots": frozenset({"boots", "footwear_generic"}),
    "sandals": frozenset({"sandals", "flat_shoe", "footwear_generic"}),
    "flat_shoe": frozenset({"flat_shoe", "loafers", "sandals", "footwear_generic"}),
    "footwear_generic": frozenset({"footwear_generic", "sneakers", "loafers", "boots", "sandals", "flat_shoe"}),
    "tie": frozenset({"tie"}),
    "belt": frozenset({"belt"}),
    "watch": frozenset({"watch"}),
    "ring": frozenset({"ring"}),
    "necklace": frozenset({"necklace"}),
    "bracelet": frozenset({"bracelet"}),
    "earring": frozenset({"earring"}),
    "sunglasses": frozenset({"sunglasses"}),
    "eyeglasses": frozenset({"eyeglasses", "sunglasses"}),
    "scarf": frozenset({"scarf"}),
    "gloves": frozenset({"gloves"}),
    "wallet": frozenset({"wallet"}),
    "socks": frozenset({"socks"}),
}
_TASTE_NEGATIVE_SPAN_RE = re.compile(
    r"\b(?:sin|nada\s+de|evitar|evita|odia|no\s+le\s+gusta|no\s+usa|"
    r"without|avoid(?:s|ing)?|skip|excluding|exclude|hates?|dislikes?|"
    r"never(?:\s+wears?)?|doesn'?t\s+(?:like|wear)|not\s+into|no)\b\s+"
    r"((?:(?!\b(?:pero|but|aunque|although|however|excepto|salvo|except|prefers?|likes?|prefiere)\b)[^.;!?\n])+)",
    re.IGNORECASE,
)
_INLINE_NEGATIVE_TOKEN_RE = re.compile(
    r"\b(?:unbranded|logo[- ]free|no[- ]logo|non[- ][a-z]+)\b",
    re.IGNORECASE,
)
_TRAILING_NEGATIVE_CLAUSE_RE = re.compile(
    r"(?:\s*[,;—–-]\s*|\s+)\b(?:no\s+|without\s+|non[- ]\s*)[a-z][a-z0-9 /\-]*[.!]?\s*$",
    re.IGNORECASE,
)
_REPETITION_LOOP_RE = re.compile(r"(.{3,24}?)\1{5,}", re.DOTALL)
_SPANISH_QUERY_RE = re.compile(
    r"[áéíóúñü¿¡]|\b(?:para|con|sin|pero|como|algo|ropa|estilo|rollo|look\s+de|"
    r"camisa|camiseta|chaqueta|abrigo|pantalon(?:es)?|vaqueros|zapatillas|botas|"
    r"corbata|americana|chaleco|sudadera|gorra|gorro|lana|lino|algodon|cuero|piel|"
    r"boda|bautizo|oficina|cena|hombre|mujer|busco|quiero|necesito|diario|verano|"
    r"invierno|tampoco|quitar|elegante|formal|traje)\b",
    re.IGNORECASE,
)

# Bilingual canonical concept -> surface aliases for provenance matching.
_PROVENANCE_CONCEPT_GROUPS: tuple[tuple[str, ...], ...] = (
    ("hat", "hats", "cap", "caps", "beanie", "beanies", "sombrero", "sombreros", "gorra", "gorras", "gorro", "gorros", "headwear", "hat/beanie", "cap/peaked", "bucket hat", "felt hat", "straw hat", "hat/brim"),
    ("blazer", "blazers", "americana", "americanas", "suit jacket", "tailored jacket"),
    ("suit", "suits", "traje", "trajes"),
    ("waistcoat", "waistcoats", "vest", "vests", "gilet", "gilets", "chaleco", "chalecos", "outdoor waistcoat", "tailored waistcoat"),
    ("tie", "ties", "necktie", "neckties", "corbata", "corbatas"),
    ("hoodie", "hoodies", "hood", "hooded", "sweatshirt", "sweatshirts", "sudadera", "sudaderas", "capucha"),
    ("sneakers", "sneaker", "trainers", "trainer", "zapatillas", "zapatilla"),
    ("boots", "boot", "bootie", "booties", "chelsea", "botas", "bota", "botines", "botin"),
    ("jeans", "jean", "denim", "vaqueros", "vaquero"),
    ("trousers", "trouser", "pants", "pant", "pantalon", "pantalones"),
    ("chinos", "chino"),
    ("shorts", "short", "bermudas", "bermuda"),
    ("shirt", "shirts", "camisa", "camisas"),
    ("t-shirt", "t-shirts", "tee", "tees", "camiseta", "camisetas"),
    ("polo", "polos", "polo shirt"),
    ("sweater", "sweaters", "jumper", "jumpers", "jersey", "jerseis", "sueter", "punto"),
    ("cardigan", "cardigans"),
    ("jacket", "jackets", "chaqueta", "chaquetas", "cazadora", "cazadoras"),
    ("coat", "coats", "overcoat", "overcoats", "abrigo", "abrigos", "gabardina", "gabardinas"),
    ("loafers", "loafer", "mocasines", "mocasin"),
    ("sandals", "sandal", "sandalias", "sandalia"),
    ("skirt", "skirts", "falda", "faldas"),
    ("leather", "cuero", "piel", "leatherette", "faux leather"),
    ("suede", "ante"),
    ("wool", "woolen", "woollen", "lana", "merino", "cashmere", "cachemir", "tweed"),
    ("linen", "lino"),
    ("cotton", "algodon"),
    ("corduroy", "cord", "pana"),
    ("silk", "seda"),
    ("polyester", "poliester"),
    ("nylon", "nailon"),
    ("logo", "logos", "logotipo", "logotipos", "print", "prints", "printed", "estampado", "estampados", "graphic", "graphics", "grafico", "graficos", "branding", "slogan", "motif", "unbranded", "logo-free", "no-logo"),
    ("football", "soccer", "futbol", "team", "equipo"),
    ("skinny", "slim", "tight", "ajustado", "ajustada", "pitillo"),
    ("baggy", "oversized", "oversize", "wide", "holgado", "holgada", "ancho", "ancha"),
    ("bright", "neon", "llamativo", "llamativos", "pastel", "floral", "striped", "rayas", "checked", "cuadros"),
    ("heel", "heels", "tacon", "tacones"),
    ("fur", "pelaje", "shearling", "borrego", "borreguito"),
    ("plastic", "plastico"),
    ("scruffy", "ripped", "distressed", "roto", "rotos", "desgastado"),
    ("sleeve", "sleeves", "sleeveless", "manga", "mangas", "tirantes"),
    ("sequin", "sequins", "lentejuela", "lentejuelas", "glitter", "glittery", "brillo", "brillos", "sparkle", "rhinestone", "pedreria"),
    ("red", "rojo", "roja", "rojos", "rojas", "burgundy", "burdeos", "granate"),
    ("blue", "azul", "azules", "navy", "marino"),
    ("green", "verde", "verdes", "olive", "oliva", "khaki", "caqui"),
    ("yellow", "amarillo", "amarilla"),
    ("orange", "naranja"),
    ("pink", "rosa", "fucsia", "fuchsia"),
    ("purple", "morado", "morada", "lila", "violeta", "violet"),
    ("black", "negro", "negra", "negros", "negras"),
    ("white", "blanco", "blanca", "blancos", "blancas", "ecru", "crudo"),
    ("grey", "gray", "gris", "grises", "charcoal"),
    ("brown", "marron", "marrones", "camel"),
    ("beige", "beis", "arena", "sand"),
    ("gold", "dorado", "dorada"),
    ("silver", "plateado", "plateada"),
    ("satin", "saten", "raso"),
    ("velvet", "velour", "terciopelo"),
    ("poplin", "popelin"),
    ("cupro",),
    ("mesh", "malla", "rejilla"),
    ("lace", "encaje"),
    ("crochet", "ganchillo"),
    ("fleece", "polar"),
    ("canvas", "lona"),
    ("mohair",),
    ("alpaca",),
    ("viscose", "viscosa", "rayon"),
    ("lyocell", "tencel"),
    ("hemp", "canamo"),
    ("collar", "cuello"),
    ("zip", "zipper", "cremallera"),
    ("button", "buttons", "boton", "botones"),
    ("pocket", "pockets", "bolsillo", "bolsillos"),
    ("fringe", "flecos"),
    ("turtleneck", "cuello alto"),
    ("cropped", "corto", "corta"),
    ("synthetic", "sintetico", "sinteticos"),
    ("pattern", "patterns", "estampado", "estampados", "dibujos"),
    ("dot", "dots", "polka", "lunares"),
    ("camo", "camuflaje"),
    ("animal print", "leopardo", "cebra"),
    ("formal", "elegante"),
    ("sporty", "deportivo", "deportiva"),
    ("heavy", "pesado", "grueso"),
    ("tight", "cenido"),
)

RetryFn = Callable[[], tuple[str, str | None]]


@dataclass(frozen=True, slots=True)
class GuardrailReport:
    """Audit trail of guardrail repairs, anomalies, retry, and safe fallback."""

    actions: tuple[str, ...]
    anomalies: tuple[str, ...]
    retry_attempted: bool
    retry_succeeded: bool
    fallback_used: bool
    final_valid: bool
    final_errors: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "actions": list(self.actions),
            "anomalies": list(self.anomalies),
            "retry_attempted": self.retry_attempted,
            "retry_succeeded": self.retry_succeeded,
            "fallback_used": self.fallback_used,
            "final_valid": self.final_valid,
            "final_errors": list(self.final_errors),
        }


def _fold_ascii(text: str) -> str:
    normalized = _UNICODE_HYPHENS_RE.sub("-", text)
    decomposed = unicodedata.normalize("NFKD", normalized.casefold())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _normalize_term(value: str) -> str:
    return re.sub(r"\s+", " ", _fold_ascii(value)).strip()


def _stem_word(word: str) -> str:
    if len(word) > 4 and word.endswith("es"):
        return word[:-2]
    if len(word) > 3 and word.endswith("s"):
        return word[:-1]
    return word


def _extract_negative_spans(
    query: str,
    user_taste_summary: str | None,
) -> tuple[str, ...]:
    spans: list[str] = []
    q_folded = _fold_ascii(query)
    for match in _QUERY_NEGATIVE_SPAN_RE.finditer(q_folded):
        span = match.group(1).strip()
        if span:
            spans.append(span)
    for match in _INLINE_NEGATIVE_TOKEN_RE.finditer(q_folded):
        spans.append(match.group(0).strip())
    if user_taste_summary and user_taste_summary.strip():
        t_folded = _fold_ascii(user_taste_summary)
        for match in _TASTE_NEGATIVE_SPAN_RE.finditer(t_folded):
            span = match.group(1).strip()
            if span:
                spans.append(span)
        for match in _INLINE_NEGATIVE_TOKEN_RE.finditer(t_folded):
            spans.append(match.group(0).strip())
    return tuple(spans)


def _expand_aliases(term: str) -> set[str]:
    norm = _normalize_term(term)
    aliases: set[str] = {norm}
    for base in _concept_aliases(term):
        aliases.add(_normalize_term(base))
    term_tokens = set(re.findall(r"[a-z0-9]+", norm))
    term_stems = {_stem_word(t) for t in term_tokens if len(t) >= 3}
    for group in _PROVENANCE_CONCEPT_GROUPS:
        hit = False
        for entry in group:
            enorm = _normalize_term(entry)
            if enorm == norm:
                hit = True
                break
            etoks = set(re.findall(r"[a-z0-9]+", enorm))
            if " " not in enorm and "/" not in enorm and len(enorm) >= 3:
                if _stem_word(enorm) in term_stems or enorm in term_tokens:
                    hit = True
                    break
            elif etoks and etoks <= term_tokens:
                hit = True
                break
        if hit:
            aliases.update(_normalize_term(entry) for entry in group)
    return {a for a in aliases if a}


def _term_has_exclusion_provenance(
    term: str,
    negative_spans: Sequence[str],
    grounded_terms: frozenset[str],
) -> bool:
    aliases = _expand_aliases(term)
    if aliases & grounded_terms:
        return True
    if not negative_spans:
        return False
    combined = " ; ".join(negative_spans)
    if _normalize_term(term) in {"tie", "ties", "corbata", "corbatas"}:
        combined = re.sub(
            r"\btie[- ]?(?:dye|waist|front|neck|back|strap|up)\b",
            " ",
            combined,
            flags=re.IGNORECASE,
        )
    span_tokens = set(re.findall(r"[a-z0-9]+", combined))
    span_stems = {_stem_word(t) for t in span_tokens if len(t) >= 3}
    for alias in aliases:
        if " " in alias or "/" in alias or "-" in alias:
            if re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", combined):
                return True
        elif len(alias) >= 3 and (
            alias in span_tokens or _stem_word(alias) in span_stems
        ):
            return True
    return False


def _extract_query_semantic_families(
    query: str,
    parsed_query: QueryConstraints,
) -> frozenset[str]:
    positive_query_folded = _QUERY_NEGATIVE_SPAN_RE.sub(" ", _fold_ascii(query))
    positive_query_folded = re.sub(
        r"\b[a-z0-9]+[- ]free\b(?!\s+of\b)",
        " ",
        positive_query_folded,
        flags=re.IGNORECASE,
    )
    cleaned_pq = positive_query_folded
    for pat in _HEAD_IGNORE_PATTERNS:
        cleaned_pq = pat.sub(" ", cleaned_pq)
    query_fams: set[str] = set()
    for family, pat in _HEAD_NOUN_PATTERNS:
        if pat.search(cleaned_pq):
            query_fams.add(family)
    for req in parsed_query.required_types:
        query_fams.update(_category_semantic_families(req))
    for es_pat, fam in (
        (r"\bfaldas?\b", "skirt"),
        (r"\bvestidos?\b", "dress"),
        (r"\bblusas?\b", "shirt"),
    ):
        if re.search(es_pat, cleaned_pq):
            query_fams.add(fam)
    return frozenset(query_fams)


def _branches_cover_family(branches: Sequence[Any], family: str) -> bool:
    compat = _FAMILY_COMPATIBILITY.get(family, frozenset({family}))
    return any(
        bool(_category_semantic_families(cat) & compat)
        for branch in branches
        for cat in branch.categories
    )


def _direct_contradiction_aliases(
    parsed_query: QueryConstraints,
    query: str | None = None,
) -> set[str]:
    direct: set[str] = set()
    for mat in parsed_query.required_materials:
        mat_aliases = set(_concept_aliases(mat))
        if any(
            mat_aliases & set(_concept_aliases(excl))
            for excl in parsed_query.excluded_terms
        ):
            direct.update(_normalize_term(a) for a in mat_aliases)
    for req_cat in parsed_query.required_types:
        if any(
            _free_form_category_matches(req_cat, excl_cat)
            for excl_cat in parsed_query.excluded_types
        ):
            direct.add(_normalize_term(req_cat))
    if query:
        for marker in detect_direct_query_contradictions(query):
            _kind, _, token = marker.partition(":")
            if token:
                direct.add(_normalize_term(token))
                for alias in _expand_aliases(token):
                    direct.add(_normalize_term(alias))
    return direct


def _has_price_cue(query: str) -> bool:
    return _PRICE_CUE_RE.search(query) is not None


def _is_placeholder(value: str) -> bool:
    stripped = value.strip()
    return not stripped or stripped.casefold() in _PLACEHOLDER_VALUES


def enforce_constraint_provenance(
    decision: ExpanderDecision,
    query: str,
    *,
    allowed_categories: Sequence[str] | None = None,
    user_taste_summary: str | None = None,
) -> tuple[ExpanderDecision, tuple[str, ...]]:
    """Strip ungrounded budgets, materials, exclusions, and invalid required categories."""

    if decision.kind != "plan" or decision.plan is None:
        return decision, ()

    actions: list[str] = []
    parsed_query = extract_constraints(query)
    allowed_set = frozenset(allowed_categories) if allowed_categories else None

    updated = decision
    assert updated.plan is not None
    hc = updated.plan.hard_constraints

    # 1. Budget provenance (strict per-bound + negated-budget + numeric provenance guard)
    folded_query = _fold_ascii(query)
    if hc.budget is not None:
        if parsed_query.price is None:
            if _NEGATED_BUDGET_RE.search(folded_query) or not _has_price_cue(query):
                hc = hc.model_copy(update={"budget": None})
                actions.append("stripped_unrequested_budget")
            else:
                query_nums = {
                    float(n.replace(",", "."))
                    for n in re.findall(r"\d+(?:[.,]\d+)?", query)
                }
                new_min = hc.budget.min_amount
                new_max = hc.budget.max_amount
                if new_min is not None and not any(
                    abs(new_min - qn) < 1e-6 for qn in query_nums
                ):
                    new_min = None
                    actions.append("stripped_unrequested_budget_min")
                if new_max is not None and not any(
                    abs(new_max - qn) < 1e-6 for qn in query_nums
                ):
                    new_max = None
                    actions.append("stripped_unrequested_budget_max")
                if new_min is None and new_max is None:
                    hc = hc.model_copy(update={"budget": None})
                    actions.append("stripped_unrequested_budget")
                elif new_min != hc.budget.min_amount or new_max != hc.budget.max_amount:
                    hc = hc.model_copy(
                        update={
                            "budget": hc.budget.model_copy(
                                update={"min_amount": new_min, "max_amount": new_max}
                            )
                        }
                    )
        else:
            new_min = hc.budget.min_amount
            new_max = hc.budget.max_amount
            if parsed_query.price.min_eur is None and new_min is not None:
                new_min = None
                actions.append("stripped_unrequested_budget_min")
            if parsed_query.price.max_eur is None and new_max is not None:
                new_max = None
                actions.append("stripped_unrequested_budget_max")
            if new_min is None and new_max is None:
                hc = hc.model_copy(update={"budget": None})
                actions.append("stripped_unrequested_budget")
            elif new_min != hc.budget.min_amount or new_max != hc.budget.max_amount:
                hc = hc.model_copy(
                    update={
                        "budget": hc.budget.model_copy(
                            update={"min_amount": new_min, "max_amount": new_max}
                        )
                    }
                )

    # 2. Material provenance
    updated = updated.model_copy(
        update={"plan": updated.plan.model_copy(update={"hard_constraints": hc})}
    )
    updated, stripped_mats = sanitize_unrequested_required_materials(updated, query)
    for mat in stripped_mats:
        actions.append(f"stripped_unrequested_material:{mat}")

    assert updated.plan is not None
    hc = updated.plan.hard_constraints

    # 3. Exclusion provenance
    negative_spans = _extract_negative_spans(query, user_taste_summary)
    grounded_terms: set[str] = set()
    for item in (*parsed_query.excluded_types, *parsed_query.excluded_terms):
        grounded_terms.update(_expand_aliases(item))
    if parsed_query.no_prominent_logos:
        grounded_terms.update(
            _expand_aliases("logo") | {"print", "branding", "graphic", "unbranded"}
        )
    grounded_frozen = frozenset(grounded_terms)

    kept_excl_cats: list[str] = []
    for cat in hc.excluded_categories:
        if _is_placeholder(cat):
            actions.append(f"stripped_placeholder_excluded_category:{cat}")
            continue
        if allowed_set is not None and cat not in allowed_set:
            actions.append(f"stripped_invalid_excluded_category:{cat}")
            continue
        if _term_has_exclusion_provenance(cat, negative_spans, grounded_frozen):
            kept_excl_cats.append(cat)
        else:
            actions.append(f"stripped_ungrounded_excluded_category:{cat}")

    kept_excl_attrs: list[str] = []
    for attr in hc.excluded_attributes:
        if _is_placeholder(attr):
            actions.append(f"stripped_placeholder_excluded_attribute:{attr}")
            continue
        if _term_has_exclusion_provenance(attr, negative_spans, grounded_frozen):
            kept_excl_attrs.append(attr)
        else:
            actions.append(f"stripped_ungrounded_excluded_attribute:{attr}")

    # 4. Required categories sanity + provenance (preserve colliding entries on direct user contradiction)
    has_direct_contradiction = bool(detect_direct_query_contradictions(query))
    positive_query_folded = _QUERY_NEGATIVE_SPAN_RE.sub(" ", folded_query)
    pos_query_tokens = set(re.findall(r"[a-z0-9]+", positive_query_folded))
    pos_query_stems = {_stem_word(t) for t in pos_query_tokens if len(t) >= 3}
    query_semantic_fams = _extract_query_semantic_families(query, parsed_query)

    def _required_cat_has_query_provenance(cat: str) -> bool:
        # For custom catalog labels not in the built-in H&M map, match garment family
        # BEFORE alias expansion so color/material adjectives ("linen", "black") cannot match.
        if cat.strip().casefold() not in _ROLE_BY_CATEGORY:
            cat_fams = _category_semantic_families(cat)
            if cat_fams:
                compat_query_fams: set[str] = set(query_semantic_fams)
                for qf in query_semantic_fams:
                    compat_query_fams.update(_FAMILY_COMPATIBILITY.get(qf, frozenset()))
                return bool(cat_fams & compat_query_fams)
            cat_tokens = [
                t
                for t in re.findall(r"[a-z0-9]+", _fold_ascii(cat))
                if len(t) >= 4 and t not in _NON_GARMENT_MODIFIERS
            ]
            return any(
                t in pos_query_tokens or _stem_word(t) in pos_query_stems
                for t in cat_tokens
            )
        if any(
            _category_satisfies(cat, req, allowed_set)
            for req in parsed_query.required_types
        ):
            return True
        aliases = _expand_aliases(cat)
        for alias in aliases:
            if alias in _NON_GARMENT_MODIFIERS:
                continue
            if " " in alias or "/" in alias or "-" in alias:
                if re.search(
                    rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])",
                    positive_query_folded,
                ):
                    return True
            elif len(alias) >= 3 and (
                alias in pos_query_tokens or _stem_word(alias) in pos_query_stems
            ):
                return True
        return False

    kept_req_cats: list[str] = []
    for cat in hc.required_categories:
        if _is_placeholder(cat):
            actions.append(f"stripped_invalid_required_category:{cat}")
            continue
        if allowed_set is not None and cat not in allowed_set:
            actions.append(f"stripped_invalid_required_category:{cat}")
            continue
        if not has_direct_contradiction and any(
            (cat == excl)
            if allowed_set is not None
            else _free_form_category_matches(cat, excl)
            for excl in kept_excl_cats
        ):
            actions.append(f"stripped_invalid_required_category:{cat}")
            continue
        if not has_direct_contradiction and not _required_cat_has_query_provenance(cat):
            actions.append(f"stripped_ungrounded_required_category:{cat}")
            continue
        kept_req_cats.append(cat)

    # 5. Honest hard-constraint sync ONLY when branches already satisfy query-explicit items.
    kept_req_mats = list(hc.required_materials)
    if not has_direct_contradiction:
        branch_mats_raw_sync = [m for b in updated.plan.searches for m in b.materials]
        branch_descs_raw_sync = [b.description for b in updated.plan.searches]
        for mat in parsed_query.required_materials:
            mat_aliases = _expand_aliases(mat)
            if any(_expand_aliases(ex) & mat_aliases for ex in kept_excl_attrs):
                continue
            if any(_expand_aliases(existing) & mat_aliases for existing in kept_req_mats):
                continue
            in_branch_mat = any(
                _positive_material_contains(bm, alias)
                for bm in branch_mats_raw_sync
                for alias in mat_aliases
            )
            in_branch_desc = any(
                _positive_material_contains(bd, alias)
                for bd in branch_descs_raw_sync
                for alias in mat_aliases
            )
            if in_branch_mat or in_branch_desc:
                kept_req_mats.append(mat)
                actions.append(f"synced_query_required_material:{mat}")

        branch_cats_all = [c for b in updated.plan.searches for c in b.categories]
        branch_descs_raw = [b.description for b in updated.plan.searches]
        branch_mats_raw = [m for b in updated.plan.searches for m in b.materials]
        for excl_cat in parsed_query.excluded_types:
            if allowed_set is not None and excl_cat not in allowed_set:
                continue
            if any(
                (existing == excl_cat)
                if allowed_set is not None
                else _free_form_category_matches(existing, excl_cat)
                for existing in kept_excl_cats
            ):
                continue
            cat_leaked = any(
                (bc == excl_cat)
                if allowed_set is not None
                else _free_form_category_matches(bc, excl_cat)
                for bc in branch_cats_all
            )
            noun_leaked = any(
                _category_noun_present(txt, noun)
                for txt in (*branch_descs_raw, *branch_mats_raw)
                for noun in _category_nouns(excl_cat)
            )
            if not cat_leaked and not noun_leaked:
                kept_excl_cats.append(excl_cat)
                actions.append(f"synced_query_excluded_category:{excl_cat}")

        needed_attrs = list(parsed_query.excluded_terms)
        if parsed_query.no_prominent_logos and "logo" not in needed_attrs:
            needed_attrs.append("logo")
        for attr in needed_attrs:
            attr_aliases = {_normalize_term(a) for a in _concept_aliases(attr)} | {_normalize_term(attr)}
            covered_in_attrs = any(
                ({_normalize_term(a) for a in _concept_aliases(existing)} | {_normalize_term(existing)})
                & attr_aliases
                for existing in kept_excl_attrs
            )
            covered_as_jeans_cat = attr_aliases & {"jeans", "denim"} and any(
                c.strip().casefold() in {"jeans", "denim"} for c in kept_excl_cats
            )
            if covered_in_attrs or covered_as_jeans_cat:
                continue
            leaked = any(
                _positive_text_contains(txt, alias)
                for txt in (*branch_descs_raw, *branch_mats_raw, *branch_cats_all)
                for alias in attr_aliases
            )
            if not leaked:
                kept_excl_attrs.append(attr)
                actions.append(f"synced_query_excluded_attribute:{attr}")

    if not actions:
        return decision, ()

    new_hc = hc.model_copy(
        update={
            "required_categories": kept_req_cats,
            "required_materials": kept_req_mats,
            "excluded_categories": kept_excl_cats,
            "excluded_attributes": kept_excl_attrs,
        }
    )
    new_plan = updated.plan.model_copy(update={"hard_constraints": new_hc})
    return updated.model_copy(update={"plan": new_plan}), tuple(actions)


def _strip_trailing_negative_clause(description: str) -> str | None:
    if not _NEGATIVE_CLAUSE.search(description):
        return None
    candidate = _TRAILING_NEGATIVE_CLAUSE_RE.sub("", description).rstrip(" ,;—–-.")
    while candidate:
        parts = candidate.rsplit(maxsplit=1)
        if parts and parts[-1].casefold().rstrip(",;—–-.") in _TRAILING_DANGLING_WORDS:
            candidate = candidate[: len(candidate) - len(parts[-1])].rstrip(" ,;—–-.")
        else:
            break
    if candidate == description or len(candidate) < 12 or len(candidate.split()) < 3:
        return None
    if _NEGATIVE_CLAUSE.search(candidate):
        return None
    return candidate


def _infer_compatible_role(categories: Sequence[str], current_role: str) -> str | None:
    allowed_sets: list[frozenset[str]] = []
    for cat in categories:
        roles = _ROLE_BY_CATEGORY.get(cat.strip().casefold())
        if roles is None:
            return None
        allowed_sets.append(roles)
    if not allowed_sets:
        return None
    common = set.intersection(*(set(s) for s in allowed_sets))
    if current_role in common:
        return None
    specific = common - {"item"}
    if len(specific) == 1:
        return next(iter(specific))
    if "item" in common:
        return "item"
    return None


def _branch_description_contradicts(
    description: str,
    excl_cats: Sequence[str],
    excl_terms: Sequence[str],
    direct_contradictions: frozenset[str],
) -> bool:
    for excl_cat in excl_cats:
        if _normalize_term(excl_cat) in direct_contradictions:
            continue
        if any(
            _category_noun_present(description, noun)
            for noun in _category_nouns(excl_cat)
        ):
            return True
    for term in excl_terms:
        if _normalize_term(term) in direct_contradictions:
            continue
        if any(
            _positive_text_contains(description, alias)
            for alias in _concept_aliases(term)
        ):
            return True
    return False


def _category_satisfies(
    cat: str,
    req: str,
    allowed_set: frozenset[str] | None,
) -> bool:
    if allowed_set is None:
        return _free_form_category_matches(cat, req)
    return (
        cat == req
        or (req == "Trousers" and cat in {"Chinos", "Jeans"})
        or (req == "Boots" and cat == "Bootie")
        or (req == "Cap" and cat == "Cap/peaked")
        or (req == "Beanie" and cat == "Hat/beanie")
    )


def _coverage_preserved(
    branches: Sequence[Any],
    parsed_query: QueryConstraints,
    allowed_set: frozenset[str] | None,
    *,
    required_categories: Sequence[str] = (),
    required_materials: Sequence[str] = (),
) -> bool:
    if not branches:
        return False
    # Check ALL model/custom-taxonomy required categories individually.
    for req in required_categories:
        if allowed_set is not None and req not in allowed_set:
            continue
        if not any(
            _category_satisfies(cat, req, allowed_set)
            for b in branches
            for cat in b.categories
        ):
            return False
    # Check ALL parser-detected required garment types individually.
    relevant_req_cats = [
        c for c in parsed_query.required_types if allowed_set is None or c in allowed_set
    ]
    for req in relevant_req_cats:
        if not any(
            _category_satisfies(cat, req, allowed_set)
            for b in branches
            for cat in b.categories
        ):
            return False
    # Check ALL required materials (parser + hard_constraints).
    all_req_mats = set(parsed_query.required_materials) | {
        m for m in required_materials if m.strip()
    }
    if all_req_mats:
        texts = [t for b in branches for t in (b.description, *b.materials)]
        for mat in all_req_mats:
            if not any(
                _positive_material_contains(text, alias)
                for text in texts
                for alias in _concept_aliases(mat)
            ):
                return False
    return True


def resolve_plan_contradictions(
    decision: ExpanderDecision,
    query: str,
    *,
    allowed_categories: Sequence[str] | None = None,
) -> tuple[ExpanderDecision, tuple[str, ...]]:
    """Deterministically repair unambiguous internal contradictions in a plan."""

    if decision.kind != "plan" or decision.plan is None:
        return decision, ()

    actions: list[str] = []
    parsed_query = extract_constraints(query)
    allowed_set = frozenset(allowed_categories) if allowed_categories else None
    direct_contradictions = frozenset(_direct_contradiction_aliases(parsed_query, query))
    plan = decision.plan
    hc = plan.hard_constraints

    def _clean_list(values: Sequence[str], label: str) -> list[str]:
        cleaned = [v for v in values if not _is_placeholder(v)]
        if len(cleaned) != len(values):
            actions.append(f"stripped_empty_or_placeholder:{label}")
        return cleaned

    new_hc = hc.model_copy(
        update={
            "required_categories": _clean_list(
                hc.required_categories, "hard_constraints.required_categories"
            ),
            "excluded_categories": _clean_list(
                hc.excluded_categories, "hard_constraints.excluded_categories"
            ),
            "color_families": _clean_list(
                hc.color_families, "hard_constraints.color_families"
            ),
            "required_materials": _clean_list(
                hc.required_materials, "hard_constraints.required_materials"
            ),
            "excluded_attributes": _clean_list(
                hc.excluded_attributes, "hard_constraints.excluded_attributes"
            ),
        }
    )

    excl_cats = list(new_hc.excluded_categories)
    for q_cat in parsed_query.excluded_types:
        if (allowed_set is None or q_cat in allowed_set) and q_cat not in excl_cats:
            excl_cats.append(q_cat)
    excl_terms = list(new_hc.excluded_attributes)
    for q_term in parsed_query.excluded_terms:
        if q_term not in excl_terms:
            excl_terms.append(q_term)
    excl_material_aliases = {
        _normalize_term(alias)
        for term in excl_terms
        if _normalize_term(term) not in direct_contradictions
        for alias in _concept_aliases(term)
    }

    repaired_branches = []
    seen_descriptions: set[str] = set()
    for branch in plan.searches:
        # Clean empty/placeholder values in branch lists.
        cats_raw = _clean_list(branch.categories, "branch.categories")
        mats_raw = _clean_list(branch.materials, "branch.materials")
        colors = _clean_list(branch.color_families, "branch.color_families")

        # Dedupe categories preserving order.
        deduped_cats: list[str] = []
        seen_cat_keys: set[str] = set()
        for cat in cats_raw:
            ckey = cat.strip().casefold()
            if ckey in seen_cat_keys:
                actions.append("deduped_branch_categories")
                continue
            seen_cat_keys.add(ckey)
            deduped_cats.append(cat)

        # Strip excluded categories from branch unless direct user contradiction.
        filtered_cats: list[str] = []
        for cat in deduped_cats:
            if _normalize_term(cat) in direct_contradictions:
                filtered_cats.append(cat)
                continue
            conflicts = any(
                (cat == excl)
                if allowed_set is not None
                else _free_form_category_matches(cat, excl)
                for excl in excl_cats
                if _normalize_term(excl) not in direct_contradictions
            )
            if conflicts:
                actions.append(f"stripped_excluded_branch_category:{cat}")
            else:
                filtered_cats.append(cat)

        if not filtered_cats:
            # Keep original marker for potential branch drop later if >=1 branch remains
            # and dropping it preserves all required categories and materials.
            repaired_branches.append((branch, None))
            actions.append("dropped_conflicting_branch")
            continue

        # Strip excluded materials from branch.
        filtered_mats: list[str] = []
        for mat in mats_raw:
            mat_aliases = {_normalize_term(a) for a in _concept_aliases(mat)}
            if mat_aliases & excl_material_aliases:
                actions.append(f"stripped_excluded_branch_material:{mat}")
            else:
                filtered_mats.append(mat)

        # Strip trailing negative clauses from description.
        description = branch.description
        stripped_desc = _strip_trailing_negative_clause(description)
        if stripped_desc is not None:
            description = stripped_desc
            actions.append("stripped_negative_clause_in_description")

        # Drop exact duplicate descriptions when >=1 branch already exists,
        # guarding coverage of all required categories and materials below.
        desc_key = description.strip()
        if desc_key in seen_descriptions:
            repaired_branches.append((branch, None))
            actions.append("dropped_duplicate_description_branch")
            continue
        seen_descriptions.add(desc_key)

        # Fix unambiguous incompatible role.
        role = branch.role
        inferred_role = _infer_compatible_role(filtered_cats, role)
        if inferred_role is not None:
            actions.append(f"fixed_branch_role:{role}->{inferred_role}")
            role = inferred_role

        repaired_branches.append(
            (
                branch,
                branch.model_copy(
                    update={
                        "role": role,
                        "categories": filtered_cats,
                        "description": description,
                        "materials": filtered_mats,
                        "color_families": colors,
                    }
                ),
            )
        )

    kept_branches = [rep for _orig, rep in repaired_branches if rep is not None]
    if not kept_branches:
        # Never produce an empty plan; leave original branches for retry/clarify.
        return decision, ()

    # If dropping an emptied branch lost any required category/material, abort repair
    # so validation rejects the contradiction and routes to retry/clarify.
    if any(rep is None for _orig, rep in repaired_branches) and not _coverage_preserved(
        kept_branches,
        parsed_query,
        allowed_set,
        required_categories=new_hc.required_categories,
        required_materials=new_hc.required_materials,
    ):
        return decision, ()

    # Drop branches whose description still contradicts exclusions only when safe.
    if len(kept_branches) >= 2:
        survivors = list(kept_branches)
        for branch in list(kept_branches):
            if len(survivors) < 2:
                break
            if _branch_description_contradicts(
                branch.description, excl_cats, excl_terms, direct_contradictions
            ):
                candidate = [b for b in survivors if b is not branch]
                if _coverage_preserved(
                    candidate,
                    parsed_query,
                    allowed_set,
                    required_categories=new_hc.required_categories,
                    required_materials=new_hc.required_materials,
                ):
                    survivors = candidate
                    actions.append("dropped_contradictory_branch")
        kept_branches = survivors

    # Guarantee distinctive=True on at least one branch when >=2 branches exist.
    if len(kept_branches) >= 2 and not any(b.distinctive for b in kept_branches):
        kept_branches[0] = kept_branches[0].model_copy(update={"distinctive": True})
        actions.append("set_primary_distinctive_branch")

    if not actions:
        return decision, ()

    new_plan = plan.model_copy(
        update={"hard_constraints": new_hc, "searches": kept_branches}
    )
    return decision.model_copy(update={"plan": new_plan}), tuple(actions)


def detect_generation_anomalies(
    raw_text: str,
    *,
    finish_reason: str | None = None,
) -> tuple[str, ...]:
    """Detect length truncation, repetition loops, empty responses, and invalid JSON."""

    anomalies: list[str] = []
    if finish_reason == "length":
        anomalies.append("truncated_length")
    if raw_text:
        for match in _REPETITION_LOOP_RE.finditer(raw_text):
            unit = match.group(1)
            # Skip pure JSON whitespace indentation or trivial newline padding.
            if len(unit.strip()) >= 2:
                anomalies.append("repetition_loop")
                break
    stripped = strip_empty_thinking_wrapper(raw_text).strip()
    if not stripped:
        anomalies.append("empty_output")
        return tuple(anomalies)
    try:
        parsed = json.loads(stripped)
        if not isinstance(parsed, dict):
            anomalies.append("invalid_json")
    except json.JSONDecodeError:
        anomalies.append("invalid_json")
    return tuple(anomalies)


def _safe_clarify_fallback(query: str) -> str:
    is_spanish = _SPANISH_QUERY_RE.search(query) is not None
    question = (
        "No pude procesar la búsqueda correctamente. ¿Qué prendas, colores o estilo prefieres?"
        if is_spanish
        else "I could not process that search reliably. Which garments, colors, or style do you prefer?"
    )
    return json.dumps(
        {"kind": "clarify", "plan": None, "lookup": None, "question": question},
        ensure_ascii=False,
    )


def _safe_contradiction_clarify(query: str) -> str:
    is_spanish = _SPANISH_QUERY_RE.search(query) is not None
    question = (
        "Tu búsqueda contiene requisitos contradictorios. ¿Prefieres mantener o quitar esa prenda o material?"
        if is_spanish
        else "Your search contains conflicting requirements. Would you like to keep or exclude that garment or material?"
    )
    return json.dumps(
        {"kind": "clarify", "plan": None, "lookup": None, "question": question},
        ensure_ascii=False,
    )


def _extract_description_head_category(description: str) -> tuple[str, str] | None:
    """Extract the right-most head garment noun phrase family from a branch description."""

    cleaned = description.strip()
    if not cleaned:
        return None
    for pat in _HEAD_IGNORE_PATTERNS:
        cleaned = pat.sub(" ", cleaned)
    cut = _SUBJECT_CUT_RE.search(cleaned)
    subject = cleaned[: cut.start()].strip() if cut is not None else cleaned
    if not subject:
        return None
    best: tuple[int, int, str, str] | None = None
    for family, pat in _HEAD_NOUN_PATTERNS:
        for match in pat.finditer(subject):
            start, end = match.span()
            span_len = end - start
            cand = (end, span_len, match.group(0).casefold(), family)
            if best is None or (cand[0], cand[1]) > (best[0], best[1]):
                best = cand
    if best is None:
        return None
    return best[2], best[3]


def _category_semantic_families(category: str) -> frozenset[str]:
    cleaned = category.strip()
    if not cleaned or cleaned.casefold() in {"unknown", "item", "other accessories", "garment set", "costumes", "giftbox"}:
        return frozenset()
    for pat in _HEAD_IGNORE_PATTERNS:
        cleaned = pat.sub(" ", cleaned)
    found: list[tuple[int, int, str]] = []
    for family, pat in _HEAD_NOUN_PATTERNS:
        for match in pat.finditer(cleaned):
            found.append((match.end(), match.end() - match.start(), family))
    if not found:
        return frozenset()
    # Right-most head noun governs the category label (e.g. "Canvas Tote Bag" -> bag).
    found.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return frozenset({found[0][2]})


def find_branch_category_description_mismatches(
    decision: ExpanderDecision,
    *,
    allowed_categories: Sequence[str] | None = None,
) -> tuple[str, ...]:
    """Detect branches whose description head garment conflicts with branch.categories."""

    del allowed_categories  # Reserved for caller signature symmetry.
    if decision.kind != "plan" or decision.plan is None:
        return ()
    errors: list[str] = []
    for idx, branch in enumerate(decision.plan.searches):
        head = _extract_description_head_category(branch.description)
        if head is None:
            continue
        _noun, desc_family = head
        compatible_families = _FAMILY_COMPATIBILITY.get(desc_family, frozenset({desc_family}))
        # Skip generic footwear phrasing when checking category family.
        if desc_family == "footwear_generic":
            cat_fams: set[str] = set()
            for cat in branch.categories:
                cat_fams.update(_category_semantic_families(cat))
            if not cat_fams or (cat_fams & compatible_families):
                continue
        else:
            branch_fams: set[str] = set()
            for cat in branch.categories:
                branch_fams.update(_category_semantic_families(cat))
            if not branch_fams or (branch_fams & compatible_families):
                continue
        errors.append(
            f"branch_category_description_mismatch:{idx}:{','.join(branch.categories)}->{desc_family}"
        )
    return tuple(errors)


def _pick_target_category(
    desc_family: str,
    *,
    allowed_set: frozenset[str] | None,
    excl_cats: Sequence[str],
    direct_contradictions: frozenset[str],
) -> str | None:
    candidates = _FAMILY_TARGET_CATEGORIES.get(desc_family, ())
    for cand in candidates:
        if allowed_set is not None and cand not in allowed_set:
            continue
        if _normalize_term(cand) in direct_contradictions:
            continue
        excluded = any(
            (cand == excl)
            if allowed_set is not None
            else _free_form_category_matches(cand, excl)
            for excl in excl_cats
            if _normalize_term(excl) not in direct_contradictions
        )
        if not excluded:
            return cand
    return None


_NON_APPAREL_GROOMING_RE = re.compile(
    r"\b(?:pomade|comb|hairbrush|hair\s+gel|hair\s+wax|hairstyle|quiff|"
    r"perfume|cologne|fragrance|makeup|lipstick|shampoo)\b",
    re.IGNORECASE,
)
_EXPLICIT_JEANS_PANTS_RE = re.compile(r"\b(?:vaquer[oa]s?|jeans?)\b", re.IGNORECASE)
_NON_PANTS_DENIM_BEFORE_RE = re.compile(
    r"\b(?:chaquetas?|cazadoras?|camisas?|sobrecamisas?|chalecos?|abrigos?|faldas?|"
    r"bolsos?|gorras?|sombreros?|jackets?|shirts?|overshirts?|vests?|coats?|skirts?|bags?)\s+(?:de\s+)?$",
    re.IGNORECASE,
)
_NON_PANTS_DENIM_AFTER_RE = re.compile(
    r"^\s+(?:jackets?|shirts?|overshirts?|vests?|coats?|skirts?|bags?)\b",
    re.IGNORECASE,
)
_CHINO_OR_TROUSER_PHRASE_RE = re.compile(
    r"\b(?:(?:cotton\s+)?chinos?\s+trousers?|chinos?|cotton\s+trousers?|trousers?|pants?)\b",
    re.IGNORECASE,
)
_TRAILING_CACHE_FILLERS: frozenset[str] = frozenset(
    {"style", "aesthetic", "look", "looks", "outfit", "outfits"}
)


def repair_explicit_jeans_denim(
    decision: ExpanderDecision,
    query: str,
    *,
    allowed_categories: Sequence[str] | None = None,
) -> tuple[ExpanderDecision, tuple[str, ...]]:
    """Repair Trousers/chino drift to denim jeans when user explicitly requested jeans pants."""

    if decision.kind != "plan" or decision.plan is None:
        return decision, ()
    if detect_direct_query_contradictions(query):
        return decision, ()

    parsed_query = extract_constraints(query)
    allowed_set = frozenset(allowed_categories) if allowed_categories else None
    if allowed_set is not None and "Trousers" not in allowed_set:
        return decision, ()

    positive_query = re.sub(
        r"\b[a-z0-9]+[- ]free\b(?!\s+of\b)",
        " ",
        _QUERY_NEGATIVE_SPAN_RE.sub(" ", _fold_ascii(query)),
        flags=re.IGNORECASE,
    )
    has_explicit_jeans_pants = any(
        _NON_PANTS_DENIM_BEFORE_RE.search(positive_query[: match.start()]) is None
        and _NON_PANTS_DENIM_AFTER_RE.search(positive_query[match.end() :]) is None
        for match in _EXPLICIT_JEANS_PANTS_RE.finditer(positive_query)
    )
    if not has_explicit_jeans_pants:
        return decision, ()

    plan = decision.plan
    hc = plan.hard_constraints
    denim_aliases = {_normalize_term(a) for a in _concept_aliases("denim")} | {
        "jeans",
        "denim",
    }
    if any(
        _normalize_term(term) in denim_aliases
        for term in (*parsed_query.excluded_terms, *hc.excluded_attributes)
    ) or any(
        cat.strip().casefold() in {"jeans", "denim"} for cat in hc.excluded_categories
    ):
        return decision, ()

    # Idempotent: stop if any branch already positively includes denim/jeans.
    if any(
        _positive_material_contains(text, alias)
        for branch in plan.searches
        for text in (branch.description, *branch.materials)
        for alias in denim_aliases
    ):
        return decision, ()

    trouser_indices = [
        idx
        for idx, branch in enumerate(plan.searches)
        if "Trousers" in branch.categories and "Jeans" not in branch.categories
    ]
    if not trouser_indices:
        return decision, ()

    wants_chinos_too = re.search(r"\bchinos?\b", positive_query) is not None
    if wants_chinos_too:
        if len(trouser_indices) < 2:
            return decision, ()
        non_chino_indices = [
            idx
            for idx in trouser_indices
            if re.search(r"\bchinos?\b", plan.searches[idx].description, re.IGNORECASE)
            is None
        ]
        if not non_chino_indices:
            return decision, ()
        target_idx = next(
            (i for i in non_chino_indices if plan.searches[i].role == "bottom"),
            non_chino_indices[0],
        )
    else:
        target_idx = next(
            (i for i in trouser_indices if plan.searches[i].role == "bottom"),
            trouser_indices[0],
        )

    target = plan.searches[target_idx]
    cotton_requested = "cotton" in parsed_query.required_materials
    match = _CHINO_OR_TROUSER_PHRASE_RE.search(target.description)
    replaced_cotton_chino = False
    if match is not None:
        matched_phrase = match.group(0)
        replaced_cotton_chino = "cotton" in matched_phrase.casefold() and "chino" in matched_phrase.casefold()
        replacement = "cotton denim jeans" if cotton_requested else "denim jeans"
        new_desc = (
            target.description[: match.start()]
            + replacement
            + target.description[match.end() :]
        )
    else:
        new_desc = f"{target.description.rstrip('.')} in denim"
    if len(new_desc) > 180:
        new_desc = new_desc[:180].rsplit(" ", 1)[0].rstrip(" ,;:-")

    new_mats: list[str] = []
    for mat in target.materials:
        mat_norm = _normalize_term(mat)
        if mat_norm == "cotton" and replaced_cotton_chino and not cotton_requested:
            continue
        if mat_norm not in {_normalize_term(m) for m in new_mats}:
            new_mats.append(mat)
    if not any(_normalize_term(m) in denim_aliases for m in new_mats) and len(new_mats) < 6:
        new_mats.append("denim")

    new_req_mats = list(hc.required_materials)
    if not any(_normalize_term(m) in denim_aliases for m in new_req_mats) and len(new_req_mats) < 8:
        new_req_mats.append("denim")

    updated_branches = list(plan.searches)
    updated_branches[target_idx] = target.model_copy(
        update={"description": new_desc, "materials": new_mats}
    )
    new_hc = hc.model_copy(update={"required_materials": new_req_mats})
    new_plan = plan.model_copy(
        update={"hard_constraints": new_hc, "searches": updated_branches}
    )
    return (
        decision.model_copy(update={"plan": new_plan}),
        ("repaired_explicit_jeans_denim_branch",),
    )


def repair_branch_semantics(
    decision: ExpanderDecision,
    query: str,
    *,
    allowed_categories: Sequence[str] | None = None,
) -> tuple[ExpanderDecision, tuple[str, ...]]:
    """Realign or safely drop branches whose category contradicts their description head."""

    if decision.kind != "plan" or decision.plan is None:
        return decision, ()
    parsed_query = extract_constraints(query)
    allowed_set = frozenset(allowed_categories) if allowed_categories else None
    direct_contradictions = frozenset(_direct_contradiction_aliases(parsed_query, query))
    plan = decision.plan
    hc = plan.hard_constraints

    excl_cats = list(hc.excluded_categories)
    for q_cat in parsed_query.excluded_types:
        if (allowed_set is None or q_cat in allowed_set) and q_cat not in excl_cats:
            excl_cats.append(q_cat)

    query_fams = _extract_query_semantic_families(query, parsed_query)
    actions: list[str] = []
    updated_branches = list(plan.searches)
    drop_indices: set[int] = set()

    for idx, branch in enumerate(updated_branches):
        head = _extract_description_head_category(branch.description)
        if head is None:
            if (
                branch.categories == ["Other accessories"]
                and _NON_APPAREL_GROOMING_RE.search(branch.description)
            ):
                surviving = [
                    b
                    for i, b in enumerate(updated_branches)
                    if i != idx and i not in drop_indices
                ]
                if len(surviving) >= 2 and _coverage_preserved(
                    surviving,
                    parsed_query,
                    allowed_set,
                    required_categories=hc.required_categories,
                    required_materials=hc.required_materials,
                ):
                    drop_indices.add(idx)
                    actions.append("dropped_non_apparel_grooming_branch")
            continue
        _noun, desc_family = head
        compatible_families = _FAMILY_COMPATIBILITY.get(desc_family, frozenset({desc_family}))
        branch_fams: set[str] = set()
        for cat in branch.categories:
            branch_fams.update(_category_semantic_families(cat))
        if not branch_fams:
            continue
        precision_target: str | None = None
        if (
            desc_family == "outdoor_waistcoat"
            and branch.categories == ["Tailored Waistcoat"]
            and re.search(
                r"\b(?:quilted|padded|puffer|down|fleece|liner|outdoor|gilet)\b",
                branch.description,
                re.IGNORECASE,
            )
        ):
            precision_target = "Outdoor Waistcoat"
        elif (
            desc_family == "blazer"
            and branch.categories == ["Coat"]
            and re.search(
                r"\b(?:sports?\s+coats?|sport\s+jackets?)\b",
                branch.description,
                re.IGNORECASE,
            )
        ):
            precision_target = "Blazer"

        if precision_target is None and (branch_fams & compatible_families):
            continue

        old_requested = {f for f in branch_fams if f in query_fams}
        old_label = ",".join(branch.categories)
        if precision_target is not None:
            is_allowed = allowed_set is None or precision_target in allowed_set
            is_blocked = (
                _normalize_term(precision_target) in direct_contradictions
                or any(
                    (precision_target == excl)
                    if allowed_set is not None
                    else _free_form_category_matches(precision_target, excl)
                    for excl in excl_cats
                    if _normalize_term(excl) not in direct_contradictions
                )
            )
            target = precision_target if (is_allowed and not is_blocked) else None
            if target is None:
                continue
        else:
            target = _pick_target_category(
                desc_family,
                allowed_set=allowed_set,
                excl_cats=excl_cats,
                direct_contradictions=direct_contradictions,
            )
        if target is not None:
            new_role = _infer_compatible_role([target], branch.role) or branch.role
            candidate_branches = list(updated_branches)
            candidate_branches[idx] = branch.model_copy(
                update={"categories": [target], "role": new_role}
            )
            remaining = [b for i, b in enumerate(candidate_branches) if i not in drop_indices]
            preserves_requested = all(
                _branches_cover_family(remaining, qf) for qf in old_requested
            )
            if preserves_requested and _coverage_preserved(
                remaining,
                parsed_query,
                allowed_set,
                required_categories=hc.required_categories,
                required_materials=hc.required_materials,
            ):
                updated_branches = candidate_branches
                actions.append(f"realigned_branch_category:{old_label}->{target}")
                continue

        # Otherwise try dropping only when >=2 branches survive and coverage holds.
        surviving = [b for i, b in enumerate(updated_branches) if i != idx and i not in drop_indices]
        preserves_requested_drop = all(
            _branches_cover_family(surviving, qf) for qf in old_requested
        )
        if (
            len(surviving) >= 2
            and preserves_requested_drop
            and _coverage_preserved(
                surviving,
                parsed_query,
                allowed_set,
                required_categories=hc.required_categories,
                required_materials=hc.required_materials,
            )
        ):
            drop_indices.add(idx)
            actions.append("dropped_semantically_incoherent_branch")

    if not actions:
        return decision, ()
    final_branches = [b for i, b in enumerate(updated_branches) if i not in drop_indices]
    if not final_branches:
        return decision, ()
    if len(final_branches) >= 2 and not any(b.distinctive for b in final_branches):
        final_branches[0] = final_branches[0].model_copy(update={"distinctive": True})
    new_plan = plan.model_copy(update={"searches": final_branches})
    return decision.model_copy(update={"plan": new_plan}), tuple(actions)


def _levenshtein(left: str, right: str) -> int:
    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)
    prev = list(range(len(right) + 1))
    for i, lc in enumerate(left, start=1):
        curr = [i]
        for j, rc in enumerate(right, start=1):
            cost = 0 if lc == rc else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def canonicalize_lookup_request(
    decision: ExpanderDecision,
    query: str,
) -> tuple[ExpanderDecision, tuple[str, ...]]:
    """Repair concatenated or 1-2 edit typoed cache_key tokens using query/lookup_query."""

    if decision.kind != "lookup" or decision.lookup is None:
        return decision, ()

    lookup = decision.lookup
    q_tokens = [
        tok
        for tok in re.findall(r"[a-z0-9]+", _fold_ascii(query))
        if len(tok) >= 3 and tok not in _LOOKUP_STOPWORDS
    ]
    lq_tokens = [
        tok
        for tok in re.findall(r"[a-z0-9]+", _fold_ascii(lookup.lookup_query))
        if len(tok) >= 3 and tok not in _LOOKUP_STOPWORDS
    ]
    source_seq = q_tokens if q_tokens else lq_tokens
    source_set = set(q_tokens) | set(lq_tokens)
    adjacent_pairs: list[tuple[str, str]] = [
        (q_tokens[i], q_tokens[i + 1]) for i in range(len(q_tokens) - 1)
    ] + [(lq_tokens[i], lq_tokens[i + 1]) for i in range(len(lq_tokens) - 1)]
    if not source_seq:
        return decision, ()

    key_parts = [p for p in lookup.cache_key.split("_") if p]
    repaired_parts: list[str] = []
    changed = False

    for part in key_parts:
        if part in source_set or part in _LOOKUP_STOPWORDS:
            repaired_parts.append(part)
            continue
        # 1. Concatenated adjacent tokens (e.g. "niluferyanya" -> ["nilufer", "yanya"]).
        split_hit: tuple[str, str] | None = None
        for w1, w2 in adjacent_pairs:
            if w1 + w2 == part:
                split_hit = (w1, w2)
                break
        if split_hit is not None:
            repaired_parts.extend(split_hit)
            changed = True
            continue
        # 2. Unique 1-2 edit typo fix for tokens len >= 5 sharing initial char.
        if len(part) >= 5:
            matches: list[tuple[int, str]] = []
            for st in sorted(source_set):
                if len(st) < 5 or st[0] != part[0] or abs(len(st) - len(part)) > 2:
                    continue
                dist = _levenshtein(part, st)
                if 1 <= dist <= 2:
                    matches.append((dist, st))
            if matches:
                matches.sort()
                best_dist, best_tok = matches[0]
                tied = [m for m in matches if m[0] == best_dist]
                if len(tied) == 1:
                    repaired_parts.append(best_tok)
                    changed = True
                    continue
        repaired_parts.append(part)

    raw_query_words = set(re.findall(r"[a-z0-9]+", _fold_ascii(query)))
    while (
        (
            len(repaired_parts) >= 3
            or (len(repaired_parts) == 2 and len(repaired_parts[0]) >= 5)
        )
        and repaired_parts[-1] in _TRAILING_CACHE_FILLERS
        and repaired_parts[-1] not in raw_query_words
    ):
        repaired_parts.pop()
        changed = True

    if not changed:
        return decision, ()
    new_key = "_".join(repaired_parts)
    if (
        new_key == lookup.cache_key
        or not (2 <= len(new_key) <= 80)
        or not re.fullmatch(r"[a-z0-9]+(?:_[a-z0-9]+)*", new_key)
    ):
        return decision, ()
    new_lookup = lookup.model_copy(update={"cache_key": new_key})
    return (
        decision.model_copy(update={"lookup": new_lookup}),
        (f"canonicalized_lookup_cache_key:{lookup.cache_key}->{new_key}",),
    )


def _run_guardrail_pass(
    raw_text: str,
    query: str,
    *,
    allowed_categories: Sequence[str] | None,
    grounding_state: GroundingState,
    user_taste_summary: str | None,
    finish_reason: str | None,
) -> tuple[str, tuple[str, ...], tuple[str, ...], bool, tuple[str, ...], str | None]:
    anomalies_list = list(
        detect_generation_anomalies(raw_text, finish_reason=finish_reason)
    )
    report = validate_decision_against_query(
        raw_text,
        query,
        allowed_categories=allowed_categories,
        contract_version="v2",
        grounding_state=grounding_state,
    )
    if (
        report.decision is None
        and "empty_output" not in anomalies_list
        and "invalid_json" not in anomalies_list
        and "invalid_envelope" not in anomalies_list
    ):
        anomalies_list.append("invalid_envelope")
    anomalies = tuple(anomalies_list)
    actions: list[str] = []
    out_raw = raw_text
    decision_kind: str | None = report.decision.kind if report.decision else None
    valid = report.valid
    errors = list(report.errors)

    if report.decision is not None and report.decision.kind == "plan":
        d1, a1 = enforce_constraint_provenance(
            report.decision,
            query,
            allowed_categories=allowed_categories,
            user_taste_summary=user_taste_summary,
        )
        d2, a2 = resolve_plan_contradictions(
            d1,
            query,
            allowed_categories=allowed_categories,
        )
        d2b, a2b = repair_explicit_jeans_denim(
            d2,
            query,
            allowed_categories=allowed_categories,
        )
        d3, a3 = repair_branch_semantics(
            d2b,
            query,
            allowed_categories=allowed_categories,
        )
        actions.extend(a1)
        actions.extend(a2)
        actions.extend(a2b)
        actions.extend(a3)
        if actions:
            out_raw = json.dumps(d3.model_dump(), ensure_ascii=False)
            report = validate_decision_against_query(
                out_raw,
                query,
                allowed_categories=allowed_categories,
                contract_version="v2",
                grounding_state=grounding_state,
            )
            valid = report.valid
            errors = list(report.errors)
            decision_kind = report.decision.kind if report.decision else None
        final_decision = report.decision if report.decision is not None else d3
        sem_errors = find_branch_category_description_mismatches(
            final_decision, allowed_categories=allowed_categories
        )
        if sem_errors:
            valid = False
            errors.extend(sem_errors)
    elif report.decision is not None and report.decision.kind == "lookup":
        d_lk, a_lk = canonicalize_lookup_request(report.decision, query)
        actions.extend(a_lk)
        if actions:
            out_raw = json.dumps(d_lk.model_dump(), ensure_ascii=False)
            report = validate_decision_against_query(
                out_raw,
                query,
                allowed_categories=allowed_categories,
                contract_version="v2",
                grounding_state=grounding_state,
            )
            valid = report.valid
            errors = list(report.errors)
            decision_kind = report.decision.kind if report.decision else None

    return out_raw, tuple(actions), anomalies, valid, tuple(errors), decision_kind


def apply_serving_guardrails(
    raw_text: str,
    query: str,
    *,
    allowed_categories: Sequence[str] | None = None,
    grounding_state: GroundingState = "none",
    user_taste_summary: str | None = None,
    finish_reason: str | None = None,
    retry_fn: RetryFn | None = None,
) -> tuple[str, GuardrailReport]:
    """Apply Guardrails #1, #2, and #4 with bounded 1-shot retry and safe clarify fallback."""

    direct_contradictions = detect_direct_query_contradictions(query)
    out_raw, actions, anomalies, valid, errors, decision_kind = _run_guardrail_pass(
        raw_text,
        query,
        allowed_categories=allowed_categories,
        grounding_state=grounding_state,
        user_taste_summary=user_taste_summary,
        finish_reason=finish_reason,
    )
    blocking_initial = (
        bool(set(anomalies) & _BLOCKING_ANOMALIES)
        or not valid
        or (bool(direct_contradictions) and decision_kind != "clarify")
    )
    retry_attempted = False
    retry_succeeded = False
    fallback_used = False

    if blocking_initial and retry_fn is not None:
        retry_attempted = True
        retry_raw, retry_finish = retry_fn()
        r_out, r_actions, r_anomalies, r_valid, r_errors, r_kind = _run_guardrail_pass(
            retry_raw,
            query,
            allowed_categories=allowed_categories,
            grounding_state=grounding_state,
            user_taste_summary=user_taste_summary,
            finish_reason=retry_finish,
        )
        r_blocking = bool(set(r_anomalies) & _BLOCKING_ANOMALIES)
        r_resolves_contradiction = (not direct_contradictions) or (r_kind == "clarify")
        if r_valid and not r_blocking and r_resolves_contradiction:
            retry_succeeded = True
            out_raw = r_out
            actions = (*actions, "retry_adopted", *r_actions)
            anomalies = r_anomalies
            valid = r_valid
            errors = r_errors
            decision_kind = r_kind

    has_blocking_final = (decision_kind is None) or bool(
        set(anomalies) & _BLOCKING_ANOMALIES
    )
    if has_blocking_final:
        out_raw = _safe_clarify_fallback(query)
        actions = (*actions, "safe_clarify_fallback")
        fallback_used = True
        valid = False
        errors = tuple(
            f"fallback_after_anomaly:{a}"
            for a in (anomalies or ("invalid_envelope",))
        )
    elif direct_contradictions and decision_kind != "clarify":
        fallback_raw = _safe_contradiction_clarify(query)
        fb_report = validate_decision_against_query(
            fallback_raw,
            query,
            allowed_categories=allowed_categories,
            contract_version="v2",
            grounding_state=grounding_state,
        )
        out_raw = fallback_raw
        actions = (*actions, "direct_contradiction_clarify")
        fallback_used = True
        valid = fb_report.valid
        errors = fb_report.errors
    elif direct_contradictions and decision_kind == "clarify":
        clarify_question = ""
        try:
            parsed_clarify = json.loads(out_raw)
            if isinstance(parsed_clarify, dict):
                clarify_question = str(parsed_clarify.get("question") or "")
        except json.JSONDecodeError:
            clarify_question = ""
        if not re.search(
            r"contradic|conflict|incompatib|opuest|prefieres|mantener o|quitar|excluir|"
            r"keep or|exclude|either|instead|both|ambas|sin\s+\w+\s+o|without",
            clarify_question,
            re.IGNORECASE,
        ):
            fallback_raw = _safe_contradiction_clarify(query)
            fb_report = validate_decision_against_query(
                fallback_raw,
                query,
                allowed_categories=allowed_categories,
                contract_version="v2",
                grounding_state=grounding_state,
            )
            out_raw = fallback_raw
            actions = (*actions, "normalized_contradiction_clarify")
            valid = fb_report.valid
            errors = fb_report.errors

    return out_raw, GuardrailReport(
        actions=actions,
        anomalies=anomalies,
        retry_attempted=retry_attempted,
        retry_succeeded=retry_succeeded,
        fallback_used=fallback_used,
        final_valid=valid,
        final_errors=errors,
    )


def _sha256_file(path: Path | None) -> str | None:
    if path is None or not path.is_file():
        return None
    with path.open("rb") as handle:
        return "sha256:" + hashlib.file_digest(handle, "sha256").hexdigest()


def _git_status_info(repo_root: Path) -> tuple[str | None, bool | None]:
    try:
        head_proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        status_proc = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        head = head_proc.stdout.strip() if head_proc.returncode == 0 else None
        dirty = bool(status_proc.stdout.strip()) if status_proc.returncode == 0 else None
        return head, dirty
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
        return None, None


def build_eval_version_manifest(
    *,
    evaluator_path: Path,
    model: str,
    backend: str,
    glossary_path: Path | None = None,
    use_external_glossary: bool = False,
    apply_guardrails: bool = False,
    inference_params: Mapping[str, Any] | None = None,
    prompt_path: Path = DEFAULT_V2_PROMPT_PATH,
) -> dict[str, Any]:
    """Emit cryptographic and git provenance metadata for reproducible evaluations."""

    git_head, git_dirty = _git_status_info(REPO_ROOT)
    model_path = Path(model)
    model_sha256 = _sha256_file(model_path) if model_path.is_file() else None
    return {
        "prompt_path": str(prompt_path),
        "prompt_sha256": _sha256_file(prompt_path),
        "glossary_path": str(glossary_path) if glossary_path is not None else None,
        "glossary_sha256": _sha256_file(glossary_path),
        "evaluator_path": str(evaluator_path),
        "evaluator_sha256": _sha256_file(evaluator_path),
        "guardrails_sha256": _sha256_file(Path(__file__).resolve()),
        "git_head": git_head,
        "git_dirty": git_dirty,
        "model": model,
        "model_sha256": model_sha256,
        "backend": backend,
        "use_external_glossary": use_external_glossary,
        "apply_guardrails": apply_guardrails,
        "inference_params": dict(inference_params or {}),
    }
