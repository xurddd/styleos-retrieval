"""Curated bilingual Spanish and global cultural fashion glossary for teacher grounding."""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from styleos.expander.synthetic_data import (
    GENERAL_ECOMMERCE_CATEGORIES,
    HM_MENSWEAR_CATEGORIES,
)
from styleos.retrieval.constraints import extract_constraints

DEFAULT_GLOSSARY_PATH: Path = (
    Path(__file__).resolve().parents[3]
    / "configs"
    / "expander"
    / "cultural-glossary-v1.json"
)

GlossaryRegion = Literal["es", "global"]


@dataclass(frozen=True, slots=True)
class CulturalStyleCard:
    """Structured fashion style card for Spanish and global core aesthetics."""

    style_id: str
    family_id: str
    region: GlossaryRegion
    display_name_es: str
    display_name_en: str
    aliases_es: tuple[str, ...]
    aliases_en: tuple[str, ...]
    anchor_garments: tuple[str, ...]
    supporting_garments: tuple[str, ...]
    materials: tuple[str, ...]
    palette: tuple[str, ...]
    silhouettes: tuple[str, ...]
    avoid_cues: tuple[str, ...]


def _require_non_empty_str(raw: dict[str, Any], field: str, style_label: str) -> str:
    value = raw.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"Cultural glossary card '{style_label}' requires non-empty string '{field}'"
        )
    return value.strip()


def _require_non_empty_str_tuple(
    raw: dict[str, Any], field: str, style_label: str
) -> tuple[str, ...]:
    value = raw.get(field)
    if not isinstance(value, list) or not value:
        raise ValueError(
            f"Cultural glossary card '{style_label}' requires non-empty list '{field}'"
        )
    cleaned: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(
                f"Cultural glossary card '{style_label}' has invalid entry in '{field}'"
            )
        cleaned.append(item.strip())
    return tuple(cleaned)


def load_cultural_glossary(
    path: Path = DEFAULT_GLOSSARY_PATH,
) -> tuple[CulturalStyleCard, ...]:
    """Load and validate cultural style cards from JSON."""

    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"Cultural glossary root must be a JSON object: {path}")
    styles = payload.get("styles")
    if not isinstance(styles, list) or not styles:
        raise ValueError(f"Cultural glossary requires a non-empty 'styles' list: {path}")

    seen_ids: set[str] = set()
    cards: list[CulturalStyleCard] = []
    for index, raw in enumerate(styles):
        if not isinstance(raw, dict):
            raise TypeError(f"Cultural glossary entry at index {index} must be an object")
        style_label = str(raw.get("style_id") or f"index:{index}")
        style_id = _require_non_empty_str(raw, "style_id", style_label)
        if style_id in seen_ids:
            raise ValueError(f"Duplicate style_id in cultural glossary: {style_id}")
        seen_ids.add(style_id)

        region_raw = _require_non_empty_str(raw, "region", style_id)
        if region_raw not in ("es", "global"):
            raise ValueError(
                f"Cultural glossary card '{style_id}' has invalid region '{region_raw}'"
            )
        region: GlossaryRegion = "es" if region_raw == "es" else "global"

        cards.append(
            CulturalStyleCard(
                style_id=style_id,
                family_id=_require_non_empty_str(raw, "family_id", style_id),
                region=region,
                display_name_es=_require_non_empty_str(raw, "display_name_es", style_id),
                display_name_en=_require_non_empty_str(raw, "display_name_en", style_id),
                aliases_es=_require_non_empty_str_tuple(raw, "aliases_es", style_id),
                aliases_en=_require_non_empty_str_tuple(raw, "aliases_en", style_id),
                anchor_garments=_require_non_empty_str_tuple(
                    raw, "anchor_garments", style_id
                ),
                supporting_garments=_require_non_empty_str_tuple(
                    raw, "supporting_garments", style_id
                ),
                materials=_require_non_empty_str_tuple(raw, "materials", style_id),
                palette=_require_non_empty_str_tuple(raw, "palette", style_id),
                silhouettes=_require_non_empty_str_tuple(raw, "silhouettes", style_id),
                avoid_cues=_require_non_empty_str_tuple(raw, "avoid_cues", style_id),
            )
        )
    return tuple(cards)


def glossary_by_id(
    cards_or_path: Sequence[CulturalStyleCard] | Path | None = None,
) -> dict[str, CulturalStyleCard]:
    """Index cultural style cards by style_id."""

    if cards_or_path is None:
        cards = load_cultural_glossary(DEFAULT_GLOSSARY_PATH)
    elif isinstance(cards_or_path, Path):
        cards = load_cultural_glossary(cards_or_path)
    else:
        cards = tuple(cards_or_path)
    return {card.style_id: card for card in cards}


def format_teacher_glossary_hint(card: CulturalStyleCard) -> str:
    """Format a compact English style fact sheet strictly for teacher SFT grounding."""

    return (
        f"Style card [{card.style_id} | region={card.region}]: "
        f"{card.display_name_en} (ES: {card.display_name_es}). "
        f"Anchor garments: {', '.join(card.anchor_garments)}. "
        f"Supporting garments: {', '.join(card.supporting_garments)}. "
        f"Materials: {', '.join(card.materials)}. "
        f"Palette: {', '.join(card.palette)}. "
        f"Silhouettes: {', '.join(card.silhouettes)}. "
        f"Off-style cues: {', '.join(card.avoid_cues)}."
    )


def _normalize_glossary_text(value: str) -> str:
    decomposed = unicodedata.normalize("NFKD", value)
    ascii_text = decomposed.encode("ascii", "ignore").decode("ascii").casefold()
    return re.sub(r"\s+", " ", ascii_text).strip()


_CONTEXT_SENSITIVE_SINGLE_TERMS: frozenset[str] = frozenset(
    {"cayetano", "malasana"}
)
_UMBRELLA_STYLE_IDS: frozenset[str] = frozenset(
    {
        "streetwear",
        "preppy",
        "grunge",
        "punk",
        "skater",
        "athleisure",
        "normcore",
        "techwear",
    }
)
_STYLE_PREFIX_TEMPLATE = (
    r"\b(?:estilo|rollo|look|estetica|modo|vibe|onda|style|aesthetic)\s+(?:de\s+)?{term}\b"
)
_CULTURAL_PERSONA_PREFIX_TEMPLATE = (
    r"\b(?:modern[oa]s?|hipster|alternativ[oa]s?|indie)\s+(?:de|en|por)\s+(?:el\s+|la\s+)?{term}\b"
)
_PERSON_CONTEXT_TEMPLATE = (
    r"(?:\b(?:mi\s+)?(?:primo|prima|hermano|hermana|amigo|amiga|tio|tia|padre|madre|"
    r"novio|novia|hijo|hija|sobrino|sobrina|jefe|companero|senor|don|cousin|brother|"
    r"sister|friend|uncle|dad|father|boyfriend|son|boss)\s+{term}\b"
    r"|\b(?:regalo\s+para|para(?:\s+mi\s+\w+)?|(?:birthday\s+)?gift\s+for(?:\s+my\s+\w+)?|"
    r"present\s+for(?:\s+my\s+\w+)?|for\s+my\s+\w+)\s+{term}\b"
    r"|\b(?:cumpleanos|santo|boda)\s+de\s+{term}\b)"
)
_LOCATION_CONTEXT_TEMPLATE = (
    r"\b(?:parque|plaza|calle|avenida|barrio|zona|tienda|mercado|metro|estacion|"
    r"cerca\s+de|por|en|near|around|park|square|street|neighborhood|district|in)"
    r"\s+(?:el\s+|la\s+|de\s+|the\s+)?{term}\b"
)


def _build_known_fashion_and_query_tokens() -> frozenset[str]:
    static_tokens = (
        # Spanish & English stopwords / framing / intent words
        "para", "pero", "como", "algo", "ropa", "look", "looks", "outfit", "outfits",
        "estilo", "rollo", "estetica", "moda", "prenda", "prendas", "conjunto",
        "conjuntos", "diario", "semana", "tarde", "noche", "verano", "invierno",
        "otono", "primavera", "entretiempo", "menos", "hasta", "tope", "presupuesto",
        "euros", "euro", "sin", "nada", "evitar", "quiero", "busco", "necesito",
        "dame", "arma", "ponme", "with", "without", "avoid", "skip", "from", "that",
        "this", "what", "wear", "wearing", "daily", "everyday", "summer", "winter",
        "autumn", "fall", "spring", "weekend", "work", "office", "oficina", "dinner",
        "cena", "wedding", "boda", "party", "fiesta", "concert", "concierto", "rain",
        "lluvia", "travel", "viaje", "city", "ciudad", "casual", "formal", "smart",
        "relaxed", "relajado", "relajada", "clean", "limpio", "limpia", "under",
        "below", "above", "over", "more", "than", "budget", "size", "style", "vibe",
        "aesthetic", "modern", "moderno", "moderna", "classic", "clasico", "clasica",
        "urban", "urbano", "urbana", "minimal", "minimalista", "street", "retro",
        "vintage", "sport", "sporty", "deportivo", "deportiva", "running", "trail",
        "layers", "layer", "layering", "capas", "piece", "pieces", "item", "items",
        "fit", "corte", "holgado", "holgada", "recto", "recta", "ancho", "ancha",
        "ajustado", "ajustada", "slim", "regular", "wide", "straight", "loose",
        "boxy", "cropped", "oversize", "oversized", "baggy", "heavyweight", "light",
        "ligero", "ligera", "warm", "fresco", "fresca", "breathable", "waterproof",
        "impermeable", "tecnico", "tecnica", "technical", "functional", "funcional",
        "unstructured", "tailored", "entallado", "pleated", "pinzas", "cuadros",
        "checked", "rayas", "striped", "plain", "liso", "lisa", "solid",
        # Garments (ES + EN)
        "camisa", "camisas", "camiseta", "camisetas", "sobrecamisa", "sobrecamisas",
        "polo", "polos", "punto", "jersey", "jerseis", "sueter", "sudadera",
        "sudaderas", "capucha", "chaqueta", "chaquetas", "cazadora", "abrigo",
        "abrigos", "gabardina", "parka", "bomber", "blazer", "americana",
        "americanas", "chaleco", "chalecos", "traje", "pantalon", "pantalones",
        "vaquero", "vaqueros", "chino", "chinos", "cargo", "shorts", "bermudas",
        "zapatillas", "zapatos", "botas", "botines", "mocasines", "derby", "loafers",
        "sneakers", "trainers", "boots", "gorra", "gorras", "gorro", "gorros",
        "sombrero", "corbata", "bufanda", "cinturon", "bolso", "mochila", "tote",
        "gafas", "reloj", "shirt", "shirts", "overshirt", "sweater", "sweaters",
        "cardigan", "hoodie", "hoodies", "sweatshirt", "jacket", "jackets", "coat",
        "overcoat", "trousers", "pants", "jeans", "denim", "tee", "tees", "footwear",
        "shoes", "shoe", "cap", "caps", "beanie", "scarf", "belt", "bag", "backpack",
        "sunglasses", "watch", "waistcoat", "vest", "gilet", "tie", "hood", "logo",
        "logos", "print", "prints", "grafico", "graficos", "branding",
        # Fabrics & materials (ES + EN)
        "lino", "linen", "pana", "corduroy", "sarga", "twill", "algodon", "cotton",
        "lana", "wool", "merino", "cachemir", "cashmere", "cuero", "piel", "leather",
        "ante", "suede", "franela", "flannel", "knit", "knitwear", "nylon", "nailon",
        "fleece", "canvas", "lona", "poplin", "oxford", "selvedge", "silk", "seda",
        "polyester", "poliester", "jersey",
        # Colors (ES + EN)
        "negro", "negra", "negros", "negras", "black", "blanco", "blanca", "blancos",
        "white", "crudo", "ecru", "beige", "beis", "arena", "sand", "camel", "gris",
        "grises", "grey", "gray", "charcoal", "azul", "azules", "blue", "marino",
        "navy", "celeste", "verde", "verdes", "green", "oliva", "olive", "caqui",
        "khaki", "marron", "marrones", "brown", "rojo", "roja", "red", "burgundy",
        "burdeos", "granate", "rosa", "pink", "amarillo", "yellow", "naranja",
        "orange", "pastel", "neutro", "neutra", "neutral", "oscuro", "oscura",
        "dark", "claro", "clara", "pale", "stone", "cream", "crema",
        # Umbrella style tokens themselves
        "streetwear", "preppy", "grunge", "punk", "skater", "athleisure", "normcore",
        "techwear", "gorpcore", "minimal", "indie", "vintage", "archive", "workwear",
        "quiet", "luxury", "money", "academia", "casual", "menswear", "womenswear",
        "hombre", "mujer", "chico", "chica",
        # Common ES/EN shopping adjectives, verbs, occasions, and modifiers
        "discreto", "discreta", "barato", "barata", "caro", "cara", "economico",
        "economica", "asequible", "viajar", "trabajar", "salir", "cenar", "correr",
        "caminar", "pasear", "vestir", "combinar", "elegante", "comodo", "comoda",
        "sencillo", "sencilla", "practico", "practica", "versatil", "juvenil",
        "bonito", "bonita", "bueno", "buena", "mejor", "nuevo", "nueva", "largo",
        "larga", "corto", "corta", "fino", "fina", "grueso", "gruesa", "suave",
        "frio", "calor", "playa", "montana", "campo", "universidad", "clase",
        "reunion", "entrevista", "paseo", "finde", "viernes", "sabado", "domingo",
        "lunes", "joven", "chaval", "cheap", "affordable", "expensive", "discreet",
        "subtle", "travel", "traveling", "travelling", "commute", "commuting",
        "working", "walking", "hiking", "cycling", "going", "looking", "want",
        "need", "find", "show", "give", "make", "build", "suggest", "recommend",
        "comfortable", "versatile", "practical", "stylish", "sleek", "sharp",
        "polished", "effortless", "chic", "cool", "nice", "best", "good", "great",
        "simple", "short", "long", "heavy", "thick", "thin", "soft", "bright",
        "muted", "earthy", "monochrome", "printed", "plaid", "floral", "textured",
        "washed", "faded", "distressed", "matte", "windproof", "thermal", "stretch",
        "padded", "quilted", "lined", "hooded", "sleeveless", "fitted", "unisex",
        "alternative", "edgy", "contemporary", "weekday", "evening", "morning",
        "weather", "outdoor", "indoor", "holiday", "vacation", "trip", "event",
        "date", "club", "brunch", "lunch", "festival",
    )
    tokens = set(static_tokens)
    for cat in (*HM_MENSWEAR_CATEGORIES, *GENERAL_ECOMMERCE_CATEGORIES):
        folded = _normalize_glossary_text(cat)
        for tok in re.findall(r"[a-z0-9]+", folded):
            if len(tok) >= 3:
                tokens.add(tok)
    return frozenset(tokens)


_KNOWN_FASHION_AND_QUERY_TOKENS: frozenset[str] = _build_known_fashion_and_query_tokens()


def _is_suppressed_context_sensitive_term(term: str, normalized_query: str) -> bool:
    escaped = re.escape(term)
    if re.search(_STYLE_PREFIX_TEMPLATE.format(term=escaped), normalized_query):
        return False
    if re.search(
        _CULTURAL_PERSONA_PREFIX_TEMPLATE.format(term=escaped), normalized_query
    ):
        return False
    if re.search(_PERSON_CONTEXT_TEMPLATE.format(term=escaped), normalized_query):
        return True
    return bool(re.search(_LOCATION_CONTEXT_TEMPLATE.format(term=escaped), normalized_query))


def _token_in_known_vocabulary(tok: str) -> bool:
    if tok in _KNOWN_FASHION_AND_QUERY_TOKENS:
        return True
    if tok.endswith("s") and tok[:-1] in _KNOWN_FASHION_AND_QUERY_TOKENS:
        return True
    return tok.endswith("es") and tok[:-2] in _KNOWN_FASHION_AND_QUERY_TOKENS


def _has_unknown_brand_or_entity_token(term: str, normalized_query: str) -> bool:
    term_tokens = set(re.findall(r"[a-z0-9]+", term))
    for tok in re.findall(r"[a-z]+", normalized_query):
        if len(tok) < 4 or tok in term_tokens:
            continue
        if not _token_in_known_vocabulary(tok):
            return True
    return False


def _card_context_term_suppressed(card: CulturalStyleCard, normalized_query: str) -> bool:
    if card.style_id in _CONTEXT_SENSITIVE_SINGLE_TERMS:
        term = card.style_id
        if re.search(
            rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", normalized_query
        ) and _is_suppressed_context_sensitive_term(term, normalized_query):
            return True
    return False


def match_cultural_glossary_cards(
    query: str, cards: Sequence[CulturalStyleCard] | None = None
) -> tuple[CulturalStyleCard, ...]:
    """Match editable cultural style cards using boundaries and context guards."""

    normalized_query = _normalize_glossary_text(query)
    if not normalized_query:
        return ()
    positive_query = _RUNTIME_NEG_SPAN_RE.sub(" ", normalized_query)
    pool = load_cultural_glossary(DEFAULT_GLOSSARY_PATH) if cards is None else tuple(cards)
    matches_by_id: dict[str, tuple[int, str, CulturalStyleCard]] = {}
    for card in pool:
        if _card_context_term_suppressed(card, normalized_query):
            continue
        candidates = (
            card.display_name_es,
            card.display_name_en,
            *card.aliases_es,
            *card.aliases_en,
        )
        best_len = 0
        best_term = ""
        for raw_term in candidates:
            term = _normalize_glossary_text(raw_term)
            if len(term) < 3:
                continue
            if not re.search(
                rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", positive_query
            ):
                continue
            if (
                " " not in term
                and term in _CONTEXT_SENSITIVE_SINGLE_TERMS
                and _is_suppressed_context_sensitive_term(term, normalized_query)
            ):
                continue
            if len(term) > best_len:
                best_len = len(term)
                best_term = term
        if best_len > 0:
            matches_by_id[card.style_id] = (best_len, best_term, card)

    if not matches_by_id:
        return ()

    has_non_umbrella = any(
        style_id not in _UMBRELLA_STYLE_IDS for style_id in matches_by_id
    )
    filtered: list[tuple[int, CulturalStyleCard]] = []
    for style_id, (match_len, matched_term, card) in matches_by_id.items():
        if (
            not has_non_umbrella
            and style_id in _UMBRELLA_STYLE_IDS
            and _has_unknown_brand_or_entity_token(matched_term, normalized_query)
        ):
            continue
        filtered.append((match_len, card))

    ordered = sorted(filtered, key=lambda pair: (-pair[0], pair[1].style_id))
    return tuple(card for _len, card in ordered)


_RUNTIME_NEG_SPAN_RE = re.compile(
    r"\b(?:sin|nada\s+de|evitar|no\s+quiero|ni|without|avoid(?:ing)?|skip|"
    r"excluding|exclude|free\s+of|no)\b\s+"
    r"((?:(?!\b(?:pero|but|aunque|although|however|excepto|salvo|except)\b)[^.;!?\n])+)",
    re.IGNORECASE,
)
_RUNTIME_EXCLUSION_ALIAS_GROUPS: tuple[tuple[str, ...], ...] = (
    ("blazer", "blazers", "americana", "americanas", "suit jacket", "tailored jacket"),
    ("tie", "ties", "corbata", "corbatas", "necktie", "neckties"),
    ("waistcoat", "waistcoats", "chaleco", "chalecos", "vest", "vests", "gilet", "gilets"),
    ("leather", "cuero", "piel", "suede", "ante", "leatherette", "faux leather"),
    ("wool", "lana", "merino", "cashmere", "cachemir", "tweed", "woolen", "woollen"),
    ("silk", "seda"),
    ("satin", "saten", "raso"),
    ("cotton", "algodon"),
    ("linen", "lino"),
    ("corduroy", "cord", "pana"),
    ("flannel", "franela"),
    ("nylon", "nailon"),
    ("polyester", "poliester"),
    ("velvet", "velour", "terciopelo"),
    ("twill", "sarga"),
    ("canvas", "lona"),
    ("fleece", "polar"),
    ("knit", "knitted", "knitwear", "punto"),
    ("poplin", "popelin"),
    ("mesh", "malla", "rejilla"),
    ("cupro",),
    ("viscose", "viscosa", "rayon"),
    ("sneakers", "sneaker", "zapatillas", "zapatilla", "trainers", "trainer"),
    ("boots", "boot", "botas", "bota", "chelsea", "booties", "bootie", "botines", "botin"),
    ("jeans", "jean", "vaqueros", "vaquero", "denim"),
    ("cap", "caps", "gorra", "gorras", "baseball cap"),
    ("beanie", "beanies", "gorro", "gorros", "knit hat", "hat", "hats", "sombrero", "sombreros"),
    ("hoodie", "hoodies", "sudadera", "sudaderas", "sweatshirt", "sweatshirts", "hood", "hooded"),
    ("logos", "logo", "logotipo", "logotipos", "print", "prints", "printed", "graphic", "graphics", "branding"),
    ("polo", "polos", "polo shirt"),
    ("loafers", "loafer", "mocasines", "mocasin"),
    ("shorts", "short", "bermudas", "bermuda"),
    ("shirt", "shirts", "camisa", "camisas", "oxford shirt", "button-down", "button down"),
    ("t-shirt", "t-shirts", "tee", "tees", "camiseta", "camisetas"),
    ("sweater", "sweaters", "jersey", "jerseis", "jumper", "jumpers"),
    ("cardigan", "cardigans"),
    ("jacket", "jackets", "chaqueta", "chaquetas", "cazadora", "cazadoras"),
    ("coat", "coats", "overcoat", "overcoats", "trench", "abrigo", "abrigos", "gabardina"),
    ("trousers", "trouser", "pants", "pant", "pantalon", "pantalones"),
    ("chinos", "chino"),
    ("belt", "belts", "cinturon", "cinturones"),
    ("scarf", "scarves", "bufanda", "bufandas"),
    ("bag", "bags", "bolso", "bolsos", "tote", "backpack", "mochila"),
    ("sunglasses", "gafas"),
    ("sandals", "sandal", "sandalias", "sandalia"),
    ("derby", "derbies", "brogues", "brogue"),
    ("suit", "suits", "traje", "trajes"),
    ("skirt", "skirts", "falda", "faldas"),
    ("dress", "dresses", "vestido", "vestidos"),
)


def _alias_in_text(text: str, alias: str) -> bool:
    norm_alias = _normalize_glossary_text(alias)
    if not norm_alias:
        return False
    return (
        re.search(rf"(?<![a-z0-9]){re.escape(norm_alias)}(?![a-z0-9])", text)
        is not None
    )


def _extract_runtime_excluded_aliases(query: str) -> frozenset[str]:
    norm_query = _normalize_glossary_text(query)
    parsed = extract_constraints(query)
    raw_terms: list[str] = [*parsed.excluded_types, *parsed.excluded_terms]
    if parsed.no_prominent_logos:
        raw_terms.extend(("logo", "print", "graphic", "branding"))
    spans = [m.group(1).strip() for m in _RUNTIME_NEG_SPAN_RE.finditer(norm_query)]
    if re.search(r"\b(?:unbranded|logo[- ]free|no[- ]logo)\b", norm_query):
        spans.append("logo branding")

    excluded: set[str] = set()
    for group in _RUNTIME_EXCLUSION_ALIAS_GROUPS:
        hit_span = any(
            _alias_in_text(span, alias) for span in spans for alias in group
        )
        hit_parsed = any(
            _alias_in_text(_normalize_glossary_text(term), alias)
            for term in raw_terms
            for alias in group
        )
        if hit_span or hit_parsed:
            excluded.update(_normalize_glossary_text(alias) for alias in group)

    for term in raw_terms:
        norm_term = _normalize_glossary_text(term)
        if len(norm_term) >= 3:
            excluded.add(norm_term)
    return frozenset(excluded)


def _filter_glossary_entries(
    entries: Sequence[str], excluded_aliases: frozenset[str]
) -> tuple[str, ...]:
    if not excluded_aliases:
        return tuple(entries)
    kept: list[str] = []
    for entry in entries:
        norm_entry = _normalize_glossary_text(entry)
        if any(_alias_in_text(norm_entry, alias) for alias in excluded_aliases):
            continue
        kept.append(entry)
    return tuple(kept)


def format_runtime_glossary_context(
    cards: Sequence[CulturalStyleCard],
    *,
    query: str | None = None,
) -> str | None:
    """Format affirmative English style grounding from matched glossary cards for inference."""

    if not cards:
        return None
    excluded_aliases = (
        _extract_runtime_excluded_aliases(query) if query else frozenset()
    )
    parts: list[str] = []
    for card in cards:
        anchors = _filter_glossary_entries(card.anchor_garments, excluded_aliases)
        supporting = _filter_glossary_entries(
            card.supporting_garments, excluded_aliases
        )
        materials = _filter_glossary_entries(card.materials, excluded_aliases)
        silhouettes = _filter_glossary_entries(card.silhouettes, excluded_aliases)
        if not anchors and not supporting and not materials:
            continue
        clauses: list[str] = []
        if anchors:
            clauses.append(f"anchor garments include {', '.join(anchors)}")
        if supporting:
            clauses.append(f"supporting garments include {', '.join(supporting)}")
        if materials:
            clauses.append(
                "suggested fabrics (optional context, never hard_constraints.required_materials "
                f"unless explicitly requested in Query): {', '.join(materials)}"
            )
        if card.palette:
            clauses.append(f"palette includes {', '.join(card.palette)}")
        if silhouettes:
            clauses.append(f"silhouettes include {', '.join(silhouettes)}")
        parts.append(f"{card.display_name_en}: {'; '.join(clauses)}.")
    return " ".join(parts) if parts else None
