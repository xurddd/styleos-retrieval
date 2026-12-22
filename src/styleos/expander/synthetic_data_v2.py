"""Deterministic, leakage-free bilingual v2 seed generator for 3-way expander SFT."""

from __future__ import annotations

import hashlib
import json
import random
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any, Literal

from styleos.expander.cultural_glossary import (
    CulturalStyleCard,
    format_teacher_glossary_hint,
    load_cultural_glossary,
)
from styleos.expander.synthetic_data import (
    GENERAL_ECOMMERCE_CATEGORIES,
    HM_MENSWEAR_CATEGORIES,
    TaxonomyMode,
    categories_for_mode,
    normalize_for_dedup,
)
from styleos.retrieval.constraints import extract_constraints

SeedSliceV2 = Literal[
    "direct_attributes_es_en",
    "core_cultural_es_global",
    "entity_lookup_pass1",
    "grounded_lookup_pass2",
    "clarify_ambiguous_or_nonsense",
    "grounded_no_results_pass2",
    "personalized_with_taste_profile",
]

DecisionKindV2 = Literal["plan", "lookup", "clarify"]
EntityTypeV2 = Literal[
    "person", "character", "media", "band", "brand", "microtrend", "event"
]

_VALID_ENTITY_TYPES: frozenset[str] = frozenset(
    {"person", "character", "media", "band", "brand", "microtrend", "event"}
)
_TAXONOMY_MODES: tuple[TaxonomyMode, ...] = ("hm_menswear", "general_ecommerce", "open")

_SLICE_WEIGHTS: dict[SeedSliceV2, float] = {
    "direct_attributes_es_en": 0.18,
    "core_cultural_es_global": 0.24,
    "entity_lookup_pass1": 0.22,
    "grounded_lookup_pass2": 0.16,
    "clarify_ambiguous_or_nonsense": 0.09,
    "grounded_no_results_pass2": 0.06,
    "personalized_with_taste_profile": 0.05,
}


_FAMILY_PREFIX_RE = re.compile(r"^(?:(?:v2|ent|gnd|nr|cult|aest|style):)+")


def normalize_family_id(family_id: str) -> str:
    """Strip namespace prefixes and normalize a family/entity ID to lowercase [a-z0-9_]+."""

    folded = (
        unicodedata.normalize("NFKD", family_id.strip().casefold())
        .encode("ascii", "ignore")
        .decode("ascii")
    )
    stripped = _FAMILY_PREFIX_RE.sub("", folded)
    return re.sub(r"[^a-z0-9_]+", "_", stripped).strip("_")


def _content_seed_id(
    *,
    slice_name: SeedSliceV2,
    language: Literal["es", "en"],
    taxonomy_mode: TaxonomyMode,
    query: str,
    retrieved_context: str | None,
    user_taste_summary: str | None,
) -> str:
    """Return a deterministic content-derived seed_id independent of seed order or count."""

    canonical_payload = json.dumps(
        [
            slice_name,
            language,
            taxonomy_mode,
            query,
            retrieved_context or "",
            user_taste_summary or "",
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(canonical_payload.encode("utf-8")).hexdigest()[:12]
    return f"seed-v2-{digest}"


@dataclass(frozen=True, slots=True)
class SeedQueryV2:
    """Single v2 SFT seed supporting 3-way routing, Pass-2 grounding, and taste hooks."""

    seed_id: str
    family_id: str
    slice: SeedSliceV2
    language: Literal["es", "en"]
    taxonomy_mode: TaxonomyMode
    allowed_categories: tuple[str, ...] | None
    query: str
    expected_kind: DecisionKindV2
    retrieved_context: str | None
    user_taste_summary: str | None
    teacher_glossary_hint: str | None
    contrastive_pair_id: str | None
    expected_cache_key: str | None
    expected_entity_type: str | None
    canonical_entity_id: str | None = None

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["allowed_categories"] = (
            list(self.allowed_categories)
            if self.allowed_categories is not None
            else None
        )
        return payload


@dataclass(frozen=True, slots=True)
class _SeedCandidate:
    family_id: str
    slice: SeedSliceV2
    language: Literal["es", "en"]
    taxonomy_mode: TaxonomyMode
    query: str
    expected_kind: DecisionKindV2
    retrieved_context: str | None = None
    user_taste_summary: str | None = None
    teacher_glossary_hint: str | None = None
    contrastive_pair_id: str | None = None
    expected_cache_key: str | None = None
    expected_entity_type: str | None = None
    canonical_entity_id: str | None = None


@dataclass(frozen=True, slots=True)
class _EntitySpec:
    name_es: str
    name_en: str
    cache_key: str
    entity_type: EntityTypeV2
    context_es: str
    context_en: str
    canonical_entity_id: str | None = None

    def resolved_canonical_entity_id(self) -> str:
        return normalize_family_id(self.canonical_entity_id or self.cache_key)


@dataclass(frozen=True, slots=True)
class _GroundedEntitySpec:
    family_id: str
    canonical_entity_id: str
    label_es: str
    label_en: str
    retrieved_context: str
    safe_material_es: tuple[str, str]
    safe_material_en: tuple[str, str]


# Mode-aware exclusions: every excluded garment maps cleanly to the chosen taxonomy mode.
# In hm_menswear, avoid "Jeans" as a category (handled via excluded_attributes jeans/denim).
# In general_ecommerce, avoid Tie / Waistcoat since they are not in GENERAL_ECOMMERCE_CATEGORIES.
_EXCLUSIONS_BY_MODE: dict[TaxonomyMode, tuple[tuple[str, str], ...]] = {
    "hm_menswear": (
        ("sin americana", "without a blazer"),
        ("sin americana ni corbata", "no blazer and no tie"),
        ("sin zapatillas", "without sneakers"),
        ("sin gorra", "without a cap"),
        ("sin chaleco", "without a vest"),
        ("sin sudadera", "no hoodie"),
        ("sin botas ni americana", "no boots and no blazer"),
        ("sin vaqueros ni logos", "no jeans and no logos"),
        ("nada de vaqueros ni gorra", "no denim and no cap"),
        ("sin logos grandes", "without visible logos"),
        ("sin cuero ni chaleco", "no leather and no vest"),
        ("sin corbata ni sudadera", "no tie and no hoodie"),
        ("sin zapatillas ni gorro", "no sneakers and no beanie"),
    ),
    "general_ecommerce": (
        ("sin americana", "without a blazer"),
        ("sin zapatillas", "without sneakers"),
        ("sin gorra", "without a cap"),
        ("sin sudadera", "no hoodie"),
        ("sin botas ni americana", "no boots and no blazer"),
        ("sin vaqueros ni logos", "no jeans and no logos"),
        ("nada de vaqueros ni sudadera", "no denim and no hoodie"),
        ("sin logos grandes", "without visible logos"),
        ("sin botas ni gorra", "no boots and no cap"),
        ("sin cuero ni logos", "no leather and no logos"),
        ("sin zapatillas ni gorro", "no sneakers and no beanie"),
        ("sin americana ni sudadera", "no blazer and no hoodie"),
    ),
    "open": (
        ("sin americana", "without a blazer"),
        ("sin americana ni corbata", "no blazer and no tie"),
        ("sin zapatillas", "without sneakers"),
        ("sin gorra", "without a cap"),
        ("sin chaleco", "without a vest"),
        ("sin botas ni americana", "no boots and no blazer"),
        ("sin vaqueros ni logos", "no jeans and no logos"),
        ("nada de vaqueros ni sudadera", "no denim and no hoodie"),
        ("sin logos grandes", "without visible logos"),
        ("sin cuero ni botas", "no leather and no boots"),
        ("sin lana ni gorra", "no wool and no cap"),
        ("sin zapatillas ni chaleco", "no sneakers and no vest"),
    ),
}

# 105 external entities strictly disjoint from v1, m1, and v2 dev/test benchmarks.
_ENTITY_LOOKUP_SPECS: tuple[_EntitySpec, ...] = (
    # Spanish singers, actors, athletes, bands, and events
    _EntitySpec("Arón Piper", "Aron Piper", "aron_piper", "person", "en alfombra roja", "on the red carpet"),
    _EntitySpec("Manu Ríos", "Manu Rios", "manu_rios", "person", "en la semana de la moda de París", "at Paris Fashion Week"),
    _EntitySpec("Quevedo", "Quevedo", "quevedo_singer", "person", "en su gira de 2023", "on his 2023 tour", "quevedo"),
    _EntitySpec("Sen Senra", "Sen Senra", "sen_senra", "person", "en concierto", "in concert"),
    _EntitySpec("Rels B", "Rels B", "rels_b", "person", "en sus videoclips de verano", "in his summer music videos"),
    _EntitySpec("Dellafuente", "Dellafuente", "dellafuente", "person", "en sus apariciones en directo", "at live shows"),
    _EntitySpec("Cruz Cafuné", "Cruz Cafune", "cruz_cafune", "person", "en la gira Me Muevo Con Dios", "on the Me Muevo Con Dios tour"),
    _EntitySpec("Recycled J", "Recycled J", "recycled_j", "person", "en directo en Madrid", "live in Madrid"),
    _EntitySpec("Guitarricadelafuente", "Guitarricadelafuente", "guitarricadelafuente", "person", "en acústico", "at an acoustic session"),
    _EntitySpec("Alizzz", "Alizzz", "alizzz", "person", "en festivales de verano", "at summer festivals"),
    _EntitySpec("Dani Martín", "Dani Martin", "dani_martin", "person", "en su etapa solista", "during his solo era"),
    _EntitySpec("Enrique Bunbury", "Enrique Bunbury", "enrique_bunbury", "person", "en gira internacional", "on international tour"),
    _EntitySpec("Loquillo", "Loquillo", "loquillo", "person", "en escenarios de rock", "on rock stages"),
    _EntitySpec("Pau Donés", "Pau Dones", "pau_dones", "person", "en directos de verano", "at summer concerts"),
    _EntitySpec("Miguel Ángel Silvestre", "Miguel Angel Silvestre", "miguel_angel_silvestre", "person", "en estrenos de cine", "at film premieres"),
    _EntitySpec("Carlos Alcaraz", "Carlos Alcaraz", "carlos_alcaraz", "person", "fuera de pista en torneos", "off court during tournaments"),
    _EntitySpec("Fernando Alonso", "Fernando Alonso", "fernando_alonso", "person", "en el paddock de Fórmula 1", "in the Formula 1 paddock"),
    _EntitySpec("Arde Bogotá", "Arde Bogota", "arde_bogota", "band", "en su gira de salas", "on their venue tour"),
    _EntitySpec("Love of Lesbian", "Love of Lesbian", "love_of_lesbian", "band", "en festivales indie", "at indie festivals"),
    _EntitySpec("Lori Meyers", "Lori Meyers", "lori_meyers", "band", "en concierto en Granada", "live in Granada"),
    _EntitySpec("Los Planetas", "Los Planetas", "los_planetas", "band", "en los años noventa", "in the 1990s"),
    _EntitySpec("Hombres G", "Hombres G", "hombres_g", "band", "en los años ochenta", "in the 1980s"),
    _EntitySpec("Extremoduro", "Extremoduro", "extremoduro", "band", "en sus conciertos de gira", "at tour concerts"),
    _EntitySpec("M Clan", "M Clan", "m_clan", "band", "en directo", "performing live"),
    _EntitySpec("Izal", "Izal", "izal_band", "band", "en festivales de verano", "at summer festivals", "izal"),
    _EntitySpec("Taburete", "Taburete", "taburete_band", "band", "en sus directos en Madrid", "at their Madrid shows", "taburete"),
    _EntitySpec("Trueno", "Trueno", "trueno_rapper", "person", "en sesiones de freestyle", "at freestyle sessions", "trueno"),
    _EntitySpec("Bizarrap", "Bizarrap", "bizarrap", "person", "en las BZRP Sessions", "in the BZRP Sessions"),
    _EntitySpec("Eladio Carrión", "Eladio Carrion", "eladio_carrion", "person", "en gira europea", "on European tour"),
    _EntitySpec("Feid", "Feid", "feid_singer", "person", "en la gira Ferxxocalipsis", "on the Ferxxocalipsis tour", "feid"),
    # Global icons, musicians, actors, and bands
    _EntitySpec("Harry Styles", "Harry Styles", "harry_styles", "person", "en la gira Love On Tour", "on the Love On Tour"),
    _EntitySpec("Timothée Chalamet", "Timothee Chalamet", "timothee_chalamet", "person", "en la gira de Dune", "on the Dune press tour"),
    _EntitySpec("Jacob Elordi", "Jacob Elordi", "jacob_elordi", "person", "en street style por Los Ángeles", "in Los Angeles street style"),
    _EntitySpec("Austin Butler", "Austin Butler", "austin_butler", "person", "en apariciones casuales", "in casual street looks"),
    _EntitySpec("Frank Ocean", "Frank Ocean", "frank_ocean", "person", "en street style de Nueva York", "in New York street style"),
    _EntitySpec("Kendrick Lamar", "Kendrick Lamar", "kendrick_lamar", "person", "en la gira Big Steppers", "on the Big Steppers tour"),
    _EntitySpec("The Weeknd", "The Weeknd", "the_weeknd", "person", "en la era After Hours", "during the After Hours era"),
    _EntitySpec("Bruno Mars", "Bruno Mars", "bruno_mars", "person", "en la etapa Silk Sonic", "in the Silk Sonic era"),
    _EntitySpec("David Beckham", "David Beckham", "david_beckham", "person", "en Londres en otoño", "in autumn London street style"),
    _EntitySpec("Brad Pitt", "Brad Pitt", "brad_pitt", "person", "en la gira de Bullet Train", "on the Bullet Train press tour"),
    _EntitySpec("Robert Pattinson", "Robert Pattinson", "robert_pattinson", "person", "en street style de 2024", "in 2024 street style"),
    _EntitySpec("Pedro Pascal", "Pedro Pascal", "pedro_pascal", "person", "en eventos de prensa", "at press events"),
    _EntitySpec("Idris Elba", "Idris Elba", "idris_elba", "person", "en smart casual londinense", "in London smart casual"),
    _EntitySpec("Lewis Hamilton", "Lewis Hamilton", "lewis_hamilton", "person", "llegando al circuito de Monza", "arriving at the Monza paddock"),
    _EntitySpec("Freddie Mercury", "Freddie Mercury", "freddie_mercury", "person", "en Live Aid 1985", "at Live Aid 1985"),
    _EntitySpec("David Bowie", "David Bowie", "david_bowie", "person", "en la era Berlín 1977", "during the 1977 Berlin era"),
    _EntitySpec("Serge Gainsbourg", "Serge Gainsbourg", "serge_gainsbourg", "person", "en París en los setenta", "in 1970s Paris"),
    _EntitySpec("Marcello Mastroianni", "Marcello Mastroianni", "marcello_mastroianni", "person", "en la Roma de los sesenta", "in 1960s Rome"),
    _EntitySpec("James Dean", "James Dean", "james_dean", "person", "en Rebelde sin causa", "in Rebel Without a Cause"),
    _EntitySpec("Bob Dylan", "Bob Dylan", "bob_dylan", "person", "en Greenwich Village 1965", "in Greenwich Village 1965"),
    _EntitySpec("Arctic Monkeys", "Arctic Monkeys", "arctic_monkeys", "band", "en la gira AM de 2013", "on the 2013 AM tour"),
    _EntitySpec("The Strokes", "The Strokes", "the_strokes", "band", "en Nueva York en 2001", "in 2001 New York"),
    _EntitySpec("Blur", "Blur", "blur_band", "band", "en la era Parklife de 1994", "in the 1994 Parklife era", "blur"),
    _EntitySpec("Pulp", "Pulp", "pulp_band", "band", "en Glastonbury 1995", "at Glastonbury 1995", "pulp"),
    _EntitySpec("Tame Impala", "Tame Impala", "tame_impala", "band", "en conciertos de gira", "on tour"),
    _EntitySpec("Daft Punk", "Daft Punk", "daft_punk", "band", "en su etapa Random Access Memories", "in the Random Access Memories era"),
    _EntitySpec("Depeche Mode", "Depeche Mode", "depeche_mode", "band", "en su gira de los noventa", "on their 1990s tour"),
    _EntitySpec("The Cure", "The Cure", "the_cure", "band", "en los años ochenta", "in the 1980s"),
    _EntitySpec("Nirvana", "Nirvana", "nirvana_band", "band", "en MTV Unplugged 1993", "at MTV Unplugged 1993", "nirvana"),
    _EntitySpec("Fontaines D.C.", "Fontaines DC", "fontaines_dc", "band", "en su gira de 2024", "on their 2024 tour"),
    # Fictional characters & media (strictly disjoint from v1, m1, v2)
    _EntitySpec("Ferris Bueller", "Ferris Bueller", "ferris_bueller", "character", "en Todo en un día", "in Ferris Bueller's Day Off"),
    _EntitySpec("Tyler Durden", "Tyler Durden", "tyler_durden", "character", "en El club de la lucha", "in Fight Club"),
    _EntitySpec("Neo de Matrix", "Neo from The Matrix", "neo_matrix", "character", "en la película de 1999", "in the 1999 film"),
    _EntitySpec("Saul Goodman", "Saul Goodman", "saul_goodman", "character", "en Better Call Saul", "in Better Call Saul"),
    _EntitySpec("Jesse Pinkman", "Jesse Pinkman", "jesse_pinkman", "character", "en Breaking Bad", "in Breaking Bad"),
    _EntitySpec("Ted Lasso", "Ted Lasso", "ted_lasso", "character", "en los entrenamientos de la serie", "on the sidelines in the show"),
    _EntitySpec("Harvey Specter", "Harvey Specter", "harvey_specter", "character", "fuera de la oficina en Suits", "off duty in Suits"),
    _EntitySpec("Sonny Crockett", "Sonny Crockett", "sonny_crockett", "character", "en Miami Vice", "in Miami Vice"),
    _EntitySpec("Jerry Seinfeld", "Jerry Seinfeld", "jerry_seinfeld", "character", "en los años noventa", "in the 1990s sitcom"),
    _EntitySpec("El Profesor", "The Professor", "el_profesor_lcdp", "character", "en La Casa de Papel", "in Money Heist"),
    _EntitySpec("Berlín", "Berlin", "berlin_lcdp", "character", "en su serie de París", "in his Paris spin-off"),
    _EntitySpec("Assane Diop", "Assane Diop", "assane_diop_lupin", "character", "en la serie Lupin", "in the Lupin series"),
    _EntitySpec("Spike Spiegel", "Spike Spiegel", "spike_spiegel", "character", "de Cowboy Bebop adaptado a diario", "from Cowboy Bebop adapted for daily wear"),
    _EntitySpec("James Bond en Casino Royale", "James Bond in Casino Royale", "james_bond_casino_royale", "character", "en escenas casuales de Bahamas", "in casual Bahamas scenes"),
    _EntitySpec("John Wick", "John Wick", "john_wick", "character", "en versión casual nocturna", "in a casual evening look"),
    _EntitySpec("Travis Bickle", "Travis Bickle", "travis_bickle", "character", "en Taxi Driver", "in Taxi Driver"),
    _EntitySpec("Rocky Balboa", "Rocky Balboa", "rocky_balboa", "character", "entrenando en Filadelfia", "training in Philadelphia"),
    _EntitySpec("Call Me By Your Name", "Call Me By Your Name", "call_me_by_your_name", "media", "verano italiano de 1983", "1983 Italian summer wardrobe"),
    _EntitySpec("The Gentlemen", "The Gentlemen", "the_gentlemen_series", "media", "sastrería de campo británica", "British countryside tailoring"),
    _EntitySpec("Euphoria", "Euphoria", "euphoria_series", "media", "estética nocturna juvenil", "nightlife youth styling"),
    _EntitySpec("La Haine", "La Haine", "la_haine_1995", "media", "streetwear francés de 1995", "1995 French streetwear"),
    # Brands, runways, and fashion events (disjoint from Aimé Leon Dore & Our Legacy)
    _EntitySpec("Studio Nicholson", "Studio Nicholson", "studio_nicholson", "brand", "colección de otoño", "autumn lookbook"),
    _EntitySpec("Carhartt WIP", "Carhartt WIP", "carhartt_wip", "brand", "colección AW24", "AW24 collection"),
    _EntitySpec("Stüssy", "Stussy", "stussy_ss25", "brand", "lookbook de primavera", "spring lookbook", "stussy"),
    _EntitySpec("Jacquemus", "Jacquemus", "jacquemus", "brand", "estética veraniega masculina", "summer menswear aesthetic"),
    _EntitySpec("Drake's London", "Drake's London", "drakes_london", "brand", "lookbook de entretiempo", "transitional lookbook"),
    _EntitySpec("Bode", "Bode", "bode_brand", "brand", "camisería artesanal", "artisanal shirting", "bode"),
    _EntitySpec("Kapital", "Kapital", "kapital_japan", "brand", "denim japonés artesanal", "Japanese craft denim", "kapital"),
    _EntitySpec("Stone Island", "Stone Island", "stone_island", "brand", "ropa técnica urbana", "urban technical outerwear"),
    _EntitySpec("Loewe Paula's Ibiza", "Loewe Paula's Ibiza", "loewe_paulas_ibiza", "brand", "colección de verano", "summer capsule"),
    _EntitySpec("Nude Project", "Nude Project", "nude_project", "brand", "streetwear juvenil español", "Spanish youth streetwear"),
    _EntitySpec("Scalpers", "Scalpers", "scalpers_brand", "brand", "smart casual de entretiempo", "transitional smart casual", "scalpers"),
    _EntitySpec("Massimo Dutti Studio", "Massimo Dutti Studio", "massimo_dutti_studio", "brand", "colección minimalista", "minimalist collection"),
    _EntitySpec("Pitti Uomo", "Pitti Uomo", "pitti_uomo", "event", "street style en Florencia", "Florence street style"),
    _EntitySpec("Primavera Sound", "Primavera Sound", "primavera_sound", "event", "festival en Barcelona", "Barcelona festival"),
    _EntitySpec("Coachella", "Coachella", "coachella_festival", "event", "festival en el desierto", "desert festival", "coachella"),
    _EntitySpec("Wimbledon", "Wimbledon", "wimbledon_spectator", "event", "look de espectador en grada", "courtside spectator dress", "wimbledon"),
    # Microtrends (disjoint from cultural-glossary-v1.json, tomato girl summer, and eclectic grandpa)
    _EntitySpec("granola boy", "granola boy aesthetic", "granola_boy_aesthetic", "microtrend", "microtendencia outdoor relajada", "relaxed outdoor microtrend", "granola_boy"),
    _EntitySpec("fisherman aesthetic", "fisherman aesthetic", "fisherman_aesthetic", "microtrend", "tendencia marinera de 2025", "2025 coastal knit trend", "fisherman_aesthetic"),
    _EntitySpec("clean boy", "clean boy aesthetic", "clean_boy_aesthetic", "microtrend", "microtendencia minimalista", "minimalist grooming trend", "clean_boy"),
    _EntitySpec("moto boho", "moto boho", "moto_boho", "microtrend", "mezcla motera y bohemia", "biker and boho fusion"),
    _EntitySpec("blokette", "blokette", "blokette_trend", "microtrend", "fusión deportiva retro", "retro athletic fusion", "blokette"),
    _EntitySpec("librarian chic", "librarian chic", "librarian_chic", "microtrend", "microtendencia intelectual", "bookish knitwear trend"),
    _EntitySpec("desert minimalism", "desert minimalism", "desert_minimalism", "microtrend", "tonos arena y lino", "sand-toned linen minimalism"),
    _EntitySpec("castlecore", "castlecore", "castlecore_trend", "microtrend", "texturas medievales modernas", "modern medieval textures", "castlecore"),
)

# 32 grounded Pass-2 entities strictly disjoint from v1, m1, and v2 dev/test benchmarks.
# Every entity shares an explicit canonical_entity_id with its Pass-1 counterpart.
_GROUNDED_PASS2_SPECS: tuple[_GroundedEntitySpec, ...] = (
    _GroundedEntitySpec(
        "gnd:aron_piper_casual",
        "aron_piper",
        "Arón Piper en street style de Madrid",
        "Aron Piper in Madrid street style",
        "Aron Piper's off-duty Madrid wardrobe mixes boxy washed leather or wool cropped jackets, clean ribbed white tank or heavyweight tees, wide-leg dark pleated trousers, and chunky black leather derby shoes or retro sneakers.",
        ("de algodón", "cotton"),
        ("cotton", "cotton"),
    ),
    _GroundedEntitySpec(
        "gnd:sen_senra_stage",
        "sen_senra",
        "Sen Senra en sus conciertos de invierno",
        "Sen Senra during winter concerts",
        "Sen Senra favors sleek contemporary minimal tailoring paired with street proportions: structured dark wool overshirts, fine ribbed knit polo shirts, straight wide-leg charcoal trousers, and clean square-toe black leather boots.",
        ("de lana", "wool"),
        ("wool", "wool"),
    ),
    _GroundedEntitySpec(
        "gnd:manu_rios_paris",
        "manu_rios",
        "Manu Ríos en la semana de la moda de París",
        "Manu Rios at Paris Fashion Week",
        "Manu Rios's Paris Fashion Week looks emphasize elongated relaxed wool coats, sharp crisp poplin shirts worn slightly unbuttoned, high-waisted pleated dark trousers, and polished minimalist black leather loafers.",
        ("de algodón", "cotton"),
        ("cotton", "cotton"),
    ),
    _GroundedEntitySpec(
        "gnd:rels_b_summer",
        "rels_b",
        "Rels B en sus videoclips de verano en Mallorca",
        "Rels B in Mallorca summer music videos",
        "Rels B's Mediterranean summer styling highlights breezy camp-collar linen shirts, boxy neutral heavyweight tees, relaxed beige chino shorts or wide linen trousers, suede low sneakers, and dark acetate sunglasses.",
        ("de lino", "linen"),
        ("linen", "linen"),
    ),
    _GroundedEntitySpec(
        "gnd:guitarricadelafuente_live",
        "guitarricadelafuente",
        "Guitarricadelafuente en una sesión acústica",
        "Guitarricadelafuente at an acoustic session",
        "Guitarricadelafuente wears warm artisanal Mediterranean pieces: textured ecru linen shirts, knitted earthy cardigans, high-rise wide-leg corduroy or twill trousers, and worn brown suede ankle boots.",
        ("de pana", "corduroy"),
        ("corduroy", "corduroy"),
    ),
    _GroundedEntitySpec(
        "gnd:arde_bogota_tour",
        "arde_bogota",
        "Arde Bogotá en su gira de salas",
        "Arde Bogota on their club tour",
        "Arde Bogota's band wardrobe blends modern Spanish rock minimalism with tailored edges: fitted black denim or suede jackets, dark crew tees or crisp button-downs, straight charcoal trousers, and sleek leather Chelsea boots.",
        ("de ante", "suede"),
        ("suede", "suede"),
    ),
    _GroundedEntitySpec(
        "gnd:carlos_alcaraz_offcourt",
        "carlos_alcaraz",
        "Carlos Alcaraz fuera de pista en primavera",
        "Carlos Alcaraz off court in spring",
        "Off court, Carlos Alcaraz wears relaxed sporty-tailored staples: fine-knit neutral polos, structured navy zip overshirts, clean straight beige chinos, and minimalist white leather court trainers.",
        ("de algodón", "cotton"),
        ("cotton", "cotton"),
    ),
    _GroundedEntitySpec(
        "gnd:fernando_alonso_paddock",
        "fernando_alonso",
        "Fernando Alonso llegando al paddock en otoño",
        "Fernando Alonso arriving at the autumn paddock",
        "Fernando Alonso's paddock casual style pairs dark tailored overshirts or matte technical zip jackets with plain neutral crewneck tees, slim-straight dark chinos, clean leather trainers, and rectangular sunglasses.",
        ("de sarga", "twill"),
        ("twill", "twill"),
    ),
    _GroundedEntitySpec(
        "gnd:miguel_angel_silvestre_dinner",
        "miguel_angel_silvestre",
        "Miguel Ángel Silvestre en una cena informal",
        "Miguel Angel Silvestre at a casual dinner",
        "Miguel Angel Silvestre leans into classic Mediterranean masculine tailoring: fitted dark suede blousons, fine charcoal knit polos, straight dark trousers or tailored chinos, and brown suede loafers.",
        ("de ante", "suede"),
        ("suede", "suede"),
    ),
    _GroundedEntitySpec(
        "gnd:harry_styles_autumn",
        "harry_styles",
        "Harry Styles en paseos de otoño por Londres",
        "Harry Styles walking through autumn London",
        "Harry Styles's casual London wardrobe combines colorful ribbed wool cardigans, relaxed wide-leg corduroy trousers, retro collegiate sweatshirts, playful knit beanies, and classic gum-sole suede trainers.",
        ("de pana", "corduroy"),
        ("corduroy", "corduroy"),
    ),
    _GroundedEntitySpec(
        "gnd:jacob_elordi_street",
        "jacob_elordi",
        "Jacob Elordi en street style de fin de semana",
        "Jacob Elordi in weekend street style",
        "Jacob Elordi regularly pairs cropped boxy canvas work jackets or vintage college crewneck sweatshirts with relaxed straight-leg chinos or loose denim, classic leather loafers with white socks, and canvas baseball caps.",
        ("de algodón", "cotton"),
        ("cotton", "cotton"),
    ),
    _GroundedEntitySpec(
        "gnd:frank_ocean_nyc",
        "frank_ocean",
        "Frank Ocean en street style de Nueva York",
        "Frank Ocean in New York street style",
        "Frank Ocean blends utilitarian outerwear with crisp minimal basics: olive technical parkas or padded nylon vests, boxy heavyweight crewneck tees, straight cotton twill work pants, and retro low-profile trainers.",
        ("de sarga", "twill"),
        ("twill", "twill"),
    ),
    _GroundedEntitySpec(
        "gnd:david_beckham_london",
        "david_beckham",
        "David Beckham en un fin de semana en Londres",
        "David Beckham on a London weekend",
        "David Beckham's London weekend uniform features waxed olive field jackets or suede bombers, brushed plaid flannel overshirts, fine merino knitwear, straight dark trousers or jeans, and rugged brown leather boots.",
        ("de franela", "flannel"),
        ("flannel", "flannel"),
    ),
    _GroundedEntitySpec(
        "gnd:brad_pitt_press",
        "brad_pitt",
        "Brad Pitt en eventos diurnos de verano",
        "Brad Pitt at daytime summer events",
        "Brad Pitt's relaxed daytime summer styling highlights crinkled pastel or oatmeal linen overshirts, soft crew tees, relaxed wide-leg linen-cotton trousers, retro suede runner sneakers, and tinted aviator sunglasses.",
        ("de lino", "linen"),
        ("linen", "linen"),
    ),
    _GroundedEntitySpec(
        "gnd:pedro_pascal_casual",
        "pedro_pascal",
        "Pedro Pascal en un look relajado de prensa",
        "Pedro Pascal in a relaxed press look",
        "Pedro Pascal favors warm relaxed knitwear and easy tailoring: textured knit cardigans, open-collar patterned shirts, straight wool or cotton pleated trousers, suede boots, and classic tortoiseshell glasses.",
        ("de punto", "knit"),
        ("knit", "knit"),
    ),
    _GroundedEntitySpec(
        "gnd:idris_elba_smart",
        "idris_elba",
        "Idris Elba en una cena nocturna arreglada",
        "Idris Elba at a refined evening dinner",
        "Idris Elba wears clean sharp tonal tailoring: dark wool overcoats, fine black merino turtlenecks, tailored charcoal trousers, and polished leather Chelsea boots or sleek dark suede sneakers.",
        ("de lana", "wool"),
        ("wool", "wool"),
    ),
    _GroundedEntitySpec(
        "gnd:serge_gainsbourg_70s",
        "serge_gainsbourg",
        "Serge Gainsbourg en París en los setenta",
        "Serge Gainsbourg in 1970s Paris",
        "Serge Gainsbourg's iconic 1970s Parisian look pairs a navy pinstripe blazer or worn denim jacket with an open crisp button-down shirt, straight dark trousers, and clean white suede or canvas low-top shoes.",
        ("de algodón", "cotton"),
        ("cotton", "cotton"),
    ),
    _GroundedEntitySpec(
        "gnd:james_dean_1955",
        "james_dean",
        "James Dean en estética clásica de los cincuenta",
        "James Dean in classic 1950s casual style",
        "James Dean's timeless 1955 casual wardrobe centers on a cropped red or navy zip Harrington blouson, fitted crisp white cotton crew tee, straight-leg cuffed denim trousers, and black leather lace-up boots.",
        ("de algodón", "cotton"),
        ("cotton", "cotton"),
    ),
    _GroundedEntitySpec(
        "gnd:arctic_monkeys_2013",
        "arctic_monkeys",
        "Arctic Monkeys en la gira de 2013",
        "Arctic Monkeys on the 2013 tour",
        "During their 2013 era, Arctic Monkeys wore sleek monochrome rockabilly tailoring: cropped black leather biker jackets, crisp white or dark button-down shirts, slim black trousers, and polished black leather Chelsea boots.",
        ("de cuero", "leather"),
        ("leather", "leather"),
    ),
    _GroundedEntitySpec(
        "gnd:the_strokes_2001",
        "the_strokes",
        "The Strokes en Nueva York en 2001",
        "The Strokes in 2001 New York",
        "Early-2000s The Strokes street style mixes vintage cropped leather or corduroy jackets, narrow lapel thrift blazers, graphic ringer tees, slim straight indigo jeans, and worn-in canvas high-top sneakers.",
        ("de pana", "corduroy"),
        ("corduroy", "corduroy"),
    ),
    _GroundedEntitySpec(
        "gnd:blur_parklife_1994",
        "blur",
        "Blur en la era Parklife de 1994",
        "Blur in the 1994 Parklife era",
        "Blur's 1994 Britpop wardrobe combines tipped pique polo shirts, retro striped zip track tops, hooded navy parkas, straight-leg dark trousers or jeans, and suede gum-sole terrace trainers.",
        ("de algodón", "cotton"),
        ("cotton", "cotton"),
    ),
    _GroundedEntitySpec(
        "gnd:ferris_bueller_1986",
        "ferris_bueller",
        "Ferris Bueller en Todo en un día",
        "Ferris Bueller in Ferris Bueller's Day Off",
        "Ferris Bueller's 1986 Chicago casual outfit pairs a cropped patterned knit sweater vest over a crisp white crew tee, a structured light leather or cotton blouson jacket, relaxed grey straight trousers, and classic retro trainers.",
        ("de punto", "knit"),
        ("knit", "knit"),
    ),
    _GroundedEntitySpec(
        "gnd:saul_goodman_casual",
        "saul_goodman",
        "Saul Goodman en sus días relajados en Albuquerque",
        "Saul Goodman on off-duty days in Albuquerque",
        "Away from court, Jimmy McGill wears relaxed retro American casualwear: textured short-sleeve camp shirts, washed cotton chinos, simple windbreaker jackets, and comfortable brown leather loafers.",
        ("de algodón", "cotton"),
        ("cotton", "cotton"),
    ),
    _GroundedEntitySpec(
        "gnd:ted_lasso_sidelines",
        "ted_lasso",
        "Ted Lasso en el campo de entrenamiento",
        "Ted Lasso on the training pitch",
        "Ted Lasso's everyday sideline uniform combines navy quarter-zip athletic pullovers or structured track jackets over crisp pale oxford shirts, straight khaki chinos, classic suede runner sneakers, and aviator sunglasses.",
        ("de sarga", "twill"),
        ("twill", "twill"),
    ),
    _GroundedEntitySpec(
        "gnd:sonny_crockett_miami",
        "sonny_crockett",
        "Sonny Crockett en Miami Vice adaptado a hoy",
        "Sonny Crockett in Miami Vice updated for today",
        "Sonny Crockett's iconic coastal wardrobe pairs unstructured pastel or ivory linen blazers with soft crew tees, relaxed pleated white or sand linen trousers, and slip-on suede loafers with dark sunglasses.",
        ("de lino", "linen"),
        ("linen", "linen"),
    ),
    _GroundedEntitySpec(
        "gnd:el_profesor_lcdp",
        "el_profesor_lcdp",
        "El Profesor en La Casa de Papel",
        "The Professor in Money Heist",
        "The Professor's understated intellectual look centers on dark charcoal or navy unstructured blazers, crisp light oxford shirts, fine-knit dark sweaters, straight wool trousers, leather derby shoes, and thin-frame eyeglasses.",
        ("de lana", "wool"),
        ("wool", "wool"),
    ),
    _GroundedEntitySpec(
        "gnd:assane_diop_lupin",
        "assane_diop_lupin",
        "Assane Diop en la serie Lupin por París",
        "Assane Diop in Lupin around Paris",
        "Assane Diop's Parisian streetwear-tailoring mix combines long wool trench coats or camel overcoats over dark hoodies or fine knit sweaters, tapered dark trousers, retro high-top leather sneakers, and structured caps.",
        ("de lana", "wool"),
        ("wool", "wool"),
    ),
    _GroundedEntitySpec(
        "gnd:call_me_by_your_name_1983",
        "call_me_by_your_name",
        "la estética veraniega de Call Me By Your Name",
        "the summer aesthetic of Call Me By Your Name",
        "The 1983 northern Italian summer wardrobe highlights oversized sun-washed oxford and linen shirts worn loose, high-waisted pleated cotton shorts or airy beige trousers, woven belts, and classic canvas low-top sneakers.",
        ("de lino", "linen"),
        ("linen", "linen"),
    ),
    _GroundedEntitySpec(
        "gnd:studio_nicholson_aw",
        "studio_nicholson",
        "el lookbook de otoño de Studio Nicholson",
        "the Studio Nicholson autumn lookbook",
        "Studio Nicholson's modular minimalist silhouettes center on voluminous pleated cotton-twill trousers, boxy cropped wool overshirts, crisp heavyweight tees, warm ecru and navy tonal palettes, and clean chunky leather derbies.",
        ("de sarga", "twill"),
        ("twill", "twill"),
    ),
    _GroundedEntitySpec(
        "gnd:drakes_london_autumn",
        "drakes_london",
        "el estilo de entretiempo de Drake's London",
        "Drake's London transitional style",
        "Drake's London blends relaxed British-Italian tailoring with workwear: washed cotton chore jackets, brushed Shetland crewneck sweaters, rolled-collar oxford shirts, wide-wale corduroy trousers, and brown suede desert boots.",
        ("de pana", "corduroy"),
        ("corduroy", "corduroy"),
    ),
    _GroundedEntitySpec(
        "gnd:pitti_uomo_florence",
        "pitti_uomo",
        "street style de Pitti Uomo en Florencia",
        "Pitti Uomo street style in Florence",
        "Pitti Uomo daytime tailoring showcases breathable unstructured blazers, fine knitted polos, high-rise double-pleated sand or olive trousers, unlined brown suede loafers, woven belts, and tortoiseshell sunglasses.",
        ("de lino", "linen"),
        ("linen", "linen"),
    ),
    _GroundedEntitySpec(
        "gnd:fisherman_aesthetic_2025",
        "fisherman_aesthetic",
        "la microtendencia fisherman aesthetic de 2025",
        "the 2025 fisherman aesthetic microtrend",
        "The 2025 fisherman aesthetic pairs chunky cable-knit ecru or navy wool sweaters with waxed coastal rain jackets, relaxed ecru canvas or corduroy trousers, ribbed wool watch caps, and sturdy leather boat shoes or boots.",
        ("de lana", "wool"),
        ("wool", "wool"),
    ),
)

# Plausible obscure/fictional entities strictly for NO_RESULTS Pass-2 abstention training.
# Zero shared proper nouns with open-expander-benchmark-v2.json, v1, or m1.
_NO_RESULTS_ENTITIES: tuple[tuple[str, str, str], ...] = (
    ("nr:los_andenes_soria", "el cantante de Los Andenes de Soria en 2021", "the lead singer of Los Andenes de Soria in 2021"),
    ("nr:mateo_briz_corto", "Mateo Briz en el cortometraje Noche en Pucela", "Mateo Briz in the short film Noche en Pucela"),
    ("nr:trio_bahia_norte", "el bajista de Trío Bahía Norte en su gira de 2017", "the bassist of Trio Bahia Norte on their 2017 tour"),
    ("nr:atelier_bruma_ss23", "la colección SS23 de Atelier Bruma Segovia", "the Atelier Bruma Segovia SS23 capsule"),
    ("nr:hector_valle_obra", "Héctor Valle en la obra teatral Patio Interior", "Hector Valle in the stage play Patio Interior"),
    ("nr:cuarteto_caliza", "los músicos de Cuarteto Caliza en directo", "the musicians of Cuarteto Caliza live on stage"),
    ("nr:jonas_keller_indie", "Jonas Keller en la película universitaria Paper Ferry", "Jonas Keller in the student film Paper Ferry"),
    ("nr:alder_lantern_band", "el grupo Alder Lantern Club en su gira de sótanos de 2020", "Alder Lantern Club on their 2020 basement tour"),
    ("nr:north_pier_label", "el catálogo AW22 de North Pier Press", "the North Pier Press AW22 lookbook"),
    ("nr:dario_olmos_web", "Darío Olmos en la miniserie Avenida Gris", "Dario Olmos in the miniseries Avenida Gris"),
    ("nr:soren_bale_doc", "Soren Bale en el documental Tin Roofs", "Soren Bale in the documentary Tin Roofs"),
    ("nr:los_toldos_rojos", "el batería de Los Toldos Rojos en festivales locales", "the drummer of Los Toldos Rojos at local festivals"),
    ("nr:julian_hollis_play", "Julian Hollis en la obra teatral Cold Kiln", "Julian Hollis in the fringe play Cold Kiln"),
    ("nr:casa_estepa_fw21", "el catálogo de invierno de Casa Estepa 2021", "the Casa Estepa 2021 winter catalog"),
    ("nr:nico_ferraz_podcast", "Nico Ferraz en el festival de cine de Zamora", "Nico Ferraz at the Zamora film festival"),
    ("nr:cedar_mile_trio", "Cedar Mile Trio en su sesión acústica de 2019", "Cedar Mile Trio at their 2019 acoustic showcase"),
    ("nr:elias_molina_banda", "Elías Molina de la banda Viento Sur 98", "Elias Molina from the band Viento Sur 98"),
    ("nr:finn_mercer_film", "Finn Mercer en el drama independiente Salt Line de 2022", "Finn Mercer in the 2022 indie drama Salt Line"),
)

# Open vague prompts (paired contrastively between slice 5 clarify and slice 7 personalized plan).
# Strictly disjoint from v2 benchmark queries!
_OPEN_CONTRASTIVE_PROMPTS: tuple[tuple[str, Literal["es", "en"], str], ...] = (
    ("open:es-salir-noche", "es", "Quiero algo guay para salir por la noche."),
    ("open:es-finde-comodo", "es", "Busco algo cómodo para el finde."),
    ("open:es-cenar-amigos", "es", "Dame una idea apañada para ir a cenar con amigos."),
    ("open:es-vestir-mejor", "es", "Quiero empezar a vestir un poco mejor a diario."),
    ("open:es-cita-tarde", "es", "Qué me pongo para una cita por la tarde."),
    ("open:es-oficina-lunes", "es", "Necesito algo decente para ir a trabajar el lunes."),
    ("open:es-viaje-finde", "es", "Recomiéndame ropa versátil para una escapada de fin de semana."),
    ("open:es-tomar-algo", "es", "Algo con estilo para ir a tomar algo hoy."),
    ("open:es-entretiempo-ciudad", "es", "Un conjunto sencillo para pasear por la ciudad en entretiempo."),
    ("open:es-comida-domingo", "es", "Busco un look resultón para una comida el domingo."),
    ("open:es-renovar-armario", "es", "Ayúdame a renovar un poco mi armario de diario."),
    ("open:es-concierto-plan", "es", "Qué me recomiendas llevar para un plan de tarde y concierto."),
    ("open:es-reunion-informal", "es", "Algo presentable pero relajado para una reunión informal."),
    ("open:es-plan-sabado", "es", "Busco un outfit chulo para un plan tranquilo de sábado."),
    ("open:es-terraza-verano", "es", "Algo fresco y con buen gusto para una terraza."),
    ("open:en-cool-tonight", "en", "Recommend something cool to wear out tonight."),
    ("open:en-comfy-weekend", "en", "I want something comfortable for a relaxed weekend."),
    ("open:en-dinner-friends", "en", "Give me a nice outfit idea for dinner with friends."),
    ("open:en-upgrade-daily", "en", "Help me put together better everyday outfits."),
    ("open:en-casual-date", "en", "What should I wear for a casual afternoon date?"),
    ("open:en-work-monday", "en", "I need a reliable outfit for the office on Monday."),
    ("open:en-city-trip", "en", "Suggest versatile clothes for a three-day city break."),
    ("open:en-coffee-stroll", "en", "Put together an easy outfit for a coffee stroll."),
    ("open:en-sunday-lunch", "en", "Looking for a sharp but relaxed Sunday lunch outfit."),
    ("open:en-gallery-evening", "en", "Something stylish for an evening exhibition opening."),
    ("open:en-casual-friday", "en", "Give me a put-together look for casual Friday."),
    ("open:en-autumn-refresh", "en", "I want to refresh my wardrobe for cooler weather."),
    ("open:en-rooftop-drinks", "en", "Suggest something effortless for rooftop drinks."),
    ("open:en-travel-comfort", "en", "What should I wear for a comfortable train trip?"),
    ("open:en-brunch-plan", "en", "Need a clean outfit for brunch downtown."),
)

_TASTE_PROFILES: tuple[tuple[str, str], ...] = (
    (
        "boxy-workwear",
        "Prefers boxy chore jackets, relaxed heavyweight cotton tees, wide-leg twill or corduroy trousers, and suede low-top sneakers; palette of olive, charcoal, and ecru; avoids tight blazers and prominent logos.",
    ),
    (
        "clean-minimal",
        "Favors Scandinavian minimalism: straight wool trousers, fine-gauge merino knitwear, crisp overshirts, and clean monochrome leather sneakers; palette of navy, oatmeal, and black; avoids busy prints and hoodies.",
    ),
    (
        "mediterranean-smart",
        "Gravitates toward breezy Mediterranean smart casual: relaxed linen shirts, knitted cotton polos, straight stone or beige chinos, and brown suede loafers; palette of sand, navy, and off white; avoids heavy boots and athletic joggers.",
    ),
    (
        "relaxed-ivy",
        "Likes modern relaxed Ivy and preppy layers: oxford button-down shirts, cable-knit sweaters, pleated khaki chinos, and leather loafers or boat shoes; palette of navy, forest green, and beige; avoids ripped denim and flashy streetwear.",
    ),
    (
        "dark-urban",
        "Prefers tonal dark urban layering: matte technical or wool cropped jackets, heavyweight charcoal hoodies or knit tops, straight dark trousers, and minimalist dark leather boots; palette of black, graphite, and slate; avoids pastel colors and formal ties.",
    ),
    (
        "retro-90s",
        "Enjoys relaxed 1990s casual proportions: washed flannel overshirts, heavyweight cotton crewneck sweatshirts, straight relaxed indigo denim, and retro cushioned runners; palette of indigo, heather grey, and burgundy; avoids skinny fits and formal suiting.",
    ),
)


def _build_direct_attribute_candidates(
    rng: random.Random,
) -> list[_SeedCandidate]:
    items_by_mode: dict[TaxonomyMode, tuple[tuple[str, str], ...]] = {
        "hm_menswear": (
            ("chaqueta", "jacket"),
            ("sobrecamisa", "overshirt"),
            ("pantalón", "trousers"),
            ("camisa", "shirt"),
            ("jersey", "sweater"),
            ("cárdigan", "cardigan"),
            ("abrigo", "coat"),
            ("polo", "polo shirt"),
            ("sudadera", "hoodie"),
        ),
        "general_ecommerce": (
            ("chaqueta", "jacket"),
            ("sobrecamisa", "overshirt"),
            ("pantalón chino", "chinos"),
            ("camisa", "shirt"),
            ("jersey", "sweater"),
            ("cárdigan", "cardigan"),
            ("abrigo", "coat"),
            ("polo", "polo shirt"),
        ),
        "open": (
            ("chaqueta", "jacket"),
            ("sobrecamisa", "overshirt"),
            ("pantalón", "trousers"),
            ("camisa", "shirt"),
            ("jersey", "sweater"),
            ("cárdigan", "cardigan"),
            ("abrigo", "coat"),
            ("botines", "ankle boots"),
        ),
    }
    materials: tuple[tuple[str, str, str], ...] = (
        ("de pana", "corduroy", "corduroy"),
        ("de lino", "linen", "linen"),
        ("de sarga", "twill", "twill"),
        ("de lana", "wool", "wool"),
        ("de ante", "suede", "suede"),
        ("de franela", "flannel", "flannel"),
        ("de punto", "knit", "knit"),
        ("de cuero", "leather", "leather"),
        ("de algodón", "cotton", "cotton"),
    )
    colors: tuple[tuple[str, str], ...] = (
        ("azul marino", "navy"),
        ("verde oscuro", "dark green"),
        ("beige", "beige"),
        ("gris claro", "light grey"),
        ("marrón oscuro", "dark brown"),
        ("negro", "black"),
        ("blanco roto", "off-white"),
        ("gris oscuro", "charcoal"),
    )
    budgets = (45, 55, 65, 75, 85, 95, 110, 130, 150)
    occasions_es = ("para diario", "para oficina informal", "para entretiempo", "para fin de semana")
    occasions_en = ("for everyday wear", "for a casual office", "for transitional weather", "for weekend wear")

    out: list[_SeedCandidate] = []
    for mode in _TAXONOMY_MODES:
        exclusions = _EXCLUSIONS_BY_MODE[mode]
        for item_es, item_en in items_by_mode[mode]:
            for mat_es, mat_en, mat_key in materials:
                # Avoid nonsensical garment/material pairs like leather polo or suede shirt
                if mat_key in {"leather", "suede"} and item_en in {"polo shirt", "shirt", "cardigan", "sweater", "hoodie"}:
                    continue
                if mat_key == "knit" and item_en in {"coat", "ankle boots", "trousers", "chinos"}:
                    continue
                if mat_key == "linen" and item_en in {"hoodie", "ankle boots", "coat"}:
                    continue
                for col_es, col_en in colors:
                    budget = rng.choice(budgets)
                    ex_es, ex_en = rng.choice(exclusions)
                    # Prevent excluding the exact garment/material requested!
                    if (
                        (item_en == "hoodie" and ("sudadera" in ex_es or "hoodie" in ex_en))
                        or (item_en == "ankle boots" and ("botas" in ex_es or "boots" in ex_en))
                        or (mat_key in {"leather", "suede"} and "cuero" in ex_es)
                        or (mat_key == "wool" and "lana" in ex_es)
                    ):
                        ex_es, ex_en = ("sin americana ni logos", "without a blazer or logos")
                    occ_es = rng.choice(occasions_es)
                    occ_en = rng.choice(occasions_en)
                    fam = f"attr:{item_en.replace(' ', '-')}-{mat_key}-{col_en.replace(' ', '-')}"
                    out.append(
                        _SeedCandidate(
                            family_id=fam,
                            slice="direct_attributes_es_en",
                            language="es",
                            taxonomy_mode=mode,
                            query=f"Busco {item_es} {mat_es} {col_es} {occ_es} por menos de {budget} €, {ex_es}.",
                            expected_kind="plan",
                        )
                    )
                    out.append(
                        _SeedCandidate(
                            family_id=fam,
                            slice="direct_attributes_es_en",
                            language="en",
                            taxonomy_mode=mode,
                            query=f"Show me a {col_en} {mat_en} {item_en} {occ_en} under €{budget}, {ex_en}.",
                            expected_kind="plan",
                        )
                    )
    return out


def _safe_cultural_exclusion(
    alias_text: str,
    ex_es: str,
    ex_en: str,
) -> tuple[str, str]:
    """Ensure randomly paired exclusions never contradict materials or types in a style alias."""

    lowered = normalize_for_dedup(alias_text)
    if any(tok in lowered for tok in ("cuero", "leather", "ante", "suede")) and (
        "cuero" in ex_es or "leather" in ex_en
    ):
        return ("sin gorra ni logos", "without a cap or logos")
    if any(tok in lowered for tok in ("vaquero", "denim", "jeans")) and (
        "vaquero" in ex_es or "denim" in ex_en or "jeans" in ex_en
    ):
        return ("sin gorra ni logos", "without a cap or logos")
    if any(tok in lowered for tok in ("lana", "wool")) and (
        "lana" in ex_es or "wool" in ex_en
    ):
        return ("sin gorra ni logos", "without a cap or logos")
    if any(tok in lowered for tok in ("americana", "traje", "blazer", "suit")) and (
        "americana" in ex_es or "blazer" in ex_en or "chaleco" in ex_es or "vest" in ex_en
    ):
        return ("sin gorra ni logos", "without a cap or logos")
    return ex_es, ex_en


def _build_cultural_and_contrastive_candidates(
    cards: Sequence[CulturalStyleCard],
    rng: random.Random,
) -> tuple[list[_SeedCandidate], list[_SeedCandidate]]:
    """Build slice 2 (core cultural) and slice 3 (entity lookup) with contrastive pairs."""

    cultural_out: list[_SeedCandidate] = []
    lookup_out: list[_SeedCandidate] = []

    es_cards = [c for c in cards if c.region == "es"]
    global_cards = [c for c in cards if c.region == "global"]

    occasions_es = (
        "para una cena informal",
        "para fin de semana en otoño",
        "para diario en ciudad",
        "para una comida familiar",
        "para ir a trabajar sin traje",
        "para una tarde de terrazas",
        "para un concierto en sala",
        "para viajar cómodo",
    )
    occasions_en = (
        "for a casual dinner",
        "for an autumn weekend",
        "for everyday city wear",
        "for a family lunch",
        "for a relaxed office",
        "for a weekend coffee walk",
        "for an evening bar outing",
        "for comfortable city travel",
    )
    budgets = (70, 85, 95, 110, 125, 140, 160)

    def _safe_aliases(card: CulturalStyleCard, lang: Literal["es", "en"]) -> tuple[str, ...]:
        raw = card.aliases_es if lang == "es" else card.aliases_en
        filtered: list[str] = []
        for alias in raw:
            folded = normalize_for_dedup(alias)
            if card.style_id == "japanese_americana" and "americana japonesa" in folded:
                continue
            if card.style_id in {"rockabilly", "western_workwear"} and "americana" in folded:
                continue
            if card.style_id == "business_casual" and "no tie" in folded:
                continue
            filtered.append(alias)
        return tuple(filtered) if filtered else raw

    # 1. Explicit contrastive minimal pairs between Slice 2 (core cultural plan) and Slice 3 (entity lookup)
    # sharing the exact same occasion, budget, exclusion tail, language, and taxonomy mode!
    pair_idx = 0
    paired_cards = es_cards + global_cards[:30]
    for i, entity in enumerate(_ENTITY_LOOKUP_SPECS[:60]):
        card = paired_cards[i % len(paired_cards)]
        mode = _TAXONOMY_MODES[i % len(_TAXONOMY_MODES)]
        ex_es, ex_en = _EXCLUSIONS_BY_MODE[mode][i % len(_EXCLUSIONS_BY_MODE[mode])]
        budget = budgets[i % len(budgets)]
        hint = format_teacher_glossary_hint(card)
        canonical_ent = entity.resolved_canonical_entity_id()

        # Spanish minimal pair
        pair_es = f"pair:plan_lookup:es:{pair_idx:03d}"
        occ_es = occasions_es[i % len(occasions_es)]
        alias_es = _safe_aliases(card, "es")[0]
        pair_ex_es, _ = _safe_cultural_exclusion(alias_es, ex_es, ex_en)
        tail_es = f"{occ_es} por menos de {budget} €, {pair_ex_es}."
        cultural_out.append(
            _SeedCandidate(
                family_id=card.family_id,
                slice="core_cultural_es_global",
                language="es",
                taxonomy_mode=mode,
                query=f"Quiero un look {alias_es} {tail_es}",
                expected_kind="plan",
                teacher_glossary_hint=hint,
                contrastive_pair_id=pair_es,
            )
        )
        lookup_out.append(
            _SeedCandidate(
                family_id=f"ent:{entity.cache_key}",
                slice="entity_lookup_pass1",
                language="es",
                taxonomy_mode=mode,
                query=f"Quiero un look estilo {entity.name_es} {tail_es}",
                expected_kind="lookup",
                contrastive_pair_id=pair_es,
                expected_cache_key=entity.cache_key,
                expected_entity_type=entity.entity_type,
                canonical_entity_id=canonical_ent,
            )
        )
        pair_idx += 1

        # English minimal pair
        pair_en = f"pair:plan_lookup:en:{pair_idx:03d}"
        occ_en = occasions_en[i % len(occasions_en)]
        alias_en = _safe_aliases(card, "en")[0]
        _, pair_ex_en = _safe_cultural_exclusion(alias_en, ex_es, ex_en)
        tail_en = f"{occ_en} under €{budget}, {pair_ex_en}."
        cultural_out.append(
            _SeedCandidate(
                family_id=card.family_id,
                slice="core_cultural_es_global",
                language="en",
                taxonomy_mode=mode,
                query=f"Build a wearable {alias_en} outfit {tail_en}",
                expected_kind="plan",
                teacher_glossary_hint=hint,
                contrastive_pair_id=pair_en,
            )
        )
        lookup_out.append(
            _SeedCandidate(
                family_id=f"ent:{entity.cache_key}",
                slice="entity_lookup_pass1",
                language="en",
                taxonomy_mode=mode,
                query=f"Build a wearable {entity.name_en} outfit {tail_en}",
                expected_kind="lookup",
                contrastive_pair_id=pair_en,
                expected_cache_key=entity.cache_key,
                expected_entity_type=entity.entity_type,
                canonical_entity_id=canonical_ent,
            )
        )
        pair_idx += 1

    # 2. Additional rich cultural queries across all 80 cards (extra weight on Spanish styles)
    templates_es = (
        "Busco ropa {alias} {occ} por menos de {budget} €, {ex}.",
        "Arma un conjunto {alias} {occ} con tope de {budget} € y {ex}.",
        "Quiero vestir {alias} {occ} {ex}.",
        "Dame prendas clave de estética {alias} {occ} hasta {budget} €.",
    )
    templates_en = (
        "Put together a {alias} look {occ} under €{budget}, {ex}.",
        "I want a wearable {alias} outfit {occ}, {ex}.",
        "Recommend key pieces for a {alias} wardrobe {occ} up to {budget} euros.",
        "Give me a {alias} outfit {occ} under {budget} euros, {ex}.",
    )
    for card_idx, card in enumerate(cards):
        hint = format_teacher_glossary_hint(card)
        # Repeat Spanish cards across more aliases/templates for heavy authentic ES coverage
        safe_es = _safe_aliases(card, "es")
        safe_en = _safe_aliases(card, "en")
        es_aliases = safe_es if card.region == "es" else safe_es[:2]
        en_aliases = safe_en[:2]
        for a_idx, alias_es in enumerate(es_aliases):
            for t_idx in range(3 if card.region == "es" else 2):
                mode = _TAXONOMY_MODES[(card_idx + a_idx + t_idx) % len(_TAXONOMY_MODES)]
                ex_es, ex_en = rng.choice(_EXCLUSIONS_BY_MODE[mode])
                ex_es, _ = _safe_cultural_exclusion(alias_es, ex_es, ex_en)
                occ_es = rng.choice(occasions_es)
                if "traje" in normalize_for_dedup(alias_es) and "sin traje" in occ_es:
                    occ_es = "para una cena informal"
                budget = rng.choice(budgets)
                tmpl = templates_es[(a_idx + t_idx) % len(templates_es)]
                cultural_out.append(
                    _SeedCandidate(
                        family_id=card.family_id,
                        slice="core_cultural_es_global",
                        language="es",
                        taxonomy_mode=mode,
                        query=tmpl.format(
                            alias=alias_es, occ=occ_es, budget=budget, ex=ex_es
                        ),
                        expected_kind="plan",
                        teacher_glossary_hint=hint,
                    )
                )
        for a_idx, alias_en in enumerate(en_aliases):
            for t_idx in range(2 if card.region == "global" else 1):
                mode = _TAXONOMY_MODES[(card_idx + a_idx + t_idx + 1) % len(_TAXONOMY_MODES)]
                ex_es, ex_en = rng.choice(_EXCLUSIONS_BY_MODE[mode])
                _, ex_en = _safe_cultural_exclusion(alias_en, ex_es, ex_en)
                occ_en = rng.choice(occasions_en)
                budget = rng.choice(budgets)
                tmpl = templates_en[(a_idx + t_idx) % len(templates_en)]
                cultural_out.append(
                    _SeedCandidate(
                        family_id=card.family_id,
                        slice="core_cultural_es_global",
                        language="en",
                        taxonomy_mode=mode,
                        query=tmpl.format(
                            alias=alias_en, occ=occ_en, budget=budget, ex=ex_en
                        ),
                        expected_kind="plan",
                        teacher_glossary_hint=hint,
                    )
                )

    # 3. Rich Pass-1 lookup pool across all 105 entities
    lkp_templates_es = (
        "Cómo vestía {name} {ctx} adaptado para diario.",
        "Quiero un conjunto inspirado en {name} {ctx} por menos de {budget} €.",
        "Qué prendas definen el estilo de {name} {ctx}, {ex}.",
        "Busco un look tipo {name} {ctx} hasta {budget} € y {ex}.",
        "Adáptame el vestuario de {name} {ctx} para salir por la ciudad.",
    )
    lkp_templates_en = (
        "How did {name} dress {ctx}, adapted for everyday wear?",
        "Give me an outfit inspired by {name} {ctx} under €{budget}.",
        "Recreate the {name} look {ctx}, {ex}.",
        "I want a wearable outfit like {name} {ctx} up to {budget} euros, {ex}.",
        "What key garments define {name} {ctx} for weekend wear?",
    )
    for e_idx, entity in enumerate(_ENTITY_LOOKUP_SPECS):
        canonical_ent = entity.resolved_canonical_entity_id()
        for t_idx in range(4):
            mode = _TAXONOMY_MODES[(e_idx + t_idx) % len(_TAXONOMY_MODES)]
            ex_es, ex_en = rng.choice(_EXCLUSIONS_BY_MODE[mode])
            budget = rng.choice(budgets)
            tmpl_es = lkp_templates_es[(e_idx + t_idx) % len(lkp_templates_es)]
            lookup_out.append(
                _SeedCandidate(
                    family_id=f"ent:{entity.cache_key}",
                    slice="entity_lookup_pass1",
                    language="es",
                    taxonomy_mode=mode,
                    query=tmpl_es.format(
                        name=entity.name_es,
                        ctx=entity.context_es,
                        budget=budget,
                        ex=ex_es,
                    ),
                    expected_kind="lookup",
                    expected_cache_key=entity.cache_key,
                    expected_entity_type=entity.entity_type,
                    canonical_entity_id=canonical_ent,
                )
            )
            tmpl_en = lkp_templates_en[(e_idx + t_idx) % len(lkp_templates_en)]
            lookup_out.append(
                _SeedCandidate(
                    family_id=f"ent:{entity.cache_key}",
                    slice="entity_lookup_pass1",
                    language="en",
                    taxonomy_mode=mode,
                    query=tmpl_en.format(
                        name=entity.name_en,
                        ctx=entity.context_en,
                        budget=budget,
                        ex=ex_en,
                    ),
                    expected_kind="lookup",
                    expected_cache_key=entity.cache_key,
                    expected_entity_type=entity.entity_type,
                    canonical_entity_id=canonical_ent,
                )
            )

    return cultural_out, lookup_out


def _build_grounded_pass2_candidates(rng: random.Random) -> list[_SeedCandidate]:
    budgets = (75, 90, 105, 120, 135, 150, 175)
    templates_es = (
        "Quiero vestir inspirado en {label} por menos de {budget} €, {ex}.",
        "Adapta el estilo de {label} a diario con tejidos {mat_es}, máximo {budget} € y {ex}.",
        "Busco un look basado en {label} para entretiempo, {ex}.",
        "Dame un conjunto tipo {label} hasta {budget} € en acabado {mat_es}.",
        "Necesito prendas clave al estilo de {label} por {budget} € o menos, {ex}.",
    )
    templates_en = (
        "Build a wearable outfit inspired by {label} under €{budget}, {ex}.",
        "Adapt the {label} look for everyday wear in {mat_en} fabrics, up to {budget} euros, {ex}.",
        "Put together an everyday outfit like {label}, {ex}.",
        "Give me key {mat_en} pieces inspired by {label} under {budget} euros.",
        "Create a city look based on {label} up to €{budget}, {ex}.",
    )

    out: list[_SeedCandidate] = []
    for idx, spec in enumerate(_GROUNDED_PASS2_SPECS):
        canonical_ent = normalize_family_id(spec.canonical_entity_id)
        for t_idx in range(10):
            mode = _TAXONOMY_MODES[(idx + t_idx) % len(_TAXONOMY_MODES)]
            ex_es, ex_en = rng.choice(_EXCLUSIONS_BY_MODE[mode])
            # Avoid conflicting material requirement vs material exclusion
            if spec.safe_material_en[1] == "wool" and "lana" in ex_es:
                ex_es, ex_en = ("sin americana ni gorra", "without a blazer or cap")
            if spec.safe_material_en[1] in {"leather", "suede"} and "cuero" in ex_es:
                ex_es, ex_en = ("sin zapatillas ni gorra", "without sneakers or cap")
            budget = rng.choice(budgets)
            tmpl_es = templates_es[t_idx % len(templates_es)]
            out.append(
                _SeedCandidate(
                    family_id=spec.family_id,
                    slice="grounded_lookup_pass2",
                    language="es",
                    taxonomy_mode=mode,
                    query=tmpl_es.format(
                        label=spec.label_es,
                        budget=budget,
                        ex=ex_es,
                        mat_es=spec.safe_material_es[0],
                    ),
                    expected_kind="plan",
                    retrieved_context=spec.retrieved_context,
                    teacher_glossary_hint=None,
                    canonical_entity_id=canonical_ent,
                )
            )
            tmpl_en = templates_en[t_idx % len(templates_en)]
            out.append(
                _SeedCandidate(
                    family_id=spec.family_id,
                    slice="grounded_lookup_pass2",
                    language="en",
                    taxonomy_mode=mode,
                    query=tmpl_en.format(
                        label=spec.label_en,
                        budget=budget,
                        ex=ex_en,
                        mat_en=spec.safe_material_en[0],
                    ),
                    expected_kind="plan",
                    retrieved_context=spec.retrieved_context,
                    teacher_glossary_hint=None,
                    canonical_entity_id=canonical_ent,
                )
            )
    return out


def _build_clarify_and_personalized_candidates(
    rng: random.Random,
) -> tuple[list[_SeedCandidate], list[_SeedCandidate]]:
    """Build slice 5 (clarify vague + nonsense) and slice 7 (personalized plan) with contrastive pairs."""

    clarify_out: list[_SeedCandidate] = []
    personalized_out: list[_SeedCandidate] = []

    # 1. Contrastive minimal pairs: identical open query -> clarify (no taste) vs plan (with taste)
    budgets_es = ("", " por menos de 90 €", " hasta 115 €", " por menos de 130 €")
    budgets_en = ("", " under €90", " up to 115 euros", " under €130")
    pair_idx = 0
    for p_idx, (fam, lang, base_query) in enumerate(_OPEN_CONTRASTIVE_PROMPTS):
        suffixes = budgets_es if lang == "es" else budgets_en
        for s_idx, suffix in enumerate(suffixes):
            mode = _TAXONOMY_MODES[(p_idx + s_idx) % len(_TAXONOMY_MODES)]
            if suffix:
                query = base_query.rstrip(".?") + suffix + ("?" if base_query.endswith("?") else ".")
            else:
                query = base_query
            pair_id = f"pair:clarify_taste:{pair_idx:03d}"
            profile_tag, profile_summary = _TASTE_PROFILES[
                (p_idx + s_idx) % len(_TASTE_PROFILES)
            ]
            clarify_out.append(
                _SeedCandidate(
                    family_id=f"clr:{fam}",
                    slice="clarify_ambiguous_or_nonsense",
                    language=lang,
                    taxonomy_mode=mode,
                    query=query,
                    expected_kind="clarify",
                    user_taste_summary=None,
                    contrastive_pair_id=pair_id,
                )
            )
            personalized_out.append(
                _SeedCandidate(
                    family_id=f"pers:{fam}:{profile_tag}",
                    slice="personalized_with_taste_profile",
                    language=lang,
                    taxonomy_mode=mode,
                    query=query,
                    expected_kind="plan",
                    user_taste_summary=profile_summary,
                    contrastive_pair_id=pair_id,
                )
            )
            pair_idx += 1

    # Additional personalized queries with varied taste profiles so slice 7 always has plenty of stock
    extra_open_es = (
        "Algo resultón para estrenar esta semana",
        "Un conjunto fácil para salir a comer hoy",
        "Ropa con personalidad para una tarde en el centro",
        "Un outfit equilibrado para pasar el día fuera",
        "Algo actual pero discreto para el sábado",
    )
    extra_open_en = (
        "Something sharp to wear out later today",
        "An easy outfit for spending the afternoon downtown",
        "Clothes with character for a casual evening plan",
        "A balanced outfit for a full day in the city",
        "Something modern yet understated for Saturday",
    )
    for idx, text in enumerate(extra_open_es):
        for p_idx, (profile_tag, profile_summary) in enumerate(_TASTE_PROFILES):
            mode = _TAXONOMY_MODES[(idx + p_idx) % len(_TAXONOMY_MODES)]
            budget = rng.choice((80, 100, 120, 140))
            personalized_out.append(
                _SeedCandidate(
                    family_id=f"pers:extra-es-{idx}:{profile_tag}",
                    slice="personalized_with_taste_profile",
                    language="es",
                    taxonomy_mode=mode,
                    query=f"{text} por menos de {budget} €.",
                    expected_kind="plan",
                    user_taste_summary=profile_summary,
                )
            )
    for idx, text in enumerate(extra_open_en):
        for p_idx, (profile_tag, profile_summary) in enumerate(_TASTE_PROFILES):
            mode = _TAXONOMY_MODES[(idx + p_idx + 1) % len(_TAXONOMY_MODES)]
            budget = rng.choice((80, 100, 120, 140))
            personalized_out.append(
                _SeedCandidate(
                    family_id=f"pers:extra-en-{idx}:{profile_tag}",
                    slice="personalized_with_taste_profile",
                    language="en",
                    taxonomy_mode=mode,
                    query=f"{text} under €{budget}.",
                    expected_kind="plan",
                    user_taste_summary=profile_summary,
                )
            )

    # 2. Fabricated nonsense aesthetic names (disjoint from v1 and v2 nonsense tokens!)
    prefixes = (
        "zenvor",
        "malken",
        "prilox",
        "drovik",
        "surnel",
        "kestrin",
        "vornex",
        "lurdan",
        "trelok",
        "halven",
        "corvidex",
        "bexlor",
    )
    suffixes = (
        "weft",
        "glint",
        "drape",
        "shard",
        "plume",
        "knurl",
        "flange",
        "braid",
        "weave",
        "plait",
    )
    nonsense_es = (
        "Quiero vestir al estilo {tok} para diario.",
        "Busco prendas de estética {tok} para salir.",
        "Recomiéndame un conjunto {tok} completo.",
    )
    nonsense_en = (
        "Give me a complete {tok} aesthetic outfit.",
        "How do I dress in the {tok} style for the weekend?",
        "Recommend core garments for the {tok} look.",
    )
    n_idx = 0
    for pref in prefixes:
        for suf in suffixes:
            tok = f"{pref} {suf}"
            mode = _TAXONOMY_MODES[n_idx % len(_TAXONOMY_MODES)]
            clarify_out.append(
                _SeedCandidate(
                    family_id=f"clr:nonsense-{pref}-{suf}",
                    slice="clarify_ambiguous_or_nonsense",
                    language="es",
                    taxonomy_mode=mode,
                    query=nonsense_es[n_idx % len(nonsense_es)].format(tok=tok),
                    expected_kind="clarify",
                )
            )
            clarify_out.append(
                _SeedCandidate(
                    family_id=f"clr:nonsense-{pref}-{suf}",
                    slice="clarify_ambiguous_or_nonsense",
                    language="en",
                    taxonomy_mode=_TAXONOMY_MODES[(n_idx + 1) % len(_TAXONOMY_MODES)],
                    query=nonsense_en[n_idx % len(nonsense_en)].format(tok=tok),
                    expected_kind="clarify",
                )
            )
            n_idx += 1

    return clarify_out, personalized_out


def _build_no_results_candidates(rng: random.Random) -> list[_SeedCandidate]:
    templates_es = (
        "Quiero un look inspirado en {ent} para el fin de semana.",
        "Cómo vestía {ent}, adaptado a diario por menos de {budget} €.",
        "Busco prendas clave del estilo de {ent} para salir.",
        "Adáptame la estética de {ent} con un presupuesto de {budget} €.",
        "Qué ropa llevaría alguien al estilo de {ent} en otoño.",
        "Arma un conjunto basado en {ent} para una cena informal.",
    )
    templates_en = (
        "Build an everyday outfit inspired by {ent}.",
        "How did {ent} dress, adapted for daily wear under €{budget}?",
        "Give me key pieces from the look of {ent} for going out.",
        "Recreate the style of {ent} within a {budget} euro budget.",
        "Put together an autumn outfit based on {ent}.",
        "Recommend a casual dinner look inspired by {ent}.",
    )
    budgets = (80, 95, 110, 130, 150)
    out: list[_SeedCandidate] = []
    for idx, (fam, ent_es, ent_en) in enumerate(_NO_RESULTS_ENTITIES):
        canonical_ent = normalize_family_id(fam)
        for t_idx in range(len(templates_es)):
            mode = _TAXONOMY_MODES[(idx + t_idx) % len(_TAXONOMY_MODES)]
            budget = rng.choice(budgets)
            out.append(
                _SeedCandidate(
                    family_id=fam,
                    slice="grounded_no_results_pass2",
                    language="es",
                    taxonomy_mode=mode,
                    query=templates_es[t_idx].format(ent=ent_es, budget=budget),
                    expected_kind="clarify",
                    retrieved_context="NO_RESULTS",
                    canonical_entity_id=canonical_ent,
                )
            )
            out.append(
                _SeedCandidate(
                    family_id=fam,
                    slice="grounded_no_results_pass2",
                    language="en",
                    taxonomy_mode=_TAXONOMY_MODES[(idx + t_idx + 1) % len(_TAXONOMY_MODES)],
                    query=templates_en[t_idx].format(ent=ent_en, budget=budget),
                    expected_kind="clarify",
                    retrieved_context="NO_RESULTS",
                    canonical_entity_id=canonical_ent,
                )
            )
    return out


def _allocate_slice_targets(target_count: int) -> dict[SeedSliceV2, int]:
    raw_counts: dict[SeedSliceV2, int] = {
        slice_name: max(1, int(target_count * weight))
        for slice_name, weight in _SLICE_WEIGHTS.items()
    }
    remainder = target_count - sum(raw_counts.values())
    order: tuple[SeedSliceV2, ...] = (
        "core_cultural_es_global",
        "entity_lookup_pass1",
        "direct_attributes_es_en",
        "grounded_lookup_pass2",
        "clarify_ambiguous_or_nonsense",
        "grounded_no_results_pass2",
        "personalized_with_taste_profile",
    )
    idx = 0
    while remainder > 0:
        raw_counts[order[idx % len(order)]] += 1
        remainder -= 1
        idx += 1
    while remainder < 0:
        key = order[idx % len(order)]
        if raw_counts[key] > 1:
            raw_counts[key] -= 1
            remainder += 1
        idx += 1
    return raw_counts


def generate_v2_seed_queries(
    *,
    target_count: int = 3000,
    seed: int = 2026,
    forbidden_queries: Sequence[str] = (),
    forbidden_families: Sequence[str] = (),
) -> tuple[SeedQueryV2, ...]:
    """Generate a balanced, leakage-free bilingual v2 SFT seed bank."""

    if target_count < 14:
        raise ValueError("target_count must be at least 14")

    rng = random.Random(seed)
    cards = load_cultural_glossary()
    forbidden_q_norm = {normalize_for_dedup(q) for q in forbidden_queries if q.strip()}
    forbidden_fams = {f.strip() for f in forbidden_families if f.strip()}
    family_to_canonical: dict[str, str] = {
        normalize_family_id(f"ent:{entity.cache_key}"): entity.resolved_canonical_entity_id()
        for entity in _ENTITY_LOOKUP_SPECS
    }
    for spec in _GROUNDED_PASS2_SPECS:
        family_to_canonical[normalize_family_id(spec.family_id)] = normalize_family_id(
            spec.canonical_entity_id
        )
    forbidden_fams_norm: set[str] = set()
    for fam in forbidden_fams:
        norm_fam = normalize_family_id(fam)
        if norm_fam:
            forbidden_fams_norm.add(norm_fam)
            mapped = family_to_canonical.get(norm_fam)
            if mapped:
                forbidden_fams_norm.add(mapped)

    direct_pool = _build_direct_attribute_candidates(rng)
    cultural_pool, lookup_pool = _build_cultural_and_contrastive_candidates(cards, rng)
    grounded_pool = _build_grounded_pass2_candidates(rng)
    clarify_pool, personalized_pool = _build_clarify_and_personalized_candidates(rng)
    no_results_pool = _build_no_results_candidates(rng)

    pools: dict[SeedSliceV2, list[_SeedCandidate]] = {
        "direct_attributes_es_en": direct_pool,
        "core_cultural_es_global": cultural_pool,
        "entity_lookup_pass1": lookup_pool,
        "grounded_lookup_pass2": grounded_pool,
        "clarify_ambiguous_or_nonsense": clarify_pool,
        "grounded_no_results_pass2": no_results_pool,
        "personalized_with_taste_profile": personalized_pool,
    }

    def _is_allowed(cand: _SeedCandidate) -> bool:
        norm = normalize_for_dedup(cand.query)
        if not norm or norm in forbidden_q_norm:
            return False
        if cand.family_id in forbidden_fams:
            return False
        fam_norm = normalize_family_id(cand.family_id)
        if fam_norm and fam_norm in forbidden_fams_norm:
            return False
        if cand.canonical_entity_id:
            if cand.canonical_entity_id in forbidden_fams:
                return False
            canon_norm = normalize_family_id(cand.canonical_entity_id)
            if canon_norm and canon_norm in forbidden_fams_norm:
                return False
        return True

    def _dedup_key(cand: _SeedCandidate) -> tuple[str, str, str]:
        return (
            normalize_for_dedup(cand.query),
            cand.retrieved_context or "",
            cand.user_taste_summary or "",
        )

    targets = _allocate_slice_targets(target_count)
    selected_by_slice: dict[SeedSliceV2, list[_SeedCandidate]] = {
        s: [] for s in pools
    }
    seen_keys: set[tuple[str, str, str]] = set()

    # Step 1: Prioritize keeping complete contrastive pairs intact across paired slices!
    pair_groups: dict[str, list[_SeedCandidate]] = {}
    for slice_name in (
        "core_cultural_es_global",
        "entity_lookup_pass1",
        "clarify_ambiguous_or_nonsense",
        "personalized_with_taste_profile",
    ):
        for cand in pools[slice_name]:
            if cand.contrastive_pair_id and _is_allowed(cand):
                pair_groups.setdefault(cand.contrastive_pair_id, []).append(cand)

    pair_ids = list(pair_groups)
    rng.shuffle(pair_ids)
    for pair_id in pair_ids:
        members = pair_groups[pair_id]
        if len(members) != 2:
            continue
        if all(len(selected_by_slice[m.slice]) < targets[m.slice] for m in members):
            keys = [_dedup_key(m) for m in members]
            if keys[0] != keys[1] and all(k not in seen_keys for k in keys):
                for member, key in zip(members, keys, strict=True):
                    selected_by_slice[member.slice].append(member)
                    seen_keys.add(key)

    # Step 2: Fill remaining quota per slice deterministically from filtered pools.
    for slice_name, pool in pools.items():
        needed = targets[slice_name]
        # Prefer unpaired items next, shuffled deterministically
        remaining_cands = [c for c in pool if _is_allowed(c)]
        rng.shuffle(remaining_cands)
        for cand in remaining_cands:
            if len(selected_by_slice[slice_name]) >= needed:
                break
            key = _dedup_key(cand)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            selected_by_slice[slice_name].append(cand)
        if len(selected_by_slice[slice_name]) < needed:
            raise ValueError(
                f"Insufficient candidates for slice '{slice_name}': "
                f"got {len(selected_by_slice[slice_name])}, needed {needed}"
            )

    combined: list[_SeedCandidate] = []
    for items in selected_by_slice.values():
        combined.extend(items)
    rng.shuffle(combined)

    result = tuple(
        SeedQueryV2(
            seed_id=_content_seed_id(
                slice_name=item.slice,
                language=item.language,
                taxonomy_mode=item.taxonomy_mode,
                query=item.query,
                retrieved_context=item.retrieved_context,
                user_taste_summary=item.user_taste_summary,
            ),
            family_id=item.family_id,
            slice=item.slice,
            language=item.language,
            taxonomy_mode=item.taxonomy_mode,
            allowed_categories=categories_for_mode(item.taxonomy_mode),
            query=item.query,
            expected_kind=item.expected_kind,
            retrieved_context=item.retrieved_context,
            user_taste_summary=item.user_taste_summary,
            teacher_glossary_hint=item.teacher_glossary_hint,
            contrastive_pair_id=item.contrastive_pair_id,
            expected_cache_key=item.expected_cache_key,
            expected_entity_type=item.expected_entity_type,
            canonical_entity_id=item.canonical_entity_id,
        )
        for item in combined
    )
    if len({item.seed_id for item in result}) != len(result):
        raise AssertionError("Duplicate content-derived seed_id collision detected")
    return result


def _infer_role_for_category(category: str) -> str:
    lower = category.strip().casefold()
    if lower in {
        "sneakers",
        "boots",
        "bootie",
        "loafers",
        "sandals",
        "flat shoe",
        "flat shoes",
        "flip flop",
        "slippers",
        "other shoe",
        "ankle boots",
    }:
        return "footwear"
    if lower in {
        "trousers",
        "chinos",
        "jeans",
        "shorts",
        "swimwear bottom",
        "pyjama bottom",
    }:
        return "bottom"
    if lower in {
        "jacket",
        "coat",
        "blazer",
        "overshirt",
        "tailored waistcoat",
        "outdoor waistcoat",
    }:
        return "outerwear"
    if lower in {
        "shirt",
        "sweater",
        "cardigan",
        "hoodie",
        "t-shirt",
        "polo shirt",
        "top",
        "vest top",
    }:
        return "top"
    if lower in {
        "garment set",
        "jumpsuit/playsuit",
        "pyjama set",
        "costumes",
    }:
        return "full_piece"
    return "item"


def _sanitize_cache_key(text: str) -> str:
    norm = normalize_for_dedup(text).replace(" ", "_")
    norm = re.sub(r"_+", "_", norm).strip("_")
    if len(norm) < 2:
        return "style_reference"
    return norm[:80].rstrip("_") or "style_reference"


def _color_label(color: str) -> str:
    mapping = {
        "Dark Blue": "navy",
        "Light Blue": "light blue",
        "Dark Green": "dark green",
        "Light Green": "light green",
        "Dark Grey": "charcoal",
        "Light Grey": "light grey",
        "Yellowish Brown": "dark brown",
        "Dark Beige": "dark beige",
        "Light Beige": "light beige",
        "Off White": "off-white",
        "Light Pink": "light pink",
    }
    return mapping.get(color, color.casefold())


def simulate_v2_teacher_response(seed: SeedQueryV2) -> str:
    """Produce a deterministic, schema-valid v2 teacher JSON for --fake tests."""

    is_no_results = (
        seed.retrieved_context is not None
        and seed.retrieved_context.strip().upper() == "NO_RESULTS"
    )
    if seed.expected_kind == "clarify" or is_no_results:
        if is_no_results:
            question = (
                "No he encontrado referencias de vestuario para esa persona o obra. ¿Puedes describir las prendas clave o el estilo que buscas?"
                if seed.language == "es"
                else "I could not find wardrobe references for that entity. Could you describe the key garments or aesthetic you want?"
            )
        else:
            question = (
                "¿Qué tipo de ocasión, estilo o prendas concretas te apetece priorizar para este conjunto?"
                if seed.language == "es"
                else "What occasion, aesthetic direction, or specific garments would you like to prioritize for this outfit?"
            )
        payload: dict[str, Any] = {
            "kind": "clarify",
            "plan": None,
            "lookup": None,
            "question": question,
        }
        return json.dumps(payload, ensure_ascii=False)

    if seed.expected_kind == "lookup":
        cache_key = (
            seed.expected_cache_key
            if seed.expected_cache_key
            and re.fullmatch(r"^[a-z0-9]+(?:_[a-z0-9]+)*$", seed.expected_cache_key)
            else _sanitize_cache_key(seed.query)
        )
        entity_type = (
            seed.expected_entity_type
            if seed.expected_entity_type in _VALID_ENTITY_TYPES
            else "person"
        )
        readable = cache_key.replace("_", " ")
        lookup_query = f"{readable} signature outfit clothing style wardrobe"[:180]
        payload = {
            "kind": "lookup",
            "plan": None,
            "lookup": {
                "cache_key": cache_key,
                "lookup_query": lookup_query,
                "entity_type": entity_type,
            },
            "question": None,
        }
        return json.dumps(payload, ensure_ascii=False)

    # expected_kind == "plan"
    parsed = extract_constraints(seed.query)
    allowed_set = set(seed.allowed_categories) if seed.allowed_categories else None

    excluded_cats = [
        c for c in parsed.excluded_types if allowed_set is None or c in allowed_set
    ]
    excluded_cat_lower = {c.casefold() for c in excluded_cats}

    excluded_attrs = list(parsed.excluded_terms)
    if parsed.no_prominent_logos and "logo" not in excluded_attrs:
        excluded_attrs.append("logo")
    excluded_attr_lower = {a.casefold() for a in excluded_attrs}

    # Expand forbidden words for branch descriptions and materials to avoid self-contradictions
    forbidden_terms: set[str] = set(excluded_attr_lower)
    if forbidden_terms & {"jeans", "denim"}:
        forbidden_terms.update({"jeans", "denim"})
    if forbidden_terms & {"logo", "print", "graphic", "branding"}:
        forbidden_terms.update({"logo", "print", "graphic", "branding"})
    if forbidden_terms & {"football", "team"}:
        forbidden_terms.update({"football", "team"})
    if forbidden_terms & {"wool", "merino", "cashmere", "tweed", "lambwool"}:
        forbidden_terms.update({"wool", "merino", "cashmere", "tweed", "lambwool"})
    if forbidden_terms & {"leather", "suede"}:
        forbidden_terms.update({"leather", "suede"})
    if any(
        w in c
        for c in excluded_cat_lower
        for w in ("hat", "cap", "beanie")
    ):
        forbidden_terms.update({"hat", "cap", "beanie"})
    if any(w in c for c in excluded_cat_lower for w in ("sneaker", "trainer")):
        forbidden_terms.update({"sneaker", "trainer"})
    if any(w in c for c in excluded_cat_lower for w in ("boot", "bootie")):
        forbidden_terms.update({"boot", "bootie"})
    if any("blazer" in c for c in excluded_cat_lower):
        forbidden_terms.add("blazer")
    if any("hoodie" in c for c in excluded_cat_lower):
        forbidden_terms.add("hoodie")
    if any("tie" == c or "tie" in c.split() for c in excluded_cat_lower):
        forbidden_terms.add("tie")
    if any(w in c for c in excluded_cat_lower for w in ("waistcoat", "vest", "gilet")):
        forbidden_terms.update({"waistcoat", "vest", "gilet"})

    def _category_forbidden(cat: str) -> bool:
        cl = cat.casefold()
        if cl in excluded_cat_lower:
            return True
        if cl in {"jeans", "denim"} and ("jeans" in forbidden_terms or "denim" in forbidden_terms):
            return True
        if any(w in cl for w in ("hat", "cap", "beanie")) and (
            forbidden_terms & {"hat", "cap", "beanie"}
        ):
            return True
        if any(w in cl for w in ("boot", "bootie")) and any(
            w in e for e in excluded_cat_lower for w in ("boot", "bootie")
        ):
            return True
        return "waistcoat" in cl and any("waistcoat" in e for e in excluded_cat_lower)

    def _pick_category(preferred: Sequence[str], fallback: str) -> str:
        if allowed_set is None:
            for cand in preferred:
                if not _category_forbidden(cand):
                    return cand
            return fallback
        for cand in preferred:
            if cand in allowed_set and not _category_forbidden(cand):
                return cand
        for cand in sorted(allowed_set):
            if not _category_forbidden(cand) and cand not in {
                "Unknown",
                "Costumes",
                "Garment Set",
                "Giftbox",
                "Pyjama set",
                "Pyjama bottom",
                "Swimwear bottom",
                "Jumpsuit/Playsuit",
                "Keychain",
            }:
                return cand
        return fallback

    req_materials = [
        m for m in parsed.required_materials if m.casefold() not in forbidden_terms
    ]
    safe_default_mat = next(
        (m for m in ("cotton", "linen", "twill", "canvas") if m not in forbidden_terms),
        "cotton",
    )
    primary_mat = req_materials[0] if req_materials else safe_default_mat

    color_labels = [_color_label(c) for c in parsed.required_colors[:2]]
    primary_color_phrase = f"{color_labels[0]} " if color_labels else "neutral navy "

    primary_cat = _pick_category(
        (
            *parsed.required_types,
            "Jacket",
            "Overshirt",
            "Shirt",
            "Sweater",
            "Cardigan",
        ),
        "Shirt",
    )
    secondary_cat = _pick_category(
        ("Trousers", "Chinos", "Shirt", "Sweater", "T-shirt"),
        "Trousers",
    )
    if secondary_cat == primary_cat:
        secondary_cat = _pick_category(("Shirt", "T-shirt", "Sweater", "Trousers"), "Shirt")

    def _clean_phrase(text: str) -> str:
        result = text
        for term in sorted(forbidden_terms, key=len, reverse=True):
            result = re.sub(rf"\b{re.escape(term)}s?\b", "woven", result, flags=re.IGNORECASE)
        return " ".join(result.split())

    primary_desc = _clean_phrase(
        f"Clean structured {primary_color_phrase}{primary_mat} {primary_cat.lower()} with solid unbranded finish"
    )
    if len(primary_desc) < 12:
        primary_desc = f"Classic everyday {primary_mat} {primary_cat.lower()} with clean silhouette"

    secondary_desc = _clean_phrase(
        f"Straight-leg {safe_default_mat} {secondary_cat.lower()} in warm stone tone with clean minimalist tailoring"
    )
    if secondary_desc == primary_desc:
        secondary_desc = f"Relaxed everyday {safe_default_mat} {secondary_cat.lower()} in deep olive tone with clean seams"

    budget_obj = (
        {
            "min_amount": parsed.price.min_eur,
            "max_amount": parsed.price.max_eur,
            "currency": parsed.price.currency,
        }
        if parsed.price is not None
        else None
    )

    required_cats = [
        c
        for c in parsed.required_types
        if (allowed_set is None or c in allowed_set) and not _category_forbidden(c)
    ][:4]
    if (
        allowed_set is not None
        and "Jeans" in allowed_set
        and ("jeans" in forbidden_terms or "denim" in forbidden_terms)
        and "Jeans" not in excluded_cats
    ):
        excluded_cats.append("Jeans")

    searches = [
        {
            "role": _infer_role_for_category(primary_cat),
            "distinctive": True,
            "categories": [primary_cat],
            "description": primary_desc[:180],
            "materials": req_materials or [primary_mat],
            "color_families": list(parsed.required_colors[:2]),
        },
        {
            "role": _infer_role_for_category(secondary_cat),
            "distinctive": False,
            "categories": [secondary_cat],
            "description": secondary_desc[:180],
            "materials": [safe_default_mat],
            "color_families": [],
        },
    ]

    interpretation = (
        "Grounded v2 expansion synthesizing requested wardrobe cues and explicit constraints."
        if seed.retrieved_context
        else (
            "Personalized v2 expansion aligning the user taste profile with explicit constraints."
            if seed.user_taste_summary
            else "Structured v2 expansion preserving requested style aesthetics and all explicit constraints."
        )
    )

    payload = {
        "kind": "plan",
        "plan": {
            "interpretation": interpretation,
            "hard_constraints": {
                "budget": budget_obj,
                "required_categories": required_cats,
                "excluded_categories": excluded_cats,
                "color_families": list(parsed.required_colors[:4]),
                "required_materials": req_materials,
                "excluded_attributes": excluded_attrs,
            },
            "searches": searches,
        },
        "lookup": None,
        "question": None,
    }
    return json.dumps(payload, ensure_ascii=False)


__all__ = [
    "GENERAL_ECOMMERCE_CATEGORIES",
    "HM_MENSWEAR_CATEGORIES",
    "DecisionKindV2",
    "EntityTypeV2",
    "SeedQueryV2",
    "SeedSliceV2",
    "generate_v2_seed_queries",
    "normalize_family_id",
    "simulate_v2_teacher_response",
]
