"""Deterministic, leakage-free bilingual seed query generator for expander SFT."""

from __future__ import annotations

import json
import random
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any, Literal

from styleos.retrieval.constraints import extract_constraints

TaxonomyMode = Literal["hm_menswear", "general_ecommerce", "open"]
SeedSlice = Literal[
    "cultural_reference",
    "aesthetic_style",
    "attribute_material",
    "budget_and_exclusions",
    "abstention_clarify",
]

HM_MENSWEAR_CATEGORIES: tuple[str, ...] = (
    "Backpack",
    "Bag",
    "Beanie",
    "Belt",
    "Blazer",
    "Bootie",
    "Boots",
    "Bracelet",
    "Braces",
    "Bucket hat",
    "Cap",
    "Cap/peaked",
    "Cardigan",
    "Coat",
    "Costumes",
    "Cross-body bag",
    "Dungarees",
    "Earring",
    "Eyeglasses",
    "Felt hat",
    "Flat shoe",
    "Flat shoes",
    "Flip flop",
    "Garment Set",
    "Giftbox",
    "Gloves",
    "Hat/beanie",
    "Hat/brim",
    "Hoodie",
    "Jacket",
    "Jumpsuit/Playsuit",
    "Keychain",
    "Necklace",
    "Other accessories",
    "Other shoe",
    "Outdoor Waistcoat",
    "Polo shirt",
    "Pyjama bottom",
    "Pyjama set",
    "Ring",
    "Sandals",
    "Scarf",
    "Shirt",
    "Shorts",
    "Slippers",
    "Sneakers",
    "Socks",
    "Straw hat",
    "Sunglasses",
    "Sweater",
    "Swimwear bottom",
    "T-shirt",
    "Tailored Waistcoat",
    "Tie",
    "Top",
    "Trousers",
    "Unknown",
    "Vest top",
    "Wallet",
    "Watch",
    "Weekend/Gym bag",
)

GENERAL_ECOMMERCE_CATEGORIES: tuple[str, ...] = (
    "Bag",
    "Beanie",
    "Belt",
    "Blazer",
    "Boots",
    "Cap",
    "Cardigan",
    "Chinos",
    "Coat",
    "Hoodie",
    "Jacket",
    "Jeans",
    "Loafers",
    "Overshirt",
    "Polo shirt",
    "Scarf",
    "Shirt",
    "Shorts",
    "Sneakers",
    "Sunglasses",
    "Sweater",
    "T-shirt",
    "Trousers",
    "Watch",
)


@dataclass(frozen=True, slots=True)
class SeedQuery:
    """Single SFT input seed with target taxonomy mode and expected supervision metadata."""

    seed_id: str
    family_id: str
    slice: SeedSlice
    language: Literal["es", "en"]
    taxonomy_mode: TaxonomyMode
    allowed_categories: tuple[str, ...] | None
    query: str
    expect_clarify: bool

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["allowed_categories"] = (
            list(self.allowed_categories)
            if self.allowed_categories is not None
            else None
        )
        return payload


def normalize_for_dedup(text: str) -> str:
    """Normalize text for exact/near-duplicate leakage filtering."""

    decomposed = unicodedata.normalize("NFKD", text.casefold())
    ascii_text = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]+", " ", ascii_text).strip()


def filter_leakage(
    seeds: Sequence[SeedQuery], forbidden_queries: Sequence[str]
) -> tuple[SeedQuery, ...]:
    """Remove any seed whose normalized query matches any held-out/dev benchmark query."""

    forbidden = {normalize_for_dedup(q) for q in forbidden_queries if q.strip()}
    seen: set[str] = set()
    kept: list[SeedQuery] = []
    for item in seeds:
        norm = normalize_for_dedup(item.query)
        if not norm or norm in forbidden or norm in seen:
            continue
        seen.add(norm)
        kept.append(item)
    return tuple(kept)


def categories_for_mode(mode: TaxonomyMode) -> tuple[str, ...] | None:
    if mode == "hm_menswear":
        return HM_MENSWEAR_CATEGORIES
    if mode == "general_ecommerce":
        return GENERAL_ECOMMERCE_CATEGORIES
    return None


def _build_cultural_pool() -> list[tuple[Literal["es", "en"], str, str]]:
    icons = (
        ("Paul Newman", "70s casual racing", "casual años 70"),
        ("Alain Delon", "clean Riviera tailoring", "sastrería Riviera"),
        ("Miles Davis", "cool jazz minimalism", "minimalismo jazz"),
        ("Harrison Ford", "rugged vintage explorer", "aire aventurero"),
        ("Robert Redford", "classic American prep", "clásico americano"),
        ("Keanu Reeves", "dark understated streetwear", "urbano oscuro"),
        ("Bruce Springsteen", "vintage denim Americana", "denim clásico"),
        ("Cary Grant", "timeless crisp tailoring", "elegancia atemporal"),
        ("Tyler The Creator", "colorful preppy skate", "prep colorido"),
        ("A$AP Rocky", "tailored street layering", "capas urbanas"),
        ("Jeremy Allen White", "elevated workwear basics", "workwear depurado"),
        ("Paul Mescal", "relaxed retro sportswear", "retro relajado"),
        ("Donald Glover", "warm 70s knitwear", "punto cálido años 70"),
        ("Ryan Gosling", "clean retro jacket layers", "chaqueta retro limpia"),
        ("David Byrne", "boxy minimalist tailoring", "sastrería amplia"),
        ("Thom Yorke", "layered indie dark tones", "indie tonos oscuros"),
        ("Damon Albarn", "90s Britpop track casual", "britpop años 90"),
        ("Alex Turner", "sleek mod rockabilly", "rockabilly mod"),
        ("Pharrell Williams", "playful luxury workwear", "workwear creativo"),
        ("Stanley Tucci", "refined Italian smart casual", "smart casual italiano"),
    )
    contexts_es = (
        "para diario",
        "para ir a trabajar sin traje",
        "para una cena informal",
        "para fin de semana en otoño",
        "por menos de 90 €",
        "por menos de 120 € sin logos",
    )
    contexts_en = (
        "for everyday wear",
        "adapted for a casual office",
        "for a weekend coffee run",
        "for autumn layering",
        "under 90 euros",
        "under 120 euros without logos",
    )
    out: list[tuple[Literal["es", "en"], str, str]] = []
    for name, _, ctx_es in icons:
        for tail_es in contexts_es:
            out.append(
                (
                    "es",
                    f"Quiero vestir inspirado en {name} ({ctx_es}) {tail_es}.",
                    "cult:" + normalize_for_dedup(name).replace(" ", "-"),
                )
            )
        for tail_en in contexts_en:
            out.append(
                (
                    "en",
                    f"I want an outfit inspired by {name} {tail_en}.",
                    "cult:" + normalize_for_dedup(name).replace(" ", "-"),
                )
            )
    return out


def _build_aesthetic_pool() -> list[tuple[Literal["es", "en"], str, str]]:
    styles = (
        ("western workwear", "workwear vaquero del oeste"),
        ("quiet luxury", "lujo silencioso"),
        ("mod británico", "British mod"),
        ("Mediterranean resort linen", "lino resort mediterráneo"),
        ("Milanese knitwear", "punto milanés"),
        ("normcore", "normcore pulido"),
        ("dark academia", "dark academia"),
        ("coastal grandmother", "estilo costero relajado"),
        ("heritage workwear", "workwear clásico"),
        ("vintage tennis", "tenniscore clásico"),
        ("French Riviera", "estilo Riviera francesa"),
        ("cyber minimal", "minimalismo técnico"),
        ("preppy relajado", "relaxed prep"),
        ("indie sleaze", "indie sleaze"),
        ("retro sportswear", "sportswear retro"),
        ("architectural monochrome", "arquitecto monocromo"),
    )
    occasions_es = (
        "para una cita en un bar",
        "para ir a la oficina sin corbata",
        "para viajar cómodo en tren",
        "para una exposición de tarde",
        "para una comida familiar",
        "para un día lluvioso en ciudad",
    )
    occasions_en = (
        "for a relaxed wine bar date",
        "for a creative agency office",
        "for a long train journey",
        "for a weekend gallery visit",
        "for an autumn city walk",
        "for an informal Friday at work",
    )
    out: list[tuple[Literal["es", "en"], str, str]] = []
    for style_en, style_es in styles:
        for occ_es in occasions_es:
            out.append(
                (
                    "es",
                    f"Busco un look {style_es} {occ_es}.",
                    "aest:" + normalize_for_dedup(style_en).replace(" ", "-"),
                )
            )
        for occ_en in occasions_en:
            out.append(
                (
                    "en",
                    f"Give me a wearable {style_en} look {occ_en}.",
                    "aest:" + normalize_for_dedup(style_en).replace(" ", "-"),
                )
            )
    return out


def _build_attribute_material_pool() -> list[tuple[Literal["es", "en"], str, str]]:
    items = (
        ("chaqueta", "jacket"),
        ("pantalón", "trousers"),
        ("camisa", "shirt"),
        ("jersey", "sweater"),
        ("sudadera", "hoodie"),
        ("abrigo", "coat"),
        ("cárdigan", "cardigan"),
        ("polo", "polo shirt"),
    )
    materials = (
        ("de pana", "corduroy"),
        ("de lino", "linen"),
        ("de lana", "wool"),
        ("de algodón", "cotton"),
        ("de sarga", "twill"),
        ("de franela", "flannel"),
    )
    colors = (
        ("verde oscuro", "dark green"),
        ("azul marino", "navy"),
        ("beige", "beige"),
        ("gris claro", "light grey"),
        ("marrón oscuro", "dark brown"),
        ("negro", "black"),
    )
    out: list[tuple[Literal["es", "en"], str, str]] = []
    for item_es, item_en in items:
        for mat_es, mat_en in materials:
            for col_es, col_en in colors:
                out.append(
                    (
                        "es",
                        f"Busco {item_es} {mat_es} {col_es} para diario.",
                        f"attr:{item_en}-{mat_en}".replace(" ", "-"),
                    )
                )
                out.append(
                    (
                        "en",
                        f"Show me a {col_en} {mat_en} {item_en} for everyday wear.",
                        f"attr:{item_en}-{mat_en}".replace(" ", "-"),
                    )
                )
    return out


def _build_budget_exclusion_pool() -> list[tuple[Literal["es", "en"], str, str]]:
    budgets = (40, 55, 70, 80, 95, 110, 150)
    garments = (
        ("una chaqueta estilo workwear", "a workwear jacket"),
        ("un conjunto arreglado de verano", "a smart summer outfit"),
        ("ropa cómoda de entretiempo", "a transitional weekend outfit"),
        ("un look minimalista de oficina", "a minimalist office look"),
        ("una sobrecamisa versátil", "a versatile overshirt"),
        ("un abrigo limpio de invierno", "a clean winter coat"),
    )
    exclusions = (
        ("sin americana", "without a blazer"),
        ("nada de vaqueros", "no jeans"),
        ("sin logos grandes", "without visible logos"),
        ("sin corbata ni americana", "no tie and no blazer"),
        ("sin sombrero ni gorra", "without hats or caps"),
    )
    out: list[tuple[Literal["es", "en"], str, str]] = []
    for g_es, g_en in garments:
        for b in budgets:
            for ex_es, ex_en in exclusions:
                out.append(
                    (
                        "es",
                        f"Quiero {g_es} por menos de {b} € {ex_es}.",
                        "ex:"
                        + normalize_for_dedup(f"{g_en} {ex_en}").replace(" ", "-"),
                    )
                )
                out.append(
                    (
                        "en",
                        f"I need {g_en} under €{b} {ex_en}.",
                        "ex:"
                        + normalize_for_dedup(f"{g_en} {ex_en}").replace(" ", "-"),
                    )
                )
    return out


def _build_abstention_pool() -> list[tuple[Literal["es", "en"], str, str]]:
    prefixes = (
        "plav",
        "nort",
        "vask",
        "drem",
        "korv",
        "feln",
        "tarn",
        "seld",
        "bren",
        "marv",
        "celt",
        "griv",
    )
    suffixes = (
        "mode",
        "fold",
        "span",
        "tone",
        "cast",
        "helm",
        "crest",
        "vale",
        "mark",
        "form",
    )
    templates_es = (
        "Quiero vestir al estilo {token} para salir.",
        "Busco un look {token} para diario.",
        "¿Qué prendas definen el estilo {token}?",
    )
    templates_en = (
        "Give me the signature {token} aesthetic outfit.",
        "Put together a {token} look for the weekend.",
        "Which garments define the {token} style?",
    )
    out: list[tuple[Literal["es", "en"], str, str]] = []
    for p in prefixes:
        for suffix in suffixes:
            token = f"{p}{suffix}"
            for template in templates_es:
                out.append(("es", template.format(token=token), f"abs:{p}-{suffix}"))
            for template in templates_en:
                out.append(("en", template.format(token=token), f"abs:{p}-{suffix}"))
    return out


def generate_seed_queries(
    count: int = 600,
    *,
    seed: int = 42,
    forbidden_queries: Sequence[str] = (),
) -> tuple[SeedQuery, ...]:
    """Generate a balanced, leakage-free bilingual dataset of SFT seed queries."""

    if count < 10:
        raise ValueError("count must be at least 10")
    rng = random.Random(seed)
    pools: dict[SeedSlice, list[tuple[Literal["es", "en"], str, str]]] = {
        "cultural_reference": _build_cultural_pool(),
        "aesthetic_style": _build_aesthetic_pool(),
        "attribute_material": _build_attribute_material_pool(),
        "budget_and_exclusions": _build_budget_exclusion_pool(),
        "abstention_clarify": _build_abstention_pool(),
    }
    weights: dict[SeedSlice, float] = {
        "cultural_reference": 0.22,
        "aesthetic_style": 0.24,
        "attribute_material": 0.22,
        "budget_and_exclusions": 0.22,
        "abstention_clarify": 0.10,
    }
    modes: tuple[TaxonomyMode, ...] = ("hm_menswear", "general_ecommerce", "open")

    raw_seeds: list[SeedQuery] = []
    idx = 0
    for slice_name, items in pools.items():
        shuffled = list(items)
        rng.shuffle(shuffled)
        target = max(2, round(count * weights[slice_name] * 1.4))
        for lang, text, family_id in shuffled[:target]:
            mode = modes[idx % len(modes)]
            raw_seeds.append(
                SeedQuery(
                    seed_id=f"seed-{idx:04d}",
                    family_id=family_id,
                    slice=slice_name,
                    language=lang,
                    taxonomy_mode=mode,
                    allowed_categories=categories_for_mode(mode),
                    query=text,
                    expect_clarify=(slice_name == "abstention_clarify"),
                )
            )
            idx += 1

    deduped = filter_leakage(raw_seeds, forbidden_queries)
    if len(deduped) < count:
        raise ValueError(
            f"seed pool ({len(deduped)}) smaller than requested count ({count})"
        )
    ordered = list(deduped)
    rng.shuffle(ordered)
    selected = ordered[:count]
    return tuple(
        SeedQuery(
            seed_id=f"seed-{i:04d}",
            family_id=item.family_id,
            slice=item.slice,
            language=item.language,
            taxonomy_mode=item.taxonomy_mode,
            allowed_categories=item.allowed_categories,
            query=item.query,
            expect_clarify=item.expect_clarify,
        )
        for i, item in enumerate(selected)
    )


def simulate_teacher_response(
    query: str,
    allowed_categories: Sequence[str] | None,
    *,
    expect_clarify: bool = False,
) -> str:
    """Produce a deterministic, schema-valid simulated teacher JSON for --fake plumbing checks."""

    if expect_clarify:
        payload = {
            "kind": "clarify",
            "plan": None,
            "question": "¿Puedes compartir una referencia visual o describir las prendas clave de ese estilo?",
        }
        return json.dumps(payload, ensure_ascii=False)

    parsed = extract_constraints(query)
    allowed_set = set(allowed_categories) if allowed_categories else None

    def _pick_category(preferred: Sequence[str], fallback: str) -> str:
        if allowed_set is None:
            return next(c for c in preferred if c not in parsed.excluded_types)
        for cand in preferred:
            if cand in allowed_set and cand not in parsed.excluded_types:
                return cand
        for cand in sorted(allowed_set):
            if cand not in parsed.excluded_types:
                return cand
        return fallback

    budget_obj = (
        {
            "min_amount": parsed.price.min_eur,
            "max_amount": parsed.price.max_eur,
            "currency": parsed.price.currency,
        }
        if parsed.price is not None
        else None
    )
    excluded_cats = (
        [c for c in parsed.excluded_types if allowed_set is None or c in allowed_set]
        if parsed.excluded_types
        else []
    )
    excluded_attrs = list(parsed.excluded_terms)
    if parsed.no_prominent_logos and "logo" not in excluded_attrs:
        excluded_attrs.append("logo")

    req_materials = list(parsed.required_materials)
    mat_phrase = f"{req_materials[0]} " if req_materials else "cotton "

    primary_cat = _pick_category(
        parsed.required_types or ("Jacket", "Shirt", "Sweater"),
        "Jacket",
    )
    secondary_cat = _pick_category(("Trousers", "Chinos", "Shirt"), "Trousers")

    desc1 = (
        f"Clean tailored {mat_phrase}{primary_cat.lower()} in a versatile neutral tone"
    )
    if len(desc1) < 12:
        desc1 = f"Classic everyday {primary_cat.lower()} with clean construction"
    desc2 = "Straight-leg cotton chinos in dark navy with a clean relaxed silhouette"
    if "jeans" in excluded_attrs or "denim" in excluded_attrs:
        desc2 = "Straight-leg woven cotton chinos in beige with clean front pockets"

    searches = [
        {
            "role": "item",
            "distinctive": True,
            "categories": [primary_cat],
            "description": desc1[:180],
            "materials": req_materials or ["cotton"],
            "color_families": list(parsed.required_colors[:2]),
        },
        {
            "role": "item",
            "distinctive": False,
            "categories": [secondary_cat],
            "description": desc2[:180],
            "materials": ["cotton"],
            "color_families": [],
        },
    ]

    payload = {
        "kind": "plan",
        "plan": {
            "interpretation": "Synthetic teacher expansion preserving requested style cues and all explicit constraints.",
            "hard_constraints": {
                "budget": budget_obj,
                "required_categories": [
                    c
                    for c in parsed.required_types
                    if allowed_set is None or c in allowed_set
                ][:4],
                "excluded_categories": excluded_cats,
                "color_families": list(parsed.required_colors[:4]),
                "required_materials": req_materials,
                "excluded_attributes": excluded_attrs,
            },
            "searches": searches,
        },
        "question": None,
    }
    return json.dumps(payload, ensure_ascii=False)
