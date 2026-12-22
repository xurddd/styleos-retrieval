"""Catalog-agnostic JSON contract and deterministic constraint validator for StyleOS expander."""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from styleos.bonsai_expansion import strip_empty_thinking_wrapper
from styleos.retrieval.constraints import QueryConstraints, extract_constraints

GroundingState = Literal["none", "evidence", "no_results"]

GarmentRole = Literal[
    "outerwear",
    "top",
    "bottom",
    "footwear",
    "accessory",
    "full_piece",
    "item",
]


class BudgetConstraint(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    min_amount: float | None = Field(default=None, ge=0.0)
    max_amount: float | None = Field(default=None, gt=0.0)
    currency: str = Field(default="EUR", min_length=3, max_length=3)

    @model_validator(mode="after")
    def validate_bounds(self) -> BudgetConstraint:
        if self.min_amount is None and self.max_amount is None:
            raise ValueError("budget requires at least one bound")
        if (
            self.min_amount is not None
            and self.max_amount is not None
            and self.min_amount > self.max_amount
        ):
            raise ValueError("min_amount cannot exceed max_amount")
        return self


class HardConstraints(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    budget: BudgetConstraint | None = None
    required_categories: list[str] = Field(default_factory=list, max_length=8)
    excluded_categories: list[str] = Field(default_factory=list, max_length=16)
    color_families: list[str] = Field(default_factory=list, max_length=12)
    required_materials: list[str] = Field(default_factory=list, max_length=8)
    excluded_attributes: list[str] = Field(default_factory=list, max_length=12)


class SearchBranch(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    role: GarmentRole
    distinctive: bool
    categories: list[str] = Field(min_length=1, max_length=3)
    description: str = Field(min_length=12, max_length=180)
    materials: list[str] = Field(default_factory=list, max_length=6)
    color_families: list[str] = Field(default_factory=list, max_length=6)


class ExpansionPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    interpretation: str = Field(min_length=20, max_length=600)
    hard_constraints: HardConstraints
    searches: list[SearchBranch] = Field(min_length=1, max_length=6)


class LookupRequest(BaseModel):
    """One external entity to ground before producing a clothing plan."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    cache_key: str = Field(
        min_length=2, max_length=80, pattern=r"^[a-z0-9]+(?:_[a-z0-9]+)*$"
    )
    lookup_query: str = Field(min_length=5, max_length=180)
    entity_type: Literal[
        "person", "character", "media", "band", "brand", "microtrend", "event"
    ]

    @field_validator("lookup_query")
    @classmethod
    def validate_lookup_query(cls, value: str) -> str:
        if len(value.strip()) < 5:
            raise ValueError("lookup_query must contain at least 5 stripped characters")
        return value


class ExpanderDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    kind: Literal["plan", "lookup", "clarify"]
    plan: ExpansionPlan | None = None
    lookup: LookupRequest | None = None
    question: str | None = None

    @model_validator(mode="after")
    def validate_envelope(self) -> ExpanderDecision:
        if self.kind == "plan":
            if (
                self.plan is None
                or self.lookup is not None
                or self.question is not None
            ):
                raise ValueError(
                    "kind='plan' requires plan and forbids lookup and question"
                )
        elif self.kind == "lookup":
            if (
                self.lookup is None
                or self.plan is not None
                or self.question is not None
            ):
                raise ValueError(
                    "kind='lookup' requires lookup and forbids plan and question"
                )
        elif self.plan is not None or self.lookup is not None or self.question is None:
            raise ValueError(
                "kind='clarify' requires question and forbids plan and lookup"
            )
        elif not 5 <= len(self.question.strip()) <= 350:
            raise ValueError("clarify question must be between 5 and 350 characters")
        return self


@dataclass(frozen=True, slots=True)
class ValidationReport:
    """Outcome of schema, taxonomy, and query-constraint preservation checks."""

    valid: bool
    decision: ExpanderDecision | None
    errors: tuple[str, ...]
    constraint_checks: int
    constraints_preserved: int

    @property
    def preservation_rate(self) -> float:
        if self.decision is None:
            return 0.0
        if self.constraint_checks == 0:
            return 1.0
        return self.constraints_preserved / self.constraint_checks


def _obj_schema(properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def build_json_schema(
    allowed_categories: Sequence[str] | None = None,
    *,
    contract_version: Literal["v1", "v2"] = "v1",
) -> dict[str, Any]:
    """Build strict JSON Schema compatible with llama-server, vLLM, and Responses API."""

    if contract_version not in {"v1", "v2"}:
        raise ValueError(f"Unsupported contract version: {contract_version}")

    category_item: dict[str, Any] = (
        {"type": "string", "enum": sorted(set(allowed_categories))}
        if allowed_categories
        else {"type": "string", "minLength": 2, "maxLength": 64}
    )
    str_list = {"type": "array", "items": {"type": "string", "minLength": 1}}
    budget_obj = _obj_schema(
        {
            "min_amount": {"anyOf": [{"type": "number"}, {"type": "null"}]},
            "max_amount": {"anyOf": [{"type": "number"}, {"type": "null"}]},
            "currency": {"type": "string", "minLength": 3, "maxLength": 3},
        }
    )
    hard_obj = _obj_schema(
        {
            "budget": {"anyOf": [budget_obj, {"type": "null"}]},
            "required_categories": {
                "type": "array",
                "items": category_item,
                "maxItems": 8,
            },
            "excluded_categories": {
                "type": "array",
                "items": category_item,
                "maxItems": 16,
            },
            "color_families": {**str_list, "maxItems": 12},
            "required_materials": {**str_list, "maxItems": 8},
            "excluded_attributes": {**str_list, "maxItems": 12},
        }
    )
    branch_obj = _obj_schema(
        {
            "role": {
                "type": "string",
                "enum": [
                    "outerwear",
                    "top",
                    "bottom",
                    "footwear",
                    "accessory",
                    "full_piece",
                    "item",
                ],
            },
            "distinctive": {"type": "boolean"},
            "categories": {
                "type": "array",
                "minItems": 1,
                "maxItems": 3,
                "items": category_item,
            },
            "description": {"type": "string", "minLength": 12, "maxLength": 180},
            "materials": {**str_list, "maxItems": 6},
            "color_families": {**str_list, "maxItems": 6},
        }
    )
    plan_obj = _obj_schema(
        {
            "interpretation": {"type": "string", "minLength": 20, "maxLength": 600},
            "hard_constraints": hard_obj,
            "searches": {
                "type": "array",
                "minItems": 1,
                "maxItems": 6,
                "items": branch_obj,
            },
        }
    )
    properties: dict[str, Any] = {
        "kind": {
            "type": "string",
            "enum": ["plan", "clarify"]
            if contract_version == "v1"
            else ["plan", "lookup", "clarify"],
        },
        "plan": {"anyOf": [plan_obj, {"type": "null"}]},
    }
    if contract_version == "v2":
        lookup_obj = _obj_schema(
            {
                "cache_key": {
                    "type": "string",
                    "minLength": 2,
                    "maxLength": 80,
                    "pattern": r"^[a-z0-9]+(?:_[a-z0-9]+)*$",
                },
                "lookup_query": {"type": "string", "minLength": 5, "maxLength": 180},
                "entity_type": {
                    "type": "string",
                    "enum": [
                        "person",
                        "character",
                        "media",
                        "band",
                        "brand",
                        "microtrend",
                        "event",
                    ],
                },
            }
        )
        properties["lookup"] = {"anyOf": [lookup_obj, {"type": "null"}]}
    properties["question"] = {
        "anyOf": [
            {"type": "string", "minLength": 5, "maxLength": 350},
            {"type": "null"},
        ]
    }
    return _obj_schema(properties)


def _category_roots(category: str) -> frozenset[str]:
    """Normalize English plurals and slash-delimited catalog category variants."""

    return frozenset(
        word.rstrip("s") for word in re.findall(r"\w+", category.casefold())
    )


def _free_form_category_matches(category: str, excluded: str) -> bool:
    category_roots = _category_roots(category)
    excluded_roots = _category_roots(excluded)
    headwear = {"hat", "cap", "beanie"}
    if category_roots & headwear and excluded_roots & headwear:
        return True
    if category_roots & {"sneaker", "trainer"} and excluded_roots & {
        "sneaker",
        "trainer",
    }:
        return True
    return bool(category_roots and excluded_roots) and (
        category_roots <= excluded_roots or excluded_roots <= category_roots
    )


_UNICODE_HYPHENS_RE = re.compile(r"[\u2010-\u2015\u2212\ufe58\ufe63\uff0d]")
_POSTFIX_FREE_RE = re.compile(r"\b[a-z0-9]+[- ]free\b(?!\s+of\b)", re.IGNORECASE)
_AESTHETIC_INSPIRATION_RE = re.compile(
    r"\binspired\s+by\s+[a-z0-9]+\b|\binspirad[oa]\s+en\s+[a-z0-9]+\b|\b[a-z0-9]+[- ]inspired\b(?!\s+(?:by|en)\b)",
    re.IGNORECASE,
)
_NEGATIVE_CLAUSE = re.compile(
    r"\b(?:"
    r"no\s+quiero\s+|no\s+busco\s+|no\s+llevar\s+|no\s+me\s+pongas\s+|no\s+|"
    r"tampoco(?:\s+de)?\s+|ni(?:\s+de)?\s+|quitar(?:me)?\s+|quitame\s+|"
    r"elimina(?:r)?\s+|descarta(?:r)?\s+|fuera\s+|en\s+vez\s+de\s+|en\s+lugar\s+de\s+|"
    r"without\s+|non[- ]\s*|sin\s+|libre\s+de\s+|free\s+of\s+|neither\s+|nor\s+|"
    r"don'?t\s+want\s+|do\s+not\s+want\s+|don'?t\s+like\s+|do\s+not\s+like\s+|don'?t\s+wear\s+|"
    r"not\s+(?:in\s+)?(?:a|an)\s+(?=(?:suit|blazer|jacket|tie|coat|vest|waistcoat)\b)|"
    r"not\s+wearing\s+|instead\s+of\s+|rather\s+than\s+|"
    r"drop(?:\s+the)?\s+|remove(?:\s+the)?\s+|ditch(?:\s+the)?\s+|hold\s+the\s+|other\s+than\s+|"
    r"skip\s+|avoid\s+|evita\s+|evitar\s+"
    r")[a-z]+",
    re.IGNORECASE,
)
_NEGATIVE_SCOPE = re.compile(
    r"\b(?:"
    r"no\s+quiero\s+|no\s+busco\s+|no\s+llevar\s+|no\s+me\s+pongas\s+|no\s+|"
    r"tampoco(?:\s+de)?\s+|ni(?:\s+de)?\s+|quitar(?:me)?\s+|quitame\s+|"
    r"elimina(?:r)?\s+|descarta(?:r)?\s+|fuera\s+|en\s+vez\s+de\s+|en\s+lugar\s+de\s+|"
    r"without\s+|non[- ]\s*|free\s+of\s+|libre\s+de\s+|neither\s+|nor\s+|"
    r"don'?t\s+want\s+|do\s+not\s+want\s+|don'?t\s+like\s+|do\s+not\s+like\s+|don'?t\s+wear\s+|"
    r"not\s+(?:in\s+)?(?:a|an)\s+(?=(?:suit|blazer|jacket|tie|coat|vest|waistcoat)\b)|"
    r"not\s+wearing\s+|instead\s+of\s+|rather\s+than\s+|"
    r"drop(?:\s+the)?\s+|remove(?:\s+the)?\s+|ditch(?:\s+the)?\s+|hold\s+the\s+|other\s+than\s+|"
    r"sin\s+|nada\s+de\s+|evitar\s+|evita\s+|skip\s+|avoid\s+|excluding\s+|exclude\s+"
    r")(?:(?!\b(?:but|although|however|except|pero|aunque|excepto|salvo)\b)[^.,;!?\n])+",
    re.IGNORECASE,
)
_HAT_CATEGORIES = frozenset(
    {
        "Hat",
        "Hat/beanie",
        "Beanie",
        "Cap",
        "Cap/peaked",
        "Hat/brim",
        "Bucket hat",
        "Felt hat",
        "Straw hat",
    }
)


def _text_contains(text: str, term: str) -> bool:
    """Match an explicitly named term, including simple English plurals."""

    return bool(re.search(rf"\b{re.escape(term.strip())}s?\b", text, re.IGNORECASE))


def _fold_polarity_text(text: str) -> str:
    normalized = _UNICODE_HYPHENS_RE.sub("-", text)
    decomposed = unicodedata.normalize("NFKD", normalized.casefold())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _positive_text_contains(text: str, term: str) -> bool:
    """Match a whole term only outside bilingual negative clauses and -free suffixes."""

    folded_text = _fold_polarity_text(text)
    cleaned = _POSTFIX_FREE_RE.sub(" ", _NEGATIVE_SCOPE.sub(" ", folded_text))
    return _text_contains(cleaned, _fold_polarity_text(term))


def _positive_material_contains(text: str, term: str) -> bool:
    """Match positive material composition while excluding aesthetic '-inspired' references."""

    folded = _fold_polarity_text(text)
    cleaned = _AESTHETIC_INSPIRATION_RE.sub(" ", folded)
    return _positive_text_contains(cleaned, term)


def _excluded_category_groups(categories: Sequence[str]) -> list[frozenset[str]]:
    """Keep distinct garment concepts, collapsing taxonomy aliases such as hats."""

    groups: set[frozenset[str]] = set()
    for category in categories:
        if category in _HAT_CATEGORIES:
            groups.add(_HAT_CATEGORIES)
        elif category in {"Boots", "Bootie"}:
            groups.add(frozenset({"Boots", "Bootie"}))
        else:
            groups.add(frozenset({category}))
    return sorted(groups, key=lambda group: sorted(group))


def _excluded_attribute_groups(parsed: QueryConstraints) -> list[frozenset[str]]:
    """Require explicit coverage of each excluded attribute concept."""

    terms = set(parsed.excluded_terms)
    groups: list[frozenset[str]] = []
    if parsed.no_prominent_logos:
        groups.append(frozenset({"logo"}))
        terms -= {"logo", "print"}
    while terms:
        term = min(terms)
        aliases = frozenset(_concept_aliases(term))
        groups.append(aliases)
        terms -= aliases
        terms.discard(term)
    return groups


_EXCLUDED_ATTR_ALIASES: dict[str, tuple[str, ...]] = {
    "logo": (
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
    ),
    "wool": ("wool", "woolen", "woollen", "merino", "cashmere", "lana", "cachemir"),
    "jeans": ("jeans", "denim", "vaquero", "vaqueros"),
    "football": ("football", "team", "jersey", "jerseys", "soccer"),
    "leather": ("leather", "leatherette", "faux leather", "cuero", "piel"),
    "silk": ("silk", "seda"),
    "cotton": ("cotton", "algodon"),
    "linen": ("linen", "lino"),
    "suede": ("suede", "ante"),
    "corduroy": ("corduroy", "pana"),
    "twill": ("twill", "sarga"),
    "flannel": ("flannel", "franela"),
    "knit": ("knit", "knitted", "punto"),
    "satin": ("satin", "saten", "raso"),
    "nylon": ("nylon", "nailon"),
    "poplin": ("poplin", "popelin"),
    "cupro": ("cupro",),
    "velvet": ("velvet", "velour", "terciopelo"),
    "canvas": ("canvas", "lona"),
    "fleece": ("fleece", "forro polar", "polar"),
    "mesh": ("mesh", "malla", "rejilla"),
    "polyester": ("polyester", "poliester"),
    "viscose": ("viscose", "viscosa", "rayon"),
    "lyocell": ("lyocell", "tencel"),
    "modal": ("modal",),
    "hemp": ("hemp", "canamo"),
    "lace": ("lace", "encaje"),
    "crochet": ("crochet", "ganchillo"),
    "mohair": ("mohair",),
    "alpaca": ("alpaca",),
    "brocade": ("brocade", "brocado"),
    "angora": ("angora",),
    "rubber": ("rubber", "caucho", "goma"),
    "batiste": ("batiste", "batista"),
}


def _concept_aliases(term: str) -> tuple[str, ...]:
    folded = _fold_polarity_text(term)
    for aliases in _EXCLUDED_ATTR_ALIASES.values():
        if any(_text_contains(folded, alias) for alias in aliases):
            return aliases
    return (folded.strip(),)


def _category_nouns(category: str) -> frozenset[str]:
    roots = _category_roots(category)
    for group in (
        {"hat", "cap", "beanie"},
        {"boot", "bootie"},
        {"sneaker", "trainer"},
        {"waistcoat", "vest", "gilet"},
    ):
        if roots & group:
            return frozenset(group)
    nouns = {
        "blazer",
        "tie",
        "hoodie",
        "trouser",
        "chino",
        "jean",
        "shirt",
        "coat",
        "jacket",
        "sweater",
        "cardigan",
        "loafer",
        "sandal",
    }
    return frozenset(roots & nouns) or roots


def _category_noun_present(text: str, noun: str) -> bool:
    # Cap sleeves describe a sleeve shape, rather than a headwear item.
    if noun == "cap":
        text = re.sub(r"\bcap[- ]sleeves?\b", " ", text, flags=re.IGNORECASE)
    return _positive_text_contains(text, noun)


_ROLE_GROUPS = (
    (
        {"Jacket", "Coat", "Blazer", "Tailored Waistcoat", "Outdoor Waistcoat"},
        {"outerwear", "item"},
    ),
    ({"Overshirt", "Cardigan"}, {"outerwear", "top", "item"}),
    (
        {"T-shirt", "Shirt", "Polo shirt", "Sweater", "Hoodie", "Top", "Vest top"},
        {"top", "item"},
    ),
    (
        {"Trousers", "Chinos", "Jeans", "Shorts", "Swimwear bottom", "Pyjama bottom"},
        {"bottom", "item"},
    ),
    ({"Unknown"}, {"item"}),
    ({"Dungarees"}, {"bottom", "full_piece", "item"}),
    (
        {"Garment Set", "Jumpsuit/Playsuit", "Pyjama set", "Costumes"},
        {"full_piece", "item"},
    ),
    (
        {
            "Sneakers",
            "Boots",
            "Bootie",
            "Loafers",
            "Sandals",
            "Flat shoe",
            "Flat shoes",
            "Flip flop",
            "Slippers",
            "Other shoe",
        },
        {"footwear", "item"},
    ),
    (
        set(_HAT_CATEGORIES)
        | {
            "Sunglasses",
            "Eyeglasses",
            "Belt",
            "Scarf",
            "Gloves",
            "Tie",
            "Watch",
            "Wallet",
            "Ring",
            "Bracelet",
            "Necklace",
            "Earring",
            "Bag",
            "Backpack",
            "Cross-body bag",
            "Weekend/Gym bag",
            "Braces",
            "Keychain",
            "Other accessories",
            "Socks",
            "Giftbox",
        },
        {"accessory", "item"},
    ),
)
_ROLE_BY_CATEGORY = {
    category.casefold(): frozenset(roles)
    for categories, roles in _ROLE_GROUPS
    for category in categories
}


def _role_category_compatible(role: str, category: str) -> bool:
    normalized = category.strip().casefold()
    roles = _ROLE_BY_CATEGORY.get(normalized)
    if roles is not None:
        return role in roles
    # Free-form garment nouns inherit a known category's role where possible.
    roots = _category_roots(category)
    for known, allowed in _ROLE_BY_CATEGORY.items():
        if roots == _category_roots(known):
            return role in allowed
    return bool(re.fullmatch(r"[a-z][a-z /-]{1,63}", normalized))


def _closed_category_satisfies_required(
    cat: str, requested: str, parsed_query: QueryConstraints
) -> bool:
    if cat == requested:
        return True
    if requested == "Trousers":
        if cat == "Chinos":
            return True
        if cat == "Jeans":
            excluded = {term.casefold() for term in parsed_query.excluded_terms}
            return not (excluded & {"jeans", "denim"})
    if requested == "Boots":
        return cat == "Bootie"
    if requested == "Cap":
        return cat == "Cap/peaked"
    if requested == "Beanie":
        return cat == "Hat/beanie"
    return False


_KNOWN_MATERIAL_TOKENS: frozenset[str] = frozenset(
    {
        "wool",
        "woolen",
        "woollen",
        "merino",
        "cashmere",
        "silk",
        "linen",
        "cotton",
        "denim",
        "jeans",
        "leather",
        "leatherette",
        "suede",
        "corduroy",
        "cord",
        "twill",
        "flannel",
        "knit",
        "knitted",
        "knitwear",
        "ribbed",
        "nylon",
        "polyester",
        "polyamide",
        "fleece",
        "canvas",
        "velvet",
        "velour",
        "satin",
        "lace",
        "crochet",
        "viscose",
        "rayon",
        "acrylic",
        "spandex",
        "elastane",
        "modal",
        "lyocell",
        "tencel",
        "hemp",
        "mohair",
        "alpaca",
        "angora",
        "tweed",
        "poplin",
        "chambray",
        "gabardine",
        "mesh",
        "neoprene",
        "rubber",
        "shearling",
        "fur",
        "jersey",
        "terry",
        "chiffon",
        "organza",
        "brocade",
        "seersucker",
        "bamboo",
        "ramie",
        "cupro",
    }
)
_SAFE_FABRIC_MODIFIERS: frozenset[str] = frozenset(
    {
        "soft",
        "fine",
        "heavy",
        "heavyweight",
        "light",
        "lightweight",
        "pure",
        "organic",
        "raw",
        "natural",
        "brushed",
        "washed",
        "combed",
        "recycled",
        "stretch",
        "woven",
        "gauge",
        "virgin",
        "dry",
        "selvedge",
        "faux",
    }
)
_COMPOUND_MATERIAL_SPLIT_RE = re.compile(
    r"(?:\s*[,/&+]\s*|\s+(?:and|or|with|y|o|con)\s+)",
    re.IGNORECASE,
)


def find_unrequested_required_materials(
    decision: ExpanderDecision, query: str
) -> tuple[str, ...]:
    """Return hard_constraints.required_materials not requested in the original query."""

    if decision.kind != "plan" or decision.plan is None:
        return ()
    requested = set(extract_constraints(query).required_materials)
    allowed_exact = {
        alias.strip().casefold()
        for mat in requested
        for alias in _concept_aliases(mat)
    }
    allowed_exact.update(mat.strip().casefold() for mat in requested)
    if "knit" in allowed_exact:
        allowed_exact.update({"knitted", "knitwear", "ribbed"})
    if "corduroy" in allowed_exact:
        allowed_exact.add("cord")

    unrequested: list[str] = []
    for mat in decision.plan.hard_constraints.required_materials:
        norm = re.sub(r"\s+", " ", mat.strip().casefold())
        if not norm:
            continue
        parts = [p.strip() for p in _COMPOUND_MATERIAL_SPLIT_RE.split(norm) if p.strip()]
        if not parts:
            unrequested.append(mat)
            continue
        all_parts_allowed = True
        for part in parts:
            if not re.fullmatch(r"[a-z]+(?:[\s-]+[a-z]+)*", part):
                all_parts_allowed = False
                break
            toks = re.findall(r"[a-z]+", part)
            if not toks:
                all_parts_allowed = False
                break
            if any(tok in _KNOWN_MATERIAL_TOKENS and tok not in allowed_exact for tok in toks):
                all_parts_allowed = False
                break
            if part in allowed_exact:
                continue
            if any(tok in allowed_exact for tok in toks) and all(
                tok in allowed_exact or tok in _SAFE_FABRIC_MODIFIERS for tok in toks
            ):
                continue
            all_parts_allowed = False
            break
        if not all_parts_allowed:
            unrequested.append(mat)
    return tuple(unrequested)


def sanitize_unrequested_required_materials(
    decision: ExpanderDecision, query: str
) -> tuple[ExpanderDecision, tuple[str, ...]]:
    """Strip unrequested hard_constraints.required_materials while keeping soft branch materials."""

    if decision.kind != "plan" or decision.plan is None:
        return decision, ()
    unrequested = find_unrequested_required_materials(decision, query)
    if not unrequested:
        return decision, ()
    unrequested_set = {mat.strip().casefold() for mat in unrequested}
    kept = [
        mat
        for mat in decision.plan.hard_constraints.required_materials
        if mat.strip().casefold() not in unrequested_set
    ]
    new_hc = decision.plan.hard_constraints.model_copy(
        update={"required_materials": kept}
    )
    new_plan = decision.plan.model_copy(update={"hard_constraints": new_hc})
    return decision.model_copy(update={"plan": new_plan}), unrequested


def _check_query_preservation(
    decision: ExpanderDecision,
    parsed_query: QueryConstraints,
    allowed_set: frozenset[str] | None,
) -> tuple[list[str], int, int]:
    errors: list[str] = []
    checks = 0
    preserved = 0
    if decision.kind in {"clarify", "lookup"} or decision.plan is None:
        return errors, checks, preserved

    plan = decision.plan
    hc = plan.hard_constraints

    # Check the model's own exclusions even when the query parser recognizes none.
    contradictory_categories = {
        category
        for branch in plan.searches
        for category in branch.categories
        if any(
            category == excluded
            if allowed_set is not None
            else _free_form_category_matches(category, excluded)
            for excluded in hc.excluded_categories
        )
    }
    branch_texts = [
        text
        for branch in plan.searches
        for text in (branch.description, *branch.materials)
    ]
    contradictory_categories.update(
        excluded
        for excluded in hc.excluded_categories
        if any(
            _category_noun_present(text, noun)
            for text in branch_texts
            for noun in _category_nouns(excluded)
        )
    )
    if contradictory_categories:
        errors.append(
            f"self_contradictory_excluded_category:{','.join(sorted(contradictory_categories))}"
        )

    excluded_terms = {
        term.strip().casefold() for term in hc.excluded_attributes if term.strip()
    }
    excluded_terms.update(
        alias for term in tuple(excluded_terms) for alias in _concept_aliases(term)
    )
    required_materials = set(parsed_query.required_materials) | set(
        hc.required_materials
    )
    all_excluded = (*hc.excluded_attributes, *parsed_query.excluded_terms)
    if any(
        set(_concept_aliases(material)) & set(_concept_aliases(excluded))
        for material in required_materials
        for excluded in all_excluded
    ):
        errors.append("conflicting_required_excluded_materials")
    contradictory_terms = {
        term
        for term in excluded_terms
        if any(
            _positive_text_contains(text, term)
            for branch in plan.searches
            for text in (branch.description, *branch.materials, *branch.categories)
        )
    }
    if contradictory_terms:
        errors.append(
            f"self_contradictory_excluded_attribute:{','.join(sorted(contradictory_terms))}"
        )

    for cat in (
        *hc.required_categories,
        *hc.excluded_categories,
        *(cat for branch in plan.searches for cat in branch.categories),
    ):
        if cat.strip().casefold() in {"open", "any", "all", "none", "n/a", "free-form"}:
            errors.append(f"invalid_placeholder_category:{cat}")

    list_values = (
        *hc.required_categories,
        *hc.excluded_categories,
        *hc.color_families,
        *hc.required_materials,
        *hc.excluded_attributes,
        *(
            value
            for branch in plan.searches
            for value in (*branch.categories, *branch.materials, *branch.color_families)
        ),
    )
    if any(not value.strip() for value in list_values):
        errors.append("empty_list_value")
    if any(
        _free_form_category_matches(required, excluded)
        for required in hc.required_categories
        for excluded in hc.excluded_categories
    ):
        errors.append("conflicting_required_excluded_categories")
    for branch in plan.searches:
        normalized_categories = [c.strip().casefold() for c in branch.categories]
        if len(set(normalized_categories)) != len(normalized_categories):
            errors.append("duplicate_branch_categories")
        if any(
            _NEGATIVE_CLAUSE.search(text)
            for text in (branch.description, *branch.materials)
        ):
            errors.append("negative_clause_in_description")
        for category in branch.categories:
            if not _role_category_compatible(branch.role, category):
                errors.append(f"incompatible_role_category:{branch.role}:{category}")

    descriptions = [branch.description.strip() for branch in plan.searches]
    if any(not text for text in descriptions):
        errors.append("empty_search_description")
    if len(set(descriptions)) != len(descriptions):
        errors.append("duplicate_search_descriptions")
    if len(plan.searches) >= 2 and not any(
        branch.distinctive for branch in plan.searches
    ):
        errors.append("missing_distinctive_branch")

    if allowed_set is not None:
        for cat in (*hc.required_categories, *hc.excluded_categories):
            if cat not in allowed_set:
                errors.append(f"invalid_taxonomy_category:{cat}")
        for branch in plan.searches:
            for cat in branch.categories:
                if cat not in allowed_set:
                    errors.append(f"invalid_branch_category:{cat}")

    if parsed_query.price is not None and parsed_query.price.max_eur is not None:
        checks += 1
        if (
            hc.budget is not None
            and hc.budget.max_amount is not None
            and abs(hc.budget.max_amount - parsed_query.price.max_eur) < 1e-6
        ):
            preserved += 1
        else:
            errors.append(f"budget_max_not_preserved:{parsed_query.price.max_eur}")

    if parsed_query.price is not None and parsed_query.price.min_eur is not None:
        checks += 1
        if (
            hc.budget is not None
            and hc.budget.min_amount is not None
            and abs(hc.budget.min_amount - parsed_query.price.min_eur) < 1e-6
        ):
            preserved += 1
        else:
            errors.append(f"budget_min_not_preserved:{parsed_query.price.min_eur}")

    if parsed_query.price is not None:
        checks += 1
        if (
            hc.budget is not None
            and hc.budget.currency.upper() == parsed_query.price.currency.upper()
        ):
            preserved += 1
        else:
            errors.append(
                f"budget_currency_not_preserved:{parsed_query.price.currency}"
            )

    if parsed_query.excluded_types:
        relevant_excluded = (
            set(parsed_query.excluded_types) & allowed_set
            if allowed_set is not None
            else set(parsed_query.excluded_types)
        )
        if relevant_excluded:
            checks += 1

            def matches(category: str, expected: str) -> bool:
                return (
                    _free_form_category_matches(category, expected)
                    if allowed_set is None
                    else category == expected
                )

            leaked = {
                cat
                for branch in plan.searches
                for cat in branch.categories
                if any(matches(cat, excluded) for excluded in relevant_excluded)
            }
            headwear_leaked = (
                allowed_set is None
                and any(
                    _category_roots(excluded) & {"hat", "cap", "beanie"}
                    for excluded in relevant_excluded
                )
                and any(
                    _text_contains(text, term)
                    for branch in plan.searches
                    for text in (branch.description, *branch.materials)
                    for term in ("hat", "cap", "beanie")
                )
            )
            missing_record = any(
                not any(
                    matches(recorded, expected)
                    for recorded in hc.excluded_categories
                    for expected in group
                    if allowed_set is None or expected in allowed_set
                )
                for group in _excluded_category_groups(sorted(relevant_excluded))
            )
            if leaked or missing_record or headwear_leaked:
                errors.append(
                    f"excluded_category_violation:leaked={sorted(leaked)},missing={missing_record},headwear_leaked={headwear_leaked}"
                )
            else:
                preserved += 1

    branch_texts = [
        text for b in plan.searches for text in (b.description, *b.materials)
    ]
    if parsed_query.excluded_terms or parsed_query.no_prominent_logos:
        checks += 1
        groups = _excluded_attribute_groups(parsed_query)
        missing = [
            sorted(group)
            for group in groups
            if not any(
                _text_contains(attr, term)
                for attr in hc.excluded_attributes
                for term in group
            )
            and not (
                frozenset({"jeans", "denim"}) <= group
                and (allowed_set is None or "Jeans" in allowed_set)
                and any(
                    category.strip().casefold() in {"jeans", "denim", "vaquero", "vaqueros"}
                    for category in hc.excluded_categories
                )
            )
        ]
        term_leaked = sorted(
            {
                term
                for group in groups
                for term in group
                if any(
                    _text_contains(text, term)
                    for text in (
                        *branch_texts,
                        *(cat for b in plan.searches for cat in b.categories),
                    )
                )
            }
        )
        if missing or term_leaked:
            errors.append(
                f"excluded_attribute_violation:leaked={term_leaked},missing={missing}"
            )
        else:
            preserved += 1

    if required_materials:
        checks += 1
        missing_materials = [
            material
            for material in sorted(required_materials)
            if not any(
                _positive_material_contains(text, alias)
                for text in branch_texts
                for alias in _concept_aliases(material)
            )
        ]
        if not missing_materials:
            preserved += 1
        else:
            errors.extend(
                f"required_material_missing_in_searches:{material}"
                for material in missing_materials
            )
            if set(missing_materials) & set(parsed_query.required_materials):
                # Preserve the v1 error identifier consumed by existing callers.
                errors.append(
                    f"required_material_missing:{','.join(parsed_query.required_materials)}"
                )

    if parsed_query.required_colors:
        checks += 1
        color_roots = {
            root
            for color in parsed_query.required_colors
            for root in color.casefold().split()
            if root not in {"dark", "light", "off", "yellowish", "greyish", "other"}
        }
        if "blue" in color_roots:
            color_roots.add("navy")
        if "grey" in color_roots:
            color_roots.add("gray")
        color_texts = [
            *hc.color_families,
            *(color for b in plan.searches for color in b.color_families),
            *descriptions,
        ]
        if any(
            _positive_text_contains(text, root)
            for text in color_texts
            for root in color_roots
        ):
            preserved += 1
        else:
            errors.append("required_color_missing")

    relevant_required = [
        cat
        for cat in parsed_query.required_types
        if allowed_set is None or cat in allowed_set
    ]
    if relevant_required:
        checks += 1
        if any(
            (
                _free_form_category_matches(cat, requested)
                if allowed_set is None
                else _closed_category_satisfies_required(cat, requested, parsed_query)
            )
            for b in plan.searches
            for cat in b.categories
            for requested in relevant_required
        ):
            preserved += 1
        else:
            errors.append("required_category_missing")

    return errors, checks, preserved


def validate_decision_against_query(
    raw_text: str,
    query: str,
    *,
    allowed_categories: Sequence[str] | None = None,
    has_retrieved_context: bool = False,
    grounding_state: GroundingState | None = None,
    contract_version: Literal["v1", "v2"] = "v1",
) -> ValidationReport:
    """Validate raw JSON model output against strict schema, taxonomy, and query constraints."""

    if contract_version not in {"v1", "v2"}:
        raise ValueError(f"Unsupported contract version: {contract_version}")
    state = (
        grounding_state
        if grounding_state is not None
        else ("evidence" if has_retrieved_context else "none")
    )
    cleaned = strip_empty_thinking_wrapper(raw_text).strip()
    try:
        decoded = json.loads(cleaned)
    except json.JSONDecodeError as error:
        return ValidationReport(
            valid=False,
            decision=None,
            errors=(f"json_decode_error:{error.msg}",),
            constraint_checks=0,
            constraints_preserved=0,
        )

    if contract_version == "v2" and (
        not isinstance(decoded, dict)
        or set(decoded) != {"kind", "plan", "lookup", "question"}
    ):
        keys = sorted(decoded) if isinstance(decoded, dict) else []
        return ValidationReport(False, None, (f"schema:v2_envelope_keys:{keys}",), 0, 0)

    try:
        decision = ExpanderDecision.model_validate(decoded)
    except ValidationError as error:
        details = tuple(
            f"schema:{'.'.join(str(p) for p in err['loc'])}:{err['msg']}"
            for err in error.errors()
        )
        return ValidationReport(
            valid=False,
            decision=None,
            errors=details,
            constraint_checks=0,
            constraints_preserved=0,
        )

    allowed_set = frozenset(allowed_categories) if allowed_categories else None
    parsed_query = extract_constraints(query)
    errors, checks, preserved = _check_query_preservation(
        decision, parsed_query, allowed_set
    )
    if state != "none" and decision.kind == "lookup":
        errors.append("lookup_forbidden_with_retrieved_context")
    if state == "no_results" and decision.kind != "clarify":
        errors.append("clarify_required_with_no_results")
    return ValidationReport(
        valid=len(errors) == 0,
        decision=decision,
        errors=tuple(errors),
        constraint_checks=checks,
        constraints_preserved=preserved,
    )
