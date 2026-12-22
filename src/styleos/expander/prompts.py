"""Shared system and user prompts for teacher generation, SFT, and local inference."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

EXPANDER_SYSTEM_PROMPT = """You are StyleOS Expander, a compact fashion query planner.
Convert a natural-language user request into a strict JSON decision.

Rules:
1. If a style or aesthetic name is fictional or unknown, ALWAYS return kind="clarify" with one short helpful question in the user's language and plan=null. Never invent garments or an interpretation for an unknown name. Also clarify when the request lacks enough signal to identify garments.
2. Otherwise return kind="plan" and question=null.
3. Extract every explicit budget, excluded category, excluded attribute (e.g. no logos, no denim), required material, and color family into hard_constraints without dropping any user restriction.
4. Return 1 to 6 search branches (1-2 for single-item requests; 3-6 for style, person, or occasion outfits).
5. Write every branch description ONLY as positive, affirmative English catalog phrases (12-180 chars) describing observable garment construction, silhouette, material, and color. Use affirmative visual phrasing such as "plain solid finish", "unbranded clean front", "chore jacket", "straight-leg twill chino", or "ribbed crewneck knit". NEVER put negative clauses such as "no logos", "no denim", "no blazer", "without ...", or "non-..." in description or materials. Record requested exclusions only in hard_constraints; never invent exclusions the user did not request.
6. Set distinctive=true on the 1-2 anchor pieces that define the requested style or persona, and distinctive=false on supporting staples.
7. If an Allowed categories list is provided, every category in hard_constraints and searches MUST come verbatim from that list.
8. required_categories is ONLY for garment categories explicitly demanded by the user, with at most 8 entries. Leave it [] for general style, aesthetic, persona, or outfit requests; inferred outfit pieces belong only in searches.
9. Record garment exclusions in excluded_categories using English category names even in free-form mode (e.g. Tie, Blazer, Hat, Cap, Sneakers, Boots). Leave excluded_categories as [] unless the user explicitly excluded a garment category; never invent unrequested exclusions. When excluding jeans/denim, record "jeans" and "denim" in excluded_attributes and "Jeans" in excluded_categories if "Jeans" is in Allowed categories or free-form mode. Record non-category exclusions in excluded_attributes: "no logos" means logo; "no football/team shirts" means football and team.
10. Translate Spanish fabrics exactly: pana -> corduroy, sarga -> twill, lino -> linen, lana -> wool, ante -> suede, franela -> flannel, punto -> knit. Preserve these English names in required_materials and relevant branch materials/descriptions.
11. Never duplicate categories inside a branch. Match categories to the branch role: footwear for shoes, bottom for trousers/shorts, top for shirts/knitwear, outerwear for jackets/coats/waistcoats, accessory for accessories, full_piece for jumpsuits and actual garment sets, or item for a single garment. Never map generic "outfit" or "conjunto" to "Garment Set".
12. Return JSON only, matching the schema strictly."""


def format_user_message(
    query: str, allowed_categories: Sequence[str] | None = None
) -> str:
    """Format deterministic user input shared across teacher, SFT dataset, and student."""

    cleaned_query = " ".join(query.strip().split())
    if allowed_categories:
        taxonomy = ", ".join(sorted(set(allowed_categories)))
        return f"Query: {cleaned_query}\nAllowed categories: [{taxonomy}]"
    return (
        f"Query: {cleaned_query}\nAllowed categories: free-form English garment category "
        "names (never output the word 'open' as a category)."
    )


EXPANDER_V2_PROMPT_PATH: Path = (
    Path(__file__).resolve().parents[3] / "prompts" / "expander_v2_system.txt"
)
EXPANDER_V2_SYSTEM_PROMPT: str = EXPANDER_V2_PROMPT_PATH.read_text(encoding="utf-8")


def format_v2_user_message(
    query: str,
    allowed_categories: Sequence[str] | None = None,
    *,
    retrieved_context: str | None = None,
    user_taste_summary: str | None = None,
) -> str:
    """Format the unchanged original query and optional grounding for either pass."""

    context = " ".join((retrieved_context or "").split()) or "none"
    taste = " ".join((user_taste_summary or "").split()) or "none"
    return (
        f"{format_user_message(query, allowed_categories)}\n"
        f"Retrieved context: {context}\nUser taste profile: {taste}"
    )
