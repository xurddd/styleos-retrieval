"""Offline unit tests for domain-agnostic multimodal fashion evidence distiller."""

from __future__ import annotations

import pytest

from styleos.expander.contract import LookupRequest
from styleos.expander.evidence_distiller import (
    DISTILLED_BRIEF_MARKER,
    SearchImageItem,
    SearchResultItem,
    build_menswear_search_query,
    distill_fashion_evidence,
    is_relevant_fashion_evidence,
)


def _req(
    cache_key: str,
    lookup_query: str,
    entity_type: str = "person",
) -> LookupRequest:
    return LookupRequest(
        cache_key=cache_key,
        lookup_query=lookup_query,
        entity_type=entity_type,  # type: ignore[arg-type]
    )


def test_build_menswear_search_query_branches_by_language_and_entity_type() -> None:
    en_person = build_menswear_search_query(
        _req("alex_turner", "Alex Turner signature style outfit", "person")
    )
    assert "how to dress like" in en_person
    assert "men signature everyday outfits" in en_person

    es_person = build_menswear_search_query(
        _req("c_tangana", "estilo C. Tangana hombre", "person")
    )
    assert "como vestir como" in es_person
    assert "hombre estilo diario" in es_person

    es_trend = build_menswear_search_query(
        _req("cayetano_madrid", "estilo cayetano madrid", "microtrend")
    )
    assert "como vestir estilo" in es_trend
    assert "prendas clave colores calzado" in es_trend

    en_trend = build_menswear_search_query(
        _req("mod_revival", "mod revival fashion", "microtrend")
    )
    assert "menswear style guide" in en_trend


def test_filters_foreign_womenswear_and_demotes_promo_and_red_carpet() -> None:
    req = _req("c_tangana", "C. Tangana estilo hombre", "person")
    results = [
        SearchResultItem(
            title="C. Tangana – ikona stylu",
            url="https://www.lancerto.com/pl/blog/c-tangana",
            content="Kiedy myslimy o C. Tangana, garnitur i spodnie koszula.",
            score=0.95,
        ),
        SearchResultItem(
            title="C. Tangana coleccion mujer",
            url="https://woman.elperiodico.com/moda/c-tangana-mujer",
            content="Falda de cuadros, vestido negro y blusa satinada para mujer.",
            score=0.95,
        ),
        SearchResultItem(
            title="C. Tangana x Bershka coleccion capsula a la venta",
            url="https://www.revistagq.com/moda/c-tangana-bershka",
            content="C. Tangana x Bershka coleccion capsula cuesta 59,99€: camiseta verde y pantalones cargo.",
            score=0.90,
        ),
        SearchResultItem(
            title="C. Tangana estilo diario hombre",
            url="https://www.revistagq.com/moda/estilo-c-tangana-el-madrileno",
            content="C. Tangana suele llevar polo de manga larga crema, pantalones de pinzas beige y mocasines marrones.",
            score=0.70,
        ),
        SearchResultItem(
            title="Como vestir como C. Tangana",
            url="https://elpais.com/moda/como-vestir-c-tangana",
            content="Su look diario apuesta por polo de manga larga crema y pantalones chinos beige con gafas de carey.",
            score=0.65,
        ),
    ]
    distilled = distill_fashion_evidence(req, results)
    assert distilled is not None
    assert distilled.dropped_reasons["foreign_locale"] == 1
    assert distilled.dropped_reasons["womenswear_source"] == 1
    assert distilled.dropped_reasons["demoted_event_or_promo"] == 1
    assert distilled.slots["top"] == "cream long-sleeve polo shirt"
    assert "beige" in distilled.slots["bottom"]
    assert distilled.packet.startswith(DISTILLED_BRIEF_MARKER)


def test_red_carpet_event_demoted_behind_everyday_guide() -> None:
    req = _req("lenny_kravitz", "Lenny Kravitz style", "person")
    results = [
        SearchResultItem(
            title="Lenny Kravitz at the Met Gala red carpet",
            url="https://wwd.com/lenny-kravitz-met-gala-2025",
            content="At the Met Gala red carpet Lenny Kravitz wore a yellow snakeskin suit jacket and purple trousers.",
            score=0.9,
        ),
        SearchResultItem(
            title="How to Dress Like Lenny Kravitz",
            url="https://www.highsnobiety.com/p/lenny-kravitz-90s-style/",
            content="Lenny Kravitz wears a black leather biker jacket, black mesh shirt, black flared jeans, and black chelsea boots.",
            score=0.6,
        ),
        SearchResultItem(
            title="Lenny Kravitz Style Guide",
            url="https://www.esquire.com/style/lenny-kravitz-style/",
            content="Key pieces include a black leather biker jacket, slim dark brown jeans, and black sunglasses.",
            score=0.6,
        ),
    ]
    distilled = distill_fashion_evidence(req, results)
    assert distilled is not None
    assert distilled.slots["outerwear"] == "black leather biker jacket"
    assert "yellow" not in distilled.packet
    assert "purple" not in distilled.packet


def test_image_verification_blocks_misattributed_and_womenswear_photos() -> None:
    ct_req = _req("c_tangana", "C. Tangana", "person")
    ct_results = [
        SearchResultItem(
            title="Estilo C. Tangana",
            url="https://www.revistagq.com/moda/c-tangana-guia",
            content="C. Tangana lleva camisa crema y pantalones beige con mocasines marrones.",
        )
    ]
    ct_images = [
        SearchImageItem(
            url="https://hips.hearstapps.com/hmg-prod/images/harry-styles-1665993997.jpg",
            description="C. Tangana wears a navy blue double-breasted suit and white shoes.",
        ),
        SearchImageItem(
            url="https://hips.hearstapps.com/hmg-prod/images/c-tangana-2-1665993997.jpg",
            description="C. Tangana wears a cream plaid overcoat and black trousers.",
        ),
        SearchImageItem(
            url="http://example.com/c-tangana.jpg",
            description="Insecure HTTP photo.",
        ),
        SearchImageItem(
            url="https://example.com/c-tangana-logo.svg",
            description="Logo svg.",
        ),
    ]
    ct_distilled = distill_fashion_evidence(ct_req, ct_results, ct_images)
    assert ct_distilled is not None
    assert ct_distilled.verified_image_urls == (
        "https://hips.hearstapps.com/hmg-prod/images/c-tangana-2-1665993997.jpg",
    )
    assert ct_distilled.dropped_reasons["image_identity_mismatch"] == 1
    assert ct_distilled.dropped_reasons["non_https_image"] == 1
    assert ct_distilled.dropped_reasons["non_photo_image"] == 1
    # Navy double-breasted suit from rejected Harry Styles image must not leak into evidence.
    assert "navy" not in ct_distilled.packet
    assert "double-breasted" not in ct_distilled.packet

    mq_req = _req("steve_mcqueen_60s", "Steve McQueen 60s", "person")
    mq_images = [
        SearchImageItem(
            url="https://cdn.shopify.com/s/files/1/0606/0802/0665/files/Steve-Mcqueen-Harrington-Jacket.jpg?v=1766337651",
            description="Steve McQueen wears a navy ribbed sweater and black bomber jacket with beige trousers.",
        ),
        SearchImageItem(
            url="https://www.hola.com/horizon/portrait/steve-mcqueen-women.jpg",
            description="Two women wearing punky jackets and skirts.",
        ),
    ]
    mq_distilled = distill_fashion_evidence(mq_req, [], mq_images)
    assert mq_distilled is not None
    assert mq_distilled.verified_image_urls == (
        "https://cdn.shopify.com/s/files/1/0606/0802/0665/files/Steve-Mcqueen-Harrington-Jacket.jpg?v=1766337651",
    )
    assert "womenswear_image_domain" in mq_distilled.dropped_reasons


def test_negated_clauses_and_local_modifier_window_prevent_contamination() -> None:
    req = _req("steve_mcqueen_60s", "Steve McQueen 60s style", "person")
    results = [
        SearchResultItem(
            title="Steve McQueen's 1960s Style Guide",
            url="https://www.thegentlemansjournal.com/steve-mcqueen",
            content=(
                "Steve McQueen rejected psychedelic shirts and wild prints in favor of neutral tones. "
                "He ditches selvedge denim for casual days. "
                "His wardrobe included leather jackets, particularly the Harrington jacket. "
                "He paired a tan Harrington jacket with a navy turtleneck sweater, khaki chino trousers, and brown suede desert boots."
            ),
        ),
        SearchResultItem(
            title="Steve McQueen Everyday Outfits",
            url="https://iconicalternatives.com/steve-mcqueen-bullitt",
            content=(
                "Steve McQueen frequently wore a beige Harrington jacket over a navy roll-neck sweater, "
                "stone chinos, brown suede desert boots, and tortoiseshell sunglasses."
            ),
        ),
    ]
    distilled = distill_fashion_evidence(req, results)
    assert distilled is not None
    assert distilled.slots["outerwear"] == "tan harrington jacket" or distilled.slots["outerwear"] == "beige harrington jacket"
    assert "leather" not in distilled.slots["outerwear"]
    assert "navy" in distilled.slots["top"] and "turtleneck" in distilled.slots["top"]
    assert "desert boots" in distilled.slots["footwear"]
    assert "brown" in distilled.slots["footwear"]
    assert "suede" in distilled.slots["footwear"]
    assert "neutral" not in distilled.packet.casefold()
    assert "muted" not in distilled.packet.casefold()
    assert "psychedelic" not in distilled.packet.casefold()


def test_morphological_stem_tolerance_and_strict_fictional_rejection() -> None:
    trend_req = _req("punki_vasco", "punki vasco", "microtrend")
    assert is_relevant_fashion_evidence(
        trend_req, "Estilo punk vasco con cazadora de cuero negra y botas militares."
    )
    trend_results = [
        SearchResultItem(
            title="Moda punk vasco",
            url="https://elpais.com/moda/punk-vasco-80s",
            content="El estilo punk vasco combina chaqueta de cuero negra, camiseta negra, pantalones de cuadros rojos y botas militares negras.",
        )
    ]
    distilled = distill_fashion_evidence(trend_req, trend_results)
    assert distilled is not None
    assert distilled.slots["outerwear"] == "black leather jacket"
    assert "tartan" in distilled.slots["bottom"]
    assert "red" in distilled.slots["bottom"]

    fictional_req = _req("zorblax_quixotic", "Zorblax Quixotic style", "person")
    fake_results = [
        SearchResultItem(
            title="Black leather jacket menswear guide",
            url="https://www.esquire.com/style/leather-jackets",
            content="A classic black leather jacket with white tee and blue jeans.",
        )
    ]
    assert distill_fashion_evidence(fictional_req, fake_results) is None


@pytest.mark.parametrize("vague_word", ["neutral tone", "muted shade", "earth tones"])
def test_concrete_color_invariant_strips_vague_fillers(vague_word: str) -> None:
    req = _req("casual_icon", "Casual Icon style", "person")
    results = [
        SearchResultItem(
            title="Casual Icon Menswear",
            url="https://www.esquire.com/casual-icon",
            content=f"Casual Icon wears a {vague_word} harrington jacket with {vague_word} chinos and black desert boots.",
        )
    ]
    distilled = distill_fashion_evidence(req, results)
    assert distilled is not None
    assert "neutral" not in distilled.packet.casefold()
    assert "muted" not in distilled.packet.casefold()
    assert "earth" not in distilled.packet.casefold()
    assert "black" in distilled.packet.casefold()


def test_hybrid_mode_combines_answer_synthesis_and_chunks_without_vague_filler() -> None:
    req = _req("c_tangana", "C. Tangana estilo hombre", "person")
    results = [
        SearchResultItem(
            title="Estilo mujer C. Tangana",
            url="https://woman.elperiodico.com/moda/c-tangana",
            content="Falda negra y vestido de fiesta para mujer.",
        ),
        SearchResultItem(
            title="Estilo C. Tangana hombre",
            url="https://www.revistagq.com/moda/c-tangana-hombre",
            content="C. Tangana suele combinar pantalones de pinza beige y zapatos castellanos marrones.",
        ),
    ]
    synthesized = (
        "El estilo de C. Tangana mezcla sastreria relajada con camisas de seda, "
        "pantalon de pinza beige y zapatos castellanos, in neutral tones and muted colors."
    )
    hybrid = distill_fashion_evidence(
        req,
        results,
        synthesized_answer=synthesized,
        mode="hybrid",
    )
    assert hybrid is not None
    assert hybrid.dropped_reasons["womenswear_source"] == 1
    assert hybrid.slots["bottom"] == "beige pleated trousers"
    assert hybrid.slots["footwear"] == "brown penny loafers"
    assert "Key details:" in hybrid.packet
    assert "neutral tones" not in hybrid.packet.casefold()
    assert "muted colors" not in hybrid.packet.casefold()
    assert "falda" not in hybrid.packet.casefold()


def test_single_color_palette_line_omitted_to_prevent_monochrome_slm_bleed() -> None:
    req = _req("rock_icon", "Rock Icon style", "person")
    results = [
        SearchResultItem(
            title="Rock Icon Guide 1",
            url="https://www.esquire.com/rock-icon-1",
            content="Rock Icon wears a leather jacket, polo shirt, jeans, chelsea boots, and white sunglasses.",
        ),
        SearchResultItem(
            title="Rock Icon Guide 2",
            url="https://www.gq.com/rock-icon-2",
            content="Key staples: leather jacket, jeans, chelsea boots, and white sunglasses.",
        ),
    ]
    distilled = distill_fashion_evidence(req, results)
    assert distilled is not None
    assert "Concrete color palette:" not in distilled.packet
    assert distilled.slots["accessory"] == "white sunglasses"


def test_single_article_color_echoed_in_synthesized_answer_is_not_double_counted() -> None:
    req = _req("liam_gallagher", "Liam Gallagher style", "person")
    results = [
        SearchResultItem(
            title="Parka Guide 1",
            url="https://www.esquire.com/liam-1",
            content="Liam Gallagher wore a pink parka once, paired with jeans and desert boots.",
        ),
        SearchResultItem(
            title="Parka Guide 2",
            url="https://www.gq.com/liam-2",
            content="Liam Gallagher is famous for his parka, tapered jeans, and suede desert boots.",
        ),
        SearchResultItem(
            title="Parka Guide 3",
            url="https://www.highsnobiety.com/liam-3",
            content="Liam Gallagher's uniform centers on a parka, jeans, and sneakers.",
        ),
    ]
    synthesized = (
        "Liam Gallagher often wears a parka (notably a pink parka), jeans, and suede desert boots."
    )
    distilled = distill_fashion_evidence(
        req,
        results,
        synthesized_answer=synthesized,
        mode="hybrid",
    )
    assert distilled is not None
    assert distilled.slots["outerwear"] == "parka"
    assert "pink parka" not in distilled.packet.casefold()


def test_extract_readable_page_text_strips_boilerplate_and_rejects_challenges() -> None:
    from styleos.expander.evidence_distiller import extract_readable_page_text

    good_html = (
        b"<html><head><script>var bad='x';</script><style>.a{color:red}</style></head>"
        b"<body><nav>Home Menu Login Signup Privacy Terms Cookies</nav>"
        b"<article><h1>Style Guide for Classic Menswear Staples</h1>"
        b"<p>A tan Harrington jacket pairs naturally with a navy turtleneck sweater and khaki chinos.</p>"
        b"<p>Finish the look with brown suede desert boots and tortoiseshell sunglasses for everyday wear.</p>"
        b"</article><footer>Copyright 2026 All Rights Reserved Follow Us</footer></body></html>"
    )
    text = extract_readable_page_text(good_html)
    assert "Harrington jacket" in text
    assert "desert boots" in text
    assert "var bad" not in text
    assert "Copyright" not in text

    challenge_html = (
        b"<html><body><p>Just a moment... Please enable JavaScript and verify you are human to continue accessing this website.</p></body></html>"
    )
    assert extract_readable_page_text(challenge_html) == ""
