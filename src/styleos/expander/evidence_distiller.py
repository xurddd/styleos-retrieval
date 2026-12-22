"""Domain-agnostic multimodal evidence distiller for menswear cultural lookups.

Filters search noise (social marketplaces, foreign locales, womenswear pages,
single-event red-carpet drops, misattributed images) and deterministically extracts
one coherent slot-structured menswear brief (outerwear, top, bottom, footwear,
accessory) with concrete colors and fabrics across bilingual EN/ES sources.
"""

from __future__ import annotations

import re
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from html.parser import HTMLParser

from styleos.expander.contract import LookupRequest

DISTILLED_BRIEF_MARKER = "Verified menswear style brief for "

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

_WOMENSWEAR_DOMAINS: frozenset[str] = frozenset(
    {
        "mujerhoy.com",
        "clara.es",
        "telva.com",
        "hola.com",
        "woman.elperiodico.com",
        "cosmopolitan.com",
        "glamour.com",
        "glamour.es",
        "marie-claire.es",
        "instyle.es",
        "elle.com",
        "gyaru.online",
    }
)

_WOMENSWEAR_PATH_OR_TITLE_RE = re.compile(
    r"(?:/(?:mujer|mujeres|woman|women|womens|chicas|femenin[oa]?|ladies|girls|kobieta)/"
    r"|\b(?:cayetanas|women'?s|womens|ladies|para\s+mujer|moda\s+femenina|"
    r"estilo\s+femenino|look\s+femenino|chicas\s+con\s+estilo|dos\s+chicas|"
    r"two\s+women|group\s+of\s+women|la\s+modelo)\b)",
    re.IGNORECASE,
)

_WOMENSWEAR_TERM_RE = re.compile(
    r"\b(?:faldas?|vestidos?|tacones|blusas?|sujetador|medias|bolso\s+de\s+mano|"
    r"skirts?|dresses|dress(?!\s+(?:shirt|shoes?|watch|code|boots?|trousers?|pants|socks?|belt|like))|"
    r"heels?|blouses?|handbags?|bra|tights|bikini|lingerie|maquillaje|eyeliner|delineador|"
    r"delineado|purses?|high\s+heels|stilettos?|maxi\s+dress|mini\s+skirt)\b",
    re.IGNORECASE,
)

_MENSWEAR_TERM_RE = re.compile(
    r"\b(?:menswear|men'?s|hombre|hombres|masculin[oa]|chico|chicos|gentleman|guy|guys|"
    r"suiting|chino|chinos|blazer|americana|oxford|derby|loafer|mocasin|mocasines|"
    r"desert\s+boot|harrington|parka|vaqueros|mens|traje|corbata|camisa)\b",
    re.IGNORECASE,
)

_FOREIGN_LOCALE_PATH_RE = re.compile(
    r"(?:^|/)(?:pl|de|fr|it|pt|ru|nl|sv|ja|ko|zh)(?:/|$|-)",
    re.IGNORECASE,
)

_FOREIGN_LOCALE_HOST_RE = re.compile(
    r"^(?:pl|de|fr|it|pt|ru|nl|sv|ja|ko|zh)\.",
    re.IGNORECASE,
)

_FOREIGN_STOPWORD_RE = re.compile(
    r"(?:[łżźśćńąęćöüßÄÖÜ]|[а-яА-ЯёЁ]{3,}|"
    r"\b(?:kiedy|myslimy|ktory|spodnie|koszula|garnitur|stylizacja|wlosy|obuwie|jest|"
    r"und|der|die|das|mit|für|auch|oder|nicht|kleidung|"
    r"avec|pour|dans|sont|mais|cette|homme\s+français|mode\s+homme|"
    r"che|sono|nella|dello|degli|abbigliamento|giacca)\b)",
    re.IGNORECASE,
)

_EDITORIAL_DOMAINS: frozenset[str] = frozenset(
    {
        "gq.com",
        "revistagq.com",
        "esquire.com",
        "esquire.es",
        "therake.com",
        "mrporter.com",
        "gentlemansgazette.com",
        "thegentlemansjournal.com",
        "hiconsumption.com",
        "fashionbeans.com",
        "highsnobiety.com",
        "permanentstyle.com",
        "iconicalternatives.com",
        "bamfstyle.com",
        "hespokestyle.com",
        "observer.com",
        "elpais.com",
        "eldebate.com",
        "lavanguardia.com",
        "neo2.com",
        "wwd.com",
        "manofmany.com",
        "valetmag.com",
        "putthison.com",
        "dappered.com",
        "dmarge.com",
        "apetogentleman.com",
        "vogue.com",
        "vogue.es",
    }
)

_SINGLE_EVENT_OR_PROMO_RE = re.compile(
    r"\b(?:met\s+gala|game\s+awards|oscars?|grammys?|golden\s+globes?|red\s+carpet|"
    r"alfombra\s+roja|cannes\s+film\s+festival|gala\s+met|at\s+the\s+awards|"
    r"coleccion\s+capsula|c[oó]lecci[oó]n\s+c[aá]psula|a\s+la\s+venta|capsule\s+collection|"
    r"colaboracion\s+con|x\s+bershka|x\s+zara|x\s+h&m|x\s+pull&bear|low\s+cost|"
    r"cuesta\s+\d+|precio\s+de|precios\s+de|\d+[.,]\d{2}\s*[€$£]|shop\s+now|buy\s+now|"
    r"discount\s+code|sale\s+price)\b",
    re.IGNORECASE,
)

_GENERIC_QUERY_WORDS_RE = re.compile(
    r"\b(?:evidence|outfits?|clothing|clothes|style|fashion|aesthetic|wear|wardrobe|"
    r"looks?|signature|iconic|estilo|ropa|moda|prendas?|vestir|estetica)\b",
    re.IGNORECASE,
)

_SPANISH_LOOKUP_RE = re.compile(
    r"[áéíóúñü]|\b(?:estilo|ropa|hombre|prendas?|vestir|moda|calle|urbano|"
    r"vasc[oa]|espa[ñn]ol[ae]?|madrile[ñn][oa]|madrid|barcelona|sevilla|del|de|la|el|"
    r"britanico|británica|como)\b",
    re.IGNORECASE,
)

_DECADE_ALIASES: dict[str, tuple[str, ...]] = {
    "60s": ("60s", "1960s", "sixties"),
    "1960s": ("1960s", "60s", "sixties"),
    "70s": ("70s", "1970s", "seventies"),
    "1970s": ("1970s", "70s", "seventies"),
    "80s": ("80s", "1980s", "eighties"),
    "1980s": ("1980s", "80s", "eighties"),
    "90s": ("90s", "1990s", "nineties"),
    "1990s": ("1990s", "90s", "nineties"),
}

_SOCIAL_UI_NOISE_RE = re.compile(
    r"(?:@[a-z0-9._-]+|\b(?:Facebook|Twitter|Flipboard|E-mail|Pinterest|Instagram|LinkedIn)\b"
    r"(?:\s+(?:Twitter|Flipboard|E-mail|Pinterest|Instagram|LinkedIn)){0,4})",
    re.IGNORECASE,
)

_IMAGE_EXT_OR_CDN_RE = re.compile(
    r"(?:\.(?:jpe?g|png|webp)(?:[?#]|$)|/cdn/shop/files/|/wp-content/uploads/|/hmg-prod/images/|/resource/blob/|/resizer/)",
    re.IGNORECASE,
)

_NON_PHOTO_IMAGE_RE = re.compile(
    r"(?:\.svg(?:[?#]|$)|\b(?:logo|icon|avatar|sprite|favicon|banner|placeholder|pixel|badge|button)\b)",
    re.IGNORECASE,
)

_FASHION_EVIDENCE_RE = re.compile(
    r"\b(?:jacket|jackets|coat|coats|blazer|blazers|shirt|shirts|tee|tees|t-shirt|"
    r"sweater|sweaters|cardigan|cardigans|hoodie|hoodies|trousers|pants|jeans|chinos|"
    r"shorts|boots|boot|shoes|shoe|loafers|loafer|sneakers|sneaker|hat|hats|cap|caps|"
    r"sunglasses|scarf|belt|bracelet|necklace|watch|parka|vest|gilet|"
    r"leather|suede|denim|linen|wool|silk|cotton|corduroy|tailor|tailored|"
    r"outfit|outfits|wardrobe|garment|garments|chaqueta|cazadora|abrigo|camisa|"
    r"camiseta|jersey|pantalon|pantalones|vaqueros|botas|botines|zapatos|mocasines|"
    r"zapatillas|gafas|bufanda|cinturon|pulsera|chaleco|prenda|prendas)\b",
    re.IGNORECASE,
)

_STOP_IDENTITY_TOKENS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "style",
        "look",
        "outfit",
        "estilo",
        "para",
        "como",
        "del",
        "de",
        "la",
        "el",
        "los",
        "las",
        "men",
        "mens",
        "menswear",
        "hombre",
        "british",
        "britanico",
        "casual",
        "classic",
        "modern",
    }
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\s+\|\s+|\n+")

# Remove negated garment mentions while preserving replacement clauses ("in favor of ...", "sino ...").
_NEGATED_CLAUSE_RE = re.compile(
    r"\b(?:rejected|rejects|rejecting|ditches|ditched|eschewed|eschews|avoided|avoids|"
    r"never\s+wore|rarely\s+wore|instead\s+of|rather\s+than|without|"
    r"not\s+(?:a|an|wearing)|no\s+longer\s+wears|"
    r"sin|evita(?:n|ndo)?|rechaza(?:n|ndo)?|en\s+lugar\s+de|en\s+vez\s+de|"
    r"nada\s+de|tampoco)\b"
    r"[^.,;:|!?\n]{0,80}?"
    r"(?=\s+\b(?:in\s+favor\s+of|in\s+favour\s+of|opting\s+for|choosing|sino|pero|por)\b|[.,;:|!?\n]|$)",
    re.IGNORECASE,
)

_BOUNDARY_RE = re.compile(
    r"(?:[,.;:|!?()\[\]{}–—]|\s-\s|\b(?:particularly|especially|including|such\s+as|paired|"
    r"styled|layered|worn|combined|matched|over|under|topped|complemented|"
    r"featuring|during|con|combinad[oa]s?|junto\s+a|acompa[ñn]ad[oa]s?|encima\s+de|"
    r"debajo\s+de|pero|sino|aunque|ademas|while|whereas|and|or|plus|also|often|frequently|"
    r"y|o|e|u|ni)\b)",
    re.IGNORECASE,
)

_VAGUE_COLOR_RE = re.compile(
    r"\b(?:neutral|muted|versatile|earth|earthy|understated|subtle|classic|timeless|"
    r"soft|rich|bold|vibrant|bright|pastel|monochrome|minimalist|minimal|"
    r"dark\s+(?:tone|tones|shade|shades|color|colors|colour|colours)|"
    r"light\s+(?:tone|tones|shade|shades|color|colors|colour|colours)|"
    r"neutr[oa]s?|apagad[oa]s?|suaves?|oscuro|oscura|claro|clara)\b",
    re.IGNORECASE,
)

# Longest-match-first concrete color lexicon mapped to clean English catalog descriptors.
_CONCRETE_COLOR_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(rf"(?<![a-z0-9])(?:{pat})(?![a-z0-9])", re.IGNORECASE), canon)
    for pat, canon in (
        (r"navy(?:\s+blue)?|azul\s+marino|marino", "navy"),
        (r"light[- ]blue|sky[- ]blue|pale[- ]blue|baby[- ]blue|azul\s+claro|celeste", "light blue"),
        (r"dark[- ]grey|dark[- ]gray|charcoal|gris\s+oscuro|antracita", "charcoal"),
        (r"light[- ]grey|light[- ]gray|heather\s+grey|gris\s+claro", "light grey"),
        (r"off[- ]white|blanco\s+roto|hueso", "off-white"),
        (r"olive(?:\s+green)?|army\s+green|verde\s+oliva|oliva|verde\s+militar", "olive"),
        (r"tortoiseshell|tortoise|carey", "tortoiseshell"),
        (r"camel|tobacco|cognac|rust|oxblood", "brown"),
        (r"mustard(?:\s+yellow)?|mostaza", "mustard"),
        (r"burgundy|maroon|wine|claret|burdeos|granate|vino", "burgundy"),
        (r"chocolate|espresso|dark\s+brown|marron\s+oscuro", "dark brown"),
        (r"tan|tostado|cuero\s+claro", "tan"),
        (r"stone|sand|arena|piedra", "stone"),
        (r"khaki|caqui", "khaki"),
        (r"beige|beis", "beige"),
        (r"cream|crema", "cream"),
        (r"ivory|marfil", "ivory"),
        (r"black|negr[oa]s?", "black"),
        (r"white|blanc[oa]s?", "white"),
        (r"brown|marron(?:es)?|cafe", "brown"),
        (r"blue|azul(?:es)?", "blue"),
        (r"grey|gray|gris(?:es)?", "grey"),
        (r"green|verdes?", "green"),
        (r"red|roj[oa]s?", "red"),
        (r"yellow|amarill[oa]s?", "yellow"),
        (r"orange|naranjas?", "orange"),
        (r"pink|rosas?", "pink"),
        (r"purple|lavender|morad[oa]s?|lila", "purple"),
        (r"silver|platead[oa]s?", "silver"),
        (r"gold|dorad[oa]s?", "gold"),
    )
)

# Concrete fabrics and surface treatments mapped to concise English tokens.
_CONCRETE_FABRIC_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(rf"(?<![a-z0-9])(?:{pat})(?![a-z0-9])", re.IGNORECASE), canon)
    for pat, canon in (
        (r"selvedge\s+denim|selvage\s+denim", "selvedge denim"),
        (r"cotton\s+twill|sarga\s+de\s+algodon", "cotton twill"),
        (r"ribbed\s+knit|punto\s+acanalado|canal[eé]", "ribbed knit"),
        (r"merino(?:\s+wool)?|lana\s+merino", "merino wool"),
        (r"suede|ante|serraje", "suede"),
        (r"leather|cuero|piel", "leather"),
        (r"denim|vaquer[oa]s?|mezclilla", "denim"),
        (r"corduroy|pana", "corduroy"),
        (r"linen|lino", "linen"),
        (r"cashmere|cachemir", "cashmere"),
        (r"flannel|franela", "flannel"),
        (r"poplin|popelin", "poplin"),
        (r"herringbone|espiga", "herringbone"),
        (r"tweed", "tweed"),
        (r"velvet|terciopelo", "velvet"),
        (r"wool|lana|pa[ñn]o", "wool"),
        (r"cotton|algodon", "cotton"),
        (r"silk|seda", "silk"),
        (r"satin|satinad[oa]", "satin"),
        (r"mesh|rejilla", "mesh"),
        (r"sheer|translucid[oa]|transparente", "sheer"),
        (r"lace|encaje", "lace"),
        (r"nylon|nailon", "nylon"),
        (r"canvas|lona", "canvas"),
        (r"fleece|polar", "fleece"),
        (r"quilted|acolchad[oa]s?", "quilted"),
        (r"waxed|encerad[oa]s?", "waxed"),
        (r"knit|knitted|punto", "knit"),
        (r"tartan|tart[aá]n", "tartan"),
        (r"plaid|cuadros", "plaid"),
        (r"pinstripe|raya\s+diplomatica", "pinstripe"),
        (r"striped|stripes|rayas", "striped"),
        (r"polka[- ]?dot|lunares", "polka-dot"),
        (r"printed|patterned|estampad[oa]s?", "patterned"),
        (r"ripped|torn|rasgad[oa]s?|rot[oa]s?", "distressed"),
        (r"distressed|desgastad[oa]s?", "distressed"),
        (r"studded|tachuelas|remaches", "studded"),
        (r"embroidered|bordad[oa]s?", "embroidered"),
        (r"snakeskin|serpiente", "textured"),
    )
)

# Canonical bilingual garment lexicon: (regex, slot, canonical_head, register_tag).
# Ordered longest/most-specific first so overlapping heads resolve unambiguously.
_GARMENT_SPECS: tuple[tuple[re.Pattern[str], str, str, str], ...] = tuple(
    (re.compile(rf"(?<![a-z0-9])(?:{pat})(?![a-z0-9])", re.IGNORECASE), slot, head, reg)
    for pat, slot, head, reg in (
        # Outerwear
        (r"harrington(?:\s+jackets?)?|cazadoras?\s+harrington|chaquetas?\s+harrington", "outerwear", "harrington jacket", "casual"),
        (r"fishtail\s+parkas?|mod\s+parkas?", "outerwear", "fishtail parka", "casual"),
        (r"leather\s+biker\s+jackets?|biker\s+jackets?|moto\s+jackets?|perfecto|chupas?\s+de\s+cuero|cazadoras?\s+biker", "outerwear", "leather biker jacket", "casual"),
        (r"leather\s+racing\s+jackets?|racing\s+jackets?", "outerwear", "racing jacket", "casual"),
        (r"leather\s+jackets?|chaquetas?\s+de\s+cuero|cazadoras?\s+de\s+cuero|cazadoras?\s+de\s+piel", "outerwear", "leather jacket", "casual"),
        (r"suede\s+jackets?|chaquetas?\s+de\s+ante|cazadoras?\s+de\s+ante", "outerwear", "suede jacket", "casual"),
        (r"field\s+jackets?|utility\s+jackets?|chaquetas?\s+de\s+campo", "outerwear", "field jacket", "casual"),
        (r"trucker\s+jackets?|denim\s+jackets?|jean\s+jackets?|chaquetas?\s+vaqueras?|cazadoras?\s+vaqueras?", "outerwear", "denim jacket", "casual"),
        (r"bomber\s+jackets?|bombers?|cazadoras?\s+bomber", "outerwear", "bomber jacket", "casual"),
        (r"varsity\s+jackets?|letterman\s+jackets?", "outerwear", "varsity jacket", "casual"),
        (r"work\s+jackets?|chore\s+jackets?|overshirts?|sobrecamisas?", "outerwear", "overshirt", "casual"),
        (r"quilted\s+(?:vests?|gilets?|jackets?)|chalecos?\s+acolchad[oa]s?|chaquetas?\s+acolchad[oa]s?", "outerwear", "quilted vest", "casual"),
        (r"fleece\s+(?:vests?|gilets?)|patagonia\s+vests?|chalecos?\s+polares?", "outerwear", "fleece vest", "casual"),
        (r"down\s+(?:vests?|gilets?)|padded\s+(?:vests?|gilets?)|puffer\s+vests?", "outerwear", "padded vest", "casual"),
        (r"waxed\s+jackets?|barbour(?:\s+jackets?)?|chaquetas?\s+encerad[oa]s?", "outerwear", "waxed field jacket", "casual"),
        (r"windbreakers?|anoraks?|shell\s+jackets?|rain\s+jackets?|cortavientos", "outerwear", "shell jacket", "casual"),
        (r"trench\s+coats?|gabardinas?", "outerwear", "trench coat", "neutral"),
        (r"pea\s?coats?|duffle\s+coats?|overcoats?|abrigos?(?:\s+largos?)?", "outerwear", "overcoat", "neutral"),
        (r"parkas?", "outerwear", "parka", "casual"),
        (r"double[- ]breasted\s+(?:blazers?|jackets?|suits?)|americanas?\s+cruzad[oa]s?|blazers?\s+de\s+doble\s+boton", "outerwear", "double-breasted blazer", "formal"),
        (r"three[- ]piece\s+suits?|trajes?\s+de\s+tres\s+piezas", "outerwear", "three-piece suit jacket", "formal"),
        (r"suit\s+jackets?|short[- ]lapel\s+jackets?|tuxedos?|esmoquin", "outerwear", "suit jacket", "formal"),
        (r"sport\s+coats?|blazers?|americanas?", "outerwear", "blazer", "formal"),
        (r"chalecos?|gilets?|waistcoats?", "outerwear", "vest", "neutral"),
        (r"jackets?|chaquetas?|cazadoras?", "outerwear", "jacket", "casual"),
        (r"coats?", "outerwear", "coat", "neutral"),
        # Tops
        (r"turtlenecks?(?:\s+sweaters?)?|roll[- ]?necks?(?:\s+sweaters?)?|mock[- ]?necks?|jerseis?\s+de\s+cuello\s+alto|cuello\s+cisne", "top", "turtleneck sweater", "casual"),
        (r"crew[- ]?neck\s+sweaters?|crewnecks?|jerseis?\s+de\s+cuello\s+redondo", "top", "crewneck sweater", "casual"),
        (r"v[- ]?neck\s+sweaters?|jerseis?\s+de\s+pico", "top", "v-neck sweater", "casual"),
        (r"quarter[- ]?zip(?:\s+sweaters?|\s+pullovers?)?|half[- ]?zip(?:\s+sweaters?)?", "top", "quarter-zip sweater", "casual"),
        (r"cardigans?|c[aá]rdigans?|rebecas?", "top", "cardigan", "casual"),
        (r"sweaters?|jumpers?|knitwear|pullovers?|jerseis?|sueters?", "top", "sweater", "casual"),
        (r"hoodies?|sudaderas?(?:\s+con\s+capucha)?", "top", "hoodie", "casual"),
        (r"sweatshirts?", "top", "sweatshirt", "casual"),
        (r"rugby\s+(?:polos?|shirts?)|polos?\s+de\s+rugby", "top", "rugby polo shirt", "casual"),
        (r"long[- ]sleeve\s+polos?|polos?\s+de\s+manga\s+larga", "top", "long-sleeve polo shirt", "casual"),
        (r"polo\s+shirts?|polos?", "top", "polo shirt", "casual"),
        (r"oxford(?:\s+button[- ]down)?\s+shirts?|ocbds?|button[- ]down\s+shirts?|camisas?\s+oxford|camisas?\s+de\s+botones", "top", "oxford button-down shirt", "casual"),
        (r"camp[- ]collar\s+shirts?|resort\s+shirts?|bowling\s+shirts?|cuban\s+collar\s+shirts?|camisas?\s+de\s+cuello\s+cubano", "top", "camp-collar shirt", "casual"),
        (r"linen\s+shirts?|camisas?\s+de\s+lino", "top", "linen shirt", "casual"),
        (r"flannel\s+shirts?|camisas?\s+de\s+franela", "top", "flannel shirt", "casual"),
        (r"mesh\s+(?:shirts?|tops?)|sheer\s+(?:shirts?|tops?)|camisas?\s+de\s+rejilla", "top", "mesh shirt", "casual"),
        (r"graphic\s+t[- ]?shirts?|band\s+tees?|graphic\s+tees?|camisetas?\s+graficas?|camisetas?\s+estampadas?", "top", "graphic t-shirt", "casual"),
        (r"t[- ]?shirts?|tees?|camisetas?", "top", "t-shirt", "casual"),
        (r"tank\s+tops?|camisetas?\s+de\s+tirantes", "top", "tank top", "casual"),
        (r"dress\s+shirts?|camisas?\s+de\s+vestir", "top", "dress shirt", "formal"),
        (r"shirts?|camisas?", "top", "shirt", "neutral"),
        # Bottoms
        (r"tartan\s+(?:trousers?|pants?)|plaid\s+(?:trousers?|pants?)|pantalon(?:es)?\s+de\s+cuadros|pantalon(?:es)?\s+tartan", "bottom", "tartan trousers", "casual"),
        (r"leather\s+(?:trousers?|pants?)|pantalon(?:es)?\s+de\s+cuero|pantalon(?:es)?\s+de\s+piel", "bottom", "leather trousers", "casual"),
        (r"cargo\s+(?:trousers?|pants?)|pantalon(?:es)?\s+cargo", "bottom", "cargo trousers", "casual"),
        (r"pleated\s+(?:trousers?|pants?)|pantalon(?:es)?\s+de\s+pinzas?", "bottom", "pleated trousers", "neutral"),
        (r"chino\s+(?:trousers?|pants?)|chinos?|pantalon(?:es)?\s+chinos?", "bottom", "chino trousers", "casual"),
        (r"selvedge\s+jeans?|selvage\s+jeans?|raw\s+denim", "bottom", "selvedge jeans", "casual"),
        (r"flared?\s+jeans?|bootcut\s+jeans?|bell[- ]bottom\s+jeans?", "bottom", "flared jeans", "casual"),
        (r"ripped\s+jeans?|torn\s+jeans?|distressed\s+jeans?|vaqueros?\s+rotos?|vaqueros?\s+rasgados?", "bottom", "ripped jeans", "casual"),
        (r"skinny\s+jeans?|slim\s+jeans?|vaqueros?\s+pitillo|vaqueros?\s+ajustados?", "bottom", "slim jeans", "casual"),
        (r"wide[- ]leg\s+(?:trousers?|pants?)|relaxed\s+(?:trousers?|pants?)|baggy\s+(?:trousers?|pants?|jeans?)|pantalon(?:es)?\s+anchos?", "bottom", "wide-leg trousers", "casual"),
        (r"tailored\s+(?:trousers?|pants?)|dress\s+(?:trousers?|pants?)|pantalon(?:es)?\s+de\s+vestir|pantalon(?:es)?\s+de\s+traje", "bottom", "tailored trousers", "formal"),
        (r"corduroy\s+(?:trousers?|pants?)|pantalon(?:es)?\s+de\s+pana", "bottom", "corduroy trousers", "casual"),
        (r"sweatpants?|joggers?|track\s+pants?|chandal", "bottom", "joggers", "casual"),
        (r"jeans?|denim\s+(?:trousers?|pants?)|vaqueros?|tejanos?", "bottom", "jeans", "casual"),
        (r"shorts?|bermudas?|pantalon(?:es)?\s+cortos?", "bottom", "shorts", "casual"),
        (r"trousers?|pants?|slacks|pantalon(?:es)?", "bottom", "trousers", "neutral"),
        # Footwear
        (r"desert\s+boots?|chukka\s+boots?|botas?\s+desert|botas?\s+safari|pisacacas", "footwear", "desert boots", "casual"),
        (r"chelsea\s+boots?|botines?\s+chelsea|botas?\s+chelsea", "footwear", "chelsea boots", "casual"),
        (r"combat\s+boots?|lace[- ]up\s+boots?|work\s+boots?|dr\.?\s*martens|botas?\s+militares?|botas?\s+de\s+cordones", "footwear", "combat boots", "casual"),
        (r"cowboy\s+boots?|botas?\s+cowboy", "footwear", "cowboy boots", "casual"),
        (r"penny\s+loafers?|leather\s+loafers?|suede\s+loafers?|loafers?|mocasines?|zapatos?\s+castellanos?", "footwear", "penny loafers", "neutral"),
        (r"boat\s+shoes?|deck\s+shoes?|zapatos?\s+nauticos?|nauticos?", "footwear", "boat shoes", "casual"),
        (r"derby\s+shoes?|derbies|zapatos?\s+derby", "footwear", "derby shoes", "neutral"),
        (r"oxford\s+shoes?|oxfords|brogues?|dress\s+shoes?|zapatos?\s+de\s+vestir", "footwear", "dress shoes", "formal"),
        (r"low[- ]profile\s+sneakers?|sneakers?|trainers?|zapatillas?|deportivas?", "footwear", "sneakers", "casual"),
        (r"boots?|botas?|botines?", "footwear", "boots", "casual"),
        (r"shoes?|zapatos?", "footwear", "shoes", "neutral"),
        # Accessories
        (r"tortoiseshell\s+sunglasses|persol\s+sunglasses", "accessory", "tortoiseshell sunglasses", "casual"),
        (r"aviator\s+sunglasses|gafas?\s+de\s+aviador", "accessory", "aviator sunglasses", "casual"),
        (r"sunglasses|gafas?\s+de\s+sol|gafas?", "accessory", "sunglasses", "neutral"),
        (r"studded\s+belts?|cinturones?\s+de\s+tachuelas", "accessory", "studded belt", "casual"),
        (r"leather\s+belts?|belts?|cinturones?", "accessory", "leather belt", "neutral"),
        (r"knit\s+scarf|oversized\s+scarf|scarves?|scarf|bufandas?", "accessory", "scarf", "casual"),
        (r"layered\s+necklaces?|chain\s+necklaces?|necklaces?|cadenas?|collares?", "accessory", "layered necklace", "casual"),
        (r"woven\s+bracelets?|bracelets?|pulseras?", "accessory", "bracelet", "casual"),
        (r"watches?|watch|rolex|reloj(?:es)?", "accessory", "watch", "neutral"),
        (r"backpacks?|mochilas?", "accessory", "backpack", "casual"),
        (r"cross[- ]?body\s+bags?|tote\s+bags?|bags?|bolsos?", "accessory", "bag", "casual"),
        (r"beanies?|gorros?", "accessory", "beanie", "casual"),
        (r"caps?|gorras?", "accessory", "cap", "casual"),
        (r"ties?|corbatas?", "accessory", "tie", "formal"),
    )
)

# Suppress modifier tokens belonging to sub-components (e.g., "red lining", "orange lenses")
# rather than the garment body itself.
_SUBPART_AFTER_COLOR_RE = re.compile(
    r"\b(?:lenses?|lining|stitching|trim|laces?|zippers?|zips?|buttons?|soles?|heels?|"
    r"logos?|lettering|piping|hardware|dial|strap|frame|frames|collar\s+stay)\b",
    re.IGNORECASE,
)
_GENERIC_HEADS: frozenset[str] = frozenset(
    {"jacket", "coat", "shirt", "trousers", "shoes", "boots", "vest", "bag"}
)
_SLOT_ORDER: tuple[str, ...] = ("outerwear", "top", "bottom", "footwear", "accessory")
_SLOT_LABELS: dict[str, str] = {
    "outerwear": "Outerwear",
    "top": "Top",
    "bottom": "Bottom",
    "footwear": "Footwear",
    "accessory": "Accessory",
}


@dataclass(frozen=True, slots=True)
class SearchResultItem:
    title: str
    url: str
    content: str
    score: float = 0.0


@dataclass(frozen=True, slots=True)
class SearchImageItem:
    url: str
    description: str = ""


@dataclass(frozen=True, slots=True)
class DistilledEvidence:
    packet: str
    slots: dict[str, str]
    palette: tuple[str, ...]
    verified_image_urls: tuple[str, ...]
    source_count: int
    dropped_reasons: dict[str, int]


@dataclass(frozen=True, slots=True)
class _GarmentMention:
    slot: str
    head: str
    register: str
    source_id: str
    weight: float
    color: str | None
    fabric: str | None


def fold_ascii_lower(value: str) -> str:
    normalized_quotes = (
        value.replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u2032", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
    )
    decomposed = unicodedata.normalize("NFKD", normalized_quotes.casefold())
    return decomposed.encode("ascii", "ignore").decode("ascii")


def _morph_stem(token: str) -> str:
    if len(token) < 5:
        return token
    for suffix in ("os", "as", "es", "s", "o", "a", "i", "y"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 4:
            return token[: -len(suffix)]
    return token


def _entity_tokens(request: LookupRequest) -> list[str]:
    raw_tokens = [tok for tok in fold_ascii_lower(request.cache_key).split("_") if tok]
    distinctive = [
        tok
        for tok in raw_tokens
        if (len(tok) >= 3 or tok.isdigit()) and tok not in _STOP_IDENTITY_TOKENS
    ]
    if distinctive:
        return distinctive
    return [tok for tok in raw_tokens if len(tok) >= 2] or raw_tokens


def _token_matches_text(token: str, folded_text: str, *, allow_stem: bool) -> bool:
    aliases = _DECADE_ALIASES.get(token, (token,))
    for alias in aliases:
        if re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", folded_text):
            return True
    if allow_stem and len(token) >= 5:
        stem = _morph_stem(token)
        if (
            stem != token
            and len(stem) >= 4
            and re.search(
                rf"(?<![a-z0-9]){re.escape(stem)}[a-z]{{0,3}}(?![a-z0-9])", folded_text
            )
        ):
            return True
    return False


def is_relevant_fashion_evidence(request: LookupRequest, text: str) -> bool:
    """Require entity identity match (strict for people) plus clothing/fashion cues."""

    folded = fold_ascii_lower(text)
    if not folded or not _FASHION_EVIDENCE_RE.search(folded):
        return False
    tokens = _entity_tokens(request)
    if not tokens:
        return False
    allow_stem = request.entity_type not in {"person", "character", "band"}
    matched = sum(
        1 for tok in tokens if _token_matches_text(tok, folded, allow_stem=allow_stem)
    )
    if len(tokens) <= 2:
        return matched == len(tokens)
    return matched >= 2


def is_excluded_domain(url_or_domain: str) -> bool:
    if not url_or_domain:
        return False
    parsed = urllib.parse.urlparse(url_or_domain)
    host = (parsed.netloc or parsed.path).lower().removeprefix("www.").strip("/")
    return bool(host and _EXCLUDED_DOMAIN_RE.search(host))


def _host_of(url: str) -> str:
    if not url:
        return ""
    parsed = urllib.parse.urlparse(url)
    return (parsed.netloc or "").lower().removeprefix("www.").strip("/")


def _matches_domain_set(host: str, domains: frozenset[str]) -> bool:
    return any(host == dom or host.endswith("." + dom) for dom in domains)


def is_editorial_domain(url_or_domain: str) -> bool:
    if not url_or_domain:
        return False
    parsed = urllib.parse.urlparse(url_or_domain)
    host = (parsed.netloc or parsed.path).lower().removeprefix("www.").strip("/")
    return _matches_domain_set(host, _EDITORIAL_DOMAINS)


def _is_foreign_source(url: str, title: str, content: str) -> bool:
    parsed = urllib.parse.urlparse(url)
    host = _host_of(url)
    if host and _FOREIGN_LOCALE_HOST_RE.search(host):
        return True
    if parsed.path and _FOREIGN_LOCALE_PATH_RE.search(parsed.path):
        return True
    sample = f"{title} {content[:600]}"
    hits = _FOREIGN_STOPWORD_RE.findall(sample)
    return len(hits) >= 2


def _is_womenswear_source(url: str, title: str, content: str) -> bool:
    host = _host_of(url)
    if host and _matches_domain_set(host, _WOMENSWEAR_DOMAINS):
        return True
    header = fold_ascii_lower(f"{urllib.parse.urlparse(url).path} {title}")
    if _WOMENSWEAR_PATH_OR_TITLE_RE.search(header):
        return True
    w_count = len(_WOMENSWEAR_TERM_RE.findall(content))
    m_count = len(_MENSWEAR_TERM_RE.findall(content))
    return w_count >= 2 and w_count > 2 * max(m_count, 0)


def build_menswear_search_query(request: LookupRequest) -> str:
    """Build a clean, entity-type-aware EN/ES menswear editorial query."""

    cleaned = _GENERIC_QUERY_WORDS_RE.sub(" ", request.lookup_query)
    cleaned = " ".join(cleaned.split()).strip(" ,.-")
    if len(cleaned) < 2:
        cleaned = request.cache_key.replace("_", " ")
    is_es = bool(
        _SPANISH_LOOKUP_RE.search(request.lookup_query)
        or _SPANISH_LOOKUP_RE.search(request.cache_key.replace("_", " "))
    )
    if request.entity_type in {"person", "character", "band"}:
        if is_es:
            return (
                f"como vestir como {cleaned} hombre estilo diario prendas clave "
                "colores look"
            )
        return (
            f"how to dress like {cleaned} men signature everyday outfits key "
            "garments colors style guide"
        )
    if is_es:
        return (
            f"como vestir estilo {cleaned} hombre prendas clave colores calzado ropa"
        )
    return (
        f"{cleaned} menswear style guide signature outfit key garments colors fabrics"
    )


def _clean_text(value: str) -> str:
    cleaned = _SOCIAL_UI_NOISE_RE.sub(" ", value)
    # Preserve line breaks / bullet transitions as hard clause boundaries before normalizing spaces.
    cleaned = re.sub(r"[\r\n]+", " | ", cleaned)
    cleaned = re.sub(r"\s*[-*•]\s+(?=[A-Za-z])", " | ", cleaned)
    cleaned = re.sub(r"(?:\[\.\.\.\]|\[[^\]]*\]\([^)]*\)|#+|\*+|_+)", " ", cleaned)
    return " ".join(cleaned.split())


def _is_verified_image(request: LookupRequest, image: SearchImageItem) -> tuple[bool, str]:
    url = image.url.strip()
    if not url:
        return False, "empty_image_url"
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https":
        return False, "non_https_image"
    if is_excluded_domain(url):
        return False, "excluded_image_domain"
    host = _host_of(url)
    if host and _matches_domain_set(host, _WOMENSWEAR_DOMAINS):
        return False, "womenswear_image_domain"
    path_and_query = f"{parsed.path}?{parsed.query}" if parsed.query else parsed.path
    if _NON_PHOTO_IMAGE_RE.search(path_and_query):
        return False, "non_photo_image"
    if not _IMAGE_EXT_OR_CDN_RE.search(path_and_query):
        return False, "non_photo_image"

    desc = image.description.strip()
    path_folded = fold_ascii_lower(parsed.path.replace("-", " ").replace("_", " "))
    desc_folded = fold_ascii_lower(desc)
    if _WOMENSWEAR_PATH_OR_TITLE_RE.search(path_folded) or _WOMENSWEAR_PATH_OR_TITLE_RE.search(
        desc_folded
    ):
        return False, "womenswear_image"
    if desc and len(_WOMENSWEAR_TERM_RE.findall(desc)) >= 2 and len(
        _MENSWEAR_TERM_RE.findall(desc)
    ) == 0:
        return False, "womenswear_image"

    # Strict filename/path attribution check blocks misattributed celebrity images.
    tokens = [tok for tok in _entity_tokens(request) if not tok.isdigit() and tok not in _DECADE_ALIASES]
    if not tokens:
        tokens = _entity_tokens(request)
    if not tokens:
        return False, "image_identity_mismatch"

    path_compact = re.sub(r"[^a-z0-9]+", "", path_folded)
    if request.entity_type in {"person", "character", "band"}:
        if len(tokens) >= 2:
            surname = tokens[-1]
            full_slug = "".join(tokens)
            has_surname = _token_matches_text(surname, path_folded, allow_stem=False)
            other_hit = any(
                _token_matches_text(tok, path_folded, allow_stem=False)
                for tok in tokens[:-1]
                if len(tok) >= 2
            )
            if not ((has_surname and other_hit) or (len(full_slug) >= 6 and full_slug in path_compact)):
                return False, "image_identity_mismatch"
        else:
            if not _token_matches_text(tokens[0], path_folded, allow_stem=False):
                return False, "image_identity_mismatch"
    else:
        matched = sum(
            1 for tok in tokens if _token_matches_text(tok, path_folded, allow_stem=True)
        )
        if matched < min(1, len(tokens)):
            return False, "image_identity_mismatch"
    return True, "ok"


def _extract_local_color(window_text: str) -> str | None:
    if not window_text.strip():
        return None
    scrubbed = _VAGUE_COLOR_RE.sub(" ", window_text)
    for pattern, canon in _CONCRETE_COLOR_PATTERNS:
        for match in pattern.finditer(scrubbed):
            tail = scrubbed[match.end() : match.end() + 24].lstrip()
            first_after = tail.split(maxsplit=2)
            if first_after and _SUBPART_AFTER_COLOR_RE.match(" ".join(first_after[:2])):
                continue
            return canon
    return None


def _extract_local_fabric(window_text: str, head: str) -> str | None:
    if not window_text.strip():
        return None
    head_low = head.casefold()
    for pattern, canon in _CONCRETE_FABRIC_PATTERNS:
        if canon in head_low:
            continue
        if pattern.search(window_text):
            return canon
    return None


def _local_modifier_window(text: str, start: int, end: int) -> str:
    """Return tightly bounded noun-phrase context around one garment match."""

    left_raw = text[max(0, start - 65) : start]
    left_parts = _BOUNDARY_RE.split(left_raw)
    left_clause = left_parts[-1] if left_parts else ""
    left_tokens = left_clause.strip().split()[-4:]

    right_raw = text[end : min(len(text), end + 55)]
    right_parts = _BOUNDARY_RE.split(right_raw)
    right_clause = right_parts[0] if right_parts else ""
    right_tokens: list[str] = []
    # Allow explicit prepositional ("in navy", "de cuero negro") or short Spanish post-modifiers.
    stripped_right = right_clause.strip()
    if stripped_right:
        raw_right = stripped_right.split()
        if raw_right and raw_right[0].casefold() in {"in", "en", "de", "of", "del"}:
            right_tokens = raw_right[:5]
        elif raw_right:
            right_tokens = raw_right[:3]
    return " ".join([*left_tokens, *right_tokens])


def _extract_mentions_from_text(
    text: str,
    *,
    source_id: str,
    source_weight: float,
    entity_tokens: list[str],
    allow_stem: bool,
) -> list[_GarmentMention]:
    cleaned = _clean_text(text)
    if not cleaned:
        return []
    mentions: list[_GarmentMention] = []
    for raw_sent in _SENTENCE_SPLIT_RE.split(cleaned):
        sent = raw_sent.strip(" ,.;:-")
        if len(sent) < 12:
            continue
        positive_sent = _NEGATED_CLAUSE_RE.sub(" ", sent)
        positive_sent = " ".join(positive_sent.split())
        if len(positive_sent) < 8:
            continue
        folded_sent = fold_ascii_lower(positive_sent)
        ent_hit = any(
            _token_matches_text(tok, folded_sent, allow_stem=allow_stem)
            for tok in entity_tokens
        )
        ent_mult = 1.4 if ent_hit else 1.0

        occupied: list[tuple[int, int]] = []
        for pattern, slot, head, reg in _GARMENT_SPECS:
            for match in pattern.finditer(folded_sent):
                span = match.span()
                if any(span[0] < o_end and span[1] > o_start for o_start, o_end in occupied):
                    continue
                occupied.append(span)
                # Recover modifiers from the folded sentence at the same indices.
                window = _local_modifier_window(folded_sent, span[0], span[1])
                color = _extract_local_color(window)
                fabric = _extract_local_fabric(window, head)
                # Also inherit color/fabric embedded directly inside the matched span.
                span_txt = folded_sent[span[0] : span[1]]
                if color is None:
                    color = _extract_local_color(span_txt)
                if fabric is None:
                    fabric = _extract_local_fabric(span_txt, head)
                # Use uniform source * entity weight so rare 1-off colors never outrank core staples.
                weight = source_weight * ent_mult
                mentions.append(
                    _GarmentMention(
                        slot=slot,
                        head=head,
                        register=reg,
                        source_id=source_id,
                        weight=weight,
                        color=color,
                        fabric=fabric,
                    )
                )
    return mentions


def _format_slot_phrase(
    head: str,
    color: str | None,
    fabric: str | None,
) -> str:
    parts: list[str] = []
    if color and color not in head:
        parts.append(color)
    if (
        fabric
        and fabric not in head
        and (color is None or fabric not in color)
        and not (fabric == "denim" and "jeans" in head)
    ):
        # Avoid redundant combinations like "denim jeans" when head already conveys material.
        parts.append(fabric)
    parts.append(head)
    return " ".join(parts)


def _compact_key_details(synthesized_answer: str, max_chars: int = 280) -> str:
    """Extract 1-2 garment-dense sentences from synthesized answer without vague filler."""

    cleaned = _clean_text(synthesized_answer)
    if not cleaned:
        return ""
    chosen: list[str] = []
    for raw_sent in _SENTENCE_SPLIT_RE.split(cleaned):
        sent = raw_sent.strip(" |,.;:-")
        if len(sent) < 20:
            continue
        positive = _NEGATED_CLAUSE_RE.sub(" ", sent)
        # Strip parenthetical one-off anecdotes (e.g., "(notably in bright pink)").
        positive = re.sub(
            r"\(\s*(?:notably|especially|e\.g\.|such\s+as|like|including)\b[^)]{0,80}\)",
            " ",
            positive,
            flags=re.IGNORECASE,
        )
        positive = " ".join(positive.split())
        if len(positive) < 15:
            continue
        if not _FASHION_EVIDENCE_RE.search(fold_ascii_lower(positive)):
            continue
        # Strip vague color-prose clauses so SLMs do not echo "neutral tones and muted colors".
        compact = re.sub(
            r",?\s*(?:favoring|focusing\s+on|featuring|centered\s+on|in)\s+"
            r"(?:neutral|muted|understated|earthy?|subtle)\s+(?:tones?|shades?|colors?|colours?)"
            r"(?:\s+and\s+(?:neutral|muted|understated|earthy?|subtle)\s+(?:tones?|shades?|colors?|colours?))?",
            "",
            positive,
            flags=re.IGNORECASE,
        )
        compact = re.sub(r"\s{2,}", " ", compact).strip(" ,.;:-")
        if len(compact) < 15:
            continue
        candidate = ". ".join([*chosen, compact])
        if len(candidate) > max_chars:
            if not chosen:
                trimmed = compact[:max_chars].rsplit(" ", 1)[0].rstrip(" ,.;:-")
                if trimmed:
                    chosen.append(trimmed)
            break
        chosen.append(compact)
        if len(chosen) >= 2:
            break
    if not chosen:
        return ""
    text = ". ".join(chosen).rstrip(".")
    return f"{text}."


def distill_fashion_evidence(
    request: LookupRequest,
    results: Sequence[SearchResultItem],
    images: Sequence[SearchImageItem] = (),
    fallback_answer: str = "",
    *,
    synthesized_answer: str = "",
    mode: str = "chunks_only",
) -> DistilledEvidence | None:
    """Distill noisy search results + verified image captions (+ optional answer synthesis)."""

    if mode not in {"chunks_only", "hybrid"}:
        raise ValueError(f"Unsupported distiller mode: {mode!r}")

    dropped: Counter[str] = Counter()
    tokens = _entity_tokens(request)
    allow_stem = request.entity_type not in {"person", "character", "band"}
    mentions: list[_GarmentMention] = []
    demoted_sources: set[str] = set()
    used_sources: set[str] = set()
    kept_text_for_gate: list[str] = []

    if mode == "hybrid" and synthesized_answer.strip():
        synth_mentions = _extract_mentions_from_text(
            synthesized_answer,
            source_id="synthesized_answer",
            source_weight=2.2,
            entity_tokens=tokens,
            allow_stem=allow_stem,
        )
        if synth_mentions:
            used_sources.add("synthesized_answer")
            mentions.extend(synth_mentions)
            kept_text_for_gate.append(synthesized_answer)

    for idx, item in enumerate(results):
        url = item.url.strip()
        if url and is_excluded_domain(url):
            dropped["excluded_domain"] += 1
            continue
        if _is_foreign_source(url, item.title, item.content):
            dropped["foreign_locale"] += 1
            continue
        if _is_womenswear_source(url, item.title, item.content):
            dropped["womenswear_source"] += 1
            continue
        combined_text = f"{item.title}. {item.content}".strip()
        if not combined_text:
            dropped["empty_result"] += 1
            continue
        weight = 1.0
        if url and is_editorial_domain(url):
            weight *= 1.6
        src_id = f"res:{idx}"
        if _SINGLE_EVENT_OR_PROMO_RE.search(f"{item.title} {item.content[:400]}"):
            weight *= 0.30
            dropped["demoted_event_or_promo"] += 1
            demoted_sources.add(src_id)
        if item.score > 0:
            weight *= min(1.3, max(0.6, 0.7 + item.score * 0.6))
        item_mentions = _extract_mentions_from_text(
            combined_text,
            source_id=src_id,
            source_weight=weight,
            entity_tokens=tokens,
            allow_stem=allow_stem,
        )
        if item_mentions:
            used_sources.add(src_id)
            mentions.extend(item_mentions)
            kept_text_for_gate.append(combined_text)

    verified_urls: list[str] = []
    for idx, img in enumerate(images):
        ok, reason = _is_verified_image(request, img)
        if not ok:
            dropped[reason] += 1
            continue
        verified_urls.append(img.url.strip())
        if img.description.strip():
            src_id = f"img:{idx}"
            img_mentions = _extract_mentions_from_text(
                img.description,
                source_id=src_id,
                source_weight=1.15,
                entity_tokens=tokens,
                allow_stem=allow_stem,
            )
            if img_mentions:
                used_sources.add(src_id)
                mentions.extend(img_mentions)
                kept_text_for_gate.append(img.description)

    # Demote generic prose answer to last-resort fallback only if chunks yielded <2 slots.
    distinct_slots = {m.slot for m in mentions}
    if len(distinct_slots) < 2 and fallback_answer.strip():
        ans_mentions = _extract_mentions_from_text(
            fallback_answer,
            source_id="fallback_answer",
            source_weight=0.5,
            entity_tokens=tokens,
            allow_stem=allow_stem,
        )
        if ans_mentions:
            used_sources.add("fallback_answer")
            mentions.extend(ans_mentions)
            kept_text_for_gate.append(fallback_answer)

    if not mentions:
        return None
    if not is_relevant_fashion_evidence(request, " | ".join(kept_text_for_gate)):
        return None

    # Register coherence: avoid injecting a formal suit jacket into a casual dominant outfit.
    casual_weight = sum(m.weight for m in mentions if m.register == "casual")
    formal_weight = sum(m.weight for m in mentions if m.register == "formal")
    query_asks_formal = bool(
        re.search(
            r"\b(?:suit|formal|tailored|wedding|tuxedo|gala|traje|boda|etiqueta|esmoquin)\b",
            fold_ascii_lower(request.lookup_query),
        )
    )
    suppress_formal_outer = (not query_asks_formal) and casual_weight > 1.5 * formal_weight

    slots_out: dict[str, str] = {}
    palette_weights: defaultdict[str, float] = defaultdict(float)
    for slot in _SLOT_ORDER:
        candidates = [m for m in mentions if m.slot == slot]
        if slot in {"outerwear", "accessory"} and suppress_formal_outer:
            non_formal = [m for m in candidates if m.register != "formal"]
            if non_formal:
                candidates = non_formal
        if not candidates:
            continue
        by_head: defaultdict[str, list[_GarmentMention]] = defaultdict(list)
        for m in candidates:
            by_head[m.head].append(m)

        def _score_head(head_mentions: list[_GarmentMention]) -> tuple[float, float]:
            total = sum(x.weight for x in head_mentions)
            sources = len({x.source_id for x in head_mentions})
            generic_penalty = (
                0.45 if head_mentions[0].head in _GENERIC_HEADS else 1.0
            )
            primary = total * (1.0 + 0.60 * max(0, sources - 1)) * generic_penalty
            color_tiebreak = 1.0 if any(x.color for x in head_mentions) else 0.0
            return primary, color_tiebreak

        best_head = max(by_head, key=lambda h: (*_score_head(by_head[h]), h))
        best_mentions = by_head[best_head]

        # Strict same-head modifier attachment: never copy a color from another garment head.
        head_colors: defaultdict[str, float] = defaultdict(float)
        head_color_sources: defaultdict[str, set[str]] = defaultdict(set)
        head_fabrics: defaultdict[str, float] = defaultdict(float)
        head_fabric_counts: Counter[str] = Counter()
        for m in best_mentions:
            if m.color:
                head_colors[m.color] += m.weight
                head_color_sources[m.color].add(m.source_id)
            if m.fabric:
                head_fabrics[m.fabric] += m.weight
                head_fabric_counts[m.fabric] += 1
        total_head_mentions = len(best_mentions)
        head_doc_sources = {
            m.source_id for m in best_mentions if m.source_id.startswith(("res:", "img:"))
        }
        best_color: str | None = None
        if head_colors:
            color_doc_counts = {
                c: len({s for s in srcs if s.startswith(("res:", "img:"))})
                for c, srcs in head_color_sources.items()
            }
            top_color = max(
                head_colors,
                key=lambda c: (color_doc_counts[c], head_colors[c], c),
            )
            # Never count synthesized_answer / answerBox as a second independent doc source.
            # Accept a 1-doc color only if (a) <=1 doc source exists, OR (b) exactly 2 doc sources
            # both independently named concrete colors (e.g. tan + beige).
            if color_doc_counts[top_color] >= 2:
                best_color = top_color
            elif len(head_doc_sources) <= 1:
                if color_doc_counts[top_color] >= 1 or not head_doc_sources:
                    best_color = top_color
            elif len(head_doc_sources) == 2 and sum(color_doc_counts.values()) >= 2:
                best_color = top_color
        best_fabric: str | None = None
        if head_fabrics:
            top_fabric = max(
                head_fabrics,
                key=lambda f: (head_fabric_counts[f], head_fabrics[f], f),
            )
            if (
                head_fabric_counts[top_fabric] >= 2
                or head_fabric_counts[top_fabric] / max(1, total_head_mentions) >= 0.30
            ):
                best_fabric = top_fabric
        if best_color:
            palette_weights[best_color] += sum(m.weight for m in best_mentions)
        slots_out[slot] = _format_slot_phrase(best_head, best_color, best_fabric)

    if not slots_out:
        return None
    non_demoted_mentions = [m for m in mentions if m.source_id not in demoted_sources]
    palette_pool = non_demoted_mentions if non_demoted_mentions else mentions
    palette_sources: defaultdict[str, set[str]] = defaultdict(set)
    palette_doc_sources: defaultdict[str, set[str]] = defaultdict(set)
    doc_used_sources = {s for s in used_sources if s.startswith(("res:", "img:"))}
    for m in palette_pool:
        if m.color:
            palette_weights[m.color] += m.weight * 0.25
            palette_sources[m.color].add(m.source_id)
            if m.source_id.startswith(("res:", "img:")):
                palette_doc_sources[m.color].add(m.source_id)
    # Require >=2 distinct document sources for palette colors when >=2 doc sources exist.
    eligible_palette = [
        color
        for color in palette_weights
        if len(palette_doc_sources[color]) >= 2
        or (len(doc_used_sources) < 2 and len(palette_sources[color]) >= 1)
    ]
    if not eligible_palette:
        eligible_palette = list(palette_weights)
    palette = tuple(
        color
        for color in sorted(
            eligible_palette, key=lambda c: (-palette_weights[c], c)
        )[:4]
    )

    subject = " ".join(request.cache_key.replace("_", " ").split())
    lines = [f"{DISTILLED_BRIEF_MARKER}{subject} ({len(used_sources)} sources):"]
    for slot in _SLOT_ORDER:
        if slot in slots_out:
            lines.append(f"{_SLOT_LABELS[slot]}: {slots_out[slot]}.")
    if len(palette) >= 2:
        lines.append(f"Concrete color palette: {', '.join(palette)}.")
    if mode == "hybrid" and synthesized_answer.strip():
        key_details = _compact_key_details(synthesized_answer, max_chars=280)
        if key_details:
            lines.append(f"Key details: {key_details}")
    packet = "\n".join(lines)
    return DistilledEvidence(
        packet=packet,
        slots=slots_out,
        palette=palette,
        verified_image_urls=tuple(verified_urls),
        source_count=len(used_sources),
        dropped_reasons=dict(dropped),
    )


_SKIP_HTML_TAGS: frozenset[str] = frozenset(
    {"script", "style", "nav", "footer", "header", "aside", "noscript", "svg", "form", "button"}
)
_BLOCK_HTML_TAGS: frozenset[str] = frozenset(
    {"p", "li", "h1", "h2", "h3", "h4", "br", "div", "article", "section", "tr"}
)
_BOT_CHALLENGE_RE = re.compile(
    r"\b(?:just\s+a\s+moment|attention\s+required|enable\s+javascript|"
    r"verify\s+you\s+are\s+human|cf-browser-verification|captcha|access\s+denied)\b",
    re.IGNORECASE,
)


class _ReadableTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.casefold()
        if t in _SKIP_HTML_TAGS:
            self._skip_depth += 1
        elif self._skip_depth == 0 and t in _BLOCK_HTML_TAGS:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.casefold()
        if t in _SKIP_HTML_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif self._skip_depth == 0 and t in _BLOCK_HTML_TAGS:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0 and data:
            self._parts.append(data)

    def text(self) -> str:
        raw = "".join(self._parts)
        lines: list[str] = []
        for line in raw.splitlines():
            clean = " ".join(line.split())
            if len(clean) >= 35:
                lines.append(clean)
        return "\n".join(lines)


_GOOGLE_EXCL_SITES = (
    "-site:pinterest.com -site:instagram.com -site:tiktok.com "
    "-site:youtube.com -site:facebook.com -site:lemon8-app.com -site:scribd.com"
)


def build_google_menswear_query(request: LookupRequest) -> str:
    """Short Google-native 4-6 word menswear query with social/video exclusions."""

    cleaned = _GENERIC_QUERY_WORDS_RE.sub(" ", request.lookup_query)
    cleaned = " ".join(cleaned.split()).strip(" ,.-")
    if len(cleaned) < 2:
        cleaned = request.cache_key.replace("_", " ")
    if is_spanish_lookup(request):
        return f"como vestir {cleaned} hombre {_GOOGLE_EXCL_SITES}"
    return f"{cleaned} menswear style guide {_GOOGLE_EXCL_SITES}"


def is_spanish_lookup(request: LookupRequest) -> bool:
    return bool(
        _SPANISH_LOOKUP_RE.search(request.lookup_query)
        or _SPANISH_LOOKUP_RE.search(request.cache_key.replace("_", " "))
    )


def extract_readable_page_text(html_bytes: bytes, max_chars: int = 4000) -> str:
    """Extract readable article lines from HTML bytes using stdlib html.parser."""

    if not html_bytes:
        return ""
    decoded = html_bytes.decode("utf-8", errors="replace")
    parser = _ReadableTextExtractor()
    try:
        parser.feed(decoded)
        parser.close()
    except (ValueError, AssertionError):
        return ""
    extracted = parser.text()
    if len(extracted) < 120 or _BOT_CHALLENGE_RE.search(extracted[:600]):
        return ""
    if len(extracted) > max_chars:
        return extracted[:max_chars].rsplit(" ", 1)[0]
    return extracted


def fetch_clean_editorial_text(
    url: str,
    *,
    timeout: float = 6.0,
    max_bytes: int = 250_000,
    max_chars: int = 4000,
) -> str:
    """Fetch HTTPS editorial HTML safely; skip challenges, non-HTML, and filtered domains."""

    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme != "https" or not parsed.netloc:
        return ""
    if is_excluded_domain(url):
        return ""
    host = _host_of(url)
    if host and _matches_domain_set(host, _WOMENSWEAR_DOMAINS):
        return ""
    if _FOREIGN_LOCALE_HOST_RE.search(host) or _FOREIGN_LOCALE_PATH_RE.search(parsed.path):
        return ""
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (compatible; StyleOSResearch/1.0)",
            "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.5",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200)
            if status != 200:
                return ""
            ctype = str(resp.headers.get("Content-Type") or "").lower()
            if ctype and "text/html" not in ctype and "application/xhtml" not in ctype:
                return ""
            data = resp.read(max_bytes + 1)
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError, ValueError):
        return ""
    if not data or len(data) > max_bytes:
        return ""
    return extract_readable_page_text(data, max_chars=max_chars)


def filter_serper_results(
    items: Sequence[SearchResultItem], *, max_items: int = 6
) -> list[SearchResultItem]:
    """Keep non-excluded, non-foreign, non-womenswear organic SERP items."""

    kept: list[SearchResultItem] = []
    for item in items:
        url = item.url.strip()
        if url and is_excluded_domain(url):
            continue
        if _is_foreign_source(url, item.title, item.content):
            continue
        if _is_womenswear_source(url, item.title, item.content):
            continue
        if not item.content.strip():
            continue
        kept.append(item)
        if len(kept) >= max_items:
            break
    return kept


def format_raw_serp_snippets(
    request: LookupRequest,
    items: Sequence[SearchResultItem],
    answer_box_text: str = "",
    *,
    max_chars: int = 1350,
) -> str | None:
    """Format filtered organic Google SERP snippets directly without regex slot extraction."""

    parts: list[str] = []
    clean_box = _clean_text(answer_box_text)
    if clean_box:
        parts.append(clean_box)
    for item in filter_serper_results(items, max_items=6):
        title = _clean_text(item.title)
        content = _clean_text(item.content)
        if not content:
            continue
        parts.append(f"{title}: {content}" if title else content)
    if not parts:
        return None
    joined = " | ".join(parts)
    if len(joined) > max_chars:
        joined = joined[:max_chars].rsplit(" ", 1)[0].rstrip(" |,.;:-")
    if not is_relevant_fashion_evidence(request, joined):
        return None
    return joined
