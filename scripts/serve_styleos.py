"""Run the local StyleOS demo with Terra planning and Qwen catalogue ranking."""

import argparse
import hashlib
import json
import os
import re
import tempfile
import unicodedata
from dataclasses import replace
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from subprocess import TimeoutExpired

import numpy as np
from attribute_ranker import AttributeRanker, repair_padded_vests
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

STYLE_PROMPT = (
    PROMPT
    + """
Write every product search description in English catalogue language, regardless
of the request language. Write the interpretation and any clarification in the
language of the request. Preserve named cultural references and all constraints.
"""
)
LANDING = Path(__file__).with_name("templates") / "styleos.html"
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


def make_search(matrices, catalogue, ledger, work, *, fake, ranking="r26"):
    ranker = (
        AttributeRanker(matrices, catalogue)
        if ranking == "r26"
        else CatalogRecallRanker(matrices, catalogue)
    )
    vocabulary = sorted({item["product_type_name"] for item in catalogue.values()})

    @lru_cache(maxsize=32)
    def search(mode, query, automatic):
        plan = None
        result = {
            "mode": mode,
            "query": query,
            "fake": fake,
            "planner": "Terra",
            "ranking": ranking.upper() if mode == "ideas" else "direct",
            "catalogue_size": len(matrices.canonical_ids),
            "revision": matrices.generation_signature,
        }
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
                    return result | {"products": [], "question": state["question"]}
                if "plan" not in state:
                    raise RuntimeError(
                        "We couldn’t interpret that search. Try describing it differently."
                    )
                plan = state["plan"]
            with tempfile.TemporaryDirectory(dir=work) as path:
                directory = Path(path)
                ids, _, _ = experiment.rank_isolated(
                    directory, {"mode": mode, "query": query}, plan, fake
                )
                if plan:
                    vectors = np.load(directory / "vectors.npy", allow_pickle=False)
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
                    vector = np.load(directory / "vectors.npy", allow_pickle=False)[0]
                    ids = rank_catalogue_item(
                        matrices, catalogue, direct_item_words(query), vector
                    )
        products = gallery_products(catalogue, ids)
        for key, row in zip(ids, products, strict=True):
            row["image"] = f"/images/{row['id']}.jpg"
            row["description"] = catalogue[key].get("detail_description") or ""
        return result | {"products": products, "plan": plan}

    return search


def serve(port, fake, ranking="r26"):
    job = demo.load_embedding_job_config(demo.JOB)
    matrices = demo.official_products(job)
    catalogue = demo.catalog()
    admitted = {item.removeprefix("hm:") for item in matrices.canonical_ids}
    photo_dir = job.resolve_paths(demo.ROOT)["image_dir"]
    work = demo.ROOT / "data/derived/evaluation/styleos-local-demo"
    ledger_name = "fake" if fake else "official"
    if ranking == "r26":
        ledger_name += "-r26"
    ledger_dir = work / ledger_name
    ledger_dir.mkdir(parents=True, exist_ok=True)
    ledger = StylistLedger(
        ledger_dir, DEMO_CONFIG, transport=fake_transport if fake else None
    )
    os.environ.pop("OPENAI_API_KEY", None)

    search = make_search(matrices, catalogue, ledger, work, fake=fake, ranking=ranking)

    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            self.request.settimeout(10)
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
                    200, {"fake": fake, "planner": "Terra", "products": len(admitted)}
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
                clarification = request.get("clarification_answer")
                if isinstance(clarification, str) and clarification.strip():
                    query = f"{query}. {clarification.strip()}"[:500]
            except (TypeError, ValueError):
                self.json(
                    400,
                    {"error": "Enter a search between 1 and 500 characters."},
                )
                return
            try:
                response = search(mode, query, automatic)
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
            f"StyleOS {'simulado' if fake else 'local'} http://127.0.0.1:{server.server_port}",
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
    args = parser.parse_args()
    serve(args.port, args.fake, args.ranking)


if __name__ == "__main__":
    main()
