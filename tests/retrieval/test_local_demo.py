"""Check both local demo modes without any catalog files or model weights."""

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
demo = importlib.import_module("serve_retrieval")
reference = importlib.import_module("run_transfer_comparison")


@pytest.mark.parametrize(
    "data",
    [
        None,
        {},
        {"mode": "auto", "query": "a"},
        {"mode": "ideas", "query": " "},
        {"mode": "item", "query": "a" * 501},
    ],
)
def test_invalid_requests(data):
    with pytest.raises(ValueError):
        demo.validate_request(data)


def test_direct_extends_frozen_prefix_and_ties():
    random = np.random.default_rng(30)
    ids = [f"hm:{i:010}" for i in reversed(range(230))]
    text = random.normal(size=(230, 3)).astype(np.float32)
    image = random.normal(size=(230, 3)).astype(np.float32)
    query = np.array([1, 0, 0], dtype=np.float32)
    matrices = SimpleNamespace(canonical_ids=ids, text=text, image=image)
    ranked = demo.rank_direct(matrices, query)
    assert len(ranked) == len(set(ranked)) == 10
    assert ranked[:5] == reference.direct_ids(matrices, query)
    text.fill(1)
    image.fill(1)
    assert demo.rank_direct(matrices, query) == sorted(ids)[:10]


def test_discovery_interleaves_only_eligible_distinct_colorways():
    products = {
        "a": ("Shirt", "Black"),
        "b": ("Shirt", "White"),
        "c": ("Shirt", "Black"),
        "d": ("Hoodie", "Black"),
    }
    catalog = {
        i: {"product_type_name": kind, "colour_group_name": color}
        for i, (kind, color) in products.items()
    }
    query = np.array([1, 0], dtype=np.float32)
    values = np.tile(query, (4, 1))
    matrices = SimpleNamespace(canonical_ids=list(products), text=values, image=values)
    searches = [
        {"description": "Black shirt", "types": ["Shirt"]},
        {"description": "Black hoodie", "types": ["Sweater"]},
        {"description": "Black cotton shirt", "types": ["Shirt"]},
    ]
    assert demo.rank_branches(matrices, catalog, searches, [query] * 3) == [
        "a",
        "d",
        "c",
    ]


def test_http_cache_isolated_by_mode_query_and_revision(tmp_path, monkeypatch):
    import io
    import json
    import os
    from email.message import Message
    from unittest.mock import MagicMock

    manifest = tmp_path / "embedding-manifest.json"
    manifest.touch()
    prompt = tmp_path / "prompt"
    prompt.touch()
    monkeypatch.setattr(demo, "PROMPT", prompt)
    monkeypatch.setattr(demo, "protocol", dict)
    monkeypatch.setattr(demo, "STOPPING", MagicMock())
    job = SimpleNamespace(
        resolve_paths=lambda _: {"image_dir": tmp_path, "output_dir": tmp_path}
    )
    monkeypatch.setattr(demo, "load_embedding_job_config", lambda _: job)
    monkeypatch.setattr(
        demo, "official_products", lambda _: SimpleNamespace(canonical_ids=())
    )
    search = MagicMock(
        side_effect=[RuntimeError("retry"), {"v": 1}, {"v": 2}, {"v": 3}, {"v": 4}]
    )
    monkeypatch.setattr(demo, "search_request", search)

    class Server:
        server_port = 8765

        def __init__(self, address, handler):
            self.handler = handler

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def post(self, mode, query):
            body = json.dumps({"mode": mode, "query": query}).encode()
            headers = Message()
            headers["Host"] = "127.0.0.1:8765"
            headers["Content-Type"] = "application/json"
            headers["Content-Length"] = str(len(body))
            request = SimpleNamespace(
                path="/api/search",
                headers=headers,
                server=self,
                rfile=io.BytesIO(body),
                send_json=MagicMock(),
            )
            self.handler.do_POST(request)
            return request.send_json.call_args.args

        def serve_forever(self):
            assert self.post("ideas", "one")[0] == 503
            assert (
                self.post("ideas", "one")
                == self.post("ideas", "one")
                == (200, {"v": 1})
            )
            assert self.post("item", "one") == (200, {"v": 2})
            assert self.post("ideas", "two") == (200, {"v": 3})
            stamp = manifest.stat().st_mtime_ns + 1_000_000_000
            os.utime(manifest, ns=(stamp, stamp))
            assert self.post("ideas", "one") == (200, {"v": 4})

    monkeypatch.setattr(demo, "ThreadingHTTPServer", Server)
    demo.serve(8765, True)
    assert search.call_count == 5


def test_serve_styleos_local_expander_fake_smoke(tmp_path, monkeypatch):
    import io
    import json
    from email.message import Message
    from unittest.mock import MagicMock

    serve_styleos = importlib.import_module("serve_styleos")

    encoder = demo.DeterministicFakeEncoder()
    dim = int(np.asarray(encoder.encode_queries(["probe"])).shape[1])
    catalogue = {
        "hm:0000000001": {
            "article_id": "0000000001",
            "product_name": "Navy Cotton Shirt",
            "product_type_name": "Shirt",
            "colour_group_name": "Dark Blue",
            "perceived_colour_master_name": "Blue",
            "graphical_appearance_name": "Solid",
            "detail_description": "Tailored navy cotton shirt with clean finish.",
        },
        "hm:0000000002": {
            "article_id": "0000000002",
            "product_name": "Beige Chino Trousers",
            "product_type_name": "Trousers",
            "colour_group_name": "Beige",
            "perceived_colour_master_name": "Beige",
            "graphical_appearance_name": "Solid",
            "detail_description": "Relaxed beige cotton trousers for daily wear.",
        },
    }
    ids = list(catalogue)
    text_mat = np.ones((2, dim), dtype=np.float32) / np.sqrt(dim)
    image_mat = np.ones((2, dim), dtype=np.float32) / np.sqrt(dim)
    matrices = SimpleNamespace(
        canonical_ids=ids,
        text=text_mat,
        image=image_mat,
        generation_signature="fake-sig",
    )
    job = SimpleNamespace(resolve_paths=lambda _: {"image_dir": tmp_path})
    monkeypatch.setattr(demo, "ROOT", tmp_path)
    monkeypatch.setattr(demo, "load_embedding_job_config", lambda _: job)
    monkeypatch.setattr(demo, "official_products", lambda _: matrices)
    monkeypatch.setattr(demo, "catalog", lambda: catalogue)
    monkeypatch.setattr(
        serve_styleos.experiment,
        "model_lock",
        lambda: __import__("contextlib").nullcontext(),
    )

    class Server:
        server_port = 8780

        def __init__(self, _address, handler):
            self.handler = handler

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def _headers(self, content_length=None):
            headers = Message()
            headers["Host"] = "127.0.0.1:8780"
            if content_length is not None:
                headers["Content-Type"] = "application/json"
                headers["Content-Length"] = str(content_length)
            return headers

        def get(self, path):
            sent: list[tuple[int, bytes, str]] = []
            req = SimpleNamespace(
                path=path,
                headers=self._headers(),
                server=self,
                local_origin=lambda: self.handler.local_origin(req),
                send=lambda status, body, ctype: sent.append((status, body, ctype)),
                json=lambda status, value: sent.append(
                    (status, json.dumps(value).encode(), "application/json")
                ),
                send_error=MagicMock(),
            )
            self.handler.do_GET(req)
            return sent[0]

        def post(self, payload):
            body = json.dumps(payload).encode()
            sent: list[tuple[int, bytes, str]] = []
            req = SimpleNamespace(
                path="/api/search",
                headers=self._headers(len(body)),
                server=self,
                local_origin=lambda: self.handler.local_origin(req),
                rfile=io.BytesIO(body),
                json=lambda status, value: sent.append(
                    (status, json.dumps(value).encode(), "application/json")
                ),
                send_error=MagicMock(),
            )
            self.handler.do_POST(req)
            return sent[0]

        def serve_forever(self):
            status_code, body, ctype = self.get("/")
            assert status_code == 200
            assert "text/html" in ctype
            assert b"/api/search" in body

            status_code, body, _ = self.get("/api/status")
            assert status_code == 200
            status = json.loads(body)
            assert status["fake"] is True
            assert status["products"] == 2
            assert status["planner"] == serve_styleos.LOCAL_PLANNER_LABEL

            status_code, body, _ = self.post({"query": "outfit casual de oficina"})
            assert status_code == 200
            data = json.loads(body)
            assert data["planner"] == serve_styleos.LOCAL_PLANNER_LABEL
            assert data["mode"] == "ideas"
            assert isinstance(data["latency_ms"], float)
            assert isinstance(data["guardrail_actions"], list)
            assert len(data["products"]) == 2
            assert {p["id"] for p in data["products"]} == {"0000000001", "0000000002"}
            assert all(s["types"] == s["categories"] for s in data["plan"]["searches"])

    monkeypatch.setattr(serve_styleos, "ThreadingHTTPServer", Server)
    serve_styleos.serve(8780, True, planner="local-expander")


def test_web_lookup_relevance_gate_and_providers(monkeypatch):
    import io
    import json
    import os
    import urllib.error
    import urllib.request

    serve_styleos = importlib.import_module("serve_styleos")
    contract = importlib.import_module("styleos.expander.contract")
    LookupRequest = contract.LookupRequest

    mcqueen = LookupRequest(
        cache_key="steve_mcqueen",
        lookup_query="Steve McQueen iconic clothing style outfits",
        entity_type="person",
    )
    tangana = LookupRequest(
        cache_key="c_tangana",
        lookup_query="C. Tangana signature clothing style outfits",
        entity_type="person",
    )
    finbro = LookupRequest(
        cache_key="finance_bro",
        lookup_query="finance bro style clothing evidence",
        entity_type="microtrend",
    )
    assert not serve_styleos._is_relevant_fashion_evidence(
        mcqueen, "Punk fashion: clothing and hairstyles of the punk subculture."
    )
    assert not serve_styleos._is_relevant_fashion_evidence(
        tangana, "Rain on Me (Lady Gaga and Ariana Grande song): upbeat house track."
    )
    assert not serve_styleos._is_relevant_fashion_evidence(
        finbro, "Economy of China: socialist market economy and five-year plans."
    )
    assert not serve_styleos._is_relevant_fashion_evidence(
        mcqueen, "Steve Jobs wore a black turtleneck sweater and jeans."
    )
    assert serve_styleos._is_relevant_fashion_evidence(
        mcqueen, "Steve McQueen wore a Harrington jacket, chinos, and suede boots."
    )
    assert serve_styleos._is_relevant_fashion_evidence(
        tangana, "C. Tangana wears oversized blazers, camp-collar shirts, and loafers."
    )

    tavily_prefix = "tvly" + "-"
    synthetic_tavily_key = f"{tavily_prefix}placeholder"
    monkeypatch.setenv("STYLEOS_SEARCH_API_KEY", synthetic_tavily_key)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.delenv("BRAVE_SEARCH_API_KEY", raising=False)
    assert serve_styleos._resolve_search_provider() == ("tavily", synthetic_tavily_key)
    assert "STYLEOS_SEARCH_API_KEY" not in os.environ

    monkeypatch.setenv("STYLEOS_SEARCH_API_KEY", "fake-brave-key")
    assert serve_styleos._resolve_search_provider() == ("brave", "fake-brave-key")
    assert "STYLEOS_SEARCH_API_KEY" not in os.environ

    monkeypatch.setenv("TAVILY_API_KEY", "fake-tavily-key")
    monkeypatch.setenv("BRAVE_SEARCH_API_KEY", "fake-brave-low")
    monkeypatch.setenv("STYLEOS_SEARCH_API_KEY", "fake-search-lowest")
    assert serve_styleos._resolve_search_provider() == ("tavily", "fake-tavily-key")
    assert "TAVILY_API_KEY" not in os.environ
    assert "BRAVE_SEARCH_API_KEY" not in os.environ
    assert "STYLEOS_SEARCH_API_KEY" not in os.environ

    from email.message import Message
    from typing import Any

    captured: dict[str, Any] = {}

    class FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            self.close()

    def fake_tavily_open(req, timeout=0):
        captured["url"] = req.full_url
        captured["auth"] = req.get_header("Authorization")
        captured["body"] = json.loads(req.data.decode("utf-8"))
        return FakeResp(
            json.dumps(
                {
                    "answer": "Steve McQueen wore a Harrington jacket and suede boots.",
                    "results": [
                        {
                            "title": "Steve McQueen Style",
                            "content": "Waxed jacket, navy cardigan, and selvedge jeans.",
                        }
                    ],
                }
            ).encode("utf-8")
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake_tavily_open)
    evidence = serve_styleos._tavily_web_lookup(
        mcqueen, "fake-search-key", evidence_mode="legacy"
    )
    assert evidence is not None and "Harrington jacket" in evidence
    assert captured["url"] == "https://api.tavily.com/search"
    assert captured["auth"] == "Bearer fake-search-key"
    assert captured["body"]["search_depth"] == "advanced"

    def fake_brave_open(req, timeout=0):
        captured["url"] = req.full_url
        captured["token"] = req.get_header("X-subscription-token")
        return FakeResp(
            json.dumps(
                {
                    "web": {
                        "results": [
                            {
                                "title": "C. Tangana outfits",
                                "description": "C. Tangana favors tailored blazers and shirts.",
                                "extra_snippets": ["Loafers and tinted sunglasses."],
                            }
                        ]
                    }
                }
            ).encode("utf-8")
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake_brave_open)
    brave_ev = serve_styleos._brave_web_lookup(tangana, "fake-brave-key")
    assert brave_ev is not None and "tailored blazers" in brave_ev
    assert "api.search.brave.com" in str(captured["url"])
    assert captured["token"] == "fake-brave-key"

    def fake_http_error(_req, timeout=0):
        raise urllib.error.HTTPError(
            "https://api.tavily.com/search", 401, "Unauthorized", Message(), None
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake_http_error)
    assert serve_styleos._tavily_web_lookup(mcqueen, "fake-invalid-key") is None
    assert serve_styleos._brave_web_lookup(tangana, "fake-invalid-key") is None


def test_schema_routing_and_multiturn_clarify_flow(tmp_path, monkeypatch):
    import io
    import json
    from email.message import Message
    from unittest.mock import MagicMock

    serve_styleos = importlib.import_module("serve_styleos")
    contract = importlib.import_module("styleos.expander.contract")
    prompts = importlib.import_module("styleos.expander.prompts")

    vocab = ["Shirt", "Trousers"]
    schema_all = contract.build_json_schema(vocab, contract_version="v2")
    schema_no_lookup, schema_plan_only = serve_styleos._build_routing_schemas(schema_all)

    msg_p1 = prompts.format_v2_user_message("Steve McQueen", vocab)
    assert (
        serve_styleos._select_llama_schema(
            msg_p1, schema_all, schema_no_lookup, schema_plan_only
        )
        is schema_all
    )

    msg_p2_web = prompts.format_v2_user_message(
        "Steve McQueen",
        vocab,
        retrieved_context="Steve McQueen wore a Harrington jacket and suede boots.",
    )
    assert (
        serve_styleos._select_llama_schema(
            msg_p2_web, schema_all, schema_no_lookup, schema_plan_only
        )
        is schema_no_lookup
    )

    msg_glossary = prompts.format_v2_user_message(
        "tengo una primera cita con una chica moderna de Malasaña",
        vocab,
        retrieved_context="Madrid Indie Creative: anchor garments include boxy corduroy chore jacket.",
    )
    assert (
        serve_styleos._select_llama_schema(
            msg_glossary, schema_all, schema_no_lookup, schema_plan_only
        )
        is schema_plan_only
    )

    msg_glossary_contradiction = prompts.format_v2_user_message(
        "falda de seda sin seda",
        vocab,
        retrieved_context="Style card [malasana]: anchor garments include chore jacket.",
    )
    assert (
        serve_styleos._select_llama_schema(
            msg_glossary_contradiction, schema_all, schema_no_lookup, schema_plan_only
        )
        is schema_no_lookup
    )

    serve_styleos._REQUEST_STATE.force_plan_if_no_contradiction = True
    try:
        assert (
            serve_styleos._select_llama_schema(
                msg_p1, schema_all, schema_no_lookup, schema_plan_only
            )
            is schema_plan_only
        )
    finally:
        serve_styleos._REQUEST_STATE.force_plan_if_no_contradiction = False

    # Verify HTML multi-turn clarify reply UI contract.
    html = (
        Path(__file__).resolve().parents[2] / "scripts/templates/styleos.html"
    ).read_text(encoding="utf-8")
    assert 'id="clarify-form"' in html
    assert ".clarify-reply[hidden]" in html
    assert "clarification_answer" in html
    assert "clarify_turn" in html

    # Verify Turn 1 clarify -> Turn 2 plan, plus invalid decision -> error (not question).
    encoder = demo.DeterministicFakeEncoder()
    dim = int(np.asarray(encoder.encode_queries(["probe"])).shape[1])
    catalogue = {
        "hm:0000000001": {
            "article_id": "0000000001",
            "product_name": "Navy Cotton Shirt",
            "product_type_name": "Shirt",
            "colour_group_name": "Dark Blue",
            "perceived_colour_master_name": "Blue",
            "graphical_appearance_name": "Solid",
            "detail_description": "Tailored navy cotton shirt.",
        },
        "hm:0000000002": {
            "article_id": "0000000002",
            "product_name": "Beige Chino Trousers",
            "product_type_name": "Trousers",
            "colour_group_name": "Beige",
            "perceived_colour_master_name": "Beige",
            "graphical_appearance_name": "Solid",
            "detail_description": "Relaxed beige cotton trousers.",
        },
    }
    matrices = SimpleNamespace(
        canonical_ids=list(catalogue),
        text=np.ones((2, dim), dtype=np.float32) / np.sqrt(dim),
        image=np.ones((2, dim), dtype=np.float32) / np.sqrt(dim),
        generation_signature="fake-sig",
    )
    job = SimpleNamespace(resolve_paths=lambda _: {"image_dir": tmp_path})
    monkeypatch.setattr(demo, "ROOT", tmp_path)
    monkeypatch.setattr(demo, "load_embedding_job_config", lambda _: job)
    monkeypatch.setattr(demo, "official_products", lambda _: matrices)
    monkeypatch.setattr(demo, "catalog", lambda: catalogue)

    valid_plan_json = serve_styleos._make_fake_local_infer(vocab)("")

    def scripted_infer(user_message: str) -> str:
        query_line = serve_styleos._extract_prompt_field(user_message, "Query")
        if "trigger-invalid" in query_line:
            return '{"kind": "lookup", "plan": null, "lookup": null, "question": null}'
        if "urbano relajado" in query_line:
            return valid_plan_json
        return json.dumps(
            {
                "kind": "clarify",
                "plan": None,
                "lookup": None,
                "question": "¿Prefieres un look casual o más arreglado?",
            }
        )

    monkeypatch.setattr(
        serve_styleos, "_make_fake_local_infer", lambda _vocab: scripted_infer
    )

    class Server:
        server_port = 8780

        def __init__(self, _address, handler):
            self.handler = handler

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def _headers(self, content_length=None):
            headers = Message()
            headers["Host"] = "127.0.0.1:8780"
            if content_length is not None:
                headers["Content-Type"] = "application/json"
                headers["Content-Length"] = str(content_length)
            return headers

        def get(self, path):
            sent: list[tuple[int, bytes, str]] = []
            req = SimpleNamespace(
                path=path,
                headers=self._headers(),
                server=self,
                local_origin=lambda: self.handler.local_origin(req),
                send=lambda status, body, ctype: sent.append((status, body, ctype)),
                json=lambda status, value: sent.append(
                    (status, json.dumps(value).encode(), "application/json")
                ),
                send_error=MagicMock(),
            )
            self.handler.do_GET(req)
            return sent[0]

        def post(self, payload):
            body = json.dumps(payload).encode()
            sent: list[tuple[int, bytes, str]] = []
            req = SimpleNamespace(
                path="/api/search",
                headers=self._headers(len(body)),
                server=self,
                local_origin=lambda: self.handler.local_origin(req),
                rfile=io.BytesIO(body),
                json=lambda status, value: sent.append(
                    (status, json.dumps(value).encode(), "application/json")
                ),
                send_error=MagicMock(),
            )
            self.handler.do_POST(req)
            return sent[0]

        def serve_forever(self):
            code, body, _ = self.get("/api/status")
            assert code == 200
            status = json.loads(body)
            assert status["web_lookup"] == "disabled"

            code, body, _ = self.post({"query": "algo guay para salir"})
            assert code == 200
            t1 = json.loads(body)
            assert t1["question"] == "¿Prefieres un look casual o más arreglado?"
            assert t1["original_query"] == "algo guay para salir"
            assert t1["clarify_turn"] == 1
            assert t1["products"] == []

            code, body, _ = self.post(
                {
                    "query": "algo guay para salir",
                    "clarification_answer": "algo urbano relajado en tonos neutros",
                    "clarify_turn": 1,
                }
            )
            assert code == 200
            t2 = json.loads(body)
            assert "question" not in t2
            assert len(t2["products"]) == 2

            code, body, _ = self.post({"query": "trigger-invalid"})
            assert code == 200
            bad = json.loads(body)
            assert "question" not in bad
            assert bad["error"]
            assert bad["validation_errors"]

    monkeypatch.setattr(serve_styleos, "ThreadingHTTPServer", Server)
    serve_styleos.serve(8780, True, planner="local-expander")


def test_phase_c_prefilter_dedup_no_fallback_origin_cache_and_no_results(
    tmp_path, monkeypatch
):
    import json
    from email.message import Message

    serve_styleos = importlib.import_module("serve_styleos")
    contract = importlib.import_module("styleos.expander.contract")
    prompts = importlib.import_module("styleos.expander.prompts")

    # 1. NO_RESULTS selects clarify-only schema even when force_plan_if_no_contradiction=True.
    vocab = ["Shirt", "Trousers", "Sneakers", "Jacket"]
    schema_all = contract.build_json_schema(vocab, contract_version="v2")
    schema_no_lookup, schema_plan_only = serve_styleos._build_routing_schemas(schema_all)
    schema_clarify_only = serve_styleos._build_clarify_only_schema(schema_all)
    msg_no_results = prompts.format_v2_user_message(
        "estilo zolven patioflux", vocab, retrieved_context="NO_RESULTS"
    )
    serve_styleos._REQUEST_STATE.force_plan_if_no_contradiction = True
    try:
        chosen = serve_styleos._select_llama_schema(
            msg_no_results,
            schema_all,
            schema_no_lookup,
            schema_plan_only,
            schema_clarify_only,
        )
        assert chosen is schema_clarify_only
        assert chosen["properties"]["kind"]["enum"] == ["clarify"]
    finally:
        serve_styleos._REQUEST_STATE.force_plan_if_no_contradiction = False

    # 2. _filter_ranked_ids never falls back to violating excluded items.
    mini_cat = {
        "hm:0000000001": {
            "article_id": "0000000001",
            "product_code": "0000001",
            "product_name": "Leather Biker Jacket",
            "product_type_name": "Jacket",
            "colour_group_name": "Black",
            "perceived_colour_master_name": "Black",
            "graphical_appearance_name": "Solid",
            "detail_description": "Jacket in real leather.",
        },
        "hm:0000000002": {
            "article_id": "0000000002",
            "product_code": "0000002",
            "product_name": "Logo Tee",
            "product_type_name": "T-shirt",
            "colour_group_name": "White",
            "perceived_colour_master_name": "White",
            "graphical_appearance_name": "Front print",
            "detail_description": "Cotton tee with large logo print.",
        },
    }
    assert (
        serve_styleos._filter_ranked_ids(
            ["hm:0000000001"], mini_cat, "chaqueta sin cuero", []
        )
        == []
    )
    assert (
        serve_styleos._filter_ranked_ids(
            ["hm:0000000002"], mini_cat, "camiseta sin logos", []
        )
        == []
    )

    # 3. Single-branch returns up to 10 items & prefers distinct product_code before colorways.
    encoder = demo.DeterministicFakeEncoder()
    dim = int(np.asarray(encoder.encode_queries(["probe"])).shape[1])
    catalogue: dict[str, dict[str, object]] = {}
    for model_idx in range(1, 12):
        pcode = f"01000{model_idx:02d}"
        for color_idx in range(1, 3):
            aid = f"{pcode}{color_idx:03d}"
            catalogue[f"hm:{aid}"] = {
                "article_id": aid,
                "product_code": pcode,
                "product_name": f"Hoodie Model {model_idx}",
                "product_type_name": "Hoodie",
                "colour_group_name": "Grey",
                "perceived_colour_master_name": "Grey",
                "graphical_appearance_name": "Solid",
                "detail_description": "Relaxed cotton grey hoodie with drawstring hood.",
            }
    # Add linen shirt, linen trousers, logo linen shirt, and leather sneakers for multi-branch test.
    catalogue["hm:0200001001"] = {
        "article_id": "0200001001",
        "product_code": "0200001",
        "product_name": "Linen Resort Shirt",
        "product_type_name": "Shirt",
        "colour_group_name": "White",
        "perceived_colour_master_name": "White",
        "graphical_appearance_name": "Solid",
        "detail_description": "Relaxed shirt in pure linen weave.",
    }
    catalogue["hm:0200002001"] = {
        "article_id": "0200002001",
        "product_code": "0200002",
        "product_name": "Logo Linen Shirt",
        "product_type_name": "Shirt",
        "colour_group_name": "White",
        "perceived_colour_master_name": "White",
        "graphical_appearance_name": "Front print",
        "detail_description": "Shirt in linen with logo print.",
    }
    catalogue["hm:0200003001"] = {
        "article_id": "0200003001",
        "product_code": "0200003",
        "product_name": "Beige Linen Trousers",
        "product_type_name": "Trousers",
        "colour_group_name": "Beige",
        "perceived_colour_master_name": "Beige",
        "graphical_appearance_name": "Solid",
        "detail_description": "Relaxed trousers in linen blend.",
    }
    catalogue["hm:0200004001"] = {
        "article_id": "0200004001",
        "product_code": "0200004",
        "product_name": "Minimal Leather Sneakers",
        "product_type_name": "Sneakers",
        "colour_group_name": "White",
        "perceived_colour_master_name": "White",
        "graphical_appearance_name": "Solid",
        "detail_description": "Clean leather court sneakers with rubber soles.",
    }
    ids = list(catalogue)
    vec = np.ones((len(ids), dim), dtype=np.float32) / np.sqrt(dim)
    matrices = SimpleNamespace(
        canonical_ids=ids,
        text=vec,
        image=vec,
        generation_signature="phase-c-sig",
    )
    index = serve_styleos._CatalogIndex(matrices, catalogue)
    ranker = serve_styleos.AttributeRanker(matrices, catalogue)
    qvec = encoder.encode_queries(["grey hoodie"])

    single_plan = {
        "hard_constraints": {"excluded_categories": [], "excluded_attributes": []},
        "searches": [
            {
                "role": "item",
                "distinctive": True,
                "types": ["Hoodie"],
                "categories": ["Hoodie"],
                "materials": [],
                "color_families": ["grey"],
                "description": "Grey hoodie with relaxed fit",
            }
        ],
    }
    single_ids = serve_styleos._rank_local_expander_branches(
        matrices,
        catalogue,
        index,
        ranker,
        single_plan,
        np.asarray(qvec, dtype=np.float32),
        "Sudadera gris",
        automatic=True,
        ranking="r26",
    )
    assert len(single_ids) == 10
    assert len({catalogue[cid]["product_code"] for cid in single_ids}) == 10

    multi_plan = {
        "hard_constraints": {"excluded_categories": [], "excluded_attributes": ["logos"]},
        "searches": [
            {
                "role": "top",
                "distinctive": True,
                "types": ["Shirt"],
                "categories": ["Shirt"],
                "materials": ["linen"],
                "color_families": ["white"],
                "description": "White linen shirt with clean design",
            },
            {
                "role": "bottom",
                "distinctive": False,
                "types": ["Trousers"],
                "categories": ["Trousers"],
                "materials": ["linen"],
                "color_families": ["stone"],
                "description": "Stone linen trousers with relaxed fit",
            },
            {
                "role": "footwear",
                "distinctive": False,
                "types": ["Sneakers"],
                "categories": ["Sneakers"],
                "materials": ["leather"],
                "color_families": ["white"],
                "description": "White minimalist leather sneakers",
            },
        ],
    }
    multi_ids = serve_styleos._rank_local_expander_branches(
        matrices,
        catalogue,
        index,
        ranker,
        multi_plan,
        np.tile(np.asarray(qvec, dtype=np.float32), (3, 1)),
        "boda de verano de lino sin logos",
        automatic=True,
        ranking="r26",
    )
    assert set(multi_ids) == {"hm:0200001001", "hm:0200003001", "hm:0200004001"}
    assert "hm:0200002001" not in multi_ids

    # 4. Error responses are NOT cached in make_search.
    calls = {"n": 0}

    def flaky_run(_query, allowed_categories=None):
        del allowed_categories
        calls["n"] += 1
        if calls["n"] == 1:
            return SimpleNamespace(
                decision=None,
                validation_report=SimpleNamespace(valid=False, errors=("transient_fail",)),
                guardrail_reports=(),
            )
        return SimpleNamespace(
            decision=SimpleNamespace(
                kind="clarify",
                plan=None,
                question="¿Prefieres casual o formal?",
            ),
            validation_report=SimpleNamespace(valid=True, errors=()),
            guardrail_reports=(),
        )

    search_fn = serve_styleos.make_search(
        matrices,
        catalogue,
        None,
        tmp_path,
        fake=True,
        planner="local-expander",
        orchestrator=SimpleNamespace(run=flaky_run),
        encoder=SimpleNamespace(encode=lambda texts: np.tile(np.asarray(qvec, dtype=np.float32), (len(texts), 1))),
    )
    first = search_fn("ideas", "algo", True)
    second = search_fn("ideas", "algo", True)
    assert "error" in first
    assert "error" not in second and second["question"] == "¿Prefieres casual o formal?"
    assert calls["n"] == 2

    # 5. local_origin accepts exact loopback Host/Origin pairs and rejects ambiguous ones.
    monkeypatch.setattr(demo, "ROOT", tmp_path)
    job = SimpleNamespace(resolve_paths=lambda _: {"image_dir": tmp_path})
    monkeypatch.setattr(demo, "load_embedding_job_config", lambda _: job)
    monkeypatch.setattr(demo, "official_products", lambda _: matrices)
    monkeypatch.setattr(demo, "catalog", lambda: catalogue)

    class OriginServer:
        server_port = 8780

        def __init__(self, _address, handler):
            self.handler = handler

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def check(self, host, origin=None):
            headers = Message()
            if host is not None:
                headers["Host"] = host
            if origin is not None:
                headers["Origin"] = origin
            req = SimpleNamespace(headers=headers, server=self)
            return self.handler.local_origin(req)

        def serve_forever(self):
            assert self.check("127.0.0.1:8780", None) is True
            assert self.check("localhost:8780", None) is True
            assert self.check("127.0.0.1:8780", "http://127.0.0.1:8780") is True
            assert self.check("localhost:8780", "http://localhost:8780") is True
            assert self.check("127.0.0.1:8780", "http://localhost:8780") is False
            assert self.check("localhost:8780", "null") is False
            assert self.check("localhost:9999", None) is False
            assert self.check("evil.example:8780", None) is False
            assert self.check("localhost.evil.com:8780", None) is False

    monkeypatch.setattr(serve_styleos, "ThreadingHTTPServer", OriginServer)
    serve_styleos.serve(8780, True, planner="local-expander")
    assert json.loads("{}") == {}


def test_iteration1_parity_fixes_and_glossary_zero_leakage(tmp_path, monkeypatch):
    import io
    import json
    import urllib.request

    serve_styleos = importlib.import_module("serve_styleos")
    parity = importlib.import_module("evaluate_gold_retrieval_parity")
    guardrails = importlib.import_module("styleos.expander.guardrails")
    contract = importlib.import_module("styleos.expander.contract")
    glossary = importlib.import_module("styleos.expander.cultural_glossary")

    # 1. Filler cleaner strips non-visual prose while preserving garment details.
    assert (
        serve_styleos._clean_embedding_description(
            "Tailored blazer in a neutral tone, suitable for a gallery opening in Madrid"
        )
        == "Tailored blazer"
    )
    assert (
        serve_styleos._clean_embedding_description(
            "Lightweight beige Harrington jacket with stand collar"
        )
        == "Lightweight beige Harrington jacket with stand collar"
    )

    # 2. Inferred branch materials never drop noisy H&M items; explicit query materials still do.
    catalogue = {
        "hm:0735123003": {
            "article_id": "0735123003",
            "product_code": "0735123",
            "product_name": "Barack Harrington Jacket",
            "product_type_name": "Jacket",
            "colour_group_name": "Greenish Khaki",
            "perceived_colour_master_name": "Khaki Green",
            "graphical_appearance_name": "Solid",
            "detail_description": "Knit lined Harrington jacket.",
        },
        "hm:0880394004": {
            "article_id": "0880394004",
            "product_code": "0880394",
            "product_name": "Robin Raincoat",
            "product_type_name": "Jacket",
            "colour_group_name": "Black",
            "perceived_colour_master_name": "Black",
            "graphical_appearance_name": "Solid",
            "detail_description": "Minimalist waterproof raincoat.",
        },
        "hm:0622141009": {
            "article_id": "0622141009",
            "product_code": "0622141",
            "product_name": "Sonny loafer (1)",
            "product_type_name": "Other shoe",
            "colour_group_name": "Yellowish Brown",
            "perceived_colour_master_name": "Brown",
            "graphical_appearance_name": "Solid",
            "detail_description": "Leather loafer with canvas lining.",
        },
        "hm:0666392016": {
            "article_id": "0666392016",
            "product_code": "0666392",
            "product_name": "Lucas linen shirt",
            "product_type_name": "Shirt",
            "colour_group_name": "Beige",
            "perceived_colour_master_name": "Beige",
            "graphical_appearance_name": "Solid",
            "detail_description": "Lightweight linen shirt.",
        },
        "hm:0544054005": {
            "article_id": "0544054005",
            "product_code": "0544054",
            "product_name": "Pat ls bd oxford",
            "product_type_name": "Shirt",
            "colour_group_name": "Light Blue",
            "perceived_colour_master_name": "Blue",
            "graphical_appearance_name": "Solid",
            "detail_description": "Cotton oxford button-down shirt.",
        },
    }
    vec = np.array([[1.0, 0.0]], dtype=np.float32)
    mat = np.tile(vec, (len(catalogue), 1))
    matrices = SimpleNamespace(
        canonical_ids=list(catalogue),
        text=mat,
        image=mat,
        generation_signature="iter1-test",
    )
    index = serve_styleos._CatalogIndex(matrices, catalogue)
    ranker = SimpleNamespace(repair=lambda ids, _s, _v: list(ids))
    plan_inferred = {
        "hard_constraints": {"excluded_categories": [], "excluded_attributes": []},
        "searches": [
            {
                "role": "outerwear",
                "description": "Beige cotton Harrington jacket",
                "types": ["Jacket"],
                "materials": ["cotton"],
                "color_families": ["beige"],
            },
            {
                "role": "footwear",
                "description": "Brown suede loafers",
                "types": ["Other shoe"],
                "materials": ["suede"],
                "color_families": ["brown"],
            },
        ],
    }
    hits = serve_styleos._rank_local_expander_branches(
        matrices,
        catalogue,
        index,
        ranker,
        plan_inferred,
        np.vstack([vec, vec]),
        "Steve McQueen",
        automatic=False,
        ranking="r22",
    )
    assert "hm:0735123003" in hits
    assert "hm:0622141009" in hits

    plan_explicit_linen = {
        "hard_constraints": {"excluded_categories": [], "excluded_attributes": []},
        "searches": [
            {
                "role": "top",
                "description": "Lightweight linen shirt",
                "types": ["Shirt"],
                "materials": ["linen"],
                "color_families": [],
            }
        ],
    }
    linen_hits = serve_styleos._rank_local_expander_branches(
        matrices,
        catalogue,
        index,
        ranker,
        plan_explicit_linen,
        vec,
        "camisa de lino",
        automatic=False,
        ranking="r22",
    )
    assert linen_hits == ["hm:0666392016"]

    # 3. Guardrail precision alignment for vest/gilet, sport coat, and boat shoes.
    allowed = ["Jacket", "Outdoor Waistcoat", "Tailored Waistcoat", "Coat", "Blazer", "Sneakers", "Flat shoes"]
    raw_dec = json.dumps(
        {
            "kind": "plan",
            "plan": {
                "interpretation": "Preppy outerwear and boat shoes plan for alignment testing.",
                "hard_constraints": {
                    "budget": None,
                    "required_categories": [],
                    "excluded_categories": [],
                    "color_families": [],
                    "required_materials": [],
                    "excluded_attributes": [],
                },
                "searches": [
                    {
                        "role": "outerwear",
                        "distinctive": True,
                        "categories": ["Jacket"],
                        "description": "Navy quilted gilet with zip front",
                        "materials": [],
                        "color_families": ["navy"],
                    },
                    {
                        "role": "outerwear",
                        "distinctive": False,
                        "categories": ["Coat"],
                        "description": "Brown herringbone three-button sport coat",
                        "materials": [],
                        "color_families": ["brown"],
                    },
                    {
                        "role": "footwear",
                        "distinctive": False,
                        "categories": ["Sneakers"],
                        "description": "Leather boat shoes with rubber sole",
                        "materials": ["leather"],
                        "color_families": ["brown"],
                    },
                ],
            },
            "lookup": None,
            "question": None,
        }
    )
    dec = contract.ExpanderDecision.model_validate_json(raw_dec)
    repaired, actions = guardrails.repair_branch_semantics(
        dec, "outfit estilo cayetano", allowed_categories=allowed
    )
    assert repaired.plan is not None
    assert [b.categories for b in repaired.plan.searches] == [
        ["Jacket"],
        ["Blazer"],
        ["Flat shoes"],
    ]
    assert len(actions) == 2

    # 4. Anti-overfit glossary check: Gold-specific aliases/cards from 658688e are absent.
    cards = glossary.load_cultural_glossary()
    style_ids = {c.style_id for c in cards}
    assert "finance_bro" not in style_ids
    all_aliases = {
        a.casefold()
        for c in cards
        for a in (*c.aliases_es, *c.aliases_en)
    }
    for overfit_alias in ("punki vasco", "pepero", "barrio salamanca", "hardtechno"):
        assert overfit_alias not in all_aliases

    # 5. Hardened Tavily query builder & multi-source dense fashion evidence extractor.
    mcqueen = contract.LookupRequest(
        cache_key="steve_mcqueen_60s",
        lookup_query="Steve McQueen 1960s clothing style outfit",
        entity_type="person",
    )
    tq = serve_styleos._build_tavily_query(mcqueen)
    assert "Steve McQueen 1960s" in tq and "garments colors silhouette" in tq
    tq_es = serve_styleos._build_tavily_query(
        contract.LookupRequest(
            cache_key="estilo_urbano",
            lookup_query="estilo urbano hombre madrid",
            entity_type="microtrend",
        )
    )
    assert "prendas clave silueta colores" in tq_es

    class FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            self.close()

    seen_req: dict[str, object] = {}

    def fake_open(req, timeout=0):
        seen_req["body"] = json.loads(req.data.decode("utf-8"))
        return FakeResp(
            json.dumps(
                {
                    "answer": "Steve McQueen 60s wore beige Harrington jacket and suede desert boots.",
                    "results": [
                        {
                            "title": "Steve McQueen Style Guide",
                            "content": "He was born in 1930 in Indiana. Off-duty he favored a navy turtleneck, khaki chinos, and tortoiseshell sunglasses. Steve McQueen wore leather biker jackets for racing.",
                        },
                        {
                            "title": "Iconic 60s Outfits",
                            "content": "He starred in Bullitt. Off-duty he favored a navy turtleneck, khaki chinos, and tortoiseshell sunglasses.",
                        },
                    ],
                }
            ).encode("utf-8")
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake_open)
    ev = serve_styleos._tavily_web_lookup(
        mcqueen, "fake-search-key", evidence_mode="legacy"
    )
    assert seen_req["body"]["search_depth"] == "advanced"  # type: ignore[index]
    assert seen_req["body"]["include_answer"] == "advanced"  # type: ignore[index]
    assert ev is not None
    assert "Harrington jacket" in ev
    assert "tortoiseshell sunglasses" in ev
    assert "Indiana" not in ev

    # 6. Fake parity runner completes end-to-end with zero model loads.
    repo_root = Path(__file__).resolve().parents[2]
    reports = parity.run_benchmark(
        study_path=repo_root / "configs/evaluation/studies/gold-retrieval-parity-r1.json",
        arms=["terra-dec4", "terra-a81c5b3", "slm-live"],
        output_root=tmp_path / "parity",
        fake=True,
        model_path=tmp_path / "unused.gguf",
        server_bin=tmp_path / "unused-bin",
    )
    assert set(reports) == {"terra-dec4", "terra-a81c5b3", "slm-live"}
    assert (tmp_path / "parity/arm0a-terra-dec4/report.json").is_file()
    assert (tmp_path / "parity/arm0c-slm-v3-a81c5b3/summary.md").is_file()


def test_tailored_waistcoat_quilted_vest_expands_to_outdoor_and_jacket() -> None:
    import importlib
    from types import SimpleNamespace

    import numpy as np

    serve_styleos = importlib.import_module("serve_styleos")
    catalogue = {
        "hm:1": {
            "article_id": "1",
            "product_code": "0000001",
            "product_type_name": "Outdoor Waistcoat",
            "product_name": "Dune liner vest.",
            "colour_group_name": "Dark Blue",
            "perceived_colour_master_name": "Blue",
            "graphical_appearance_name": "Solid",
            "detail_description": "Quilted sleeveless liner vest.",
        },
        "hm:2": {
            "article_id": "2",
            "product_code": "0000002",
            "product_type_name": "Jacket",
            "product_name": "Chuck Liner Vest",
            "colour_group_name": "Dark Blue",
            "perceived_colour_master_name": "Blue",
            "graphical_appearance_name": "Solid",
            "detail_description": "Padded zip-front gilet.",
        },
        "hm:3": {
            "article_id": "3",
            "product_code": "0000003",
            "product_type_name": "Tailored Waistcoat",
            "product_name": "Suit vest",
            "colour_group_name": "Dark Blue",
            "perceived_colour_master_name": "Blue",
            "graphical_appearance_name": "Solid",
            "detail_description": "Formal button-front suit waistcoat.",
        },
    }
    matrices = SimpleNamespace(
        canonical_ids=["hm:1", "hm:2", "hm:3"],
        text=np.array([[1.0, 0.0], [0.8, 0.6], [0.6, 0.8]], dtype=np.float32),
        image=np.array([[1.0, 0.0], [0.8, 0.6], [0.6, 0.8]], dtype=np.float32),
        generation_signature="vest-expand-test",
    )
    index = serve_styleos._CatalogIndex(matrices, catalogue)
    ranker = SimpleNamespace(repair=lambda ids, _s, _v: list(ids))
    plan = {
        "interpretation": "Navy quilted sleeveless vest.",
        "hard_constraints": {
            "budget": None,
            "required_categories": [],
            "excluded_categories": [],
            "color_families": ["navy"],
            "required_materials": [],
            "excluded_attributes": [],
        },
        "searches": [
            {
                "role": "outerwear",
                "distinctive": True,
                "types": ["Tailored Waistcoat"],
                "description": "Navy quilted or fleece zip-front sleeveless vest",
                "materials": [],
                "color_families": ["navy"],
            }
        ],
    }
    vec = np.array([[1.0, 0.0]], dtype=np.float32)
    hits = serve_styleos._rank_local_expander_branches(
        matrices,
        catalogue,
        index,
        ranker,
        plan,
        vec,
        "finance bro look",
        automatic=False,
        ranking="r26",
    )
    assert "hm:1" in hits
    assert "hm:2" in hits


def test_vest_top_quilted_vest_replaces_with_outdoor_and_jacket() -> None:
    import importlib
    from types import SimpleNamespace

    import numpy as np

    serve_styleos = importlib.import_module("serve_styleos")
    catalogue = {
        "hm:1": {
            "article_id": "1",
            "product_code": "0000001",
            "product_type_name": "Outdoor Waistcoat",
            "product_name": "Dune liner vest.",
            "colour_group_name": "Dark Blue",
            "perceived_colour_master_name": "Blue",
            "graphical_appearance_name": "Solid",
            "detail_description": "Quilted sleeveless liner vest.",
        },
        "hm:2": {
            "article_id": "2",
            "product_code": "0000002",
            "product_type_name": "Jacket",
            "product_name": "Chuck Liner Vest",
            "colour_group_name": "Dark Blue",
            "perceived_colour_master_name": "Blue",
            "graphical_appearance_name": "Solid",
            "detail_description": "Padded zip-front gilet.",
        },
        "hm:3": {
            "article_id": "3",
            "product_code": "0000003",
            "product_type_name": "Vest top",
            "product_name": "Cotton tank top",
            "colour_group_name": "Dark Blue",
            "perceived_colour_master_name": "Blue",
            "graphical_appearance_name": "Solid",
            "detail_description": "Sleeveless ribbed vest top.",
        },
    }
    matrices = SimpleNamespace(
        canonical_ids=["hm:1", "hm:2", "hm:3"],
        text=np.array([[0.8, 0.6], [0.6, 0.8], [1.0, 0.0]], dtype=np.float32),
        image=np.array([[0.8, 0.6], [0.6, 0.8], [1.0, 0.0]], dtype=np.float32),
        generation_signature="vest-top-replace-test",
    )
    index = serve_styleos._CatalogIndex(matrices, catalogue)
    ranker = SimpleNamespace(repair=lambda ids, _s, _v: list(ids))
    plan = {
        "interpretation": "Navy quilted sleeveless vest.",
        "hard_constraints": {
            "budget": None,
            "required_categories": [],
            "excluded_categories": [],
            "color_families": ["navy"],
            "required_materials": [],
            "excluded_attributes": [],
        },
        "searches": [
            {
                "role": "outerwear",
                "distinctive": True,
                "types": ["Vest top"],
                "description": "Navy quilted sleeveless vest",
                "materials": [],
                "color_families": ["navy"],
            }
        ],
    }
    vec = np.array([[1.0, 0.0]], dtype=np.float32)
    hits = serve_styleos._rank_local_expander_branches(
        matrices,
        catalogue,
        index,
        ranker,
        plan,
        vec,
        "finance bro vest",
        automatic=False,
        ranking="r26",
    )
    assert "hm:1" in hits
    assert "hm:2" in hits
    assert "hm:3" not in hits


def test_tavily_web_lookup_retries_once_on_transient_error_not_401(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import email.message
    import importlib
    import io
    import json
    import urllib.error
    import urllib.request

    serve_styleos = importlib.import_module("serve_styleos")
    contract = importlib.import_module("styleos.expander.contract")
    req = contract.LookupRequest(
        cache_key="steve_mcqueen",
        lookup_query="Steve McQueen clothing style",
        entity_type="person",
    )
    sleeps: list[float] = []
    monkeypatch.setattr(serve_styleos.time, "sleep", lambda s: sleeps.append(s))

    ok_payload = json.dumps(
        {
            "answer": "Steve McQueen famously wore a tan Harrington jacket, navy turtleneck, chinos, and desert boots.",
            "results": [],
        }
    ).encode("utf-8")

    # 1. Timeout then success -> recovers on 2nd attempt.
    calls = {"n": 0}

    def timeout_then_ok(_req, timeout=0):
        assert timeout == 15.0
        calls["n"] += 1
        if calls["n"] == 1:
            raise TimeoutError("timed out")
        return io.BytesIO(ok_payload)

    monkeypatch.setattr(urllib.request, "urlopen", timeout_then_ok)
    ev = serve_styleos._tavily_web_lookup(req, "fake-search-key", evidence_mode="legacy")
    assert calls["n"] == 2
    assert sleeps == [1.0]
    assert ev is not None and "Harrington jacket" in ev

    # 2. HTTP 503 then success -> recovers on 2nd attempt.
    sleeps.clear()
    calls["n"] = 0

    def http503_then_ok(_req, timeout=0):
        assert timeout == 15.0
        calls["n"] += 1
        if calls["n"] == 1:
            raise urllib.error.HTTPError(
                "https://api.tavily.com/search", 503, "Service Unavailable", email.message.Message(), None
            )
        return io.BytesIO(ok_payload)

    monkeypatch.setattr(urllib.request, "urlopen", http503_then_ok)
    ev2 = serve_styleos._tavily_web_lookup(req, "fake-search-key")
    assert calls["n"] == 2
    assert sleeps == [1.0]
    assert ev2 is not None and "harrington jacket" in ev2.casefold()

    # 3. HTTP 401 -> no retry.
    sleeps.clear()
    calls["n"] = 0

    def http401(_req, timeout=0):
        calls["n"] += 1
        raise urllib.error.HTTPError(
            "https://api.tavily.com/search", 401, "Unauthorized", email.message.Message(), None
        )

    monkeypatch.setattr(urllib.request, "urlopen", http401)
    assert serve_styleos._tavily_web_lookup(req, "fake-search-key") is None
    assert calls["n"] == 1
    assert sleeps == []


def test_allowed_menswear_vocabulary_excludes_non_menswear_types() -> None:
    import importlib

    serve_styleos = importlib.import_module("serve_styleos")
    catalogue = {
        "hm:1": {"product_type_name": "Shirt"},
        "hm:2": {"product_type_name": "Trousers"},
        "hm:3": {"product_type_name": "Bra"},
        "hm:4": {"product_type_name": "Bikini top"},
        "hm:5": {"product_type_name": "Unknown"},
        "hm:6": {"product_type_name": "Long John"},
        "hm:7": {"product_type_name": "Robe"},
        "hm:8": {"product_type_name": "Underwear bottom"},
        "hm:9": {"product_type_name": "Outdoor Waistcoat"},
    }
    vocab = serve_styleos._allowed_menswear_vocabulary(catalogue)
    assert vocab == ["Outdoor Waistcoat", "Shirt", "Trousers"]


def test_sleeveless_vest_top_tank_not_replaced_by_outerwear() -> None:
    import importlib
    from types import SimpleNamespace

    import numpy as np

    serve_styleos = importlib.import_module("serve_styleos")
    catalogue = {
        "hm:1": {
            "article_id": "1",
            "product_code": "0000001",
            "product_type_name": "Outdoor Waistcoat",
            "product_name": "Dune liner vest.",
            "colour_group_name": "Dark Blue",
            "perceived_colour_master_name": "Blue",
            "graphical_appearance_name": "Solid",
            "detail_description": "Quilted sleeveless liner vest.",
        },
        "hm:2": {
            "article_id": "2",
            "product_code": "0000002",
            "product_type_name": "Jacket",
            "product_name": "Chuck Liner Vest",
            "colour_group_name": "Dark Blue",
            "perceived_colour_master_name": "Blue",
            "graphical_appearance_name": "Solid",
            "detail_description": "Padded zip-front gilet.",
        },
        "hm:3": {
            "article_id": "3",
            "product_code": "0000003",
            "product_type_name": "Vest top",
            "product_name": "Cotton tank top",
            "colour_group_name": "Dark Blue",
            "perceived_colour_master_name": "Blue",
            "graphical_appearance_name": "Solid",
            "detail_description": "Sleeveless ribbed vest top.",
        },
    }
    matrices = SimpleNamespace(
        canonical_ids=["hm:1", "hm:2", "hm:3"],
        text=np.array([[0.8, 0.6], [0.6, 0.8], [1.0, 0.0]], dtype=np.float32),
        image=np.array([[0.8, 0.6], [0.6, 0.8], [1.0, 0.0]], dtype=np.float32),
        generation_signature="tank-top-preserve-test",
    )
    index = serve_styleos._CatalogIndex(matrices, catalogue)
    ranker = SimpleNamespace(repair=lambda ids, _s, _v: list(ids))
    plan = {
        "interpretation": "Navy sleeveless tank top.",
        "hard_constraints": {
            "budget": None,
            "required_categories": [],
            "excluded_categories": [],
            "color_families": ["navy"],
            "required_materials": [],
            "excluded_attributes": [],
        },
        "searches": [
            {
                "role": "top",
                "distinctive": True,
                "types": ["Vest top"],
                "description": "Navy sleeveless vest top",
                "materials": [],
                "color_families": ["navy"],
            }
        ],
    }
    vec = np.array([[1.0, 0.0]], dtype=np.float32)
    hits = serve_styleos._rank_local_expander_branches(
        matrices,
        catalogue,
        index,
        ranker,
        plan,
        vec,
        "navy tank top",
        automatic=False,
        ranking="r26",
    )
    assert hits == ["hm:3"]


def test_quilted_vest_expansion_respects_excluded_jacket() -> None:
    import importlib
    from types import SimpleNamespace

    import numpy as np

    serve_styleos = importlib.import_module("serve_styleos")
    catalogue = {
        "hm:1": {
            "article_id": "1",
            "product_code": "0000001",
            "product_type_name": "Outdoor Waistcoat",
            "product_name": "Dune liner vest.",
            "colour_group_name": "Dark Blue",
            "perceived_colour_master_name": "Blue",
            "graphical_appearance_name": "Solid",
            "detail_description": "Quilted sleeveless liner vest.",
        },
        "hm:2": {
            "article_id": "2",
            "product_code": "0000002",
            "product_type_name": "Jacket",
            "product_name": "Chuck Liner Vest",
            "colour_group_name": "Dark Blue",
            "perceived_colour_master_name": "Blue",
            "graphical_appearance_name": "Solid",
            "detail_description": "Padded zip-front gilet.",
        },
        "hm:3": {
            "article_id": "3",
            "product_code": "0000003",
            "product_type_name": "Vest top",
            "product_name": "Cotton tank top",
            "colour_group_name": "Dark Blue",
            "perceived_colour_master_name": "Blue",
            "graphical_appearance_name": "Solid",
            "detail_description": "Sleeveless ribbed vest top.",
        },
    }
    matrices = SimpleNamespace(
        canonical_ids=["hm:1", "hm:2", "hm:3"],
        text=np.array([[0.8, 0.6], [0.6, 0.8], [1.0, 0.0]], dtype=np.float32),
        image=np.array([[0.8, 0.6], [0.6, 0.8], [1.0, 0.0]], dtype=np.float32),
        generation_signature="quilted-vest-exclude-jacket-test",
    )
    index = serve_styleos._CatalogIndex(matrices, catalogue)
    ranker = SimpleNamespace(repair=lambda ids, _s, _v: list(ids))
    plan = {
        "interpretation": "Navy quilted vest without jacket.",
        "hard_constraints": {
            "budget": None,
            "required_categories": [],
            "excluded_categories": ["Jacket"],
            "color_families": ["navy"],
            "required_materials": [],
            "excluded_attributes": [],
        },
        "searches": [
            {
                "role": "outerwear",
                "distinctive": True,
                "types": ["Vest top"],
                "description": "Navy quilted sleeveless vest",
                "materials": [],
                "color_families": ["navy"],
            }
        ],
    }
    vec = np.array([[1.0, 0.0]], dtype=np.float32)
    hits = serve_styleos._rank_local_expander_branches(
        matrices,
        catalogue,
        index,
        ranker,
        plan,
        vec,
        "navy quilted vest no jacket",
        automatic=False,
        ranking="r26",
    )
    assert hits == ["hm:1"]


def test_parity_evaluator_vocabulary_matches_serving(tmp_path: Path) -> None:
    import hashlib
    import importlib
    import json

    serve_styleos = importlib.import_module("serve_styleos")
    parity = importlib.import_module("evaluate_gold_retrieval_parity")
    contract = importlib.import_module("styleos.expander.contract")
    repo_root = Path(__file__).resolve().parents[2]

    _, catalogue = parity._build_fake_fixture()
    expected_vocab = serve_styleos._allowed_menswear_vocabulary(catalogue)
    expected_schema = contract.build_json_schema(expected_vocab, contract_version="v2")
    expected_sha = (
        "sha256:"
        + hashlib.sha256(
            json.dumps(expected_schema, sort_keys=True, separators=(",", ":")).encode(
                "utf-8"
            )
        ).hexdigest()
    )
    reports = parity.run_benchmark(
        study_path=repo_root / "configs/evaluation/studies/gold-retrieval-parity-r1.json",
        arms=["slm-live"],
        output_root=tmp_path / "parity-unified",
        fake=True,
        model_path=tmp_path / "unused.gguf",
        server_bin=tmp_path / "unused-bin",
    )
    report = reports["slm-live"]
    assert report["eval_metric_version"] == "2-apparel-scoped-materials"
    assert report["vocabulary_count"] == len(expected_vocab)
    assert report["schema_sha256"] == expected_sha


def test_tavily_curly_apostrophe_decade_alias_and_domain_postfilter() -> None:
    import importlib

    serve_styleos = importlib.import_module("serve_styleos")
    contract = importlib.import_module("styleos.expander.contract")
    mcqueen = contract.LookupRequest(
        cache_key="steve_mcqueen_60s",
        lookup_query="Steve McQueen 1960s clothing style",
        entity_type="person",
    )
    text_curly = (
        "Steve McQueen\u2019s 1960s off-duty wardrobe centered on a beige Harrington "
        "jacket, navy turtleneck sweater, chinos, and desert boots."
    )
    assert serve_styleos._is_relevant_fashion_evidence(mcqueen, text_curly)

    weller = contract.LookupRequest(
        cache_key="paul_weller",
        lookup_query="Paul Weller mod style",
        entity_type="person",
    )
    assert serve_styleos._is_relevant_fashion_evidence(
        weller,
        "Paul Weller\u2019s mod uniform paired tailored suits with crisp shirts and loafers.",
    )
    assert serve_styleos._is_excluded_domain("https://www.pinterest.ca/pin/12345/")
    assert serve_styleos._is_excluded_domain("https://www.redbubble.com/shop/tangana")
    assert not serve_styleos._is_excluded_domain("https://www.revistagq.com/moda/articulo/test")

    extracted = serve_styleos._extract_fashion_evidence(
        mcqueen,
        "",
        [
            ("Pinterest", "Steve McQueen jacket trousers boots", "https://pinterest.ca/pin/1"),
            ("Redbubble", "Steve McQueen graphic tee jacket", "https://redbubble.com/shop/1"),
            ("The Rake", text_curly, "https://therake.com/stories/steve-mcqueen"),
        ],
    )
    assert extracted is not None and "Harrington" in extracted
    assert "Redbubble" not in extracted and "Pinterest" not in extracted


def test_merge_clarification_query_breaks_contradiction_loop() -> None:
    import importlib

    serve_styleos = importlib.import_module("serve_styleos")
    constraints = importlib.import_module("styleos.retrieval.constraints")

    merged = serve_styleos._merge_clarification_query(
        "chaqueta de cuero sin cuero", "quitar cuero"
    )
    c = constraints.extract_constraints(merged)
    assert constraints.detect_direct_query_contradictions(merged) == ()
    assert "leather" in c.excluded_terms
    assert "leather" not in c.required_materials


def test_quilted_vest_top_routes_to_outerwear_waistcoat_and_sweater() -> None:
    import importlib

    serve_styleos = importlib.import_module("serve_styleos")
    catalogue = {
        "hm:1": {
            "article_id": "1",
            "product_name": "Cotton Tank",
            "product_type_name": "Vest top",
            "colour_group_name": "Dark Blue",
            "perceived_colour_master_name": "Blue",
            "graphical_appearance_name": "Solid",
            "detail_description": "Sleeveless navy tank top.",
        },
        "hm:2": {
            "article_id": "2",
            "product_name": "Quilted Liner Vest",
            "product_type_name": "Outdoor Waistcoat",
            "colour_group_name": "Dark Blue",
            "perceived_colour_master_name": "Blue",
            "graphical_appearance_name": "Solid",
            "detail_description": "Quilted navy cotton liner vest.",
        },
    }
    vec = np.array([[1.0, 0.0]], dtype=np.float32)
    matrices = SimpleNamespace(
        canonical_ids=list(catalogue),
        text=np.vstack([vec, vec]),
        image=np.vstack([vec, vec]),
    )
    index = serve_styleos._CatalogIndex(matrices, catalogue)
    ranker = SimpleNamespace(repair=lambda ids, _s, _v: ids)
    plan = {
        "hard_constraints": {
            "excluded_categories": [],
            "excluded_attributes": [],
        },
        "searches": [
            {
                "role": "outerwear",
                "distinctive": True,
                "types": ["Vest top"],
                "description": "Quilted navy cotton vest top with a relaxed fit",
                "materials": [],
                "color_families": ["navy"],
            }
        ],
    }
    hits = serve_styleos._rank_local_expander_branches(
        matrices,
        catalogue,
        index,
        ranker,
        plan,
        vec,
        "preppy layered look",
        automatic=False,
        ranking="r26",
    )
    assert hits == ["hm:2"]


def test_resolve_primary_branch_types_avoids_secondary_clause_hijack() -> None:
    import importlib

    serve_styleos = importlib.import_module("serve_styleos")
    assert serve_styleos._resolve_primary_branch_types(
        "Patterned shirt with a double-breasted wool blazer and clean black denim",
        ["Shirt"],
    ) == ("Shirt",)
    assert serve_styleos._resolve_primary_branch_types(
        "Slim-fit jeans with a slightly distressed finish",
        ["Trousers", "Shorts"],
    ) == ("Trousers",)
    assert serve_styleos._resolve_primary_branch_types(
        "Leather boots with a rugged sole, complementing the rock aesthetic",
        ["Boots", "Sneakers"],
    ) == ("Boots",)


def test_select_llama_schema_plans_on_distilled_brief_and_clarifies_on_no_results() -> None:
    import importlib

    serve_styleos = importlib.import_module("serve_styleos")
    distiller = importlib.import_module("styleos.expander.evidence_distiller")
    schema_all = {"properties": {"kind": {"enum": ["plan", "lookup", "clarify"]}, "plan": {}, "lookup": {}, "question": {}}}
    schema_no_lookup, schema_plan_only = serve_styleos._build_routing_schemas(schema_all)
    schema_clarify_only = serve_styleos._build_clarify_only_schema(schema_all)

    msg_distilled = (
        "Query: Steve McQueen 60s\n"
        "Allowed categories: Jacket, Trousers\n"
        f"Retrieved context: {distiller.DISTILLED_BRIEF_MARKER}steve mcqueen 60s (3 sources):\n"
        "Outerwear: tan harrington jacket."
    )
    assert (
        serve_styleos._select_llama_schema(
            msg_distilled, schema_all, schema_no_lookup, schema_plan_only, schema_clarify_only
        )
        is schema_plan_only
    )

    msg_no_results = (
        "Query: unknown person\n"
        "Allowed categories: Jacket\n"
        "Retrieved context: NO_RESULTS"
    )
    assert (
        serve_styleos._select_llama_schema(
            msg_no_results, schema_all, schema_no_lookup, schema_plan_only, schema_clarify_only
        )
        is schema_clarify_only
    )


def test_visual_reference_fusion_identity_and_rerank() -> None:
    import importlib

    serve_styleos = importlib.import_module("serve_styleos")
    Hit = SimpleNamespace
    hits = (
        Hit(canonical_id="hm:a", score=0.90),
        Hit(canonical_id="hm:b", score=0.80),
        Hit(canonical_id="hm:c", score=0.50),
    )
    id_to_row = {"hm:a": 0, "hm:b": 1, "hm:c": 2}
    image_matrix = np.asarray(
        [
            [1.0, 0.0],
            [0.8, 0.6],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )
    ref_vecs = np.asarray([[0.0, 1.0]], dtype=np.float32)

    assert serve_styleos._fuse_hits_with_reference_images(
        hits, id_to_row, image_matrix, ref_vecs, 0.0, 3
    ) == ["hm:a", "hm:b", "hm:c"]

    fused = serve_styleos._fuse_hits_with_reference_images(
        hits, id_to_row, image_matrix, ref_vecs, 0.55, 3
    )
    assert fused[0] == "hm:b"
    assert fused[-1] == "hm:a"


def test_serper_provider_resolution_and_google_goto_snippet_preservation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib
    import io
    import json
    import os
    import urllib.request

    serve_styleos = importlib.import_module("serve_styleos")
    contract = importlib.import_module("styleos.expander.contract")
    distiller = importlib.import_module("styleos.expander.evidence_distiller")

    monkeypatch.setenv("SERPER_API_KEY", "fake-serper-key")
    monkeypatch.setenv("TAVILY_API_KEY", "fake-tavily-key")
    assert serve_styleos._resolve_search_provider("auto") == ("serper", "fake-serper-key")
    assert "SERPER_API_KEY" not in os.environ
    assert "TAVILY_API_KEY" not in os.environ

    req = contract.LookupRequest(
        cache_key="lenny_kravitz",
        lookup_query="Lenny Kravitz style outfits",
        entity_type="person",
    )
    google_q = distiller.build_google_menswear_query(req)
    assert "-site:pinterest.com" in google_q
    assert len(google_q.split("-site:")[0].split()) <= 6

    captured: dict[str, object] = {}

    class FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            self.close()

    def fake_open(http_req, timeout=0):
        captured["url"] = http_req.full_url
        captured["body"] = json.loads(http_req.data.decode("utf-8"))
        return FakeResp(
            json.dumps(
                {
                    "organic": [
                        {
                            "position": 1,
                            "title": "Lenny Kravitz Style Guide",
                            "link": "https://www.google.com/goto?url=opaque",
                            "snippet": "Lenny Kravitz wears a black leather jacket, black t-shirt, leather trousers, and boots.",
                        },
                        {
                            "position": 2,
                            "title": "Rakish Icons: Lenny Kravitz",
                            "link": "https://www.google.com/goto?url=opaque2",
                            "snippet": "Black leather jacket paired with dark leather trousers and chelsea boots.",
                        },
                    ]
                }
            ).encode("utf-8")
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake_open)
    ev = serve_styleos._serper_web_lookup(req, "fake-search-key", serper_mode="s2_fetched_distilled")
    assert captured["url"] == "https://google.serper.dev/search"
    assert ev is not None
    assert "black leather jacket" in ev.casefold()
    assert "leather trousers" in ev.casefold()


def test_terra_demo_reads_openai_key_then_strips_env_and_uses_warm_encoder(
    tmp_path, monkeypatch
):
    import contextlib
    import io
    import json
    import os
    from email.message import Message
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import numpy as np

    serve_styleos = importlib.import_module("serve_styleos")
    demo = serve_styleos.demo

    catalogue = {
        "hm:0000000001": {
            "article_id": "0000000001",
            "product_name": "Navy Oxford Shirt",
            "product_type_name": "Shirt",
            "colour_group_name": "Dark Blue",
            "detail_description": "Cotton Oxford shirt.",
        },
        "hm:0000000002": {
            "article_id": "0000000002",
            "product_name": "Beige Slim Chinos",
            "product_type_name": "Trousers",
            "colour_group_name": "Beige",
            "detail_description": "Cotton slim chinos.",
        },
    }
    vec = demo.DeterministicFakeEncoder().encode_queries(["shirt", "trousers"])
    mat = np.asarray(vec, dtype=np.float32)
    matrices = SimpleNamespace(
        canonical_ids=["hm:0000000001", "hm:0000000002"],
        text=mat,
        image=mat,
        generation_signature="terra-sig",
    )
    job = SimpleNamespace(resolve_paths=lambda _: {"image_dir": tmp_path})
    monkeypatch.setattr(demo, "ROOT", tmp_path)
    monkeypatch.setattr(demo, "load_embedding_job_config", lambda _: job)
    monkeypatch.setattr(demo, "official_products", lambda _: matrices)
    monkeypatch.setattr(demo, "catalog", lambda: catalogue)
    monkeypatch.setattr(
        serve_styleos.experiment, "model_lock", lambda: contextlib.nullcontext()
    )
    isolated_spy = MagicMock(
        side_effect=AssertionError("rank_isolated should not run with warm encoder")
    )
    monkeypatch.setattr(serve_styleos.experiment, "rank_isolated", isolated_spy)
    monkeypatch.setenv("OPENAI_API_KEY", "fake-planner-key")
    monkeypatch.setenv("SERPER_API_KEY", "fake-serper-unused")

    seen_key: list[str | None] = []

    class FakeLedger:
        def __init__(self, _dir, _cfg, transport=None):
            seen_key.append(os.environ.get("OPENAI_API_KEY"))

    monkeypatch.setattr(serve_styleos, "StylistLedger", FakeLedger)
    monkeypatch.setattr(
        serve_styleos,
        "provider_result",
        lambda _ledger, _row, _req: {
            "plan": {
                "interpretation": "Smart casual navy and beige outfit.",
                "searches": [
                    {
                        "description": "Navy cotton Oxford shirt",
                        "types": ["Shirt"],
                    },
                    {
                        "description": "Beige slim cotton chinos",
                        "types": ["Trousers"],
                    },
                ],
            }
        },
    )

    class Server:
        server_port = 8780

        def __init__(self, _address, handler):
            self.handler = handler

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def _headers(self, content_length=None):
            headers = Message()
            headers["Host"] = "127.0.0.1:8780"
            if content_length is not None:
                headers["Content-Type"] = "application/json"
                headers["Content-Length"] = str(content_length)
            return headers

        def get(self, path):
            sent: list[tuple[int, bytes, str]] = []
            req = SimpleNamespace(
                path=path,
                headers=self._headers(),
                server=self,
                local_origin=lambda: self.handler.local_origin(req),
                send=lambda status, body, ctype: sent.append((status, body, ctype)),
                json=lambda status, value: sent.append(
                    (status, json.dumps(value).encode(), "application/json")
                ),
                send_error=MagicMock(),
            )
            self.handler.do_GET(req)
            return sent[0]

        def post(self, payload):
            body = json.dumps(payload).encode()
            sent: list[tuple[int, bytes, str]] = []
            req = SimpleNamespace(
                path="/api/search",
                headers=self._headers(len(body)),
                server=self,
                local_origin=lambda: self.handler.local_origin(req),
                rfile=io.BytesIO(body),
                json=lambda status, value: sent.append(
                    (status, json.dumps(value).encode(), "application/json")
                ),
                send_error=MagicMock(),
            )
            self.handler.do_POST(req)
            return sent[0]

        def serve_forever(self):
            assert seen_key == ["fake-planner-key"]
            assert "OPENAI_API_KEY" not in os.environ

            code, body, _ = self.get("/api/status")
            assert code == 200
            status = json.loads(body)
            assert status["planner"] == "Terra"
            assert status["web_lookup"] == "none"

            code, body, _ = self.post({"query": "Steve McQueen 60s"})
            assert code == 200
            data = json.loads(body)
            assert data["planner"] == "Terra"
            assert isinstance(data["latency_ms"], float)
            assert len(data["products"]) == 2
            isolated_spy.assert_not_called()

    monkeypatch.setattr(serve_styleos, "ThreadingHTTPServer", Server)
    serve_styleos.serve(8780, True, planner="terra")


def test_terra_clarify_returns_multiturn_fields(tmp_path, monkeypatch):
    import contextlib
    from types import SimpleNamespace

    import numpy as np

    serve_styleos = importlib.import_module("serve_styleos")

    catalogue = {
        "hm:0000000001": {
            "article_id": "0000000001",
            "product_name": "Navy Shirt",
            "product_type_name": "Shirt",
            "colour_group_name": "Dark Blue",
            "detail_description": "Shirt.",
        }
    }
    mat = np.zeros((1, 2048), dtype=np.float32)
    mat[0, 0] = 1.0
    matrices = SimpleNamespace(
        canonical_ids=["hm:0000000001"],
        text=mat,
        image=mat,
        generation_signature="terra-clarify-sig",
    )
    monkeypatch.setattr(
        serve_styleos.experiment, "model_lock", lambda: contextlib.nullcontext()
    )
    monkeypatch.setattr(
        serve_styleos,
        "provider_result",
        lambda _ledger, _row, _req: {"question": "¿Prefieres look formal o casual?"},
    )
    search_fn = serve_styleos.make_search(
        matrices,
        catalogue,
        object(),
        tmp_path,
        fake=True,
        planner="terra",
        encoder=serve_styleos._WarmEncoder(fake=True),
    )
    out = search_fn("ideas", "algo para salir", True, clarify_turn=0)
    assert out["products"] == []
    assert out["question"] == "¿Prefieres look formal o casual?"
    assert out["original_query"] == "algo para salir"
    assert out["clarify_turn"] == 1
    assert isinstance(out["latency_ms"], float)


def test_cli_default_planner_is_terra(monkeypatch):
    import sys

    serve_styleos = importlib.import_module("serve_styleos")
    captured: dict[str, object] = {}

    def fake_serve(port, fake, ranking, **kwargs):
        captured["port"] = port
        captured["fake"] = fake
        captured["ranking"] = ranking
        captured.update(kwargs)

    monkeypatch.setattr(serve_styleos, "serve", fake_serve)
    monkeypatch.setattr(sys, "argv", ["serve_styleos.py"])
    serve_styleos.main()
    assert captured["planner"] == "terra"
