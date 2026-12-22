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
styleos_server = importlib.import_module("serve_styleos")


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


def _patch_styleos_server(tmp_path, monkeypatch, search_fn, assertions):
    import io
    import json
    from email.message import Message
    from unittest.mock import MagicMock

    landing = tmp_path / "index.html"
    landing.write_text("<html></html>", encoding="utf-8")
    job = SimpleNamespace(
        resolve_paths=lambda _: {"image_dir": tmp_path, "output_dir": tmp_path}
    )
    monkeypatch.setattr(styleos_server, "LANDING", landing)
    monkeypatch.setattr(
        styleos_server,
        "demo",
        SimpleNamespace(
            ROOT=tmp_path,
            JOB=tmp_path / "job.json",
            load_embedding_job_config=lambda _: job,
            official_products=lambda _: SimpleNamespace(canonical_ids=()),
            catalog=dict,
            validate_request=demo.validate_request,
        ),
    )
    monkeypatch.setattr(styleos_server, "StylistLedger", lambda *_args, **_kw: None)
    monkeypatch.setattr(styleos_server, "make_search", lambda *_args, **_kw: search_fn)

    class Server:
        server_port = 8780

        def __init__(self, _address, handler):
            self.handler = handler

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def get(self, path, host, origin=None):
            headers = Message()
            headers["Host"] = host
            if origin is not None:
                headers["Origin"] = origin
            request = object.__new__(self.handler)
            request.path = path
            request.headers = headers
            request.server = self
            request.send = MagicMock()
            request.json = MagicMock()
            request.send_error = MagicMock()
            request.do_GET()
            if request.send_error.called:
                return (request.send_error.call_args.args[0], None)
            if request.json.called:
                return request.json.call_args.args
            return (request.send.call_args.args[0], request.send.call_args.args[1])

        def post(self, payload, host="127.0.0.1:8780", origin=None):
            body = json.dumps(payload).encode("utf-8")
            headers = Message()
            headers["Host"] = host
            if origin is not None:
                headers["Origin"] = origin
            headers["Content-Type"] = "application/json"
            headers["Content-Length"] = str(len(body))
            request = object.__new__(self.handler)
            request.path = "/api/search"
            request.headers = headers
            request.server = self
            request.rfile = io.BytesIO(body)
            request.json = MagicMock()
            request.send_error = MagicMock()
            request.do_POST()
            if request.send_error.called:
                return (request.send_error.call_args.args[0], None)
            return request.json.call_args.args

        def serve_forever(self):
            assertions(self)

    return Server


def test_styleos_server_accepts_localhost_and_rejects_mismatched_origin(
    tmp_path, monkeypatch
):
    calls = []

    def fake_search(mode, query, automatic):
        calls.append((mode, query, automatic))
        return {"products": []}

    def assertions(srv):
        for host in ("127.0.0.1:8780", "localhost:8780"):
            status, body = srv.get("/api/status", host=host)
            assert status == 200 and body["planner"] == "Terra"
            status, _ = srv.get("/api/status", host=host, origin=f"http://{host}")
            assert status == 200
            status, _ = srv.post(
                {"mode": "ideas", "query": "black coat"},
                host=host,
                origin=f"http://{host}",
            )
            assert status == 200

        assert (
            srv.get(
                "/api/status",
                host="localhost:8780",
                origin="http://127.0.0.1:8780",
            )[0]
            == 403
        )
        assert (
            srv.get(
                "/api/status",
                host="127.0.0.1:8780",
                origin="http://example.com",
            )[0]
            == 403
        )
        assert srv.get("/api/status", host="example.com:8780")[0] == 403
        assert (
            srv.post(
                {"mode": "ideas", "query": "black coat"},
                host="localhost:8780",
                origin="http://127.0.0.1:8780",
            )[0]
            == 403
        )
        assert (
            srv.post(
                {"mode": "ideas", "query": "black coat"},
                host="example.com:8780",
            )[0]
            == 403
        )

    server_cls = _patch_styleos_server(tmp_path, monkeypatch, fake_search, assertions)
    monkeypatch.setattr(styleos_server, "ThreadingHTTPServer", server_cls)
    styleos_server.serve(8780, True)
    assert len(calls) == 2


def test_styleos_server_appends_clarification_answer_with_500_char_cap(
    tmp_path, monkeypatch
):
    seen = []

    def fake_search(mode, query, automatic):
        seen.append((mode, query, automatic))
        return {"products": []}

    def assertions(srv):
        assert srv.post(
            {
                "mode": "ideas",
                "query": "autumn jacket",
                "clarification_answer": "  waxed cotton in olive  ",
            }
        ) == (200, {"products": []})
        for ignored in ("   ", 123, None):
            assert srv.post(
                {
                    "mode": "ideas",
                    "query": "autumn jacket",
                    "clarification_answer": ignored,
                }
            ) == (200, {"products": []})
        assert srv.post(
            {
                "mode": "ideas",
                "query": "autumn jacket",
                "clarification_answer": "x" * 600,
            }
        ) == (200, {"products": []})

    server_cls = _patch_styleos_server(tmp_path, monkeypatch, fake_search, assertions)
    monkeypatch.setattr(styleos_server, "ThreadingHTTPServer", server_cls)
    styleos_server.serve(8780, True)
    assert seen[0] == ("ideas", "autumn jacket. waxed cotton in olive", False)
    assert seen[1:4] == [("ideas", "autumn jacket", False)] * 3
    assert seen[4][1].startswith("autumn jacket. xxx")
    assert len(seen[4][1]) == 500
