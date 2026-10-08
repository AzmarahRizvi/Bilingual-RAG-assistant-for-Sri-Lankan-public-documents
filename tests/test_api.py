from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from lankarag.api import app as app_module
from lankarag.rag import AskResult


class FakePipeline:
    retriever = SimpleNamespace(embedder=SimpleNamespace(embed_queries=lambda q: None))

    def ask(self, question):
        return AskResult(
            question=question,
            language="en",
            answer="Not found in the documents.",
            answerable=False,
            citations=[],
            sources=[],
            queries=[question],
            timings_ms={"total": 12.0},
            usage={"cost_usd": 0.001, "input_tokens": 10, "output_tokens": 5, "calls": []},
        )


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(app_module, "get_pipeline", lambda: FakePipeline())
    monkeypatch.setattr(app_module.get_settings().retrieval, "rerank", False)
    with TestClient(app_module.app) as c:
        app_module._ready.wait(5)
        yield c


def test_ask_and_metrics(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/ready").status_code == 200
    r = client.post("/ask", json={"question": "What is the VAT rate?"})
    assert r.status_code == 200 and r.json()["answerable"] is False
    m = client.get("/metrics").json()
    assert m["queries"] >= 1 and m["cost_per_1k_queries_usd"] == pytest.approx(1.0)


def test_rejects_empty_question(client):
    assert client.post("/ask", json={"question": ""}).status_code == 422


def test_index_page(client):
    assert "LankaRAG" in client.get("/").text
