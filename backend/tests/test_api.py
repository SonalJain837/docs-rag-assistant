import os

import psycopg
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from evals.run import evaluate

DATABASE_URL = os.environ.get("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not DATABASE_URL, reason="TEST_DATABASE_URL is not set")

ACME = {"X-API-Key": "acme-key"}
GLOBEX = {"X-API-Key": "globex-key"}
POLICY = b"# Refunds\nCustomers can request a refund within 30 days of purchase."


@pytest.fixture
def settings():
    return Settings(
        _env_file=None,
        database_url=DATABASE_URL,
        api_keys="acme-key:acme,globex-key:globex",
        anthropic_api_key="",
        voyage_api_key="",
        max_upload_bytes=100_000,
    )


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings)) as test_client:
        with psycopg.connect(DATABASE_URL) as connection:
            connection.execute("TRUNCATE documents CASCADE")
        yield test_client


def upload(client, headers, data=POLICY, name="policy.md"):
    return client.post("/api/documents", headers=headers, files={"file": (name, data)})


def ask(client, headers, question):
    return client.post("/api/ask", headers=headers, json={"question": question}).json()


def test_answer_cites_its_source(client):
    assert upload(client, ACME).status_code == 201
    result = ask(client, ACME, "How many days do I have to request a refund?")
    assert result["grounded"] is True
    assert "30 days" in result["answer"]
    assert result["sources"][0]["document"] == "policy.md"


def test_unrelated_question_is_not_answered(client):
    upload(client, ACME)
    result = ask(client, ACME, "Who won the football world cup?")
    assert result["grounded"] is False
    assert result["sources"] == []


def test_workspaces_cannot_see_each_other(client):
    document_id = upload(client, ACME).json()["id"]
    assert client.get("/api/documents", headers=GLOBEX).json() == []
    assert ask(client, GLOBEX, "How many days to request a refund?")["grounded"] is False
    assert client.delete(f"/api/documents/{document_id}", headers=GLOBEX).status_code == 404
    assert len(client.get("/api/documents", headers=ACME).json()) == 1


def test_same_file_is_stored_once(client):
    first = upload(client, ACME)
    second = upload(client, ACME)
    assert (first.status_code, second.status_code) == (201, 200)
    assert first.json()["id"] == second.json()["id"]


def test_delete_removes_the_answer(client):
    document_id = upload(client, ACME).json()["id"]
    assert client.delete(f"/api/documents/{document_id}", headers=ACME).status_code == 204
    assert ask(client, ACME, "How many days to request a refund?")["grounded"] is False


def test_bad_requests_are_rejected(client):
    assert client.get("/api/documents").status_code == 401
    assert client.get("/api/documents", headers={"X-API-Key": "nope"}).status_code == 401
    assert upload(client, ACME, b"x" * 100_001, "big.txt").status_code == 413
    assert upload(client, ACME, b"x", "a.exe").status_code == 422
    assert upload(client, ACME, b"   ", "empty.txt").status_code == 422


def test_question_of_only_stop_words_is_handled(client):
    upload(client, ACME)
    assert ask(client, ACME, "what is the")["grounded"] is False


def test_golden_set(client, settings):
    state = client.app.state
    scores = evaluate(state.pool, state.embedder, state.answerer, settings)
    assert min(scores.values()) >= 0.8, scores
