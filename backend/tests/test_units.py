import json

import anthropic
import httpx
import httpx2
import pytest

from app.answers import NOT_FOUND, ClaudeAnswerer, validate
from app.embeddings import DIMENSIONS, VoyageEmbedder
from app.ingest import UnreadableDocument, extract_pages, split_pages
from app.retrieval import Passage


def passage(content: str) -> Passage:
    return Passage(1, 1, "policy.md", None, "Refunds", content, 0.9, 1.0)


def test_chunks_keep_their_own_heading():
    chunks = split_pages([(None, "# One\nFirst.\n## Two\nSecond.")])
    assert [(c.heading, c.content) for c in chunks] == [("One", "First."), ("Two", "Second.")]


def test_long_text_is_split_without_losing_words():
    text = " ".join(f"Sentence number {i} ends here." for i in range(200))
    chunks = split_pages([(3, text)], max_chars=300)
    assert all(len(c.content) <= 300 and c.page == 3 for c in chunks)
    assert " ".join(c.content.replace("\n\n", " ") for c in chunks).split() == text.split()


def test_text_without_spaces_is_still_split():
    chunks = split_pages([(None, "x" * 1000)], max_chars=300)
    assert sum(len(c.content) for c in chunks) == 1000


@pytest.mark.parametrize(
    ("name", "data"), [("a.exe", b"x"), ("a.pdf", b"not a pdf"), ("a.txt", b"\xff\xfe\x00")]
)
def test_unreadable_files_are_rejected(name, data):
    with pytest.raises(UnreadableDocument):
        extract_pages(name, data)


@pytest.mark.parametrize("text", ["No citation here.", "Wrong source [4].", "Zero [0]."])
def test_uncited_or_miscited_answers_are_rejected(text):
    answer = validate(text, source_count=2)
    assert (answer.text, answer.grounded) == (NOT_FOUND, False)


def claude(reply: str, seen: list[dict]) -> ClaudeAnswerer:
    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(json.loads(request.content))
        return httpx2.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "test",
                "content": [{"type": "text", "text": reply}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )

    client = anthropic.Anthropic(
        api_key="test",
        base_url="https://api.test",
        http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
    )
    return ClaudeAnswerer(client, "test-model")


def test_claude_receives_numbered_sources():
    seen: list[dict] = []
    answer = claude("Within 30 days [1].", seen).answer("How long?", [passage("30 days.")])
    assert answer.grounded and answer.cited == [1]
    assert "[1] policy.md | Refunds\n30 days." in seen[0]["messages"][0]["content"]


def test_claude_is_not_called_without_passages():
    seen: list[dict] = []
    assert not claude("Anything [1].", seen).answer("How long?", []).grounded
    assert seen == []


def test_voyage_vectors_follow_input_order():
    def handler(request: httpx.Request) -> httpx.Response:
        count = len(json.loads(request.content)["input"])
        data = [{"index": i, "embedding": [float(i)] * DIMENSIONS} for i in range(count)]
        return httpx.Response(200, json={"data": data[::-1]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    vectors = VoyageEmbedder("key", "model", client).embed(["a", "b", "c"], "document")
    assert [v[0] for v in vectors] == [0.0, 1.0, 2.0]
