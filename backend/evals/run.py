"""Score retrieval and answers against a small golden set.

Run from backend/: python -m evals.run
"""

import json
import sys
import uuid
from pathlib import Path

from app.answers import Answerer
from app.config import get_settings
from app.db import create_pool
from app.embeddings import Embedder
from app.ingest import ingest
from app.main import build_answerer, build_embedder
from app.retrieval import search

HERE = Path(__file__).parent


def evaluate(pool, embedder: Embedder, answerer: Answerer, settings) -> dict[str, float]:
    workspace = f"eval-{uuid.uuid4()}"
    cases = json.loads((HERE / "golden.json").read_text())
    try:
        for path in sorted((HERE / "docs").glob("*.md")):
            ingest(pool, embedder, workspace, path.name, path.read_bytes())
        hits = correct = abstained = 0
        answerable = [case for case in cases if case["document"]]
        for case in cases:
            passages = search(
                pool,
                embedder,
                workspace,
                case["question"],
                candidates=settings.candidate_limit,
                limit=settings.context_limit,
                min_coverage=settings.min_term_coverage,
            )
            answer = answerer.answer(case["question"], passages)
            if case["document"]:
                hits += any(p.document == case["document"] for p in passages[:3])
                ok = answer.grounded and case["expect"].lower() in answer.text.lower()
                correct += ok
            else:
                ok = not answer.grounded
                abstained += ok
            if not ok:
                print(f"MISS  {case['question']}\n      {answer.text}")
        return {
            "retrieval_hit_rate_at_3": hits / len(answerable),
            "answer_accuracy": correct / len(answerable),
            "abstention_accuracy": abstained / (len(cases) - len(answerable)),
        }
    finally:
        with pool.connection() as connection:
            connection.execute("DELETE FROM documents WHERE workspace = %s", (workspace,))


def main() -> int:
    settings = get_settings()
    pool = create_pool(settings.database_url)
    try:
        scores = evaluate(pool, build_embedder(settings), build_answerer(settings), settings)
    finally:
        pool.close()
    for name, score in scores.items():
        print(f"{name:26} {score:.0%}")
    return 0 if min(scores.values()) >= 0.8 else 1


if __name__ == "__main__":
    sys.exit(main())
