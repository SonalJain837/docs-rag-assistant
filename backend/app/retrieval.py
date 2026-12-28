from dataclasses import dataclass

from psycopg_pool import ConnectionPool

from .embeddings import Embedder

# Keyword and vector results are ranked separately, then merged with reciprocal
# rank fusion, which avoids comparing two scores on different scales.
HYBRID_SEARCH = """
WITH question AS (
    SELECT tsvector_to_array(to_tsvector('english', %(question)s)) AS terms,
           replace(plainto_tsquery('english', %(question)s)::text, '&', '|')::tsquery AS query
),
keyword AS (
    SELECT id, row_number() OVER (ORDER BY score DESC, id) AS rank
    FROM (
        SELECT c.id, ts_rank_cd(c.search, q.query, 1) AS score
        FROM chunks c, question q
        WHERE c.workspace = %(workspace)s AND c.search @@ q.query
        ORDER BY score DESC, c.id
        LIMIT %(candidates)s
    ) ranked
),
semantic AS (
    SELECT id, row_number() OVER (ORDER BY distance, id) AS rank
    FROM (
        SELECT c.id, c.embedding <=> %(embedding)s AS distance
        FROM chunks c
        WHERE c.workspace = %(workspace)s
        ORDER BY c.embedding <=> %(embedding)s
        LIMIT %(candidates)s
    ) nearest
),
fused AS (
    SELECT id, sum(1.0 / (60 + rank)) AS score
    FROM (SELECT * FROM keyword UNION ALL SELECT * FROM semantic) results
    GROUP BY id
)
SELECT c.id, d.id AS document_id, d.name AS document, c.page, c.heading, c.content,
       1 - (c.embedding <=> %(embedding)s) AS similarity,
       COALESCE((
           SELECT count(*) FILTER (WHERE term = ANY (tsvector_to_array(c.search)))::float
                  / NULLIF(count(*), 0)
           FROM unnest(q.terms) AS term
       ), 0) AS coverage
FROM fused f
JOIN chunks c ON c.id = f.id
JOIN documents d ON d.id = c.document_id
CROSS JOIN question q
ORDER BY f.score DESC, c.id
"""


@dataclass(frozen=True)
class Passage:
    id: int
    document_id: int
    document: str
    page: int | None
    heading: str
    content: str
    similarity: float
    coverage: float


def search(
    pool: ConnectionPool,
    embedder: Embedder,
    workspace: str,
    question: str,
    *,
    candidates: int,
    limit: int,
    min_coverage: float,
) -> list[Passage]:
    """Return the best passages, or nothing when none are relevant enough."""
    embedding = embedder.embed([question], "query")[0]
    with pool.connection() as connection:
        rows = connection.execute(
            HYBRID_SEARCH,
            {
                "question": question,
                "workspace": workspace,
                "embedding": embedding,
                "candidates": candidates,
            },
        ).fetchall()
    passages = (Passage(**row) for row in rows)
    relevant = [
        p for p in passages if p.coverage >= min_coverage or p.similarity >= embedder.min_similarity
    ]
    return relevant[:limit]
