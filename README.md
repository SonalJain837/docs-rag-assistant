# Docs RAG Assistant

Ask questions about your own documents and get answers that cite the exact passage. If the documents do not contain the answer, the app says so instead of guessing.

A portfolio project. All sample documents are fictional.

![Two answered questions with cited sources](docs/screenshot.png)

## How it works

```mermaid
flowchart LR
  U[PDF, Markdown, text] --> C[Split by heading and page]
  C --> E[Embed]
  E --> P[(PostgreSQL + pgvector)]
  Q[Question] --> H[Keyword search + vector search]
  P --> H
  H --> F[Reciprocal rank fusion]
  F --> G{Relevant enough?}
  G -- no --> N[Say it was not found]
  G -- yes --> L[Claude answers from the sources]
  L --> V{Citations valid?}
  V -- no --> N
  V -- yes --> A[Answer with sources]
```

## Design decisions

| Decision | Reason |
|---|---|
| Keyword and vector search together | Vector search finds similar meaning. Keyword search finds exact names, codes and numbers. |
| Rank fusion in one SQL query | One round trip, and no need to compare two scores on different scales. |
| Relevance check before the model | Off-topic questions cost nothing and cannot be answered from general knowledge. |
| Citation check after the model | An answer without a valid citation is replaced with "not found". |
| PostgreSQL only | Documents, search and vectors stay consistent in one database. |
| Workspace filter in every query | One customer's documents are never used to answer another's question. |

## Run it

```bash
docker compose up --build
```

Open http://localhost:8080 and upload the files in `backend/evals/docs`.

It runs without any API key. In that mode answers are sentences quoted from the best passages, and search uses a simple local embedder that does not understand synonyms. For real use, copy `.env.example` to `.env` and set `ANTHROPIC_API_KEY` and `VOYAGE_API_KEY`. Re-upload documents after changing the embedder, because vectors from different embedders cannot be compared.

## Tests and evaluation

```bash
cd backend
pip install -e ".[dev]"
TEST_DATABASE_URL=postgresql://rag:rag@localhost:5432/rag pytest   # clears the documents table
python -m evals.run
```

The evaluation measures retrieval, answer accuracy, and whether the app declines questions it cannot answer. The golden set has 13 questions over three short documents, so it catches regressions but is not a benchmark. Tests cover the Claude and Voyage clients with stubbed HTTP responses, not live calls.

## Limits

- Scanned PDFs need OCR first.
- A valid citation shows where an answer came from. It does not prove that the model read the passage correctly.
- API keys map to workspaces through configuration. A production system needs user accounts, key rotation and rate limits.

## Stack

Python, FastAPI, PostgreSQL, pgvector, Claude API, React, TypeScript, Docker, GitHub Actions
