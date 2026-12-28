import hmac
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Annotated

import anthropic
import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response, UploadFile
from pydantic import BaseModel, Field

from .answers import Answerer, ClaudeAnswerer, ExtractiveAnswerer
from .config import Settings, get_settings
from .db import create_pool
from .embeddings import Embedder, HashingEmbedder, VoyageEmbedder
from .ingest import UnreadableDocument, ingest
from .retrieval import search


class Document(BaseModel):
    id: int
    name: str
    chunk_count: int
    created_at: datetime


class UploadResult(BaseModel):
    id: int
    chunk_count: int
    created: bool


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)


class Source(BaseModel):
    number: int
    document: str
    heading: str
    page: int | None
    excerpt: str


class AnswerResponse(BaseModel):
    answer: str
    grounded: bool
    sources: list[Source]


def build_embedder(settings: Settings) -> Embedder:
    if settings.voyage_api_key:
        return VoyageEmbedder(settings.voyage_api_key, settings.voyage_model)
    return HashingEmbedder()


def build_answerer(settings: Settings) -> Answerer:
    if settings.anthropic_api_key:
        client = anthropic.Anthropic(api_key=settings.anthropic_api_key, timeout=30)
        return ClaudeAnswerer(client, settings.anthropic_model)
    return ExtractiveAnswerer()


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    workspaces = settings.workspace_by_key()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.pool = create_pool(settings.database_url)
        app.state.embedder = build_embedder(settings)
        app.state.answerer = build_answerer(settings)
        yield
        app.state.pool.close()

    app = FastAPI(title="Docs RAG Assistant", lifespan=lifespan)

    def workspace(x_api_key: Annotated[str, Header()] = "") -> str:
        for key, name in workspaces.items():
            if hmac.compare_digest(key.encode(), x_api_key.encode()):
                return name
        raise HTTPException(401, "Missing or invalid API key")

    Workspace = Annotated[str, Depends(workspace)]

    @app.get("/api/health")
    def health(request: Request) -> dict[str, str]:
        with request.app.state.pool.connection() as connection:
            connection.execute("SELECT 1")
        return {"status": "ok"}

    @app.get("/api/documents")
    def list_documents(request: Request, workspace: Workspace) -> list[Document]:
        with request.app.state.pool.connection() as connection:
            rows = connection.execute(
                """
                SELECT d.id, d.name, d.created_at, count(c.id) AS chunk_count
                FROM documents d LEFT JOIN chunks c ON c.document_id = d.id
                WHERE d.workspace = %s
                GROUP BY d.id ORDER BY d.created_at DESC, d.id DESC
                """,
                (workspace,),
            ).fetchall()
        return [Document(**row) for row in rows]

    @app.post("/api/documents", status_code=201)
    def upload(
        request: Request, response: Response, workspace: Workspace, file: UploadFile
    ) -> UploadResult:
        data = file.file.read(settings.max_upload_bytes + 1)
        if len(data) > settings.max_upload_bytes:
            raise HTTPException(413, "File is too large")
        try:
            document_id, chunk_count, created = ingest(
                request.app.state.pool,
                request.app.state.embedder,
                workspace,
                file.filename or "untitled",
                data,
            )
        except UnreadableDocument as error:
            raise HTTPException(422, str(error)) from error
        except httpx.HTTPError as error:
            raise HTTPException(502, "The embedding service is unavailable") from error
        if not created:
            response.status_code = 200
        return UploadResult(id=document_id, chunk_count=chunk_count, created=created)

    @app.delete("/api/documents/{document_id}", status_code=204)
    def delete(request: Request, workspace: Workspace, document_id: int) -> None:
        with request.app.state.pool.connection() as connection:
            deleted = connection.execute(
                "DELETE FROM documents WHERE id = %s AND workspace = %s", (document_id, workspace)
            ).rowcount
        if not deleted:
            raise HTTPException(404, "Document not found")

    @app.post("/api/ask")
    def ask(request: Request, workspace: Workspace, body: Question) -> AnswerResponse:
        state = request.app.state
        try:
            passages = search(
                state.pool,
                state.embedder,
                workspace,
                body.question,
                candidates=settings.candidate_limit,
                limit=settings.context_limit,
                min_coverage=settings.min_term_coverage,
            )
            answer = state.answerer.answer(body.question, passages)
        except (anthropic.APIError, httpx.HTTPError) as error:
            raise HTTPException(502, "The AI service is unavailable") from error
        return AnswerResponse(
            answer=answer.text,
            grounded=answer.grounded,
            sources=[
                Source(
                    number=number,
                    document=passages[number - 1].document,
                    heading=passages[number - 1].heading,
                    page=passages[number - 1].page,
                    excerpt=passages[number - 1].content,
                )
                for number in answer.cited
            ],
        )

    return app
