import hashlib
import io
import re
from dataclasses import dataclass

from psycopg_pool import ConnectionPool
from pypdf import PdfReader
from pypdf.errors import PyPdfError

from .embeddings import Embedder

HEADING = re.compile(r"^#{1,6}\s+(.+)$")
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
SUPPORTED = (".pdf", ".md", ".txt")


class UnreadableDocument(ValueError):
    pass


@dataclass(frozen=True)
class Chunk:
    content: str
    heading: str
    page: int | None


def extract_pages(name: str, data: bytes) -> list[tuple[int | None, str]]:
    lowered = name.lower()
    if not lowered.endswith(SUPPORTED):
        raise UnreadableDocument(f"Supported file types: {', '.join(SUPPORTED)}")
    if lowered.endswith(".pdf"):
        try:
            pages = PdfReader(io.BytesIO(data)).pages
            return [(i, page.extract_text() or "") for i, page in enumerate(pages, start=1)]
        except (PyPdfError, ValueError, KeyError) as error:
            raise UnreadableDocument("The PDF could not be read") from error
    try:
        return [(None, data.decode("utf-8-sig"))]
    except UnicodeDecodeError as error:
        raise UnreadableDocument("Text files must be UTF-8") from error


def split_pages(pages: list[tuple[int | None, str]], max_chars: int = 900) -> list[Chunk]:
    """Pack paragraphs into chunks that never cross a heading or a page."""
    chunks: list[Chunk] = []
    heading = ""
    for page, text in pages:
        section: list[str] = []
        for block in _blocks(text):
            match = HEADING.match(block)
            if match:
                chunks.extend(_pack(section, heading, page, max_chars))
                section = []
                heading = match.group(1).strip()
            else:
                section.append(block)
        chunks.extend(_pack(section, heading, page, max_chars))
    return chunks


def _pack(blocks: list[str], heading: str, page: int | None, max_chars: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    current = ""
    for piece in (piece for block in blocks for piece in _split_long(block, max_chars)):
        if current and len(current) + len(piece) + 2 > max_chars:
            chunks.append(Chunk(current, heading, page))
            current = piece
        else:
            current = f"{current}\n\n{piece}" if current else piece
    if current:
        chunks.append(Chunk(current, heading, page))
    return chunks


def _blocks(text: str) -> list[str]:
    blocks: list[str] = []
    for paragraph in re.split(r"\n\s*\n", text.replace("\x00", "")):
        lines: list[str] = []
        for line in paragraph.strip().splitlines():
            if HEADING.match(line):
                if lines:
                    blocks.append("\n".join(lines))
                    lines = []
                blocks.append(line)
            else:
                lines.append(line)
        if lines:
            blocks.append("\n".join(lines))
    return blocks


def _split_long(block: str, max_chars: int) -> list[str]:
    if len(block) <= max_chars:
        return [block]
    pieces: list[str] = []
    current = ""
    for sentence in SENTENCE_END.split(block):
        while len(sentence) > max_chars:
            if current:
                pieces.append(current)
                current = ""
            pieces.append(sentence[:max_chars])
            sentence = sentence[max_chars:]
        if current and len(current) + len(sentence) + 1 > max_chars:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return pieces


def ingest(
    pool: ConnectionPool, embedder: Embedder, workspace: str, name: str, data: bytes
) -> tuple[int, int, bool]:
    """Store a document. Returns (document id, chunk count, created)."""
    digest = hashlib.sha256(data).hexdigest()
    existing = _find(pool, workspace, digest)
    if existing:
        return existing["id"], existing["chunk_count"], False

    chunks = split_pages(extract_pages(name, data))
    if not chunks:
        raise UnreadableDocument("No text found. Scanned PDFs need OCR first")
    # Embedding may call a remote API, so it happens before the transaction opens.
    vectors = embedder.embed([f"{c.heading}\n{c.content}" for c in chunks], "document")

    with pool.connection() as connection, connection.cursor() as cursor:
        row = cursor.execute(
            """
            INSERT INTO documents (workspace, name, content_hash) VALUES (%s, %s, %s)
            ON CONFLICT (workspace, content_hash) DO NOTHING RETURNING id
            """,
            (workspace, name, digest),
        ).fetchone()
        if row:
            cursor.executemany(
                """
                INSERT INTO chunks
                    (document_id, workspace, position, page, heading, content, embedding)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                """,
                [
                    (row["id"], workspace, i, c.page, c.heading, c.content, vector)
                    for i, (c, vector) in enumerate(zip(chunks, vectors, strict=True))
                ],
            )
            return row["id"], len(chunks), True

    # A concurrent request stored the same file first.
    existing = _find(pool, workspace, digest)
    if existing is None:
        raise RuntimeError("Document disappeared during upload")
    return existing["id"], existing["chunk_count"], False


def _find(pool: ConnectionPool, workspace: str, digest: str) -> dict | None:
    with pool.connection() as connection:
        return connection.execute(
            """
            SELECT d.id, (SELECT count(*) FROM chunks c WHERE c.document_id = d.id) AS chunk_count
            FROM documents d WHERE d.workspace = %s AND d.content_hash = %s
            """,
            (workspace, digest),
        ).fetchone()
