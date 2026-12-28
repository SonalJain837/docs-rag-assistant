from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

SCHEMA = Path(__file__).with_name("schema.sql")


def create_pool(database_url: str) -> ConnectionPool:
    # The vector extension must exist before connections can register its type.
    with psycopg.connect(database_url, autocommit=True) as connection:
        connection.execute(SCHEMA.read_text())
    return ConnectionPool(
        database_url,
        min_size=1,
        max_size=10,
        kwargs={"row_factory": dict_row},
        configure=_configure,
        open=True,
    )


def _configure(connection: psycopg.Connection) -> None:
    register_vector(connection)
    # Keeps scanning the index when a workspace filter discards near neighbours.
    connection.execute("SET hnsw.iterative_scan = strict_order")
    connection.commit()
