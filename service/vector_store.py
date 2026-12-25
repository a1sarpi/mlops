"""
vector_store.py — лёгкое векторное хранилище эмбеддингов описаний объявлений.

Эмбеддинги считаются заранее (extract_descriptions.py) и складываются в ту же
SQLite-базу, что и таблица listing_descriptions, через расширение sqlite-vec.
Сервис при запросе ищет ближайшие объявления KNN-запросом в этой базе,
а не строит индекс в памяти при старте.
"""

from __future__ import annotations

import hashlib
import logging
import os
import sqlite3
from datetime import datetime
from typing import Any, Iterable, Sequence

import sqlite_vec

logger = logging.getLogger(__name__)

DEFAULT_DB_PATH = "features/listings.db"
DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_EMBED_MODEL = "nomic-embed-text"
DEFAULT_TOP_K = 5

EMBEDDINGS_TABLE = "listing_embeddings"
STATE_TABLE = "listing_embedding_state"
META_TABLE = "listing_index_meta"

_EMBED_MODEL_KEY = "embed_model"
_EMBED_DIM_KEY = "embed_dim"


class VectorStoreError(RuntimeError):
    """Ошибка векторного хранилища с текстом, понятным пользователю."""


def build_content(row: Any) -> str:
    """Собирает текст документа для эмбеддинга и контекста RAG из строки объявления."""
    return (
        f"Адрес: {row['address'] or 'не указан'}. "
        f"Метро: {row['metro'] or 'не указано'}. "
        f"Комнат: {row['rooms'] if row['rooms'] is not None else '?'}. "
        f"Площадь: {row['area'] if row['area'] is not None else '?'} м². "
        f"Этаж: {row['floor'] if row['floor'] is not None else '?'}/"
        f"{row['total_floors'] if row['total_floors'] is not None else '?'}. "
        f"Цена: {row['price'] if row['price'] is not None else '?'} руб.\n"
        f"{row['description']}"
    )


def connect(db_path: str) -> sqlite3.Connection:
    """Открывает SQLite-базу и загружает расширение sqlite-vec."""
    if not os.path.exists(db_path):
        raise VectorStoreError(
            f"База '{db_path}' не найдена. Сначала выполните: python extract_descriptions.py"
        )

    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)
    except (AttributeError, sqlite3.OperationalError) as exc:
        conn.close()
        raise VectorStoreError(
            "Не удалось загрузить расширение sqlite-vec. "
            "Убедитесь, что установлен пакет 'sqlite-vec' (pip install -r requirements.txt) "
            "и сборка Python поддерживает загрузку расширений SQLite."
        ) from exc
    return conn


def embed_texts(
    texts: Sequence[str],
    *,
    model: str,
    ollama_url: str | None = None,
    batch_size: int = 32,
) -> list[list[float]]:
    """Считает эмбеддинги текстов через Ollama батчами."""
    texts = list(texts)
    if not texts:
        return []

    from ollama import Client

    client = Client(host=ollama_url) if ollama_url else Client()
    vectors: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        try:
            response = client.embed(model=model, input=batch)
        except Exception as exc:
            raise VectorStoreError(
                f"Не удалось получить эмбеддинги от Ollama (модель '{model}'): {exc}. "
                "Проверьте, что Ollama запущена (`ollama serve`) и модель загружена "
                f"(`ollama pull {model}`)."
            ) from exc

        embeddings = getattr(response, "embeddings", None)
        if embeddings is None:
            embeddings = response["embeddings"]
        if len(embeddings) != len(batch):
            raise VectorStoreError(
                f"Ollama вернула {len(embeddings)} эмбеддингов вместо {len(batch)}."
            )
        vectors.extend([list(map(float, vector)) for vector in embeddings])

    dimensions = {len(vector) for vector in vectors}
    if len(dimensions) != 1:
        raise VectorStoreError(f"Эмбеддинги разной размерности: {sorted(dimensions)}.")
    return vectors


def index_documents(
    conn: sqlite3.Connection,
    documents: Iterable[dict[str, Any]],
    *,
    model: str,
    ollama_url: str | None = None,
    batch_size: int = 32,
) -> dict[str, Any]:
    """
    Досчитывает эмбеддинги для новых/изменённых документов и удаляет устаревшие.

    Документы, чей текст и модель эмбеддингов не изменились, повторно не векторизуются.
    Возвращает статистику: indexed, skipped, removed, total, model, dim.
    """
    docs = [(str(item["id"]), str(item["text"])) for item in documents]
    if not docs:
        raise VectorStoreError("Нет документов для индексации.")

    _ensure_state_table(conn)
    doc_ids = {doc_id for doc_id, _ in docs}
    hashes = {doc_id: _content_hash(text) for doc_id, text in docs}

    meta = _read_meta(conn)
    same_index = meta.get(_EMBED_MODEL_KEY) == model and bool(meta.get(_EMBED_DIM_KEY))
    dim = int(meta[_EMBED_DIM_KEY]) if same_index else None
    states = _read_states(conn) if same_index else {}

    pending = [
        (doc_id, text)
        for doc_id, text in docs
        if states.get(doc_id) != (hashes[doc_id], model)
    ]

    removed = 0
    if same_index:
        removed = _delete_ids(conn, [doc_id for doc_id in states if doc_id not in doc_ids])

    indexed = 0
    if pending:
        embeddings = embed_texts(
            [text for _, text in pending],
            model=model,
            ollama_url=ollama_url,
            batch_size=batch_size,
        )
        if dim is None:
            dim = len(embeddings[0])
        if any(len(vector) != dim for vector in embeddings):
            raise VectorStoreError("Размерность эмбеддингов не совпадает с размерностью индекса.")

        if not same_index:
            logger.info("Пересоздаю индекс: модель '%s', размерность %d", model, dim)
            _reset_index(conn, model, dim)

        _delete_ids(conn, [doc_id for doc_id, _ in pending])
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        rows_to_insert = []
        for (doc_id, _), vector in zip(pending, embeddings, strict=True):
            rows_to_insert.append((doc_id, sqlite_vec.serialize_float32(vector)))
        conn.executemany(
            f"INSERT INTO {EMBEDDINGS_TABLE} (listing_id, embedding) VALUES (?, ?)",
            rows_to_insert,
        )
        conn.executemany(
            f"""
            INSERT INTO {STATE_TABLE} (listing_id, content_hash, embed_model, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(listing_id) DO UPDATE SET
                content_hash = excluded.content_hash,
                embed_model = excluded.embed_model,
                updated_at = excluded.updated_at
            """,
            [(doc_id, hashes[doc_id], model, now) for doc_id, _ in pending],
        )
        conn.commit()
        indexed = len(pending)

    result = {
        "indexed": indexed,
        "skipped": len(docs) - indexed,
        "removed": removed,
        "total": len(docs),
        "model": model,
        "dim": dim,
    }
    logger.info(
        "Векторный индекс обновлён: +%d, без изменений %d, удалено %d, всего %d (модель %s)",
        result["indexed"],
        result["skipped"],
        result["removed"],
        result["total"],
        result["model"],
    )
    return result


def search(conn: sqlite3.Connection, query_vector: Sequence[float], top_k: int = DEFAULT_TOP_K) -> list[dict]:
    """Ищет top_k ближайших объявлений KNN-запросом в sqlite-vec."""
    if not _table_exists(conn, EMBEDDINGS_TABLE):
        raise VectorStoreError(
            "Векторный индекс не построен. Выполните: python extract_descriptions.py"
        )

    meta = _read_meta(conn)
    expected_dim = meta.get(_EMBED_DIM_KEY)
    if expected_dim and len(query_vector) != int(expected_dim):
        raise VectorStoreError(
            f"Размерность запроса ({len(query_vector)}) не совпадает с индексом ({expected_dim}). "
            "Проверьте OLLAMA_EMBED_MODEL и пересоберите индекс: python extract_descriptions.py"
        )

    rows = conn.execute(
        f"""
        SELECT hits.listing_id AS id,
               hits.distance AS distance,
               d.url, d.description, d.rooms, d.area, d.floor, d.total_floors,
               d.price, d.address, d.metro, d.source_file
        FROM (
            SELECT listing_id, distance
            FROM {EMBEDDINGS_TABLE}
            WHERE embedding MATCH ? AND k = ?
        ) AS hits
        JOIN listing_descriptions AS d ON d.id = hits.listing_id
        ORDER BY hits.distance
        """,
        (sqlite_vec.serialize_float32(list(query_vector)), int(top_k)),
    ).fetchall()
    return [dict(row) for row in rows]


def stats(conn: sqlite3.Connection) -> dict[str, Any]:
    """Возвращает состояние индекса: число документов, модель и размерность эмбеддингов."""
    meta = _read_meta(conn)
    count = 0
    if _table_exists(conn, STATE_TABLE):
        count = conn.execute(f"SELECT COUNT(*) FROM {STATE_TABLE}").fetchone()[0]
    elif _table_exists(conn, EMBEDDINGS_TABLE):
        count = conn.execute(f"SELECT COUNT(*) FROM {EMBEDDINGS_TABLE}").fetchone()[0]
    dim = meta.get(_EMBED_DIM_KEY)
    return {
        "documents": int(count),
        "model": meta.get(_EMBED_MODEL_KEY),
        "dim": int(dim) if dim else None,
    }


def _content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)
    ).fetchone()
    return row is not None


def _ensure_state_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {STATE_TABLE} (
            listing_id TEXT PRIMARY KEY,
            content_hash TEXT NOT NULL,
            embed_model TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        f"CREATE TABLE IF NOT EXISTS {META_TABLE} (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
    )
    conn.commit()


def _read_meta(conn: sqlite3.Connection) -> dict[str, str]:
    if not _table_exists(conn, META_TABLE):
        return {}
    return {key: value for key, value in conn.execute(f"SELECT key, value FROM {META_TABLE}")}


def _write_meta(conn: sqlite3.Connection, model: str, dim: int) -> None:
    conn.executemany(
        f"INSERT OR REPLACE INTO {META_TABLE} (key, value) VALUES (?, ?)",
        [(_EMBED_MODEL_KEY, model), (_EMBED_DIM_KEY, str(dim))],
    )


def _read_states(conn: sqlite3.Connection) -> dict[str, tuple[str, str]]:
    if not _table_exists(conn, STATE_TABLE):
        return {}
    return {
        listing_id: (content_hash, embed_model)
        for listing_id, content_hash, embed_model in conn.execute(
            f"SELECT listing_id, content_hash, embed_model FROM {STATE_TABLE}"
        )
    }


def _reset_index(conn: sqlite3.Connection, model: str, dim: int) -> None:
    conn.execute(f"DROP TABLE IF EXISTS {EMBEDDINGS_TABLE}")
    conn.execute(f"CREATE VIRTUAL TABLE {EMBEDDINGS_TABLE} USING vec0("
                 f"listing_id TEXT PRIMARY KEY, embedding float[{dim}] distance_metric=cosine)")
    conn.execute(f"DELETE FROM {STATE_TABLE}")
    _write_meta(conn, model, dim)
    conn.commit()


def _delete_ids(conn: sqlite3.Connection, ids: Sequence[str], chunk_size: int = 500) -> int:
    ids = list(ids)
    for start in range(0, len(ids), chunk_size):
        chunk = ids[start:start + chunk_size]
        placeholders = ",".join("?" for _ in chunk)
        conn.execute(f"DELETE FROM {EMBEDDINGS_TABLE} WHERE listing_id IN ({placeholders})", chunk)
        conn.execute(f"DELETE FROM {STATE_TABLE} WHERE listing_id IN ({placeholders})", chunk)
    if ids:
        conn.commit()
    return len(ids)
