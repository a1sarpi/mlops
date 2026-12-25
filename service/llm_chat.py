"""
llm_chat.py — RAG-поиск квартир по описаниям объявлений.

Документы и их эмбеддинги готовит extract_descriptions.py: описания лежат
в таблице listing_descriptions, векторы — в индексе sqlite-vec
(service/vector_store.py) той же SQLite-базы. Поэтому сервису не нужно
строить индекс в памяти: на каждый запрос он считает эмбеддинг вопроса
и делает KNN-поиск по уже наполненной базе.

Всё общение с Ollama инкапсулировано здесь, Flask-слой в app.py
лишь вызывает ask().
"""

import logging
import os
import threading
from typing import Any

from haystack import Document, Pipeline
from haystack.components.builders import ChatPromptBuilder
from haystack.dataclasses import ChatMessage
from haystack_integrations.components.generators.ollama import OllamaChatGenerator

try:
    from . import vector_store
except ImportError:
    import vector_store

logger = logging.getLogger(__name__)

DEFAULT_DB_PATH = vector_store.DEFAULT_DB_PATH
DEFAULT_OLLAMA_URL = vector_store.DEFAULT_OLLAMA_URL
DEFAULT_EMBED_MODEL = vector_store.DEFAULT_EMBED_MODEL
DEFAULT_LLM_MODEL = "qwen3.8:latest"
DEFAULT_TOP_K = vector_store.DEFAULT_TOP_K

PROMPT_TEMPLATE = [
    ChatMessage.from_system(
        "Ты — ассистент по подбору квартир. Отвечай по-русски, кратко и по делу, "
        "опираясь ТОЛЬКО на фрагменты объявлений из контекста. "
        "Если подходящих квартир в контексте нет — честно скажи об этом. "
        "Указывай адрес, площадь, комнаты, этаж и цену найденных вариантов."
    ),
    ChatMessage.from_user(
        "Контекст (объявления domclick):\n"
        "{% for document in documents %}"
        "---\n{{ document.content }}\n"
        "{% endfor %}"
        "---\n"
        "Запрос пользователя: {{ question }}\n"
        "Ответ:"
    ),
]


class ChatError(RuntimeError):
    """Ошибка RAG-чата, текст которой можно показать пользователю."""


def _config() -> dict[str, Any]:
    try:
        top_k = int(os.getenv("RAG_TOP_K", DEFAULT_TOP_K))
    except ValueError:
        top_k = DEFAULT_TOP_K
    return {
        "db_path": os.getenv("LISTINGS_DB_PATH", DEFAULT_DB_PATH),
        "ollama_url": os.getenv("OLLAMA_URL", DEFAULT_OLLAMA_URL),
        "embed_model": os.getenv("OLLAMA_EMBED_MODEL", DEFAULT_EMBED_MODEL),
        "llm_model": os.getenv("OLLAMA_LLM_MODEL", DEFAULT_LLM_MODEL),
        "top_k": top_k,
    }


def _build_generation_pipeline(cfg: dict[str, Any]) -> Pipeline:
    """Пайплайн Haystack: подстановка найденных документов в промпт и вызов LLM."""
    pipeline = Pipeline()
    pipeline.add_component(
        "prompt",
        ChatPromptBuilder(template=PROMPT_TEMPLATE, required_variables=["question", "documents"]),
    )
    pipeline.add_component(
        "llm",
        OllamaChatGenerator(
            model=cfg["llm_model"],
            url=cfg["ollama_url"],
            generation_kwargs={"temperature": 0.2},
        ),
    )
    pipeline.connect("prompt.prompt", "llm.messages")
    return pipeline


class _RagEngine:
    """Ленивое подключение к наполненному векторному индексу в SQLite."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._search_lock = threading.Lock()
        self._conn: Any = None
        self._pipeline: Pipeline | None = None
        self._index_info: dict[str, Any] = {}
        self._top_k = DEFAULT_TOP_K

    def _ensure_ready(self) -> Pipeline:
        with self._lock:
            if self._pipeline is not None and self._conn is not None:
                return self._pipeline

            cfg = _config()
            self._top_k = max(1, min(cfg["top_k"], 20))
            try:
                conn = vector_store.connect(cfg["db_path"])
            except vector_store.VectorStoreError as exc:
                raise ChatError(str(exc)) from exc

            try:
                info = vector_store.stats(conn)
            except Exception:
                conn.close()
                raise

            if info["documents"] == 0:
                conn.close()
                raise ChatError(
                    f"В базе '{cfg['db_path']}' нет эмбеддингов описаний. "
                    "Выполните: python extract_descriptions.py"
                )
            if info["model"] and info["model"] != cfg["embed_model"]:
                conn.close()
                raise ChatError(
                    f"Индекс построен моделью эмбеддингов '{info['model']}', "
                    f"а в настройках указана '{cfg['embed_model']}'. "
                    "Пересоберите индекс: python extract_descriptions.py"
                )

            self._conn = conn
            self._index_info = info
            self._pipeline = _build_generation_pipeline(cfg)
            logger.info(
                "RAG-индекс открыт: %s, документов %d, модель эмбеддингов '%s'",
                cfg["db_path"],
                info["documents"],
                info["model"],
            )
            return self._pipeline

    def ask(self, question: str) -> dict[str, Any]:
        question = (question or "").strip()
        if not question:
            raise ChatError("Пустой запрос.")

        cfg = _config()
        pipeline = self._ensure_ready()

        try:
            vectors = vector_store.embed_texts(
                [question], model=cfg["embed_model"], ollama_url=cfg["ollama_url"]
            )
            with self._search_lock:
                rows = vector_store.search(self._conn, vectors[0], self._top_k)
        except vector_store.VectorStoreError as exc:
            raise ChatError(str(exc)) from exc

        logger.info(
            "RAG-поиск: вопрос=%r, top_k=%d, найдено=%d, ближайшие=%s",
            question,
            self._top_k,
            len(rows),
            [(row["id"], round(float(row["distance"]), 4)) for row in rows[:5]],
        )
        if not rows:
            raise ChatError("По запросу не нашлось объявлений в векторном индексе.")

        documents = [self._to_document(row) for row in rows]
        try:
            result = pipeline.run({"prompt": {"question": question, "documents": documents}})
        except Exception as exc:
            raise ChatError(
                f"Ошибка обращения к Ollama: {exc}. "
                "Проверьте, что сервер Ollama доступен и модели загружены."
            ) from exc

        replies = result["llm"]["replies"]
        answer = replies[0].text if replies else ""
        logger.info("RAG-ответ получен: %d символов, документов %d", len(answer), len(documents))

        return {
            "answer": answer,
            "documents": [self._serialize_document(doc) for doc in documents],
        }

    def refresh(self) -> int:
        """Переоткрывает базу, чтобы подхватить индекс, обновлённый extract_descriptions.py."""
        with self._search_lock, self._lock:
            if self._conn is not None:
                self._conn.close()
            self._conn = None
            self._pipeline = None
            self._index_info = {}
        self._ensure_ready()
        return self.documents_count

    @property
    def documents_count(self) -> int:
        return int(self._index_info.get("documents", 0))

    @staticmethod
    def _to_document(row: dict) -> Document:
        meta = {
            "id": row.get("id"),
            "url": row.get("url"),
            "description": row.get("description"),
            "rooms": row.get("rooms"),
            "area": row.get("area"),
            "floor": row.get("floor"),
            "total_floors": row.get("total_floors"),
            "price": row.get("price"),
            "address": row.get("address"),
            "metro": row.get("metro"),
            "source_file": row.get("source_file"),
        }
        return Document(
            content=vector_store.build_content(row),
            meta=meta,
            score=1.0 - float(row.get("distance") or 0.0),
        )

    @staticmethod
    def _serialize_document(document: Document) -> dict[str, Any]:
        meta = document.meta or {}
        return {
            "id": meta.get("id"),
            "url": meta.get("url"),
            "address": meta.get("address"),
            "metro": meta.get("metro"),
            "rooms": meta.get("rooms"),
            "area": meta.get("area"),
            "floor": meta.get("floor"),
            "total_floors": meta.get("total_floors"),
            "price": meta.get("price"),
            "description": (meta.get("description") or "").strip(),
            "score": document.score,
        }


_engine = _RagEngine()


def ask(question: str) -> dict[str, Any]:
    """Задаёт вопрос RAG-ассистенту и возвращает ответ + найденные объявления."""
    return _engine.ask(question)


def refresh_index() -> int:
    """Переоткрывает векторный индекс, возвращает число документов в нём."""
    return _engine.refresh()
