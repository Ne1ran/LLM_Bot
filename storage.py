"""Асинхронное сохранение истории диалога в SQLite.

Каждое сообщение пользователя записывается отдельной строкой:
идентификатор сессии, логин, исходный текст, ответ модели и время.
Несколько сообщений одной сессии хранятся независимо и читаются по ``session_id``.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import List, Optional

import aiosqlite

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS dialog_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    username TEXT NOT NULL,
    user_message TEXT NOT NULL,
    bot_response TEXT NOT NULL,
    created_at TEXT NOT NULL
)
"""

CREATE_INDEX_SQL = """
CREATE INDEX IF NOT EXISTS idx_dialog_history_session
ON dialog_history (session_id, id)
"""


class DialogStorage:
    """Асинхронный доступ к таблице истории диалогов."""

    def __init__(self, db_path: str) -> None:
        """Создаёт хранилище, но ещё не открывает соединение.

        Args:
            db_path: Путь к файлу SQLite.
        """
        self._db_path = db_path
        self._connection: Optional[aiosqlite.Connection] = None
        self._lock = asyncio.Lock()

    async def connect(self) -> None:
        """Открывает базу и создаёт таблицу, если её ещё нет."""
        self._connection = await aiosqlite.connect(self._db_path)
        self._connection.row_factory = aiosqlite.Row
        await self._connection.execute(CREATE_TABLE_SQL)
        await self._connection.execute(CREATE_INDEX_SQL)
        await self._connection.commit()

    async def close(self) -> None:
        """Закрывает соединение с базой."""
        if self._connection is not None:
            await self._connection.close()
            self._connection = None

    def _require_connection(self) -> aiosqlite.Connection:
        """Возвращает открытое соединение или сообщает, что база не готова."""
        if self._connection is None:
            raise RuntimeError("База данных ещё не открыта. Сначала вызовите connect().")
        return self._connection

    async def save_message(
        self,
        session_id: str,
        username: str,
        user_message: str,
        bot_response: str,
        created_at: Optional[str] = None,
    ) -> None:
        """Сохраняет одну пару «сообщение пользователя — ответ».

        Args:
            session_id: Идентификатор текущей сессии.
            username: Логин пользователя.
            user_message: Исходный текст клиента.
            bot_response: Ответ модели или понятное сообщение об ошибке.
            created_at: Метка времени в ISO-формате. Если не передана, берётся текущее UTC-время.
        """
        timestamp = created_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
        connection = self._require_connection()
        async with self._lock:
            await connection.execute(
                """
                INSERT INTO dialog_history (
                    session_id, username, user_message, bot_response, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (session_id, username, user_message, bot_response, timestamp),
            )
            await connection.commit()

    async def get_session_history(self, session_id: str) -> List[dict]:
        """Возвращает историю одной сессии в порядке записи.

        Args:
            session_id: Идентификатор сессии.

        Returns:
            Список словарей с полями таблицы ``dialog_history``.
        """
        connection = self._require_connection()
        async with self._lock:
            cursor = await connection.execute(
                """
                SELECT id, session_id, username, user_message, bot_response, created_at
                FROM dialog_history
                WHERE session_id = ?
                ORDER BY id ASC
                """,
                (session_id,),
            )
            rows = await cursor.fetchall()
        return [dict(row) for row in rows]

    async def count_session_messages(self, session_id: str) -> int:
        """Считает число сохранённых сообщений сессии.

        Args:
            session_id: Идентификатор сессии.

        Returns:
            Количество записей.
        """
        connection = self._require_connection()
        async with self._lock:
            cursor = await connection.execute(
                "SELECT COUNT(*) AS total FROM dialog_history WHERE session_id = ?",
                (session_id,),
            )
            row = await cursor.fetchone()
        return int(row["total"] if row is not None else 0)
