"""Аутентификация и управление активными сессиями.

Пароль в учебном задании не используется: клиент передаёт только логин.
Один логин может принадлежать лишь одной активной сессии. После отключения
клиента логин освобождается и его можно использовать снова.
"""

from __future__ import annotations

import asyncio
import re
import uuid
from dataclasses import dataclass, field
from typing import Dict, List

import config

# Логин: буквы, цифры, точка, дефис и подчёркивание.
_LOGIN_PATTERN = re.compile(r"^[A-Za-zА-Яа-яЁё0-9._-]+$")


class AuthError(Exception):
    """Ошибка входа: пустой, некорректный или уже занятый логин."""


@dataclass
class Session:
    """Активная пользовательская сессия.

    Attributes:
        session_id: Уникальный идентификатор сессии.
        username: Логин пользователя.
        llm_history: Успешные реплики текущей сессии для контекста модели.
    """

    session_id: str
    username: str
    llm_history: List[dict] = field(default_factory=list)


def normalize_login(raw_login: str) -> str:
    """Проверяет и нормализует логин.

    Args:
        raw_login: Строка, которую прислал клиент.

    Returns:
        Логин без крайних пробелов.

    Raises:
        AuthError: Если логин пустой, слишком длинный или содержит запрещённые символы.
    """
    username = (raw_login or "").strip()
    if not username:
        raise AuthError("логин не должен быть пустым")
    if len(username) > config.MAX_LOGIN_LENGTH:
        raise AuthError(f"логин длиннее {config.MAX_LOGIN_LENGTH} символов")
    if not _LOGIN_PATTERN.fullmatch(username):
        raise AuthError("логин может содержать только буквы, цифры, точку, дефис и подчёркивание")
    return username


class SessionManager:
    """Потокобезопасное для asyncio хранилище активных сессий."""

    def __init__(self) -> None:
        # Ключ словаря — логин: так быстро проверяется уникальность.
        self._sessions_by_username: Dict[str, Session] = {}
        self._lock = asyncio.Lock()

    async def create_session(self, raw_login: str) -> Session:
        """Создаёт уникальную сессию для свободного логина.

        Args:
            raw_login: Логин, введённый клиентом.

        Returns:
            Новая активная сессия.

        Raises:
            AuthError: Если логин некорректен или уже занят другим подключением.
        """
        username = normalize_login(raw_login)
        async with self._lock:
            if username in self._sessions_by_username:
                raise AuthError("логин уже используется")
            session = Session(session_id=str(uuid.uuid4()), username=username)
            self._sessions_by_username[username] = session
            return session

    async def release_session(self, session: Session | None) -> None:
        """Освобождает логин после завершения сессии.

        Args:
            session: Сессия, которую нужно закрыть. ``None`` игнорируется.
        """
        if session is None:
            return
        async with self._lock:
            current = self._sessions_by_username.get(session.username)
            # Удаляем запись только если это та же самая сессия.
            if current is not None and current.session_id == session.session_id:
                del self._sessions_by_username[session.username]

    async def is_login_taken(self, username: str) -> bool:
        """Проверяет, занят ли логин активной сессией.

        Args:
            username: Уже нормализованный логин.

        Returns:
            True, если логин сейчас используется.
        """
        async with self._lock:
            return username in self._sessions_by_username
