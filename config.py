"""Настройки учебного LLM-сервиса.

Модуль читает параметры из переменных окружения и файла ``.env``.
Ключ GigaChat хранится только в окружении и не попадает в исходный код.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Корень проекта: рядом с этим файлом лежат сервер, клиент и база.
BASE_DIR = Path(__file__).resolve().parent

# Подхватываем локальный .env, если он уже создан.
load_dotenv(BASE_DIR / ".env")


def _env_bool(name: str, default: bool) -> bool:
    """Преобразует строковое значение окружения в булево.

    Args:
        name: Имя переменной окружения.
        default: Значение, если переменная не задана.

    Returns:
        True для значений ``1``, ``true``, ``yes``, ``on``; иначе False.
    """
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


# Сетевые параметры TCP-сервера.
HOST: str = os.getenv("HOST", "127.0.0.1")
PORT: int = int(os.getenv("PORT", "8888"))

# Файл SQLite с историей диалогов.
DB_PATH: str = os.getenv("DB_PATH", str(BASE_DIR / "chat.db"))

# Параметры GigaChat. Пустой ключ включает локальную заглушку.
GIGACHAT_CREDENTIALS: str = os.getenv("GIGACHAT_CREDENTIALS", "").strip()
GIGACHAT_SCOPE: str = os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_PERS")
GIGACHAT_MODEL: str = os.getenv("GIGACHAT_MODEL", "GigaChat-2")
GIGACHAT_BASE_URL: str = os.getenv("GIGACHAT_BASE_URL", "https://api.giga.chat/v1")
GIGACHAT_AUTH_URL: str = os.getenv(
    "GIGACHAT_AUTH_URL",
    "https://ngw.devices.sberbank.ru:9443/api/v2/oauth",
)
GIGACHAT_TIMEOUT: float = float(os.getenv("GIGACHAT_TIMEOUT", "30"))
GIGACHAT_VERIFY_SSL_CERTS: bool = _env_bool("GIGACHAT_VERIFY_SSL_CERTS", False)

# Режим LLM: auto (ключ есть — GigaChat, иначе заглушка), mock или gigachat.
LLM_MODE: str = os.getenv("LLM_MODE", "auto").strip().lower()

# Ограничения протокола, чтобы пустые и слишком длинные строки не ломали сервер.
MAX_LOGIN_LENGTH: int = 32
MAX_MESSAGE_LENGTH: int = 4000
