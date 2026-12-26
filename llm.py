"""Асинхронное обращение к LLM и локальная заглушка.

Если ключ GigaChat задан, модуль получает OAuth-токен через ``aiohttp``
и отправляет историю диалога в модель через асинхронный клиент ``gigachat``.
Если ключа нет, используется заглушка: так сервер можно проверить без API.
Ошибки сети, таймаута и неуспешного статуса превращаются в понятный текст.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from typing import Iterable, List, Optional, Protocol

import aiohttp
from gigachat import GigaChat
from gigachat.exceptions import (
    AuthenticationError,
    BadRequestError,
    ForbiddenError,
    GigaChatException,
    RateLimitError,
    ResponseError,
    ServerError,
)
from gigachat.models.chat_completions import ChatCompletionRequest, ChatMessage

import config

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "Ты дружелюбный учебный ассистент. Отвечай кратко и по делу на русском языке."
)


class LLMError(Exception):
    """Ошибка вызова модели с текстом, который можно показать пользователю."""

    def __init__(self, user_message: str) -> None:
        super().__init__(user_message)
        self.user_message = user_message


class LLMClient(Protocol):
    """Общий интерфейс реального клиента и заглушки."""

    async def ask(self, messages: List[dict]) -> str:
        """Возвращает текст ответа модели на историю сообщений."""


def build_chat_messages(history: Iterable[dict], user_message: str) -> List[dict]:
    """Собирает контекст для модели: системная роль, история сессии и новый вопрос.

    Args:
        history: Успешные реплики текущей сессии в формате ``role``/``content``.
        user_message: Новое сообщение пользователя.

    Returns:
        Список сообщений для LLM.
    """
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(history)
    messages.append({"role": "user", "content": user_message})
    return messages


def extract_response_text(response: object) -> str:
    """Достаёт текст из ответа GigaChat.

    Args:
        response: Объект ``ChatCompletionResponse``.

    Returns:
        Склеенный текст первого содержательного сообщения.

    Raises:
        LLMError: Если модель вернула пустой ответ.
    """
    messages = getattr(response, "messages", None) or []
    texts: List[str] = []
    for message in messages:
        for part in getattr(message, "content", None) or []:
            text = getattr(part, "text", None)
            if text:
                texts.append(text)
        if texts:
            break
    answer = "".join(texts).strip()
    if not answer:
        raise LLMError("Модель вернула пустой ответ. Попробуйте сформулировать вопрос иначе.")
    return answer


def map_llm_exception(exc: BaseException) -> LLMError:
    """Преобразует исключение API в понятное сообщение для клиента.

    Args:
        exc: Исходная ошибка сети или SDK.

    Returns:
        ``LLMError`` с пользовательским текстом.
    """
    if isinstance(exc, LLMError):
        return exc
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError, aiohttp.ServerTimeoutError)):
        return LLMError("Превышено время ожидания ответа модели. Попробуйте ещё раз.")
    if isinstance(exc, AuthenticationError):
        return LLMError("Не удалось авторизоваться в GigaChat. Проверьте ключ в файле .env.")
    if isinstance(exc, RateLimitError):
        return LLMError("Слишком много запросов к модели. Подождите немного и повторите.")
    if isinstance(exc, (ForbiddenError, BadRequestError)):
        return LLMError("Модель отклонила запрос. Проверьте настройки API и повторите попытку.")
    if isinstance(exc, ServerError):
        return LLMError("Сервис модели временно недоступен. Попробуйте позже.")
    if isinstance(exc, ResponseError):
        return LLMError(
            f"Модель вернула ошибку со статусом {exc.status_code}. Попробуйте позже."
        )
    if isinstance(exc, aiohttp.ClientError):
        return LLMError("Нет связи с сервисом модели. Проверьте сеть и повторите попытку.")
    if isinstance(exc, GigaChatException):
        return LLMError("Не удалось получить ответ модели. Попробуйте позже.")
    return LLMError("Не удалось получить ответ модели. Попробуйте позже.")


class MockLLMClient:
    """Локальная заглушка на время, пока нет ключа GigaChat."""

    async def ask(self, messages: List[dict]) -> str:
        """Возвращает учебный ответ без обращения к внешнему API.

        Args:
            messages: История диалога, последнее сообщение — текущий вопрос.

        Returns:
            Текст заглушки.
        """
        user_messages = [item["content"] for item in messages if item.get("role") == "user"]
        last_message = user_messages[-1] if user_messages else ""
        history_size = max(len(user_messages) - 1, 0)
        return (
            f"Заглушка LLM: я получил сообщение «{last_message}». "
            f"Учтённых предыдущих вопросов в этой сессии: {history_size}. "
            "Чтобы получать ответы GigaChat, добавьте GIGACHAT_CREDENTIALS в файл .env."
        )


class GigaChatLLMClient:
    """Асинхронный клиент GigaChat: токен через aiohttp, ответ через SDK."""

    def __init__(
        self,
        credentials: str,
        *,
        model: str = config.GIGACHAT_MODEL,
        timeout: float = config.GIGACHAT_TIMEOUT,
        verify_ssl: bool = config.GIGACHAT_VERIFY_SSL_CERTS,
        scope: str = config.GIGACHAT_SCOPE,
        auth_url: str = config.GIGACHAT_AUTH_URL,
        base_url: str = config.GIGACHAT_BASE_URL,
    ) -> None:
        """Сохраняет параметры подключения, токен запрашивается лениво.

        Args:
            credentials: Ключ авторизации GigaChat.
            model: Идентификатор модели.
            timeout: Таймаут сетевых запросов в секундах.
            verify_ssl: Проверять ли TLS-сертификаты.
            scope: Версия API, для физлица обычно ``GIGACHAT_API_PERS``.
            auth_url: Адрес OAuth.
            base_url: Базовый адрес GigaChat API.
        """
        self._credentials = credentials
        self._model = model
        self._timeout = timeout
        self._verify_ssl = verify_ssl
        self._scope = scope
        self._auth_url = auth_url
        self._base_url = base_url
        self._token: Optional[str] = None
        self._expires_at_ms: float = 0
        self._token_lock = asyncio.Lock()

    async def ask(self, messages: List[dict]) -> str:
        """Отправляет историю диалога в GigaChat и возвращает текст ответа.

        Args:
            messages: Сообщения в формате ``role``/``content``.

        Returns:
            Текст ответа модели.

        Raises:
            LLMError: При таймауте, ошибке авторизации, сети или пустом ответе.
        """
        try:
            return await asyncio.wait_for(self._ask_once(messages), timeout=self._timeout)
        except Exception as exc:  # noqa: BLE001 — наружу отдаём только понятный текст
            mapped = map_llm_exception(exc)
            logger.warning("Ошибка LLM: %s (%s)", mapped.user_message, exc)
            raise mapped from exc

    async def _ask_once(self, messages: List[dict], *, retried: bool = False) -> str:
        """Выполняет один запрос к модели, при 401 один раз обновляет токен."""
        token = await self._get_access_token()
        payload = ChatCompletionRequest(
            model=self._model,
            messages=[
                ChatMessage(role=item["role"], content=item["content"])
                for item in messages
            ],
        )
        try:
            async with GigaChat(
                access_token=token,
                model=self._model,
                timeout=self._timeout,
                verify_ssl_certs=self._verify_ssl,
                base_url=self._base_url,
            ) as client:
                response = await client.achat.create(payload)
            return extract_response_text(response)
        except AuthenticationError:
            if retried:
                raise
            # Токен мог истечь раньше расчётного времени — запрашиваем новый.
            await self._invalidate_token()
            return await self._ask_once(messages, retried=True)

    async def _get_access_token(self) -> str:
        """Возвращает действующий токен, при необходимости запрашивая новый."""
        async with self._token_lock:
            now_ms = time.time() * 1000
            if self._token and self._expires_at_ms > now_ms + 60_000:
                return self._token
            token, expires_at_ms = await fetch_access_token(
                credentials=self._credentials,
                auth_url=self._auth_url,
                scope=self._scope,
                timeout=self._timeout,
                verify_ssl=self._verify_ssl,
            )
            self._token = token
            self._expires_at_ms = expires_at_ms
            return token

    async def _invalidate_token(self) -> None:
        """Сбрасывает кэш токена, чтобы следующий запрос получил новый."""
        async with self._token_lock:
            self._token = None
            self._expires_at_ms = 0


async def fetch_access_token(
    *,
    credentials: str,
    auth_url: str,
    scope: str,
    timeout: float,
    verify_ssl: bool,
) -> tuple[str, float]:
    """Получает OAuth-токен GigaChat асинхронным POST-запросом через aiohttp.

    Args:
        credentials: Ключ авторизации.
        auth_url: Адрес выдачи токена.
        scope: Значение параметра ``scope``.
        timeout: Таймаут запроса в секундах.
        verify_ssl: Проверять ли TLS-сертификат сервера авторизации.

    Returns:
        Пара ``(access_token, expires_at_ms)``.

    Raises:
        LLMError: Если сервер авторизации вернул ошибку или пустой токен.
        aiohttp.ClientError: При сетевом сбое.
        asyncio.TimeoutError: При превышении времени ожидания.
    """
    headers = {
        "Authorization": f"Basic {credentials}",
        "RqUID": str(uuid.uuid4()),
        "Content-Type": "application/x-www-form-urlencoded",
        "Accept": "application/json",
    }
    timeout_cfg = aiohttp.ClientTimeout(total=timeout)
    ssl_option = None if verify_ssl else False

    async with aiohttp.ClientSession(timeout=timeout_cfg) as session:
        async with session.post(
            auth_url,
            headers=headers,
            data={"scope": scope},
            ssl=ssl_option,
        ) as response:
            if response.status == 401:
                raise LLMError("Не удалось авторизоваться в GigaChat. Проверьте ключ в файле .env.")
            if response.status == 429:
                raise LLMError("Слишком много запросов к модели. Подождите немного и повторите.")
            if response.status >= 500:
                raise LLMError("Сервис модели временно недоступен. Попробуйте позже.")
            if response.status != 200:
                raise LLMError(
                    f"Сервер авторизации вернул статус {response.status}. Проверьте ключ и повторите."
                )
            payload = await response.json(content_type=None)

    token = str(payload.get("access_token") or "").strip()
    if not token:
        raise LLMError("Сервер авторизации не вернул токен доступа.")

    expires_at = payload.get("expires_at")
    if isinstance(expires_at, (int, float)) and expires_at > 0:
        expires_at_ms = float(expires_at)
    else:
        # Если срок не пришёл, считаем токен годным около 25 минут.
        expires_at_ms = (time.time() + 25 * 60) * 1000
    return token, expires_at_ms


def create_llm_client() -> LLMClient:
    """Создаёт клиент LLM по настройкам окружения.

    Returns:
        Заглушка или клиент GigaChat.

    Raises:
        RuntimeError: Если явно выбран режим ``gigachat``, но ключ не задан.
    """
    mode = config.LLM_MODE
    credentials = config.GIGACHAT_CREDENTIALS

    if mode == "mock" or (mode == "auto" and not credentials):
        logger.warning("Ключ GigaChat не задан: сервер отвечает локальной заглушкой.")
        return MockLLMClient()

    if not credentials:
        raise RuntimeError("Для режима gigachat нужен GIGACHAT_CREDENTIALS в .env.")

    logger.info("Используется GigaChat, модель %s.", config.GIGACHAT_MODEL)
    return GigaChatLLMClient(credentials)
