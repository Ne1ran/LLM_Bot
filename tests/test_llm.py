"""Тесты LLM-модуля: заглушка, разбор ответа и понятные ошибки API."""

import asyncio
from types import SimpleNamespace

import pytest

from llm import (
    GigaChatLLMClient,
    LLMError,
    MockLLMClient,
    build_chat_messages,
    extract_response_text,
    map_llm_exception,
)


@pytest.mark.asyncio
async def test_mock_llm_returns_stub_answer() -> None:
    """Без ключа заглушка отвечает локально и учитывает историю."""
    client = MockLLMClient()
    messages = build_chat_messages([], "Привет")
    answer = await client.ask(messages)

    assert "Заглушка LLM" in answer
    assert "Привет" in answer


def test_build_chat_messages_keeps_session_history() -> None:
    """В модель уходит системная роль, прошлые реплики и новый вопрос."""
    history = [
        {"role": "user", "content": "Меня зовут Аня"},
        {"role": "assistant", "content": "Приятно познакомиться"},
    ]
    messages = build_chat_messages(history, "Как меня зовут?")

    assert messages[0]["role"] == "system"
    assert messages[1]["content"] == "Меня зовут Аня"
    assert messages[-1] == {"role": "user", "content": "Как меня зовут?"}


def test_extract_response_text_reads_primary_contract() -> None:
    """Текст берётся из messages[0].content[0].text."""
    response = SimpleNamespace(
        messages=[SimpleNamespace(content=[SimpleNamespace(text="Готовый ответ")])]
    )
    assert extract_response_text(response) == "Готовый ответ"


def test_extract_response_text_rejects_empty_answer() -> None:
    """Пустой ответ модели превращается в понятную ошибку."""
    response = SimpleNamespace(messages=[SimpleNamespace(content=[])])
    with pytest.raises(LLMError, match="пустой ответ"):
        extract_response_text(response)


def test_map_timeout_error() -> None:
    """Таймаут объясняется пользователю без технического стека."""
    error = map_llm_exception(asyncio.TimeoutError())
    assert "время ожидания" in error.user_message


def test_map_auth_error() -> None:
    """Ошибка авторизации просит проверить ключ."""
    from gigachat.exceptions import AuthenticationError

    error = map_llm_exception(
        AuthenticationError("https://api.giga.chat/v1", 401, b"unauthorized", None)
    )
    assert "авторизоваться" in error.user_message


@pytest.mark.asyncio
async def test_gigachat_client_maps_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    """Клиент GigaChat не пробрасывает сырой таймаут наружу."""
    client = GigaChatLLMClient("dummy-credentials", timeout=0.01)

    async def slow_ask(messages, retried=False):  # noqa: ANN001
        await asyncio.sleep(1)
        return "late"

    monkeypatch.setattr(client, "_ask_once", slow_ask)

    with pytest.raises(LLMError, match="время ожидания"):
        await client.ask([{"role": "user", "content": "ping"}])


@pytest.mark.asyncio
async def test_fetch_access_token_rejects_unauthorized(monkeypatch: pytest.MonkeyPatch) -> None:
    """Неверный ключ на этапе OAuth даёт понятную ошибку."""
    from llm import fetch_access_token

    class FakeResponse:
        status = 401

        async def json(self, content_type=None):  # noqa: ANN001
            return {}

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):  # noqa: ANN001
            return False

    class FakeSession:
        def __init__(self, timeout=None):  # noqa: ANN001
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):  # noqa: ANN001
            return False

        def post(self, *args, **kwargs):  # noqa: ANN001
            return FakeResponse()

    monkeypatch.setattr("llm.aiohttp.ClientSession", FakeSession)

    with pytest.raises(LLMError, match="авторизоваться"):
        await fetch_access_token(
            credentials="bad",
            auth_url="https://example.test/oauth",
            scope="GIGACHAT_API_PERS",
            timeout=5,
            verify_ssl=False,
        )
