"""Интеграционные тесты TCP-диалога: обычный поток и ошибка LLM."""

import asyncio
from pathlib import Path

import pytest

from auth import SessionManager
from llm import LLMError, MockLLMClient
from protocol import read_frame, send_line
from server import start_chat_server
from storage import DialogStorage


class FailingLLMClient:
    """Учебный клиент, который всегда имитирует сбой API."""

    async def ask(self, messages):  # noqa: ANN001
        raise LLMError("Превышено время ожидания ответа модели. Попробуйте ещё раз.")


async def _login(reader, writer, username: str) -> str:
    """Проходит сценарий входа и возвращает кадр результата авторизации."""
    prompt = await read_frame(reader)
    assert prompt == "Введите логин:"
    await send_line(writer, username)
    result = await read_frame(reader)
    assert result is not None
    return result


@pytest.mark.asyncio
async def test_normal_dialog_and_history(tmp_path: Path) -> None:
    """Обычный поток: вход, два сообщения, история и повторный вход после выхода."""
    storage = DialogStorage(str(tmp_path / "dialog.db"))
    await storage.connect()
    sessions = SessionManager()
    server = await start_chat_server(
        "127.0.0.1",
        0,
        sessions=sessions,
        storage=storage,
        llm=MockLLMClient(),
    )
    port = server.sockets[0].getsockname()[1]

    try:
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        auth_result = await _login(reader, writer, "alice")
        assert auth_result.startswith("OK session=")
        session_id = auth_result.split("session=", 1)[1].splitlines()[0]

        await send_line(writer, "Привет")
        first_answer = await read_frame(reader)
        assert first_answer is not None
        assert "Привет" in first_answer

        await send_line(writer, "Как дела?")
        second_answer = await read_frame(reader)
        assert second_answer is not None
        assert "Как дела?" in second_answer

        await send_line(writer, "/history")
        history = await read_frame(reader)
        assert history is not None
        assert "Привет" in history
        assert "Как дела?" in history

        assert await storage.count_session_messages(session_id) == 2

        # Пока alice в сети, тот же логин занять нельзя.
        reader2, writer2 = await asyncio.open_connection("127.0.0.1", port)
        duplicate = await _login(reader2, writer2, "alice")
        assert duplicate.startswith("ERROR")
        writer2.close()
        await writer2.wait_closed()

        await send_line(writer, "/quit")
        goodbye = await read_frame(reader)
        assert goodbye == "Сессия завершена."
        writer.close()
        await writer.wait_closed()

        # Даем серверу освободить логин после закрытия соединения.
        await asyncio.sleep(0.05)
        reader3, writer3 = await asyncio.open_connection("127.0.0.1", port)
        again = await _login(reader3, writer3, "alice")
        assert again.startswith("OK session=")
        writer3.close()
        await writer3.wait_closed()
    finally:
        server.close()
        await server.wait_closed()
        await storage.close()


@pytest.mark.asyncio
async def test_llm_error_is_returned_to_client(tmp_path: Path) -> None:
    """При ошибке LLM клиент получает понятный текст, сервер продолжает работу."""
    storage = DialogStorage(str(tmp_path / "dialog.db"))
    await storage.connect()
    sessions = SessionManager()
    server = await start_chat_server(
        "127.0.0.1",
        0,
        sessions=sessions,
        storage=storage,
        llm=FailingLLMClient(),
    )
    port = server.sockets[0].getsockname()[1]

    try:
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        auth_result = await _login(reader, writer, "bob")
        assert auth_result.startswith("OK session=")
        session_id = auth_result.split("session=", 1)[1].splitlines()[0]

        await send_line(writer, "Есть кто?")
        answer = await read_frame(reader)
        assert answer == "Превышено время ожидания ответа модели. Попробуйте ещё раз."

        history = await storage.get_session_history(session_id)
        assert len(history) == 1
        assert history[0]["user_message"] == "Есть кто?"
        assert "время ожидания" in history[0]["bot_response"]

        await send_line(writer, "/quit")
        await read_frame(reader)
        writer.close()
        await writer.wait_closed()
    finally:
        server.close()
        await server.wait_closed()
        await storage.close()
