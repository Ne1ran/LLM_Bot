"""Тесты асинхронного сохранения истории диалога."""

from pathlib import Path

import pytest

from storage import DialogStorage


@pytest.mark.asyncio
async def test_save_several_messages_in_one_session(tmp_path: Path) -> None:
    """Несколько сообщений одной сессии сохраняются отдельно и читаются по порядку."""
    storage = DialogStorage(str(tmp_path / "history.db"))
    await storage.connect()
    try:
        await storage.save_message("s1", "alice", "Привет", "Здравствуйте")
        await storage.save_message("s1", "alice", "Как дела?", "Хорошо")
        await storage.save_message("s2", "bob", "Другая сессия", "Ок")

        history = await storage.get_session_history("s1")
        assert len(history) == 2
        assert history[0]["user_message"] == "Привет"
        assert history[0]["bot_response"] == "Здравствуйте"
        assert history[1]["user_message"] == "Как дела?"
        assert history[1]["session_id"] == "s1"
        assert history[1]["username"] == "alice"
        assert history[0]["created_at"]
        assert await storage.count_session_messages("s1") == 2
        assert await storage.count_session_messages("s2") == 1
    finally:
        await storage.close()


@pytest.mark.asyncio
async def test_history_is_empty_for_unknown_session(tmp_path: Path) -> None:
    """Для неизвестной сессии история пустая."""
    storage = DialogStorage(str(tmp_path / "history.db"))
    await storage.connect()
    try:
        assert await storage.get_session_history("missing") == []
    finally:
        await storage.close()
