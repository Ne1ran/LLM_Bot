"""Тесты аутентификации и уникальности активных сессий."""

import pytest

from auth import AuthError, SessionManager, normalize_login


def test_normalize_login_strips_spaces() -> None:
    """Корректный логин очищается от крайних пробелов."""
    assert normalize_login("  alice  ") == "alice"


def test_normalize_login_rejects_empty() -> None:
    """Пустой логин не принимается."""
    with pytest.raises(AuthError, match="пустым"):
        normalize_login("   ")


def test_normalize_login_rejects_spaces_inside() -> None:
    """Пробел внутри логина считается ошибкой."""
    with pytest.raises(AuthError, match="только буквы"):
        normalize_login("ali ce")


@pytest.mark.asyncio
async def test_create_session_assigns_unique_id() -> None:
    """Каждому свободному логину выдаётся своя сессия."""
    manager = SessionManager()
    first = await manager.create_session("alice")
    second = await manager.create_session("bob")

    assert first.username == "alice"
    assert second.username == "bob"
    assert first.session_id != second.session_id


@pytest.mark.asyncio
async def test_duplicate_login_is_rejected() -> None:
    """Повторный вход с тем же логином, пока сессия жива, запрещён."""
    manager = SessionManager()
    await manager.create_session("alice")

    with pytest.raises(AuthError, match="уже используется"):
        await manager.create_session("alice")


@pytest.mark.asyncio
async def test_login_is_free_after_disconnect() -> None:
    """После закрытия сессии тем же логином можно войти снова."""
    manager = SessionManager()
    session = await manager.create_session("alice")
    await manager.release_session(session)

    restored = await manager.create_session("alice")
    assert restored.username == "alice"
    assert restored.session_id != session.session_id
