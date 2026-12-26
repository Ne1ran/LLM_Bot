"""TCP-сервер учебного LLM-чата на ``asyncio.start_server``.

Сервер принимает несколько клиентов одновременно. Для каждого подключения
запрашивает логин, создаёт сессию, передаёт сообщения в LLM и сохраняет
историю в SQLite. Команды клиента: ``/history`` и ``/quit``.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Optional

import config
from auth import AuthError, Session, SessionManager
from llm import LLMClient, LLMError, build_chat_messages, create_llm_client
from protocol import read_line, send_frame
from storage import DialogStorage

logger = logging.getLogger(__name__)


def format_history(rows: list[dict]) -> str:
    """Превращает записи базы в текст для команды ``/history``.

    Args:
        rows: История текущей сессии.

    Returns:
        Многострочный текст или сообщение, что история пуста.
    """
    if not rows:
        return "История этой сессии пока пуста."

    chunks = ["История текущей сессии:"]
    for index, row in enumerate(rows, start=1):
        chunks.append(
            f"{index}. [{row['created_at']}] {row['username']}: {row['user_message']}"
        )
        chunks.append(f"   Бот: {row['bot_response']}")
    return "\n".join(chunks)


async def handle_client(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    *,
    sessions: SessionManager,
    storage: DialogStorage,
    llm: LLMClient,
) -> None:
    """Обрабатывает одно клиентское подключение.

    Args:
        reader: Поток чтения клиента.
        writer: Поток записи клиенту.
        sessions: Менеджер активных сессий.
        storage: Хранилище истории.
        llm: Клиент модели или заглушка.
    """
    peer = writer.get_extra_info("peername")
    session: Optional[Session] = None
    logger.info("Новое подключение: %s", peer)

    try:
        await send_frame(writer, "Введите логин:")
        raw_login = await read_line(reader)
        if raw_login is None:
            return

        try:
            session = await sessions.create_session(raw_login)
        except AuthError as exc:
            await send_frame(writer, f"ERROR {exc}")
            return

        await send_frame(
            writer,
            (
                f"OK session={session.session_id}\n"
                "Можно писать сообщения. Команды: /history, /quit"
            ),
        )
        logger.info("Сессия %s создана для %s", session.session_id, session.username)

        while True:
            raw_message = await read_line(reader)
            if raw_message is None:
                break

            message = raw_message.strip()
            if not message:
                await send_frame(writer, "Пустое сообщение не отправляется. Напишите текст или /quit.")
                continue
            if message == "/quit":
                await send_frame(writer, "Сессия завершена.")
                break
            if message == "/history":
                rows = await storage.get_session_history(session.session_id)
                await send_frame(writer, format_history(rows))
                continue
            if len(message) > config.MAX_MESSAGE_LENGTH:
                await send_frame(
                    writer,
                    f"Сообщение длиннее {config.MAX_MESSAGE_LENGTH} символов. Сократите текст.",
                )
                continue

            llm_messages = build_chat_messages(session.llm_history, message)
            success = False
            try:
                answer = await llm.ask(llm_messages)
                success = True
            except LLMError as exc:
                answer = exc.user_message

            # В базу пишем и успешный ответ, и понятный текст ошибки.
            await storage.save_message(
                session_id=session.session_id,
                username=session.username,
                user_message=message,
                bot_response=answer,
            )
            if success:
                session.llm_history.append({"role": "user", "content": message})
                session.llm_history.append({"role": "assistant", "content": answer})

            await send_frame(writer, answer)
    except (ConnectionResetError, BrokenPipeError, asyncio.IncompleteReadError):
        logger.info("Клиент %s разорвал соединение.", peer)
    except Exception:
        logger.exception("Ошибка при обработке клиента %s", peer)
        try:
            await send_frame(writer, "ERROR внутренняя ошибка сервера")
        except Exception:
            logger.debug("Не удалось отправить сообщение об ошибке клиенту %s", peer)
    finally:
        await sessions.release_session(session)
        writer.close()
        try:
            await writer.wait_closed()
        except Exception:
            logger.debug("Соединение %s уже закрыто.", peer)
        if session is not None:
            logger.info("Сессия %s закрыта, логин %s свободен.", session.session_id, session.username)


async def start_chat_server(
    host: str,
    port: int,
    *,
    sessions: SessionManager,
    storage: DialogStorage,
    llm: LLMClient,
) -> asyncio.AbstractServer:
    """Создаёт TCP-сервер, но ещё не блокирует выполнение.

    Args:
        host: Адрес прослушивания.
        port: Порт. Значение ``0`` выбирает свободный порт, это удобно в тестах.
        sessions: Менеджер сессий.
        storage: Хранилище истории.
        llm: Клиент модели.

    Returns:
        Запущенный объект сервера ``asyncio``.
    """

    async def _client_connected(
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        await handle_client(
            reader,
            writer,
            sessions=sessions,
            storage=storage,
            llm=llm,
        )

    server = await asyncio.start_server(_client_connected, host, port)
    sockets = server.sockets or []
    bound = sockets[0].getsockname() if sockets else (host, port)
    logger.info("Сервер слушает %s:%s", bound[0], bound[1])
    return server


async def main() -> None:
    """Точка входа: открывает базу, LLM-клиент и бесконечно обслуживает подключения."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    storage = DialogStorage(config.DB_PATH)
    await storage.connect()
    sessions = SessionManager()
    llm = create_llm_client()
    server = await start_chat_server(
        config.HOST,
        config.PORT,
        sessions=sessions,
        storage=storage,
        llm=llm,
    )
    try:
        async with server:
            await server.serve_forever()
    finally:
        await storage.close()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nСервер остановлен.")
