"""Консольный клиент учебного LLM-чата.

После подключения пользователь вводит логин. Дальше клиент параллельно
читает ввод с клавиатуры и ответы сервера, поэтому ответ можно получить,
даже если пользователь ещё печатает следующее сообщение.
"""

from __future__ import annotations

import asyncio
import sys

import config
from protocol import read_frame, send_line


def _configure_stdio() -> None:
    """Включает UTF-8 в консоли Windows, чтобы русские сообщения не ломались."""
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8")


async def ainput(prompt: str = "") -> str:
    """Асинхронно читает строку с клавиатуры, не блокируя цикл событий.

    Args:
        prompt: Приглашение к вводу.

    Returns:
        Введённая строка.
    """
    return await asyncio.to_thread(input, prompt)


async def print_server_frames(reader: asyncio.StreamReader, stop_event: asyncio.Event) -> None:
    """Печатает все кадры сервера, пока соединение живо.

    Args:
        reader: Поток чтения сервера.
        stop_event: Событие остановки клиента.
    """
    while not stop_event.is_set():
        frame = await read_frame(reader)
        if frame is None:
            print("\nСоединение с сервером закрыто.")
            stop_event.set()
            return
        print(frame)


async def send_user_messages(writer: asyncio.StreamWriter, stop_event: asyncio.Event) -> None:
    """Читает сообщения пользователя и отправляет их на сервер.

    Args:
        writer: Поток записи серверу.
        stop_event: Событие остановки клиента.
    """
    while not stop_event.is_set():
        try:
            line = await ainput("> ")
        except EOFError:
            line = "/quit"

        if stop_event.is_set():
            return

        await send_line(writer, line)
        if line.strip() == "/quit":
            return


async def run_client(host: str = config.HOST, port: int = config.PORT) -> None:
    """Подключается к серверу, проходит вход и запускает двусторонний обмен.

    Args:
        host: Адрес сервера.
        port: Порт сервера.
    """
    print(f"Подключение к {host}:{port}...")
    reader, writer = await asyncio.open_connection(host, port)
    stop_event = asyncio.Event()

    try:
        prompt = await read_frame(reader)
        if prompt is None:
            print("Сервер закрыл соединение до входа.")
            return
        print(prompt)

        login = await ainput("Логин: ")
        await send_line(writer, login)

        auth_result = await read_frame(reader)
        if auth_result is None:
            print("Сервер закрыл соединение во время входа.")
            return
        print(auth_result)
        if auth_result.startswith("ERROR"):
            return

        receive_task = asyncio.create_task(print_server_frames(reader, stop_event))
        send_task = asyncio.create_task(send_user_messages(writer, stop_event))
        done, pending = await asyncio.wait(
            {receive_task, send_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        # Если пользователь вышел сам, даём серверу время прислать прощальный кадр.
        if send_task in done and receive_task in pending:
            try:
                await asyncio.wait_for(receive_task, timeout=2)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                receive_task.cancel()
                await asyncio.gather(receive_task, return_exceptions=True)
        else:
            stop_event.set()
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
        for task in done:
            exception = task.exception() if not task.cancelled() else None
            if exception is not None:
                raise exception
    finally:
        writer.close()
        try:
            await writer.wait_closed()
        except Exception:
            pass


async def main() -> None:
    """Точка входа клиента."""
    _configure_stdio()
    try:
        await run_client()
    except ConnectionRefusedError:
        print("Не удалось подключиться: сервер не запущен или указан неверный адрес.")
    except KeyboardInterrupt:
        print("\nКлиент остановлен.")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nКлиент остановлен.")
