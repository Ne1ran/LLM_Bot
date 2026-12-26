"""Простой текстовый протокол между TCP-клиентом и сервером.

Клиент отправляет команды по одной строке. Сервер отвечает кадрами:
несколько строк текста и завершающий маркер ``<<END>>``.
Так можно передавать многострочные ответы модели и историю диалога.
"""

from __future__ import annotations

import asyncio
from typing import Optional

FRAME_END = "<<END>>"
ENCODING = "utf-8"


async def send_frame(writer: asyncio.StreamWriter, text: str) -> None:
    """Отправляет один кадр клиенту или серверу.

    Args:
        writer: Поток записи TCP-соединения.
        text: Текст кадра, возможно многострочный.
    """
    payload = text.replace("\r\n", "\n").rstrip("\n")
    writer.write(f"{payload}\n{FRAME_END}\n".encode(ENCODING))
    await writer.drain()


async def read_frame(reader: asyncio.StreamReader) -> Optional[str]:
    """Читает один кадр до маркера конца.

    Args:
        reader: Поток чтения TCP-соединения.

    Returns:
        Текст кадра или ``None``, если соединение закрыто.
    """
    lines: list[str] = []
    while True:
        raw = await reader.readline()
        if not raw:
            return None if not lines else "\n".join(lines)
        line = raw.decode(ENCODING, errors="replace").rstrip("\r\n")
        if line == FRAME_END:
            return "\n".join(lines)
        lines.append(line)


async def send_line(writer: asyncio.StreamWriter, text: str) -> None:
    """Отправляет одну строку команды.

    Args:
        writer: Поток записи TCP-соединения.
        text: Строка без перевода строки.
    """
    writer.write(f"{text}\n".encode(ENCODING))
    await writer.drain()


async def read_line(reader: asyncio.StreamReader) -> Optional[str]:
    """Читает одну строку команды.

    Args:
        reader: Поток чтения TCP-соединения.

    Returns:
        Строка без перевода строки или ``None``, если соединение закрыто.
    """
    raw = await reader.readline()
    if not raw:
        return None
    return raw.decode(ENCODING, errors="replace").rstrip("\r\n")
