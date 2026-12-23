"""Command-line interface for the ASMF continuity prototype."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from .assistant import MemoryAwareAssistant
from .llm import LLMError, OpenAICompatibleClient
from .models import EmotionalContext, MemoryRecord
from .recovery import import_archive, write_archive
from .store import MemoryStore


def _default_store() -> Path:
    return Path(os.environ.get("ASMF_STORE", Path.home() / ".asmf" / "memory.json"))


def _confirm(prompt: str) -> bool:
    return input(prompt).strip().casefold() in {"y", "yes", "да", "д"}


def _show_records(store: MemoryStore) -> None:
    records = store.list_records()
    if not records:
        print("Память пуста.")
        return
    for index, record in enumerate(records, 1):
        emotion = ""
        if record.emotional_context:
            emotion = (
                f" | состояние: {record.emotional_context.label} "
                f"({record.emotional_context.origin})"
            )
        project = f" | проект: {record.project_id}" if record.project_id else ""
        print(f"{index}. {record.record_id[:8]} | {record.created_at}{project}{emotion}")
        print(f"   {record.content}")
        print(f"   источник: {record.source}")


def _remember_interactively(store: MemoryStore, content: str | None = None) -> None:
    content = content or input("Точный текст записи, которую хотите сохранить: ").strip()
    if not content:
        print("Пустая запись не сохранена.")
        return
    print("\nЗапись будет сохранена локально. Её можно просмотреть или удалить командой.")
    if not _confirm("Я согласен сохранить именно эту запись? [y/N]: "):
        print("Не сохранено.")
        return
    project_id = input("ID проекта (Enter — пропустить): ").strip() or None
    mood = input("Ваше состояние, если хотите указать своими словами (Enter — пропустить): ").strip()
    emotional_context = (
        EmotionalContext(label=mood, origin="user_reported") if mood else None
    )
    record = MemoryRecord.create(
        content=content,
        source="user_entered_and_confirmed",
        consent=True,
        project_id=project_id,
        emotional_context=emotional_context,
    )
    store.add(record)
    print(f"Сохранено локально. ID: {record.record_id}")


def _run_chat(store: MemoryStore) -> int:
    try:
        client = OpenAICompatibleClient.from_environment()
    except ValueError as exc:
        print(f"Не настроен API: {exc}", file=sys.stderr)
        print("Нужны ASMF_API_KEY/OPENAI_API_KEY и модель ASMF_MODEL.", file=sys.stderr)
        return 2

    total = len(store.list_records())
    print(
        f"Память хранится локально в {store.path}. Записей: {total}. "
        "Провайдеру будут отправляться записи, подобранные по теме; если выбран "
        "проект и совпадений нет, будут использованы последние записи этого проекта, "
        "а также текущая переписка этой сессии."
    )
    print(
        f"Провайдер: {client.base_url}; модель: {client.model}. "
        "Не вводите чувствительные данные, если не хотите отправлять их выбранному API."
    )
    if not _confirm("Разрешаете отправлять сообщения и релевантную память этому API? [y/N]: "):
        print("Чат не запущен; данные не отправлялись.")
        return 0

    assistant = MemoryAwareAssistant(client, store)
    current_project = input("Фильтр по проекту (Enter — все проекты): ").strip() or None
    pending_mood: str | None = None
    print("\nКоманды: /remember [текст], /memories, /forget ID, /mood ТЕКСТ, /project ID, /help, /exit")
    while True:
        try:
            text = input("\nВы: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nЗавершение чата.")
            break
        if not text:
            continue
        if text == "/exit":
            break
        if text == "/help":
            print("/remember [текст] — запросить явное согласие и сохранить запись")
            print("/memories — показать записи; /forget ID — удалить запись")
            print("/mood ТЕКСТ — явно указать состояние для следующего ответа")
            print("/project ID — ограничить подбор памяти проектом; /project all — снять фильтр")
            print("/exit — завершить чат")
            continue
        if text == "/memories":
            _show_records(store)
            continue
        if text.startswith("/remember"):
            _, _, content = text.partition(" ")
            _remember_interactively(store, content.strip() or None)
            continue
        if text.startswith("/forget "):
            identifier = text.partition(" ")[2].strip()
            matches = [r for r in store.list_records() if r.record_id.startswith(identifier)]
            if len(matches) != 1:
                print("ID не найден или неоднозначен. Используйте полный ID из /memories.")
            elif _confirm(f"Удалить запись {matches[0].record_id}? [y/N]: "):
                store.delete(matches[0].record_id)
                print("Удалено из локального хранилища.")
            else:
                print("Оставлено без изменений.")
            continue
        if text.startswith("/mood "):
            pending_mood = text.partition(" ")[2].strip()
            print("Состояние будет использовано только в следующем ответе и не сохранится автоматически.")
            continue
        if text.startswith("/project "):
            value = text.partition(" ")[2].strip()
            current_project = None if value.casefold() == "all" else value
            print("Фильтр по проекту: " + (current_project or "все проекты"))
            continue

        emotion = EmotionalContext(label=pending_mood, origin="user_reported") if pending_mood else None
        pending_mood = None
        try:
            answer, used = assistant.reply(
                text, reported_emotion=emotion, project_id=current_project
            )
        except LLMError as exc:
            print(f"Ошибка API: {exc}", file=sys.stderr)
            continue
        print(f"\nИИ: {answer}")
        if used:
            print("\nИспользованные записи памяти:")
            for record in used:
                print(f"- {record.record_id[:8]} ({record.source})")
        else:
            print("\nСохранённые записи не использовались.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="asmf", description="ASMF continuity prototype")
    parser.add_argument("--store", type=Path, default=_default_store(), help="local memory JSON path")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("chat", help="start an interactive memory-aware chat")
    sub.add_parser("list", help="list locally saved records")
    remember = sub.add_parser("remember", help="save an explicitly approved memory")
    remember.add_argument("text", nargs="?", help="exact text to save")
    forget = sub.add_parser("forget", help="delete a local memory record")
    forget.add_argument("record_id", help="full or unique prefix of record ID")
    export = sub.add_parser("export", help="write a portable memory archive")
    export.add_argument("path", type=Path)
    load = sub.add_parser("import", help="validate and add an archive into local store")
    load.add_argument("path", type=Path)
    args = parser.parse_args(argv)
    store = MemoryStore(args.store)

    if args.command == "chat":
        return _run_chat(store)
    if args.command == "list":
        _show_records(store)
        return 0
    if args.command == "remember":
        _remember_interactively(store, args.text)
        return 0
    if args.command == "forget":
        matches = [r for r in store.list_records() if r.record_id == args.record_id]
        if not matches:
            matches = [r for r in store.list_records() if r.record_id.startswith(args.record_id)]
        if len(matches) != 1:
            print("ID не найден или неоднозначен.", file=sys.stderr)
            return 1
        if not _confirm(f"Удалить запись {matches[0].record_id}? [y/N]: "):
            print("Отменено.")
            return 0
        store.delete(matches[0].record_id)
        print("Удалено.")
        return 0
    if args.command == "export":
        write_archive(store.list_records(), args.path)
        print(f"Экспортировано записей: {len(store.list_records())} -> {args.path}")
        return 0
    if args.command == "import":
        records = import_archive(args.path)
        for record in records:
            store.add(record)
        print(f"Импортировано записей: {len(records)}")
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
