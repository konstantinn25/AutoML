"""
Интерактивный терминальный диалог с агентом.

Поддерживает два режима подготовки фактов:

- ``--data PATH``: структурный профиль строится из файла, train готовится
вне графа после подтверждения постановки задачи тулом ``submit_task``;
- ``--facts PATH``: отладочный режим с полностью подготовленными фактами.
"""

import argparse
import asyncio
from functools import partial
from pathlib import Path

from automl_core.facts import DatasetFacts
from automl_core.task_definition import TaskDefinition

from server.agent.llm import create_llm
from server.agent.tool_events import ToolUsageEvent, build_tool_usage_text
from server.service.dialog import DialogService
from server.service.errors import DialogError, RawDataMissingError
from server.service.graphs import CachedGraphBuilder
from server.service.prepare import prepare_facts_from_raw
from server.service.registration import register_raw_dataset
from server.service.worker import WorkerStub
from server.settings import Settings
from server.storage.datasets import DatasetRecord, InMemoryDatasetStore
from server.storage.dialogs import DialogRecord, InMemoryDialogStore
from server.storage.messages import InMemoryMessagesStore

_CLI_USER_ID = 1
_EXIT_COMMANDS = frozenset({"exit", "quit", "выход"})
_CONFIRM_WORDS = frozenset({"y", "yes", "д", "да"})


def _parse_args() -> argparse.Namespace:
    """Разбирает аргументы командной строки."""
    parser = argparse.ArgumentParser(
        description="Интерактивный терминальный диалог с агентом."
    )

    _ = parser.add_argument(
        "--facts",
        type=Path,
        help=("Путь к подготовленным фактам о датасете"),
    )

    _ = parser.add_argument(
        "--data",
        type=Path,
        help=("CSV или ZIP с CSV датсета"),
    )

    _ = parser.add_argument(
        "--dataset-id", help="ID датасета; по умолчанию имя файла без расширения."
    )

    _ = parser.add_argument("--sep", default=",", help="Разделитель CSV.")
    _ = parser.add_argument("--encoding", default="utf-8", help="Кодировка CSV.")

    return parser.parse_args()


def _register_debug_facts(datasets: InMemoryDatasetStore, path: Path) -> DatasetRecord:
    """Регистрирует готовые факты без исходной таблицы; отладочный режим CLI."""
    facts = DatasetFacts.model_validate_json(path.read_text(encoding="utf-8"))
    record = DatasetRecord(
        dataset_id=facts.dataset_id,
        owner_id=_CLI_USER_ID,
        facts=facts,
    )

    datasets.register(None, record)

    return record


def build_dialog(
    args: argparse.Namespace,
    settings: Settings,
) -> tuple[DialogService, DialogRecord]:
    """Собирает общий цикл диалога и стартовую сессию владельца CLI."""
    llm = create_llm(settings)
    datasets = InMemoryDatasetStore()

    if args.data is not None:
        record = register_raw_dataset(
            datasets,
            args.data,
            owner_id=_CLI_USER_ID,
            dataset_id=args.dataset_id,
            sep=args.sep,
            encoding=args.encoding,
        )

        print(f"CLI агента AutoML. Датасет: {record.dataset_id}.")
        print("Train будет подготовлен после подтверждения задачи тулом submit_task.")
    else:
        if not settings.dataset_facts_path:
            raise SystemExit(
                "Нужен --data PATH или --facts PATH с подготовленными фактами."
            )

        record = _register_debug_facts(datasets, Path(settings.dataset_facts_path))

        print(f"CLI агента AutoML. Датасет: {record.dataset_id}.")

    dialog = DialogService(
        messages=InMemoryMessagesStore(),
        dialogs=InMemoryDialogStore(),
        datasets=datasets,
        graphs=CachedGraphBuilder(lambda: llm, settings.agent_max_iterations),
        preparer=partial(prepare_facts_from_raw, sep=args.sep, encoding=args.encoding),
        worker=WorkerStub(),
    )

    return dialog, dialog.start_dialog(None, _CLI_USER_ID, record.dataset_id)


def run_chat() -> None:
    """Запускает интерактивный диалог с агентом в терминале."""
    args = _parse_args()
    settings = Settings()
    dialog, session = build_dialog(args, settings)

    print("Пустая строка или 'exit' - выход.\n")

    while True:
        try:
            text = input(">>> ").strip()
            print()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not text or text.lower() in _EXIT_COMMANDS:
            return

        result = asyncio.run(
            dialog.run_turn(
                None,
                session.dialog_id,
                _CLI_USER_ID,
                text,
                on_tool_event=_print_tool_event,
            )
        )

        prefix = "\nАгент (вопрос): " if result.awaiting_user else "\nАгент: "
        print(f"{prefix}{result.reply}\n")

        if result.task is not None:
            session = _resolve_confirmation(dialog, session, result.task)

        if result.config is not None:
            print("=== Итоговая конфигурация AutoGluon ===")
            print(result.config.model_dump_json(indent=2))
            print("========================================")


async def _print_tool_event(event: ToolUsageEvent) -> None:
    """Печатает событие тула в момент его исполнения, а не в конце хода."""
    print(build_tool_usage_text(event), flush=True)


def _resolve_confirmation(
    dialog: DialogService,
    session: DialogRecord,
    task: TaskDefinition,
) -> DialogRecord:
    """При ожидании подтверждения готовит train; возвращает актуальную сессию."""
    session = dialog.get_dialog(None, session.dialog_id, _CLI_USER_ID)

    if session.status != "awaiting_confirmation":
        return session

    if not _ask_confirmation(task):
        print("Подтверждение не получено: подготовка train не запускалась.\n")
        return session

    try:
        updated = asyncio.run(
            dialog.confirm_task(None, session.dialog_id, _CLI_USER_ID)
        )
    except RawDataMissingError:
        raise SystemExit("Таблица не загружена.") from None
    except DialogError as error:
        print(f"Train не подготовлен: {error}\n")
        return session

    print("Train подготовлен.")
    print("Агенту доступны все инструменты.\n")
    return updated


def is_confirmed(answer: str) -> bool:
    """Распознаёт согласие пользователя."""
    return answer.strip().lower() in _CONFIRM_WORDS


def _ask_confirmation(task: TaskDefinition) -> bool:
    """Показывает постановку задачи и запрашивает подтверждение пользователя."""
    print()
    print("=== Постановка задачи (ожидает подтверждения) ===")
    print(f"Таргет: {task.target}")
    print(f"Тип задачи: {task.problem_type}")
    print("=================================================")

    try:
        answer = input("Подтвердить и подготовить train? [y/N]: ")
    except (EOFError, KeyboardInterrupt):
        print()
        return False

    return is_confirmed(answer)


def main() -> None:
    run_chat()


if __name__ == "__main__":
    main()
