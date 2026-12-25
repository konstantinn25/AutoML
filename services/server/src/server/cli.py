"""
Интерактивный терминальный диалог с агентом.

Поддерживает два режима подготовки фактов:

- ``--data PATH``: структурный профиль строится из файла, train готовится
вне графа после подтверждения постановки задачи тулом ``submit_task``;
- --facts PATH: загружаются полностью подготовленные факты.
"""

import argparse
from pathlib import Path

from automl_core.facts import DatasetFacts, prepare_facts
from automl_core.task_definition import TaskDefinition
from data_analysis.archive_io import read_csv_table
from data_analysis.dataset_analysis import profile_dataset
from pandas import DataFrame
from typeguard import check_type

from server.agent.chat import (
    append_user_message,
    extract_reply,
    extract_task_definition,
    extract_worker_payload,
)
from server.agent.graph import build_graph
from server.agent.llm import create_llm
from server.agent.state import AgentState
from server.agent.tool_events import (
    ToolUsageEvent,
    build_tool_usage_text,
)
from server.agent.tools.dataset import dataset_tools
from server.settings import Settings
from server.storage.memory import InMemoryChatStore

_SESSION_ID = "cli-session"
_EXIT_COMMANDS = frozenset({"exit", "quit", "выход"})
_CONFIRM_WORDS = frozenset({"y", "yes", "д", "да"})


def prepare_facts_from_task(
    dataset_id: str,
    current_facts: DatasetFacts,
    df: DataFrame,
    task: TaskDefinition,
) -> DatasetFacts:
    """Готовит полные факты по подтверждённой постановке; вне графа агента.

    Упрощение отладочного CLI: вся загруженная таблица считается train,
    разбиение остаётся за worker в целевой архитектуре.
    """
    return prepare_facts(
        dataset_id,
        current_facts.structure,
        df,
        target=task.target,
        problem_type=task.problem_type,
    )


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


def run_chat() -> None:
    """Запускает интерактивный диалог с агентом в терминале."""
    args = _parse_args()
    settings = Settings()

    if args.data is not None:
        dataset_id = args.dataset_id or args.data.stem
        df = read_csv_table(args.data, sep=args.sep, encoding=args.encoding)

        facts = DatasetFacts(
            dataset_id=dataset_id,
            structure=profile_dataset(
                df, scope="structure", dataset_version=dataset_id
            ),
        )

        print(f"CLI агента AutoML. Датасет: {dataset_id}.")
        print("Train будет подготовлен после подтверждения задачи тулом submit_task.")
    else:
        if not settings.dataset_facts_path:
            raise SystemExit(
                "Нужен --data PATH или --facts PATH с подготовленными фактами."
            )

        facts = DatasetFacts.model_validate_json(
            Path(settings.dataset_facts_path).read_text(encoding="utf-8")
        )

        dataset_id = facts.dataset_id
        df = None

        print(f"CLI агента AutoML. Датасет: {facts.dataset_id}.")

    llm = create_llm(settings)

    graph = build_graph(
        llm=llm,
        max_iterations=settings.agent_max_iterations,
        tools=dataset_tools(facts),
    )

    store = InMemoryChatStore()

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

        messages = append_user_message(store.load_history(_SESSION_ID), text)

        initial: AgentState = {"messages": messages, "iterations": 0}
        final_state: AgentState | None = None

        for mode, payload in graph.stream(initial, stream_mode=["values", "custom"]):
            if mode == "custom" and isinstance(payload, dict):
                if payload.get("type") == "tool_usage":
                    tool_event = ToolUsageEvent.model_validate(payload)
                    print(build_tool_usage_text(tool_event))

            elif mode == "values":
                final_state = check_type(payload, AgentState)

        assert final_state is not None
        state = final_state

        store.save(_SESSION_ID, state["messages"])

        new_messages = state["messages"][len(messages) :]
        config = extract_worker_payload(new_messages)
        task = extract_task_definition(new_messages)

        reply, awaiting_user = extract_reply(state["messages"][-1])

        if not reply:
            reply = "(агент вернул пустой ответ)"

        prefix = "\nАгент (вопрос): " if awaiting_user else "\nАгент: "

        print(f"{prefix}{reply}\n")

        if task is not None and facts.train is None:
            if df is None:
                raise SystemExit("Таблица не загружена.")

            if _ask_confirmation(task):
                facts = prepare_facts_from_task(
                    dataset_id,
                    facts,
                    df,
                    task,
                )

                graph = build_graph(
                    llm=llm,
                    max_iterations=settings.agent_max_iterations,
                    tools=dataset_tools(facts),
                )

                assert facts.train is not None

                print("Train подготовлен.")
                print("Агенту доступны все инструменты.\n")
            else:
                print("Подтверждение не получено: подготовка train не запускалась.\n")

        if config is not None:
            print()
            print("=== Итоговая конфигурация AutoGluon ===")
            print(config.model_dump_json(indent=2))
            print("========================================")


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
