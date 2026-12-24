from pathlib import Path

from automl_core.facts import DatasetFacts

from server.agent.chat import (
    append_user_message,
    extract_reply,
    extract_worker_payload,
)
from server.agent.graph import build_graph
from server.agent.llm import create_llm
from server.agent.state import AgentState
from server.agent.tools.dataset import dataset_tools
from server.settings import Settings
from server.storage.memory import InMemoryChatStore

_SESSION_ID = "cli-session"
_EXIT_COMMANDS = frozenset({"exit", "quit", "выход"})


def run_chat() -> None:
    """Запускает интерактивный диалог с агентом в терминале."""
    settings = Settings()

    if not settings.dataset_facts_path:
        raise SystemExit(
            "Не задан AUTOML_DATASET_FACTS_PATH: агенту нужен подготовленный датасет."
        )

    facts = DatasetFacts.model_validate_json(
        Path(settings.dataset_facts_path).read_text(encoding="utf-8")
    )

    graph = build_graph(
        llm=create_llm(settings),
        max_iterations=settings.agent_max_iterations,
        tools=dataset_tools(facts),
    )

    store = InMemoryChatStore()

    print(f"CLI агента AutoML. Датасет: {facts.dataset_id}.")
    print("Пустая строка или 'exit' - выход.\n")

    while True:
        try:
            text = input(">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not text or text.lower() in _EXIT_COMMANDS:
            return

        messages = append_user_message(store.load_history(_SESSION_ID), text)

        initial: AgentState = {"messages": messages, "iterations": 0}
        state = graph.invoke(initial)

        store.save(_SESSION_ID, state["messages"])

        new_messages = state["messages"][len(messages) :]
        config = extract_worker_payload(new_messages)

        reply, awaiting_user = extract_reply(state["messages"][-1])

        if not reply:
            reply = "(агент вернул пустой ответ)"

        prefix = "Агент (вопрос): " if awaiting_user else "Агент: "

        print(f"{prefix}{reply}\n")

        if config is not None:
            print()
            print("=== Итоговая конфигурация AutoGluon ===")
            print(config.model_dump_json(indent=2))
            print("========================================")


def main() -> None:
    run_chat()


if __name__ == "__main__":
    main()
