from server.agent.chat import append_user_message, extract_config, extract_reply
from server.agent.graph import build_graph
from server.agent.llm import create_llm
from server.settings import Settings
from server.storage.memory import InMemoryChatStore

_SESSION_ID = "cli-session"
_EXIT_COMMANDS = frozenset({"exit", "quit", "выход"})


def run_chat() -> None:
    """Запускает интерактивный диалог с агентом в терминале"""
    settings = Settings()

    graph = build_graph(
        llm=create_llm(settings),
        max_iterations=settings.agent_max_iterations,
    )

    store = InMemoryChatStore()

    print("CLI агента AutoML. Пустая строка или 'exit' - выход.\n")

    while True:
        try:
            text = input(">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not text or text.lower() in _EXIT_COMMANDS:
            return

        messages = append_user_message(store.load_history(_SESSION_ID), text)

        state = graph.invoke({"messages": messages, "iterations": 0})

        store.save(_SESSION_ID, state["messages"])

        new_messages = state["messages"][len(messages) :]
        config = extract_config(new_messages)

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
