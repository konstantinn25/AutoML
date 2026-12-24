"""Хранилище подготовленных фактов MVP, отдельно от истории диалога."""

from typing import Protocol

from automl_core.facts import DatasetFacts


class DatasetStore(Protocol):
    """Интерфейс для последующей замены памяти на Metadata DB."""

    def get(self, dataset_id: str) -> DatasetFacts | None:
        """Возвращает факты зарегистрированной версии."""
        ...


class InMemoryDatasetStore:
    """Регистрация выполняется доверенным кодом, не через инструменты LLM."""

    def __init__(self) -> None:
        self._facts: dict[str, DatasetFacts] = {}

    def register(self, facts: DatasetFacts) -> None:
        """Регистрирует факты; повторная регистрация под тем же ID запрещена."""
        if facts.dataset_id in self._facts:
            raise ValueError(
                "ID уже зарегистрирован; для новой версии используйте новый ID"
            )

        self._facts[facts.dataset_id] = facts.model_copy(deep=True)

    def get(self, dataset_id: str) -> DatasetFacts | None:
        """Возвращает внутренний профиль только доверенному коду."""
        return self._facts.get(dataset_id)

    def all(self) -> list[DatasetFacts]:
        """Возвращает копии всех зарегистрированных фактов доверенному коду."""
        return [facts.model_copy(deep=True) for facts in self._facts.values()]
