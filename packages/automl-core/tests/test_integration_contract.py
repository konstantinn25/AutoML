"""Контракт подготовки фактов, выдачи LLM и конфигурации worker."""

import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest
from automl_core.agent_config import (
    TrainingRequest,
    WorkerPayload,
    build_worker_payload,
)
from automl_core.facts import (
    DatasetFacts,
    dataset_summary,
    outliers,
    prepare_facts,
    statistics,
)
from automl_core.paging import TOOL_BYTES, json_bytes, page
from automl_core.tool_results import (
    balance_page,
    correlations_page,
    issues_page,
    missingness_page,
    search_page,
)
from data_analysis.analysis_utils import frame_fingerprint
from data_analysis.archive_io import read_csv_table
from data_analysis.dataset_analysis import profile_dataset
from data_analysis.dataset_profile import ColumnProfile, DatasetProfile
from pydantic import ValidationError


@pytest.fixture
def facts() -> DatasetFacts:
    """Таблица с прокси, пропусками, группами и чувствительными метками."""
    rng = np.random.default_rng(42)
    y = ["private-negative", "positive"] * 50
    full = pd.DataFrame({"customer_id": range(100), "label": y,
                         "proxy": y, "category": ["private-category"] * 100,
                         "x": rng.normal(size=100), "missing": [np.nan] * 80 + [1.] * 20})
    structure = profile_dataset(full, scope="structure", dataset_version="v1")
    return prepare_facts("dataset1", structure, full.iloc[:80].copy(), target="label",
                         problem_type="binary", approved_labels=["positive"],
                         feature_availability={"proxy": False})


def test_facts_serialization_and_source_split(facts: DatasetFacts) -> None:
    """Профиль и train сериализуются раздельно, исходная таблица отсутствует."""
    restored = DatasetFacts.model_validate_json(facts.model_dump_json())
    assert restored == facts
    assert restored.structure.n_rows == 100
    assert restored.train is not None and restored.train.n_rows == 80
    assert restored.structure.dataset_version == restored.train.dataset_version
    assert "df" not in restored.model_dump()


def test_no_raw_values_in_agent_results(facts: DatasetFacts) -> None:
    """Метки и категории, не разрешённые явно, не уходят в LLM."""
    results = [dataset_summary(facts), search_page(facts), balance_page(facts, "label"),
               statistics(facts, "category"), outliers(facts, "x"),
               missingness_page(facts), correlations_page(facts),
               issues_page(facts, source="quality"), issues_page(facts, source="leakage")]
    for result in results:
        assert json_bytes(result) <= TOOL_BYTES
        serialized = json.dumps(result, ensure_ascii=False)
        assert "private-negative" not in serialized
        assert "private-category" not in serialized
    assert any(item.get("value") == "positive" for item in results[2]["items"])
    assert results[2]["n_labeled"] == 80


def test_all_columns_accessible_without_full_profile() -> None:
    """2141 колонка доступны страницами; размер сводки не зависит от ширины."""
    column = ColumnProfile(dtype="float64", kind="numeric", n_missing=0,
                           n_unique=2, max_frequency=1)
    profile = DatasetProfile(scope="structure", n_rows=2, n_duplicate_rows=0,
                             columns={f"L0_S0_F{i}": column for i in range(2141)})
    data = DatasetFacts(dataset_id="wide", structure=profile)
    assert json_bytes(dataset_summary(data)) < 1000
    offset = 0
    names: list[str] = []
    while True:
        result = search_page(data, offset=offset, limit=50)
        assert json_bytes(result) <= TOOL_BYTES
        names.extend(item["name"] for item in result["items"])
        if result["next_offset"] is None:
            break
        offset = result["next_offset"]
    assert names == list(profile.columns)
    assert search_page(data, query="L0_S0_F2140")["total"] == 1
    assert search_page(data, offset=10) == search_page(data, offset=10)


def test_train_tools_refuse_structure_only() -> None:
    """Не подменяют train статистиками исходного датасета."""
    structure = profile_dataset(pd.DataFrame({"target": [0, 1], "x": [2, 3]}), scope="structure")
    facts = DatasetFacts(dataset_id="only-structure", structure=structure)
    with pytest.raises(ValueError, match="train|обучающую"):
        statistics(facts, "x")
    with pytest.raises(ValueError):
        balance_page(facts, "target")
    with pytest.raises(ValueError):
        build_worker_payload(facts, TrainingRequest(task_type="binary", target="target"))


def test_worker_config_reuses_team_builder(facts: DatasetFacts) -> None:
    """Применяет default worker, проверяет метрику и согласованные исключения."""
    payload = build_worker_payload(facts, TrainingRequest(task_type="binary", target="label",
                                    positive_class="positive", excluded_columns=["customer_id"],
                                    num_cpus=2, return_feature_importance=False,
                                    extra_metrics=["accuracy"], time_limit=60))
    assert payload.config["label"] == "label"
    assert payload.config["problem_type"] == "binary"
    assert payload.config["eval_metric"] == "roc_auc"
    assert payload.config["num_cpus"] == 2
    assert payload.config["num_gpus"] == 0
    assert payload.config["time_limit"] == 60
    assert payload.config["ignored_columns"] == ["customer_id", "proxy"]
    assert payload.config["positive_class"] == "positive"
    assert payload.settings["return_feature_importance"] is False
    assert WorkerPayload.model_validate_json(payload.model_dump_json()) == payload


@pytest.mark.parametrize("overrides", [
    {"target": "absent"}, {"task_type": "regression"}, {"eval_metric": "r2"},
    {"excluded_columns": ["label"]}, {"positive_class": "unknown"},
    {"validation_procedure": "bagging", "num_bag_folds": 1},
    {"required_features": ["proxy"]}, {"extra_metrics": ["accuracy", "accuracy"]},
])
def test_worker_config_rejects_conflicts(
    facts: DatasetFacts, overrides: dict[str, object]
) -> None:
    """Не принимает неподтверждённый таргет, неверные метрики и конфликты."""
    with pytest.raises(ValueError):
        build_worker_payload(facts, TrainingRequest.model_validate({"task_type": "binary", "target": "label", **overrides}))


def test_strict_training_request() -> None:
    """Схема не преобразует логические значения в число CPU."""
    with pytest.raises(ValidationError):
        TrainingRequest(task_type="binary", target="label", num_cpus=True)


def test_regression_payload() -> None:
    """Для регрессии не требует баланса, сохраняет настройки валидации."""
    train = pd.DataFrame({"x": np.arange(60), "price": np.arange(60) * 2.5})
    facts = prepare_facts("regression", None, train, target="price", problem_type="regression")
    payload = build_worker_payload(facts, TrainingRequest(task_type="regression", target="price",
                                  eval_metric="mean_absolute_error", validation_procedure="holdout", holdout_frac=.2))
    assert facts.balance is None
    assert payload.config["holdout_frac"] == .2
    assert payload.config["eval_metric"] == "mean_absolute_error"
    assert payload.train_fingerprint == frame_fingerprint(train)


def test_page_bytes_unicode_and_no_omissions() -> None:
    """Лимит учитывает UTF-8, страницы без пропусков."""
    items = [{"reason": "проверка" * 50, "i": i} for i in range(100)]
    offset = 0
    seen = []
    while True:
        result = page(items, offset=offset, limit=50)
        assert json_bytes(result) <= TOOL_BYTES
        seen.extend(result["items"])
        if result["next_offset"] is None:
            break
        offset = result["next_offset"]
    assert seen == items
    with pytest.raises(ValueError, match="Одна запись"):
        page(["я" * 5000])


def test_prepared_zip(tmp_path: Path) -> None:
    """Загрузка выбранного CSV, без распаковки архива на диск."""
    path = tmp_path / "train.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr("train.csv", "target,x\n0,2\n1,3\n")
        archive.writestr("other.csv", "a,b\n1,2\n")
    with pytest.raises(ValueError, match="конкретный CSV"):
        read_csv_table(path)
    df = read_csv_table(path, member="train.csv")
    facts = prepare_facts("zip", None, df, target="target", problem_type="binary")
    assert facts.train is not None and facts.train.n_rows == 2
