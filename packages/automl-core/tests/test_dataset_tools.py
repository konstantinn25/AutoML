"""Юнит-тесты читаемых инструментов и подготовительного контракта конфигуратора."""

import pandas as pd
import pytest
from automl_core.configuration_builder import build_base_config
from automl_core.facts import prepare_facts
from automl_core.training_request import TrainingRequest
from data_analysis.data_quality import DataIssue
from data_analysis.dataset_analysis import get_class_balance, profile_dataset
from data_analysis.dataset_profile import DatasetProfile
from data_analysis.dataset_tools import (
    ConfigurationProfile,
    build_configuration_profile,
    class_balance_for_agent,
    detect_outliers,
    get_column_statistics,
    get_correlations,
    get_missingness_pattern,
)

ROWS = 40


@pytest.fixture()
def train_frame() -> pd.DataFrame:
    """Обучающая таблица с числовым, идентификационным и категориальным столбцом."""
    return pd.DataFrame(
        {
            "label": [0, 1] * (ROWS // 2),
            "score": [float(i) for i in range(ROWS)],
            "customer_id": [i // 2 for i in range(ROWS)],
            "note": [f"note{i % 3}" for i in range(ROWS)],
        }
    )


@pytest.fixture()
def train_profile(train_frame: pd.DataFrame) -> DatasetProfile:
    return profile_dataset(train_frame, scope="train")


def test_get_column_statistics_hides_extremes(train_profile: DatasetProfile) -> None:
    """Агрегаты отдаются без экстремумов и с top_counts."""
    stats = get_column_statistics(train_profile, "score")

    assert stats.dtype == "float64"
    assert stats.n_unique == ROWS
    assert stats.sampled is False
    assert stats.missing_share == 0.0
    assert stats.numeric is not None
    assert stats.numeric.minimum is None
    assert stats.numeric.maximum is None
    assert stats.numeric.mean == pytest.approx((ROWS - 1) / 2)
    assert stats.top_counts is not None and len(stats.top_counts) == 10
    assert stats.top_values is None


def test_get_column_statistics_include_values(train_profile: DatasetProfile) -> None:
    """Доверенный режим раскрывает экстремумы и значения категорий."""
    stats = get_column_statistics(train_profile, "score", include_values=True)

    assert stats.numeric is not None
    assert stats.numeric.minimum == 0.0
    assert stats.numeric.maximum == float(ROWS - 1)

    note = get_column_statistics(train_profile, "note", include_values=True)
    assert note.top_values is not None and len(note.top_values) == 3


def test_get_column_statistics_small_sample_minimal(train_frame: pd.DataFrame) -> None:
    """Малая выборка: агрегаты заменяются счётчиками конечных значений."""
    small = train_frame.head(10)
    profile = profile_dataset(small, scope="train")
    stats = get_column_statistics(profile, "score")

    assert stats.numeric is not None
    assert stats.numeric.finite_count == 10
    assert stats.numeric.mean is None


def test_get_column_statistics_hides_identifier_columns(
    train_profile: DatasetProfile,
) -> None:
    """Для колонок с ролью идентификатора/группы числовые агрегаты скрыты."""
    stats = get_column_statistics(train_profile, "customer_id")

    assert stats.numeric is None
    assert stats.top_counts is None


def test_get_column_statistics_requires_train(train_frame: pd.DataFrame) -> None:
    """Структурный профиль не проходит без доверенного режима."""
    structure = profile_dataset(train_frame, scope="structure")

    with pytest.raises(ValueError):
        get_column_statistics(structure, "score")


def test_detect_outliers_share_projection(
    train_frame: pd.DataFrame, train_profile: DatasetProfile
) -> None:
    """Выбросы отдаются долями; полные границы только в доверенном режиме."""
    report = detect_outliers(train_profile, "score")

    assert report.finite_count == ROWS
    assert report.iqr is not None
    assert report.iqr.count == 0
    assert report.zscore is not None
    assert report.iqr_details is None

    detailed = detect_outliers(train_profile, "score", include_values=True)
    assert detailed.iqr_details is not None
    assert detailed.iqr_details.count == 0

    structure = profile_dataset(train_frame.head(10), scope="structure")

    with pytest.raises(ValueError):
        detect_outliers(structure, "score")


def test_get_missingness_pattern_guards(
    train_frame: pd.DataFrame, train_profile: DatasetProfile
) -> None:
    """for_agent требует train; для train возвращается сохранённая сводка."""
    structure = profile_dataset(train_frame, scope="structure")

    with pytest.raises(ValueError):
        get_missingness_pattern(structure, for_agent=True)

    overview = get_missingness_pattern(train_profile, for_agent=True)

    assert overview.scope == "train"
    assert overview.high_missingness == {}
    assert overview.pattern is not None


def test_class_balance_for_agent_masks_labels(train_profile: DatasetProfile) -> None:
    """Неразрешённые метки скрыты за индексами, разрешённые раскрыты."""
    balance = get_class_balance(train_profile, "label")
    masked = class_balance_for_agent(balance)

    assert [item.value for item in masked.classes] == [None, None]
    assert [item.class_index for item in masked.classes] == [0, 1]

    approved = class_balance_for_agent(balance, approved_labels=[1])
    assert [item.value for item in approved.classes] == [None, 1]


def test_class_balance_for_agent_requires_train(
    train_frame: pd.DataFrame, train_profile: DatasetProfile
) -> None:
    """Баланс не-train области и выборки отклоняются."""
    structure = profile_dataset(train_frame, scope="structure")
    structure_balance = get_class_balance(structure, "label")

    with pytest.raises(ValueError):
        class_balance_for_agent(structure_balance)

    sampled = train_profile.model_copy(update={"source_n_rows": ROWS * 2})
    sampled_balance = get_class_balance(sampled, "label").model_copy(
        update={"sampled": True}
    )

    with pytest.raises(ValueError):
        class_balance_for_agent(sampled_balance)


def test_get_correlations_top_pairs(train_frame: pd.DataFrame) -> None:
    """Топ корреляций и связи с числовым таргетом восстанавливаются."""
    result = get_correlations(train_frame, "score", problem_type="regression")

    assert result.rows_checked == ROWS
    assert result.target_encoding == "numeric"
    assert result.numeric_columns == 2
    assert len(result.pairs) == 1
    assert result.pairs[0].columns == ("label", "customer_id")
    assert result.target_pairs[0].columns == ("customer_id", "score")
    assert result.target_pairs[0].pearson_r > 0.99


def test_get_correlations_encodings(train_frame: pd.DataFrame) -> None:
    """Бинарный текстовый и мультиклассовый таргеты кодируются по правилам."""
    binary = train_frame.copy()
    binary["target"] = ["a", "b"] * (ROWS // 2)
    result = get_correlations(binary, "target", problem_type="binary")

    assert result.target_encoding == "binary_first_seen_0_1"

    multiclass = train_frame.copy()
    multiclass["target"] = ["a", "b", "c"] * (ROWS // 3) + ["a"]
    multi_result = get_correlations(multiclass, "target", problem_type="multiclass")

    assert multi_result.target_encoding == "not_applicable_multiclass"
    assert multi_result.target_pairs == []


def test_get_correlations_validates_input(train_frame: pd.DataFrame) -> None:
    """Некорректные лимиты, таргет и выбор колонок отклоняются."""
    with pytest.raises(ValueError):
        get_correlations(train_frame, top_n=0)

    with pytest.raises(ValueError):
        get_correlations(train_frame, max_rows=29)

    with pytest.raises(ValueError):
        get_correlations(train_frame, "absent", problem_type="regression")

    with pytest.raises(ValueError):
        get_correlations(train_frame, "score")

    with pytest.raises(ValueError):
        get_correlations(train_frame, columns=["note"])


def test_build_configuration_profile_happy_path(train_profile: DatasetProfile) -> None:
    """Согласованные решения превращаются в конфигурационный профиль."""
    balance = get_class_balance(train_profile, "label")
    config_profile = build_configuration_profile(
        train_profile, label="label", problem_type="binary", balance=balance
    )

    assert config_profile.target_classes is not None
    assert set(config_profile.target_classes) == {0, 1}
    assert config_profile.positive_class is None
    assert config_profile.columns_to_exclude == []
    assert set(config_profile.columns) == set(train_profile.columns)


def test_build_configuration_profile_positive_class(
    train_profile: DatasetProfile,
) -> None:
    """Положительный класс сверяется с классами таргета с учётом типов."""
    balance = get_class_balance(train_profile, "label")
    valid = build_configuration_profile(
        train_profile,
        label="label",
        problem_type="binary",
        balance=balance,
        positive_class=1,
    )

    assert valid.positive_class == 1

    with pytest.raises(ValueError):
        build_configuration_profile(
            train_profile,
            label="label",
            problem_type="binary",
            balance=balance,
            positive_class=True,
        )


def test_build_configuration_profile_rejects_invalid(
    train_profile: DatasetProfile,
) -> None:
    """Структурный профиль, чужой баланс и плохой таргет отклоняются."""
    balance = get_class_balance(train_profile, "label")
    with pytest.raises(ValueError):
        build_configuration_profile(
            train_profile.model_copy(update={"scope": "structure"}),
            label="label",
            problem_type="binary",
            balance=balance,
        )

    with pytest.raises(ValueError):
        build_configuration_profile(
            train_profile.model_copy(update={"source_n_rows": ROWS * 2}),
            label="label",
            problem_type="binary",
            balance=balance,
        )

    with pytest.raises(ValueError):
        build_configuration_profile(
            train_profile, label="absent", problem_type="binary", balance=balance
        )

    with pytest.raises(ValueError):
        build_configuration_profile(
            train_profile, label="label", problem_type="clustering", balance=balance
        )

    with pytest.raises(ValueError):
        build_configuration_profile(
            train_profile, label="label", problem_type="binary", balance=None
        )

    wrong_target = get_class_balance(train_profile, "score")

    with pytest.raises(ValueError):
        build_configuration_profile(
            train_profile, label="label", problem_type="binary", balance=wrong_target
        )

    with pytest.raises(ValueError):
        build_configuration_profile(
            train_profile,
            label="label",
            problem_type="binary",
            balance=balance,
            positive_class=1,
            target_mapping={"label": "score"},
        )

    with pytest.raises(ValueError):
        build_configuration_profile(
            train_profile,
            label="label",
            problem_type="binary",
            balance=balance,
            approved_exclusions={"label": "Нельзя"},
        )

    with pytest.raises(ValueError):
        build_configuration_profile(
            train_profile,
            label="label",
            problem_type="binary",
            balance=balance,
            approved_exclusions={"absent": "Нет колонки"},
        )


def test_build_configuration_profile_regression(train_profile: DatasetProfile) -> None:
    """Регрессия не требует баланс и отклоняет положительный класс."""
    profile = build_configuration_profile(
        train_profile, label="score", problem_type="regression"
    )

    assert profile.target_classes is None

    with pytest.raises(ValueError):
        build_configuration_profile(
            train_profile,
            label="score",
            problem_type="regression",
            positive_class=1,
        )


def test_build_configuration_profile_missing_labels() -> None:
    """Таргет с пропусками не принимается: нужна подготовка train."""
    frame = pd.DataFrame({"label": [0.0, None, 1.0, 1.0], "x": [1.0, 2.0, 3.0, 4.0]})
    profile = profile_dataset(frame, scope="train")

    with pytest.raises(ValueError):
        build_configuration_profile(profile, label="label", problem_type="binary")


def test_build_configuration_profile_merges_confirmed_issues(
    train_profile: DatasetProfile,
) -> None:
    """Подтверждённая недоступность признака становится исключением."""
    issue = DataIssue(
        code="unavailable_at_prediction",
        columns=["score"],
        status="confirmed",
        severity="critical",
        reason="Недоступен на момент прогноза",
        recommendation="Исключить",
    )

    profile = build_configuration_profile(
        train_profile,
        label="label",
        problem_type="binary",
        balance=get_class_balance(train_profile, "label"),
        issues=[issue],
    )

    assert profile.columns_to_exclude == ["score"]
    assert profile.exclusion_reasons["score"] == "Недоступен на момент прогноза"


def test_configuration_profile_feeds_base_config(train_profile: DatasetProfile) -> None:
    """Шов с конфигуратором: контракт агента и профиль без промежуточных словарей."""
    config_profile = build_configuration_profile(
        train_profile,
        label="label",
        problem_type="binary",
        balance=get_class_balance(train_profile, "label"),
        approved_exclusions={"customer_id": "Идентификатор"},
    )

    request = TrainingRequest(task_type="binary", target="label", eval_metric="roc_auc")
    config = build_base_config(request, config_profile)

    assert config["label"] == "label"
    assert config["problem_type"] == "binary"
    assert config["eval_metric"] == "roc_auc"
    assert config["time_limit"] == 600
    assert config["num_cpus"] == "auto"
    assert config["num_gpus"] == 0
    assert config["presets"] == "medium_quality"
    assert config["validation_procedure"] == "auto"
    assert config["ignored_columns"] == ["customer_id"]


def test_configuration_profile_model_round_trip(train_profile: DatasetProfile) -> None:
    """Конфигурационный профиль сериализуется без потерь."""
    config_profile = build_configuration_profile(
        train_profile,
        label="label",
        problem_type="binary",
        balance=get_class_balance(train_profile, "label"),
    )

    restored = ConfigurationProfile.model_validate_json(
        config_profile.model_dump_json()
    )

    assert restored == config_profile


def test_prepare_facts_rejects_task_mismatch() -> None:
    """Несогласованные тип задачи и таргет отклоняются до профилирования."""
    frame = pd.DataFrame({"label": [0, 1, 0, 1], "x": [1.0, 2.0, 3.0, 4.0]})
    with pytest.raises(ValueError):
        prepare_facts(
            "mismatch", None, frame, target="label", problem_type="regression"
        )

    multiclass = pd.DataFrame({"label": [0, 1, 2, 0], "x": [1.0, 2.0, 3.0, 4.0]})
    with pytest.raises(ValueError):
        prepare_facts(
            "mismatch", None, multiclass, target="label", problem_type="binary"
        )
