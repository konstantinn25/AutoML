"""Юнит-тесты предупреждений качества и сигналов утечек."""

from collections.abc import Mapping
from typing import Literal, cast

import numpy as np
import pandas as pd
import pytest
from data_analysis.data_quality import (
    DataIssue,
    detect_leakage,
    detect_problematic_features,
)
from data_analysis.dataset_analysis import profile_dataset

N = 200


@pytest.fixture()
def quality_frame() -> pd.DataFrame:
    """Таблица, в которой представлено каждое предупреждение качества."""
    return pd.DataFrame(
        {
            "empty": [np.nan] * N,
            "sparse": [np.nan] * 120 + [float(i) for i in range(80)],
            "const": ["x"] * N,
            "dominant": ["x"] * (N - 1) + ["y"],
            "row_id": list(range(N)),
            "user": ["u1", "u2"] * (N // 2),
            "wide": [f"cat{i}" for i in range(150)] + ["cat0"] * (N - 150),
            "special": [-999] * 5 + list(range(N - 5)),
            "inf_col": [np.inf] + [1.0] * (N - 1),
            "dup_a": [1_000_000 + i for i in range(N)],
            "dup_b": [1_000_000 + i for i in range(N)],
        }
    )


def test_detect_problematic_features_covers_all_codes(
    quality_frame: pd.DataFrame,
) -> None:
    """Каждое правило качества находит своего кандидата."""
    profile = profile_dataset(quality_frame, scope="train")
    issues = detect_problematic_features(profile)
    codes = {issue.code for issue in issues}
    expected = {
        "all_missing",
        "high_missingness",
        "constant",
        "near_constant",
        "identifier_candidate",
        "group_candidate",
        "high_cardinality",
        "special_values",
        "infinite_values",
        "duplicate_features",
    }
    assert expected <= codes

    all_missing = next(issue for issue in issues if issue.code == "all_missing")
    assert all_missing.columns == ["empty"]

    identifier = next(issue for issue in issues if issue.code == "identifier_candidate")
    assert identifier.columns == ["row_id"]
    assert identifier.status == "suspected"

    duplicate = next(issue for issue in issues if issue.code == "duplicate_features")
    assert set(duplicate.columns) == {"dup_a", "dup_b"}


def test_detect_problematic_features_excludes_target(
    quality_frame: pd.DataFrame,
) -> None:
    """Таргет исключён из проверок признаков."""
    profile = profile_dataset(quality_frame, scope="train")
    issues = detect_problematic_features(profile, target="const")
    assert not any(
        issue.code == "constant" and "const" in issue.columns for issue in issues
    )


def test_detect_problematic_features_validates_input(
    quality_frame: pd.DataFrame,
) -> None:
    """Неизвестный таргет и изменённая таблица отклоняются."""
    profile = profile_dataset(quality_frame, scope="train")
    with pytest.raises(ValueError):
        detect_problematic_features(profile, target="absent")

    mutated = quality_frame.copy()
    mutated.loc[0, "const"] = "changed"

    with pytest.raises(ValueError):
        detect_problematic_features(profile, mutated)


def test_duplicate_rows_issue() -> None:
    """Повторные строки фиксируются профилем и попадают в предупреждения."""
    frame = pd.DataFrame({"a": [1, 2, 1], "b": [3, 4, 3], "c": [5, 6, 5]})
    profile = profile_dataset(frame, scope="train")
    assert profile.n_duplicate_rows == 1

    issues = detect_problematic_features(profile)
    assert any(issue.code == "duplicate_rows" for issue in issues)


@pytest.fixture()
def binary_frame() -> pd.DataFrame:
    """Бинарная задача с копией таргета, прокси и пропуском-прокси."""
    y = [0, 1] * 50
    flip = list(y)
    flip[10] = 1 - flip[10]
    flip[11] = 1 - flip[11]
    return pd.DataFrame(
        {
            "target": y,
            "copy": y,
            "flip": flip,
            "na_proxy": [1.0 if value == 0 else np.nan for value in y],
            "double": [value * 2.0 for value in y],
            "noise": [float(i % 7) for i in range(100)],
        }
    )


def test_detect_leakage_finds_signals(binary_frame: pd.DataFrame) -> None:
    """Копия таргета, прокси класса и пропуск-прокси обнаруживаются."""
    issues = detect_leakage(binary_frame, "target", problem_type="binary")
    codes = {issue.code for issue in issues}
    assert {"target_copy", "class_proxy", "missingness_proxy"} <= codes

    copy_issue = next(issue for issue in issues if issue.code == "target_copy")
    assert copy_issue.columns == ["copy"]
    assert copy_issue.severity == "critical"

    proxy = next(issue for issue in issues if issue.code == "class_proxy")
    assert proxy.columns == ["flip"]
    assert proxy.evidence["purity"] == pytest.approx(0.98)


def test_detect_leakage_high_correlation(binary_frame: pd.DataFrame) -> None:
    """Сильная линейная связь с числовым таргетом отмечается."""
    issues = detect_leakage(binary_frame, "target", problem_type="binary")
    correlation = next(
        issue for issue in issues if issue.code == "high_target_correlation"
    )

    assert correlation.columns == ["double"]
    assert correlation.evidence["pearson_r"] == pytest.approx(1.0)


def test_detect_leakage_feature_availability(binary_frame: pd.DataFrame) -> None:
    """Доступность признаков превращается в статусы предупреждений."""
    issues = detect_leakage(
        binary_frame,
        "target",
        problem_type="binary",
        feature_availability={"copy": False, "noise": None},
    )
    unavailable = next(
        issue for issue in issues if issue.code == "unavailable_at_prediction"
    )
    assert unavailable.columns == ["copy"]
    assert unavailable.status == "confirmed"

    unknown = next(issue for issue in issues if issue.code == "availability_unknown")
    assert unknown.columns == ["noise"]

    unchecked = next(
        issue for issue in issues if issue.code == "availability_unchecked"
    )
    assert set(unchecked.columns) == {"flip", "na_proxy", "double"}


def test_detect_leakage_is_deterministic(binary_frame: pd.DataFrame) -> None:
    """Повторный вызов даёт идентичный список предупреждений."""
    first = detect_leakage(binary_frame, "target", problem_type="binary")
    second = detect_leakage(binary_frame, "target", problem_type="binary")

    assert first == second


@pytest.fixture()
def regression_frame() -> pd.DataFrame:
    """Регрессия с таргетом-суммой двух признаков."""
    a = list(range(100))
    b = [float(i * 2) for i in range(100)]
    return pd.DataFrame({"target": [a[i] + b[i] for i in range(100)], "a": a, "b": b})


def test_detect_leakage_target_sum(regression_frame: pd.DataFrame) -> None:
    """Сумма двух признаков, совпадающая с таргетом, обнаруживается."""
    issues = detect_leakage(regression_frame, "target", problem_type="regression")
    sums = [issue for issue in issues if issue.code == "target_sum"]

    assert len(sums) == 1
    assert set(sums[0].columns) == {"a", "b"}
    assert sums[0].severity == "critical"


def test_detect_leakage_target_sum_large_integers() -> None:
    """Большие целые проверяются без потери точности (ветка Fraction)."""
    a = [2**53 + i for i in range(100)]
    b = [float(i % 3) for i in range(100)]
    frame = pd.DataFrame(
        {"target": [a[i] + int(b[i]) for i in range(100)], "a": a, "b": b}
    )

    issues = detect_leakage(frame, "target", problem_type="regression")

    assert any(
        issue.code == "target_sum" and set(issue.columns) == {"a", "b"}
        for issue in issues
    )


def test_detect_leakage_pair_screen_limit() -> None:
    """Ограничение парных проверок фиксируется отдельным предупреждением."""
    frame = pd.DataFrame(
        {
            "target": [float(i) for i in range(100)],
            **{f"f{i}": [float(j) + i for j in range(100)] for i in range(25)},
        }
    )

    issues = detect_leakage(frame, "target", problem_type="regression")
    limited = next(issue for issue in issues if issue.code == "pair_screen_limited")

    assert limited.evidence["total_numeric_columns"] == 25


def test_detect_leakage_validates_input(binary_frame: pd.DataFrame) -> None:
    """Несогласованные параметры задачи и доступности отклоняются."""
    with pytest.raises(ValueError):
        detect_leakage(binary_frame, "target", problem_type="regression")

    with pytest.raises(ValueError):
        detect_leakage(binary_frame, "target", problem_type="multiclass")

    with pytest.raises(ValueError):
        detect_leakage(binary_frame, "absent", problem_type="binary")

    with pytest.raises(ValueError):
        detect_leakage(
            binary_frame, "target", problem_type="binary", max_pair_columns=1
        )

    with pytest.raises(ValueError):
        detect_leakage(
            binary_frame,
            "target",
            problem_type="binary",
            feature_availability={"ghost": False},
        )

    # Значение 1 нарушает контракт доступности; проверяется рантайм-отказ,
    # поэтому литерал явно приводится к типу параметра.
    invalid_availability = cast("Mapping[str, bool | None]", {"noise": 1})
    with pytest.raises(ValueError):
        detect_leakage(
            binary_frame,
            "target",
            problem_type="binary",
            feature_availability=invalid_availability,
        )

    with pytest.raises(ValueError):
        detect_leakage(
            binary_frame,
            "target",
            problem_type="binary",
            feature_availability={"copy": False},
            pair_columns=["copy", "copy"],
        )


def test_detect_leakage_regression_requires_numeric_target() -> None:
    """Регрессия с текстовым таргетом отклоняется."""
    frame = pd.DataFrame({"target": ["a"] * 100, "x": [1.0] * 100})
    with pytest.raises(ValueError):
        detect_leakage(frame, "target", problem_type="regression")


def test_data_issue_model() -> None:
    """Предупреждение хранит статус, серьёзность и evidence без сырых значений."""
    issue = DataIssue(
        code="test",
        columns=["a"],
        status="suspected",
        severity="warning",
        reason="Причина",
        recommendation="Рекомендация",
        evidence={"share": 0.5},
    )

    assert issue.model_dump()["evidence"] == {"share": 0.5}

    # Недопустимый статус отклоняется моделью; cast обходит статическую
    # проверку литерала, чтобы добраться до рантайм-валидации.
    with pytest.raises(ValueError):
        DataIssue(
            code="test",
            columns=["a"],
            status=cast("Literal['observed', 'suspected', 'confirmed']", "unknown"),
            severity="warning",
            reason="Причина",
            recommendation="Рекомендация",
        )
