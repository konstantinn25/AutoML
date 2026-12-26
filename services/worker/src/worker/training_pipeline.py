"""Загрузка данных и запуск обучения AutoGluon по идентификатору задания."""

import json
import logging
from math import inf
from pathlib import Path
from typing import Any

import pandas as pd
from automl_db import training
from automl_db.schemas import (
    ClassificationErrors,
    FinishedTraining,
    Metric,
    RegressionErrors,
    SplitSpec,
    TrainingInput,
)
from data_analysis.analysis_utils import real_numeric
from pydantic import JsonValue
from sqlalchemy.orm import Session, sessionmaker

from worker.automl_backend import evaluate_predictor, train_model
from worker.split_storage import load_fit_frames, load_test_frame, resolve_key


def load_training_data(
    factory: sessionmaker[Session], root: Path, job_id: int
) -> tuple[TrainingInput, pd.DataFrame, pd.DataFrame | None]:
    """Загружает настройки и выборки для уже захваченного запуска."""
    with factory() as db:
        inputs = training.load_training_input(db, job_id)

    train, tuning = load_fit_frames(root, inputs)
    validate_targets(inputs.spec, train, tuning)
    return inputs, train, tuning


def validate_targets(
    spec: SplitSpec, train: pd.DataFrame, tuning: pd.DataFrame | None
) -> None:
    """Проверяет таргет до передачи выборок в AutoGluon."""
    label = spec.target
    for name, frame in (("train", train), ("validation", tuning)):
        if frame is None:
            continue
        if label not in frame.columns:
            raise ValueError(f"{name}: отсутствует таргет {label!r}.")
        values = frame[label]
        if values.isna().any():
            raise ValueError(f"{name}: в таргете есть пропуски.")
        if spec.problem_type == "regression" and not real_numeric(values):
            raise ValueError(f"{name}: для регрессии нужен числовой таргет.")
        if real_numeric(values) and values.isin([inf, -inf]).any():
            raise ValueError(f"{name}: в таргете есть бесконечные значения.")

    if spec.problem_type == "regression":
        return

    classes = train[label].unique()
    if spec.problem_type == "binary" and len(classes) != 2:
        raise ValueError("Для binary в train должно быть ровно два класса.")
    if spec.problem_type == "multiclass" and len(classes) < 3:
        raise ValueError("Для multiclass в train должно быть минимум три класса.")
    if tuning is not None and not tuning[label].isin(classes).all():
        raise ValueError("В validation есть классы, отсутствующие в train.")


def prepare_model_path(root: Path, job_id: int) -> tuple[str, Path]:
    """Резервирует новый каталог запуска и возвращает ключ и путь модели."""
    if type(job_id) is not int or job_id < 1:
        raise ValueError("ID запуска должен быть положительным целым числом.")

    models = resolve_key(root, "models")
    directory = models / str(job_id)
    directory.mkdir(parents=True, exist_ok=False)
    return f"models/{job_id}/predictor", directory / "predictor"


def summarize_errors(
    actual: pd.Series, predicted: pd.Series, *, regression: bool
) -> ClassificationErrors | RegressionErrors:
    """Сравнивает прогнозы в порядке строк test, без выравнивания по индексу."""
    rows = len(actual)
    if (
        not rows
        or rows != len(predicted)
        or actual.isna().any()
        or predicted.isna().any()
    ):
        raise ValueError("Для каждой строки test нужны таргет и прогноз.")
    if regression:
        residuals = pd.Series(
            predicted.to_numpy(dtype=float) - actual.to_numpy(dtype=float)
        )
        absolute = residuals.abs()
        return RegressionErrors(
            rows=rows,
            bias=float(residuals.mean()),
            median_absolute_error=float(absolute.median()),
            p90_absolute_error=float(absolute.quantile(0.9)),
        )
    incorrect = int((predicted.to_numpy() != actual.to_numpy()).sum())
    return ClassificationErrors(
        rows=rows, incorrect=incorrect, error_rate=incorrect / rows
    )


def build_training_report(
    evaluation: dict[str, Any], warnings: list[str]
) -> dict[str, JsonValue]:
    """Переносит таблицы отчёта в JSON, сохраняя имена признаков."""
    report: dict[str, JsonValue] = {"warnings": list(warnings)}
    for name in ("leaderboard", "feature_importance"):
        if name not in evaluation:
            continue
        table = evaluation[name]
        if name == "feature_importance":
            table = table.rename_axis("feature").reset_index()
        report[name] = json.loads(table.to_json(orient="records", double_precision=15))
    return report


def _build_result(
    inputs: TrainingInput, key: str, evaluation: dict[str, Any]
) -> FinishedTraining:
    """Собирает проверенный результат для публикации в БД."""
    metrics = [
        Metric(
            dataset_part="test",
            metric_name=evaluation["metric"],
            metric_value=float(evaluation["value"]),
            is_primary=True,
        )
    ]
    for name, value in evaluation.get("extra_metrics", {}).items():
        metrics.append(
            Metric(dataset_part="test", metric_name=name, metric_value=float(value))
        )

    config = inputs.payload.config
    excluded = {inputs.spec.target, *config.get("ignored_columns", [])}
    return FinishedTraining(
        name=evaluation["model"],
        model_path=key,
        feature_schema=[c for c in inputs.files.columns if c.name not in excluded],
        metrics=metrics,
        report=build_training_report(evaluation, inputs.payload.warnings),
    )


def _record_failure(factory: sessionmaker[Session], job_id: int, reason: str) -> None:
    """Записывает отказ в отдельной транзакции, сохраняя исходное исключение."""
    try:
        with factory.begin() as db:
            training.fail_job(db, job_id, reason)
    except Exception as error:
        logging.getLogger(__name__).error(
            "Не удалось записать статус failed для job_id=%s (%s).",
            job_id,
            type(error).__name__,
        )


def run_training_job(
    factory: sessionmaker[Session], root: Path, job_id: int
) -> int | None:
    """Возвращает ID модели или None, если задание не удалось захватить."""
    with factory.begin() as db:
        if not training.claim_job(db, job_id):
            return None

    reason = "Не удалось загрузить или проверить конфигурацию и выборки."
    try:
        inputs, train, tuning = load_training_data(factory, root, job_id)

        reason = "Не удалось подготовить каталог модели."
        try:
            key, path = prepare_model_path(root, job_id)
        except FileExistsError:
            reason = "Каталог запуска уже существует. Перезапись запрещена."
            raise

        reason = "Не удалось обучить модель AutoGluon."
        params = inputs.payload.config
        predictor = train_model(train, params, tuning_data=tuning, model_path=path)
        reason = "Каталог сохранённой модели не соответствует запуску."
        if Path(predictor.path).resolve() != path:
            raise RuntimeError(reason)

        reason = "Не удалось загрузить тестовую выборку."
        test = load_test_frame(root, inputs)
        reason = "Не удалось вычислить метрики или сформировать отчёт."
        evaluation = evaluate_predictor(
            predictor, test, inputs.payload.settings, expected_config=params
        )
        if "leaderboard" in evaluation:
            table = evaluation["leaderboard"].copy()
            for column in ("score_val", "score_test"):
                if column in table:
                    table[column] = predictor.eval_metric.convert_score_to_original(
                        table[column]
                    )
            evaluation["leaderboard"] = table

        target = inputs.spec.target
        analysis = summarize_errors(
            test[target],
            predictor.predict(test.drop(columns=[target])),
            regression=inputs.spec.problem_type == "regression",
        )
        result = _build_result(inputs, key, evaluation)
        result.report["error_analysis"] = analysis.model_dump(mode="json")

        reason = "Не удалось сохранить результаты обучения в базе данных."
        with factory.begin() as db:
            return training.complete_job(db, job_id, result)
    except Exception:
        _record_failure(factory, job_id, reason)
        raise
