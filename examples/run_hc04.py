import json
import sys
from zipfile import ZipFile
import pandas as pd
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import train_test_split
from worker.automl_backend import evaluate_model, train_from_request


# Оценка риска трудностей с платежами и сравнение порогов на валидации
def main(archive_path):
    with open("examples/hc04_request.json", encoding="utf-8") as file:
        analysis = json.load(file)

    # Условие учебного прогона после уточнения смысла TARGET
    analysis["goal"]["value"] = "Оценить вероятность трудностей с платежами."
    requirements = analysis["requirements"]
    requirements["prediction_output"]["value"] = "Вероятность TARGET=1."
    requirements["error_priority"]["value"] = (
        "Пропустить заявку с трудностями при погашении хуже, "
        "чем назначить лишнюю проверку."
    )

    label = "TARGET"
    features = [
        "NAME_CONTRACT_TYPE",
        "AMT_INCOME_TOTAL",
        "AMT_CREDIT",
        "AMT_ANNUITY",
        "AMT_GOODS_PRICE",
        "FLAG_OWN_CAR",
        "FLAG_OWN_REALTY",
        "DAYS_EMPLOYED",
    ]

    with ZipFile(archive_path) as archive:
        with archive.open("application_train.csv") as file:
            df = pd.read_csv(file, usecols=["SK_ID_CURR", label, *features])

    special_code = df["DAYS_EMPLOYED"].eq(365243)
    df["DAYS_EMPLOYED_SPECIAL"] = special_code
    df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].mask(special_code)

    development, test = train_test_split(
        df, test_size=0.20, random_state=42, stratify=df[label]
    )
    train, val = train_test_split(
        development, test_size=0.125, random_state=42, stratify=development[label]
    )

    profile = {
        "columns": train.columns.tolist(),
        "columns_to_exclude": ["SK_ID_CURR"],
        "target_classes": sorted(train[label].unique().tolist()),
        "positive_class": 1,
    }

    print("Строк для обучения, валидации и теста:", len(train), len(val), len(test))
    predictor, config, settings = train_from_request(
        train, analysis, profile, tuning_data=val
    )
    print("Модель сохранена в:", predictor.path)
    print("Конфигурация:", config)
    assert predictor.positive_class == 1
    assert "SK_ID_CURR" not in predictor.features()

    val_proba = predictor.predict_proba(val.drop(columns=label))[1]
    print("\nЗависимость ошибок от порога на валидации:")
    for threshold in (0.10, 0.20, 0.50):
        flagged = val_proba >= threshold
        recall = recall_score(val[label], flagged, zero_division=0)
        precision = precision_score(val[label], flagged, zero_division=0)
        missed = (val[label].eq(1) & ~flagged).sum()
        print(
            f"Порог {threshold:.2f}: recall={recall:.3f}, precision={precision:.3f}, "
            f"на проверку={flagged.sum()}, пропущено положительных={missed}"
        )

    result = evaluate_model(predictor.path, test, settings)
    print("\nВыбранная модель:", result["model"])
    print(f"ROC AUC на тесте: {result['value']:.6f}")
    if "leaderboard" in result:
        print(result["leaderboard"][["model", "score_val", "score_test"]])

    test_proba = predictor.predict_proba(test.drop(columns=label))[1]
    print("\nПримеры вероятностей TARGET=1:")
    print(test_proba.head().round(4).to_string(index=False))

    if "feature_importance" in result:
        print("\nВажность признаков:")
        print(result["feature_importance"][["importance", "stddev"]].round(5))


if __name__ == "__main__":
    main(sys.argv[1])