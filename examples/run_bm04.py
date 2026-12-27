import json
import sys
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
from sklearn.model_selection import train_test_split
from worker.automl_backend import evaluate_model, train_model


def main(archive_path: str) -> None:
    """Обучение и оценка модели отклика клиента по данным до первого звонка."""
    with Path("examples/bm04.json").open(encoding="utf-8") as config_file:
        scenario = json.load(config_file)

    config = scenario["config"]
    label = config["label"]

    with (
        ZipFile(archive_path) as outer,
        ZipFile(BytesIO(outer.read("bank.zip"))) as inner,
        inner.open("bank-full.csv") as file,
    ):
        df = pd.read_csv(file, sep=";")

    train_data, test_data = train_test_split(
        df,
        test_size=0.2,
        random_state=42,
        stratify=df[label],
    )
    print("Строк для обучения:", len(train_data))
    print("Строк для теста:", len(test_data))

    predictor = train_model(train_data, config)
    print("Модель сохранена в:", predictor.path)
    print("Положительный класс:", predictor.positive_class)
    print("Признаки модели:", predictor.features())

    assert predictor.positive_class == "yes"
    assert set(config["ignored_columns"]).isdisjoint(predictor.features())

    result = evaluate_model(predictor.path, test_data, scenario["settings"])
    print("Выбранная модель:", result["model"])
    print(f"{result['metric']} на тесте: {result['value']:.4f}")

    if "leaderboard" in result:
        print(result["leaderboard"][["model", "score_val", "score_test"]])


if __name__ == "__main__":
    main(sys.argv[1])
