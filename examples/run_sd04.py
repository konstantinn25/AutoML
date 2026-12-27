import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from worker.automl_backend import evaluate_model, train_model


def parse_args() -> argparse.Namespace:
    """Чтение пути к архиву и параметров запуска для Student Dropout."""
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", help="Путь к архиву Student Dropout")
    parser.add_argument("model_path", nargs="?", help="Путь к сохранённой модели")
    parser.add_argument("--config", default="examples/sd04.json")

    args = parser.parse_args()
    return args


args = parse_args()

with Path(args.config).open(encoding="utf-8") as config_file:
    scenario = json.load(config_file)

config = scenario["config"]
settings = scenario["settings"]
label = config["label"]

df = pd.read_csv(args.archive, compression="zip", sep=";")

df.columns = df.columns.str.strip()

category_columns = [
    "Marital status",
    "Application mode",
    "Course",
    "Daytime/evening attendance",
    "Previous qualification",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
    "Displaced",
    "Educational special needs",
    "Gender",
    "International",
]
df[category_columns] = df[category_columns].astype(str)

train_data, test_data = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df[label],
)

print("Строк для обучения:", len(train_data))
print("Строк для теста:", len(test_data))

class_shares = pd.DataFrame(
    {
        "Обучение, %": train_data[label].value_counts(normalize=True) * 100,
        "Тест, %": test_data[label].value_counts(normalize=True) * 100,
    }
)
print(class_shares.round(1))

if __name__ == "__main__":
    if args.model_path:
        model_path = args.model_path
    else:
        predictor = train_model(train_data, config)

        model_path = predictor.path
        print("Модель сохранена в:", model_path)

    result = evaluate_model(model_path, test_data, settings, expected_config=config)

    print("Выбранная модель:", result["model"])
    print(f"{result['metric']} на тесте: {result['value']:.4f}")

    if "leaderboard" in result:
        columns = ["model", "score_val", "score_test", *config.get("extra_metrics", [])]
        print(result["leaderboard"][columns])
    elif "extra_metrics" in result:
        print("Дополнительные метрики выбранной модели:", result["extra_metrics"])
