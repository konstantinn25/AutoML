import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from worker.automl_backend import evaluate_model, train_model


def main(archive_path: str, scenario_id: str) -> None:
    """Проверка прогноза цены дома на случайной выборке или на сделках 2010 года."""
    with Path("examples/ah01.json").open(encoding="utf-8") as config_file:
        scenario = json.load(config_file)

    config = scenario["config"]
    label = config["label"]

    with ZipFile(archive_path) as archive, archive.open("train.csv") as file:
        df = pd.read_csv(file, keep_default_na=False, na_values=["NA"])

    df["MSSubClass"] = df["MSSubClass"].astype("category")

    # Заполнение описания только там, где число объектов или площадь равны нулю.
    object_columns = {
        "GarageCars": ["GarageType", "GarageFinish", "GarageQual", "GarageCond"],
        "TotalBsmtSF": [
            "BsmtQual",
            "BsmtCond",
            "BsmtExposure",
            "BsmtFinType1",
            "BsmtFinType2",
        ],
        "Fireplaces": ["FireplaceQu"],
        "PoolArea": ["PoolQC"],
    }
    for count_column, description_columns in object_columns.items():
        absent = df[count_column] == 0
        df.loc[absent, description_columns] = df.loc[
            absent, description_columns
        ].fillna("Absent")

    if scenario_id == "ah02":
        df = df.sort_values(["YrSold", "MoSold", "Id"])
        train_data = df.loc[df["YrSold"].between(2006, 2009)].copy()
        test_data = df.loc[df["YrSold"] == 2010].copy()

        assert len(train_data) + len(test_data) == len(df)
        assert train_data["YrSold"].max() < test_data["YrSold"].min()
        assert set(train_data["Id"]).isdisjoint(test_data["Id"])
    else:
        train_data, test_data = train_test_split(
            df,
            test_size=0.2,
            random_state=42,
        )

    features = train_data.drop(columns=[label, *config["ignored_columns"]])
    print("Строк для обучения:", len(train_data))
    print("Строк для теста:", len(test_data))
    print("Признаков для обучения:", features.shape[1])
    print("Тип MSSubClass:", features["MSSubClass"].dtype)
    print("Пересечение по Id:", len(set(train_data["Id"]) & set(test_data["Id"])))

    predictor = train_model(train_data, config)
    print("Модель сохранена в:", predictor.path)

    result = evaluate_model(predictor.path, test_data, scenario["settings"])
    print("Выбранная модель:", result["model"])
    print(f"MAE на тесте, доллары: {result['value']:.2f}")

    predictions = predictor.predict(test_data.drop(columns=[label]))
    check_mae = mean_absolute_error(test_data[label], predictions)
    print(f"Проверка MAE через sklearn: {check_mae:.2f}")

    if "leaderboard" in result:
        table = result["leaderboard"][["model", "score_val", "score_test"]].copy()
        table["MAE на валидации, $"] = -table.pop("score_val")
        table["MAE на тесте, $"] = -table.pop("score_test")
        print(table.round(2).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", help="Путь к архиву Ames Housing")
    parser.add_argument("--scenario", choices=["ah01", "ah02"], default="ah01")
    args = parser.parse_args()
    main(args.archive, args.scenario)
