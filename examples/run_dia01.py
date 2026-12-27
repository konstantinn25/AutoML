import sys
from zipfile import ZipFile

import pandas as pd
from automl_core.configuration_builder import build_base_config, build_settings
from automl_core.training_request import TrainingRequest
from data_analysis.dataset_tools import ConfigurationProfile
from sklearn.model_selection import GroupShuffleSplit
from worker.automl_backend import evaluate_model, train_model


def split_by_patient(
    data: pd.DataFrame, test_size: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Деление записей таким образом, чтобы госпитализации одного пациента попали в одну выборку."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=42)
    train_idx, test_idx = next(splitter.split(data, groups=data["patient_nbr"]))
    return data.iloc[train_idx].copy(), data.iloc[test_idx].copy()


def main(archive_path: str) -> None:
    """Проверка прогноза повторной госпитализации на пациентах, которых нет в обучении."""
    with ZipFile(archive_path) as archive:
        name = next(
            n for n in archive.namelist() if n.split("/")[-1] == "diabetic_data.csv"
        )
        with archive.open(name) as file:
            df = pd.read_csv(
                file,
                na_values=["?"],
                keep_default_na=False,
                low_memory=False,
            )

    features = [
        "race",
        "gender",
        "age",
        "admission_type_id",
        "admission_source_id",
        "number_outpatient",
        "number_emergency",
        "number_inpatient",
    ]

    id_columns = ["encounter_id", "patient_nbr"]
    df = df[features + id_columns + ["readmitted"]].copy()

    request = TrainingRequest(
        task_type="multiclass",
        target="readmitted",
        time_limit=600,
    )
    config_profile = ConfigurationProfile(
        columns=df.columns.tolist(),
        columns_to_exclude=id_columns,
    )

    for column in ["admission_type_id", "admission_source_id"]:
        df[column] = df[column].astype(str)

    assert df["patient_nbr"].notna().all()

    development_data, test_data = split_by_patient(df, test_size=0.20)
    train_data, val_data = split_by_patient(development_data, test_size=0.125)

    train_ids = set(train_data["patient_nbr"])
    val_ids = set(val_data["patient_nbr"])
    test_ids = set(test_data["patient_nbr"])

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)
    assert len(train_data) + len(val_data) + len(test_data) == len(df)

    print("Пересечений по patient_nbr между выборками нет.")

    samples = {
        "Обучение": train_data,
        "Валидация": val_data,
        "Тест": test_data,
    }
    class_shares = {}
    for name, sample in samples.items():
        print(
            f"{name}: {len(sample)} госпитализаций, "
            f"{sample['patient_nbr'].nunique()} пациентов"
        )
        assert set(sample["readmitted"]) == {"NO", ">30", "<30"}
        class_shares[name] = sample["readmitted"].value_counts(normalize=True) * 100

    print("\nДоли классов, %")
    print(pd.DataFrame(class_shares).round(2))

    config = build_base_config(request, config_profile)
    settings = build_settings(request)
    predictor = train_model(train_data, config, tuning_data=val_data)
    print("Сформированная конфигурация:", config)
    used_features = predictor.features()
    assert set(used_features).issubset(features), used_features

    result = evaluate_model(predictor.path, test_data, settings)

    print("Признаки модели:", used_features)
    print("Выбранная модель:", result["model"])
    print(f"f1_macro на тесте: {result['value']:.4f}")
    if "leaderboard" in result:
        print(result["leaderboard"][["model", "score_val", "score_test"]])


if __name__ == "__main__":
    main(sys.argv[1])
