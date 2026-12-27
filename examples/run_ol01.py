import sys
from zipfile import ZipFile

import pandas as pd
from automl_core.configuration_builder import build_base_config, build_settings
from automl_core.training_request import TrainingRequest
from data_analysis.dataset_tools import ConfigurationProfile
from worker.automl_backend import evaluate_model, train_model

FEATURES = [
    "customer_state",
    "purchase_month",
    "purchase_weekday",
    "item_count",
    "items_price_total",
]


def read_table(
    archive: ZipFile,
    filename: str,
    columns: list[str],
    date_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Чтение выбранных столбцов CSV из архива Olist."""
    name = next(name for name in archive.namelist() if name.split("/")[-1] == filename)
    with archive.open(name) as file:
        return pd.read_csv(file, usecols=columns, parse_dates=date_columns)


def prepare_orders(archive_path: str) -> pd.DataFrame:
    """Сборка одной строки на заказ и расчет метки просрочки."""
    with ZipFile(archive_path) as archive:
        orders = read_table(
            archive,
            "olist_orders_dataset.csv",
            [
                "order_id",
                "customer_id",
                "order_status",
                "order_purchase_timestamp",
                "order_delivered_customer_date",
                "order_estimated_delivery_date",
            ],
            date_columns=[
                "order_purchase_timestamp",
                "order_delivered_customer_date",
                "order_estimated_delivery_date",
            ],
        )
        customers = read_table(
            archive,
            "olist_customers_dataset.csv",
            ["customer_id", "customer_unique_id", "customer_state"],
        )
        items = read_table(
            archive,
            "olist_order_items_dataset.csv",
            ["order_id", "order_item_id", "price"],
        )

    actual = orders["order_delivered_customer_date"].dt.normalize()
    promised = orders["order_estimated_delivery_date"].dt.normalize()
    known = orders["order_status"].eq("delivered") & actual.notna() & promised.notna()

    orders = orders.loc[known].copy()
    orders["late_delivery"] = actual[known].gt(promised[known]).astype(int)
    orders["purchase_month"] = orders["order_purchase_timestamp"].dt.month
    orders["purchase_weekday"] = orders["order_purchase_timestamp"].dt.dayofweek

    item_totals = items.groupby("order_id", as_index=False).agg(
        item_count=("order_item_id", "size"),
        items_price_total=("price", "sum"),
    )

    result = orders.merge(
        customers, on="customer_id", how="left", validate="many_to_one"
    )
    result = result.merge(item_totals, on="order_id", how="left", validate="one_to_one")

    assert result["order_id"].is_unique
    assert len(result) == len(orders)
    assert result["late_delivery"].sum() == orders["late_delivery"].sum()

    metadata = [
        "order_id",
        "customer_unique_id",
        "order_purchase_timestamp",
        "order_delivered_customer_date",
    ]
    output: pd.DataFrame = result[metadata + FEATURES + ["late_delivery"]]
    return output


def split_orders(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Деление заказов по времени покупки и учет даты доставки на границах периодов."""
    val_start = pd.Timestamp("2018-04-01")
    test_start = pd.Timestamp("2018-05-26 18:18:03")

    purchased = data["order_purchase_timestamp"]
    delivered = data["order_delivered_customer_date"]

    train_period = purchased < val_start
    val_period = (purchased >= val_start) & (purchased < test_start)

    train = data.loc[train_period & (delivered < val_start)].copy()
    val = data.loc[val_period & (delivered < test_start)].copy()
    test = data.loc[purchased >= test_start].copy()

    print("К началу валидации ещё не доставлены:", train_period.sum() - len(train))
    print(
        "К началу теста ещё не доставлены из периода валидации:",
        val_period.sum() - len(val),
    )

    assert train["order_delivered_customer_date"].max() < val_start
    assert val["order_delivered_customer_date"].max() < test_start
    assert test["order_purchase_timestamp"].min() >= test_start

    return train, val, test


if __name__ == "__main__":
    data = prepare_orders(sys.argv[1])

    print("Строк после соединения:", len(data))
    print("Уникальных заказов:", data["order_id"].nunique())
    print("Заказов с просрочкой:", data["late_delivery"].sum())
    print("Заказов без позиций после соединения:", data["item_count"].isna().sum())
    print("Заказов без штата доставки:", data["customer_state"].isna().sum())
    print("Признаки для модели:", FEATURES)

    train, val, test = split_orders(data)

    for name, sample in [("Обучение", train), ("Валидация", val), ("Тест", test)]:
        assert set(sample["late_delivery"]) == {0, 1}
        print(
            f"{name}: {len(sample)} заказов, "
            f"доля просрочек {sample['late_delivery'].mean():.2%}"
        )

    known_customers = set(train["customer_unique_id"]) | set(val["customer_unique_id"])
    test_customers = set(test["customer_unique_id"])
    print(
        "Покупателей из теста с заказами в обучении или валидации:",
        len(known_customers & test_customers),
    )

    label = "late_delivery"
    model_columns = FEATURES + [label]
    train_data = train[model_columns]
    val_data = val[model_columns]
    test_data = test[model_columns]

    request = TrainingRequest(
        task_type="binary",
        target=label,
    )
    config_profile = ConfigurationProfile(
        columns=train_data.columns.tolist(),
        target_classes=sorted(train_data[label].unique().tolist()),
        positive_class=1,
    )

    config = build_base_config(request, config_profile)
    settings = build_settings(request)
    predictor = train_model(train_data, config, tuning_data=val_data)

    used_features = predictor.features()
    assert set(used_features).issubset(FEATURES), used_features
    assert predictor.positive_class == 1

    print("Сформированная конфигурация:", config)
    print("Модель сохранена в:", predictor.path)
    print("Признаки модели:", used_features)

    result = evaluate_model(predictor.path, test_data, settings)
    print("Выбранная модель:", result["model"])
    print(f"ROC AUC на тесте: {result['value']:.6f}")
    if "leaderboard" in result:
        print(result["leaderboard"][["model", "score_val", "score_test"]])
