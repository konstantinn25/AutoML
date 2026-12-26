"""Витрина OL-01 на момент оформления заказа."""

import argparse
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import pandas as pd
from data_analysis.archive_io import read_csv_table

PURCHASE = "order_purchase_timestamp"
ACTUAL = "order_delivered_customer_date"
PROMISED = "order_estimated_delivery_date"


def order_table(
    orders: pd.DataFrame, customers: pd.DataFrame, items: pd.DataFrame
) -> pd.DataFrame:
    """Объединяет таблицы после агрегации и оставляет только известные исходы."""
    if orders["order_id"].isna().any() or not orders["order_id"].is_unique:
        raise ValueError("Нужна одна строка на order_id")
    if items.duplicated(["order_id", "order_item_id"]).any():
        raise ValueError("Позиции заказа не должны повторяться")
    dates = orders[[PURCHASE, ACTUAL, PROMISED]].copy()
    for name in (PURCHASE, ACTUAL, PROMISED):
        dates[name] = pd.to_datetime(dates[name], errors="raise")
    dated = dates[[ACTUAL, PROMISED]].notna().all(axis=1)
    known = orders["order_status"].eq("delivered") & dated
    frame = orders.loc[known, ["order_id", "customer_id"]].copy()
    frame[PURCHASE] = dates.loc[known, PURCHASE]
    frame[ACTUAL] = dates.loc[known, ACTUAL]
    promised = dates.loc[known, PROMISED].dt.normalize()
    frame["late_delivery"] = (frame[ACTUAL].dt.normalize() > promised).astype(int)
    frame["purchase_month"] = frame[PURCHASE].dt.month
    frame["purchase_weekday"] = frame[PURCHASE].dt.dayofweek
    totals = items.groupby("order_id", as_index=False).agg(
        item_count=("order_item_id", "size"), items_price_total=("price", "sum")
    )
    frame = frame.merge(customers, on="customer_id", how="left", validate="many_to_one")
    frame = frame.merge(totals, on="order_id", how="left", validate="one_to_one")
    return frame.drop(columns=["order_id", "customer_id"])


def read_orders(path: Path) -> tuple[pd.DataFrame, int]:
    """Находит три таблицы по имени без распаковки архива и без выбора наугад."""
    with ZipFile(path) as archive:
        members = archive.namelist()

    def read(name: str, columns: list[str]) -> pd.DataFrame:
        filename = f"olist_{name}_dataset.csv"
        matches = [item for item in members if PurePosixPath(item).name == filename]
        if len(matches) != 1:
            raise ValueError(f"Нужна ровно одна таблица {filename}")
        return read_csv_table(path, member=matches[0], usecols=columns)

    orders = read(
        "orders",
        ["order_id", "customer_id", "order_status", PURCHASE, ACTUAL, PROMISED],
    )
    customers = read("customers", ["customer_id", "customer_state"])
    items = read("order_items", ["order_id", "order_item_id", "price"])
    return order_table(orders, customers, items), len(orders)


def prepare_csv(archive: Path, output: Path) -> tuple[int, int]:
    """Сохраняет заказы с известным исходом и возвращает размеры до и после отбора."""
    if output.suffix.lower() != ".csv":
        raise ValueError("Укажите выходной файл CSV")
    frame, count = read_orders(archive)
    if frame.empty:
        raise ValueError("Нет заказов с известным исходом")
    frame.to_csv(output, index=False, mode="x", encoding="utf-8")
    return count, len(frame)


def main() -> None:
    """Готовит вход для обычной загрузки одной таблицы."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    total, saved = prepare_csv(args.archive, args.output)
    print(f"Заказов {total}, в CSV {saved}, исключено до разбиения {total - saved}")


if __name__ == "__main__":
    main()
