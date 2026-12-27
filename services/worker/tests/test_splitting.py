"""Сценарии чекпоинта без реальных пользовательских таблиц и внешних сервисов."""

from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import pytest
from automl_db.split_plan import Shuffle, SplitPlan
from pydantic import ValidationError
from worker.prepare_split import read_source
from worker.split_storage import prepare_files
from worker.splitting import Parts, split_table

from examples.olist import ACTUAL, PROMISED, PURCHASE, order_table, prepare_csv
from examples.split_examples import scenario


def _student_data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Course": [1, 2, 3, 4] * 15,
            "Age at enrollment": [18, 19, 20, 21, 22] * 12,
            "Admission grade": list(range(60)),
            "Curricular units 1st sem (grade)": [0, 10, 11, 12] * 15,
            "Curricular units 2nd sem (grade)": [12, 14, 8, 0] * 15,
            "Target": ["Graduate", "Enrolled", "Dropout"] * 20,
            "future": [1] * 60,
        }
    )


def _frames(parts: Parts) -> list[pd.DataFrame]:
    assert parts.validation is not None
    return [parts.train, parts.validation, parts.test]


def test_sd04() -> None:
    """Все классы представлены, отсутствуют повторы позиций и будущие поля."""
    table = _student_data()
    table.index = pd.Index([0] * len(table))
    plan = scenario("SD-04")
    frames = _frames(split_table(table, plan))
    assert [len(frame) for frame in frames] == [42, 6, 12]
    assert sorted(i for frame in frames for i in frame.index) == list(range(60))
    for frame in frames:
        assert set(frame["Target"]) == {"Graduate", "Enrolled", "Dropout"}
        assert "future" not in frame


def test_random() -> None:
    """Seed обеспечивает воспроизводимость без внешней validation."""
    plan = SplitPlan(
        target="y",
        problem_type="regression",
        features=["x"],
        rule=Shuffle(method="random", validation=0),
    )
    table = pd.DataFrame({"x": range(100), "y": range(100), "id": range(100)})
    first, second = split_table(table, plan), split_table(table, plan)
    assert first.test.equals(second.test) and first.train.equals(second.train)
    assert first.validation is None and len(first.test) == 20
    assert "id" not in first.train
    assert set(first.test.index).isdisjoint(first.train.index)


def test_ah02() -> None:
    """Один месяц не делится, будущие реквизиты продажи исключены."""
    data = pd.DataFrame(
        {
            "YrSold": [2010, 2008, 2009, 2008, 2010],
            "MoSold": [1, 12, 1, 11, 1],
            "SalePrice": [51, 22, 38, 17, 58],
            "Id": range(5),
            "SaleType": "future",
            "SaleCondition": "future",
            "YearBuilt": 1998,
            "GrLivArea": 1050,
            "OverallQual": 7,
            "Neighborhood": "A",
        }
    )
    frames = _frames(split_table(data, scenario("AH-02")))
    assert [f.index.tolist() for f in frames] == [[3, 1], [2], [0, 4]]
    for frame in frames:
        assert set(frame) == {
            "OverallQual",
            "YearBuilt",
            "GrLivArea",
            "Neighborhood",
            "SalePrice",
        }


def test_dia01() -> None:
    """Повторные посещения одного пациента никогда не пересекают границу."""
    plan = scenario("DIA-01")
    data = pd.DataFrame(
        {
            "patient_nbr": [n // 3 for n in range(90)],
            "encounter_id": range(90),
            "readmitted": ["NO", ">30", "<30"] * 30,
            "time_in_hospital": 9,
            **dict.fromkeys(plan.features, 1),
        }
    )
    seen: set[int] = set()
    for frame in _frames(split_table(data, plan)):
        groups = set(data.loc[frame.index, "patient_nbr"])
        assert groups.isdisjoint(seen)
        seen.update(groups)
        assert set(frame["readmitted"]) == {"NO", ">30", "<30"}
        assert not {"encounter_id", "patient_nbr", "time_in_hospital"} & set(frame)
    assert len(seen) == 30


def _orders() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    orders = pd.DataFrame(
        {
            "order_id": range(8),
            "customer_id": range(8),
            "order_status": ["delivered"] * 7 + ["canceled"],
            PURCHASE: [
                "2018-03-01 09:00",
                "2018-03-02 09:00",
                "2018-03-31 16:00",
                "2018-04-01 00:00",
                "2018-05-01 12:00",
                "2018-05-27 00:00",
                "2018-06-05 10:00",
                "2018-02-01 00:00",
            ],
            ACTUAL: [
                "2018-03-04 23:59",
                "2018-03-06 00:01",
                "2018-04-01 00:00",
                "2018-04-02 10:00",
                "2018-05-30 00:00",
                "2018-06-02 00:00",
                None,
                "2018-02-04 00:00",
            ],
            PROMISED: [
                "2018-03-04",
                "2018-03-05",
                "2018-04-01",
                "2018-04-03",
                "2018-05-02",
                "2018-06-01",
                "2018-06-07",
                "2018-02-02",
            ],
        }
    )
    customers = pd.DataFrame({"customer_id": range(8), "customer_state": "SP"})
    items = pd.DataFrame(
        {
            "order_id": [*range(8), 0],
            "order_item_id": [1] * 8 + [2],
            "price": [10] * 9,
        }
    )
    return orders, customers, items


def test_ol01() -> None:
    """Проверяет календарные дни, гранулярность и доступность исхода на границе."""
    orders, customers, items = _orders()
    frame = order_table(orders, customers, items)
    assert len(frame) == 6 and frame["late_delivery"].tolist()[:2] == [0, 1]
    assert frame.loc[0, "item_count"] == 2 and frame.loc[0, "items_price_total"] == 20
    parts = _frames(split_table(frame, scenario("OL-01")))
    assert [f.index.tolist() for f in parts] == [[0, 1], [3], [5]]
    assert all(not {ACTUAL, PROMISED, PURCHASE, "order_status"} & set(f) for f in parts)
    with pytest.raises(ValueError):
        order_table(pd.concat([orders, orders]), customers, items)


def test_split_rejections() -> None:
    """Неверные правила не приводят к запасному случайному разбиению."""
    with pytest.raises(ValidationError):
        Shuffle(method="random", validation=0.5, test=0.5)
    with pytest.raises(ValidationError):
        Shuffle(method="group")
    with pytest.raises(ValidationError):
        SplitPlan(
            target="y",
            problem_type="binary",
            features=["patient"],
            rule=Shuffle(method="group", group="patient"),
        )
    with pytest.raises(ValueError):
        split_table(_student_data().iloc[:6], scenario("SD-04"))
    with pytest.raises(ValueError):
        split_table(_student_data().drop(columns="Target"), scenario("SD-04"))


@pytest.mark.integration
def test_olist_zip(tmp_path: Path) -> None:
    """Читает только нужные таблицы и отклоняет неоднозначный архив."""
    path = tmp_path / "source.zip"
    names = ["orders", "customers", "order_items"]
    with ZipFile(path, "w") as archive:
        for name, df in zip(names, _orders(), strict=True):
            archive.writestr(f"a/olist_{name}_dataset.csv", df.to_csv(index=False))
        archive.writestr("reviews.csv", "irrelevant")
    output = tmp_path / "orders.csv"
    assert prepare_csv(path, output) == (8, 6)
    with pytest.raises(FileExistsError):
        prepare_csv(path, output)
    plan = scenario("OL-01")
    frame, count = read_source(output, plan)
    assert count == 6
    expected = _frames(split_table(order_table(*_orders()), plan))
    actual = _frames(split_table(frame, plan))
    for before, after in zip(expected, actual, strict=True):
        pd.testing.assert_frame_equal(before, after, check_dtype=False)
    with pytest.raises(ValidationError):
        SplitPlan.model_validate({**plan.model_dump(), "source": "olist"})
    with ZipFile(path, "a") as archive:
        archive.writestr("b/olist_orders_dataset.csv", "duplicate")
    with pytest.raises(ValueError):
        prepare_csv(path, tmp_path / "bad.csv")


@pytest.mark.integration
def test_split_parquet(tmp_path: Path) -> None:
    """Изменения test не влияют на профиль train или выбор строк обучения."""
    path = tmp_path / "source.csv"
    _student_data().to_csv(path, sep=";", index=False, encoding="utf-8-sig")
    plan = scenario("SD-04")
    table, count = read_source(path, plan)
    assert count == 60
    parts = split_table(table, plan)
    table.loc[parts.test.index, "Age at enrollment"] = 9999
    changed = split_table(table, plan)
    assert parts.train.equals(changed.train)
    files, facts = prepare_files(
        tmp_path,
        "sample",
        1,
        plan.spec(),
        train=changed.train,
        validation=changed.validation,
        test=changed.test,
    )
    assert facts.has_tuning_data and facts.train is not None
    assert facts.train.n_rows == files.train.rows == 42
    assert files.validation is not None and files.validation.rows == 6
    restored = pd.read_parquet(tmp_path / files.train.path)
    assert restored.equals(parts.train.reset_index(drop=True))
    assert 9999 not in restored["Age at enrollment"].values
