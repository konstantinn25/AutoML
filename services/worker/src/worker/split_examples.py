"""Локальные примеры для четырёх подтверждённых постановок чекпоинта."""

import argparse
from datetime import datetime

from automl_db import chats, datasets
from automl_db.session import DatabaseSettings, make_engine, session_factory
from automl_db.split_plan import ByTime, Shuffle, SplitPlan

from worker.olist import ACTUAL, PURCHASE
from worker.prepare_split import run_split_job


def scenario(code: str, member: str | None = None) -> SplitPlan:
    """Фиксирует момент прогноза, допустимые признаки и границы для примеров."""
    if code == "SD-04":
        return SplitPlan(
            target="Target",
            problem_type="multiclass",
            member=member,
            sep=";",
            features=[
                "Course",
                "Age at enrollment",
                "Admission grade",
                "Curricular units 1st sem (grade)",
                "Curricular units 2nd sem (grade)",
            ],
            categorical=["Course"],
            rule=Shuffle(method="stratified"),
        )
    if code == "AH-02":
        return SplitPlan(
            target="SalePrice",
            problem_type="regression",
            member=member,
            features=["OverallQual", "YearBuilt", "GrLivArea", "Neighborhood"],
            rule=ByTime(
                time="YrSold",
                month="MoSold",
                validation_start=datetime(2009, 1, 1),
                test_start=datetime(2010, 1, 1),
            ),
        )
    if code == "DIA-01":
        return SplitPlan(
            target="readmitted",
            problem_type="multiclass",
            member=member,
            missing=["?", ""],
            features=[
                "race",
                "gender",
                "age",
                "admission_type_id",
                "admission_source_id",
                "number_outpatient",
                "number_emergency",
                "number_inpatient",
            ],
            categorical=["admission_type_id", "admission_source_id"],
            rule=Shuffle(method="group", group="patient_nbr"),
        )
    if code == "OL-01" and member is None:
        return SplitPlan(
            source="olist",
            target="late_delivery",
            problem_type="binary",
            features=[
                "customer_state",
                "purchase_month",
                "purchase_weekday",
                "item_count",
                "items_price_total",
            ],
            rule=ByTime(
                time=PURCHASE,
                known_at=ACTUAL,
                validation_start=datetime(2018, 4, 1),
                test_start=datetime(2018, 5, 26, 18, 18, 3),
            ),
        )
    raise ValueError("Неизвестный сценарий или лишний параметр member для OL-01")


def main() -> None:
    """Запускается локально разработчиком с доступом к тестовым данным."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("code", choices=["SD-04", "AH-02", "DIA-01", "OL-01"])
    parser.add_argument("login")
    parser.add_argument("dataset_id")
    parser.add_argument("--member")
    args = parser.parse_args()
    plan = scenario(args.code, args.member)
    settings = DatabaseSettings()
    engine = make_engine(settings)
    factory = session_factory(engine)
    try:
        with factory.begin() as db:
            user = chats.get_user_by_login(db, args.login)
            if user is None:
                raise ValueError("Пользователь не найден")
            owner = user.id
            key = datasets.create_split(db, owner, args.dataset_id, plan.spec())
        print(f"split_id={key}")
        if run_split_job(factory, settings.storage_root, owner, key):
            with factory() as db:
                row = datasets.get_split(db, owner, key)
                print(
                    f"{row.status} train={row.train_rows} "
                    f"validation={row.validation_rows} test={row.test_rows} "
                    f"excluded={row.split_params['excluded_rows']}"
                )
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
