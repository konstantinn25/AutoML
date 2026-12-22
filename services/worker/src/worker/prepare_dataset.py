"""Локальная подготовка фактов для агента на уже выделенном train."""

import argparse
import json
from pathlib import Path

from automl_core.facts import prepare_facts
from data_analysis.archive_io import read_csv_table
from data_analysis.dataset_profile import DatasetProfile


def main() -> None:
    """Читает только подготовленный train, не выполняет автоматическое разбиение."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train", required=True, help="Подготовленный CSV или ZIP с CSV"
    )
    parser.add_argument("--member", help="Имя CSV внутри ZIP")
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument(
        "--problem-type", required=True, choices=["binary", "multiclass", "regression"]
    )
    parser.add_argument(
        "--structure-profile", help="JSON ранее полученного структурного профиля"
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sep", default=",")
    parser.add_argument("--encoding", default="utf-8")
    parser.add_argument("--dtype-json", default="{}", help="JSON-схема типов CSV")
    parser.add_argument("--approved-labels-json", default="[]")
    parser.add_argument("--feature-availability-json", default="{}")
    args = parser.parse_args()
    df = read_csv_table(
        args.train,
        member=args.member,
        sep=args.sep,
        encoding=args.encoding,
        dtype=json.loads(args.dtype_json),
    )
    if args.structure_profile:
        structure = DatasetProfile.model_validate_json(
            Path(args.structure_profile).read_text(encoding="utf-8")
        )
    else:
        # Если исходный профиль не передан, размеры относятся только к train.
        structure = None
    facts = prepare_facts(
        args.dataset_id,
        structure,
        df,
        target=args.target,
        problem_type=args.problem_type,
        approved_labels=json.loads(args.approved_labels_json),
        feature_availability=json.loads(args.feature_availability_json),
    )
    args.output.write_text(facts.model_dump_json(), encoding="utf-8")
    print(
        f"Факты сохранены: {args.output}. Строк train: {facts.train.n_rows if facts.train else 0}"
    )


if __name__ == "__main__":
    main()
