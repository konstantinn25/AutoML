"""Юнит-тесты потокового чтения CSV и загрузчика подготовленной таблицы."""

from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import pytest
from data_analysis.archive_io import (
    iter_csv_chunks,
    profile_csv_sample,
    read_csv_table,
    scan_csv_class_balance,
    scan_csv_structure,
)


def write_csv(tmp_path: Path, name: str, content: str) -> Path:
    """Готовит маленький CSV-фикстуру."""
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")
    return path


def test_duplicate_headers_rejected(tmp_path: Path) -> None:
    """Дублирующиеся имена столбцов не маскируются автопереименованием."""
    path = write_csv(tmp_path, "dup.csv", "a,a\n1,2\n")
    with pytest.raises(ValueError):
        next(iter_csv_chunks(path))


def test_empty_file_rejected(tmp_path: Path) -> None:
    """Файл без заголовка отклоняется."""
    path = write_csv(tmp_path, "empty.csv", "")
    with pytest.raises(ValueError):
        read_csv_table(path)


def test_unsupported_suffix_rejected(tmp_path: Path) -> None:
    """Читаются только CSV и архивы с CSV."""
    path = write_csv(tmp_path, "table.txt", "a\n1\n")
    with pytest.raises(ValueError):
        read_csv_table(path)


def test_row_limits_forbidden_for_full_table(tmp_path: Path) -> None:
    """Для полного train нельзя ограничивать число строк."""
    path = write_csv(tmp_path, "train.csv", "a\n1\n2\n")
    with pytest.raises(ValueError):
        read_csv_table(path, nrows=1)


def test_iter_csv_chunks(tmp_path: Path) -> None:
    """Потоковое чтение отдаёт блоки заданного размера."""
    path = write_csv(tmp_path, "small.csv", "a\n1\n2\n3\n4\n")
    chunks = list(iter_csv_chunks(path, chunksize=2))

    assert [len(chunk) for chunk in chunks] == [2, 2]

    with pytest.raises(ValueError):
        next(iter_csv_chunks(path, nrows=1))


def test_scan_csv_structure_counts(tmp_path: Path) -> None:
    """Размеры и стандартные пропуски считаются по всему файлу."""
    path = write_csv(tmp_path, "gaps.csv", "a,b\n1,\n2,5\n")
    structure = scan_csv_structure(path)

    assert structure["n_rows"] == 2
    assert structure["n_columns"] == 2
    assert structure["columns"]["a"]["n_missing"] == 0
    assert structure["columns"]["b"]["n_missing"] == 1
    assert structure["columns"]["b"]["missing_share"] == 0.5


def test_profile_csv_sample_reproducible(tmp_path: Path) -> None:
    """Выборка воспроизводима и помечает исходный размер таблицы."""
    path = write_csv(tmp_path, "values.csv", "a\n1\n2\n3\n4\n")
    first = profile_csv_sample(path, sample_rows=3)
    second = profile_csv_sample(path, sample_rows=3)

    assert first.n_rows == 3
    assert first.source_n_rows == 4
    assert first.sampled is True
    assert first.fingerprint == second.fingerprint


def test_profile_csv_sample_detects_dtype_drift(tmp_path: Path) -> None:
    """Смена типа между блоками отклоняется: нужен стабильный dtype."""
    path = write_csv(tmp_path, "drift.csv", "a\n1\nx\n")
    with pytest.raises(ValueError):
        profile_csv_sample(path, chunksize=1)


def test_scan_csv_class_balance(tmp_path: Path) -> None:
    """Точное распределение классов по одному столбцу."""
    path = write_csv(tmp_path, "balance.csv", "target,x\n0,1\n1,2\n0,3\n")
    balance = scan_csv_class_balance(path, "target", dtype="int64")

    assert balance.target == "target"
    assert balance.n_labeled == 3
    assert balance.n_classes == 2
    assert balance.imbalance_ratio == 2.0
    assert balance.classes[0].value == 0
    assert balance.classes[0].count == 2

    with pytest.raises(ValueError):
        scan_csv_class_balance(path, "target", dtype="int64", usecols=["target"])


def test_read_csv_table_zip_member(tmp_path: Path) -> None:
    """ZIP с одним CSV читается без указания member; неоднозначность отклоняется."""
    path = tmp_path / "train.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr("train.csv", "a\n1\n2\n")

    frame = read_csv_table(path)

    assert isinstance(frame, pd.DataFrame)
    assert len(frame) == 2

    with pytest.raises(ValueError):
        read_csv_table(path, member="missing.csv")
