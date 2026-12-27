"""Проверки имени и содержимого исходника без PostgreSQL."""

from io import BytesIO

import pytest
from server.storage.uploads import InvalidUpload, check_csv, upload_name


def test_upload_name() -> None:
    """Каталоги клиента не становятся частью имени в БД."""
    assert upload_name(r"C:\fakepath\table.CSV") == "table.CSV"
    assert upload_name("../folder/data.zip") == "data.zip"
    for name in (None, "", "data", "data.csv.exe", "data\x00.csv"):
        with pytest.raises(InvalidUpload):
            upload_name(name)


@pytest.mark.parametrize("delimiter", [",", ";", "\t"])
def test_upload_csv(delimiter: str) -> None:
    """Распознаёт UTF-8 с BOM, заголовок и первую запись."""
    raw = f'номер{delimiter}вид\r\n1{delimiter}"а,б"\r\n'
    assert check_csv(BytesIO(raw.encode("utf-8-sig"))) == delimiter


@pytest.mark.parametrize(
    "raw",
    [b"", b"x,y\n", b"a,a\n1,2", b"x,y\n1", b"x,y\n\xff,2", b"\x00,y\n1,2"],
)
def test_upload_invalid_csv(raw: bytes) -> None:
    """Пустые, неоднозначные и некорректные данные отклоняются."""
    with pytest.raises(InvalidUpload):
        check_csv(BytesIO(raw))
