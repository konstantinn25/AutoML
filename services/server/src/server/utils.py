import re
import tempfile
from pathlib import Path

from server.settings import Settings

_DATASET_ID_MAX_LENGTH = 128


def get_safe_file_name(value: int) -> str:
    """Безопасный фрагмент имени файла из идентификатора пользователя."""
    cleaned = re.sub(r"[^\w.-]+", "_", str(value)).strip("_")

    return cleaned or "user"


def get_dataset_id_from_filename(filename: str) -> str:
    """Идентификатор датасета из имени файла."""
    stem = Path(filename).stem.strip()
    cleaned = re.sub(r"[^\w.-]+", "_", stem).strip("_")

    return (cleaned or "dataset")[:_DATASET_ID_MAX_LENGTH]


def get_uploads_dir(settings: Settings) -> Path:
    """Каталог загрузок: из настроек или временный каталог системы."""
    directory = (
        Path(settings.uploads_dir)
        if settings.uploads_dir is not None
        else Path(tempfile.gettempdir()) / "automl-uploads"
    )

    directory.mkdir(parents=True, exist_ok=True)

    return directory
