from sqlalchemy.orm import Session


def require_db_session(db: Session | None) -> Session:
    """Не допускает обращения к БД без сессии, полученной зависимостями."""
    if db is None:
        raise RuntimeError("Для хранилища PostgreSQL требуется сессия БД")

    return db
