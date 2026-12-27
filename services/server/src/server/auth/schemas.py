"""Pydantic-схемы аутентификации."""

from pydantic import BaseModel, Field, SecretStr


class TokenRequest(BaseModel):
    """Запрос на выпуск access-токена."""

    username: str = Field(
        description="Имя пользователя сервисного аккаунта", min_length=1
    )
    password: SecretStr = Field(description="Пароль сервисного аккаунта", min_length=1)


class AccessToken(BaseModel):
    """Выпущенный access-токен."""

    access_token: str = Field(description="JWT access-токен")
    token_type: str = Field(default="bearer", description="Тип токена")


class UserInfo(BaseModel):
    """Данные пользователя из проверенного токена."""

    user_id: int = Field(
        description="Числовой идентификатор пользователя в Metadata DB",
    )
    username: str = Field(description="Имя пользователя, указанное при выпуске токена")
