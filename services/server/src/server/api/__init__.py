"""HTTP API сервиса AutoML."""

from server.api.auth import router as auth_router
from server.api.chat import router as chat_router
from server.api.sessions import router as sessions_router

__all__ = ["auth_router", "chat_router", "sessions_router"]
