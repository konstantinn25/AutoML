"""Статистика HTTP-запросов одного экземпляра приложения."""

from collections import deque
from math import ceil
from threading import Lock
from time import perf_counter

from fastapi import FastAPI
from pydantic import BaseModel, Field
from starlette.types import ASGIApp, Message, Receive, Scope, Send


class ResponseTimes(BaseModel):
    """Квантили времени ответа по последним 1000 запросам."""

    p50: float | None = Field(description="Медиана, мс")
    p90: float | None = Field(description="90-й процентиль, мс")
    p95: float | None = Field(description="95-й процентиль, мс")
    p99: float | None = Field(description="99-й процентиль, мс")


class Stats(BaseModel):
    """Сводка с момента запуска сервера."""

    total_requests: int = Field(description="Всего запросов без /stats")
    successful_requests: int = Field(description="Ответы с кодом ниже 400")
    failed_requests: int = Field(description="Ошибки клиента и сервера")
    response_time_ms: ResponseTimes = Field(description="Время ответа в миллисекундах")


class RequestStats:
    """Счётчики и ограниченная выборка длительностей."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._times: deque[float] = deque(maxlen=1000)
        self._total = 0
        self._failed = 0

    def record(self, status: int, elapsed_ms: float) -> None:
        """Учитывает запрос один раз после завершения ответа."""
        with self._lock:
            self._total += 1
            self._failed += int(status >= 400)
            self._times.append(elapsed_ms)

    def snapshot(self) -> Stats:
        """Возвращает счётчики и квантили по ближайшему рангу."""
        with self._lock:
            total, failed = self._total, self._failed
            times = list(self._times)
        times.sort()

        def percentile(p: int) -> float | None:
            return times[ceil(len(times) * p / 100) - 1] if times else None

        return Stats(
            total_requests=total,
            successful_requests=total - failed,
            failed_requests=failed,
            response_time_ms=ResponseTimes(
                p50=percentile(50),
                p90=percentile(90),
                p95=percentile(95),
                p99=percentile(99),
            ),
        )


class StatsMiddleware:
    """Измеряет HTTP-ответы без буферизации потока сообщений чата."""

    def __init__(self, app: ASGIApp, stats: RequestStats) -> None:
        self.app = app
        self.stats = stats

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["path"] == "/stats":
            await self.app(scope, receive, send)
            return

        start = perf_counter()
        status = 500
        finished = False

        async def send_part(message: Message) -> None:
            nonlocal status, finished
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)
            if message["type"] == "http.response.body" and not message.get("more_body"):
                finished = True
                self.stats.record(status, (perf_counter() - start) * 1000)

        try:
            await self.app(scope, receive, send_part)
        finally:
            if not finished:
                self.stats.record(500, (perf_counter() - start) * 1000)


def install_stats(app: FastAPI) -> None:
    """Подключает сбор статистики только к текущему приложению."""
    stats = RequestStats()
    app.add_middleware(StatsMiddleware, stats=stats)
    app.get("/stats", summary="Статистика HTTP-запросов", response_model=Stats)(
        stats.snapshot
    )
