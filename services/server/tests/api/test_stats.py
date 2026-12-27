"""Статистика запросов без внешних сервисов."""

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient
from server.api.stats import RequestStats, install_stats


def test_stats_window() -> None:
    """Старые измерения вытесняются, а счётчики сохраняются."""
    stats = RequestStats()
    stats.record(500, 5000)
    for value in range(1, 1001):
        stats.record(200, value)
    result = stats.snapshot()
    assert result.total_requests == 1001
    assert result.failed_requests == 1
    assert result.response_time_ms.model_dump() == {
        "p50": 500,
        "p90": 900,
        "p95": 950,
        "p99": 990,
    }


def test_stats_http() -> None:
    """Стрим учитывается один раз, исключение и 404 считаются ошибками."""
    app = FastAPI()
    install_stats(app)

    @app.get("/stream")
    def stream() -> StreamingResponse:
        return StreamingResponse(iter(["one", "two"]))

    @app.get("/error")
    def error() -> None:
        raise RuntimeError

    with TestClient(app, raise_server_exceptions=False) as client:
        before = client.get("/stats").json()
        assert before["total_requests"] == 0
        assert all(t is None for t in before["response_time_ms"].values())
        assert client.get("/stream").text == "onetwo"
        first = client.get("/stats").json()["response_time_ms"]
        assert first["p50"] == first["p99"] >= 0
        assert client.get("/missing").status_code == 404
        assert client.get("/error").status_code == 500
        result = client.get("/stats").json()
        assert result["total_requests"] == 3
        assert result["successful_requests"] == 1
        assert result["failed_requests"] == 2
        assert client.get("/stats").json() == result
