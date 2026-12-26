"""HTTP-проверки обучения и предсказаний без импорта кода worker."""

import os
import sys
import time
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import httpx
import jwt


def check(client: httpx.Client, cid: int) -> int:
    """Запускает обучение и сопоставляет ответы четырёх маршрутов."""
    if client.get("/models").raise_for_status().json() != []:
        raise RuntimeError("В новой схеме уже есть модели")
    headers = {"Idempotency-Key": uuid4().hex}
    body = {"configuration_id": cid}
    first = client.post("/training", json=body, headers=headers)
    first.raise_for_status()
    job = first.json()["job_id"]
    path = f"/training/{job}"
    if (
        first.status_code != 202
        or not first.json()["created"]
        or first.headers["location"] != path
    ):
        raise RuntimeError("Неверный ответ на запуск")
    repeat = client.post("/training", json=body, headers=headers)
    if repeat.status_code != 200 or repeat.json() != {"job_id": job, "created": False}:
        raise RuntimeError("Повторный запрос не вернул исходное задание")
    print(f"POST /training: 202, повтор: 200, job_id={job}", flush=True)
    deadline = time.monotonic() + 120
    last = None
    while time.monotonic() < deadline:
        state = client.get(path).raise_for_status().json()
        status = state["status"]
        if state["id"] != job or state["configuration_id"] != cid:
            raise RuntimeError("Статус относится к другому запуску")
        if status != last:
            print(f"GET {path}: {status}", flush=True)
            last = status
        if status == "completed":
            break
        if status not in {"pending", "running"}:
            raise RuntimeError(state["error_message"] or "Ошибка обучения")
        time.sleep(0.25)
    else:
        raise TimeoutError("Обучение не завершилось за 120 секунд")
    data = client.get(f"{path}/results").raise_for_status().json()
    models = client.get("/models").raise_for_status().json()
    report = data["report"]
    metrics = {m["metric_name"]: m for m in data["metrics"]}
    if (
        data["job_id"] != job
        or data["configuration_id"] != cid
        or set(metrics) != {"accuracy", "log_loss"}
        or not metrics["accuracy"]["is_primary"]
        or metrics["log_loss"]["is_primary"]
        or not report["leaderboard"]
        or not report["feature_importance"]
        or report["error_analysis"]["rows"] != 30
    ):
        raise RuntimeError("Нет ожидаемых метрик или разделов отчёта")
    if (
        len(models) != 1
        or models[0]["model_id"] != data["model_id"]
        or models[0]["job_id"] != job
        or models[0]["model_name"] != data["model_name"]
        or [c["name"] for c in models[0]["feature_schema"]] != ["z", "a"]
    ):
        raise RuntimeError("Модель не соответствует отчёту или схеме входных данных")
    print(
        f"OK: 4 маршрута, job_id={job}, model_id={data['model_id']}, метрик=2, моделей=1"
    )
    return int(data["model_id"])


def check_forward(client: httpx.Client, model_id: int) -> None:
    """Сверяет прогнозы и историю, включая отказ при неполном запросе."""
    body = {"model_id": model_id, "features": {"a": 3, "z": 6}}
    plain = client.post("/forward", json=body).raise_for_status().json()
    if set(plain) != {"prediction", "model_id"} or plain["model_id"] != model_id:
        raise RuntimeError("Неверный формат прогноза")
    full = (
        client.post("/forward", json={**body, "return_probabilities": True})
        .raise_for_status()
        .json()
    )
    if full["prediction"] != plain["prediction"] or len(full["probabilities"]) != 2:
        raise RuntimeError("Неверные вероятности")
    invalid = client.post("/forward", json={"model_id": model_id, "features": {"a": 3}})
    if invalid.status_code != 422:
        raise RuntimeError("Ожидался отказ при отсутствии признака")
    page = (
        client.get("/history", params={"model_id": model_id}).raise_for_status().json()
    )
    if page["total"] != 2 or len(page["items"]) != 2:
        raise RuntimeError("Неверное количество записей истории")
    for item, expected in zip(page["items"], [full, plain], strict=True):
        if (
            item["model_id"] != model_id
            or item["prediction"] != expected["prediction"]
            or item["probabilities"] != expected.get("probabilities")
            or "features" in item
        ):
            raise RuntimeError("История не соответствует ответам")
    print(f"OK: POST /forward 200, 200, 422, model_id={model_id}, записей истории=2")


def check_history(client: httpx.Client, model_id: int) -> None:
    """Проверяет страницы и очистку истории временного пользователя в тестовой базе."""
    ids = []
    for offset in (0, 1):
        params = {"model_id": model_id, "limit": 1, "offset": offset}
        page = client.get("/history", params=params).raise_for_status().json()
        if page["total"] != 2 or len(page["items"]) != 1:
            raise RuntimeError("Неверная пагинация истории")
        ids.append(page["items"][0]["id"])
    if ids[0] <= ids[1]:
        raise RuntimeError("Нарушен порядок прогнозов на страницах истории")
    for count in (2, 0):
        removed = client.delete("/history").raise_for_status().json()
        if removed["deleted_count"] != count:
            raise RuntimeError("Неверное количество удалённых прогнозов")
    page = client.get("/history").raise_for_status().json()
    if page["total"] or page["items"]:
        raise RuntimeError("История не очищена")
    models = client.get("/models").raise_for_status().json()
    if not any(model["model_id"] == model_id for model in models):
        raise RuntimeError("После очистки истории пропала модель")
    print("OK: GET /history, DELETE /history, удалено 2, повторно 0, модель доступна")


def auth(uid: int) -> dict[str, str]:
    """Выпускает короткоживущий токен внутри тестового сервера."""
    token = jwt.encode(
        {"sub": str(uid), "exp": datetime.now(UTC) + timedelta(minutes=5)},
        os.environ["AUTOML_JWT_SECRET"],
        algorithm="HS256",
    )
    return {"Authorization": f"Bearer {token}"}


def check_access(client: httpx.Client, model_id: int, other: int) -> None:
    """Проверяет доступ к модели без токена и от имени другого пользователя."""
    body = {"model_id": model_id, "features": {"a": 3, "z": 6}}
    request = client.build_request("POST", "/forward", json=body)
    del request.headers["Authorization"]
    if client.send(request).status_code != 401:
        raise RuntimeError("Ожидался 401 без токена")
    if client.post("/forward", json=body, headers=auth(other)).status_code != 404:
        raise RuntimeError("Ожидался 404 для чужой модели")
    if client.get("/history", headers=auth(other)).raise_for_status().json()["total"]:
        raise RuntimeError("Прогноз появился в истории другого пользователя")
    print("OK: POST /forward 401, 404")


def check_restart(client: httpx.Client, cid: int) -> None:
    """Проверяет результат и повторный прогноз после замены контейнеров."""
    (model,) = client.get("/models").raise_for_status().json()
    mid = model["model_id"]
    result = (
        client.get(f"/training/{model['job_id']}/results").raise_for_status().json()
    )
    if (
        result["model_id"] != mid
        or result["configuration_id"] != cid
        or not result["metrics"]
    ):
        raise RuntimeError("После перезапуска не найден исходный отчёт")
    page = client.get("/history").raise_for_status().json()
    if page["total"] != 2 or any(item["model_id"] != mid for item in page["items"]):
        raise RuntimeError("Не сохранилась история модели")
    previous = page["items"][0]["prediction"]
    check_history(client, mid)
    body = {"model_id": mid, "features": {"z": 6, "a": 3}}
    current = client.post("/forward", json=body).raise_for_status().json()
    if current != {"model_id": mid, "prediction": previous}:
        raise RuntimeError("После перезапуска прогноз изменился")
    print("OK: после пересоздания контейнеров доступны отчёт, история и модель")


def main() -> None:
    """Запускает один из двух этапов во временном проекте Compose."""
    phase, owner, config, other = sys.argv[1:]
    if not os.environ["AUTOML_DATABASE_URL"].endswith("/automl_test"):
        raise RuntimeError("Ожидалась тестовая база")
    with httpx.Client(
        base_url="http://127.0.0.1:8000",
        trust_env=False,
        timeout=45,
        headers=auth(int(owner)),
    ) as client:
        if phase == "start":
            mid = check(client, int(config))
            check_access(client, mid, int(other))
            check_forward(client, mid)
        elif phase == "restart":
            check_restart(client, int(config))
        else:
            raise ValueError("Неизвестный этап")


if __name__ == "__main__":
    main()
