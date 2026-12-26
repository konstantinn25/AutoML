"""Проверка прогноза через отдельную очередь с временной моделью в automl_test."""

from pathlib import Path
from tempfile import TemporaryDirectory

from automl_core.training_queue import PREDICTION_TASK
from automl_db import training
from automl_db.schemas import ForwardRequest
from check_async_training import isolated_worker, queue_client
from check_training import isolated_db
from prepare_training_case import prepare
from server.prediction_dispatch import dispatch_prediction
from worker.prediction import predict_one
from worker.training_pipeline import run_training_job


def main() -> None:
    """Сравнивает прогноз worker с прямым вызовом на той же строке."""
    with isolated_db() as factory, TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        user, cid = prepare(factory, root)
        with factory.begin() as db:
            job = training.create_job(db, user, cid, "prediction-check").job_id
        mid = run_training_job(factory, root, job)
        if mid is None:
            raise RuntimeError("Не удалось обучить модель")
        with factory() as db:
            model = training.get_model(db, user, mid)
        request = ForwardRequest(
            model_id=mid, features={"a": 3, "z": 6}, return_probabilities=True
        )
        reference = predict_one(root, model, request)
        with (
            isolated_worker(factory, root) as queue,
            queue_client(queue, PREDICTION_TASK) as client,
        ):
            result = dispatch_prediction(
                client, user_id=user, request=request, timeout=90
            )
            if result != reference or not result.probabilities:
                raise RuntimeError("Ответ worker отличается от прямого прогноза")
            print(
                f"OK: automl.predict, model_id={mid}, prediction={result.prediction}, классов={len(result.probabilities)}"
            )


if __name__ == "__main__":
    main()
