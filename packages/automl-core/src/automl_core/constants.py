"""Общие константы."""

ALLOWED_METRICS = {
    "binary": ("accuracy", "f1", "precision", "recall", "roc_auc", "log_loss"),
    "multiclass": ("accuracy", "f1_macro", "log_loss"),
    "regression": ("root_mean_squared_error", "mean_absolute_error", "r2"),
}

DEFAULT_METRICS = {
    "binary": "roc_auc",
    "multiclass": "f1_macro",
}

DEFAULT_TIME_LIMIT = 600

DEFAULT_NUM_GPUS = 0
