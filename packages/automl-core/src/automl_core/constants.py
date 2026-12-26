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

# Коды семейств моделей AutoGluon Tabular 1.6.3
SUPPORTED_MODEL_TYPES = frozenset(
    {
        "AG_AUTOMM",
        "AG_IMAGE_NN",
        "AG_TEXT_NN",
        "CAT",
        "DUMMY",
        "EBM",
        "ENS_WEIGHTED",
        "FASTAI",
        "FT_TRANSFORMER",
        "GBM",
        "GBM_PREP",
        "IM_BOOSTEDRULES",
        "IM_FIGS",
        "IM_GREEDYTREE",
        "IM_HSTREE",
        "IM_RULEFIT",
        "KNN",
        "LR",
        "MITRA",
        "NN_TORCH",
        "NORI",
        "REALMLP",
        "REALTABPFN-V2",
        "REALTABPFN-V2.5",
        "RF",
        "SIMPLE_ENS_WEIGHTED",
        "TABDPT",
        "TABDPT-TURBO",
        "TABICL",
        "TABM",
        "TABPFN-2.6",
        "TABPFN-3",
        "TABPFNMIX",
        "XGB",
        "XT",
    }
)

# Порог предупреждения о дисбалансе классов
IMBALANCE_THRESHOLD = 10.0
