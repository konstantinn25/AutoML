"""Совместимый интерфейс общего конфигуратора для worker."""

from automl_core.configuration_builder import (
    ALLOWED_METRICS as ALLOWED_METRICS,
)
from automl_core.configuration_builder import (
    DEFAULT_METRICS as DEFAULT_METRICS,
)
from automl_core.configuration_builder import (
    DEFAULT_NUM_GPUS as DEFAULT_NUM_GPUS,
)
from automl_core.configuration_builder import (
    DEFAULT_TIME_LIMIT as DEFAULT_TIME_LIMIT,
)
from automl_core.configuration_builder import (
    build_base_config as build_base_config,
)
from automl_core.configuration_builder import (
    build_settings as build_settings,
)
from automl_core.configuration_builder import (
    parse_num_cpus as parse_num_cpus,
)
from automl_core.configuration_builder import (
    parse_num_gpus as parse_num_gpus,
)
from automl_core.configuration_builder import (
    parse_resource_limit as parse_resource_limit,
)
from automl_core.configuration_builder import (
    parse_time_limit as parse_time_limit,
)
from automl_core.configuration_builder import (
    validate_task_metric as validate_task_metric,
)
