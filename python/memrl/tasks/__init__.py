"""Built-in real Task suite plugins."""

from memrl.tasks.cann_bench import (
    CANNBenchConfig,
    CANNBenchEnvironment,
    CANNBenchSuite,
    CANNBenchTaskError,
    cann_workspace_path,
)

__all__ = [
    "CANNBenchConfig",
    "CANNBenchEnvironment",
    "CANNBenchSuite",
    "CANNBenchTaskError",
    "cann_workspace_path",
]
