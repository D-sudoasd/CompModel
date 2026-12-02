"""CompModel effective material properties; compatible cte_app import namespace."""

from cte_app.gpu_backend import (
    GPUBackendInfo,
    device_context,
    evaluate_homogenization_sweep_gpu,
    evaluate_xrd_cte_grid_gpu,
    get_gpu_backend,
)

__all__ = [
    "GPUBackendInfo",
    "__version__",
    "device_context",
    "evaluate_homogenization_sweep_gpu",
    "evaluate_xrd_cte_grid_gpu",
    "get_gpu_backend",
]

__version__ = "0.2.0"
