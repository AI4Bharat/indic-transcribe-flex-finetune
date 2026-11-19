"""Friendly environment checks run before the expensive commands (GPU present, NeMo version)."""
from __future__ import annotations

from typing import Callable

from ..errors import PreflightError
from . import capabilities as cap


def cuda_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def require_gpu(what: str, probe: Callable[[], bool] = cuda_available) -> None:
    if not probe():
        raise PreflightError(
            f"no CUDA GPU is visible, and {what} needs one. Check `nvidia-smi` and that torch has CUDA "
            "(`python -c 'import torch; print(torch.cuda.is_available())'`; on a cluster, request a GPU node). "
            "Without a GPU you can still run `itdb`, `itf resolve|validate|data-gate|scan` and `itf train --dry-run`.")


def require_nemo(allow_untested: bool = False, version_probe: Callable[[], str | None] = cap.installed_nemo_version) -> str:
    """Raise a clear UntestedRuntimeError when NeMo is missing or not a tested version."""
    return cap.check_runtime_version(version_probe(), allow_untested=allow_untested)
