"""TorchScript shim for PyTorch releases without ``torch.jit.script``."""

from __future__ import annotations

import torch


def jit_script(function):
    """Compile with TorchScript where available; PyTorch 2.16 removed it, so run eagerly there."""
    script = getattr(torch.jit, "script", None)
    return function if script is None else script(function)
