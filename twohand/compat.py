"""Compatibility shims for running MMPose 1.3.x on a modern PyTorch stack.

This project boots MMPose with **mmcv-lite** (pure Python) instead of the
compiled ``mmcv`` package, because prebuilt ``mmcv`` wheels do not exist for
torch 2.11 / CUDA 13.  Three small shims make that work:

``mmdet``
    Exactly one MMPose module imports it (``rtmo_head``) and only asks for
    ``ConfigType`` / ``reduce_mean``.  RTMO is never built here, so a stub is
    enough to let the package import.

``mmcv.ops``
    mmcv-lite ships no compiled operators.  The few modules that import them at
    module scope are EDPose / DeformConv based and are never instantiated for
    InterNet.  Dummy ``nn.Module`` classes satisfy the imports.

``torch.load``
    Since torch 2.6 the default is ``weights_only=True``, which rejects the
    official InterNet checkpoint (it stores NumPy scalars).  The checkpoint is
    downloaded from OpenMMLab's trusted host, so we opt back in explicitly.

Nothing here is specific to the camera pipeline — import :func:`install`
before touching ``mmpose``.
"""

from __future__ import annotations

import sys
import types

import torch

_INSTALLED = False


def _install_mmdet_stub() -> None:
    try:  # pragma: no cover - only runs when mmdet is genuinely missing
        import mmdet  # noqa: F401
        return
    except Exception:
        pass

    module = types.ModuleType("mmdet")
    module.__path__ = []  # mark as a package
    utils = types.ModuleType("mmdet.utils")
    utils.ConfigType = dict
    utils.reduce_mean = lambda value: value.mean()
    module.utils = utils  # type: ignore[attr-defined]

    sys.modules.setdefault("mmdet", module)
    sys.modules.setdefault("mmdet.utils", utils)


def _install_mmcv_ops_stub() -> None:
    try:
        import mmcv.ops  # noqa: F401

        return
    except Exception:
        pass

    import mmcv

    ops = types.ModuleType("mmcv.ops")
    for name in ("MultiScaleDeformableAttention", "DeformConv2d", "ModulatedDeformConv2d"):
        setattr(ops, name, type(name, (torch.nn.Module,), {}))
    mmcv.ops = ops  # type: ignore[attr-defined]
    sys.modules["mmcv.ops"] = ops


def _patch_torch_load() -> None:
    if getattr(torch.load, "_gesturecam_patched", False):
        return

    original = torch.load

    def load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original(*args, **kwargs)

    load._gesturecam_patched = True  # type: ignore[attr-defined]
    torch.load = load  # type: ignore[assignment]


def install() -> None:
    """Apply all shims exactly once."""
    global _INSTALLED
    if _INSTALLED:
        return

    _install_mmdet_stub()
    _install_mmcv_ops_stub()
    _patch_torch_load()
    _INSTALLED = True
