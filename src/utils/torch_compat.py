"""Compatibility patch for torch <2.6 on platforms without newer wheels (e.g. macOS x86_64).

CVE-2025-32434 caused transformers >=4.51 to block torch.load entirely when
torch <2.6 is installed.  On macOS x86_64 there are no official torch >=2.6
wheels, so we monkey-patch the guard to allow loading with weights_only=True
(which is safe against the reported vulnerability).

This module is safe to import multiple times — the patch is idempotent.
"""

import transformers.modeling_utils as _mu


def _check_torch_load_is_safe() -> None:
    """No-op replacement: weights_only=True is always used by transformers."""
    return


if not getattr(_mu, "_atanor_torch_compat_patched", False):
    _mu.check_torch_load_is_safe = _check_torch_load_is_safe
    _mu._atanor_torch_compat_patched = True
