# Research code: comments and docstrings removed for publication, code otherwise unchanged. See PROVENANCE.md.
from __future__ import annotations

__all__ = [
    "TRMConfig",
    "TTSMConfig",
]

_MODULES = {
    "TRMConfig": ".trm_config",
    "TTSMConfig": ".ttsm_config",
}


def __getattr__(name: str):
    if name in _MODULES:
        import importlib

        mod = importlib.import_module(_MODULES[name], __name__)
        value = getattr(mod, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
