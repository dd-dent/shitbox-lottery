# Research code: comments and docstrings removed for publication, code otherwise unchanged. See PROVENANCE.md.
__all__ = ["IndHeadTask", "ModAddTask", "ModSumTask", "ParityTask", "TritParityTask"]

_MODULES = {
    "IndHeadTask": ".ind_head",
    "ModAddTask": ".modmath",
    "ModSumTask": ".modsum",
    "ParityTask": ".parity",
    "TritParityTask": ".trit_parity",
}


def __getattr__(name: str):
    if name in _MODULES:
        import importlib

        mod = importlib.import_module(_MODULES[name], __name__)
        value = getattr(mod, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
