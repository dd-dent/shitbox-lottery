# Research code: comments and docstrings removed for publication, code otherwise unchanged. See PROVENANCE.md.
__all__ = ["DSMStageConfig"]


def __getattr__(name: str):
    if name in __all__:
        from .delta_sigma_config import DSMStageConfig
        globals().update(DSMStageConfig=DSMStageConfig)
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
