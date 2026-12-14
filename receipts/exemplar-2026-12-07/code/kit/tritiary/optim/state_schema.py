# Research code: comments and docstrings removed for publication, code otherwise unchanged. See PROVENANCE.md.
from __future__ import annotations

from dataclasses import dataclass

SCHEMA_VERSION_V2 = "opt-state-v2"

SEM_MOMENT1 = "moment1"
SEM_MOMENT2 = "moment2"
SEM_STEP = "step_counter"
SEM_MOMENTUM = "momentum"
SEM_LATTICE_SCALE = "lattice_scale"
SEM_INTEGRATOR_BUFFER = "integrator_buffer"
SEM_INTEGRATOR_TRITS = "integrator_trits"
SEM_INTEGRATOR_SCALE = "integrator_scale"
SEM_PROPOSAL_HISTORY = "proposal_history"
SEM_LATTICE_DEPTH = "lattice_depth"
SEM_BIAS_COUNTER = "bias_counter"

ENV_EXACT_RESUME = "TRITIARY_EXACT_RESUME"


def exact_resume_from_env() -> bool:
    import os
    return os.environ.get(ENV_EXACT_RESUME, "").strip().lower() in ("1", "true", "yes")


@dataclass(frozen=True)
class SlotSpec:

    semantic: str
    store_dtype: str | None = None
    lossless_resume: bool = True


__all__ = [
    "SCHEMA_VERSION_V2",
    "SlotSpec",
    "SEM_MOMENT1",
    "SEM_MOMENT2",
    "SEM_STEP",
    "SEM_MOMENTUM",
    "SEM_LATTICE_SCALE",
    "SEM_INTEGRATOR_BUFFER",
    "SEM_INTEGRATOR_TRITS",
    "SEM_INTEGRATOR_SCALE",
    "SEM_PROPOSAL_HISTORY",
    "SEM_BIAS_COUNTER",
    "ENV_EXACT_RESUME",
    "exact_resume_from_env",
]
