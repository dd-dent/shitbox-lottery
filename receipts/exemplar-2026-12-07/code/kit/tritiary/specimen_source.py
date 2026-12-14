# Research code: comments and docstrings removed for publication, code otherwise unchanged. See PROVENANCE.md.
from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class SpecimenSource(Protocol):

    def param_meta(self) -> dict[str, dict[str, Any]]:
        ...

    def optimizer_meta(self) -> dict[str, Any] | None:
        ...

    def snapshot(self) -> dict[str, Any]:
        ...


def classify_ternary_and_shadow(
    *,
    ternary: bool,
    k_storage: "int | None",
    ds: bool,
    ternary_weights: "frozenset[str] | set[str]",
    all_names: "frozenset[str] | set[str]",
) -> "tuple[frozenset[str], frozenset[str]]":
    ternary_weights = frozenset(ternary_weights)
    trit_shadow = ternary_weights if ((ternary and k_storage == 1) or ds) else frozenset()
    prefixes = {w.rsplit(".", 1)[0] for w in ternary_weights} if ternary else frozenset()
    if ds:
        shadow = ternary_weights
    elif ternary and k_storage is None:
        shadow = frozenset(n for n in all_names if n.rsplit(".", 1)[0] in prefixes)
    elif ternary and k_storage == 1:
        shadow = ternary_weights
    else:
        shadow = frozenset()
    return trit_shadow, shadow
