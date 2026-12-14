# Research code: comments and docstrings removed for publication. Changes beyond that are listed in PROVENANCE.md.
# This release ships no GPU lease coordinator: the lease below is a no-op, which is what the
# original did on every non-"mps" device (the CPU path this release runs).
from __future__ import annotations

_METAL_LEASE_SCRIPT = None
_METAL_LEASE_SCRIPT_ENV = None
_METAL_LEASE_SIGN_ENV = None
_METAL_LEASE_WAIT_S = 90.0
_METAL_LEASE_POLL_S = 5.0


class MetalLeaseRefused(RuntimeError):
    pass


def _metal_lease_sign() -> str:
    return "tritiary/hatch"


def _metal_lease_script():
    return None


def _metal_lease_call(*args: str) -> str:
    return ""


def _acquire_metal_lease(device_type: str, job: dict | None = None, gallery=None) -> bool:
    return False


def _release_metal_lease(job: dict | None = None, gallery=None) -> None:
    return None
