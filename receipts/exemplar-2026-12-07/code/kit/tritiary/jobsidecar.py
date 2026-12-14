# Research code: comments and docstrings removed for publication, code otherwise unchanged. See PROVENANCE.md.
from __future__ import annotations

import contextlib
import itertools
import json
import os
import shlex
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .hatchery import HatchConfig


_JOB_ID_ENV = "TRITIARY_JOB_ID"

_JOB_COUNTER = itertools.count()


def _mint_job_id(seed: int, *, prefix: str = "hatch") -> str:
    return (
        f"{prefix}_{int(time.time() * 1000):013d}_"
        f"{os.getpid():06d}-{next(_JOB_COUNTER):04d}_{seed}"
    )


_SIDECAR_LOCK_WAIT_S = 2.0


@contextlib.contextmanager
def _sidecar_lock(log_dir: Path):
    try:
        import fcntl
        fd = os.open(log_dir, os.O_RDONLY)
    except (ImportError, OSError):
        yield False
        return
    try:
        end = time.monotonic() + _SIDECAR_LOCK_WAIT_S
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                held = True
                break
            except BlockingIOError:
                if time.monotonic() >= end:
                    held = False
                    break
                time.sleep(0.005)
        yield held
    finally:
        os.close(fd)


def _write_job_sidecar(info: dict) -> None:
    try:
        gallery = info.get("gallery")
        job_id = info.get("job_id")
        if not gallery or not job_id:
            return
        path = Path(gallery) / "_hatch_logs" / f"{job_id}.sidecar.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {k: v for k, v in info.items() if not k.startswith("_")}
        payload["_writer_pid"] = os.getpid()
        payload["_updated_at"] = time.time()
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, default=str))
        os.replace(tmp, path)
    except (OSError, TypeError, ValueError):
        pass


def _resolve_device_str(cfg: HatchConfig) -> str:
    if cfg.backend == "tinygrad":
        from .substrates.tinygrad_hatch import _substrate_of_tinygrad_device
        return _substrate_of_tinygrad_device(cfg.device)
    return cfg.resolve_device().type


def _begin_job_sidecar(
    cfg: HatchConfig,
    *,
    prefix: str = "hatch",
    kind: str | None = None,
    config_extra: dict[str, Any] | None = None,
) -> dict | None:
    if os.environ.get(_JOB_ID_ENV):
        return None
    now = time.time()
    device_str = _resolve_device_str(cfg)
    info = {
        "job_id": _mint_job_id(cfg.seed, prefix=prefix),
        "pid": os.getpid(),
        "status": "running",
        "device": device_str,
        "gallery": str(cfg.gallery_root),
        "queued_at": now,
        "started_at": now,
        "argv": " ".join(shlex.quote(a) for a in sys.argv),
        "config": {
            "task": cfg.task,
            "seed": cfg.seed,
            "steps": cfg.steps,
            "device": device_str,
            **(config_extra or {}),
        },
        "source": "hatchery",
    }
    if kind is not None:
        info["kind"] = kind
    _write_job_sidecar(info)
    return info


def _end_job_sidecar(info: dict | None, status: str, **fields: Any) -> None:
    if info is None:
        return
    info["status"] = status
    info["ended_at"] = time.time()
    info.update(fields)
    _write_job_sidecar(info)


def _stamp_job_sidecar(info: dict | None, gallery, **fields: Any) -> None:
    if info is not None:
        info.update(fields)
        _write_job_sidecar(info)
        return
    job_id = os.environ.get(_JOB_ID_ENV)
    if not job_id or not gallery:
        return
    try:
        path = Path(gallery) / "_hatch_logs" / f"{job_id}.sidecar.json"
        with _sidecar_lock(path.parent) as held:
            if not held:
                return
            rec = json.loads(path.read_text())
            rec.update(fields)
            tmp = path.with_suffix(".json.child.tmp")
            tmp.write_text(json.dumps(rec, default=str))
            os.replace(tmp, path)
    except (OSError, ValueError, TypeError):
        pass
