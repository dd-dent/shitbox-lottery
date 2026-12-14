# Research code: comments and docstrings removed for publication, code otherwise unchanged. See PROVENANCE.md.
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from .datahome import list_subdirs, resolve_path


_SPECIMEN_PATTERN = re.compile(r"^specimen_(\d+)$")

LEGACY_KEYLESS_BACKEND = "torch"


def meta_backend(config: dict[str, Any]) -> str:
    return config.get("backend", LEGACY_KEYLESS_BACKEND)


@dataclass
class SpecimenMeta:
    id: str
    created: str
    config: dict[str, Any]
    task: dict[str, Any]
    model: dict[str, Any]
    tags: list[str] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)
    notes: list[dict[str, Any]] = field(default_factory=list)
    parent_tape_ids: list[str] = field(default_factory=list)
    branch_step: int | None = None
    requested_branch_step: int | None = None
    branch_config: dict[str, Any] = field(default_factory=dict)
    branch_fidelity: dict[str, Any] = field(default_factory=dict)
    null_sibling: str | None = None
    null_sibling_of: str | None = None
    scale_trit: dict[str, Any] = field(default_factory=dict)
    meta_schema_version: int | None = 1

    def write(self, path: Path) -> None:
        resolve_path(path).write_text(json.dumps(asdict(self), indent=2, sort_keys=True))

    @classmethod
    def read(cls, path: Path) -> "SpecimenMeta":
        data = json.loads(resolve_path(path).read_text())
        data.setdefault("parent_tape_ids", [])
        data.setdefault("branch_step", None)
        data.setdefault("requested_branch_step", None)
        data.setdefault("branch_config", {})
        data.setdefault("branch_fidelity", {})
        data.setdefault("null_sibling", None)
        data.setdefault("null_sibling_of", None)
        data.setdefault("scale_trit", {})
        data.setdefault("meta_schema_version", None)
        return cls(**data)


def config_is_real_delta_sigma(config: dict) -> bool:
    return config.get("optimizer") == "delta_sigma" and bool(config.get("ternary_linear"))


_QUALIFIED_RE = re.compile(r"^[^/\s]+/specimen_\d+$")


def qualify_specimen_id(spec_dir: Path) -> str:
    return f"{spec_dir.parent.name}/{spec_dir.name}"


def is_qualified_specimen_id(s: str) -> bool:
    return bool(_QUALIFIED_RE.match(s))


def allocate_specimen(gallery_root: str | Path) -> Path:
    root = Path(gallery_root)
    root.mkdir(parents=True, exist_ok=True)

    nxt = 1
    for child in list_subdirs(root):
        m = _SPECIMEN_PATTERN.match(child.name)
        if m:
            n = int(m.group(1))
            if n >= nxt:
                nxt = n + 1

    losses = 0
    while True:
        width = max(3, len(str(nxt)))
        candidate = root / f"specimen_{nxt:0{width}d}"
        try:
            candidate.mkdir()
            return candidate
        except FileExistsError:
            nxt += 1
            losses += 1
            if losses >= 32:
                losses = 0
                top = nxt
                for child in list_subdirs(root):
                    m = _SPECIMEN_PATTERN.match(child.name)
                    if m:
                        v = int(m.group(1))
                        if v >= top:
                            top = v + 1
                nxt = top


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
