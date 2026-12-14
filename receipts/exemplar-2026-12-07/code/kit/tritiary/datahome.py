# Research code: comments and docstrings removed for publication. Changes beyond that are listed in PROVENANCE.md.
from __future__ import annotations

import json
import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_DATA_ROOT = _REPO_ROOT.parent / "tritiary-data"
_UNSET: Any = object()


@dataclass(frozen=True)
class SpecimenRecord:

    path: Path
    home: Literal["local", "data_root", "remote"]
    has_meta: bool
    has_tape: bool


def data_root() -> Path | None:
    env = os.environ.get("TRITIARY_DATA_ROOT")
    root = Path(env) if env else _DEFAULT_DATA_ROOT
    return root if root.is_dir() else None


def resolve_path(
    path: str | Path,
    *,
    repo_root: Path | None = None,
    data_root: Path | None = _UNSET,
    force_data_root: bool = False,
) -> Path:
    p = Path(path)
    if not force_data_root and p.exists():
        return p
    root = globals()["data_root"]() if data_root is _UNSET else data_root
    if root is None:
        return p
    repo = _REPO_ROOT if repo_root is None else Path(repo_root)
    try:
        rel = p.absolute().relative_to(repo.absolute())
    except ValueError:
        return p
    cand = Path(root) / rel
    return cand if cand.exists() else p


resolve_tape = resolve_path


class MovedTapeError(FileNotFoundError):

    def __init__(self, path: Path, family: str, repo: str, revision: str):
        self.path, self.family, self.repo, self.revision = Path(path), family, repo, revision
        super().__init__(
            f"{path} is not on this disk: family {family!r} moved to another store ({repo}, "
            f"revision {revision}). That store is not part of this release."
        )


def remote_home(
    path: str | Path,
    *,
    repo_root: Path | None = None,
    data_root: Path | None = _UNSET,
) -> dict | None:
    root = globals()["data_root"]() if data_root is _UNSET else data_root
    if root is None:
        return None
    idx = Path(root) / "TAPES_REMOTE.json"
    if not idx.exists():
        return None
    try:
        families = json.loads(idx.read_text())["families"]
    except (ValueError, KeyError, TypeError) as e:
        raise ValueError(f"{idx} is unreadable: {e}") from e
    repo = _REPO_ROOT if repo_root is None else Path(repo_root)
    try:
        rel = Path(path).absolute().relative_to(repo.absolute()).as_posix()
    except ValueError:
        return None
    for fam, row in families.items():
        if rel.startswith(fam + "/"):
            return {"family": fam, **row}
    return None


def resolve_or_raise(
    path: str | Path,
    *,
    repo_root: Path | None = None,
    data_root: Path | None = _UNSET,
) -> Path:
    root = globals()["data_root"]() if data_root is _UNSET else data_root
    got = resolve_path(path, repo_root=repo_root, data_root=root)
    if got.exists():
        return got
    row = remote_home(path, repo_root=repo_root, data_root=root)
    if row is not None:
        raise MovedTapeError(Path(path), row["family"], row["repo"], row["revision"])
    return got


def list_subdirs(
    path: str | Path,
    *,
    repo_root: Path | None = None,
    data_root: Path | None = _UNSET,
) -> list[Path]:
    g = Path(path)
    root = globals()["data_root"]() if data_root is _UNSET else data_root
    repo = _REPO_ROOT if repo_root is None else Path(repo_root)
    homes = [g]
    if root is not None:
        try:
            homes.append(Path(root) / g.absolute().relative_to(repo.absolute()))
        except ValueError:
            pass
    names: set[str] = set()
    for home in homes:
        if home.is_dir():
            names.update(c.name for c in home.iterdir() if c.is_dir())
    return [g / n for n in sorted(names)]


def list_specimen_dirs(
    gallery: str | Path,
    *,
    repo_root: Path | None = None,
    data_root: Path | None = _UNSET,
) -> list[Path]:
    root = globals()["data_root"]() if data_root is _UNSET else data_root
    return [
        d for d in list_subdirs(gallery, repo_root=repo_root, data_root=root)
        if resolve_path(d / "meta.json", repo_root=repo_root, data_root=root).exists()
    ]


def iter_specimens(
    root: str | Path,
    *,
    repo_root: Path | None = None,
    data_root: Path | None = _UNSET,
) -> Iterator[SpecimenRecord]:
    local_root = Path(root)
    repo = _REPO_ROOT if repo_root is None else Path(repo_root)
    data = globals()["data_root"]() if data_root is _UNSET else data_root

    data_home_root: Path | None = None
    if data is not None:
        try:
            rel_root = local_root.absolute().relative_to(repo.absolute())
        except ValueError:
            pass
        else:
            data_home_root = Path(data) / rel_root

    specimen_paths: set[Path] = set()
    homes = [(local_root, local_root)]
    if data_home_root is not None:
        homes.append((data_home_root, local_root))
    for home_root, repo_side_root in homes:
        if not home_root.is_dir():
            continue
        for marker_name in ("meta.json", "tape.h5"):
            for marker in home_root.rglob(marker_name):
                if marker.is_file():
                    specimen_paths.add(repo_side_root / marker.parent.relative_to(home_root))

    for path in sorted(specimen_paths, key=lambda p: p.as_posix()):
        data_path = None if data_home_root is None else data_home_root / path.relative_to(local_root)
        local_meta = (path / "meta.json").is_file()
        local_tape = (path / "tape.h5").is_file()
        data_meta = data_path is not None and (data_path / "meta.json").is_file()
        data_tape = data_path is not None and (data_path / "tape.h5").is_file()

        if local_tape:
            home: Literal["local", "data_root", "remote"] = "local"
        elif data_tape:
            home = "data_root"
        elif remote_home(path / "tape.h5", repo_root=repo, data_root=data) is not None:
            home = "remote"
        elif local_meta:
            home = "local"
        else:
            home = "data_root"

        yield SpecimenRecord(
            path=path,
            home=home,
            has_meta=local_meta or data_meta,
            has_tape=local_tape or data_tape,
        )


def sidecar_path(
    spec_dir: str | Path,
    name: str,
    *,
    repo_root: Path | None = None,
    data_root: Path | None = _UNSET,
) -> Path:
    root = globals()["data_root"]() if data_root is _UNSET else data_root
    d = Path(spec_dir)
    want = d / name
    found = resolve_path(want, repo_root=repo_root, data_root=root)
    if found.exists():
        return found
    meta = resolve_path(d / "meta.json", repo_root=repo_root, data_root=root)
    if meta.exists() and meta != d / "meta.json":
        return meta.parent / name
    return want
