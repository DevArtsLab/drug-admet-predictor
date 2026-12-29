"""Path boundary helpers for agent-run command-line pipelines."""

from __future__ import annotations

from pathlib import Path


def resolve_within_root(path: str | Path, root: str | Path, label: str) -> Path:
    root_path = Path(root).expanduser().resolve()
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = root_path / candidate
    resolved = candidate.resolve(strict=False)
    if not resolved.is_relative_to(root_path):
        raise ValueError(f"{label} must stay within {root_path}: {resolved}")
    return resolved
