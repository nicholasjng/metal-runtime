"""Assemble MSL fragments while preserving file names and line numbers in diagnostics."""

from __future__ import annotations

import dataclasses

__all__ = [
    "DEFAULT_INCLUDES",
    "Fragment",
    "assemble",
]


@dataclasses.dataclass(frozen=True)
class Fragment:
    """One labeled piece of MSL source; `label` is the file name in diagnostics."""

    label: str
    text: str


DEFAULT_INCLUDES = Fragment("includes", "#include <metal_stdlib>")


def _line_marker(label: str) -> str:
    escaped = label.replace("\\", "\\\\").replace('"', '\\"')
    return f'#line 1 "{escaped}"'


def assemble(*fragments: Fragment) -> str:
    """Concatenate `fragments`, each preceded by a `#line 1 "label"` marker."""
    parts: list[str] = []
    for frag in fragments:
        parts.append(_line_marker(frag.label))
        parts.append(frag.text)
    return "\n".join(parts) + "\n"
