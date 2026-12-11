"""The layout's import rules (ADR-0024, items 3 and 7)."""

from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(), str(path))
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            out.add(node.module)
    return out


def test_the_front_end_never_imports_the_engine():
    offenders = {
        str(p.relative_to(ROOT)): sorted(m for m in imported_modules(p) if m == "engine" or m.startswith("engine."))
        for p in (ROOT / "frontend").rglob("*.py")
    }
    assert {k: v for k, v in offenders.items() if v} == {}


def model_names() -> list[str]:
    """Each architecture's folder under engine/models/."""
    return sorted(p.name for p in (ROOT / "engine" / "models").iterdir() if (p / "__init__.py").is_file())


def test_the_engine_outside_models_names_no_model():
    names = model_names()
    assert "qwen4exp" in names
    offenders = {
        str(p.relative_to(ROOT)): found
        for p in (ROOT / "engine").rglob("*.py")
        if "models" not in p.relative_to(ROOT / "engine").parts and (found := [n for n in names if n in p.read_text()])
    }
    assert offenders == {}


def test_protocol_imports_nothing_of_ours():
    ours = {"engine", "frontend", "tools", "tests"}
    assert {m.split(".")[0] for m in imported_modules(ROOT / "protocol.py")} & ours == set()


def test_shared_opencl_headers_do_not_define_kernel_entry_points():
    headers = [p for name in ("include", "shared") for p in (ROOT / "kernels" / name).rglob("*.h")]
    assert headers
    for header in headers:
        source = re.sub(r"/\*.*?\*/|//[^\n]*", "", header.read_text(), flags=re.DOTALL)
        assert not re.search(r"\b(?:__kernel|kernel)\b", source), header.relative_to(ROOT)
