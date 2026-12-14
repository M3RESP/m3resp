"""The web interface service may call the M3Resp engine only.

The modules under ``src/m3resp/gui/`` must not import ``m3resp.adapters``,
``eitprocessing`` or ``resurfemg``. The science stays in the engine, so a
Python script, ``m3resp run`` and the interface give the same results.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import m3resp

GUI_DIR = Path(m3resp.__file__).parent / "gui"
FORBIDDEN = ("m3resp.adapters", "eitprocessing", "resurfemg")


def _module_name(path: Path) -> str:
    """Return the dotted module name of a file under ``src/m3resp``."""

    relative = path.relative_to(Path(m3resp.__file__).parent.parent).with_suffix("")
    parts = list(relative.parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _imported_modules(path: Path) -> list[str]:
    """Return the full names of all modules that a file imports."""

    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    package = _module_name(path)
    if path.name != "__init__.py":
        package = package.rpartition(".")[0]

    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.split(".")
                base = base[: len(base) - (node.level - 1)]
                module = ".".join([*base, node.module] if node.module else base)
            else:
                module = node.module or ""
            names.append(module)
            names.extend(f"{module}.{alias.name}" for alias in node.names)
    return names


def _is_forbidden(module: str) -> bool:
    return any(module == name or module.startswith(f"{name}.") for name in FORBIDDEN)


GUI_FILES = sorted(GUI_DIR.rglob("*.py"))


def test_gui_package_has_python_files():
    assert GUI_FILES, f"no Python files found under {GUI_DIR}"


@pytest.mark.parametrize("path", GUI_FILES, ids=lambda p: str(p.relative_to(GUI_DIR)))
def test_gui_module_imports_engine_only(path):
    forbidden = [name for name in _imported_modules(path) if _is_forbidden(name)]
    assert forbidden == [], f"{path.name} imports {forbidden}"


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("import eitprocessing", True),
        ("from resurfemg.helpers import x", True),
        ("from m3resp import adapters", True),
        ("from ..adapters import eit", True),
        ("from m3resp.workflows import service", False),
        ("import numpy", False),
    ],
)
def test_import_scan_finds_forbidden_imports(tmp_path, monkeypatch, source, expected):
    """The scan itself finds each written form of a forbidden import."""

    package_dir = tmp_path / "m3resp" / "gui"
    package_dir.mkdir(parents=True)
    (tmp_path / "m3resp" / "__init__.py").write_text("")
    module = package_dir / "probe.py"
    module.write_text(source + "\n")
    monkeypatch.setattr(m3resp, "__file__", str(tmp_path / "m3resp" / "__init__.py"))

    found = any(_is_forbidden(name) for name in _imported_modules(module))
    assert found is expected
