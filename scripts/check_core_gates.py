#!/usr/bin/env python3
"""Enforce Phase 1-2 core gates using pure Python stdlib (no external deps).

Checks:
1. Hard <= 450 LOC limit for app.py, src/, ui/, and demo/.
2. Import-layer boundaries matching .importlinter:
   - src  !-> demo, ui, training, inference
   - demo !-> ui, training, inference
   - ui   !-> training, inference
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAX_LOC = 450
WARN_LOC = 300
CORE_DIRS = ("src", "ui", "demo")
CORE_FILES = ("app.py",)

FORBIDDEN_IMPORTS: dict[str, set[str]] = {
    "src": {"demo", "ui", "training", "inference"},
    "demo": {"ui", "training", "inference"},
    "ui": {"training", "inference"},
}


def collect_core_files() -> list[Path]:
    files = [ROOT / name for name in CORE_FILES if (ROOT / name).is_file()]
    for folder in CORE_DIRS:
        base = ROOT / folder
        if base.is_dir():
            files.extend(
                p for p in sorted(base.rglob("*.py")) if "__pycache__" not in p.parts
            )
    return sorted(files)


def imported_top_level_modules(path: Path) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.append((node.lineno, alias.name.split(".")[0]))
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.append((node.lineno, node.module.split(".")[0]))
    return found


def main() -> int:
    files = collect_core_files()
    errors: list[str] = []
    warnings: list[str] = []

    for path in files:
        rel = path.relative_to(ROOT)
        loc = len(path.read_text(encoding="utf-8").splitlines())
        if loc > MAX_LOC:
            errors.append(f"[FAIL] LOC cap exceeded: {rel} has {loc} lines (> {MAX_LOC}).")
        elif loc > WARN_LOC:
            warnings.append(f"[WARN] Large file: {rel} has {loc} lines (> {WARN_LOC}).")

        top_pkg = rel.parts[0]
        forbidden = FORBIDDEN_IMPORTS.get(top_pkg)
        if forbidden:
            for lineno, mod in imported_top_level_modules(path):
                if mod in forbidden:
                    errors.append(
                        f"[FAIL] Boundary violation: {rel}:{lineno} imports forbidden package '{mod}'."
                    )

    for w in warnings:
        print(w)
    for e in errors:
        print(e, file=sys.stderr)

    print(
        f"Core gate summary: {len(files)} files checked | "
        f"{len(errors)} errors | {len(warnings)} warnings."
    )
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
