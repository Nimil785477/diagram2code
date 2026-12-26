from __future__ import annotations

from pathlib import Path

import tomllib

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "diagram2code"


def test_every_non_python_file_is_declared_as_package_data() -> None:
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    patterns = config["tool"]["setuptools"]["package-data"]["diagram2code"]

    declared = {path for pattern in patterns for path in PACKAGE.glob(pattern)}
    present = {
        path for path in PACKAGE.rglob("*") if path.is_file() and path.suffix not in {".py", ".pyc"}
    }

    assert PACKAGE / "predictors" / "learned_model.json" in declared
    assert PACKAGE / "predictors" / "learned_image_model.json" in declared
    assert PACKAGE / "predictors" / "arrowhead_model.json" in declared
    assert PACKAGE / "datasets" / "examples" / "minimal_v1" / "dataset.json" in declared
    assert present - declared == set()
