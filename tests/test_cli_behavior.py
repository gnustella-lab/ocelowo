"""Smoke-test required command-line interfaces without model downloads."""

from __future__ import annotations

import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    "script",
    [
        "generate_dataset.py",
        "validate_dataset.py",
        "deduplicate_dataset.py",
        "split_dataset.py",
        "inspect_model.py",
        "train_colab.py",
        "evaluate_personality.py",
        "compare_models.py",
        "build_report.py",
    ],
)
def test_help_succeeds(script: str) -> None:
    result = subprocess.run(
        [sys.executable, f"scripts/{script}", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout.casefold()
