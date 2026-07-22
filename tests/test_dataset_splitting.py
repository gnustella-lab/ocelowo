"""Tests for deterministic, leakage-free category-stratified splitting."""

from __future__ import annotations

from copy import deepcopy

import pytest

from scripts.split_dataset import assert_no_leakage, deterministic_split


def examples() -> list[dict]:
    rows = []
    for category in ("identity", "technical"):
        for index in range(10):
            rows.append({
                "id": f"{category}_{index}",
                "category": category,
                "personality_intensity": index % 3,
                "language": "en",
                "source": "curated",
                "messages": [
                    {"role": "user", "content": f"Question {category} {index}"},
                    {"role": "assistant", "content": f"Answer {category} {index}"},
                ],
            })
    return rows


def test_split_is_deterministic() -> None:
    first = deterministic_split(examples(), seed=42)
    second = deterministic_split(examples(), seed=42)
    assert {key: [row["id"] for row in value] for key, value in first.items()} == {
        key: [row["id"] for row in value] for key, value in second.items()
    }


def test_split_has_no_leakage_and_expected_sizes() -> None:
    splits = deterministic_split(examples(), seed=42)
    assert_no_leakage(splits)
    assert {key: len(value) for key, value in splits.items()} == {"train": 16, "validation": 2, "test": 2}


def test_duplicate_conversation_refuses_split() -> None:
    rows = examples()
    duplicate = deepcopy(rows[0])
    duplicate["id"] = "different_id"
    rows.append(duplicate)
    with pytest.raises(ValueError, match="duplicate conversation"):
        deterministic_split(rows)


def test_explicit_leakage_check_catches_duplicate_id() -> None:
    row = examples()[0]
    with pytest.raises(ValueError, match="id leakage"):
        assert_no_leakage({"train": [row], "validation": [deepcopy(row)], "test": []})
