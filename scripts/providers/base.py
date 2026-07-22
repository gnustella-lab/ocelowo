"""Provider protocol for synthetic dataset generation."""

from __future__ import annotations

from typing import Protocol


class GenerationProvider(Protocol):
    """Minimal interface that isolates API-specific behavior."""

    model_name: str

    def generate(self, *, system_prompt: str, user_prompt: str, seed: int | None) -> str:
        """Return one provider response as text."""
