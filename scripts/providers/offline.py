"""Offline provider that replays manually supplied JSONL examples."""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Any

try:
    from scripts.dataset_common import load_jsonl
except ModuleNotFoundError:
    from dataset_common import load_jsonl  # type: ignore[no-redef]


class OfflineProvider:
    """Replay examples without network calls or API credits."""

    model_name = "offline-manual"

    def __init__(self, source: Path) -> None:
        self._items: deque[dict[str, Any]] = deque(load_jsonl(source))

    def generate(self, *, system_prompt: str, user_prompt: str, seed: int | None) -> str:
        del system_prompt, user_prompt, seed
        if not self._items:
            raise RuntimeError("offline source is exhausted")
        return json.dumps(self._items.popleft(), ensure_ascii=False)
