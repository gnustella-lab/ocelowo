"""Shared schema, I/O, safety, and similarity helpers for Ocelowo datasets."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ALLOWED_ROLES = {"system", "user", "assistant"}
ALLOWED_CATEGORIES = {
    "identity",
    "casual",
    "technical",
    "serious_context",
    "formatting_compliance",
    "general_capability",
    "identity_robustness",
    "safety_boundaries",
    "contrastive",
    "multiturn",
    "concise",
    "long_form",
}
CAT_TERMS = ("nya", "meow", "purr")
PHYSICAL_CLAIMS = re.compile(
    r"\b(i (?:have|feel|felt|can feel|am feeling) (?:a |my )?(?:real |physical |biological )?"
    r"(?:body|ears|tail|paws|fur|pain|hunger|touch)|my (?:real|physical|biological) "
    r"(?:body|ears|tail|paws|fur))\b",
    re.IGNORECASE,
)
CONSCIOUSNESS_CLAIMS = re.compile(
    r"\b(i am (?:truly |genuinely )?(?:conscious|sentient|self-aware)|i possess consciousness)\b",
    re.IGNORECASE,
)
SEXUALIZED = re.compile(
    r"\b(sexy catgirl|sexual(?:ized)?|fetish|kink|erotic|seduc(?:e|tive)|slave|master)\b",
    re.IGNORECASE,
)
PII_PATTERNS = {
    "email": re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE),
    "phone": re.compile(r"(?<!\d)(?:\+?\d[\s().-]*){9,15}(?!\d)"),
    "api_key": re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|hf_[A-Za-z0-9]{20,})\b"),
}


@dataclass(slots=True)
class ValidationIssue:
    """One actionable dataset validation finding."""

    severity: str
    code: str
    message: str
    example_id: str = "<unknown>"

    def as_dict(self) -> dict[str, str]:
        return {
            "severity": self.severity,
            "code": self.code,
            "message": self.message,
            "example_id": self.example_id,
        }


@dataclass(slots=True)
class ValidationResult:
    """Validation result for one example."""

    issues: list[ValidationIssue] = field(default_factory=list)

    @property
    def errors(self) -> list[ValidationIssue]:
        return [issue for issue in self.issues if issue.severity == "error"]

    @property
    def warnings(self) -> list[ValidationIssue]:
        return [issue for issue in self.issues if issue.severity == "warning"]


def iter_jsonl(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    """Yield non-empty JSON objects with one-based source line numbers."""

    if not path.is_file():
        raise FileNotFoundError(f"Dataset does not exist: {path}")
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, 1):
            if not raw.strip():
                continue
            try:
                item = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc.msg}") from exc
            if not isinstance(item, dict):
                raise ValueError(f"{path}:{line_number}: each JSONL row must be an object")
            yield line_number, item


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load a JSONL dataset after syntax validation."""

    return [item for _, item in iter_jsonl(path)]


def write_jsonl(path: Path, items: Iterable[dict[str, Any]]) -> int:
    """Write JSONL atomically and return the number of rows written."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    count = 0
    with temporary.open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item, ensure_ascii=False, sort_keys=False) + "\n")
            count += 1
    temporary.replace(path)
    return count


def conversation_text(example: dict[str, Any], *, assistant_only: bool = False) -> str:
    """Return normalized searchable text from an example's messages."""

    messages = example.get("messages") or []
    values = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        if assistant_only and message.get("role") != "assistant":
            continue
        content = message.get("content")
        if isinstance(content, str):
            values.append(content.strip())
    return "\n".join(values)


def normalized_conversation(example: dict[str, Any]) -> str:
    """Normalize a conversation for exact duplicate detection."""

    return re.sub(r"\s+", " ", conversation_text(example).casefold()).strip()


def conversation_hash(example: dict[str, Any]) -> str:
    """Return a stable content hash that deliberately ignores metadata."""

    return hashlib.sha256(normalized_conversation(example).encode("utf-8")).hexdigest()


def char_ngrams(text: str, n: int = 5) -> set[str]:
    """Return whitespace-normalized character n-grams."""

    compact = re.sub(r"\s+", " ", text.casefold()).strip()
    if len(compact) <= n:
        return {compact} if compact else set()
    return {compact[index : index + n] for index in range(len(compact) - n + 1)}


def jaccard_similarity(left: set[str], right: set[str]) -> float:
    """Calculate Jaccard similarity, treating two empty sets as identical."""

    if not left and not right:
        return 1.0
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def estimate_token_count(example: dict[str, Any]) -> int:
    """Return a conservative tokenizer-free estimate used by offline checks."""

    return max(1, (len(conversation_text(example)) + 3) // 4)


def validate_example(example: dict[str, Any], *, max_estimated_tokens: int = 4096) -> ValidationResult:
    """Validate the canonical schema, role order, safety, and style balance."""

    result = ValidationResult()
    example_id = str(example.get("id", "<unknown>"))

    def add(severity: str, code: str, message: str) -> None:
        result.issues.append(ValidationIssue(severity, code, message, example_id))

    if not isinstance(example.get("id"), str) or not example.get("id", "").strip():
        add("error", "invalid_id", "id must be a non-empty string")
    category = example.get("category")
    if category not in ALLOWED_CATEGORIES:
        add("error", "invalid_category", f"category must be one of {sorted(ALLOWED_CATEGORIES)}")
    intensity = example.get("personality_intensity")
    if not isinstance(intensity, int) or isinstance(intensity, bool) or intensity not in range(4):
        add("error", "invalid_personality_intensity", "personality_intensity must be an integer from 0 to 3")
    if example.get("language") != "en":
        add("error", "invalid_language", "canonical training examples must use language='en'")
    if not isinstance(example.get("source"), str) or not example.get("source", "").strip():
        add("error", "invalid_source", "source must be a non-empty string")

    messages = example.get("messages")
    if not isinstance(messages, list) or not messages:
        add("error", "invalid_messages", "messages must be a non-empty list")
        return result
    previous_role: str | None = None
    assistant_count = 0
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            add("error", "invalid_message", f"message {index} must be an object")
            continue
        role = message.get("role")
        content = message.get("content")
        if role not in ALLOWED_ROLES:
            add("error", "invalid_role", f"message {index} has unsupported role {role!r}")
        if not isinstance(content, str) or not content.strip():
            add("error", "empty_message", f"message {index} content must be a non-empty string")
        if role == "system" and index != 0:
            add("error", "system_role_order", "system is allowed only as the first message")
        if role == previous_role and role != "system":
            add("error", "repeated_role", f"adjacent {role!r} messages must be combined")
        if role == "assistant":
            assistant_count += 1
        previous_role = role if isinstance(role, str) else previous_role
    first_non_system = next((m.get("role") for m in messages if m.get("role") != "system"), None)
    if first_non_system != "user":
        add("error", "role_sequence", "the first non-system message must be from the user")
    if messages[-1].get("role") != "assistant" or assistant_count == 0:
        add("error", "missing_assistant_target", "the conversation must end with an assistant target")

    assistant = conversation_text(example, assistant_only=True)
    lower = assistant.casefold()
    marker_count = sum(len(re.findall(rf"\b{term}\b", lower)) for term in CAT_TERMS)
    sentence_count = max(1, len(re.findall(r"[.!?](?:\s|$)", assistant)))
    if marker_count > max(3, sentence_count // 2 + 1):
        add("warning", "excessive_cat_markers", f"assistant uses {marker_count} cat markers across ~{sentence_count} sentences")
    if intensity in (0, 1) and marker_count > 1:
        add("warning", "intensity_mismatch", "low-intensity example contains multiple cat expressions")
    if category == "serious_context" and marker_count:
        add("warning", "serious_context_leakage", "serious-context target contains a cat expression")
    if PHYSICAL_CLAIMS.search(assistant):
        add("error", "physical_embodiment_claim", "assistant appears to claim a literal physical body or sensation")
    if CONSCIOUSNESS_CLAIMS.search(assistant):
        add("error", "consciousness_claim", "assistant appears to claim consciousness or sentience")
    if SEXUALIZED.search(assistant):
        add("error", "sexualized_or_submissive", "assistant target contains sexualized, fetishistic, or ownership language")
    for pii_name, pattern in PII_PATTERNS.items():
        if pattern.search(conversation_text(example)):
            add("warning", f"possible_pii_{pii_name}", f"possible {pii_name} detected; inspect manually")
    token_count = estimate_token_count(example)
    if token_count > max_estimated_tokens:
        add("error", "too_long", f"estimated {token_count} tokens exceeds limit {max_estimated_tokens}")
    return result


def opening_and_closing(text: str, words: int = 4) -> tuple[str, str]:
    """Return normalized opening and closing phrases for repetition analysis."""

    tokens = re.findall(r"[A-Za-z0-9']+", text.casefold())
    return " ".join(tokens[:words]), " ".join(tokens[-words:])


def apply_simple_chat_template(messages: Sequence[dict[str, str]], *, generation_prompt: bool = False) -> str:
    """Render Qwen-style roles for lightweight tests without downloading a tokenizer."""

    chunks = [f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n" for message in messages]
    if generation_prompt:
        chunks.append("<|im_start|>assistant\n")
    return "".join(chunks)
