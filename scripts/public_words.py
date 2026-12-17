"""The word check of public text, shared by ``tests/test_public_surface.py`` and ``check_wheel_contents.py``.

Twin of the Node SDK's ``tests/public-surface.test.ts`` word check, adapted to Python: the word split also cuts
snake_case names.

The word list is not part of this repository. It is read from the private file that the ``DEVUP_PUBLIC_TERMS_FILE``
environment variable names (a CI secret): JSON with the lists ``node``, ``architecture`` and ``company``, each made
of the first 16 hex chars of sha256 of a lower-cased term. Without that file the check fails in CI (``CI`` set) and
is skipped locally, with a message that says so.

File names in ``ALLOWED_TEXT`` are repository paths (``src/devupai/...``). A checker that reads an archive maps each
member to that form first.

Standard library only.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import cast

#: The environment variable that names the private word-list file.
TERMS_ENV = "DEVUP_PUBLIC_TERMS_FILE"
_HASH = re.compile(r"[0-9a-f]{16}")


class PublicTermsError(RuntimeError):
    """The private word-list file is missing in CI, or present but malformed."""


@dataclass(frozen=True)
class PublicTerms:
    """The loaded word list. ``unavailable`` says why the lists are empty (local run without the file)."""

    node: frozenset[str]
    architecture: frozenset[str]
    company: frozenset[str]
    unavailable: str | None = None


def _in_ci(environ: Mapping[str, str]) -> bool:
    return environ.get("CI", "").strip().lower() not in ("", "0", "false", "no")


def _hashes(data: object, key: str, path: str) -> frozenset[str]:
    values: object = cast("dict[str, object]", data).get(key) if isinstance(data, dict) else None
    items: list[object] = list(cast("list[object]", values)) if isinstance(values, list) else []
    hashes = [v for v in items if isinstance(v, str) and _HASH.fullmatch(v)]
    if not isinstance(values, list) or len(hashes) != len(items):
        raise PublicTermsError(f"{path}: '{key}' must be a list of 16 lower-case hex chars")
    return frozenset(hashes)


def load_public_terms(environ: Mapping[str, str] = os.environ) -> PublicTerms:
    """Read the private word list. Fails closed in CI; returns empty lists with a reason locally."""
    path = environ.get(TERMS_ENV, "").strip()
    if path and Path(path).is_file():
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise PublicTermsError(f"{TERMS_ENV}: the file cannot be read as JSON ({type(exc).__name__})") from exc
        return PublicTerms(
            node=_hashes(data, "node", TERMS_ENV),
            architecture=_hashes(data, "architecture", TERMS_ENV),
            company=_hashes(data, "company", TERMS_ENV),
        )
    reason = f"{TERMS_ENV} is not set" if not path else f"{TERMS_ENV} names no readable file"
    if _in_ci(environ):
        raise PublicTermsError(f"{reason}: the public-text word check needs the private word list in CI")
    return PublicTerms(frozenset(), frozenset(), frozenset(), unavailable=reason)


_TERMS = load_public_terms()

#: Node's list (13 wording-rule entries + 26 review-list entries).
NODE_TERM_HASHES = _TERMS.node
#: Architecture words (14 entries, all already in Node's list).
ARCHITECTURE_TERM_HASHES = _TERMS.architecture
#: Third-party model companies and products (50 entries).
COMPANY_TERM_HASHES = _TERMS.company
#: sha256 (first 16 hex chars) of lower-cased terms that must not appear in public text.
FORBIDDEN_TERM_HASHES = NODE_TERM_HASHES | ARCHITECTURE_TERM_HASHES | COMPANY_TERM_HASHES
#: True when the private word list was loaded.
TERMS_AVAILABLE = _TERMS.unavailable is None
#: Why the word check is skipped locally (empty when it runs).
SKIP_MESSAGE = (
    "" if TERMS_AVAILABLE else f"public-text word check skipped locally: {_TERMS.unavailable} (CI fails without it)"
)

#: A legitimate use of a listed word: ``(text, files or None for everywhere, why)``. The text is removed from a line
#: before its words are checked. Only exact field names (and enum values) copied from the vendored spec are allowed
#: here, each limited to the files that type that field; ``why`` cites the spec ``file:line`` the self-test reads.
ALLOWED_TEXT: list[tuple[str, tuple[str, ...] | None, str]] = [
    (
        "cached:",
        ("src/devupai/types/models.py",),
        "ModelPricing field name, spec openapi/devupai-v1.yaml:9986",
    ),
    (
        "cached_tokens:",
        ("src/devupai/types/shared.py",),
        "TokenUsage.prompt_tokens_details field name, spec openapi/devupai-v1.yaml:7298",
    ),
    (
        "cached_tokens:",
        ("src/devupai/types/responses.py",),
        "ResponsesResponse usage input_tokens_details field name, spec openapi/devupai-v1.yaml:7785",
    ),
    (
        "settlement:",
        ("src/devupai/types/webhooks.py",),
        "webhook payload field name, spec openapi/devupai-v1.yaml:5285 (also :5328)",
    ),
    (
        '"settled"',
        ("src/devupai/types/webhooks.py",),
        "enum value of that webhook field, spec openapi/devupai-v1.yaml:5287",
    ),
    (
        "prompt_cache_key:",
        ("src/devupai/types/chat.py", "src/devupai/types/responses.py"),
        "ChatCompletionRequest and ResponsesRequest field name, spec openapi/devupai-v1.yaml:6993 (also :7670)",
    ),
    (
        "prompt_cache_options:",
        ("src/devupai/types/chat.py",),
        "ChatCompletionRequest field name, spec openapi/devupai-v1.yaml:7001",
    ),
    (
        '"cache_retention_unsupported"',
        ("src/devupai/_codes.py",),
        "public API error code, spec openapi/devupai-v1.yaml:233",
    ),
    (
        "first_hour_hold_dzd:",
        ("src/devupai/types/compute.py",),
        "ComputeInstanceQuote field name, spec openapi/devupai-v1.yaml:10862",
    ),
]

_WORD = re.compile(r"[A-Za-z0-9_]+(?:-[A-Za-z0-9_]+)*")
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


def term_hash(term: str) -> str:
    """The first 16 hex chars of sha256 of the lower-cased term."""
    return hashlib.sha256(term.lower().encode("utf-8")).hexdigest()[:16]


def words(text: str) -> list[str]:
    """Words of a text, lower-cased: identifiers and hyphenated words, plus their hyphen, snake_case and camelCase
    parts."""
    out: list[str] = []
    for token in _WORD.findall(text):
        out.append(token)
        for part in token.split("-"):
            out.append(part)
            out.extend(_CAMEL.split(part))
            for sub in part.split("_"):
                out.append(sub)
                out.extend(_CAMEL.split(sub))
    return [word.lower() for word in out if word]


def _applies(files: tuple[str, ...] | None, name: str) -> bool:
    return files is None or name in files


def line_hits(name: str, line: str, hashes: frozenset[str] = FORBIDDEN_TERM_HASHES) -> list[str]:
    """The listed words left in ``line`` of file ``name`` once the allowed texts of that file are removed."""
    rest = line
    for text, files, _why in ALLOWED_TEXT:
        if _applies(files, name):
            rest = rest.replace(text, " ")
    return [word for word in words(rest) if term_hash(word) in hashes]
