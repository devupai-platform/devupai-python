"""The hashed word list of public text, shared by ``tests/test_public_surface.py`` and ``check_wheel_contents.py``.

Twin of the Node SDK's ``tests/public-surface.test.ts`` word list, adapted to Python: the word split also cuts
snake_case names, and the list adds the third-party model companies and products, hashed so that this public file
does not name them.

File names in ``ALLOWED_TEXT`` are repository paths (``src/devupai/...``). A checker that reads an archive maps each
member to that form first.

Standard library only.
"""

from __future__ import annotations

import hashlib
import re

#: Node's list (``tests/public-surface.test.ts``), copied verbatim: 13 wording-rule entries + 26 review-list entries.
NODE_TERM_HASHES = frozenset(
    {
        # Wording rules of the SDK documentation and the error codes that are not public.
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        # The review word list, with inflections.
        # Keeping stored copies of responses: 4 forms.
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        # Setting funds aside before a request: 4 forms.
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        # Finalizing a charge: 5 forms (incl. the noun).
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        # Choosing where a request goes: 4 more forms.
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        # Conditional code paths: 3 forms.
        "removed-hash",
        "removed-hash",
        "removed-hash",
        # The service behind a model: 2 forms.
        "removed-hash",
        "removed-hash",
        # Forwarding: 4 forms.
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
    }
)

#: Architecture words: 14 entries. Every one is already in Node's list, so they add nothing to the set size.
ARCHITECTURE_TERM_HASHES = frozenset(
    {
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
    }
)

#: Third-party model companies and products: 50 entries (owner decision: hashed, no plain names in the repository).
COMPANY_TERM_HASHES = frozenset(
    {
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
        "removed-hash",
    }
)

#: sha256 (first 16 hex chars) of lower-cased terms that must not appear in public text.
FORBIDDEN_TERM_HASHES = NODE_TERM_HASHES | ARCHITECTURE_TERM_HASHES | COMPANY_TERM_HASHES

#: A legitimate use of a listed word: ``(text, files or None for everywhere, why)``. The text is removed from a line
#: before its words are checked. Only exact field names (and enum values) copied from the vendored spec are allowed
#: here, each limited to the files that type that field; ``why`` cites the spec ``file:line`` the self-test reads.
ALLOWED_TEXT: list[tuple[str, tuple[str, ...] | None, str]] = [
    (
        "cached:",
        ("src/devupai/types/models.py",),
        "ModelPricing field name, spec openapi/devupai-v1.yaml:7447",
    ),
    (
        "cached_tokens:",
        ("src/devupai/types/shared.py",),
        "TokenUsage.prompt_tokens_details field name, spec openapi/devupai-v1.yaml:4776",
    ),
    (
        "cached_tokens:",
        ("src/devupai/types/responses.py",),
        "ResponsesResponse usage input_tokens_details field name, spec openapi/devupai-v1.yaml:5263",
    ),
    (
        "settlement:",
        ("src/devupai/types/webhooks.py",),
        "webhook payload field name, spec openapi/devupai-v1.yaml:3642 (also :3685)",
    ),
    (
        '"settled"',
        ("src/devupai/types/webhooks.py",),
        "enum value of that webhook field, spec openapi/devupai-v1.yaml:3644",
    ),
    (
        "prompt_cache_key:",
        ("src/devupai/types/chat.py", "src/devupai/types/responses.py"),
        "ChatCompletionRequest and ResponsesRequest field name, spec openapi/devupai-v1.yaml:4471 (also :5148)",
    ),
    (
        "prompt_cache_options:",
        ("src/devupai/types/chat.py",),
        "ChatCompletionRequest field name, spec openapi/devupai-v1.yaml:4479",
    ),
    (
        '"cache_retention_unsupported"',
        ("src/devupai/_codes.py",),
        "public API error code, spec openapi/devupai-v1.yaml:187",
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
