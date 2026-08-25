"""ShrinkRay error hierarchy.

Every failure the user can hit is re-raised as a :class:`ShrinkRayError`
carrying a one-line plain-English message, a suggested fix, and a process
exit code. The CLI catches these at the top level and prints them nicely.

Exit codes (stable contract):
    0 — success
    1 — model error (unreadable, unsupported, conversion failed)
    2 — missing optional dependency
    3 — converted fine but does not fit the target chip
"""

from __future__ import annotations


class ShrinkRayError(Exception):
    """Base error with a friendly message, a suggested fix, and an exit code.

    Args:
        message: One-line, plain-English description of what went wrong.
        suggestion: Concrete next step the user can take to fix it.
        exit_code: Process exit code (see module docstring).
    """

    exit_code: int = 1

    def __init__(self, message: str, suggestion: str = "", exit_code: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.suggestion = suggestion
        if exit_code is not None:
            self.exit_code = exit_code

    def __str__(self) -> str:
        """Return the one-line message (suggestion is printed separately by the CLI)."""
        return self.message


class ModelError(ShrinkRayError):
    """The input model is missing, unreadable, or in an unsupported format."""

    exit_code = 1


class MissingDependencyError(ShrinkRayError):
    """An optional dependency (e.g. ESP-PPQ) required for this operation is absent."""

    exit_code = 2


class FitError(ShrinkRayError):
    """Conversion succeeded, but the artifact does not fit the target chip."""

    exit_code = 3
