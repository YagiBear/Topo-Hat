"""Python-side types shared with the native module."""

from __future__ import annotations


class ItmError(RuntimeError):
    """The model reported an error code.

    Attributes: ``code`` (int), ``name`` (e.g. ``ERROR__FREQUENCY``), ``meaning``,
    ``context`` (the failing function) and ``warnings`` (the warning bit mask at the time).
    """

    def __init__(self, code: int, name: str, meaning: str, context: str = "", warnings: int = 0) -> None:
        super().__init__(f"{context} failed: {name} ({code}): {meaning}")
        self.code = code
        self.name = name
        self.meaning = meaning
        self.context = context
        self.warnings = warnings

    def __reduce__(self):
        return (type(self), (self.code, self.name, self.meaning, self.context, self.warnings))
