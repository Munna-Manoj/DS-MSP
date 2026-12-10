"""Small, dependency-free presentation helpers for command-line tools."""
from __future__ import annotations

import shutil
import sys
import time
from dataclasses import dataclass
from weakref import WeakKeyDictionary


def terminal_width() -> int:
    """Use a readable column width, including when output is redirected."""
    return max(20, min(100, shutil.get_terminal_size(fallback=(80, 24)).columns))


@dataclass
class _Line:
    count: int = 0
    width: int = 0
    pending: str = ''
    printed: str = ''


_lines: WeakKeyDictionary = WeakKeyDictionary()


def live_line(msg: str, *, stream=None, throttle_every: int = 25, force: bool = False) -> None:
    """One bounded line on a terminal; first/every N/final update in a log.

    Call ``end_live`` at a stage boundary to flush the last buffered log update.
    ``force`` keeps the first and final image of each camera visible.
    """
    stream = stream if stream is not None else sys.stdout
    state = _lines.setdefault(stream, _Line())
    # Paths and model names are data, not terminal escape sequences.
    msg = ''.join(c if c.isprintable() else ' ' for c in str(msg))
    state.count += 1
    state.pending = msg
    if stream.isatty():
        limit = terminal_width() - 1
        shown = msg if len(msg) <= limit else msg[:limit - 3] + '...'
        stream.write('\r' + shown + ' ' * max(0, min(state.width, limit) - len(shown)))
        state.width = len(shown)
        state.printed = msg
        stream.flush()
    elif force or state.count == 1 or state.count % max(1, throttle_every) == 0:
        stream.write(msg + '\n')
        state.printed = msg
        stream.flush()


def end_live(*, stream=None) -> None:
    """Finish a terminal line or flush the final buffered log message."""
    stream = stream if stream is not None else sys.stdout
    state = _lines.pop(stream, None)
    if state is None:
        return
    if stream.isatty() and state.width:
        stream.write('\n')
    elif state.pending != state.printed:
        stream.write(state.pending + '\n')
    stream.flush()


class Stage:
    """A labelled start and completion, with elapsed time and an explicit failed state."""

    def __init__(self, title: str, verbose: bool = True, stream=None):
        self.title = title
        self.verbose = verbose
        self.stream = stream if stream is not None else sys.stdout
        self.t0 = 0.0

    def __enter__(self):
        self.t0 = time.monotonic()
        end_live(stream=self.stream)
        if self.verbose:
            self.stream.write(f'\n[run] {self.title}\n')
            self.stream.flush()
        return self

    def __exit__(self, exc_type, exc, tb):
        end_live(stream=self.stream)
        if self.verbose:
            status = 'done' if exc_type is None else 'failed'
            self.stream.write(f'[{status}] {self.title} ({time.monotonic() - self.t0:.1f}s)\n')
            self.stream.flush()
