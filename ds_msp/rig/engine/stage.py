"""Stage protocol, the stage registry and the runner.

A stage is any object with a ``name`` and a ``run(ctx)`` method that reads and updates a
:class:`~ds_msp.rig.engine.context.RunContext`. The default rig run is a list of registered
stages (:mod:`ds_msp.rig.engine.default`); a contributor changes one step by passing another
list (``calibrate_rig(..., stages=...)``, ``calibrate_scenario(..., stages=...)``) or by
replacing a registry entry, which every default list then uses.
"""

from __future__ import annotations

import sys
from contextlib import contextmanager
from dataclasses import dataclass
from typing import (Callable, Dict, Iterator, List, Mapping, Optional, Protocol, Sequence, Tuple,
                    Union, runtime_checkable)

from .context import RunContext


@runtime_checkable
class Stage(Protocol):
    """One step of a rig run."""

    @property
    def name(self) -> str:
        """The name the stage is listed and registered under."""
        ...

    def run(self, ctx: RunContext) -> None:
        """Read and update ``ctx``; raise to stop the run."""
        ...


@dataclass(frozen=True)
class FunctionStage:
    """A stage made from a plain function ``fn(ctx) -> None``."""

    name: str
    fn: Callable[[RunContext], None]

    def run(self, ctx: RunContext) -> None:
        self.fn(ctx)

    def __call__(self, ctx: RunContext) -> None:
        self.fn(ctx)


_REGISTRY: Dict[str, Stage] = {}

StageLike = Union[Stage, Callable[[RunContext], None]]


def as_stage(obj: StageLike, name: Optional[str] = None) -> Stage:
    """Return ``obj`` as a `Stage`: a stage is returned unchanged, a function is wrapped."""
    if isinstance(obj, Stage) and not isinstance(obj, type):
        return obj
    if callable(obj):
        return FunctionStage(str(name or getattr(obj, "__name__", "stage")), obj)
    raise TypeError(f"not a stage or a function of the run context: {obj!r}")


def register(name: str, *, replace: bool = False) -> Callable[[StageLike], Stage]:
    """Decorator: register a function ``fn(ctx)`` (or a stage object) under ``name``.

    A name already registered raises ``ValueError`` unless ``replace=True``; the default stage
    lists look names up when they are built, so a replaced entry is used by every later run.
    Returns the registered `Stage`."""
    def deco(obj: StageLike) -> Stage:
        if name in _REGISTRY and not replace:
            raise ValueError(f"a rig stage named {name!r} is already registered; "
                             "pass replace=True to swap it")
        stage = as_stage(obj, name)
        if stage.name != name:
            stage = FunctionStage(name, stage.run)
        _REGISTRY[name] = stage
        return stage
    return deco


def get(name: str) -> Stage:
    """The stage registered under ``name``."""
    try:
        return _REGISTRY[name]
    except KeyError:
        raise KeyError(f"no rig stage named {name!r}; registered: {sorted(_REGISTRY)}") from None


def registered() -> List[str]:
    """Names of every registered stage, sorted."""
    return sorted(_REGISTRY)


@contextmanager
def swapped(name: str, stage: StageLike) -> Iterator[Stage]:
    """Replace the registered stage ``name`` inside a ``with`` block, then restore it."""
    old = get(name)
    new = register(name, replace=True)(stage)
    try:
        yield new
    finally:
        _REGISTRY[name] = old


def _index(stages: Sequence[Stage], name: str) -> int:
    for i, s in enumerate(stages):
        if s.name == name:
            return i
    raise KeyError(f"no stage named {name!r} in {[s.name for s in stages]}")


def replace_stage(stages: Sequence[Stage], name: str, new: StageLike) -> List[Stage]:
    """A copy of ``stages`` with the stage called ``name`` replaced by ``new``."""
    out = list(stages)
    out[_index(out, name)] = as_stage(new, name)
    return out


def insert_after(stages: Sequence[Stage], name: str, new: StageLike) -> List[Stage]:
    """A copy of ``stages`` with ``new`` inserted right after the stage called ``name``."""
    out = list(stages)
    out.insert(_index(out, name) + 1, as_stage(new))
    return out


def insert_before(stages: Sequence[Stage], name: str, new: StageLike) -> List[Stage]:
    """A copy of ``stages`` with ``new`` inserted right before the stage called ``name``."""
    out = list(stages)
    out.insert(_index(out, name), as_stage(new))
    return out


def run_stages(stages: Sequence[StageLike], ctx: RunContext) -> RunContext:
    """Run ``stages`` in order on ``ctx``; each name is appended to ``ctx.stages_run`` first."""
    for s in stages:
        stage = as_stage(s)
        ctx.stages_run.append(stage.name)
        stage.run(ctx)
    return ctx


def caller_stacklevel(targets: Mapping[Tuple[str, str], int]) -> int:
    """``stacklevel`` that makes a warning raised by the calling function point where the
    entry point's own warning pointed before the run was split into stages.

    ``targets`` maps ``(module, function)`` of an entry point to an offset: ``1`` attributes the
    warning to whoever called that entry point, ``0`` to the entry point itself. The innermost
    matching frame wins; with none on the stack the warning points at the caller's caller."""
    f = sys._getframe(1)
    level = 1
    while f is not None:
        key = (f.f_globals.get("__name__", ""), f.f_code.co_name)
        if key in targets:
            return level + targets[key]
        f = f.f_back  # type: ignore[assignment]
        level += 1
    return 2
