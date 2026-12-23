"""Which camera lenses a rig solve holds fixed.

``fix_intrinsics`` arguments across the rig pipeline accept either a bool (``True`` holds
every camera's lens, ``False``/``None`` holds none) or a collection of camera ids (hold
those, estimate the rest jointly). :func:`held_intrinsics` turns any of these into one set,
so every solver step asks the same question per camera: is ``c`` held?
"""

from __future__ import annotations

from typing import Collection, FrozenSet, Iterable, Optional, Union

#: What a ``fix_intrinsics`` argument may be.
FixIntrinsics = Union[bool, None, Collection[int]]


def held_intrinsics(fix: FixIntrinsics, cams: Iterable[int]) -> FrozenSet[int]:
    """The camera ids among ``cams`` whose intrinsics are held fixed.

    ``True`` means every camera in ``cams``; ``False`` or ``None`` means none; a collection
    means those camera ids (ids not in ``cams`` are ignored, so a held set may name cameras
    a sub-problem does not contain).
    """
    cams = frozenset(int(c) for c in cams)
    if isinstance(fix, (str, bytes)):
        raise TypeError("fix_intrinsics must be a bool or a collection of camera ids, got a string")
    if not is_collection(fix):
        return cams if fix else frozenset()          # bool, None (and numpy bools)
    return frozenset(int(c) for c in fix) & cams    # type: ignore[union-attr]


def is_collection(fix: FixIntrinsics) -> bool:
    """True when ``fix`` names cameras (a collection) rather than all-or-none (a bool)."""
    return hasattr(fix, "__iter__") and not isinstance(fix, (str, bytes))


def held_or_bool(held: FrozenSet[int], cams: Iterable[int]):
    """The plain form of ``held`` for callers that still take a bool: ``False`` when none
    are held, ``True`` when all of ``cams`` are, else the set itself."""
    cams = frozenset(cams)
    if not held:
        return False
    if held >= cams:
        return True
    return held


def is_partial(fix: FixIntrinsics, cams: Iterable[int]) -> bool:
    """True when some but not all of ``cams`` are held."""
    cams = frozenset(cams)
    held = held_intrinsics(fix, cams)
    return bool(held) and held != cams


def describe_held(fix: FixIntrinsics, cams: Iterable[int]) -> Optional[list]:
    """Sorted held camera ids when the set is partial, else ``None`` (all or none)."""
    cams = frozenset(cams)
    held = held_intrinsics(fix, cams)
    return sorted(held) if held and held != cams else None
