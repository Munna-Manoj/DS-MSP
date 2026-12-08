"""Sharing the lens-type-independent work when one camera's views are fitted with several lens
types.

Some steps of a camera's seed (:mod:`ds_msp.calib.camera_seed`) do not depend on the lens type:
the robust pinhole pre-calibration, the pinhole bearing inliers of each view and the radial
seed's poses and rays. A caller that fits several lens types to the same views (the Studio lens
check, :func:`ds_msp.studio.advisor.advise_from_views`) opens :func:`shared_seed_work` around
the fits, and each step then runs once per distinct input. The steps are deterministic, so a
shared result is the one a fresh run would give; outside the block nothing is kept.
"""

from __future__ import annotations

import copy
import hashlib
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Callable, Dict, Iterator, Optional

import numpy as np

_MEMO: ContextVar[Optional[Dict[Any, Any]]] = ContextVar("ds_msp_seed_memo", default=None)


@contextmanager
def shared_seed_work() -> Iterator[None]:
    """Within this block (in this thread or task), lens-type-independent seed steps run once per
    distinct input. Nested blocks share the outermost one's results."""
    token = _MEMO.set({}) if _MEMO.get() is None else None
    try:
        yield
    finally:
        if token is not None:
            _MEMO.reset(token)


def _feed(h, part) -> None:
    if part is None:
        h.update(b"N")
    elif isinstance(part, (list, tuple)):
        h.update(b"L%d" % len(part))
        for p in part:
            _feed(h, p)
    elif isinstance(part, (str, int, float)):
        h.update(repr(part).encode())
    else:
        a = np.ascontiguousarray(part)
        h.update(str((a.dtype.str, a.shape)).encode())
        h.update(a.tobytes())


def memoized(kind: str, inputs: Any, compute: Callable[[], Any]) -> Any:
    """``compute()``, or a copy of its earlier result for the same ``kind`` and ``inputs`` (arrays,
    numbers, strings, ``None`` and lists of them, compared by value) inside
    :func:`shared_seed_work`."""
    memo = _MEMO.get()
    if memo is None:
        return compute()
    h = hashlib.sha256(kind.encode())
    _feed(h, inputs)
    key = h.hexdigest()
    if key not in memo:
        memo[key] = compute()
    return copy.deepcopy(memo[key])
