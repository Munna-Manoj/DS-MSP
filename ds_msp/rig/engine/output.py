"""Output stages: the acceptance record, the decision, and the files written."""

from __future__ import annotations

from .. import pipeline as _p
from .stage import register

#: Default output order.
OUTPUT_ORDER = ("acceptance", "decide", "write")

register("acceptance")(_p._step_acceptance)
register("decide")(_p._step_decide)
register("write")(_p._step_write)
