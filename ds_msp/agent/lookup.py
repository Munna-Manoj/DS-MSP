"""Answers about DS-MSP itself, read from the installed package.

An assistant that wants to call the Python API, set a config key or understand a reason code
would otherwise read source files or fetch docs for a different release. :func:`lookup` answers
from what is installed: public names (``__all__`` of the package and its subpackages) with
signature and docstring, the config schema, the camera models with their parameter order, and
the reason-code table of the troubleshooting skill.
"""
from __future__ import annotations

import importlib
import inspect
import re
from typing import Any, Dict, List, Optional, Tuple

from . import SKILLS_DIR
from .protocol import ToolError

#: Subpackages whose ``__all__`` is the public API.
PUBLIC_MODULES = ("ds_msp", "ds_msp.rig", "ds_msp.calib", "ds_msp.models", "ds_msp.adapt",
                  "ds_msp.io", "ds_msp.ops", "ds_msp.mvg", "ds_msp.stereo", "ds_msp.geometry",
                  "ds_msp.isaac_sim")
MAX_DOC = 1800
TOPICS = ("api", "config", "models", "reasons", "skills")


def _public() -> List[Tuple[str, Any]]:
    out, seen = [], set()
    for mod_name in PUBLIC_MODULES:
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        for name in getattr(mod, "__all__", ()) or ():
            obj = getattr(mod, name, None)
            if obj is None or name.startswith("_"):
                continue
            key = (getattr(obj, "__module__", mod_name), getattr(obj, "__qualname__", name))
            full = f"{mod_name}.{name}"
            if key in seen and not inspect.ismodule(obj):
                continue
            seen.add(key)
            out.append((full, obj))
    return out


def _signature(obj: Any) -> Optional[str]:
    try:
        return str(inspect.signature(obj))
    except (TypeError, ValueError):
        return None


def _doc(obj: Any, limit: int = MAX_DOC) -> str:
    doc = inspect.getdoc(obj) or ""
    return doc if len(doc) <= limit else doc[:limit].rsplit("\n", 1)[0] + "\n[... truncated]"


def _first_line(obj: Any) -> str:
    return (inspect.getdoc(obj) or "").strip().split("\n", 1)[0][:140]


def api(query: str) -> Dict[str, Any]:
    """One public name in full (signature, docstring, methods of a class), or the names that
    match ``query`` with their first doc line."""
    q = query.strip()
    names = _public()
    exact = [(n, o) for n, o in names if n == q or n.rsplit(".", 1)[-1] == q]
    if not exact and "." in q:                             # e.g. ds_msp.rig.calibrate.foo
        mod_name, _, attr = q.rpartition(".")
        try:
            obj = getattr(importlib.import_module(mod_name), attr)
            exact = [(q, obj)]
        except (ImportError, AttributeError):
            pass
    if len(exact) >= 1:
        full, obj = exact[0]
        out: Dict[str, Any] = {"name": full, "kind": "class" if inspect.isclass(obj) else
                               "function" if callable(obj) else type(obj).__name__}
        sig = _signature(obj)
        if sig:
            out["signature"] = f"{full.rsplit('.', 1)[-1]}{sig}"
        out["doc"] = _doc(obj)
        if inspect.isclass(obj):
            methods = {}
            for m, f in inspect.getmembers(obj):
                if m.startswith("_") or not (inspect.isfunction(f) or inspect.ismethod(f)
                                             or isinstance(f, property)):
                    continue
                s = _signature(f) if not isinstance(f, property) else None
                methods[m] = (f"{m}{s}  " if s else f"{m}  ") + _first_line(f)
            out["members"] = methods
        if len(exact) > 1:
            out["also"] = [n for n, _ in exact[1:]]
        return out
    words = [w for w in re.split(r"[\s_.]+", q.lower()) if w]
    hits = []
    for full, obj in names:
        text = (full + " " + _first_line(obj)).lower()
        score = sum(w in text for w in words)
        if score:
            hits.append((score, full, _first_line(obj)))
    hits.sort(key=lambda h: (-h[0], h[1]))
    if not hits:
        raise ToolError(f"no public name matches {query!r}; try a shorter word, or topic "
                        f"'api' with an empty query to list modules")
    return {"query": query, "matches": [{"name": n, "about": d} for _, n, d in hits[:25]],
            "next": "call lookup again with one exact name for its signature and docstring"}


def api_index() -> Dict[str, Any]:
    by_mod: Dict[str, List[str]] = {}
    for full, _ in _public():
        mod, _, name = full.rpartition(".")
        by_mod.setdefault(mod, []).append(name)
    return {"public_api": by_mod,
            "next": "lookup topic='api' query='<name>' gives the signature and docstring"}


def config(query: str = "") -> Dict[str, Any]:
    """Keys of the rig calibration config (calib_param.yml), from the schema the loader uses."""
    from ..rig.config_schema import PROPERTIES

    keys = [k for k in re.split(r"[\s,]+", query.strip()) if k]
    if keys and all(k in PROPERTIES for k in keys):
        chosen = keys
    elif keys:
        words = [w.lower() for w in keys]
        chosen = [k for k, p in PROPERTIES.items()
                  if any(w in k.lower() or w in str(p.get("description", "")).lower() for w in words)]
        if not chosen:
            raise ToolError(f"no config key matches {query!r}")
    else:
        chosen = [k for k, p in PROPERTIES.items() if p.get("x-level") == "basic"]
    out = {}
    for k in chosen:
        p = PROPERTIES[k]
        t = p.get("type")
        row = {"type": "|".join(t) if isinstance(t, list) else t, "default": p.get("default"),
               "about": p.get("description")}
        if p.get("enum"):
            row["one_of"] = p["enum"]
        if (p.get("items") or {}).get("enum"):
            row["each_one_of"] = p["items"]["enum"]
        out[k] = row
    doc: Dict[str, Any] = {"keys": out}
    if not keys:
        doc["note"] = (f"basic keys only; {len(PROPERTIES) - len(chosen)} expert keys more: "
                       f"lookup topic='config' query='<word or key>'")
    return doc


def models() -> Dict[str, Any]:
    from ..models.registry import _BY_NAME

    return {"models": {name: {"params": list(cls.param_names), "about": _first_line(cls)}
                       for name, cls in sorted(_BY_NAME.items())},
            "choose": "kb or ds for fisheye (wide, >~120 deg); radtan for ordinary lenses; "
                      "eucm/ucm also cover wide lenses. Parameters follow this order in "
                      "--params and in distortion vectors (after fx fy cx cy)."}


def reasons(code: str = "") -> Dict[str, Any]:
    """Rows of the reason-code table in the troubleshooting skill."""
    text = (SKILLS_DIR / "ds-msp-troubleshoot" / "SKILL.md").read_text(encoding="utf-8")
    rows = [r for r in text.splitlines() if r.startswith("| `")]
    table = {}
    for r in rows:
        cells = [c.strip() for c in r.strip("|").split("|")]
        if len(cells) >= 4:
            for c in re.findall(r"`([a-z_<>]+)`", cells[0]):
                table[c] = {"level": cells[1], "meaning": cells[2], "what_to_do": cells[3]}
    if code:
        hit = {c: v for c, v in table.items() if code.lower() in c}
        if not hit:
            raise ToolError(f"unknown reason code {code!r}; known: {', '.join(sorted(table))}")
        return {"reasons": hit}
    return {"reasons": table,
            "exit_codes": {"0": "PROCEED", "2": "PROCEED_WITH_CAUTION", "3": "DO_NOT_USE", "1": "error"}}


def skills() -> Dict[str, Any]:
    out = {}
    for path in sorted(SKILLS_DIR.glob("*/SKILL.md")):
        head = path.read_text(encoding="utf-8").split("---")[1] if path.read_text(encoding="utf-8").startswith("---") else ""
        m = re.search(r"^description:\s*(.+)$", head, re.M)
        out[path.parent.name] = {"about": (m.group(1).strip() if m else "")[:300], "path": str(path)}
    return {"skills": out, "note": "read a skill file for step-by-step instructions"}


def lookup(topic: str, query: str = "") -> Dict[str, Any]:
    topic = (topic or "").strip().lower()
    if topic == "api":
        return api(query) if query.strip() else api_index()
    if topic == "config":
        return config(query)
    if topic == "models":
        return models()
    if topic == "reasons":
        return reasons(query.strip())
    if topic == "skills":
        return skills()
    raise ToolError(f"unknown topic {topic!r}; topics: {', '.join(TOPICS)}")
