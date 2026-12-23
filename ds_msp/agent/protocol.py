"""A small Model Context Protocol server over stdio, with no third-party dependency.

MCP over stdio is JSON-RPC 2.0: one JSON message per line on stdin and stdout
(https://modelcontextprotocol.io/specification). This module implements the part a local tool
server needs: ``initialize``, ``ping``, ``tools/list``, ``tools/call``, ``prompts/list`` and
``prompts/get``. Tools answer with one text block; a tool that fails answers ``isError`` with the
reason, so the assistant can read and correct it, and the server keeps running.

Anything else the process prints (the calibration prints progress) must not reach stdout, where
it would break the protocol. :func:`serve` therefore moves file descriptor 1 to stderr before any
tool runs and writes protocol messages to a private copy of the original stdout.
"""
from __future__ import annotations

import json
import os
import sys
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, IO, List, Optional

#: Protocol revisions this server speaks, newest first. A client asking for one of them gets
#: it; any other request gets the newest (the client then decides whether to continue).
PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")

PARSE_ERROR, INVALID_REQUEST, METHOD_NOT_FOUND, INVALID_PARAMS, INTERNAL_ERROR = (
    -32700, -32600, -32601, -32602, -32603)


class ToolError(Exception):
    """A tool refused its input or could not finish. The message goes to the assistant as the
    tool's answer, so it says what to change."""


@dataclass
class Tool:
    name: str
    description: str
    input_schema: Dict[str, Any]
    handler: Callable[..., Any]
    read_only: bool = True
    title: Optional[str] = None

    def describe(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"name": self.name, "description": self.description,
                               "inputSchema": self.input_schema,
                               "annotations": {"readOnlyHint": self.read_only,
                                               "destructiveHint": False,
                                               "openWorldHint": False}}
        if self.title:
            out["title"] = self.title
            out["annotations"]["title"] = self.title
        return out


@dataclass
class Prompt:
    name: str
    description: str
    render: Callable[..., str]
    arguments: List[Dict[str, Any]] = field(default_factory=list)

    def describe(self) -> Dict[str, Any]:
        return {"name": self.name, "description": self.description, "arguments": self.arguments}


def dumps(value: Any) -> str:
    """Compact JSON: the text a tool answers with. Non-finite numbers become ``null``."""
    return json.dumps(_finite(value), separators=(",", ":"), ensure_ascii=False, default=str)


def _finite(o: Any) -> Any:
    if isinstance(o, float):
        return o if o == o and o not in (float("inf"), float("-inf")) else None
    if isinstance(o, dict):
        return {str(k): _finite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_finite(v) for v in o]
    return o


class Server:
    """Dispatches JSON-RPC requests to registered tools and prompts."""

    def __init__(self, name: str, version: str, instructions: str = ""):
        self.name, self.version, self.instructions = name, version, instructions
        self.tools: Dict[str, Tool] = {}
        self.prompts: Dict[str, Prompt] = {}

    def add_tool(self, tool: Tool) -> None:
        self.tools[tool.name] = tool

    def add_prompt(self, prompt: Prompt) -> None:
        self.prompts[prompt.name] = prompt

    # -- one message -------------------------------------------------------------------------
    def handle(self, message: Any) -> Optional[Any]:
        """The response to one parsed message, or ``None`` for a notification."""
        if isinstance(message, list):                       # a JSON-RPC batch
            out = [r for r in (self.handle(m) for m in message) if r is not None]
            return out or None
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            return _error(None, INVALID_REQUEST, "not a JSON-RPC 2.0 message")
        method, mid = message.get("method"), message.get("id")
        if method is None:                                   # a response to us: ignore
            return None
        notification = "id" not in message
        params = message.get("params") or {}
        try:
            result = self._dispatch(method, params)
        except _RpcError as exc:
            return None if notification else _error(mid, exc.code, str(exc))
        except Exception as exc:                             # never let one call kill the server
            traceback.print_exc(file=sys.stderr)
            return None if notification else _error(mid, INTERNAL_ERROR, f"{type(exc).__name__}: {exc}")
        if notification:
            return None
        return {"jsonrpc": "2.0", "id": mid, "result": result}

    def _dispatch(self, method: str, params: Dict[str, Any]) -> Any:
        if method == "initialize":
            asked = params.get("protocolVersion")
            caps: Dict[str, Any] = {"tools": {"listChanged": False}}
            if self.prompts:
                caps["prompts"] = {"listChanged": False}
            out = {"protocolVersion": asked if asked in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0],
                   "capabilities": caps,
                   "serverInfo": {"name": self.name, "version": self.version}}
            if self.instructions:
                out["instructions"] = self.instructions
            return out
        if method == "ping":
            return {}
        if method.startswith("notifications/"):
            return None
        if method == "tools/list":
            return {"tools": [t.describe() for t in self.tools.values()]}
        if method == "tools/call":
            return self._call(params)
        if method == "prompts/list":
            return {"prompts": [p.describe() for p in self.prompts.values()]}
        if method == "prompts/get":
            prompt = self.prompts.get(str(params.get("name") or ""))
            if prompt is None:
                raise _RpcError(INVALID_PARAMS, f"unknown prompt {params.get('name')!r}")
            text = prompt.render(**(params.get("arguments") or {}))
            return {"description": prompt.description,
                    "messages": [{"role": "user", "content": {"type": "text", "text": text}}]}
        if method in ("resources/list", "resources/templates/list"):
            return {"resources": []} if method == "resources/list" else {"resourceTemplates": []}
        if method == "logging/setLevel":
            return {}
        raise _RpcError(METHOD_NOT_FOUND, f"method {method!r} is not supported")

    def _call(self, params: Dict[str, Any]) -> Dict[str, Any]:
        tool = self.tools.get(str(params.get("name") or ""))
        if tool is None:
            raise _RpcError(INVALID_PARAMS, f"unknown tool {params.get('name')!r}; "
                                            f"tools: {', '.join(self.tools)}")
        args = params.get("arguments") or {}
        if not isinstance(args, dict):
            raise _RpcError(INVALID_PARAMS, "arguments must be an object")
        unknown = sorted(set(args) - set((tool.input_schema.get("properties") or {})))
        try:
            if unknown:
                raise ToolError(f"unknown argument(s) {', '.join(unknown)}; this tool takes "
                                f"{', '.join(tool.input_schema.get('properties') or {}) or 'none'}")
            missing = [k for k in tool.input_schema.get("required") or [] if args.get(k) in (None, "")]
            if missing:
                raise ToolError(f"missing required argument(s): {', '.join(missing)}")
            value = tool.handler(**args)
            is_error = False
        except ToolError as exc:
            value, is_error = {"error": str(exc)}, True
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            traceback.print_exc(file=sys.stderr)
            value, is_error = {"error": f"{type(exc).__name__}: {exc}"}, True
        text = value if isinstance(value, str) else dumps(value)
        return {"content": [{"type": "text", "text": text}], "isError": is_error}


class _RpcError(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code


def _error(mid: Any, code: int, message: str) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": mid, "error": {"code": code, "message": message}}


def protect_stdout() -> IO[str]:
    """Point file descriptor 1 (and ``sys.stdout``) at stderr and return a text stream on the
    original stdout, which only protocol messages may use."""
    sys.stdout.flush()
    keep = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return os.fdopen(keep, "w", encoding="utf-8", newline="\n", buffering=1)


def serve(server: Server, stdin: Optional[IO[str]] = None, stdout: Optional[IO[str]] = None) -> int:
    """Read requests line by line until stdin closes; answer each on its own line."""
    out = stdout if stdout is not None else protect_stdout()
    src = stdin if stdin is not None else sys.stdin
    for line in src:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except ValueError as exc:
            response: Any = _error(None, PARSE_ERROR, f"invalid JSON: {exc}")
        else:
            response = server.handle(message)
        if response is not None:
            out.write(json.dumps(response, separators=(",", ":"), ensure_ascii=False, default=str) + "\n")
            out.flush()
    return 0
