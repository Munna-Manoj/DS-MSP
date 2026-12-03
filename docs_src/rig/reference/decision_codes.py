"""List every reason code `ds_msp.rig.decision.decide` can emit, with its level, and the exit codes.

Parses the module source, so a new or renamed code shows up here before the reference table in
docs/rig/reference/decision.md is updated; the test mirror compares the two.
"""
import ast
import inspect

from ds_msp.rig import decision


def _text(node: ast.AST) -> str:
    return "".join(part.value if isinstance(part, ast.Constant) else "{...}"
                   for part in (node.values if isinstance(node, ast.JoinedStr) else [node]))


def reason_codes() -> dict:
    """``{code: level}`` from every ``_reason(code, level, ...)`` call; a computed level is shown
    as its source expression."""
    found = {}
    for node in ast.walk(ast.parse(inspect.getsource(decision))):
        if (isinstance(node, ast.Call) and getattr(node.func, "id", "") == "_reason"
                and len(node.args) >= 2):
            if not isinstance(node.args[0], (ast.Constant, ast.JoinedStr)):
                continue                      # group_reasons re-emits existing codes
            code = _text(node.args[0])
            level = (node.args[1].value if isinstance(node.args[1], ast.Constant)
                     else ast.unparse(node.args[1]))
            found[code] = level
    return found


def main() -> None:
    for code, level in sorted(reason_codes().items()):
        print(f"{code:28s} {level}")
    print()
    for name, exit_code in decision.EXIT_CODE.items():
        print(f"exit {exit_code}  {name}")


if __name__ == "__main__":
    main()
