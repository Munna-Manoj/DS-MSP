"""Print the rig gates, their allowed values, defaults and `profile: production` overrides.

The table in docs/rig/reference/gates-profiles.md is this script's output; it reads the shipped
JSON Schema (`ds_msp.rig.config_schema`), which `profile: production` is defined in.
"""
from ds_msp.rig.config_schema import PROPERTIES, config_schema

GATES = ("audit_gate", "uncertainty_gate", "convergence_gate", "coverage_gate", "lens_gate",
         "crossval_gate", "accuracy_gate")


def main() -> None:
    production = config_schema()["x-profiles"]["production"]
    print("| Key | Values | Default | `profile: production` |")
    print("|---|---|---|---|")
    for key in GATES:
        prop = PROPERTIES[key]
        values = " / ".join(prop["enum"])
        print(f"| `{key}` | {values} | `{prop['default']}` | `{production.get(key, 'unchanged')}` |")
    others = {k: v for k, v in production.items() if k not in GATES}
    for key, value in others.items():
        print(f"| `{key}` | true / false | `{str(PROPERTIES[key]['default']).lower()}` "
              f"| `{str(value).lower()}` |")


if __name__ == "__main__":
    main()
