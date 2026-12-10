"""Print every `calib_param.yml` key as a Markdown table, from the shipped JSON Schema.

The tables in docs/rig/reference/config-keys.md are this script's output, so changes can be checked against the schema
`ds_msp.rig.config_schema.PROPERTIES`.
"""
from ds_msp.rig.config_schema import GROUPS, PROPERTIES


def _type(prop: dict) -> str:
    if prop.get("enum"):
        return "\\|".join(str(v) for v in prop["enum"])
    t = prop["type"]
    t = "/".join(t) if isinstance(t, list) else t
    if t == "array":
        return "list of " + prop["items"].get("type", "any")
    return t


def _default(key: str, prop: dict) -> str:
    d = prop["default"]
    if key == "number_camera":
        return "required"
    if d is None:
        return "unset"
    if isinstance(d, bool):
        return "true" if d else "false"
    return "`" + (str(d) if d != "" else '""') + "`"


def main() -> None:
    for group in GROUPS:
        print(f"### {group['title']}\n")
        print("| Key | Default | Meaning and accepted values |")
        print("|---|---|---|")
        for key, prop in PROPERTIES.items():
            if prop["x-group"] != group["id"]:
                continue
            text = prop["description"].replace("|", "\\|")
            print(f"| `{key}` | {_default(key, prop)} | {text} **Values:** {_type(prop)}. **Studio:** {prop['x-level']}. |")
        print()


if __name__ == "__main__":
    main()
