"""Write the types of the review screen from the models of the contract API.

`python scripts/export_contract_types.py` writes `web/src/types.ts`. A unit test fails when the file
and the models differ, so the screen cannot fall behind the server.
"""

import json
from pathlib import Path

from pydantic.json_schema import models_json_schema

from meridian.contracts.app import ContractList, DecisionRequest, PartiesRequest
from meridian.contracts.review import Review

# ============= Constants =============

OUTPUT_PATH = Path(__file__).resolve().parents[1] / "web" / "src" / "types.ts"
HEADER = "// Written by scripts/export_contract_types.py from the models of the API. Do not edit.\n"
SIMPLE_DICT = {
    "string": "string",
    "integer": "number",
    "number": "number",
    "boolean": "boolean",
    "null": "null",
}


# ============= Types =============


def type_of(schema: dict) -> str:
    """Return the TypeScript type of a JSON schema."""
    if "$ref" in schema:
        return schema["$ref"].rsplit("/", 1)[-1]
    if "enum" in schema:
        return " | ".join(json.dumps(value) for value in schema["enum"])
    if "anyOf" in schema:
        return " | ".join(type_of(item) for item in schema["anyOf"])
    if schema["type"] == "array":
        item = type_of(schema["items"])
        return f"({item})[]" if "|" in item else f"{item}[]"
    return SIMPLE_DICT[schema["type"]]


def render_types() -> str:
    """Return the TypeScript file."""
    _, definition = models_json_schema(
        [
            (ContractList, "serialization"),
            (Review, "serialization"),
            (DecisionRequest, "validation"),
            (PartiesRequest, "validation"),
        ]
    )
    part_list = [HEADER]
    for name, schema in sorted(definition["$defs"].items()):
        if "enum" in schema:
            part_list.append(f"export type {name} = {type_of(schema)};\n")
            continue
        required_set = set(schema.get("required", []))
        line_list = [
            f"  {field}{'' if field in required_set else '?'}: {type_of(value)};"
            for field, value in schema["properties"].items()
        ]
        part_list.append("\n".join([f"export interface {name} {{", *line_list, "}\n"]))
    return "\n".join(part_list)


if __name__ == "__main__":
    OUTPUT_PATH.write_text(render_types(), encoding="utf-8")
    print(OUTPUT_PATH)
