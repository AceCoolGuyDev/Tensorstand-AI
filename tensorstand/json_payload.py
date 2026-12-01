import json
from collections.abc import Iterable
from typing import Never

MAX_JSON_DEPTH = 64


def unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields: dict[str, object] = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError("Duplicate JSON field.")
        fields[key] = value
    return fields


def reject_non_finite(_constant: str) -> Never:
    raise ValueError("Invalid JSON constant.")


def decode_json(raw: bytes | bytearray) -> object:
    value: object = json.loads(
        raw.decode("utf-8"), object_pairs_hook=unique_fields, parse_constant=reject_non_finite
    )
    # JSON nesting behavior differs across supported Python versions.
    pending = [(value, 1)]
    while pending:
        item, depth = pending.pop()
        children: Iterable[object]
        if isinstance(item, dict):
            children = item.values()
        elif isinstance(item, list):
            children = item
        else:
            continue
        if depth > MAX_JSON_DEPTH:
            raise ValueError("JSON nesting exceeds the limit.")
        pending.extend((child, depth + 1) for child in children if isinstance(child, (dict, list)))
    return value


def media_type(value: str) -> str:
    return value.partition(";")[0].strip().lower()
