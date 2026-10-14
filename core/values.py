"""Canonical identities for finite JSON consensus values."""
from copy import deepcopy
import json
import math


def value_key(value):
    """Validate a value without confusing booleans, numbers, or sentinels."""
    def check(item, depth):
        if depth > 64:
            raise ValueError("consensus value exceeds maximum nesting depth")
        if item is None or type(item) in (str, bool, int):
            return
        if type(item) is float and math.isfinite(item):
            return
        if type(item) is list:
            for child in item:
                check(child, depth + 1)
            return
        if type(item) is dict and all(type(key) is str for key in item):
            for child in item.values():
                check(child, depth + 1)
            return
        raise ValueError("consensus values must be finite JSON values with string object keys")

    check(value, 0)
    key = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)
    if len(key.encode("utf-8")) > 1_048_576:
        raise ValueError("consensus value exceeds 1 MiB")
    return key


def clone_value(value):
    return deepcopy(value)
