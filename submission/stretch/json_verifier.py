"""S3 contract: exactly one JSON integer field, net_quantity, without duplicate keys."""

import json

from rlvr.verifiers import verify_integer


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError("Nonfinite JSON constant")


def verify_json(text, answer, truncated=False):
    if not isinstance(text, str) or type(truncated) is not bool or truncated:
        return 0.0
    try:
        value = json.loads(text, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except (ValueError, TypeError, RecursionError):
        return 0.0
    if (not isinstance(value, dict) or set(value) != {"net_quantity"}
            or type(value["net_quantity"]) is not int):
        return 0.0
    return verify_integer(str(value["net_quantity"]), answer)
