"""Compatible case-scope hashing for the benchmark metadata endpoint."""

import hashlib
import json


def digest(payload: object) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()
