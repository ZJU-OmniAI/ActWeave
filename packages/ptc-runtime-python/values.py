from dataclasses import fields, is_dataclass
import math

import numpy as np


def wire(value):
    if is_dataclass(value):
        return {field.name: wire(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, np.ndarray):
        return wire(value.tolist())
    if isinstance(value, np.generic):
        return wire(value.item())
    if isinstance(value, dict):
        if any(type(key) is not str for key in value):
            raise TypeError('Object keys must be strings')
        return {key: wire(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [wire(item) for item in value]
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float and math.isfinite(value):
        return 0.0 if value == 0 else value
    raise TypeError('Unsupported tool value: ' + type(value).__name__)
