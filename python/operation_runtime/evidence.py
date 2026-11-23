from contextlib import contextmanager
from dataclasses import fields, is_dataclass
import math

import numpy as np


def serial(value):
    if is_dataclass(value):
        return {field.name: serial(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, np.ndarray):
        return serial(value.tolist())
    if isinstance(value, np.generic):
        return serial(value.item())
    if isinstance(value, dict):
        return {key: serial(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [serial(item) for item in value]
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    raise TypeError('Unsupported evidence value: ' + type(value).__name__)


class Evidence:
    def __init__(self, exchange, step):
        self.exchange, self.step = exchange, step
        self.active = None

    def emit(self, kind, value):
        return self.exchange('event', {'kind': kind, 'step': self.step(),
                                     'association': self.active, 'value': serial(value)})

    @contextmanager
    def execution(self, tool, arguments):
        start = self.step()
        call = self.emit('call', {'tool': tool, 'arguments': arguments})
        result = {}
        try:
            yield result
        except BaseException as error:
            self.emit('error', {'call_id': call, 'start_step': start,
                               'end_step': self.step(), 'type': type(error).__name__,
                               'reason': str(error)})
            raise
        else:
            self.emit('receipt', {'call_id': call, 'start_step': start,
                                 'end_step': self.step(), 'result': result})
