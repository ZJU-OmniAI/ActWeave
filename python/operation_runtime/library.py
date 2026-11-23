import inspect
import json
import math
import time
from dataclasses import fields, is_dataclass
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1] / 'pyrua_operations'
CATALOG = json.loads((ROOT / 'catalog.json').read_text())


class Values:
    def __init__(self):
        self.values = {}
        self.origins = {}

    def resolve(self, value):
        if isinstance(value, dict):
            if '$ref' in value:
                if set(value) - {'$ref', 'path'}:
                    raise ValueError('A value reference accepts only $ref and path')
                result = self.values[value['$ref']]
                for key in value.get('path', []):
                    if isinstance(key, str) and key.startswith('_'):
                        raise ValueError('Private fields are not capability inputs')
                    if isinstance(result, dict) and isinstance(key, list):
                        key = tuple(key)
                    result = result[key] if isinstance(result, (dict, list, tuple, np.ndarray)) else getattr(result, key)
                return result
            return {key: self.resolve(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self.resolve(item) for item in value]
        return value

    def describe(self, value):
        if isinstance(value, np.generic):
            return self.describe(value.item())
        if value is None or type(value) in (str, bool, int):
            return value
        if type(value) is float:
            return value if math.isfinite(value) else {'nonfinite': str(value)}
        if isinstance(value, np.ndarray):
            return self.describe(value.tolist()) if value.size <= 256 else {'array_shape': list(value.shape), 'dtype': str(value.dtype)}
        if isinstance(value, dict):
            return {str(key): self.describe(item) for key, item in value.items()}
        if isinstance(value, (list, tuple, set)):
            return [self.describe(item) for item in value]
        if is_dataclass(value):
            return {field.name: self.describe(getattr(value, field.name)) for field in fields(value)}
        return {key: self.describe(item) for key, item in vars(value).items() if not key.startswith('_')}

    def retain(self, value, step, source_step=None):
        key = 'value_' + str(len(self.values) + 1)
        self.values[key] = value
        self.origins[key] = source_step
        return {'ref': {'$ref': key}, 'value': self.describe(value),
                'returned_at_native_step': step, 'source_native_step': source_step}


class Libraries:
    def __init__(self, robot, environment):
        self.robot, self.environment = robot, environment
        self.values = Values()
        self.contexts = {}
        self.output_lines = []

    def print(self, *values, sep=' ', end='\n', file=None, flush=False):
        if file is not None:
            raise ValueError('Capability output cannot write arbitrary files')
        self.output_lines.append(sep.join(str(value) for value in values) + end)
        if flush:
            self.flush_output()

    def flush_output(self):
        if self.output_lines:
            text = ''.join(self.output_lines)
            self.output_lines.clear()
            self.environment.evidence.emit('capability_output', {'text': text})

    def open(self, group, inputs):
        spec = CATALOG[group]
        if set(inputs) - set(spec['inputs']):
            raise ValueError('Unknown library input')
        missing = [name for name, default in spec['inputs'].items() if default is None and name not in inputs]
        if missing:
            raise ValueError('Required library inputs: ' + ', '.join(missing))
        namespace = self.load(group, self.values.resolve({**spec['inputs'], **inputs}))
        key = group + '_' + str(len(self.contexts) + 1)
        self.contexts[key] = (group, namespace)
        functions = {}
        for kind in ('query', 'action'):
            for name in spec[kind]:
                fn = namespace[name]
                functions[name] = {'kind': kind, 'signature': str(inspect.signature(fn)),
                                   'description': inspect.getdoc(fn)}
        return {'library': key, 'group': group, 'functions': functions,
                'initialization': spec.get('initialization', []),
                'values': [name for name, value in namespace.items()
                           if not name.startswith('_') and not callable(value) and name not in ('robo', 'np', 'math', 'time', 'cv2', 're')]}

    def load(self, group, inputs):
        namespace = {'__name__': 'pyrua_operations.' + group, 'robo': self.robot, 'print': self.print,
                     'np': np, 'math': math, 'time': time,
                     **inputs}
        if group == 'conveyor':
            namespace['_cup'] = self.load('basket', {})
        source = ROOT / (group + '.py')
        try:
            exec(compile(source.read_text(), str(source), 'exec'), namespace)
        finally:
            self.flush_output()
        return namespace

    def function(self, context, function, kind):
        group, namespace = self.contexts[context]
        if function not in CATALOG[group][kind]:
            raise ValueError('Function is not a public ' + kind + ' in ' + group)
        return namespace[function]

    def call(self, context, function, arguments, kind):
        fn = self.function(context, function, kind)
        arguments = self.values.resolve(arguments)
        inspect.signature(fn).bind(**arguments)
        try:
            value = fn(**arguments)
        finally:
            self.flush_output()
        return self.values.retain(value, self.environment.step_count)
