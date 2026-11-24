import importlib
import inspect
import json
import math
from dataclasses import fields, is_dataclass
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1] / 'manipulation_skills'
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

    def _resolve_mode(self, group, mode, inputs):
        if group not in CATALOG:
            valid = ', '.join(sorted(CATALOG))
            raise ValueError(f'Unknown skill library {group!r}; choose one of: {valid}')
        spec = CATALOG[group]
        clean_inputs = dict(inputs or {})
        if mode is None and 'mode' in clean_inputs:
            mode = clean_inputs.pop('mode')
        elif 'mode' in clean_inputs:
            if clean_inputs['mode'] != mode:
                raise ValueError('Conflicting mode argument and inputs["mode"]')
            clean_inputs.pop('mode')
        if mode is None:
            mode = spec.get('default_mode')
        if mode is None or mode not in spec['modes']:
            valid = ', '.join(sorted(spec['modes']))
            raise ValueError(f'Select a valid mode for {group!r}: {valid}')
        return mode, spec['modes'][mode], clean_inputs

    def open(self, group, inputs=None, mode=None):
        selected, mode_spec, clean_inputs = self._resolve_mode(group, mode, inputs)
        if set(clean_inputs) - set(mode_spec['inputs']):
            unknown = ', '.join(sorted(set(clean_inputs) - set(mode_spec['inputs'])))
            raise ValueError('Unknown library input(s): ' + unknown)
        missing = [name for name, default in mode_spec['inputs'].items() if default is None and name not in clean_inputs]
        if missing:
            raise ValueError('Required library inputs: ' + ', '.join(missing))
        resolved_inputs = self.values.resolve({**mode_spec['inputs'], **clean_inputs})
        session = self.load(group, selected, resolved_inputs)
        key = f'{group}_{selected}_{len(self.contexts) + 1}'
        self.contexts[key] = (group, selected, session)
        functions = {}
        for kind, bucket in (('query', 'queries'), ('action', 'actions')):
            for name in mode_spec[kind]:
                fn = session[bucket][name]
                functions[name] = {
                    'kind': kind,
                    'signature': str(inspect.signature(fn)),
                    'description': inspect.getdoc(fn),
                }
        return {
            'library': key,
            'group': group,
            'mode': selected,
            'summary': mode_spec['summary'],
            'functions': functions,
            'initialization': mode_spec.get('initialization', []),
            'values': sorted(session['values'].keys()),
        }

    def load(self, group, mode, inputs):
        module = importlib.import_module('manipulation_skills.' + group)
        try:
            return module.open_mode(mode, self.robot, self.print, inputs)
        finally:
            self.flush_output()

    def function(self, context, function, kind):
        group, mode, session = self.contexts[context]
        mode_spec = CATALOG[group]['modes'][mode]
        if function not in mode_spec[kind]:
            raise ValueError(f'Function {function!r} is not a public {kind} in {group}.{mode}')
        bucket = 'queries' if kind == 'query' else 'actions'
        return session[bucket][function]

    def value(self, context, name):
        group, mode, session = self.contexts[context]
        if name not in session['values']:
            valid = ', '.join(sorted(session['values']))
            raise ValueError(f'Unknown library value {name!r} in {group}.{mode}; available: {valid}')
        getter = session['values'][name]
        return getter() if callable(getter) else getter

    _MATRIX_ARGS = frozenset({'K', 'E', 'T', 'Kh', 'Eh', 'KH', 'EH'})
    _IMAGE_ARGS = frozenset({'im', 'img', 'im_ref', 'image', 'frame'})

    @classmethod
    def _coerce_arguments(cls, arguments):
        coerced = {}
        for key, value in arguments.items():
            if isinstance(value, list):
                if key in cls._MATRIX_ARGS:
                    value = np.asarray(value, dtype=float)
                elif (key in cls._IMAGE_ARGS and value and isinstance(value[0], list)
                      and value[0] and isinstance(value[0][0], list)):
                    value = np.asarray(value, dtype=np.uint8)
            coerced[key] = value
        return coerced

    def call(self, context, function, arguments, kind):
        fn = self.function(context, function, kind)
        arguments = self._coerce_arguments(self.values.resolve(arguments))
        inspect.signature(fn).bind(**arguments)
        try:
            value = fn(**arguments)
        finally:
            self.flush_output()
        return self.values.retain(value, self.environment.step_count)
