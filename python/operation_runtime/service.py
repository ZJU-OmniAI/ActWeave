import inspect
import json
import sys
import traceback

from .evidence import serial
from .native import Environment, ExecutionLimit, make_robot, metadata
from .library import Libraries, CATALOG


class HostError(RuntimeError):
    def __init__(self, detail):
        self.detail = detail
        super().__init__(detail['message'])


def exchange(kind, payload):
    print(json.dumps({'type': kind, 'payload': serial(payload)}, allow_nan=False), flush=True)
    line = sys.stdin.readline()
    if not line:
        raise EOFError('Operation host closed')
    reply = json.loads(line)
    if reply['type'] != 'reply':
        raise RuntimeError('Expected operation host reply')
    if not reply['ok']:
        raise HostError(reply['error'])
    return reply['value']


class Service:
    def __init__(self, environment):
        self.environment = environment
        self.robot = make_robot(environment)
        self.libraries = Libraries(self.robot, environment)
        self.operations = {}

    def metadata(self):
        return metadata()

    def validate(self, contract):
        fn = self.libraries.function(contract['library'], contract['function'], 'action')
        inspect.signature(fn).bind(**self.libraries.values.resolve(contract['arguments']))
        constraints = contract['constraints']
        if set(constraints) - {'arms'} or not isinstance(constraints.get('arms', ['left', 'right']), list):
            raise ValueError('Executable constraints accept arms=[left,right]; other intentions belong in preserve')
        arms = constraints.get('arms', ['left', 'right'])
        if not arms or set(arms) - {'left', 'right'}:
            raise ValueError('arms must select left and/or right')
        if type(contract['max_actions']) is not int or contract['max_actions'] < 1:
            raise ValueError('Positive native action allowance required')
        return {'valid': True}

    def perform(self, reference, contract):
        self.validate(contract)
        key = reference['id'], reference['revision']
        if key in self.operations:
            raise ValueError('Operation already attempted; inspect actual effects before creating a revision')
        env = self.environment
        start = env.step_count
        self.operations[key] = {'start_step': start, 'status': 'running'}
        env.action_end = min(env.action_end, start + contract['max_actions'])
        env.allowed_arms = contract['constraints'].get('arms', ['left', 'right'])
        env.evidence.emit('operation_start', {'operation': reference, 'contract': contract,
                           'resolved_arguments': self.libraries.values.describe(self.libraries.values.resolve(contract['arguments']))})
        try:
            value = self.libraries.call(contract['library'], contract['function'], contract['arguments'], 'action')
            if env.failure is not None or env.interruption is not None:
                raise env.failure or env.interruption
        except BaseException as error:
            self.operations[key].update(status='raised', end_step=env.step_count, error=str(error))
            env.evidence.emit('operation_error', {'operation': reference, **self.operations[key]})
            raise
        self.operations[key].update(status='completed', end_step=env.step_count)
        result = {'operation': reference, 'execution': self.operations[key], 'result': value,
                  'effect': {'status': 'unknown', 'native_step': env.step_count,
                             'basis': 'Original capability return and nested receipts; physical goal remains an evidence interpretation'},
                  'continuation': {'available': False}}
        env.evidence.emit('operation_result', result)
        return result

    def dispatch(self, method, args):
        if method == 'skills':
            return {
                name: {
                    'summary': spec['summary'],
                    **({'default_mode': spec['default_mode']} if spec.get('default_mode') else {}),
                    'modes': {
                        mode: {
                            'summary': mspec['summary'],
                            'query': mspec['query'],
                            'action': mspec['action'],
                            'inputs': mspec['inputs'],
                            'initialization': mspec.get('initialization', []),
                        }
                        for mode, mspec in spec['modes'].items()
                    },
                }
                for name, spec in CATALOG.items()
            }
        if method == 'open_library':
            return self.libraries.open(args['group'], args.get('inputs', {}), args.get('mode'))
        if method == 'inspect':
            return self.libraries.call(args['library'], args['function'], args.get('arguments', {}), 'query')
        if method == 'read_value':
            reference = args['reference']
            return {'ref': reference, 'value': self.libraries.values.describe(self.libraries.values.resolve(reference)),
                    'source_native_step': self.libraries.values.origins[reference['$ref']],
                    'read_native_step': self.environment.step_count}
        if method == 'library_value':
            value = self.libraries.value(args['library'], args['name'])
            return self.libraries.values.retain(value, self.environment.step_count)
        if method == 'validate_contract':
            return self.validate(args['contract'])
        if method == 'perform':
            return self.perform(args['operation'], args['contract'])
        if method == 'joint_action':
            command = {arm + '_arm_joint_state': args[arm] for arm in ('left', 'right')}
            command.update({arm + '_ee_joint_state': [args[arm + '_opening']] for arm in ('left', 'right')})
            self.environment.step(command)
            self.robot._backend.toolkit.synchronize()
            return {'native_step': self.environment.step_count}
        if method == 'native_query' or method == 'native_execute':
            allowed = ('locate', 'segment', 'back_project', 'state', 'camera_meta', 'image') if method == 'native_query' else ('move_to', 'set_gripper', 'home')
            if args['function'] not in allowed:
                raise ValueError('Unsupported native capability')
            arguments = self.libraries.values.resolve(args.get('arguments', {}))
            value = getattr(self.robot, args['function'])(**arguments)
            source_step = self.environment.step_count
            if args['function'] in ('state', 'image', 'camera_meta'):
                steps = self.robot._backend.toolkit.state
                source_step = steps.records[steps.index(arguments.get('step', -1))]['native_step']
            return self.libraries.values.retain(value, self.environment.step_count, source_step)
        raise ValueError('Unknown capability: ' + method)


def main(service_type=Service):
    initial = json.loads(sys.stdin.readline())
    environment = Environment(initial['observation'], exchange)
    service = service_type(environment)
    print(json.dumps({'type': 'ready', 'metadata': serial(service.metadata())}), flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        if request['type'] == 'close':
            break
        try:
            environment.begin(request['observation'], request['seconds'], request['max_actions'], request['association'])
            value = service.dispatch(request['method'], request['arguments'])
            if environment.failure is not None or environment.interruption is not None:
                raise environment.failure or environment.interruption
            result = {'value': serial(value)}
        except HostError as error:
            result = {'error': error.detail}
        except BaseException as error:
            result = {'error': {'type': type(error).__name__, 'code': str(error) if isinstance(error, ExecutionLimit) else 'operation_error',
                                'message': str(error), 'traceback': traceback.format_exc()}}
        print(json.dumps({'type': 'result', **result}, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
