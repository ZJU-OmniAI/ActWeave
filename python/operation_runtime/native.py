import base64
import io
import threading
import time
from functools import partial

import numpy as np
from PIL import Image

from pyrualean.hosts import robodojo_tools as tools
from pyrualean.hosts import robodojo_kinematics as kin
from pyrualean.hosts import robodojo_sight as sight
from pyrualean.hosts.robodojo_native import NativeToolkit, NativeBackend, Steps, _Primitives, segment
from pyrualean.hosts.sam3_local import Segmented
from pyrualean.robodojo import TCP_OFFSET
from pyrualean.robodojo_xpl_rgb import RobodojoOfficialColourRobot

from .evidence import Evidence


class ExecutionLimit(RuntimeError):
    pass


class Environment:
    def __init__(self, observation, exchange):
        self.observation = observation
        self.exchange = exchange
        self.evidence = Evidence(exchange, lambda: self.step_count)
        self.deadline = None
        self.action_end = 0
        self.allowed_arms = ('left', 'right')
        self.readonly = True
        self.decoded = None
        self.failure = None
        self.interruption = None
        self.last_openings = {arm: tools._opening(observation['state'], arm) for arm in ('left', 'right')}

    @property
    def step_count(self):
        return self.observation['step']

    def begin(self, observation, seconds, max_actions, association):
        self.observation = observation
        self.decoded = None
        self.deadline = time.monotonic() + seconds
        self.action_end = min(observation['step_limit'], self.step_count + max_actions)
        self.evidence.active = association
        self.readonly = max_actions == 0
        self.allowed_arms = ('left', 'right')
        self.interruption = None

    def get_obs(self):
        if self.decoded is None:
            self.decoded = {
                'state': self.observation['state'],
                'instruction': self.observation['instruction'],
                'vision': {name: {'color': np.asarray(Image.open(io.BytesIO(base64.b64decode(data))).convert('RGB'))}
                           for name, data in self.observation['images'].items()},
            }
        return self.decoded

    def get_status(self):
        return {'step': self.step_count, 'step_limit': self.observation['step_limit'],
                'over': self.step_count >= self.observation['step_limit']}

    def step(self, action):
        if self.failure is not None:
            raise self.failure
        if self.interruption is not None:
            raise self.interruption
        if self.readonly:
            self.interruption = RuntimeError('Read-only capability attempted a physical action')
        elif time.monotonic() >= self.deadline:
            self.interruption = ExecutionLimit('operation_deadline')
        elif self.step_count >= self.action_end:
            self.interruption = ExecutionLimit('native_action_limit' if self.step_count >= self.observation['step_limit'] else 'operation_action_limit')
        if self.interruption is not None:
            raise self.interruption
        for arm in ('left', 'right'):
            if arm not in self.allowed_arms:
                state = self.observation['state']
                if not np.allclose(action[arm + '_arm_joint_state'], state[arm + '_arm_joint_state'], atol=1e-8, rtol=0):
                    self.interruption = ValueError('Operation excludes physical motion by ' + arm)
                opening = action[arm + '_ee_joint_state'][0]
                if abs(opening - self.last_openings[arm]) > 1e-8:
                    self.interruption = ValueError('Operation excludes gripper changes by ' + arm)
                if self.interruption is not None:
                    raise self.interruption
        old_step = self.step_count
        try:
            observed = self.exchange('action', {'step': old_step, 'command': action})
        except BaseException as error:
            self.failure = error
            raise
        if observed['step'] != old_step + 1:
            raise RuntimeError('Native action did not return the next observation')
        self.observation = observed
        self.last_openings = {arm: action[arm + '_ee_joint_state'][0] for arm in ('left', 'right')}
        self.decoded = None
        return self.get_obs(), 0.0, False, {'status': self.get_status()}


class SamClient:
    def __init__(self, environment):
        self.environment = environment

    def segment(self, image, *, text_prompt=None, point=None, min_score=.2):
        env = self.environment
        camera = next(name for name, view in env.get_obs()['vision'].items() if image is view['color'])
        answer = env.exchange('segment', {'step': env.step_count, 'camera': camera,
                              'query': {'text': text_prompt, 'point': point, 'min_score': min_score}})
        if not answer['found']:
            return Segmented(False, reason=answer.get('reason', 'SAM3 returned no candidate'))
        region = answer['regions'][0]
        mask = np.asarray(Image.open(io.BytesIO(base64.b64decode(region['mask'])))) > 0
        return Segmented(True, score=region['score'], box=region['bbox'], mask=mask)


class HostSteps(Steps):
    def __init__(self, environment):
        self.environment = environment
        self.records = []

    def record(self, obs, status):
        self.records.append({'state': obs['state'], 'instruction': obs['instruction'],
                             'truncated': bool(status['over']), 'cameras': {},
                             'native_step': status['step']})
        return len(self.records) - 1

    def load_bytes(self, name, step=-1):
        camera = name.removesuffix('.png')
        native_step = self.records[self.index(step)]['native_step']
        env = self.environment
        observation = env.observation if native_step == env.step_count else env.exchange('snapshot', {'step': native_step})
        return base64.b64decode(observation['images'][camera])


class Toolkit(NativeToolkit):
    def __init__(self, environment):
        self._primitives = _Primitives(environment, SamClient(environment), colour_only=True)
        self.state = HostSteps(environment)
        self._verdict = None
        self._lock = threading.Lock()
        obs = environment.get_obs()
        self._primitives._last_obs = obs
        start = {arm: tools._joints(obs['state'], arm) for arm in tools.ARMS}
        self._tools = {
            'move_pose': partial(tools.move_pose, self._primitives, start),
            'grip': partial(tools.grip, self._primitives),
            'home': partial(tools.home, self._primitives, start),
            'locate': partial(tools.locate, self._primitives),
            'back_project': partial(tools.back_project, self._primitives),
            'segment': partial(segment, self._primitives),
        }
        self.state.record(obs, environment.get_status())
        self.robot = None

    def synchronize(self):
        env = self._primitives.env
        self._primitives._grip_commands = dict(env.last_openings)
        if self.state.records[-1]['native_step'] != env.step_count:
            self.state.record(env.get_obs(), env.get_status())
        if self.robot is not None:
            self.robot._absorb(self._envelope(-1, None, {}))

    def execute_tool(self, name, input_dict):
        env = self._primitives.env
        with env.evidence.execution(name, input_dict) as receipt:
            try:
                result = super().execute_tool(name, input_dict)
            finally:
                self.synchronize()
            if 'log' in result:
                receipt.update(result['log']['result'])
                receipt['upstream_envelope'] = result
            else:
                receipt.update(result)
        return result


def make_robot(environment):
    toolkit = Toolkit(environment)
    robot = RobodojoOfficialColourRobot(NativeBackend(toolkit), primitives='no-vla')
    toolkit.robot = robot
    return robot


def metadata():
    height, width = sight.IMAGE_SHAPE
    return {'offset': TCP_OFFSET, 'planning_joint_ranges_rad': kin.JOINT_LIMITS,
            'head_pose': sight.head_view().pose,
            'wrist_mounts': {arm: sight.WRIST_MOUNT for arm in ('left', 'right')},
            'sensors': {name: {'resolution': [width, height], 'focal_length': focal, 'horizontal_aperture': width}
                        for name, focal in [('head_sensor', sight.HEAD_FOCAL_PX), ('wrist_sensor', sight.WRIST_FOCAL_PX)]}}
