import base64
import inspect
import io
import math
import sys

import numpy as np
from PIL import Image

from program_flow import ProgramFlowAPI
from geometry_api import GeometryAPI, FrameImage, Frame, Geometry
from values import wire


class RobotAPI(ProgramFlowAPI, GeometryAPI):
    ARMS = ('left', 'right')
    CAMERAS = ('cam_head', 'cam_left_wrist', 'cam_right_wrist')

    def __init__(self, tools, task):
        self._tools, self.task = tools, task
        self._shown, self._displayed = [], []

    async def _query(self, method, arguments):
        return await self._tools.robot_query(wire({'method': method, 'arguments': arguments}))

    async def _execute(self, method, arguments):
        return await self._tools.robot_execute(wire({'method': method, 'arguments': arguments}))

    async def skills(self):
        """List reusable manipulation skill libraries, their geometric modes,
        query/action functions, and optional/required inputs.
        """
        return await self._query('skills', {})

    async def open_library(self, group: str, mode: str | None = None, *, inputs: dict | None = None):
        """Create an episode-local skill library context for the chosen domain and mode.
        mode may be passed positionally, by keyword, or inside inputs={'mode': ...};
        it may be omitted for single-mode libraries. Returns library id, exact function
        signatures/docstrings, and public state keys. Initialization is read-only.
        Keep this context across operations so internal geometric fits and recovery state survive.
        """
        payload = {'group': group, 'inputs': inputs or {}}
        if mode is not None:
            payload['mode'] = mode
        return await self._query('open_library', payload)

    async def inspect(self, library: str, function: str, **arguments):
        """Call a listed read-only library function. Returns {ref,value,returned_at_native_step,source_native_step}.
        value is a readable summary; ref preserves typed Python values and arrays in
        the host. Physical actions are refused on this path. Use perform for active views.
        """
        return await self._query('inspect', {'library': library, 'function': function, 'arguments': arguments})

    def ref(self, result: dict, *path):
        """Select a field/index from a returned host value without copying or changing its
        type. Pass the returned reference as an argument to inspect/operation. Original
        observation dates remain evidence, not a claim that a physical object is unchanged.
        """
        reference = result.get('ref', result)
        return {'$ref': reference['$ref'], 'path': [*reference.get('path', []), *path]}

    async def read_value(self, reference: dict):
        """Read a selected host value and its current readable summary."""
        return await self._query('read_value', {'reference': reference})

    async def library_value(self, library: str, name: str):
        """Read a public library state value listed by open_library (or call workspace_info).
        This reads retained state or nominal defaults, not a new measurement; source_native_step
        is unknown unless the value records its own provenance.
        """
        return await self._query('library_value', {'library': library, 'name': name})

    async def operation(self, id: str, *, library: str, function: str, arguments: dict,
                        objects: dict, basis: str, goal: str, expected: str,
                        anchors: list[dict], max_actions: int, preserve: list[str] | None = None,
                        constraints: dict | None = None, watch: dict | None = None,
                        depends_on: list[dict] | None = None):
        """Create/revise an Effect Thread and one executable skill call.
        objects names the selected instances and roles; anchors identifies their original
        image evidence. arguments uses the library's exact signature and host references.
        constraints accepts arms=[left,right]; preserve records other intentions, not
        automatic physical guarantees. max_actions bounds this attempt. depends_on is
        historical evidence, not an executable graph. Reusing id creates a new revision.
        """
        return await self._tools.operation_record(wire({'id': id, 'library': library,
            'function': function, 'arguments': arguments, 'objects': objects, 'basis': basis,
            'goal': goal, 'expected': expected, 'anchors': anchors, 'max_actions': max_actions,
            'preserve': preserve or [], 'constraints': constraints or {},
            **({} if watch is None else {'watch': watch}),
            **({} if depends_on is None else {'depends_on': depends_on})}))

    async def perform(self, operation: dict):
        """Execute the bound skill operation once under this thread revision. Returns
        execution, result {ref,value,returned_at_native_step,source_native_step}, and effect evidence status.
        Normal return means the function returned, not that the physical goal is proven.
        Inspect native results and images; branch or handoff when a new decision is needed.
        No automatic replay, release or home on failure; earlier physical actions remain.
        """
        return await self._execute('perform', {'operation': operation})

    async def transition_record(self, id: str, description: dict | None = None, *, active: bool | None = None):
        """Record/revise an operation hypothesis or select its association for custom
        low-level programs. Description has objects,basis,goal_delta,expected_delta,
        preserve,anchors; decision is optional. target_anchors, depends_on and watch
        retain Woven source/observation semantics. Execution facts are stored separately.
        """
        return await self._tools.transition_record(wire({'id': id,
            **({} if description is None else {'description': description}),
            **({} if active is None else {'active': active})}))

    async def transition_read(self, id: str | None = None, *, revision: int | None = None,
                              after_receipt: int = 0, after_observation: int = 0):
        """Read canonical contracts, revisions, program segments, skill events, receipts
        and consultation answers. Omit id for the episode catalog. Sources survive
        Python namespace loss; historical effects retain their original steps.
        """
        return await self._tools.transition_read({**({} if id is None else {'id': id}),
            **({} if revision is None else {'revision': revision}),
            'after_receipt': after_receipt, 'after_observation': after_observation})

    async def recovery_note(self, text: str | None = None):
        """Read or replace an episode note. This is your interpretation, not measurement."""
        return await self._tools.recovery_note({} if text is None else {'text': text})

    async def budget(self):
        """Read actual native-action/cell/model allowances and provider usage."""
        return await self._tools.budget({})

    async def state(self, step: int = -1):
        """Read a public state dict: step, left/right joints,tcp_pos,eef_quat,gripper.
        Quaternion order is wxyz; step=-1 means current. Does not step physics.
        """
        return await self._tools.observation({'step': step})

    async def camera(self, camera: str, *, step: int = -1):
        """Read camera-to-world extrinsic and pixel intrinsic matrices at step.
        Camera forward is -z; image pixels use [row,col]. No hidden scene state.
        """
        return await self._tools.camera({'camera': camera, 'step': step})

    async def image(self, camera: str = 'cam_head', *, step: int = -1):
        """Read original RGB uint8 image as a NumPy array without displaying it."""
        value = await self._tools.image({'camera': camera, 'step': step})
        return np.asarray(Image.open(io.BytesIO(base64.b64decode(value['png_base64']))).convert('RGB'))

    async def snapshot(self, *, step: int = -1, cameras: list[str] | None = None):
        """Read original images/calibration/state from one fixed public step, without display."""
        return await self._tools.episode_snapshot({'step': step, 'display': False,
            **({} if cameras is None else {'cameras': cameras})})

    async def show(self, camera: str = 'cam_head', *, step: int = -1):
        """Queue a public image for the segment boundary. -1 resolves after execution;
        use an explicit measured step to select an intermediate frame.
        """
        if camera not in self.CAMERAS:
            raise ValueError('Unknown camera')
        if (camera, step) not in self._shown:
            self._shown.append((camera, step))

    async def native_query(self, function: str, **arguments):
        """Call the original RGB-only API: locate(text_prompt,camera,min_score),
        segment(text_prompt,camera,min_score), back_project(row,col,camera),
        state(step), camera_meta(camera,step), image(camera,step). Returns a typed host
        reference and readable value. Original state/image step indexes are recorded
        primitive-call indexes; source_native_step is its mapped simulator action index; returned_at_native_step is the call return time.
        """
        return await self._query('native_query', {'function': function, 'arguments': arguments})

    async def move_to(self, xyz, *, arm: str = 'right', gripper: int = 0,
                      pitch=None, yaw=None, roll=None, path: str = 'auto', max_actions: int):
        """Cartesian TCP motion primitive. Positions in metres, angles in degrees; gripper commands
        CLOSE=1, OPEN=-1, KEEP=0. The returned result retains reached/IK/residual fields.
        max_actions is the host action allowance.
        """
        return await self._execute('native_execute', {'function': 'move_to',
            'arguments': {'xyz': xyz, 'arm': arm, 'gripper': gripper, 'pitch': pitch,
                          'yaw': yaw, 'roll': roll, 'path': path}, 'max_actions': max_actions})

    async def set_gripper(self, arm: str, gripper: int, *, opening=None, max_actions: int = 25):
        """Full-stroke gripper control primitive. Commands: CLOSE=1, OPEN=-1, KEEP=0.
        Optional opening is normalized 0..1. Holding is upstream feedback,
        not independently confirmed object retention.
        """
        return await self._execute('native_execute', {'function': 'set_gripper',
            'arguments': {'arm': arm, 'gripper': gripper, 'opening': opening}, 'max_actions': max_actions})

    async def home(self, arm: str = 'both', *, max_actions: int = 50):
        """Joint-space return to the episode starting pose; no automatic retry."""
        return await self._execute('native_execute', {'function': 'home',
            'arguments': {'arm': arm}, 'max_actions': max_actions})

    async def joint_action(self, left, right, left_opening: float, right_opening: float):
        """Send one native joint action with six radians per arm and openings in 0..1.
        This is direct transport; it does not run a planner or infer physical success.
        """
        return await self._execute('joint_action', {'left': left, 'right': right,
            'left_opening': left_opening, 'right_opening': right_opening, 'max_actions': 1})

    async def _flush_images(self):
        shown, self._shown = self._shown, []
        displayed, self._displayed = self._displayed, []
        errors = []
        for camera, step in shown:
            try:
                await self._tools.show({'camera': camera, 'step': step})
            except Exception as error:
                errors.append(f'show({camera}, step={step}): {error}')
        for value in displayed:
            try:
                await display(value, self._tools)
            except Exception as error:
                errors.append(f'display: {error}')
        return errors


def _rgb(value):
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(value))).convert('RGB'))


async def display(value, tools):
    if isinstance(value, FrameImage):
        value = value.image
    if isinstance(value, (bytes, bytearray)):
        encoded = bytes(value)
    else:
        picture = value if isinstance(value, Image.Image) else Image.fromarray(np.asarray(value).clip(0, 255).astype(np.uint8))
        buffer = io.BytesIO()
        picture.save(buffer, format='PNG')
        encoded = buffer.getvalue()
    await tools.display_image({'png_base64': base64.b64encode(encoded).decode('ascii')})


def reference():
    lines = ['# Executable Python interface',
             'robo methods return dictionaries; use result["field"]. Arrays may stay in Python. '
             'Async methods require await. Use operation()/perform() for physical skills; '
             'state/geometry/low-level controls are available for custom episode programs. '
             'robo.task is the official instruction. np, math, time, log, display and finish are predefined.']
    for name, method in {**RobotAPI.__dict__, **GeometryAPI.__dict__, **ProgramFlowAPI.__dict__}.items():
        if name.startswith('_') or not inspect.isfunction(method):
            continue
        signature = str(inspect.signature(method)).replace('(self)', '()').replace('self, ', '')
        prefix = 'async ' if inspect.iscoroutinefunction(method) else ''
        lines.append(f'{prefix}robo.{name}{signature}\n{inspect.getdoc(method)}')
    return '\n\n'.join(lines)


if __name__ == '__main__' and sys.argv[1:] == ['--describe']:
    print(reference())
