# Copyright 2026 ActWeave Contributors.
# Portions adapted from PyRUA-Lean / PyRUA-RSI (Apache-2.0); see THIRD_PARTY_NOTICE.
"""Shared low-level motion and gripper execution wrappers."""

from .geometry import fmt_xyz


def moved_within(result, tol=0.03):
    """Return True when a move_to result produced a valid path within tol metres."""
    return result is not None and result.path is not None and result.dist_to_target_m < tol


def move_pose_checked(robo, arm, xyz, *, pitch=None, yaw=None, roll=None,
                      gripper=0, path="auto", emit=None, tag="", quiet=False):
    """Execute robo.move_to with optional concise logging on failures or key tags."""
    target = [float(v) for v in xyz]
    try:
        res = robo.move_to(target, arm=arm, gripper=gripper, pitch=pitch, yaw=yaw, roll=roll, path=path)
    except ValueError as err:
        if emit is not None:
            emit(f"move {tag} error: {err}")
        return None
    if emit is not None and (not quiet or not res.reached or res.blocked):
        ik = f" ik={res.ik_error[:50]}" if res.ik_error else ""
        emit(
            "move %s %s %s ok=%d d=%.3f z=%.3f blk=%d %s st=%d%s"
            % (tag, arm[0], fmt_xyz(target), int(res.reached), res.dist_to_target_m,
               res.final_xyz[2], int(res.blocked), res.path, res.steps_used, ik)
        )
    return res


def set_gripper_checked(robo, arm, command, *, opening=None, emit=None, tag="", quiet=True):
    """Execute robo.set_gripper with opening clamped to valid bounds."""
    if opening is None:
        res = robo.set_gripper(arm, command)
    else:
        res = robo.set_gripper(arm, command, opening=float(min(1.0, max(0.0, opening))))
    if emit is not None and not quiet:
        emit(
            "grip %s %s cmd=%d op=%.3f hold=%s w=%s"
            % (tag, arm[0], command, res.opening, res.holding,
               None if res.width_m is None else round(res.width_m, 4))
        )
    return res
