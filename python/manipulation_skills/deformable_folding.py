# Copyright 2026 ActWeave Contributors.
# Portions adapted from PyRUA-Lean / PyRUA-RSI (Apache-2.0); see THIRD_PARTY_NOTICE
# and licenses/PyRUA-Lean.LICENSE.
"""Planar deformable fabric contour measurement, lateral flap folding, longitudinal folding, and partial-fold correction."""

import math
import time

import cv2
import numpy as np


def _build_planar_fabric(robo, emit, inputs):
    print = emit
    VARIANT = 'B'


    FINE = True


    SUB = 0.045


    meta = robo.camera_meta('cam_head')


    K = np.array(meta['intrinsic_matrix'], float)


    E = np.array(meta['extrinsic_matrix'], float)


    ZC = 0.772          # height used to back-project head pixels of the cloth (table 0.765 + ~7 mm)


    ZG = 0.781          # grasp-point height for a pinch on the table (lowest allowed ~0.780)


    CELL = 0.004


    NSTEP = [0]


    BOX0 = [None]       # first SAM3 box of the garment (fallback region for GrabCut)


    def pix_to_table(rows, cols, z=ZC):
        rows = np.asarray(rows, float)
        cols = np.asarray(cols, float)
        d = np.stack([(cols - K[0, 2]) / K[0, 0], -(rows - K[1, 2]) / K[1, 1], -np.ones_like(rows)], -1) @ E[:3, :3].T
        t = (z - E[2, 3]) / d[..., 2]
        return E[:3, 3] + d * t[..., None]


    def wrap(a):
        return (a + 180.0) % 360.0 - 180.0


    def box_ok(box):
        """A later mask must lie inside the garment's first footprint (clutter on the random tables)."""
        if BOX0[0] is None:
            return True
        x0, y0, x1, y1 = box
        a0, b0, a1, b1 = BOX0[0]
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        return a0 - 25 <= cx <= a1 + 25 and b0 - 25 <= cy <= b1 + 25 and x0 > a0 - 40 and x1 < a1 + 40 and y0 > b0 - 40 and y1 < b1 + 40


    def garment_mask():
        best = None
        for p in ('clothes', 'garment', 'shirt', 'folded clothes', 'cloth'):
            try:
                s = robo.segment(p)
            except Exception as e:
                print('segment error', p, e)
                continue
            if s.found and s.box is not None and s.area_px > 2500 and box_ok(s.box):
                if best is None or (s.score or 0) > (best.score or 0):
                    best = s
                if (s.score or 0) > 0.85:
                    break
        if best is None and BOX0[0] is None:
            return None, None
        img = robo.image('cam_head')
        if best is not None:
            x0, y0, x1, y1 = [int(round(v)) for v in best.box]
            cen = best.centroid
        else:
            x0, y0, x1, y1 = [int(round(v)) for v in BOX0[0]]
            cen = None
            print('mask: no SAM3 box inside the first footprint, GrabCut in the first box')
        pad = 30
        R0, R1 = max(0, y0 - pad), min(480, y1 + pad + 1)
        Cc0, Cc1 = max(0, x0 - pad), min(640, x1 + pad + 1)
        roi = np.ascontiguousarray(img[R0:R1, Cc0:Cc1, ::-1])
        m = np.zeros(roi.shape[:2], np.uint8)
        rx, ry = max(1, x0 - Cc0), max(1, y0 - R0)
        rw = min(roi.shape[1] - rx - 1, x1 - x0 + 1)
        rh = min(roi.shape[0] - ry - 1, y1 - y0 + 1)
        bgm = np.zeros((1, 65), np.float64)
        fgm = np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(roi, m, (rx, ry, rw, rh), bgm, fgm, 5, cv2.GC_INIT_WITH_RECT)
            f = ((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD)).astype(np.uint8)
        except Exception as e:
            print('grabcut error', e)
            f = np.zeros(roi.shape[:2], np.uint8)
            f[ry:ry + rh, rx:rx + rw] = 1
        n, lab, st, _ = cv2.connectedComponentsWithStats(f, 8)
        if n > 1:
            if cen:
                cr, cc = cen
                k = lab[min(max(cr - R0, 0), lab.shape[0] - 1), min(max(cc - Cc0, 0), lab.shape[1] - 1)]
            else:
                k = 0
            if k == 0:
                k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
            f = (lab == k).astype(np.uint8)
        full = np.zeros((480, 640), bool)
        full[R0:R1, Cc0:Cc1] = f > 0
        print('mask: score %.2f grabcut area %d box %s' % ((best.score or 0) if best else 0, int(full.sum()), [x0, y0, x1, y1]))
        if BOX0[0] is None and best is not None:
            BOX0[0] = [x0, y0, x1, y1]
        return full, best


    def measure(frame=None):
        mask, seg = garment_mask()
        if mask is None or mask.sum() < 1500:
            print('garment not found')
            return None
        rr, cc = np.nonzero(mask)
        P = pix_to_table(rr, cc)[:, :2]
        cells = np.unique(np.round(P / CELL).astype(int), axis=0) * CELL
        if frame is None:
            c = cells.mean(0)
            w, V = np.linalg.eigh(np.cov((cells - c).T))
            e = V[:, int(np.argmax(w))]
            if e[0] < 0:
                e = -e
            th = math.atan2(e[1], e[0])
            if abs(math.degrees(th)) > 40:
                th = 0.0
        else:
            c, th = frame['c'], frame['th']
            if np.linalg.norm(cells.mean(0) - c) > 0.15:
                print('mask far from the garment, ignored')
                return None
        ex = np.array([math.cos(th), math.sin(th)])
        ey = np.array([-math.sin(th), math.cos(th)])
        U = (cells - c) @ ex
        W = (cells - c) @ ey
        g = dict(c=c, th=th, ex=ex, ey=ey, U=U, V=W,
                 umin=float(U.min()), umax=float(U.max()), vmin=float(W.min()), vmax=float(W.max()))
        print('garment: centre (%.3f, %.3f) yaw %.1f  u [%.3f, %.3f]  v [%.3f, %.3f]  cells %d' % (
            c[0], c[1], math.degrees(th), g['umin'], g['umax'], g['vmin'], g['vmax'], len(cells)))
        return g


    def world(g, u, v):
        p = g['c'] + u * g['ex'] + v * g['ey']
        return float(p[0]), float(p[1])


    def mv(arm, xyz, pitch=None, yaw=None, roll=None, gripper=0, path='line', alts=True, tag=''):
        tries = [pitch]
        if alts and pitch == 90:
            tries = [90, 75, 60]
        elif alts and pitch is not None and pitch < 90:
            tries = [pitch, max(30, pitch - 15), 45]
        last = None
        for p in tries:
            try:
                r = robo.move_to(list(xyz), arm=arm, gripper=gripper, pitch=p, yaw=yaw, roll=roll, path=path)
                NSTEP[0] += r.steps_used
            except ValueError as e:
                print('  move ValueError', tag, e)
                return None
            last = r
            if r.ik_error is None:
                break
            if path == 'line':
                try:
                    r = robo.move_to(list(xyz), arm=arm, gripper=gripper, pitch=p, yaw=yaw, roll=roll, path='auto')
                    NSTEP[0] += r.steps_used
                    last = r
                    if r.ik_error is None:
                        break
                except ValueError:
                    pass
        r = last
        if r.reached and r.ik_error is None and not r.blocked:
            return r
        print('  %s %s -> (%.3f %.3f %.3f) reached=%s d=%.3f p/y/r=%.0f/%.0f/%.0f steps=%d%s%s' % (
            tag, arm, r.final_xyz[0], r.final_xyz[1], r.final_xyz[2], r.reached, r.dist_to_target_m,
            r.pitch, r.yaw, r.roll, r.steps_used, ' IK:' + r.ik_error[:50] if r.ik_error else '',
            ' BLOCKED' if r.blocked else ''))
        return r


    def grip(arm, cmd):
        g = robo.set_gripper(arm, cmd)
        if g.step is not None:
            NSTEP[0] = int(g.step)
        return g


    PARK = {'left': ([-0.30, -0.207, 0.922], 40.0), 'right': ([0.30, -0.207, 0.922], -40.0)}


    def park(arm):
        st = robo.state().arm(arm)
        if st.tcp_pos[2] < 0.86:
            mv(arm, [st.tcp_pos[0], st.tcp_pos[1], 0.88], gripper=robo.OPEN, alts=False, tag='up')
        p, yaw = PARK[arm]
        r = mv(arm, p, pitch=0.0, yaw=yaw, roll=0.0, gripper=robo.OPEN, path='auto', alts=False, tag='park')
        if r is None or r.ik_error is not None:
            mv(arm, [p[0], p[1] + 0.03, p[2] + 0.02], pitch=30.0, yaw=0.0, roll=0.0, gripper=robo.OPEN, path='auto', alts=False, tag='park2')


    def corner(g, side):
        """Bottom corner of the body: the extreme cell along the outward diagonal (sleeves excluded)."""
        U, V = g['U'], g['V']
        s = -1.0 if side == 'left' else 1.0
        sel = (V < g['vmin'] + 0.10) & (np.abs(U) < 0.17) & (s * U > -0.02)
        if sel.sum() < 10:
            sel = (V < g['vmin'] + 0.10) & (s * U > -0.02)
        proj = s * U[sel] - V[sel]
        k = proj > proj.max() - 0.01
        return float(U[sel][k].mean()), float(V[sel][k].mean())


    def carry(sides, pts, tag, drag=False):
        """Carry the held points from p0 to p1 without turning the wrist (yaw / roll kept)."""
        if VARIANT == 'A':      # semicircle around the fold line
            prof = []
            for th, pitch in ((30, 90), (60, 75), (90, 60), (120, 55), (150, 50), (180, 50)):
                prof.append((0.5 - 0.5 * math.cos(math.radians(th)), math.sin(math.radians(th)), pitch))
        elif drag:              # retry of a partly folded side: push the fold corner on, low
            prof = [(0.0, 'd0', 90), (0.5, 'd1', 60), (1.0, 'd2', 50)]
        else:
            prof = [(0.0, None, 90), (0.35, 'hi', 45), (0.8, 'mid', 45), (1.0, 'lo', 45)]
        if FINE and not drag and VARIANT != 'A':
            # same waypoints, but each leg cut into sub-moves of <= SUB m and the arms take turns, the
            # leading arm changing every sub-move (a leader that is 15 cm ahead drags the shared hem)
            zs = {None: 0.87, 'hi': 0.935, 'mid': 0.895, 'lo': 0.832}
            wp = [(f, zs[h], p) for f, h, p in prof]
            for arm in sides:
                p0, p1, _ = pts[arm]
                mv(arm, [p0[0], p0[1], wp[0][1]], pitch=wp[0][2], gripper=robo.CLOSE, tag='%s lift' % tag)
            k = 0
            for (fa, za, pa), (fb, zb, pb) in zip(wp[:-1], wp[1:]):
                Lmax = max(float(np.linalg.norm(pts[a][1] - pts[a][0])) for a in sides)
                n = max(1, int(math.ceil(((fb - fa) * Lmax + abs(zb - za)) / SUB)))
                for j in range(1, n + 1):
                    t = j / float(n)
                    order = list(sides) if k % 2 == 0 else list(sides)[::-1]
                    k += 1
                    for arm in order:
                        p0, p1, _ = pts[arm]
                        f = fa + t * (fb - fa)
                        q = p0 + f * (p1 - p0)
                        mv(arm, [q[0], q[1], za + t * (zb - za)], pitch=pa + t * (pb - pa), gripper=robo.CLOSE,
                           tag='%s %.2f' % (tag, f))
            return
        for frac, h, pitch in prof:
            for arm in sides:
                p0, p1, _ = pts[arm]
                L = 0.5 * float(np.linalg.norm(p1 - p0))
                q = p0 + frac * (p1 - p0)
                if VARIANT == 'A':
                    z = min(0.94, 0.79 + 0.85 * L * h)
                else:
                    z = {None: 0.87, 'hi': 0.935, 'mid': 0.895, 'lo': 0.832, 'd0': 0.81, 'd1': 0.83, 'd2': 0.82}[h]
                mv(arm, [q[0], q[1], z], pitch=pitch, gripper=robo.CLOSE, tag='%s %.2f' % (tag, frac))


    def release(sides):
        for arm in sides:
            st = robo.state().arm(arm)
            mv(arm, [st.tcp_pos[0], st.tcp_pos[1], 0.793], gripper=robo.CLOSE, alts=False, tag='lower')
        for arm in sides:
            grip(arm, robo.OPEN)
        for arm in sides:
            st = robo.state().arm(arm)
            mv(arm, [st.tcp_pos[0], st.tcp_pos[1], st.tcp_pos[2] + 0.07], gripper=robo.OPEN, alts=False, tag='up')


    def hem_grasp(g, arm):
        s = -1.0 if arm == 'left' else 1.0
        th = math.degrees(g['th'])
        cu, cv = corner(g, arm)
        if VARIANT == 'A':      # diagonal: one finger off the corner
            gu, gv = cu - s * 0.0085, cv + 0.0085
            yaw = wrap(th + (45.0 if arm == 'left' else -45.0))
        else:                   # fingers along the hem, the outer one off the side edge
            gu, gv = cu - s * 0.02, cv + 0.01
            yaw = wrap(th)
        return cu, cv, gu, gv, yaw


    def fold_body(g, g0, sides=('left', 'right')):
        tv = g0['vmax'] - 0.02                    # just past the shoulder line
        pts = {}
        for arm in sides:
            cu, cv, gu, gv, yaw = hem_grasp(g, arm)
            x, y = world(g, gu, gv)
            x2, y2 = world(g, 0.95 * gu, tv)
            pts[arm] = (np.array([x, y]), np.array([x2, y2]), yaw)
            print('hem %s: corner (u %.3f v %.3f) grasp (%.3f, %.3f) -> (%.3f, %.3f)' % (arm, cu, cv, x, y, x2, y2))
        for arm in sides:
            p0, _, yaw = pts[arm]
            grip(arm, robo.OPEN)
            mv(arm, [p0[0], p0[1], 0.85], pitch=90, yaw=yaw, path='auto', tag='above hem')
            mv(arm, [p0[0], p0[1], ZG], pitch=90, yaw=yaw, tag='down')
            grip(arm, robo.CLOSE)
        carry(tuple(sides), pts, 'fold')
        release(tuple(sides))


    def pull_up(g, side, g0, need):
        """Retry for a partly folded side: pinch the fold corner (fingers along it, outer one off the side) and
        push it further up at low height."""
        U, V = g['U'], g['V']
        s_ = -1.0 if side == 'left' else 1.0
        sel = (s_ * U > 0.02) & (np.abs(U) < 0.09)
        if sel.sum() < 10:
            return
        vb = float(V[sel].min())
        cu, cv, gu, gv, yaw = hem_grasp(g, side)
        x, y = world(g, gu, gv)
        tvv = min(g0['vmax'] - 0.02, vb + 2.0 * need + 0.05)
        x2, y2 = world(g, gu, tvv)
        print('pull %s: fold corner (u %.3f v %.3f) -> v %.3f' % (side, cu, cv, tvv))
        grip(side, robo.OPEN)
        mv(side, [x, y, 0.85], pitch=90, yaw=yaw, path='auto', tag='above edge')
        mv(side, [x, y, ZG], pitch=90, yaw=yaw, tag='down')
        grip(side, robo.CLOSE)
        pts = {side: (np.array([x, y]), np.array([x2, y2]), yaw)}
        carry((side,), pts, 'pull', drag=True)
        release((side,))


    def refold_v4(g, side, mode='perp'):
        s_ = -1.0 if side == 'left' else 1.0
        th = math.degrees(g['th'])
        cu, cv = corner(g, side)
        if mode == 'diag':
            gu, gv = cu - s_ * 0.0085, cv + 0.0085
            yaw = wrap(th + (45.0 if side == 'left' else -45.0))
        else:
            gu, gv = cu - s_ * 0.02, cv + 0.008
            yaw = wrap(th + 90.0)
        x, y = world(g, gu, gv)
        x2, y2 = world(g, 0.85 * gu, g['vmax'] - 0.03)
        print('refold %s (%s): corner (u %.3f v %.3f) grasp (%.3f, %.3f) -> (%.3f, %.3f)' % (side, mode, cu, cv, x, y, x2, y2))
        p0, p1 = np.array([x, y]), np.array([x2, y2])
        grip(side, robo.OPEN)
        mv(side, [x, y, 0.85], pitch=90, yaw=yaw, path='auto', tag='above hem')
        mv(side, [x, y, ZG], pitch=90, yaw=yaw, tag='down')
        grip(side, robo.CLOSE)
        mv(side, [x, y, 0.83], gripper=robo.CLOSE, tag='lift')
        for frac, z, pitch in ((0.17, 0.86, 85), (0.33, 0.875, 80), (0.5, 0.875, 75), (0.67, 0.86, 70), (0.83, 0.835, 65), (1.0, 0.81, 60)):
            q = p0 + frac * (p1 - p0)
            mv(side, [q[0], q[1], z], pitch=pitch, yaw=0.0, roll=0.0, gripper=robo.CLOSE, tag='refold %.2f' % frac)
        mv(side, [x2, y2, 0.795], gripper=robo.CLOSE, tag='lower')
        grip(side, robo.OPEN)
        st = robo.state().arm(side)
        mv(side, [st.tcp_pos[0], st.tcp_pos[1], st.tcp_pos[2] + 0.07], gripper=robo.OPEN, tag='up')


    def fold_sleeve(g, g0, side):
        arm = side
        s = -1.0 if side == 'left' else 1.0
        U, V = g['U'], g['V']
        lo = V < g0['vmax'] - 0.05
        if lo.sum() < 20:
            lo = V < 1e9
        um, uM = float(U[lo].min()), float(U[lo].max())
        sel = lo & ((U < um + 0.025) if side == 'left' else (U > uM - 0.025))
        cu, cv = float(U[sel].mean()), float(V[sel].mean())
        gu = cu - s * 0.015
        gx, gy = world(g, gu, cv)
        cands = [(-s * 0.05, g0['vmax'] - 0.10), (-s * 0.03, g0['vmax'] - 0.13), (-s * 0.01, g0['vmax'] - 0.16)]
        yaw = wrap(math.degrees(g['th']) + 90.0)
        print('%s sleeve: cuff (u %.3f v %.3f) grasp (%.3f, %.3f)' % (side, cu, cv, gx, gy))
        grip(arm, robo.OPEN)
        mv(arm, [gx, gy, 0.85], pitch=90, yaw=yaw, path='auto', tag='above cuff')
        mv(arm, [gx, gy, ZG], pitch=90, yaw=yaw, tag='down')
        grip(arm, robo.CLOSE)
        mv(arm, [gx, gy, 0.845], gripper=robo.CLOSE, tag='lift')
        tx, ty = world(g, *cands[0])
        mv(arm, [(gx + tx) / 2, (gy + ty) / 2, 0.88], pitch=90, gripper=robo.CLOSE, tag='carry')
        used = None
        for k, (tu, tv) in enumerate(cands):
            tx, ty = world(g, tu, tv)
            r = mv(arm, [tx, ty, 0.82], pitch=90, gripper=robo.CLOSE, tag='over target %d' % k)
            if r is not None and r.ik_error is None:
                used = k
                break
        print('  %s cuff placed with target %s at (%.3f, %.3f)' % (side, used, tx, ty))
        mv(arm, [tx, ty, 0.795], gripper=robo.CLOSE, alts=False, tag='lower')
        grip(arm, robo.OPEN)
        st = robo.state().arm(arm)
        mv(arm, [st.tcp_pos[0], st.tcp_pos[1], 0.87], gripper=robo.OPEN, alts=False, tag='up')


    def need_rise(g0):
        """Fold-line rise above the bottom edge at which the hem vertex reaches 9.5 cm below the shoulders:
        hem vertex ~1.6 cm above the bottom edge, shoulders ~5.6 cm below the collar top (asset meshes)."""
        return (g0['vmax'] - g0['vmin'] - 0.135) / 2.0


    def extents(g, vtop=None):
        """How far each side of the mask reaches out (sleeves); with vtop only cells below it count, so a hem
        flap laid past the collar is not taken for a sleeve."""
        if vtop is None:
            return {'left': -g['umin'], 'right': g['umax']}
        sel = g['V'] < vtop
        if sel.sum() < 20:
            return {'left': -g['umin'], 'right': g['umax']}
        return {'left': float(-g['U'][sel].min()), 'right': float(g['U'][sel].max())}
    _value_getters = {
        'fabric_z': (lambda: ZC),
        'grasp_z': (lambda: ZG),
        'park_poses': (lambda: PARK),
        'step_count': (lambda: NSTEP),
    }
    def workspace_info():
        """Return current nominal workspace geometry and live episode-local skill state."""
        return {k: g() for k, g in _value_getters.items()}
    _fn_measure_fabric = measure
    _fn_measure_fabric.__name__ = 'measure_fabric'
    _fn_measure_fabric.__doc__ = 'Measure fabric contour, bounding extents, and fold-line grid from the head view.'
    _fn_required_fold_rise = need_rise
    _fn_required_fold_rise.__name__ = 'required_fold_rise'
    _fn_required_fold_rise.__doc__ = 'Compute target fold-line rise above the bottom edge needed to align the lower hem with the upper boundary.'
    _fn_measure_side_extents = extents
    _fn_measure_side_extents.__name__ = 'measure_side_extents'
    _fn_measure_side_extents.__doc__ = 'Measure lateral protrusion extent on each side; pass vtop to ignore folded hem flaps above it.'
    _fn_fold_lateral_flap = fold_sleeve
    _fn_fold_lateral_flap.__name__ = 'fold_lateral_flap'
    _fn_fold_lateral_flap.__doc__ = "Pinch and fold a protruding lateral fabric flap inward on side ('left' or 'right'). Follow with park_arm(side) before measuring or folding the opposite side."
    _fn_fold_longitudinal = fold_body
    _fn_fold_longitudinal.__name__ = 'fold_longitudinal'
    _fn_fold_longitudinal.__doc__ = "Bimanually lift the lower hem and fold the fabric body longitudinally upward (default sides=('left', 'right')). Follow with park_arm('left') and park_arm('right') to inspect."
    _fn_pull_partial_fold = pull_up
    _fn_pull_partial_fold.__name__ = 'pull_partial_fold'
    _fn_pull_partial_fold.__doc__ = "Recovery retry ONLY when one side's lower corner visibly stayed unfolded after fold_longitudinal: pinches the fold corner and pulls it further up. Do not call if the body fold already landed cleanly."
    _fn_refold_edge = refold_v4
    _fn_refold_edge.__name__ = 'refold_edge'
    _fn_refold_edge.__doc__ = 'Single-side bottom-corner fold recovery pass; use only if one side remained completely flat after fold_longitudinal.'
    _fn_park_arm = park
    _fn_park_arm.__name__ = 'park_arm'
    _fn_park_arm.__doc__ = 'Move an arm ~40 deg outward clear of the head view without returning to home so visual inspection can proceed safely.'
    return {'queries': {'workspace_info': workspace_info, 'measure_fabric': _fn_measure_fabric, 'required_fold_rise': _fn_required_fold_rise, 'measure_side_extents': _fn_measure_side_extents}, 'actions': {'fold_lateral_flap': _fn_fold_lateral_flap, 'fold_longitudinal': _fn_fold_longitudinal, 'pull_partial_fold': _fn_pull_partial_fold, 'refold_edge': _fn_refold_edge, 'park_arm': _fn_park_arm}, 'values': _value_getters}


MODES = {'planar_fabric': _build_planar_fabric}
DEFAULT_MODE = 'planar_fabric'


def open_mode(mode, robo, emit, inputs):
    selected = DEFAULT_MODE if mode is None else mode
    if selected not in MODES:
        valid = ', '.join(sorted(MODES))
        raise ValueError(f'Unknown mode {selected!r}; choose one of: {valid}')
    return MODES[selected](robo, emit, inputs)
