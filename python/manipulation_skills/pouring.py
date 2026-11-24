# Copyright 2026 ActWeave Contributors.
# Portions adapted from PyRUA-Lean / PyRUA-RSI (Apache-2.0); see THIRD_PARTY_NOTICE
# and licenses/PyRUA-Lean.LICENSE.
"""Vessel localization, clearance-checked pour trajectory planning, controlled liquid and granular pouring, and spilled-particle retrieval."""

import math
import time

from scipy import ndimage
import numpy as np


def _build_vessel_pouring(robo, emit, inputs):
    print = emit
    TABLE_Z = 0.765


    BOT_TOP = TABLE_Z + 0.218        # bottle asset height 0.218: mouth at z 0.983


    BOT_R = 0.0405                   # bottle body radius (z 0.765-0.87)


    NECK_R = 0.0155                  # neck radius (z 0.87-0.983)


    HOME = {'left': (-0.30, -0.207, 0.922), 'right': (0.30, -0.207, 0.922)}


    BASE = {'left': (-0.30, -0.45), 'right': (0.30, -0.45)}


    STEPS = [0]


    IDLE = ['right']


    _CHAIN = (
        ((0.0, 0.0, 0.0605), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        ((0.02, 0.0, 0.04), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
        ((-0.264, 0.0, 0.0), (3.1416, 0.0, 0.0), (0.0, 1.0, 0.0)),
        ((0.245, 0.0, -0.056), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
        ((0.06775, 0.0005, -0.0865), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        ((0.02895, 0.0, 0.0865), (-3.1416, 0.0, 0.0), (1.0, 0.0, 0.0)),
    )


    JLIM = np.array([(-3.1, 3.1), (-0.2, 3.1), (0.0, 3.1), (-1.75, 1.75), (-1.52, 1.52), (-3.1, 3.1)])


    BASES = {'left': ((-0.3, -0.45, 0.765), 1.5710982518), 'right': ((0.3, -0.45, 0.765), 1.5710982518)}


    TCP = 0.145


    TIP = 0.158


    def rx(a):
        c, s = math.cos(a), math.sin(a)
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


    def ry(a):
        c, s = math.cos(a), math.sin(a)
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


    def rz(a):
        c, s = math.cos(a), math.sin(a)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


    def axang(axis, ang):
        x, y, z = axis
        c, s, t = math.cos(ang), math.sin(ang), 1.0 - math.cos(ang)
        return np.array([[t * x * x + c, t * x * y - s * z, t * x * z + s * y],
                         [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
                         [t * x * z - s * y, t * y * z + s * x, t * z * z + c]])


    def homog(R, p):
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = p
        return T


    ORIG = [homog(rz(rpy[2]) @ ry(rpy[1]) @ rx(rpy[0]), xyz) for xyz, rpy, _ in _CHAIN]


    AXES = [np.array(ax, float) for _, _, ax in _CHAIN]


    BASE_T = {a: homog(rz(yw), p) for a, (p, yw) in BASES.items()}


    def frames(arm, q):
        T = BASE_T[arm]
        out = []
        for o, ax, ang in zip(ORIG, AXES, q):
            T = T @ o @ homog(axang(ax, float(ang)), (0.0, 0.0, 0.0))
            out.append(T)
        return out


    def orient(pitch, yaw, roll):
        return rz(math.radians(90.0 + yaw)) @ ry(math.radians(pitch)) @ rx(math.radians(roll))


    def rotvec(R):
        c = (np.trace(R) - 1.0) / 2.0
        ang = math.acos(max(-1.0, min(1.0, c)))
        if ang < 1e-9:
            return np.zeros(3)
        w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
        s = math.sin(ang)
        if s < 1e-6:
            axis = np.sqrt(np.maximum(np.diag(R) + 1.0, 0.0) / 2.0)
            axis = axis * np.sign(w + (w == 0))
            return axis / np.linalg.norm(axis) * ang
        return w / (2 * s) * ang


    def rot_err(a, b):
        c = (np.trace(a.T @ b) - 1.0) / 2.0
        return math.degrees(math.acos(max(-1.0, min(1.0, c))))


    def collides(arm, q):
        fr = frames(arm, q)
        for t in fr[1:]:
            p = t[:3, 3]
            if p[2] < TABLE_Z + 0.015 and -0.73 <= p[0] <= 0.73 and -0.63 <= p[1] <= 0.53:
                return True
        tip = fr[-1][:3, 3] + fr[-1][:3, 0] * TIP
        return bool(tip[2] < TABLE_Z + 0.002 and -0.73 <= tip[0] <= 0.73 and -0.63 <= tip[1] <= 0.53)


    def ik_solve(arm, target, seed, iters=150):
        q = np.array(seed, float)
        for _ in range(iters):
            fr = frames(arm, q)
            end = fr[-1]
            point = end[:3, 3] + end[:3, 0] * TCP
            dp = target[:3, 3] - point
            dr = rotvec(target[:3, :3] @ end[:3, :3].T)
            if np.linalg.norm(dp) < 0.0005 and math.degrees(np.linalg.norm(dr)) < 0.25:
                break
            J = np.zeros((6, 6))
            for i, (t, ax) in enumerate(zip(fr, AXES)):
                a = t[:3, :3] @ ax
                J[:3, i] = np.cross(a, point - t[:3, 3])
                J[3:, i] = a
            err = np.concatenate([dp, 0.2 * dr])
            J[3:] *= 0.2
            step = J.T @ np.linalg.solve(J @ J.T + 0.0004 * np.eye(6), err)
            n = float(np.linalg.norm(step))
            if n > 0.25:
                step *= 0.25 / n
            q = np.clip(q + step, JLIM[:, 0], JLIM[:, 1])
        end = frames(arm, q)[-1]
        pe = float(np.linalg.norm(target[:3, 3] - (end[:3, 3] + end[:3, 0] * TCP)))
        re = rot_err(target[:3, :3], end[:3, :3])
        return q, (pe <= 0.002 and re <= 1.0), collides(arm, q)


    def ik_best(arm, target, cur):
        cur = np.array(cur, float)
        seeds = [cur]
        for d in (math.pi, -math.pi):
            s = cur.copy()
            s[5] += d
            if JLIM[5, 0] <= s[5] <= JLIM[5, 1]:
                seeds.append(s)
        seeds.append(np.zeros(6))
        rng = np.random.default_rng(0)
        seeds.extend(cur + rng.normal(0.0, 0.6, size=6) for _ in range(6))
        good = []
        for s in seeds:
            q, ok, col = ik_solve(arm, target, s)
            if ok and not col:
                good.append(q)
        if not good:
            return None
        wts = np.array([2.0, 2.0, 1.5, 1.0, 1.0, 0.5])
        return min(good, key=lambda q: float(np.sum(wts * np.abs(q - cur))))


    def line_ok(arm, q0, target):
        start = frames(arm, q0)[-1]
        p0 = start[:3, 3] + start[:3, 0] * TCP
        dist = float(np.linalg.norm(target[:3, 3] - p0))
        turn = rot_err(start[:3, :3], target[:3, :3])
        n = max(1, math.ceil(dist / 0.02), math.ceil(turn / 8.0))
        q = np.array(q0, float)
        rv = rotvec(start[:3, :3].T @ target[:3, :3])
        ang = float(np.linalg.norm(rv))
        for k in range(1, n + 1):
            t = k / n
            R = start[:3, :3] @ (axang(rv / ang, ang * t) if ang > 1e-9 else np.eye(3))
            way = homog(R, p0 + (target[:3, 3] - p0) * t)
            q2, ok, col = ik_solve(arm, way, q)
            if not ok or col or float(np.max(np.abs(q2 - q))) > 0.6:
                return None
            q = q2
        return q


    def pose(xyz, pitch, yaw, roll):
        return homog(orient(pitch, yaw, roll), xyz)


    def reach(arm, q, xyz, pitch, yaw, roll, line=False):
        """joints after moving there (the library's choice), or None."""
        tgt = pose(xyz, pitch, yaw, roll)
        q1 = ik_best(arm, tgt, q)
        if q1 is None:
            return None
        if line:
            ql = line_ok(arm, q, homog(frames(arm, q1)[-1][:3, :3], xyz))
            if ql is None:
                return None
            return ql
        return q1


    def joints(arm):
        return np.array(robo.state().arm(arm).joints, float)


    class Ended(Exception):
        pass


    def r3(v):
        return tuple(round(float(a), 3) for a in v)


    def mv(arm, xyz, pitch=0.0, yaw=0.0, roll=0.0, grip=0, path='line', tag='', quiet=False):
        m = robo.move_to([float(v) for v in xyz], arm=arm, gripper=grip, pitch=float(pitch), yaw=float(yaw),
                         roll=float(roll), path=path)
        STEPS[0] += m.steps_used
        if m.truncated:
            print(f'[{tag}] episode ended (step {STEPS[0]})')
            raise Ended()
        if not m.reached and not quiet:
            print(f'[{tag}] {arm} miss tgt={r3(xyz)} p/y/r={pitch:.0f}/{yaw:.0f}/{roll:.0f} fin={r3(m.final_xyz)} '
                  f'd={m.dist_to_target_m:.3f} oe={m.orientation_error_deg:.1f} steps={m.steps_used} ik={m.ik_error} '
                  f'blk={m.blocked} note={m.note}')
        return m


    def grip(arm, cmd):
        g = robo.set_gripper(arm, cmd)
        STEPS[0] += g.steps_used
        if g.truncated:
            print(f'[grip] episode ended (step {STEPS[0]})')
            raise Ended()
        return g


    def wait(n):
        # time passes while native actions run; an OPEN command on the idle (open) gripper moves nothing
        for _ in range(max(1, int(n) // 2)):
            grip(IDLE[0], robo.OPEN)


    def home(arm):
        h = robo.home(arm)
        STEPS[0] += h.steps_used
        if h.truncated:
            raise Ended()
        if not h.reached:
            h = robo.home(arm)
            STEPS[0] += h.steps_used
        return h


    def cam(camera):
        m = robo.camera_meta(camera)
        return np.array(m['intrinsic_matrix'], float), np.array(m['extrinsic_matrix'], float)


    def proj(K, E, P):
        """world points (N,3) -> (rows, cols)"""
        P = np.atleast_2d(np.asarray(P, float))
        loc = (P - E[:3, 3]) @ E[:3, :3]
        d = -loc[:, 2]
        return -K[1, 1] * loc[:, 1] / d + K[1, 2], K[0, 0] * loc[:, 0] / d + K[0, 2]


    def ray(K, E, row, col):
        dc = np.array([(col - K[0, 2]) / K[0, 0], -(row - K[1, 2]) / K[1, 1], -1.0])
        dw = E[:3, :3] @ dc
        return E[:3, 3], dw / np.linalg.norm(dw)


    def at_z(K, E, row, col, z):
        o, d = ray(K, E, row, col)
        t = (z - o[2]) / d[2]
        return o + t * d


    def box_rc(seg):
        """SAM3 box as (r0, c0, r1, c1), checked against the centroid."""
        try:
            b = [float(v) for v in np.asarray(seg.box, float).reshape(-1)[:4]]
        except Exception:  # noqa
            return None
        if len(b) < 4 or seg.centroid is None:
            return None
        r, c = seg.centroid
        x0, y0, x1, y1 = b
        if x0 - 2 <= c <= x1 + 2 and y0 - 2 <= r <= y1 + 2:
            return (y0, x0, y1, x1)
        if x0 - 2 <= r <= x1 + 2 and y0 - 2 <= c <= y1 + 2:
            return (x0, y0, x1, y1)
        return (y0, x0, y1, x1)


    def _ring(r, z0, z1, n=24, nz=4):
        a = np.linspace(0, 2 * math.pi, n, endpoint=False)
        zs = np.linspace(z0, z1, nz)
        return np.stack([np.repeat(np.cos(a), nz) * r, np.repeat(np.sin(a), nz) * r, np.tile(zs, n)], axis=1)


    BOTTLE_PTS = np.concatenate([_ring(BOT_R, TABLE_Z, 0.87), _ring(NECK_R, 0.87, BOT_TOP, 16, 3)])


    def model_boxes(K, E, xs, ys, pts):
        P = np.stack([xs, ys, np.zeros_like(xs)], axis=1)[:, None, :] + pts[None]
        rows, cols = proj(K, E, P.reshape(-1, 3))
        rows = rows.reshape(len(xs), -1)
        cols = cols.reshape(len(xs), -1)
        return np.stack([rows.min(1), cols.min(1), rows.max(1), cols.max(1)], axis=1)   # (N, 4) r0 c0 r1 c1


    def fit_xy(K, E, box, pts, x0, y0, use):
        """(x, y) of an upright object of known shape whose projected box matches `box` on the edges `use`."""
        use = np.array(use, float)
        res = None
        k = 0
        for span, step in ((0.08, 0.004), (0.008, 0.0008)):
            g = np.arange(-span, span + 1e-9, step)
            X, Y = np.meshgrid(x0 + g, y0 + g, indexing='ij')
            xs, ys = X.reshape(-1), Y.reshape(-1)
            mb = model_boxes(K, E, xs, ys, pts)
            res = (mb - np.array(box)[None]) * use[None]
            cost = (res ** 2).sum(1)
            k = int(np.argmin(cost))
            x0, y0 = float(xs[k]), float(ys[k])
        return x0, y0, float(np.abs(res[k]).max())


    def fit_bottle(K, E, box):
        p = at_z(K, E, box[2], 0.5 * (box[1] + box[3]), TABLE_Z)
        x0, y0 = p[0], p[1] + BOT_R
        best = None
        for use, name in (((1, 1, 1, 1), 'all'), ((1, 1, 0, 1), 'no-bottom'), ((0, 1, 1, 1), 'no-top'),
                          ((1, 1, 1, 0), 'no-right'), ((1, 0, 1, 1), 'no-left')):
            x, y, rmax = fit_xy(K, E, box, BOTTLE_PTS, x0, y0, use)
            if best is None or rmax < best[2] - 1.5:
                best = (x, y, rmax, name)
            if name == 'all' and rmax < 4.0:
                break
        return best


    def try_locate(prompt, camera):
        try:
            return robo.locate(prompt, camera=camera)
        except Exception as exc:  # noqa
            print(f'locate {prompt!r} {camera} failed: {exc}')
            return None


    def best_locate(prompts, camera, ok):
        best = None
        for p in prompts:
            s = try_locate(p, camera)
            if s is None or not s.found or s.center_xyz is None:
                continue
            if not ok(s.center_xyz):
                print(f'locate {p!r} {camera}: implausible {r3(s.center_xyz)} score={s.score}')
                continue
            if best is None or (s.score or 0) > (best[1].score or 0):
                best = (p, s)
        return best


    def show_sight(name, s):
        if s is None:
            print(f'{name}: none')
            return
        print(f'{name}: c={r3(s.center_xyz) if s.center_xyz else None} top={s.top_z} h={s.height_m} '
              f'LxW={s.length_m}x{s.width_m} ax={s.long_axis_deg} views={s.views} score={s.score} '
              f'cent={s.centroid} cam={s.camera} note={s.note}')


    def bottle_ok(c):
        return 0.02 < abs(c[0]) < 0.40 and -0.28 < c[1] < 0.12


    def cup_ok(c):
        return abs(c[0]) < 0.11 and -0.17 < c[1] < 0.07


    def bottle_like(s):
        return (s is not None and s.found and s.center_xyz is not None and s.views >= 2 and bottle_ok(s.center_xyz)
                and s.height_m is not None and abs(s.height_m - 0.218) < 0.03
                and s.length_m is not None and s.width_m is not None
                and 0.06 < s.width_m < 0.10 and s.length_m < 0.105)


    def pour_one(b, c):
        K, E = cam('cam_head')

        # ---- bottle and cup from the head camera
        if b is None:
            print('no bottle found')
            return
        bprompt, bs = b
        show_sight('bottle head', bs)
        bfit = None
        try:
            bseg = robo.segment(bprompt, camera='cam_head')
        except Exception as exc:  # noqa
            bseg = None
        if bseg is not None and bseg.found:
            bb = box_rc(bseg)
            if bb is not None:
                bfit = fit_bottle(K, E, bb)
                print(f'bottle box rc={tuple(round(v) for v in bb)} fit x={bfit[0]:+.4f} y={bfit[1]:+.4f} '
                      f'resid={bfit[2]:.1f}px ({bfit[3]})')
        if c is None:
            print('no cup found')
            return
        cprompt, cs = c
        show_sight('cup head', cs)

        bx0 = bfit[0] if bfit is not None else bs.center_xyz[0]
        arm = 'left' if bx0 < 0 else 'right'
        other = 'right' if arm == 'left' else 'left'
        IDLE[0] = other
        sg = 1.0 if arm == 'left' else -1.0       # the mouth tips towards +x for the left arm, -x for the right
        print(f'pour arm {arm}')

        # ---- second view: the other arm looks down on the cup (pitch 60: its wrist camera looks straight down)
        cx, cy = cs.center_xyz[0], cs.center_xyz[1]
        vm = None
        for (dy, z, p) in ((-0.014, 1.02, 60), (-0.03, 0.97, 60), (-0.07, 0.99, 45), (-0.10, 0.99, 30)):
            vm = mv(other, (cx, cy + dy, z), pitch=p, yaw=0, roll=0, grip=robo.OPEN, path='auto', tag='view',
                    quiet=True)
            if vm.steps_used > 0 and vm.dist_to_target_m < 0.03:
                break
        print(f'view pose {r3(vm.final_xyz)} pitch {vm.pitch:.0f} (step {STEPS[0]})')
        wcam = f'cam_{other}_wrist'
        c2 = try_locate(cprompt, wcam)
        show_sight('cup wrist', c2)
        c3 = try_locate(cprompt, 'cam_head')
        show_sight('cup head 2', c3)
        b2 = try_locate(bprompt, wcam)
        show_sight('bottle wrist', b2)
        b3 = try_locate(bprompt, 'cam_head')
        show_sight('bottle head 2', b3)

        # cup opening: two-view footprint, minus the handle
        # rank the cup readings: two views without a note > two views > one view; the wrist (top) view first
        best_c, best_k = cs, (-1, -1, -1)
        for s in (c2, c3, cs):
            if s is None or not s.found or s.center_xyz is None or not cup_ok(s.center_xyz):
                continue
            k = (int(s.views >= 2 and s.note is None), int(s.views >= 2), int(s.camera != 'cam_head'))
            if k > best_k:
                best_c, best_k = s, k
        ox, oy = best_c.center_xyz[0], best_c.center_xyz[1]
        rim = best_c.top_z if (best_c.top_z is not None and best_c.views >= 2) else 0.845
        rim = min(max(rim, 0.835), 0.875)
        L_, W_ = best_c.length_m or 0.0, best_c.width_m or 0.0
        if L_ - W_ > 0.012 and best_c.long_axis_deg is not None and best_c.centroid is not None:
            # body on the side where the mask centroid lies (the handle has little area)
            a = math.radians(best_c.long_axis_deg)
            u = np.array([math.cos(a), math.sin(a), 0.0])
            Kc, Ec = cam(best_c.camera)
            cen = np.array([ox, oy, 0.5 * (rim + TABLE_Z)])
            pr, pc = proj(Kc, Ec, np.stack([cen, cen + 0.03 * u]))
            v_img = np.array([pr[1] - pr[0], pc[1] - pc[0]])
            d_img = np.array([best_c.centroid[0] - pr[0], best_c.centroid[1] - pc[0]])
            sgn = 1.0 if float(v_img @ d_img) > 0 else -1.0
            handle = 0.5 * (L_ - W_)
            ox, oy = ox + sgn * handle * u[0], oy + sgn * handle * u[1]
            print(f'handle correction {handle:.3f} along {best_c.long_axis_deg:.0f} deg sign {sgn:+.0f}')
        if best_c.views >= 2 and 0.05 < W_ < 0.11:
            rin = 0.5 * W_ - 0.004
            if rim > 0.858:            # tall glass: its rim is narrower than its widest part
                rin -= 0.004
        else:
            rin = 0.029
        rin = min(max(rin, 0.026), 0.045)
        print(f'cup opening ({ox:+.4f}, {oy:+.4f}) rim {rim:.3f} inner r {rin:.3f} '
              f'(from {best_c.camera}, views {best_c.views})')

        # bottle position: the head fit, or a two-view locate that looks like the bottle and agrees with it
        cands = []
        for s in (b2, b3, bs):
            if bottle_like(s):
                cands.append((s.center_xyz[0], s.center_xyz[1]))
        if bfit is not None:
            bxy = (bfit[0], bfit[1])
            agree = [p for p in cands if math.hypot(p[0] - bfit[0], p[1] - bfit[1]) < 0.025]
            if agree and bfit[2] > 3.0:
                bxy = agree[0]
        elif cands:
            bxy = cands[0]
        else:
            bxy = (bs.center_xyz[0], bs.center_xyz[1])
        print(f'bottle estimates: chosen {r3(bxy)} fit {r3(bfit[:2]) if bfit else None} '
              f'two-view {[r3(p) for p in cands]}')
        bx, by = bxy

        home(other)

        # ---- grasp: level gripper around the body, from the near arm; when it cannot reach the bottle (in
        # front of its own base and near the robot), from the other arm, heading from its base to the bottle
        def try_grasp(a, yaws):
            grip(a, robo.OPEN)
            for yaw_g in yaws:
                m = mv(a, (bx, by, 1.02), yaw=yaw_g, grip=robo.OPEN, path='auto', tag=f'above-{a}')
                if m.dist_to_target_m > 0.02:
                    continue
                for gz in (0.835, 0.85, 0.865):
                    m = mv(a, (bx, by, gz), yaw=yaw_g, grip=robo.OPEN, tag=f'down{gz:.3f}', quiet=True)
                    if m.steps_used == 0:
                        continue
                    if m.dist_to_target_m < 0.012:
                        return yaw_g
                    print(f'{a} descent to {gz:.3f} stopped at {r3(m.final_xyz)} blocked={m.blocked}; back up')
                    mv(a, (bx, by, 1.02), yaw=yaw_g, grip=robo.OPEN, tag='up', quiet=True)
            return None

        # plan the grasp with the arm model: the near arm level at 0.835 (yaw 0, else heading from its base),
        # else the other arm level at 0.835 heading from its base, then higher grasps
        def heading(a):
            return -math.degrees(math.atan2(bx - BASE[a][0], by - BASE[a][1]))

        plan = [(arm, 0.835, 0.0)]
        if abs(heading(arm)) >= 8:
            plan.append((arm, 0.835, heading(arm)))
        plan += [(other, 0.835, heading(other)), (other, 0.835, 0.0), (arm, 0.85, 0.0), (other, 0.85, heading(other)),
                 (arm, 0.865, 0.0), (arm, 0.865, heading(arm))]
        feas = []
        for a, gz, yw in plan:
            q = joints(a)
            qa = reach(a, q, (bx, by, 1.02), 0.0, yw, 0.0)
            ok = qa is not None and line_ok(a, qa, pose((bx, by, gz), 0.0, yw, 0.0)) is not None
            feas.append(ok)
        print('grasp plan: ' + ' '.join(f"{a[0]}{gz * 1000 - 800:.0f}/{yw:.0f}{'+' if ok else '.'}"
                                        for (a, gz, yw), ok in zip(plan, feas)))
        order = [p for p, ok in zip(plan, feas) if ok] + [p for p, ok in zip(plan, feas) if not ok][:2]

        def try_one(a, gz, yw):
            grip(a, robo.OPEN)
            m = mv(a, (bx, by, 1.02), yaw=yw, grip=robo.OPEN, path='auto', tag=f'above-{a}')
            if m.dist_to_target_m > 0.02:
                return False
            m = mv(a, (bx, by, gz), yaw=yw, grip=robo.OPEN, tag=f'down{gz:.3f}', quiet=True)
            if m.steps_used > 0 and m.dist_to_target_m < 0.012:
                return True
            print(f'{a} descent to {gz:.3f} stopped at {r3(m.final_xyz)} d={m.dist_to_target_m:.3f} '
                  f'n={m.steps_used} blocked={m.blocked}; back up')
            if m.steps_used > 0:
                mv(a, (bx, by, 1.02), yaw=yw, grip=robo.OPEN, tag='up', quiet=True)
            return False

        grasped = None
        last = None
        if order and order[0][0] != arm and math.hypot(bx - HOME[arm][0], by - HOME[arm][1]) < 0.16:
            last = arm      # the near arm at home stands next to the bottle: park it outward first
        for a, gz, yw in order:
            if last is not None and last != a:
                # park the arm that failed outward, clear of the other arm's approach
                out = 1.0 if last == 'right' else -1.0
                pm = mv(last, (BASE[last][0] + out * 0.15, -0.15, 1.0), yaw=0.0, grip=robo.OPEN, path='auto',
                        tag='park', quiet=True)
                if pm.dist_to_target_m > 0.03:
                    home(last)
            if try_one(a, gz, yw):
                grasped = (a, yw)
                break
            last = a
        if grasped is None:
            print('no reachable grasp')
            return
        arm, yaw_g = grasped
        other = 'right' if arm == 'left' else 'left'
        IDLE[0] = other
        sg = 1.0 if arm == 'left' else -1.0
        g = grip(arm, robo.CLOSE)
        st = robo.state().arm(arm)
        print(f'grasp with {arm} at {r3(st.tcp_pos)} yaw={st.yaw} roll={st.roll}: holding={g.holding} w={g.width_m} '
              f'(step {STEPS[0]})')
        if not (g.holding and g.width_m is not None and 0.055 < g.width_m < 0.10):
            print('grasp failed')
            grip(arm, robo.OPEN)
            mv(arm, (bx, by, 1.02), yaw=yaw_g, grip=robo.OPEN, tag='up-miss')
            return
        G0 = np.array(st.tcp_pos)
        L = BOT_TOP - G0[2]
        u_al = np.array([-math.sin(math.radians(st.yaw)), math.cos(math.radians(st.yaw)), 0.0])
        e = float((np.array([bx, by, 0.0]) - np.array([G0[0], G0[1], 0.0])) @ u_al)   # bottle centre ahead of grasp
        print(f'L={L:.3f} e={e:+.4f}')

        # lift, turn to yaw 0, go beside the cup
        zc = max(0.99, rim + 0.13)
        mv(arm, (G0[0], G0[1], zc), yaw=yaw_g, grip=robo.CLOSE, tag='lift')
        if abs(yaw_g) > 1:
            mv(arm, (G0[0], G0[1], zc), yaw=0.0, grip=robo.CLOSE, tag='turn')

        def g_for(theta, u, h):
            """grasp point that puts the mouth u towards the arm from the opening centre, h above the rim"""
            t = math.radians(theta)
            mx = ox - sg * u
            return (mx - sg * L * math.sin(t), oy - e, rim + h - L * math.cos(t))

        near = min(rin, 0.031)
        gx0 = g_for(45, near + 0.04, 0.08)[0]
        mv(arm, (gx0, oy - e, zc), yaw=0.0, grip=robo.CLOSE, path='auto', tag='to-cup')

        # tip to 45 deg about the carry pose (the bottle's foot must stay clear of the table)
        mv(arm, (gx0, oy - e, zc), roll=sg * 45.0, grip=robo.CLOSE, tag='t45')
        pour = [  # (name, tilt deg, u: mouth offset towards the arm from the opening centre, h above rim, wait)
            ('t80', 80, near - 0.010, 0.035, 0),
            ('t95', 95, near - 0.012, 0.024, 2),
            ('t105', 105, near - 0.014, 0.019, 6),
            ('t115', 115, near - 0.016, 0.017, 8),
            ('t125', 125, near - 0.018, 0.017, 8),
            ('t140', 140, 0.010, 0.012, 10),
            ('t155', 155, 0.006, 0.012, 14),
            ('t170', 170, 0.004, 0.012, 20),
        ]
        back = [
            ('b150', 150, 0.008, 0.022, 0),
            ('b120', 120, near - 0.014, 0.032, 0),
            ('b95', 95, near - 0.012, 0.045, 0),
            ('b60', 60, near, 0.12, 0),
        ]

        def run(seq):
            for name, th, u, h, w in seq:
                mm = mv(arm, g_for(th, u, h), roll=sg * th, grip=robo.CLOSE, tag=name)
                if mm.steps_used == 0 and not mm.reached:
                    for dth, dh in ((-8, 0.0), (0, 0.02), (-15, 0.01)):
                        mm = mv(arm, g_for(th + dth, u, h + dh), roll=sg * (th + dth), grip=robo.CLOSE,
                                tag=f'{name}-alt')
                        if mm.steps_used > 0:
                            break
                if w:
                    wait(w)

        def settle_and_right(tag):
            # hold at 40 deg (outside the 30-deg window, nothing runs out) so drops still in the air land,
            # then right the bottle: the check fires on this rising edge
            mv(arm, (gx0, oy - e, zc), roll=sg * 40.0, grip=robo.CLOSE, tag=f'{tag}-40')
            wait(4)
            mv(arm, (gx0, oy - e, zc), roll=0.0, grip=robo.CLOSE, tag=tag)

        def recheck(n, tag):
            # every return within 30 deg of upright retries a failed check: wobble out and back
            for k in range(n):
                wait(6)
                settle_and_right(f'{tag}{k}')

        run(pour)
        run(back)
        print(f'poured (step {STEPS[0]}), righting')
        settle_and_right('upright')
        print(f'upright (step {STEPS[0]}); still running: re-check')
        recheck(2, 'rc')
        print(f'still running (step {STEPS[0]}): drain again')
        run([('r80', 80, near - 0.010, 0.035, 0), ('r110', 110, near - 0.015, 0.02, 4),
             ('r140', 140, 0.010, 0.012, 6), ('r170', 170, 0.004, 0.012, 14)])
        run(back)
        settle_and_right('upright2')
        recheck(2, 'rd')
        print(f'end of program, step {STEPS[0]}')
    def _wrap_fit_bottle(K, E, box):
        return fit_bottle(np.asarray(K, float), np.asarray(E, float), box)

    def _wrap_best_locate(prompts, camera='cam_head', ok=None):
        pred = (lambda _xyz: True) if ok is None else ok
        return best_locate(prompts, camera, pred)
    _value_getters = {
        'table_z': (lambda: TABLE_Z),
        'vessel_top_z': (lambda: BOT_TOP),
        'vessel_radius': (lambda: BOT_R),
        'neck_radius': (lambda: NECK_R),
        'step_count': (lambda: STEPS),
    }
    def workspace_info():
        """Return current nominal workspace geometry and live episode-local skill state."""
        return {k: g() for k, g in _value_getters.items()}
    _fn_fit_source_vessel = _wrap_fit_bottle
    _fn_fit_source_vessel.__name__ = 'fit_source_vessel'
    _fn_fit_source_vessel.__doc__ = "Fit a cylindrical vessel's base XY and radius inside a pixel box (accepts array-like 3x3 K and 4x4 E)."
    _fn_locate_best = _wrap_best_locate
    _fn_locate_best.__name__ = 'locate_best'
    _fn_locate_best.__doc__ = 'Run prompt candidates on camera and return (prompt_str, ObjectSight) for the highest-scoring reading matching ok(xyz) (ok=None accepts all).'
    _fn_pour_vessel = pour_one
    _fn_pour_vessel.__name__ = 'pour_vessel'
    _fn_pour_vessel.__doc__ = 'Grasp source bottle b=(prompt, ObjectSight), position spout over target cup c=(prompt, ObjectSight), pour smoothly, and return upright. Pass (prompt, ObjectSight) tuples from locate_best.'
    return {'queries': {'workspace_info': workspace_info, 'fit_source_vessel': _fn_fit_source_vessel, 'locate_best': _fn_locate_best}, 'actions': {'pour_vessel': _fn_pour_vessel}, 'values': _value_getters}


def _build_color_matched_pouring(robo, emit, inputs):
    print = emit
    TABLE_Z = 0.765


    BOTTLE_TOP = TABLE_Z + 0.218          # wine bottle asset height 0.218


    GRASP_Z = 0.835                       # grasp point height on the bottle body


    L = BOTTLE_TOP - GRASP_Z              # grasp point -> mouth


    SGN = {'left': -1.0, 'right': 1.0}    # the pouring arm stays on this side of the mouth (x)


    OUT = {'left': (-0.45, -0.12), 'right': (0.45, -0.12)}   # where an empty bottle is put down


    DELTA = 0.010                         # aim the mouth this far towards the arm from the bowl centre


    CARRY_Z = 0.975


    STEPS = [0]


    class Ended(Exception):
        pass


    def r3(v):
        return tuple(round(float(a), 3) for a in v)


    def mv(arm, xyz, roll=0.0, grip=0, path='line', tag='', quiet=False):
        m = robo.move_to([float(v) for v in xyz], arm=arm, gripper=grip, pitch=0.0, yaw=0.0, roll=float(roll),
                         path=path)
        STEPS[0] += m.steps_used
        if m.truncated:
            print(f'[{tag}] episode ended (step {STEPS[0]})')
            raise Ended()
        if not m.reached and not quiet:
            print(f'[{tag}] {arm} miss tgt={r3(xyz)} r={roll:.0f} fin={r3(m.final_xyz)} d={m.dist_to_target_m:.3f} '
                  f'oe={m.orientation_error_deg:.1f} roll={m.roll:.0f} ik={m.ik_error} blk={m.blocked}')
        return m


    def grip(arm, cmd):
        g = robo.set_gripper(arm, cmd)
        STEPS[0] += g.steps_used
        if g.truncated:
            print(f'[grip] episode ended (step {STEPS[0]})')
            raise Ended()
        return g


    def wait(arm, n):
        for _ in range(max(1, int(n) // 2)):
            grip(arm, robo.CLOSE)


    def proj(K, E, P):
        loc = (np.asarray(P, float) - E[:3, 3]) @ E[:3, :3]
        d = -loc[2]
        return (-K[1, 1] * loc[1] / d + K[1, 2], K[0, 0] * loc[0] / d + K[0, 2])


    def patch_rgb(im, rc, h=5):
        r, c = int(round(rc[0])), int(round(rc[1]))
        p = im[max(0, r - h):r + h + 1, max(0, c - h):c + h + 1].reshape(-1, 3).astype(float)
        return np.median(p, axis=0)


    PERMS = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]


    def identify(kind, colours, slot_xs, slot_pts, scorer, K, E, im):
        """slot index of each colour: SAM3 masks where they are unambiguous, colour statistics otherwise."""
        cols = [proj(K, E, p)[1] for p in slot_pts]
        rows = [proj(K, E, p)[0] for p in slot_pts]
        rgbs = [patch_rgb(im, proj(K, E, p)) for p in slot_pts]
        sam = {}
        for c in colours:
            try:
                s = robo.segment(f'{c} {kind}', camera='cam_head')
            except Exception as exc:  # noqa
                print(f'segment {c} {kind} failed: {exc}')
                continue
            if not s.found or s.centroid is None:
                continue
            rr, cc = s.centroid
            k = int(np.argmin([abs(cc - x) for x in cols]))
            if abs(cc - cols[k]) < 45 and abs(rr - rows[k]) < 60:
                sam[c] = (k, float(s.score or 0.0))
        # colour permutation
        best, bestp = -1e9, None
        for p in PERMS:
            sc = sum(scorer(rgbs[p[i]], colours[i]) for i in range(3))
            if sc > best:
                best, bestp = sc, p
        colour_assign = {colours[i]: bestp[i] for i in range(3)}
        slots = [v[0] for v in sam.values()]
        if len(sam) == 3 and len(set(slots)) == 3:
            assign = {c: sam[c][0] for c in colours}
            how = 'sam'
        else:
            # keep the SAM3 answers that are unique, fill the rest from the colour permutation
            assign = {}
            used = set()
            for c, (k, sc) in sorted(sam.items(), key=lambda kv: -kv[1][1]):
                if slots.count(k) == 1 and k not in used:
                    assign[c] = k
                    used.add(k)
            best, fill = -1e9, None
            for p in PERMS:
                if any(p[i] != assign[colours[i]] for i in range(3) if colours[i] in assign):
                    continue
                sc = sum(scorer(rgbs[p[i]], colours[i]) for i in range(3))
                if sc > best:
                    best, fill = sc, p
            if fill is None:
                fill = bestp
                assign = {}
            for i in range(3):
                assign[colours[i]] = fill[i]
            how = 'mixed'
        print(f'{kind}: assign={assign} via {how}; sam={ {c: v[0] for c, v in sam.items()} } colour={colour_assign} '
              f'rgb={[tuple(int(a) for a in x) for x in rgbs]}')
        return assign


    def grasp(arm, bx, by, colour):
        grip(arm, robo.OPEN)
        for attempt in range(2):
            mv(arm, (bx, -0.12, 1.02), grip=robo.OPEN, path='auto', tag='pre')
            mv(arm, (bx, by, 1.02), grip=robo.OPEN, tag='above')
            mv(arm, (bx, by, GRASP_Z), grip=robo.OPEN, tag='down')
            g = grip(arm, robo.CLOSE)
            print(f'grasp {colour} {arm} at {r3((bx, by, GRASP_Z))}: holding={g.holding} w={g.width_m}')
            if g.holding and g.width_m is not None and 0.06 < g.width_m < 0.10:
                mv(arm, (bx, by, CARRY_Z), grip=robo.CLOSE, tag='lift')
                return True
            grip(arm, robo.OPEN)
            mv(arm, (bx, by, 1.02), grip=robo.OPEN, tag='up-miss')
            try:
                s = robo.locate(f'{colour} bottle', camera='cam_head')
                print(f'relocate {colour}: {s.center_xyz} views={s.views} score={s.score}')
                if s.found and s.center_xyz is not None and abs(s.center_xyz[0] - bx) < 0.06:
                    bx, by = s.center_xyz[0], s.center_xyz[1] - 0.004
            except Exception as exc:  # noqa
                print('relocate failed', exc)
        return False


    def g_for(arm, wx, wy, theta, mz):
        """grasp point that puts the mouth at (wx + s*DELTA, wy, mz) with the bottle tipped by theta."""
        s = SGN[arm]
        t = math.radians(theta)
        return (wx + s * DELTA + s * L * math.sin(t), wy, mz - L * math.cos(t))


    POUR_WPS = [
        ('start', 0, None, 0.965, 0),
        ('t45', 45, None, 0.965, 0),
        ('t100', 100, 0.89, None, 0),
        ('t130', 130, 0.848, None, 6),
        ('t150', 150, 0.848, None, 20),
        ('t170', 170, 0.855, None, 14),
        ('b150', 150, 0.85, None, 0),
        ('b100', 100, 0.93, None, 0),
        ('up', 0, None, CARRY_Z, 0),
    ]


    def pour(arm, wx, wy, roll0):
        s = SGN[arm]
        for name, theta, mz, gz, w in POUR_WPS:
            if mz is None:
                g = (wx + s * DELTA + s * L, wy, gz)
            else:
                g = g_for(arm, wx, wy, theta, mz)
            m = mv(arm, g, roll=roll0 - s * theta, grip=robo.CLOSE, tag=name)
            if m.steps_used == 0 and not m.reached and mz is not None:
                # out of reach at this tilt: a little less tilt, or the mouth a little higher
                for dth, dz in ((-10, 0.0), (0, 0.03), (-20, 0.0), (-20, 0.03)):
                    th2 = theta + dth
                    m = mv(arm, g_for(arm, wx, wy, th2, mz + dz), roll=roll0 - s * th2, grip=robo.CLOSE,
                           tag=f'{name}-alt{th2}')
                    if m.steps_used > 0:
                        break
            if w:
                wait(arm, w)
        print(f'poured with {arm} into bowl x={wx:+.2f} (step {STEPS[0]})')


    def put_down(arm, fallback_xy):
        sx, sy = OUT[arm]
        m = mv(arm, (sx, sy, CARRY_Z), grip=robo.CLOSE, tag='to-out')
        if m.steps_used == 0:
            sx, sy = fallback_xy
            mv(arm, (sx, sy, CARRY_Z), grip=robo.CLOSE, tag='to-slot')
        mv(arm, (sx, sy, GRASP_Z + 0.008), grip=robo.CLOSE, tag='set')
        grip(arm, robo.OPEN)
        grip(arm, robo.OPEN)
        mv(arm, (sx, sy, 1.0), grip=robo.OPEN, tag='release-up')
        print(f'put down empty bottle with {arm} at {r3((sx, sy))} (step {STEPS[0]})')
    _value_getters = {
        'table_z': (lambda: TABLE_Z),
        'vessel_top_z': (lambda: BOTTLE_TOP),
        'grasp_z': (lambda: GRASP_Z),
        'carry_z': (lambda: CARRY_Z),
        'pour_waypoints': (lambda: POUR_WPS),
        'step_count': (lambda: STEPS),
    }
    def workspace_info():
        """Return current nominal workspace geometry and live episode-local skill state."""
        return {k: g() for k, g in _value_getters.items()}
    _fn_identify_labeled_vessels = identify
    _fn_identify_labeled_vessels.__name__ = 'identify_labeled_vessels'
    _fn_identify_labeled_vessels.__doc__ = 'Map each requested color name to its ordered vessel slot index.'
    _fn_grasp_vessel = grasp
    _fn_grasp_vessel.__name__ = 'grasp_vessel'
    _fn_grasp_vessel.__doc__ = 'Grasp a colored source vessel at (bx, by) with arm.'
    _fn_execute_pour = pour
    _fn_execute_pour.__name__ = 'execute_pour'
    _fn_execute_pour.__doc__ = 'Tilt a grasped vessel over target (wx, wy) to pour liquid smoothly.'
    _fn_put_down_vessel = put_down
    _fn_put_down_vessel.__name__ = 'put_down_vessel'
    _fn_put_down_vessel.__doc__ = 'Set the held source vessel back onto the tabletop.'
    return {'queries': {'workspace_info': workspace_info, 'identify_labeled_vessels': _fn_identify_labeled_vessels}, 'actions': {'grasp_vessel': _fn_grasp_vessel, 'execute_pour': _fn_execute_pour, 'put_down_vessel': _fn_put_down_vessel}, 'values': _value_getters}


def _build_granular(robo, emit, inputs):
    print = emit
    TABLE_Z = 0.765


    CUP_TOP_Z = 0.837            # cup asset: 7.2 cm tall, standing centre at z 0.801


    GRASP_Z = 0.806              # grasp point height on the cup body (a few mm above its centre)


    R_RIM = 0.0345               # rim radius (inner 3.35, outer 3.6 cm)


    H_BOT = GRASP_Z - TABLE_Z    # grasp point -> cup bottom


    R_BOT = 0.027


    VASE_TOP = 0.915             # vase tops of the five models: 0.907 .. 0.9165


    LIP_DZ = 0.013               # lip this far above VASE_TOP while the balls run out (low drop, little bounce)


    SEEN_MIN = 1500              # ball pixels that prove the balls were visible in the cup


    LIP_BACK = 0.010             # aim the lip this far short of the mouth centre (balls leave with speed)


    CAM_ABOVE = 0.17             # wrist camera height above what it looks at


    PRE_Z = 0.90


    OPEN_APPROACH = 0.86         # < 0.9: the exact (not half-turned) pose is taken; 9.6 cm between fingers


    WRIST = {'left': 'cam_left_wrist', 'right': 'cam_right_wrist'}


    OTHER = {'left': 'right', 'right': 'left'}


    STEPS = [0]


    LIMIT = [600]


    BALL_R = 0.005               # balls: 1 cm spheres, dark brown


    BALL_Z = TABLE_Z + BALL_R    # centre of a ball lying on the table


    BALL_TCP_Z = 0.7805


    BALL_OFF = BALL_TCP_Z - BALL_Z   # ball centre this far beyond the grasp point along the pointing direction


    class Ended(Exception):
        pass


    def r3(v):
        return tuple(round(float(a), 3) for a in v)


    _CHAIN = (
        ((0.0, 0.0, 0.0605), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        ((0.02, 0.0, 0.04), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
        ((-0.264, 0.0, 0.0), (3.1416, 0.0, 0.0), (0.0, 1.0, 0.0)),
        ((0.245, 0.0, -0.056), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
        ((0.06775, 0.0005, -0.0865), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        ((0.02895, 0.0, 0.0865), (-3.1416, 0.0, 0.0), (1.0, 0.0, 0.0)),
    )


    JLIM = np.array([(-3.1, 3.1), (-0.2, 3.1), (0.0, 3.1), (-1.75, 1.75), (-1.52, 1.52), (-3.1, 3.1)])


    BASES = {'left': ((-0.3, -0.45, 0.765), 1.5710982518), 'right': ((0.3, -0.45, 0.765), 1.5710982518)}


    TCP = 0.145


    TIP = 0.158


    def rx(a):
        c, s = math.cos(a), math.sin(a)
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


    def ry(a):
        c, s = math.cos(a), math.sin(a)
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


    def rz(a):
        c, s = math.cos(a), math.sin(a)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


    def axang(axis, ang):
        x, y, z = axis
        c, s, t = math.cos(ang), math.sin(ang), 1.0 - math.cos(ang)
        return np.array([[t * x * x + c, t * x * y - s * z, t * x * z + s * y],
                         [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
                         [t * x * z - s * y, t * y * z + s * x, t * z * z + c]])


    def homog(R, p):
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = p
        return T


    ORIG = [homog(rz(rpy[2]) @ ry(rpy[1]) @ rx(rpy[0]), xyz) for xyz, rpy, _ in _CHAIN]


    AXES = [np.array(ax, float) for _, _, ax in _CHAIN]


    BASE_T = {a: homog(rz(yw), p) for a, (p, yw) in BASES.items()}


    def frames(arm, q):
        T = BASE_T[arm]
        out = []
        for o, ax, ang in zip(ORIG, AXES, q):
            T = T @ o @ homog(axang(ax, float(ang)), (0.0, 0.0, 0.0))
            out.append(T)
        return out


    def orient(pitch, yaw, roll):
        return rz(math.radians(90.0 + yaw)) @ ry(math.radians(pitch)) @ rx(math.radians(roll))


    def rotvec(R):
        c = (np.trace(R) - 1.0) / 2.0
        ang = math.acos(max(-1.0, min(1.0, c)))
        if ang < 1e-9:
            return np.zeros(3)
        w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
        s = math.sin(ang)
        if s < 1e-6:
            axis = np.sqrt(np.maximum(np.diag(R) + 1.0, 0.0) / 2.0)
            axis = axis * np.sign(w + (w == 0))
            return axis / np.linalg.norm(axis) * ang
        return w / (2 * s) * ang


    def rot_err(a, b):
        c = (np.trace(a.T @ b) - 1.0) / 2.0
        return math.degrees(math.acos(max(-1.0, min(1.0, c))))


    def collides(arm, q):
        fr = frames(arm, q)
        for t in fr[1:]:
            p = t[:3, 3]
            if p[2] < TABLE_Z + 0.015 and -0.73 <= p[0] <= 0.73 and -0.63 <= p[1] <= 0.53:
                return True
        tip = fr[-1][:3, 3] + fr[-1][:3, 0] * TIP
        return bool(tip[2] < TABLE_Z + 0.002 and -0.73 <= tip[0] <= 0.73 and -0.63 <= tip[1] <= 0.53)


    def ik_solve(arm, target, seed, iters=150):
        q = np.array(seed, float)
        for _ in range(iters):
            fr = frames(arm, q)
            end = fr[-1]
            point = end[:3, 3] + end[:3, 0] * TCP
            dp = target[:3, 3] - point
            dr = rotvec(target[:3, :3] @ end[:3, :3].T)
            if np.linalg.norm(dp) < 0.0005 and math.degrees(np.linalg.norm(dr)) < 0.25:
                break
            J = np.zeros((6, 6))
            for i, (t, ax) in enumerate(zip(fr, AXES)):
                a = t[:3, :3] @ ax
                J[:3, i] = np.cross(a, point - t[:3, 3])
                J[3:, i] = a
            err = np.concatenate([dp, 0.2 * dr])
            J[3:] *= 0.2
            step = J.T @ np.linalg.solve(J @ J.T + 0.0004 * np.eye(6), err)
            n = float(np.linalg.norm(step))
            if n > 0.25:
                step *= 0.25 / n
            q = np.clip(q + step, JLIM[:, 0], JLIM[:, 1])
        end = frames(arm, q)[-1]
        pe = float(np.linalg.norm(target[:3, 3] - (end[:3, 3] + end[:3, 0] * TCP)))
        re = rot_err(target[:3, :3], end[:3, :3])
        return q, (pe <= 0.002 and re <= 1.0), collides(arm, q)


    def ik_best(arm, target, cur):
        cur = np.array(cur, float)
        seeds = [cur]
        for d in (math.pi, -math.pi):
            s = cur.copy()
            s[5] += d
            if JLIM[5, 0] <= s[5] <= JLIM[5, 1]:
                seeds.append(s)
        seeds.append(np.zeros(6))
        rng = np.random.default_rng(0)
        seeds.extend(cur + rng.normal(0.0, 0.6, size=6) for _ in range(6))
        good = []
        for s in seeds:
            q, ok, col = ik_solve(arm, target, s)
            if ok and not col:
                good.append(q)
        if not good:
            return None
        wts = np.array([2.0, 2.0, 1.5, 1.0, 1.0, 0.5])
        return min(good, key=lambda q: float(np.sum(wts * np.abs(q - cur))))


    def line_ok(arm, q0, target):
        start = frames(arm, q0)[-1]
        p0 = start[:3, 3] + start[:3, 0] * TCP
        dist = float(np.linalg.norm(target[:3, 3] - p0))
        turn = rot_err(start[:3, :3], target[:3, :3])
        n = max(1, math.ceil(dist / 0.02), math.ceil(turn / 8.0))
        q = np.array(q0, float)
        rv = rotvec(start[:3, :3].T @ target[:3, :3])
        ang = float(np.linalg.norm(rv))
        for k in range(1, n + 1):
            t = k / n
            R = start[:3, :3] @ (axang(rv / ang, ang * t) if ang > 1e-9 else np.eye(3))
            way = homog(R, p0 + (target[:3, 3] - p0) * t)
            q2, ok, col = ik_solve(arm, way, q)
            if not ok or col or float(np.max(np.abs(q2 - q))) > 0.6:
                return None
            q = q2
        return q


    def pose(xyz, pitch, yaw, roll):
        return homog(orient(pitch, yaw, roll), xyz)


    def reach(arm, q, xyz, pitch, yaw, roll, line=False):
        """joints after moving there (the library's choice), or None."""
        tgt = pose(xyz, pitch, yaw, roll)
        q1 = ik_best(arm, tgt, q)
        if q1 is None:
            return None
        if line:
            ql = line_ok(arm, q, homog(frames(arm, q1)[-1][:3, :3], xyz))
            if ql is None:
                return None
            return ql
        return q1


    def joints(arm):
        return np.array(robo.state().arm(arm).joints, float)


    def mv(arm, xyz, pitch=0.0, yaw=0.0, roll=0.0, grip=0, path='line', tag='', quiet=False):
        m = robo.move_to([float(v) for v in xyz], arm=arm, gripper=grip, pitch=float(pitch), yaw=float(yaw),
                         roll=float(roll), path=path)
        STEPS[0] += m.steps_used
        if m.truncated:
            print(f'[{tag}] episode ended (step {STEPS[0]})')
            raise Ended()
        if (not m.reached or m.blocked) and not quiet:
            print(f'[{tag}] {arm} miss tgt={r3(xyz)} p/y/r={pitch:.0f}/{yaw:.0f}/{roll:.0f} fin={r3(m.final_xyz)} '
                  f'd={m.dist_to_target_m:.3f} oe={m.orientation_error_deg:.1f} ik={m.ik_error} blk={m.blocked} '
                  f'path={m.path} n={m.steps_used}')
        return m


    def grip(arm, cmd, opening=None):
        g = robo.set_gripper(arm, cmd) if opening is None else robo.set_gripper(arm, cmd, opening=opening)
        STEPS[0] += g.steps_used
        if g.step is not None:
            STEPS[0] = max(STEPS[0], int(g.step))
        if g.step_limit:
            LIMIT[0] = int(g.step_limit)
        if g.truncated:
            print(f'[grip] episode ended (step {STEPS[0]})')
            raise Ended()
        return g


    def go_home(arm):
        for _ in range(3):
            h = robo.home(arm)
            STEPS[0] += h.steps_used
            if h.truncated:
                print(f'[home] episode ended (step {STEPS[0]})')
                raise Ended()
            if h.reached:
                return True
        print(f'[home] {arm} not reached err={h.max_joint_error_rad:.3f}')
        return False


    def cam(camera):
        m = robo.camera_meta(camera)
        return np.array(m['intrinsic_matrix'], float), np.array(m['extrinsic_matrix'], float)


    def ray(camera, row, col):
        K, E = cam(camera)
        d = np.array([(col - K[0, 2]) / K[0, 0], -(row - K[1, 2]) / K[1, 1], -1.0])
        d = E[:3, :3] @ d
        return E[:3, 3].copy(), d / np.linalg.norm(d)


    def ray_at_z(camera, row, col, z):
        o, d = ray(camera, row, col)
        if abs(d[2]) < 1e-6:
            return None
        t = (z - o[2]) / d[2]
        return o + t * d


    def project(camera, P):
        K, E = cam(camera)
        loc = (np.asarray(P, float) - E[:3, 3]) @ E[:3, :3]
        d = -loc[2]
        return -K[1, 1] * loc[1] / d + K[1, 2], K[0, 0] * loc[0] / d + K[0, 2]


    def seg_center(s):
        """(row, col, width, height) of the middle of the mask's box (falls back to the centroid)."""
        if not s.found or s.centroid is None:
            return None
        r0, c0 = s.centroid
        b = s.box
        if b is not None and len(b) == 4:
            x0, y0, x1, y1 = [float(v) for v in b]
            cands = [((y0 + y1) / 2, (x0 + x1) / 2, abs(x1 - x0), abs(y1 - y0)),
                     ((x0 + x1) / 2, (y0 + y1) / 2, abs(y1 - y0), abs(x1 - x0))]
            for rr, cc, w, h in cands:
                if abs(rr - r0) < max(25.0, h * 0.4) and abs(cc - c0) < max(25.0, w * 0.4):
                    return rr, cc, w, h
        return float(r0), float(c0), 0.0, 0.0


    VASE_PROMPTS = ('vase', 'tall vase', 'ceramic vase', 'black vase', 'white vase', 'jar', 'white bowl',
                    'striped vase')


    def find_vase(camera, cup_rc=None):
        best = None
        for p in VASE_PROMPTS[:6]:
            try:
                s = robo.segment(p, camera=camera)
            except Exception as exc:  # noqa
                print('segment failed', p, exc)
                continue
            if not s.found or s.centroid is None:
                continue
            if cup_rc is not None and math.hypot(s.centroid[0] - cup_rc[0], s.centroid[1] - cup_rc[1]) < 30:
                continue
            sc = float(s.score or 0.0)
            if best is None or sc > best[1]:
                best = (p, sc, s)
            if sc > 0.6:
                break
        return best


    def masks(im):
        im = im.astype(float)
        R, G, B = im[..., 0], im[..., 1], im[..., 2]
        wood = (R > 1.22 * G) & (R > 1.35 * B) & (R > 45)
        yellow = (R > 90) & (G > 0.8 * R) & (B < 0.6 * G)
        return R, G, B, wood, yellow


    def colour_blob_center(camera, guess_rc):
        """middle of the box of the largest not-wood, not-yellow blob near guess_rc (fingers excluded)."""
        try:
            im = robo.image(camera)
        except Exception as exc:  # noqa
            print('image failed', exc)
            return None
        R, G, B, wood, yellow = masks(im)
        cand = ~wood & ~yellow
        rr, cc = np.mgrid[0:im.shape[0], 0:im.shape[1]]
        cand &= ~((rr > 250) & ((cc < 175) | (cc > 465)))
        cand = ndimage.binary_opening(cand, iterations=2)
        lab, n = ndimage.label(cand)
        best = None
        for k in range(1, n + 1):
            m = lab == k
            a = int(m.sum())
            if a < 1500:
                continue
            m = ndimage.binary_fill_holes(m)
            m2 = ndimage.binary_opening(m, iterations=6)       # drop thin spurs (seams in the wood)
            if m2.sum() > 0.5 * m.sum():
                m = m2
            ys, xs = np.nonzero(m)
            c = (float(ys.mean()), float(xs.mean()))
            d = math.hypot(c[0] - guess_rc[0], c[1] - guess_rc[1])
            if d > 200:
                continue
            sc = a / (1.0 + (d / 120.0) ** 2)
            if best is None or sc > best[0]:
                best = (sc, c, float(xs.max() - xs.min()), float(ys.max() - ys.min()), a)
        if best is None:
            return None
        return best[1][0], best[1][1], best[2], best[3]


    def cup_region(camera):
        """pixels of the held cup in its arm's wrist camera (the cup does not move in that image)."""
        try:
            im = robo.image(camera)
        except Exception as exc:  # noqa
            print('image failed', exc)
            return None
        R, G, B, wood, yellow = masks(im)
        lab, n = ndimage.label(yellow)
        if n == 0:
            return None
        sizes = ndimage.sum(yellow, lab, range(1, n + 1))
        k = int(np.argmax(sizes)) + 1
        if sizes[k - 1] < 20000:
            return None
        return ndimage.binary_erosion(ndimage.binary_fill_holes(lab == k), iterations=4)


    def ball_pixels(camera, region):
        """dark brown (ball) pixels inside the held cup."""
        try:
            im = robo.image(camera)
        except Exception as exc:  # noqa
            print('image failed', exc)
            return -1
        R, G, B, wood, yellow = masks(im)
        ball = (R > 20) & (R < 170) & (G < 0.8 * R) & (B > 0.12 * R) & region
        return int(ball.sum())


    def table_balls(vase_xy, cup_xy):
        """small dark blobs on the table in the head image (diagnostics): world xy of each."""
        try:
            im = robo.image('cam_head').astype(float)
        except Exception:
            return []
        R, G, B = im[..., 0], im[..., 1], im[..., 2]
        dark = (R < 100) & (G < 65) & (B < 60) & (R > G)
        lab, n = ndimage.label(dark)
        out = []
        for k in range(1, n + 1):
            ys, xs = np.nonzero(lab == k)
            if not (2 <= len(ys) <= 40):
                continue
            p = ray_at_z('cam_head', float(ys.mean()), float(xs.mean()), TABLE_Z + 0.005)
            if p is None or not (-0.6 < p[0] < 0.6 and -0.30 < p[1] < 0.45):
                continue
            if math.hypot(p[0] - vase_xy[0], p[1] - vase_xy[1]) < 0.07:
                continue
            if cup_xy is not None and math.hypot(p[0] - cup_xy[0], p[1] - cup_xy[1]) < 0.05:
                continue
            if abs(p[0]) > 0.17 and p[1] < -0.12:     # robot arms and grippers at home
                continue
            out.append((round(float(p[0]), 3), round(float(p[1]), 3)))
        return out


    def view_xy(arm, x, y, z_obj, yaw=0.0):
        """put the arm's wrist camera CAM_ABOVE over (x, y, z_obj), pointing straight down (pitch 60)."""
        ux, uy = -math.sin(math.radians(yaw)), math.cos(math.radians(yaw))
        m = None
        tries = [(0.0, 0.0, d) for d in (0.0, -0.03, 0.03, -0.06, -0.09)]
        tries += [(dx, dy, d) for dy in (-0.05, -0.08) for dx in (0.0, -0.04 if x > 0 else 0.04) for d in (0.0, -0.04)]
        for dx, dy, dz in tries:
            zc = z_obj + CAM_ABOVE + dz
            tcp = (x + dx - 0.014 * ux, y + dy - 0.014 * uy, zc - 0.0775)
            m = mv(arm, tcp, pitch=60.0, yaw=yaw, roll=0.0, grip=0, path='auto', tag='view', quiet=True)
            if m.steps_used > 0 or m.reached:
                if dx or dy or dz < -0.035:
                    print(f'[view] {arm} looks from offset ({dx:+.2f}, {dy:+.2f}, {dz:+.2f})')
                return m
        print(f'[view] {arm} cannot look down at {r3((x, y))}: {m.ik_error}')
        return None


    def measure_from_above(arm, prompts, z_plane, guess_xy, z_obj, colour=True):
        camera = WRIST[arm]
        best = None
        for p in prompts:
            try:
                s = robo.segment(p, camera=camera)
            except Exception as exc:  # noqa
                print('segment failed', p, exc)
                continue
            if not s.found or s.centroid is None:
                continue
            c = seg_center(s)
            pt = ray_at_z(camera, c[0], c[1], z_plane)
            if pt is None:
                continue
            d = math.hypot(pt[0] - guess_xy[0], pt[1] - guess_xy[1])
            sc = float(s.score or 0.0)
            if d > 0.10 or max(c[2], c[3]) > 400:
                print(f'  [{camera}] {p!r} at {r3(pt)} ({d:.3f} from the guess, box {c[2]:.0f}x{c[3]:.0f}): ignored')
                continue
            if best is None or sc > best[0]:
                best = (sc, pt, c, p)
            if sc > 0.7:
                break
        K, E = cam(camera)
        if best is None and colour:
            g = project(camera, (guess_xy[0], guess_xy[1], z_obj))
            c = colour_blob_center(camera, g)
            if c is not None:
                pt = ray_at_z(camera, c[0], c[1], z_plane)
                if pt is not None and math.hypot(pt[0] - guess_xy[0], pt[1] - guess_xy[1]) < 0.10:
                    best = (0.0, pt, c, 'colour')
        if best is None:
            return None
        sc, pt, c, p = best
        print(f'  [{camera}] {p!r} score={sc:.2f} box-centre rc=({c[0]:.0f},{c[1]:.0f}) wh=({c[2]:.0f},{c[3]:.0f}) '
              f'-> xy={r3(pt[:2])}; cam at {r3(E[:3, 3])}')
        return np.array(pt[:2]), (max(c[2], c[3]) / 2.0) * (E[2, 3] - 0.80) / K[0, 0], sc


    def refine(arm, prompts, guess_xy, z_obj, z_plane, yaw=0.0, colour=True):
        xy = np.array(guess_xy, float)
        rad = None
        found = False
        for it in range(2):
            m = view_xy(arm, xy[0], xy[1], z_obj, yaw)
            if m is None:
                break
            res = measure_from_above(arm, prompts, z_plane, xy, z_obj, colour)
            if res is None:
                break
            new, rad, sc = res
            found = True
            shift = float(np.linalg.norm(new - xy))
            xy = new
            if shift < 0.012:
                break
        return (xy if found else None), rad


    LUM = np.array([0.299, 0.587, 0.114])


    def ray_passes(o, d, cx, cy, z0, z1, rad):
        """the ray o + t d comes within rad (horizontally) of the vertical segment (cx, cy, z0..z1)."""
        if abs(d[2]) < 1e-6:
            return False
        ta, tb = (z1 - o[2]) / d[2], (z0 - o[2]) / d[2]
        for t in np.linspace(min(ta, tb), max(ta, tb), 14):
            p = o + t * d
            if math.hypot(p[0] - cx, p[1] - cy) < rad:
                return True
        return False


    def head_ball_candidates(vase_xy, mouth_r, cups, quiet=False):
        """balls lying on the table: compact dark-brown blobs in the head image where the step-0 image
        (balls still in the cup, arms home as now) shows wood.  -> [(x, y, area, darkening, (row, col))]"""
        try:
            im0 = robo.image('cam_head', step=0).astype(float)
            im1 = robo.image('cam_head').astype(float)
        except Exception as exc:  # noqa
            print('head image failed', exc)
            return []
        L0, L1 = im0 @ LUM, im1 @ LUM
        R0, G0, B0 = im0[..., 0], im0[..., 1], im0[..., 2]
        R1, G1 = im1[..., 0], im1[..., 1]
        darkening = L0 - L1
        cand = (R0 > 1.15 * G0) & (R0 > 1.25 * B0) & (L0 > 50) & (darkening > 28) & (R1 > 1.15 * G1)
        lab, n = ndimage.label(cand)
        o, _ = ray('cam_head', 240, 320)
        out = []
        for k, sl in enumerate(ndimage.find_objects(lab), 1):
            if sl is None:
                continue
            hh, ww = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
            m = lab[sl] == k
            a = int(m.sum())
            if a < 3 or a > 80 or hh > 11 or ww > 11:
                continue
            change = darkening[sl][m]
            if float(change.max()) < 40:
                continue
            ys, xs = np.nonzero(m)
            r, c = sl[0].start + float(ys.mean()), sl[1].start + float(xs.mean())
            _, d = ray('cam_head', r, c)
            p = o + (BALL_Z - o[2]) / d[2] * d
            if not (-0.62 < p[0] < 0.62 and -0.36 < p[1] < 0.42):
                continue
            if ray_passes(o, d, vase_xy[0], vase_xy[1], VASE_TOP - 0.04, VASE_TOP + 0.01, mouth_r + 0.012):
                continue
            if math.hypot(p[0] - vase_xy[0], p[1] - vase_xy[1]) < 0.03:
                continue
            if any(ray_passes(o, d, q[0], q[1], TABLE_Z, CUP_TOP_Z + 0.005, 0.05) for q in cups):
                continue
            dl = float(change.mean())
            out.append((float(p[0]), float(p[1]), a, dl, (round(r), round(c))))
        merged = []
        for c in sorted(out, key=lambda v: -v[2] * v[3]):
            if all(math.hypot(c[0] - q[0], c[1] - q[1]) > 0.02 for q in merged):
                merged.append(c)
        if not quiet:
            print('table ball candidates (head): ' + (' '.join(f'({c[0]:.3f},{c[1]:.3f}) a={c[2]} dL={c[3]:.0f} rc={c[4]}'
                                                                for c in merged[:8]) or 'none'))
        return merged


    def ball_in_wrist(arm, guess_xy):
        """the ball nearest to where guess_xy projects in the wrist camera looking straight down -> (xy, info)."""
        camera = WRIST[arm]
        try:
            im = robo.image(camera).astype(float)
        except Exception as exc:  # noqa
            print('image failed', exc)
            return None
        R, G = im[..., 0], im[..., 1]
        L = im @ LUM
        g = project(camera, (guess_xy[0], guess_xy[1], BALL_Z))
        K, E = cam(camera)
        dia = K[0, 0] * 2 * BALL_R / max(0.03, E[2, 3] - BALL_Z)
        a_exp = 0.785 * dia * dia
        background = ndimage.uniform_filter(L, size=int(round(3 * dia)) | 1)
        dark = (background - L >= 20) & (R > 1.2 * G) & (R > 15)
        rr, cc = np.mgrid[0:im.shape[0], 0:im.shape[1]]
        dark &= ~((rr > 250) & ((cc < 175) | (cc > 465)))
        dark = ndimage.binary_opening(dark, iterations=1)
        lab, n = ndimage.label(dark)
        best = None
        for k, sl in enumerate(ndimage.find_objects(lab), 1):
            if sl is None:
                continue
            hh, ww = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
            m = lab[sl] == k
            a = int(m.sum())
            if a < 0.3 * a_exp or a > 2.2 * a_exp or max(hh, ww) > 1.8 * dia or max(hh, ww) > 2.2 * min(hh, ww):
                continue
            if a < 0.45 * hh * ww:
                continue
            ys, xs = np.nonzero(m)
            r, c = sl[0].start + float(ys.mean()), sl[1].start + float(xs.mean())
            dist = math.hypot(r - g[0], c - g[1])
            if dist > 140:
                continue
            if best is None or dist < best[0]:
                best = (dist, r, c, a)
        if best is None:
            print(f'  [{camera}] no ball near rc=({g[0]:.0f},{g[1]:.0f}) (expected ~{a_exp:.0f} px)')
            return None
        p = ray_at_z(camera, best[1], best[2], BALL_Z)
        print(f'  [{camera}] ball at rc=({best[1]:.0f},{best[2]:.0f}) {best[3]} px ({best[0]:.0f} px from the guess)'
              f' -> {r3(p[:2])}')
        return np.array(p[:2])


    def plan_ball_grasp(arm, q, bx, by):
        """Reachable (pitch, yaw, TCP) with the original ball-to-pad offset and line descent."""
        nat = natural_yaw(arm, bx, by)
        for pitch in (90.0, 75.0, 60.0, 45.0, 30.0):
            for yw in (nat, nat - 90.0, nat + 90.0):
                yw = (yw + 180.0) % 360.0 - 180.0
                tcp = np.array([bx, by, BALL_Z]) - BALL_OFF * orient(pitch, yw, 0.0)[:, 0]
                pre = tcp + np.array([0.0, 0.0, 0.83 - BALL_TCP_Z])
                q1 = reach(arm, q, pre, pitch, yw, 0.0)
                if q1 is None:
                    continue
                if reach(arm, q1, tcp, pitch, yw, 0.0, line=True) is not None:
                    return pitch, yw, tcp
        return None


    def plan_drop(arm, q, mx, my):
        """(pitch, yaw, tcp) holding the ball 2.4 cm above the vase top over the mouth centre, or None."""
        nat = natural_yaw(arm, mx, my)
        yaws = sorted(range(-90, 91, 15), key=lambda v: abs(v - nat))[:7]
        for pitch in (90.0, 75.0, 60.0, 45.0, 30.0):
            for yw in (yaws[:1] if pitch == 90.0 else yaws):
                dvec = orient(pitch, yw, 0.0)[:, 0]
                tcp = np.array([mx, my, VASE_TOP + 0.024]) - BALL_OFF * dvec
                q1 = reach(arm, q, tcp + np.array([0.0, 0.0, 0.03]), pitch, yw, 0.0)
                if q1 is None:
                    continue
                if reach(arm, q1, tcp, pitch, yw, 0.0, line=True) is None:
                    continue
                return pitch, float(yw), tcp
        return None


    def fetch_ball(arm, xy, vase_xy):
        """look at a ball lying on the table from above, pick with a reachable contact orientation, drop it into the mouth.
        -> 'dropped' / 'unreachable' / 'unseen' / 'missed' / 'lost' / 'nodrop'"""
        x, y = float(xy[0]), float(xy[1])
        if plan_ball_grasp(arm, joints(arm), x, y) is None:
            print(f'[ball] {arm} cannot point down at {r3((x, y))}')
            return 'unreachable'
        p = None
        for it in range(2):
            if view_xy(arm, x, y, BALL_Z) is None:
                return 'unreachable'
            p = ball_in_wrist(arm, (x, y))
            if p is None:
                return 'unseen'
            shift = math.hypot(p[0] - x, p[1] - y)
            x, y = float(p[0]), float(p[1])
            if shift < 0.015:
                break
        for attempt in range(2):
            grasp_plan = plan_ball_grasp(arm, joints(arm), x, y)
            if grasp_plan is None:
                print(f'[ball] {arm} cannot point down at the refined {r3((x, y))}')
                return 'unreachable'
            pitch, yw, tcp = grasp_plan
            pre = tcp + np.array([0.0, 0.0, 0.83 - BALL_TCP_Z])
            grip(arm, robo.CLOSE)
            grip(arm, robo.OPEN, 0.25)
            mv(arm, pre, pitch, yw, 0.0, grip=robo.KEEP, path='auto', tag='ball-pre')
            mv(arm, tcp, pitch, yw, 0.0, grip=robo.KEEP, path='line', tag='ball-down')
            g = grip(arm, robo.CLOSE)
            print(f'[ball] {arm} grasp at {r3((x, y))} yaw {yw:.0f}: holding={g.holding} w={g.width_m}')
            if g.holding and g.width_m is not None and 0.004 < g.width_m < 0.016:
                break
            grip(arm, robo.OPEN, 0.25)
            mv(arm, pre, pitch, yw, 0.0, grip=robo.KEEP, path='line', tag='ball-up-miss')
            if attempt == 1:
                return 'missed'
            grip(arm, robo.OPEN, OPEN_APPROACH)
            if view_xy(arm, x, y, BALL_Z) is None:
                return 'missed'
            p = ball_in_wrist(arm, (x, y))
            if p is None:
                return 'missed'
            x, y = float(p[0]), float(p[1])
        else:
            return 'missed'
        mv(arm, tcp + np.array([0.0, 0.0, 0.80 - BALL_TCP_Z]), pitch, yw, 0.0, grip=robo.CLOSE, path='line', tag='ball-lift')
        st = robo.state().arm(arm)
        if st.gripper < 0.025:
            print(f'[ball] lost on the lift (opening {st.gripper:.3f})')
            return 'lost'
        mv(arm, tcp + np.array([0.0, 0.0, 0.87 - BALL_TCP_Z]), pitch, yw, 0.0, grip=robo.CLOSE, path='line', tag='ball-lift2')
        plan = plan_drop(arm, joints(arm), vase_xy[0], vase_xy[1])
        if plan is None:
            print(f'[ball] {arm} cannot hold the ball over the vase')
            return 'nodrop'
        pitch, yw2, tcp = plan
        m = mv(arm, tcp + np.array([0.0, 0.0, 0.03]), pitch, yw2, 0.0, grip=robo.CLOSE, path='auto', tag='ball-over')
        m = mv(arm, tcp, pitch, yw2, 0.0, grip=robo.CLOSE, path='line', tag='ball-drop')
        st = robo.state().arm(arm)
        print(f'[ball] over the mouth at {r3(st.tcp_pos)} pitch {pitch:.0f} yaw {yw2:.0f}, opening {st.gripper:.3f}')
        grip(arm, robo.OPEN)
        mv(arm, (tcp[0], tcp[1], tcp[2] + 0.04), pitch, yw2, 0.0, grip=robo.OPEN, path='line', tag='ball-away')
        return 'dropped' if st.gripper >= 0.025 else 'lost'


    CUP_CTR_Z = 0.801            # standing cup's centre (asset box centre)


    CUP_HT = 0.036               # centre -> rim plane


    CUP_HB = 0.036               # centre -> bottom


    GRASP_PITCHES = (0.0, 15.0, 30.0)


    def natural_yaw(arm, x, y):
        bx, by = BASES[arm][0][0], BASES[arm][0][1]
        return math.degrees(math.atan2(-(x - bx), y - by))


    def corridor_clear(cx, cy, yaw, vase_xy, vase_r):
        """the gripper (rail 9 cm to either side, 7 cm behind the grasp point) and forearm miss the vase."""
        ux, uy = -math.sin(math.radians(yaw)), math.cos(math.radians(yaw))
        vx, vy = vase_xy[0] - cx, vase_xy[1] - cy
        along = -(vx * ux + vy * uy)          # distance behind the cup
        across = abs(vx * uy - vy * ux)
        if -0.04 < along < 0.12:
            return across > 0.09 + vase_r + 0.01
        if 0.12 <= along < 0.32:
            return across > 0.05 + vase_r
        return True


    def carry_z():
        return VASE_TOP + 0.016 + H_BOT + 0.01


    def plan_grasp(arm, cx, cy, q, vase_xy, vase_r):
        nat = natural_yaw(arm, cx, cy)
        cands = sorted(range(-90, 91, 10), key=lambda y: abs(y - nat))
        for pitch in GRASP_PITCHES:
            for yaw in cands:
                if not corridor_clear(cx, cy, yaw, vase_xy, vase_r):
                    continue
                q1 = reach(arm, q, (cx, cy, PRE_Z), pitch, yaw, 0)
                if q1 is None:
                    continue
                q2 = reach(arm, q1, (cx, cy, GRASP_Z), pitch, yaw, 0, line=True)
                if q2 is None:
                    continue
                q3 = reach(arm, q2, (cx, cy, carry_z()), pitch, yaw, 0, line=True)
                if q3 is None:
                    continue
                return (pitch, yaw), q3
        return None, None


    def cup_model(pitch, yaw, tcp_xyz, cup_ctr):
        """the cup's centre and up axis in the gripper frame, from the grasp pose."""
        Rg = orient(pitch, yaw, 0.0)
        return Rg.T @ (np.array(cup_ctr, float) - np.array(tcp_xyz, float)), Rg.T @ np.array([0.0, 0.0, 1.0])


    def cup_points(R, model):
        """(lip, lowest bottom point, up axis) of the held cup for gripper rotation R, relative to the tcp."""
        c_loc, a_loc = model
        a = R @ a_loc
        ctr = R @ c_loc
        n = np.array([0.0, 0.0, 1.0]) - a[2] * a
        nn = float(np.linalg.norm(n))
        n = n / nn if nn > 1e-6 else np.zeros(3)
        lip = ctr + CUP_HT * a - R_RIM * n
        blow = ctr - CUP_HB * a - R_BOT * n
        return lip, blow, a


    def roll_for_tilt(pitch, theta):
        sp2 = math.sin(math.radians(pitch)) ** 2
        cp2 = 1.0 - sp2
        c = (math.cos(math.radians(theta)) - sp2) / cp2
        return math.degrees(math.acos(max(-1.0, min(1.0, c))))


    STAGES = [(45, None, 0), (72, None, 0), (80, LIP_DZ + 0.003, 1), (85, LIP_DZ, 3), (90, LIP_DZ, 3),
              (95, LIP_DZ, 2), (102, LIP_DZ, 2), (112, LIP_DZ, 1), (125, LIP_DZ + 0.002, 1), (140, LIP_DZ + 0.004, 1)]


    def stage_points(model, pitch, mx, my, yaw, s):
        """[(tcp, roll, tilt, checks)] of every pour stage, tilting with roll sign s at this yaw."""
        out = []
        w = None
        for theta, dz, checks in STAGES:
            rho = s * roll_for_tilt(pitch, theta)
            R = orient(pitch, yaw, rho)
            lip, blow, a = cup_points(R, model)
            h = np.array([a[0], a[1]])
            if w is None:
                w = h / max(1e-6, float(np.linalg.norm(h)))
            tx, ty = mx - LIP_BACK * w[0], my - LIP_BACK * w[1]
            if dz is None:
                cz = VASE_TOP + 0.018 - blow[2]
            else:
                cz = max(VASE_TOP + dz - lip[2], VASE_TOP + 0.018 - blow[2])
            out.append(((tx - lip[0], ty - lip[1], cz), rho, theta, checks))
        # upright first, above the first tilt's place
        R0 = orient(pitch, yaw, 0.0)
        lip0, blow0, a0 = cup_points(R0, model)
        p1 = out[0][0]
        out.insert(0, ((p1[0], p1[1], max(VASE_TOP + 0.018 - blow0[2], carry_z())), 0.0, 0, 0))
        return out


    def plan_pour(arm, q, model, pitch, mx, my, yaw_g):
        cands = sorted([(y, s) for y in range(-80, 81, 10) for s in (1, -1)], key=lambda t: abs(t[0] - yaw_g))
        for yaw, s in cands:
            pts = stage_points(model, pitch, mx, my, yaw, s)
            qq = reach(arm, q, pts[0][0], pitch, yaw, 0.0, line=True)
            if qq is None:
                continue
            ok = True
            for p, rho, theta, checks in pts[1:]:
                qq = reach(arm, qq, p, pitch, yaw, rho, line=True)
                if qq is None:
                    ok = False
                    break
            if ok:
                return yaw, s, pts
        return None, None, None


    def choose(cup_xy, vase_xy, vase_r, q):
        order = ['left', 'right'] if cup_xy[0] < 0 else ['right', 'left']
        for arm in order:
            g, q_lift = plan_grasp(arm, cup_xy[0], cup_xy[1], q[arm], vase_xy, vase_r)
            if g is None:
                print(f'plan: {arm} cannot grasp the cup')
                continue
            pitch, yaw_g = g
            model = cup_model(pitch, yaw_g, (cup_xy[0], cup_xy[1], GRASP_Z), (cup_xy[0], cup_xy[1], CUP_CTR_Z))
            yaw_p, s, pts = plan_pour(arm, q_lift, model, pitch, vase_xy[0], vase_xy[1], yaw_g)
            if yaw_p is None:
                print(f'plan: {arm} grasps at pitch {pitch} yaw {yaw_g} but cannot pour')
                continue
            return arm, pitch, yaw_g, yaw_p, s
        return None


    def pour_selected(cup_xy, vase_xy, vprompt):
        cup_xy = np.asarray(cup_xy, float)
        vase_xy = np.asarray(vase_xy, float)
        cup_xy0 = cup_xy.copy()
        # 2. vase mouth from straight above: the arm on its side, else the other one
        vprompts = (vprompt,) + tuple(p for p in VASE_PROMPTS if p != vprompt)
        vase_r = 0.06
        first = 'left' if vase_xy[0] < 0 else 'right'
        for viewer in (first, OTHER[first]):
            grip(viewer, robo.OPEN, OPEN_APPROACH)
            vxy, vrad = refine(viewer, vprompts, vase_xy, VASE_TOP, 0.88)
            go_home(viewer)
            if vxy is not None:
                print(f'vase from above ({viewer}): {r3(vxy)} (head said {r3(vase_xy)}) radius ~{vrad:.3f}')
                vase_xy = vxy
                vase_r = min(0.095, max(0.04, vrad))
                break
        # 3. cup from straight above: the arm on its side, else the other one
        first = 'left' if cup_xy[0] < 0 else 'right'
        cup_viewer = None
        for viewer in (first, OTHER[first]):
            grip(viewer, robo.OPEN, OPEN_APPROACH)
            cxy, _ = refine(viewer, ('yellow cup', 'cup'), cup_xy, CUP_TOP_Z, CUP_TOP_Z, colour=False)
            if cxy is not None:
                print(f'cup from above ({viewer}): {r3(cxy)} (head said {r3(cup_xy)})')
                cup_xy = cxy
                cup_viewer = viewer
                break
            go_home(viewer)

        # 4. plan with the measured positions
        q_now = {a: joints(a) for a in ('left', 'right')}
        plan = choose(cup_xy, vase_xy, vase_r, q_now)
        if plan is None:
            print('no plan; retry with a smaller vase radius')
            plan = choose(cup_xy, vase_xy, 0.035, q_now)
        if plan is None:
            print('no plan')
            if cup_viewer is not None:
                go_home(cup_viewer)
            return
        arm, pitch, yaw_g, yaw_p, s = plan
        print(f'plan: {arm} grasps pitch {pitch} yaw {yaw_g}, pours yaw {yaw_p} roll sign {s:+d}')
        if cup_viewer is not None and cup_viewer != arm:
            go_home(cup_viewer)
            grip(arm, robo.OPEN, OPEN_APPROACH)
        elif cup_viewer is None:
            grip(arm, robo.OPEN, OPEN_APPROACH)

        # 5. grasp
        cx, cy = float(cup_xy[0]), float(cup_xy[1])
        held = False
        for attempt in range(2):
            mv(arm, (cx, cy, PRE_Z), pitch, yaw_g, 0, grip=0, path='auto', tag='pre')
            mv(arm, (cx, cy, GRASP_Z), pitch, yaw_g, 0, grip=0, path='line', tag='down')
            g = grip(arm, robo.CLOSE)
            print(f'grasp {arm} at {r3((cx, cy, GRASP_Z))} pitch {pitch} yaw {yaw_g}: holding={g.holding} w={g.width_m}')
            if g.holding and g.width_m is not None and 0.05 < g.width_m < 0.08:
                held = True
                break
            grip(arm, robo.OPEN, OPEN_APPROACH)
            mv(arm, (cx, cy, PRE_Z), pitch, yaw_g, 0, grip=0, path='line', tag='up-miss')
            c2 = robo.locate('yellow cup')
            if c2.found and c2.center_xyz is not None:
                cx, cy = c2.center_xyz[0], c2.center_xyz[1] - 0.008
        if not held:
            print('no grasp')
            go_home(arm)
            return
        st = robo.state().arm(arm)
        tcp_now = np.array(st.tcp_pos, float)
        est = np.array([cx, cy, CUP_CTR_Z])
        yax = orient(pitch, yaw_g, 0.0)[:, 1]          # closing axis: the fingers centre the cup on it
        est = est - float(np.dot(est - tcp_now, yax)) * yax
        model = cup_model(pitch, yaw_g, tcp_now, est)
        print(f'cup in hand: centre {r3(est)} tcp {r3(tcp_now)}')
        mv(arm, (cx, cy, carry_z()), pitch, yaw_g, 0, grip=robo.CLOSE, tag='lift')
        region = cup_region(WRIST[arm])
        n0 = ball_pixels(WRIST[arm], region) if region is not None else -1
        print(f'lifted, roll {robo.state().arm(arm).roll:.1f} (step {STEPS[0]}); cup region '
              f'{int(region.sum()) if region is not None else 0} px, ball px {n0}')

        # 6. pour, watching the balls leave the cup in the wrist camera
        yp, sp, pts = plan_pour(arm, joints(arm), model, pitch, vase_xy[0], vase_xy[1], yaw_g)
        if yp is None:
            print('no pour plan from here; using the first plan')
            pts = stage_points(model, pitch, vase_xy[0], vase_xy[1], yaw_p, s)
        else:
            yaw_p, s = yp, sp
        print(f'pour: yaw {yaw_p} sign {s:+d}; stages ' + ' '.join(f'{th}:{r3(p)}/{rho:.0f}' for p, rho, th, c in pts))
        p0 = pts[0][0]
        m = mv(arm, p0, pitch, yaw_p, 0, grip=robo.CLOSE, tag='carry')
        if m.steps_used == 0:
            cur = robo.state().arm(arm).tcp_pos
            mid = ((cur[0] + p0[0]) / 2, (cur[1] + p0[1]) / 2, max(cur[2], p0[2]) + 0.05)
            mv(arm, mid, pitch, yaw_p, 0, grip=robo.CLOSE, tag='carry-mid')
            mv(arm, p0, pitch, yaw_p, 0, grip=robo.CLOSE, tag='carry2')
        trace = []
        empty_run = 0
        seen = 0
        done = False
        for rep in range(2):
            for p, rho, theta, checks in pts[1:]:
                m = mv(arm, p, pitch, yaw_p, rho, grip=robo.CLOSE, tag=f't{theta}')
                if m.steps_used == 0 and not m.reached:
                    m = mv(arm, p, pitch, yaw_p, rho, grip=robo.CLOSE, path='auto', tag=f't{theta}-auto')
                if checks == 0:
                    continue
                if region is None:
                    for _ in range(checks):
                        grip(arm, robo.CLOSE)
                    continue
                for k in range(checks + 1):
                    if k > 0:
                        grip(arm, robo.CLOSE)
                    nb = ball_pixels(WRIST[arm], region)
                    trace.append((theta, nb))
                    seen = max(seen, nb)
                    empty_run = empty_run + 1 if 0 <= nb < 60 else 0
                    if empty_run >= 2 and theta >= 85 and seen >= SEEN_MIN:
                        break
                # trust "empty" only after the balls were seen in the cup; otherwise tilt all the way
                if empty_run >= 2 and theta >= 95 and seen >= SEEN_MIN:
                    done = True
                    break
            if not done and seen < SEEN_MIN and rep == 0:
                print(f'balls never seen in the cup (max {seen} px): full tilt done, pouring once more')
                continue
            if done or region is None:
                break
            print(f'balls still in the cup after the pour (trace {trace[-3:]}): pouring again')
        print(f'poured (step {STEPS[0]}); ball px by tilt: {trace}')
        # back upright, lip still over the vase until the cup is well tilted back
        for p, rho, theta, checks in reversed(pts[1:]):
            if theta in (102, 72):
                mv(arm, (p[0], p[1], p[2] + 0.02), pitch, yaw_p, rho, grip=robo.CLOSE, tag=f'back{theta}')
        mv(arm, (p0[0], p0[1], p0[2] + 0.01), pitch, yaw_p, 0, grip=robo.CLOSE, tag='upright')

        # 7. put the cup back where it stood, release, home
        mv(arm, (cx, cy, carry_z() + 0.01), pitch, yaw_g, 0, grip=robo.CLOSE, tag='back')
        mv(arm, (cx, cy, GRASP_Z + 0.004), pitch, yaw_g, 0, grip=robo.CLOSE, tag='set')
        grip(arm, robo.OPEN)
        grip(arm, robo.OPEN)
        mv(arm, (cx, cy, PRE_Z + 0.03), pitch, yaw_g, 0, grip=robo.OPEN, tag='release-up')
        print(f'cup put down (step {STEPS[0]})')
        go_home(arm)
        go_home(OTHER[arm])
        grip(OTHER[arm], robo.OPEN)          # one more action: the success check lags a step (LESSONS 192)
        print(f'homed (step {STEPS[0]} of {LIMIT[0]}): the check has not passed')
        return {'cup_xy': (cx, cy), 'vase_xy': vase_xy, 'vase_radius': vase_r, 'ball_trace': trace}
    _value_getters = {
        'table_z': (lambda: TABLE_Z),
        'cup_top_z': (lambda: CUP_TOP_Z),
        'target_vessel_top_z': (lambda: VASE_TOP),
        'target_vessel_prompts': (lambda: VASE_PROMPTS),
        'grasp_z': (lambda: GRASP_Z),
        'sphere_z': (lambda: BALL_Z),
        'sphere_tcp_z': (lambda: BALL_TCP_Z),
        'sphere_offset': (lambda: BALL_OFF),
        'sphere_radius': (lambda: BALL_R),
        'step_count': (lambda: STEPS),
    }
    def workspace_info():
        """Return current nominal workspace geometry and live episode-local skill state."""
        return {k: g() for k, g in _value_getters.items()}
    _fn_mask_center = seg_center
    _fn_mask_center.__name__ = 'mask_center'
    _fn_mask_center.__doc__ = 'Return (row, col, width, height) of a segmentation mask bounding box.'
    _fn_detect_target_vessel = find_vase
    _fn_detect_target_vessel.__name__ = 'detect_target_vessel'
    _fn_detect_target_vessel.__doc__ = 'Locate the narrow-mouth target vessel excluding source cup pixel cup_rc.'
    _fn_detect_spilled_spheres = table_balls
    _fn_detect_spilled_spheres.__name__ = 'detect_spilled_spheres'
    _fn_detect_spilled_spheres.__doc__ = 'Return world XY of small high-contrast spheres visible on the tabletop.'
    _fn_find_sphere_candidates = head_ball_candidates
    _fn_find_sphere_candidates.__name__ = 'find_sphere_candidates'
    _fn_find_sphere_candidates.__doc__ = 'Find tabletop spheres spilled outside the target vessel mouth. Returns [(x, y, area, darkening, (row, col))].'
    _fn_plan_pour_trajectory = plan_pour
    _fn_plan_pour_trajectory.__name__ = 'plan_pour_trajectory'
    _fn_plan_pour_trajectory.__doc__ = 'Verify a full collision-free tilt-and-pour trajectory with bottom clearance.'
    _fn_select_pour_plan = choose
    _fn_select_pour_plan.__name__ = 'select_pour_plan'
    _fn_select_pour_plan.__doc__ = 'Jointly select arm, grasp orientation, and full pour trajectory.'
    _fn_measure_from_above = measure_from_above
    _fn_measure_from_above.__name__ = 'measure_from_above'
    _fn_measure_from_above.__doc__ = 'Move arm above guess_xy and measure vessel XY at z_plane.'
    _fn_refine_vessel_pose = refine
    _fn_refine_vessel_pose.__name__ = 'refine_vessel_pose'
    _fn_refine_vessel_pose.__doc__ = "Refine a vessel's rim center from an overhead wrist view."
    _fn_retrieve_sphere = fetch_ball
    _fn_retrieve_sphere.__name__ = 'retrieve_sphere'
    _fn_retrieve_sphere.__doc__ = 'Inspect, pick up a spilled tabletop sphere, and drop it into the target vessel.'
    _fn_pour_granular = pour_selected
    _fn_pour_granular.__name__ = 'pour_granular'
    _fn_pour_granular.__doc__ = 'Execute joint-planned grasp and controlled granular pour from cup_xy into vase_xy.'
    return {'queries': {'workspace_info': workspace_info, 'mask_center': _fn_mask_center, 'detect_target_vessel': _fn_detect_target_vessel, 'detect_spilled_spheres': _fn_detect_spilled_spheres, 'find_sphere_candidates': _fn_find_sphere_candidates, 'plan_pour_trajectory': _fn_plan_pour_trajectory, 'select_pour_plan': _fn_select_pour_plan}, 'actions': {'measure_from_above': _fn_measure_from_above, 'refine_vessel_pose': _fn_refine_vessel_pose, 'retrieve_sphere': _fn_retrieve_sphere, 'pour_granular': _fn_pour_granular}, 'values': _value_getters}


MODES = {'vessel_pouring': _build_vessel_pouring, 'color_matched_pouring': _build_color_matched_pouring, 'granular': _build_granular}
DEFAULT_MODE = None


def open_mode(mode, robo, emit, inputs):
    selected = DEFAULT_MODE if mode is None else mode
    if selected not in MODES:
        valid = ', '.join(sorted(MODES))
        raise ValueError(f'Unknown mode {selected!r}; choose one of: {valid}')
    return MODES[selected](robo, emit, inputs)
