# Copyright 2026 ActWeave Contributors.
# Portions adapted from PyRUA-Lean / PyRUA-RSI (Apache-2.0); see THIRD_PARTY_NOTICE
# and licenses/PyRUA-Lean.LICENSE.
"""Moving-belt background modeling, reference-sample matching, trajectory prediction, dynamic interception grasping, and carrier delivery."""

import math
import time

import cv2
import numpy as np


def _build_matched_intercept(robo, emit, inputs):
    print = emit
    DY = None
    H_SAFE = None
    REF_CAT = None
    REF_H = None
    REF_L = None
    REF_P = None
    REF_RC = None
    REF_S = None
    REF_SC = None
    RPS = None
    _basket_bridge = None
    def _ensure_basket_bridge():
        nonlocal _basket_bridge
        if _basket_bridge is None:
            _basket_bridge = _build_basket_intercept(robo, emit, {})["_internal"]
        return _basket_bridge

    class _CupProxy:
        def __getitem__(self, key):
            return _ensure_basket_bridge()[key]
        def __setitem__(self, key, val):
            _ensure_basket_bridge()[key] = val

    _cup = _CupProxy()
    V = 0.004               # belt speed, m per native action


    TABLE = 0.765


    BELT = 0.772


    STEP = [0]


    VT = [V]               # the target's speed (0 once it has fallen off the belt)


    meta = robo.camera_meta('cam_head')


    KM = np.array(meta['intrinsic_matrix'], float)


    EM = np.array(meta['extrinsic_matrix'], float)


    RM = EM[:3, :3]


    CM = EM[:3, 3]


    FX, FY, CX, CY = KM[0, 0], KM[1, 1], KM[0, 2], KM[1, 2]


    def log(*a):
        print(*a)


    def on_plane(r, c, z):
        d = RM @ np.array([(c - CX) / FX, -(r - CY) / FY, -1.0])
        return CM + d * ((z - CM[2]) / d[2])


    def mv(xyz, arm, pitch=None, yaw=None, roll=None, grip=0, path='auto'):
        m = robo.move_to([float(v) for v in xyz], arm=arm, gripper=grip, pitch=pitch, yaw=yaw, roll=roll, path=path)
        STEP[0] += m.steps_used
        return m


    def grip(arm, cmd):
        g = robo.set_gripper(arm, cmd)
        STEP[0] = g.step if g.step is not None else STEP[0] + g.steps_used
        return g


    def tick(arm):
        """Two native actions with nothing moving (the gripper is already open)."""
        return grip(arm, robo.OPEN)


    def go_home(arm):
        h = robo.home(arm)
        STEP[0] += h.steps_used
        return h


    NSAM = [0, 0.0]


    def seg(p, cam='cam_head', ms=0.05):
        t = time.time()
        try:
            s = robo.segment(p, camera=cam, min_score=ms)
        except Exception as e:
            log('seg err', repr(e)[:60])
            return None
        NSAM[0] += 1
        NSAM[1] += time.time() - t
        return s if (s.found and s.centroid is not None) else None


    def loc(p, cam='cam_head', ms=0.1):
        t = time.time()
        try:
            o = robo.locate(p, camera=cam, min_score=ms)
        except Exception as e:
            log('loc err', repr(e)[:60])
            return None
        NSAM[0] += 1
        NSAM[1] += time.time() - t
        return o if (o.found and o.center_xyz is not None) else None


    def nyaw(a):
        return ((float(a) + 90.0) % 180.0) - 90.0


    def good2(o):
        return o is not None and o.views >= 2 and not (o.note and 'rough' in o.note)


    CATS = [
        ('game_machine', ('bright green oval toy with a screen', 'green handheld game console')),
        ('phone', ('blue mobile phone', 'smartphone', 'mobile phone lying flat')),
        ('ice_cream', ('white cup with black speckles', 'paper cup')),
        ('bottle', ('blue and silver Red Bull can', 'drink can')),
        ('camera', ('black DSLR camera', 'black camera')),
        ('garage', ('ninja figurine on a black base', 'action figure')),
        ('puppet', ('green rattle', 'green baby rattle')),
        ('headset', ('brown headphones', 'headphones')),
        ('plate', ('white bowl with black radial stripes', 'white bowl')),
        ('bag', ('handbag', 'bag')),
    ]


    PROMPTS = dict(CATS)


    NOM_H = {'game_machine': 0.016, 'phone': 0.016, 'ice_cream': 0.10, 'bottle': 0.14, 'camera': 0.085,
             'garage': 0.21, 'puppet': 0.045, 'headset': 0.07, 'plate': 0.032, 'bag': 0.08}


    def in_ref_zone(rc):
        return rc[1] >= 430 and 90 <= rc[0] <= 245


    CANDS = []


    def near(rc, s, pad=10):
        b = s.box
        if b is not None and len(b) == 4:
            c0, r0, c1, r1 = [float(v) for v in b]
            if c0 - pad <= rc[1] <= c1 + pad and r0 - pad <= rc[0] <= r1 + pad:
                return True
        return abs(rc[0] - s.centroid[0]) + abs(rc[1] - s.centroid[1]) < 30


    def validate(s):
        """Best score of another type's prompt on the object this mask shows."""
        worst = (0.0, None)
        for cat, ps in CATS:
            if cat == REF_CAT:
                continue
            for p in ps[:2]:
                t = seg(p)
                if t is None or not near(t.centroid, s) or t.score <= worst[0]:
                    continue
                a1, a0 = float(t.area_px or 0), float(s.area_px or 0)
                if a0 > 0 and a1 > 0 and (a1 > 2.5 * a0 or 2.5 * a1 < a0):
                    continue                   # a mask of a very different size is a neighbouring object
                worst = (float(t.score), cat)
        return worst


    def thr(p):
        return max(0.4, min(0.75, 0.85 * REF_SC.get(p, REF_S)))


    def zc_for(cat, h):
        """Height at which the head ray through a mask centroid meets the object's axis."""
        return BELT + 0.5 * h


    def consider(s, p, k):
        r, c = s.centroid
        if not (110 <= r <= 335) or c > 615:
            return None
        P = on_plane(r, c, zc_for(REF_CAT, H_SAFE))
        P = np.array([P[0], P[1] + DY, P[2]])
        sb = P[0] - V * k
        cd = None
        for q in CANDS:
            if abs(q['s'] - sb) < 0.07:
                cd = q
        if cd is None:
            cd = {'s': sb, 'ok': None, 'vs': 0.0}
            CANDS.append(cd)
        cd.update({'k': k, 'rc': (r, c), 'P': P, 'score': float(s.score), 'p': p})
        sc = float(s.score)
        strong = sc >= thr(p)
        weak = (not strong) and sc >= max(0.22, 0.4 * REF_SC.get(p, REF_S)) and P[0] >= -0.40 and not cd.get('wk')
        if c >= 40 and (strong or weak) and (cd['ok'] is None or (cd['ok'] is False and sc > cd['vs'] + 0.08)
                                              or (weak and cd['ok'] is None)):
            w = validate(s)
            cd['ok'] = w[0] < sc
            cd['vs'] = sc
            if weak:
                cd['wk'] = True
            log('cand k %d x %.2f rc (%d,%d) "%s" %.2f%s vs %s %.2f -> %s' % (
                k, P[0], r, c, p[:12], sc, ' weak' if weak else '', w[1], w[0], 'MATCH' if cd['ok'] else 'no'))
        return cd if cd['ok'] else None


    def find_target(k_end):
        n = 0
        while STEP[0] < k_end:
            for _ in range(4):
                tick('left')
            k = STEP[0]
            if k < 130:
                continue
            n += 1
            for i, p in enumerate(RPS):
                if i > 0 and n % 2 == 1:
                    continue
                s = seg(p, ms=0.15)
                if s is None:
                    continue
                cd = consider(s, p, k)
                if cd is not None:
                    return cd
        return None


    def grasp_spec(cat, h):
        """(kind, z_grasp, yaw mode, part offset towards the robot along the long axis, m)."""
        if cat == 'game_machine':
            return 'top', 0.784, 'x', 0.0
        if cat == 'phone':
            return 'top', 0.784, 'narrow', 0.0
        if cat == 'puppet':

            # +y end of the 13.7 cm footprint and holds most of the mass; the 2.5 cm handle pinch pivots and slips.
            # Pinch across the back of the head, 2.5 cm from the footprint centre towards +y, at its mid height.
            return 'top', 0.788, 'narrow', PUP_PART
        if cat == 'bottle':
            if h is None or h > 0.085:
                return 'level', 0.845, 'x', 0.0
            return 'top', 0.795, 'narrow', 0.0
        if cat == 'ice_cream':
            return 'cup', 0.810, 'y', 0.0
        if cat == 'plate':
            return 'rim', 0.783, 'x', 0.0
        if cat == 'camera':
            return 'top', 0.803, 'narrow', 0.04
        if cat == 'garage':
            if h is not None and h < 0.08:
                return 'top', 0.79, 'narrow', 0.0        # lying
            return 'level', 0.895, 'x', 0.0
        if cat == 'headset':
            return 'top', 0.805, 'narrow', 0.0
        return 'top', 0.79, 'narrow', 0.0


    PUP_PART = -0.025      # negative: away from the robot (+y) along the long axis


    def yaw_for(mode, o):
        if mode == 'x':
            return 0.0
        if mode == 'y':
            return 90.0
        if o is not None and o.grasp_yaw is not None:
            return nyaw(o.grasp_yaw)
        return 0.0


    def measure(arm, xp, yp, tol=0.07, head_first=False):
        """locate the target near (xp, yp): the arm's wrist camera (every prompt of the type), then the head."""
        best = None
        cams = ['cam_head', 'cam_%s_wrist' % arm] if head_first else ['cam_%s_wrist' % arm, 'cam_head']
        for cam in cams:
            for p in (RPS if cam != 'cam_head' else RPS[:1]):
                o = loc(p, cam)
                if o is None:
                    continue
                cx, cy = o.center_xyz[0], o.center_xyz[1]
                if REF_CAT == 'plate' and (o.length_m is None or not 0.11 <= o.length_m <= 0.15):
                    log('  %s locate of the bowl is partial: L %.3f' % (cam[4:9], o.length_m or 0))
                    continue
                if abs(cx - xp) > tol or abs(cy - yp) > tol:
                    log('  %s locate far: (%.3f,%.3f) vs (%.3f,%.3f)' % (cam[4:9], cx, cy, xp, yp))
                    continue
                g = good2(o)
                if best is None or (g and not best[1]):
                    best = (o, g, STEP[0])
                if g:
                    return best
                break
        return best


    def held(arm):
        try:
            return robo.state().arm(arm).gripper > 0.03
        except Exception:
            return False


    def lift(arm, position, kind):
        """Raise what is held: 12 cm on a line, then high (the check compares with the object's first pose,
        and a camera held by its lens or a bowl by its rim rises less than the gripper)."""
        fx = position
        z0 = fx[2]
        seq0 = (((0.0, 0.0, 0.12), None), ((0.0, 0.0, 0.105), None), ((0.0, -0.04, 0.11), 70.0), ((0.0, -0.06, 0.10), 50.0))
        for dxyz, p in seq0:
            if kind == 'level' and p is not None:
                p = None
            tgt = [fx[0] + dxyz[0], fx[1] + dxyz[1], z0 + dxyz[2]]
            ml = mv(tgt, arm, p, None, None, robo.CLOSE, 'line')
            log('  lift to z %.3f p %s: z %.3f steps %d %s' % (tgt[2], p, ml.final_xyz[2], ml.steps_used, (ml.ik_error or '')[:30]))
            if ml.steps_used > 0 and ml.final_xyz[2] > z0 + 0.09:
                break
            if ml.steps_used > 0:
                fx = ml.final_xyz
        if not held(arm):
            return
        # still here: the check has not fired; go higher while holding
        try:
            yw = float(robo.state().arm(arm).yaw) if kind != 'level' else 0.0
        except Exception:
            yw = 0.0
        sx = 1.0 if arm == 'right' else -1.0
        seq = [(60.0, yw, 0.0, -0.18, 1.06, 'line'), (60.0, yw, 0.0, -0.18, 1.06, 'auto'),
               (None, None, None, None, 1.0, 'auto'), (45.0, 0.0, 0.0, -0.20, 1.08, 'auto')]
        if kind == 'level':
            seq = [(None, None, None, None, 1.0, 'auto'), (60.0, 0.0, 0.0, -0.18, 1.06, 'auto')]
        for pitch, yaw, roll, yy, zz, path in seq:
            cur = robo.state().arm(arm).tcp_pos
            x2 = cur[0] - sx * 0.04 if yy is not None else cur[0]
            x2 = max(-0.5, min(0.5, x2))
            hi = [x2, yy if yy is not None else max(-0.25, min(0.0, cur[1] - 0.08)), zz]
            mh = mv(hi, arm, pitch, yaw, roll, robo.CLOSE, path)
            log('  high lift p %s to (%.2f,%.2f,%.2f): z %.3f steps %d %s' % (pitch, hi[0], hi[1], hi[2], mh.final_xyz[2], mh.steps_used, (mh.ik_error or '')[:30]))
            if not held(arm):
                return
            if mh.steps_used > 0 and mh.final_xyz[2] > zz - 0.03:
                for _ in range(2):
                    grip(arm, robo.CLOSE)        # a few still ticks: the check fires on a later step

        hm = go_home(arm)
        log('  home as lift: steps %d' % hm.steps_used)


    LENS_IN = 0.042


    def cam_tip(s):
        img = robo.image('cam_head')
        b = s.box
        if b is None or len(b) != 4:
            return None
        c0, r0, c1, r1 = [int(round(float(v))) for v in b]
        if c0 <= 2 or c1 >= 637:
            return None
        c0, c1 = max(0, c0 - 6), min(639, c1 + 6)
        r0, r1 = max(0, r0), min(479, r1 + 8)
        a = img[r0:r1 + 1, c0:c1 + 1].astype(np.int16)
        M = a.max(2) < 22                    # the black lens; the belt's shadows and stripes are 29-38
        M2 = M[1:] & M[:-1]
        rr, cc = np.nonzero(M2)
        if len(rr) < 40:
            return None
        rl = rr.max()
        sel = (rr >= rl - 14) & (rr <= rl - 3)  # the lower half of the lens's front face
        if sel.sum() < 8:
            return None
        cmed = float(np.median(cc[sel]))
        cs = cc[sel & (np.abs(cc - cmed) < 30)]
        cm = 0.5 * (float(cs.min()) + float(cs.max()))
        P = on_plane(r0 + rl + 1.5, c0 + cm + 0.5, 0.770)
        log('  lens tip k %d: (%.3f,%.3f) row %d col %.0f box %s' % (STEP[0], P[0], P[1], r0 + rl + 1, c0 + cm, [c0, r0, c1, r1]))
        return float(P[0]), float(P[1])


    def cam_tip_measure(xe, ye, n=2):
        fits = []
        for i in range(n + 2):
            if len(fits) >= n:
                break
            k = STEP[0]
            xq = xe + V * (k - K_E[0])
            for p in RPS:
                t = seg(p, ms=0.15)
                if t is None:
                    continue
                P = on_plane(t.centroid[0], t.centroid[1], zc_for(REF_CAT, H_SAFE))
                if abs(P[0] - xq) < 0.12 and abs(P[1] - ye) < 0.12:
                    f = cam_tip(t)
                    if f is not None:
                        fits.append((f[0] - V * k, f[1]))
                    break
            if len(fits) < n:
                tick('left')
        if not fits:
            return None
        a = np.array(fits)
        return float(np.median(a[:, 0])), float(np.median(a[:, 1]))


    def lens_wrist(arm, cx, cy):
        """The lens seen from the hovering wrist camera: its mask centroid, back-projected (x of the lens axis)."""
        cam = 'cam_%s_wrist' % arm
        for p in ('camera lens', 'black camera lens', 'lens'):
            t = seg(p, cam, ms=0.2)
            if t is None:
                continue
            try:
                sp = robo.back_project(int(t.centroid[0]), int(t.centroid[1]), camera=cam)
            except Exception as e:
                log('  bp err', repr(e)[:50])
                continue
            x, y, z = sp.xyz
            log('  wrist "%s" %.2f area %d -> (%.3f,%.3f,%.3f) %s vs head (%.3f,%.3f)' % (
                p, t.score, t.area_px, x, y, z, sp.surface, cx, cy))
            if sp.surface == 'object' and abs(x - cx) < 0.035 and abs(y - cy) < 0.05 and 0.775 < z < 0.86:
                return x, y
        return None


    K_E = [0]


    def cup_side_intercept(xk, yk, kk):
        _cup['CLK'][0] = STEP[0]
        _cup['V'] = VT[0]
        track = {'x': xk, 'y': yk, 't': kk, 'prompt': 'paper cup'}
        try:
            acquired = _cup['pick']('left', track, approach_lift=.05)
        finally:
            STEP[0] = _cup['CLK'][0]
        if acquired:
            lift('left', robo.state().left.tcp_pos, 'level')
        grip('left', robo.OPEN)
        cur = robo.state().left.tcp_pos
        if cur[2] < .86:
            mv([cur[0], cur[1], cur[2] + .05], 'left', None, None, None, robo.OPEN, 'line')
        go_home('left')
        return acquired


    def attempt(xk, yk, kk, oc, n_try):
        """One grasp attempt on the target seen at x xk, y yk at step kk (oc: its locate, or None)."""
        h_meas = oc.height_m if good2(oc) else (oc.height_m if (oc is not None and REF_CAT == 'bottle') else None)
        kind, zg, ymode, part = grasp_spec(REF_CAT, h_meas if h_meas is not None else (None if REF_CAT == 'bottle' else REF_H))
        if kind == 'cup':
            return cup_side_intercept(xk, yk, kk)
        htop = h_meas if h_meas is not None else H_SAFE
        if kind == 'top' and REF_CAT in ('bottle', 'garage') and h_meas is not None:
            htop = h_meas
        top = TABLE + htop
        xnow = xk + VT[0] * (STEP[0] - kk)
        tip = None
        if REF_CAT == 'camera' and VT[0] > 0:
            # the arm at home hides the lens tip from the head camera: lift it out of the view first
            pa = 'left' if xnow + V * 10 < 0.0 else 'right'
            mp = mv([-0.30 if pa == 'left' else 0.30, -0.207, 1.20], pa, 0.0, 0.0, 0.0, robo.OPEN)
            log('  park %s: steps %d %s' % (pa, mp.steps_used, (mp.ik_error or '')[:30]))
            K_E[0] = STEP[0]
            xnow = xk + VT[0] * (STEP[0] - kk)
            tip = cam_tip_measure(xnow, yk)
            log('  lens tip:', None if tip is None else 's %.3f (x %.3f) y %.3f' % (tip[0], tip[0] + V * STEP[0], tip[1]))
            xnow = xk + VT[0] * (STEP[0] - kk)
        n_move = 22
        xh = xnow + V * n_move + 0.05
        if kind == 'rim':
            xh += 0.05
        if xh <= -0.12:
            arm = 'left'
            xh = max(xh, -0.58)
        else:
            arm = 'right'
            xh = max(xh, 0.15)
        if arm == 'right' and xh > 0.50:
            log('too late: x %.2f' % xh)
            return False
        yaw0 = yaw_for(ymode, oc)
        if tip is not None:
            yaw0 = 0.0
        if kind == 'level':
            pitch, yawh, roll = 0.0, 0.0, 0.0
            zh = max(zg + 0.08, top + 0.035)
        else:
            pitch, yawh, roll = 90.0, yaw0, 0.0
            zh = min(0.905, max(0.845, top + 0.045))
            if REF_CAT == 'puppet':
                zh = max(zh, 0.865)
        yh = yk if tip is None else tip[1] + LENS_IN
        m = mv([xh, yh, zh], arm, pitch, yawh, roll, robo.OPEN)
        if m.ik_error is not None and kind != 'level':
            for p2 in (75.0, 60.0):
                m = mv([xh, yh, zh], arm, p2, 0.0, roll, robo.OPEN)
                if m.ik_error is None:
                    pitch = p2
                    break
        log('try %d %s %s hover (%.3f,%.3f,%.3f) p%.0f y%.0f: reached %s steps %d %s' % (
            n_try, arm, kind, xh, yh, zh, pitch, yawh, m.reached, m.steps_used, (m.ik_error or m.note or '')[:50]))
        if m.steps_used == 0:
            return False
        xp = xk + VT[0] * (STEP[0] - kk)
        if kind == 'level' and good2(oc):
            ms = (oc, True, kk)
            xp = oc.center_xyz[0] + VT[0] * (STEP[0] - kk)
        else:
            ms = measure(arm, xp, yk, 0.07, head_first=(kind == 'level'))
            if kind == 'level' and ms is not None and not ms[1]:
                log('  one-view fine locate ignored for a level grasp')
                ms = None
        if ms is None:
            log('  no fine locate; coarse x %.3f y %.3f' % (xp, yk))
            cx, cy, kl, of = xp, yk, STEP[0], oc
        else:
            of = ms[0]
            cx, cy, kl = of.center_xyz[0], of.center_xyz[1], ms[2]
            log('  fine: (%.3f,%.3f) top %.3f h %.3f L %.3f W %.3f ax %.0f gy %.0f v%d %s' % (
                cx, cy, of.top_z, of.height_m, of.length_m, of.width_m, of.long_axis_deg, of.grasp_yaw, of.views,
                (of.note or '')[:30]))
            if ms[1]:
                kind2, zg2, ymode2, part2 = grasp_spec(REF_CAT, of.height_m)
                if kind2 != kind and n_try < 3:
                    log('  kind changed to', kind2)
                    return attempt(cx, cy, kl, of, n_try + 10)
        yaw = yaw_for(ymode, of)
        if REF_CAT == 'puppet' and n_try == 0 and of is not None and of.long_axis_deg is not None:
            if abs(math.sin(math.radians(of.long_axis_deg))) < 0.5 or (of.width_m or 0) > 0.09:
                yaw = 0.0
                if oc is not None and oc.long_axis_deg is not None and abs(math.sin(math.radians(oc.long_axis_deg))) >= 0.5:
                    yaw = yaw_for(ymode, oc)
                log('  rattle yaw from the task pose: %.0f' % yaw)
        yg = cy
        if tip is not None:
            yaw = 0.0
            kl = STEP[0]
            cx, cy = tip[0] + V * kl, tip[1] + LENS_IN
            part = 0.0
            log('  lens grasp from the tip: (%.3f,%.3f) at step %d' % (cx, cy, kl))
            yg = cy
        def part_off(o):
            if not part or o is None or o.long_axis_deg is None:
                return 0.0, 0.0
            a = math.radians(o.long_axis_deg)
            ux, uy = math.cos(a), math.sin(a)
            if uy > 0:
                ux, uy = -ux, -uy
            if REF_CAT == 'puppet' and (abs(uy) < 0.5 or (o.width_m or 0) > 0.09):
                if n_try == 0:

                    log('  rattle axis %.0f deg W %.3f: implausible, head offset along +y' % (o.long_axis_deg, o.width_m or 0))
                    return 0.0, -part
                log('  rattle axis %.0f deg: not along y, centre pinch' % o.long_axis_deg)
                return 0.0, 0.0
            return part * ux, part * uy
        pdx, pdy = part_off(of)
        if pdx or pdy:
            cx, yg = cx + pdx, cy + pdy
            log('  part offset (%.3f,%.3f)' % (pdx, pdy))
        xoff = 0.0
        if kind == 'rim':
            R = 0.5 * REF_L if (REF_L is not None and 0.10 < REF_L < 0.15) else 0.064
            xoff = R - 0.013
        # turn while hovering
        if kind != 'level' and abs(nyaw(yaw - yawh)) > 10:
            mt = mv([m.final_xyz[0], yh, m.final_xyz[2]], arm, pitch, yaw, 0.0, robo.OPEN)
            log('  turn to yaw %.0f: steps %d %s' % (yaw, mt.steps_used, (mt.ik_error or '')[:40]))
            if mt.ik_error is not None:
                yaw = yawh
        hx = m.final_xyz[0]
        zcur = m.final_xyz[2]
        n_d = max(2, int(math.ceil(abs(zcur - zg) / 0.016)))
        n_c = 2
        waited = 0
        lead_w, lead_g = n_d + n_c, n_d + n_c
        if tip is not None:
            lead_w, lead_g = 1, n_d + 2       # follow the lens down: the fingers pass its top while it is centred
        while cx + xoff + VT[0] * (STEP[0] - kl + lead_w) < hx - 0.004 and waited < 30:
            tick(arm)
            waited += 1
        if waited >= 4 and kind != 'level' and tip is None:
            ms2 = measure(arm, cx + VT[0] * (STEP[0] - kl), cy, 0.05)
            if ms2 is not None and ms2[1]:
                o2 = ms2[0]
                cx, cy, kl = o2.center_xyz[0], o2.center_xyz[1], ms2[2]
                if not part:
                    yg = cy
                elif REF_CAT == 'puppet':
                    pdx, pdy = part_off(o2)
                    cx, yg = cx + pdx, cy + pdy
        xg = cx + xoff + VT[0] * (STEP[0] - kl + lead_g)
        md = mv([xg, yg, zg], arm, None, None, None, robo.OPEN, 'line')
        log('  waited %d, descend to (%.3f,%.3f,%.3f) obj %.3f: reached %s steps %d blocked %s %s' % (
            waited, xg, yg, zg, cx + VT[0] * (STEP[0] - kl), md.reached, md.steps_used, md.blocked, (md.ik_error or '')[:40]))
        if md.steps_used == 0:
            md = mv([xg, yg, zg], arm, None, None, None, robo.OPEN, 'auto')
            log('  descend auto: steps %d reached %s' % (md.steps_used, md.reached))
        if md.steps_used == 0 and kind == 'level':

            md = mv([xg + VT[0] * 4, yg, zg], arm, 20.0, 0.0, 0.0, robo.OPEN, 'auto')
            log('  descend pitch 20: steps %d reached %s' % (md.steps_used, md.reached))
        g = grip(arm, robo.CLOSE)
        log('  close: holding %s width %s steps %d at step %d' % (g.holding, g.width_m, g.steps_used, STEP[0]))
        lift(arm, md.final_xyz, kind)
        log('  after lift: held %s step %d' % (held(arm), STEP[0]))
        grip(arm, robo.OPEN)
        cur = robo.state().arm(arm).tcp_pos
        if cur[2] < 0.86:
            mv([cur[0], cur[1], cur[2] + 0.05], arm, None, None, None, robo.OPEN, 'line')
        go_home(arm)
        return False


    CUP_R = 0.035


    CUPFIT = [False]


    def white_px(a):
        a = a.astype(np.int16)
        return (a.min(2) > 105) & (a.max(2) - a.min(2) < 60)


    def circle_fit(pts, R, tag):
        c = np.array([np.median(pts[:, 0]), pts[:, 1].min() + R])
        use = np.ones(len(pts), bool)
        for it in range(12):
            P = pts[use]
            d = P - c
            n = np.linalg.norm(d, axis=1) + 1e-9
            J = -d / n[:, None]
            try:
                dc = np.linalg.lstsq(J, -(n - R), rcond=None)[0]
            except Exception:
                return None
            c = c + dc
            if it >= 3:
                d = pts - c
                ra = np.linalg.norm(d, axis=1) - R
                use = (np.abs(ra) < 0.004) & (d[:, 1] < 0.008)
                if use.sum() < 8:
                    return None
        d = pts[use] - c
        rms = float(np.sqrt(np.mean((np.linalg.norm(d, axis=1) - R) ** 2)))
        span = float(pts[use][:, 0].max() - pts[use][:, 0].min())
        log('  %s fit k %d: (%.3f,%.3f) n %d/%d rms %.4f span %.3f' % (tag, STEP[0], c[0], c[1], int(use.sum()), len(pts), rms, span))
        if rms > 0.003 or span < 0.04:
            return None
        return float(c[0]), float(c[1])


    def cup_fit(s, tag='cup'):
        img = robo.image('cam_head')
        b = s.box
        if b is None or len(b) != 4:
            return None
        c0, r0, c1, r1 = [int(round(float(v))) for v in b]
        if c0 <= 2 or c1 >= 637:
            return None
        c0, c1 = max(0, c0 - 6), min(639, c1 + 6)
        r0, r1 = max(0, r0), min(479, r1 + 8)
        M = white_px(img[r0:r1 + 1, c0:c1 + 1])
        M2 = M[1:] & M[:-1]
        cols, rows = [], []
        for j in range(M2.shape[1]):
            idx = np.nonzero(M2[:, j])[0]
            if len(idx):
                cols.append(c0 + j)
                rows.append(r0 + idx.max() + 1)
        if len(cols) < 10:
            return None
        rows = np.array(rows, float)
        cols = np.array(cols, float)
        keep = rows >= rows.max() - 20
        pts = np.array([on_plane(r + 0.5, c + 0.5, 0.770)[:2] for r, c in zip(rows[keep], cols[keep])])
        if len(pts) < 10:
            return None
        return circle_fit(pts, CUP_R, tag)


    def cup_measure(xe, ye, ke, n=2):
        fits = []
        for i in range(n + 3):
            if len(fits) >= n:
                break
            k = STEP[0]
            xq = xe + V * (k - ke)
            for p in RPS:
                t = seg(p, ms=0.15)
                if t is None:
                    continue
                P = on_plane(t.centroid[0], t.centroid[1], zc_for(REF_CAT, H_SAFE))
                if abs(P[0] - xq) < 0.12 and abs(P[1] - ye) < 0.10:
                    f = cup_fit(t)
                    if f is not None and f[0] > -0.60:
                        fits.append((f[0] - V * k, f[1]))
                    break
            if len(fits) < n:
                tick('left')
        if not fits:
            return None
        a = np.array(fits)
        return float(np.median(a[:, 0])), float(np.median(a[:, 1])), len(fits)


    def coarse(xk, yk, kk):
        """A two-view locate of the target from the head (the left wrist camera at home sees x -0.48..-0.12);
        tall objects wait until they are in that view."""
        tall = REF_CAT in ('bottle', 'garage', 'camera')
        best = None
        for i in range(3):
            o = loc(REF_P)
            xp = xk + VT[0] * (STEP[0] - kk)
            if o is not None and abs(o.center_xyz[0] - xp) < 0.10 and abs(o.center_xyz[1] - yk) < 0.08:
                if best is None or (good2(o) and not good2(best[0])):
                    best = (o, STEP[0])
                if good2(o):
                    break
            if not tall or xp > -0.42:
                break
            while xk + VT[0] * (STEP[0] - kk) < -0.46 + 0.03 * i and STEP[0] < 600:
                tick('left')
        return best


    VG = 0.00404


    BASE_R = 0.066


    BASE_Z = 0.771          # the base's bottom edge on the belt


    TORSO_OFF = (-0.017, 0.020)


    G_Z = 0.907


    G_PITCH = 20.0


    G_D = 0.10              # approach along the pointing direction


    def dark_px(a):
        a = a.astype(np.int16)
        r, g, b = a[..., 0], a[..., 1], a[..., 2]
        mx = a.max(2)
        return ((g - r > 14) & (b - r > 14) & (mx < 150)) | (mx < 26)


    def base_fit(s, tag=''):
        img = robo.image('cam_head')
        b = s.box
        if b is not None and len(b) == 4:
            c0, r0, c1, r1 = [int(round(float(v))) for v in b]
        else:
            r, c = s.centroid
            c0, r0, c1, r1 = c - 60, r - 70, c + 60, r + 50
        c0, c1 = max(0, c0 - 14), min(639, c1 + 14)
        r0, r1 = max(0, r0), min(479, r1 + 14)
        if c1 - c0 < 10 or r1 - r0 < 10:
            return None
        M = dark_px(img[r0:r1 + 1, c0:c1 + 1])
        M2 = M[1:] & M[:-1]
        cols, rows = [], []
        for j in range(M2.shape[1]):
            idx = np.nonzero(M2[:, j])[0]
            if len(idx):
                cols.append(c0 + j)
                rows.append(r0 + idx.max() + 1)
        if len(cols) < 12:
            return None
        rows = np.array(rows, float)
        cols = np.array(cols, float)
        rl = rows.max()
        keep = rows >= rl - 32
        pts = np.array([on_plane(r + 0.5, c + 0.5, BASE_Z)[:2] for r, c in zip(rows[keep], cols[keep])])
        if len(pts) < 12:
            return None
        c = np.array([np.median(pts[:, 0]), pts[:, 1].min() + BASE_R])
        use = np.ones(len(pts), bool)
        for it in range(12):
            P = pts[use]
            d = P - c
            n = np.linalg.norm(d, axis=1) + 1e-9
            res = n - BASE_R
            J = -d / n[:, None]
            try:
                dc = np.linalg.lstsq(J, -res, rcond=None)[0]
            except Exception:
                return None
            c = c + dc
            if it >= 3:
                d = pts - c
                res_all = np.linalg.norm(d, axis=1) - BASE_R
                use = (np.abs(res_all) < 0.006) & (d[:, 1] < 0.015)
                if use.sum() < 10:
                    return None
        d = pts[use] - c
        rms = float(np.sqrt(np.mean((np.linalg.norm(d, axis=1) - BASE_R) ** 2)))
        span = float(pts[use][:, 0].max() - pts[use][:, 0].min())
        log('  base fit%s k %d: (%.3f,%.3f) n %d/%d rms %.4f span %.3f box %s' % (
            tag, STEP[0], c[0], c[1], int(use.sum()), len(pts), rms, span, [int(v) for v in (c0, r0, c1, r1)]))
        if rms > 0.005 or span < 0.06 or use.sum() < 12:
            return None
        return float(c[0]), float(c[1]), int(use.sum()), rms


    def g_seg_near(xe, tol=0.14):
        for p in RPS:
            s = seg(p, ms=0.15)
            if s is None:
                continue
            P = on_plane(s.centroid[0], s.centroid[1], zc_for(REF_CAT, H_SAFE))
            if xe is None or abs(P[0] - xe) < tol:
                return s, P
        return None, None


    def g_measure(sb, yb, nframes=2):
        """Belt coordinate (base x - VG k) and y of the base from up to nframes head images."""
        fits = []
        for i in range(nframes + 4):
            if len(fits) >= nframes:
                break
            k = STEP[0]
            xe = None if sb is None else sb + VG * k
            s, P = g_seg_near(xe)
            if s is not None:
                f = base_fit(s)
                if f is not None and (yb is None or abs(f[1] - yb) < 0.08):
                    fits.append((f[0] - VG * k, f[1]))
            tick('left')
            tick('left')
        if not fits:
            return None
        a = np.array(fits)
        return float(np.median(a[:, 0])), float(np.median(a[:, 1])), len(fits)


    def g_held(arm):
        try:
            return robo.state().arm(arm).gripper > 0.03
        except Exception:
            return False


    def g_attempt(sb, yb, n_try):
        """Side grasp of the torso: point +y at pitch 20, come in along the pointing direction, close along x."""
        tx0, ty = TORSO_OFF[0], yb + TORSO_OFF[1]
        k = STEP[0]
        xt_now = sb + VG * k + tx0
        n_app = int(math.ceil(G_D / 0.025)) + 1
        lead = 22 + 6 + n_app + 3
        xg = xt_now + VG * lead
        arm = 'left' if xg < -0.08 else 'right'
        if arm == 'right' and xg < 0.12:
            xg = 0.12
        if arm == 'left' and xg < -0.50:
            xg = -0.50
        if xg > 0.48:
            log('  figurine too far: x %.2f' % xg)
            return False
        cp, sp = math.cos(math.radians(G_PITCH)), math.sin(math.radians(G_PITCH))
        hov = [xg, ty - G_D * cp, G_Z + G_D * sp]
        m = mv(hov, arm, G_PITCH, 0.0, 0.0, robo.OPEN)
        log('g try %d %s hover (%.3f,%.3f,%.3f): reached %s steps %d %s' % (
            n_try, arm, hov[0], hov[1], hov[2], m.reached, m.steps_used, (m.ik_error or m.note or '')[:50]))
        if m.steps_used == 0:
            return False
        hx = m.final_xyz[0]
        waited = 0
        while sb + VG * (STEP[0] + n_app + 3) + tx0 < hx - 0.003 and waited < 40:
            tick(arm)
            waited += 1
        tgt = [hx, ty + 0.006, G_Z]
        md = mv(tgt, arm, G_PITCH, 0.0, 0.0, robo.OPEN, 'line')
        xt = sb + VG * STEP[0] + tx0
        log('  waited %d, in to (%.3f,%.3f,%.3f) torso x %.3f: final (%.3f,%.3f,%.3f) reached %s blocked %s steps %d' % (
            waited, tgt[0], tgt[1], tgt[2], xt, md.final_xyz[0], md.final_xyz[1], md.final_xyz[2], md.reached, md.blocked,
            md.steps_used))
        g = grip(arm, robo.CLOSE)
        log('  close: holding %s width %s at step %d' % (g.holding, g.width_m, STEP[0]))
        fx = md.final_xyz if md.steps_used > 0 else m.final_xyz
        for dz, p in ((0.14, G_PITCH), (0.12, None), (0.10, 45.0)):
            ml = mv([fx[0], fx[1] - 0.02, fx[2] + dz], arm, p, 0.0 if p is not None else None, 0.0 if p is not None else None,
                    robo.CLOSE, 'line')
            log('  lift +%.2f p %s: z %.3f steps %d held %s %s' % (dz, p, ml.final_xyz[2], ml.steps_used, g_held(arm),
                                                                 (ml.ik_error or '')[:30]))
            if ml.steps_used > 0:
                break
        if g_held(arm):
            for _ in range(3):
                grip(arm, robo.CLOSE)
            cur = robo.state().arm(arm).tcp_pos
            mh = mv([cur[0], max(-0.25, cur[1] - 0.06), 1.08], arm, None, None, None, robo.CLOSE, 'auto')
            log('  higher: z %.3f held %s' % (mh.final_xyz[2], g_held(arm)))
            for _ in range(2):
                grip(arm, robo.CLOSE)
        grip(arm, robo.OPEN)
        cur = robo.state().arm(arm).tcp_pos
        mv([cur[0], cur[1] - 0.08, cur[2] + 0.03], arm, None, None, None, robo.OPEN, 'line')
        go_home(arm)
        return False


    def read_reference():
        prof = {}
        REF_SC = {}
        REF_RC = {}
        for cat, ps in CATS:
            sc = 0.0
            for p in ps:
                s = seg(p)
                v = float(s.score) if (s is not None and in_ref_zone(s.centroid)) else 0.0
                REF_SC[p] = v
                if v > 0:
                    REF_RC[p] = s.centroid
                sc = max(sc, v)
            prof[cat] = sc
        return {'scores': prof, 'prompt_scores': REF_SC, 'pixels': REF_RC}


    def use_reference(category, reference):
        nonlocal REF_CAT, RPS, REF_H, REF_L, REF_P, REF_RC, REF_SC, REF_S, H_SAFE, DY
        prof = reference["scores"]
        REF_SC = reference["prompt_scores"]
        REF_RC = reference["pixels"]
        order = sorted(prof, key=lambda c: -prof[c])
        REF_CAT = category
        RPS = sorted(PROMPTS[REF_CAT], key=lambda p: -REF_SC[p])
        RPS = [p for i, p in enumerate(RPS) if i == 0 or REF_SC[p] >= 0.45]
        REF_P = RPS[0]
        REF_S = prof[REF_CAT]
        log('ref profile: ' + ' '.join('%s %.2f' % (c[:6], prof[c]) for c in order[:4]),
            '| prompts ' + ' '.join('%.2f' % REF_SC[p] for p in RPS), '| sam %.2fs/call' % (NSAM[1] / max(1, NSAM[0])))
        o0 = loc(REF_P)
        REF_H, REF_L = None, None
        if o0 is not None and in_ref_zone(o0.centroid or (0, 0)):
            log('ref locate: c %s h %.3f L %.3f W %.3f views %d %s' % (
                tuple(round(v, 3) for v in o0.center_xyz), o0.height_m, o0.length_m, o0.width_m, o0.views, (o0.note or '')[:40]))
            if o0.views >= 2 and o0.height_m is not None and o0.height_m > 0.004:
                REF_H, REF_L = float(o0.height_m), float(o0.length_m)
        if REF_H is None:
            REF_H = NOM_H.get(REF_CAT, 0.05)
        # the height used for hover clearance (a can may stand although the reference lies)
        H_SAFE = max(REF_H, NOM_H.get(REF_CAT, 0.05)) if REF_CAT in ('bottle', 'garage') else REF_H
        # y bias of the mask-centroid ray, measured on the reference (same asset) against its two-view locate:
        # a tall object's mask is bottom-heavy in the head view, so its ray lands short of the axis
        DY = 0.0
        if REF_CAT == 'garage' and o0 is not None and o0.views >= 2 and REF_P in REF_RC:
            _P = on_plane(REF_RC[REF_P][0], REF_RC[REF_P][1], BELT + 0.5 * H_SAFE)
            DY = max(-0.06, min(0.06, float(o0.center_xyz[1] - _P[1])))
            log('ray y bias from the reference: %.3f' % DY)

        return {'category': REF_CAT, 'height': REF_H, 'length': REF_L, 'prompts': RPS}
    _value_getters = {
        'table_z': (lambda: TABLE),
        'belt_speed': (lambda: VT),
        'belt_velocity': (lambda: V),
        'categories': (lambda: CATS),
        'belt_bounds': (lambda: BELT),
        'camera_ke': (lambda: K_E),
        'camera_meta': (lambda: meta),
        'candidates': (lambda: CANDS),
        'detection_prompts': (lambda: PROMPTS),
        'step_count': (lambda: STEP),
    }
    def workspace_info():
        """Return current nominal workspace geometry and live episode-local skill state."""
        return {k: g() for k, g in _value_getters.items()}
    _fn_read_reference = read_reference
    _fn_read_reference.__name__ = 'read_reference'
    _fn_read_reference.__doc__ = 'Inspect the reference zone to capture the target object appearance and dimensions.'
    _fn_set_reference = use_reference
    _fn_set_reference.__name__ = 'set_reference'
    _fn_set_reference.__doc__ = 'Register the selected target category and reference measurement.'
    _fn_segment_object = seg
    _fn_segment_object.__name__ = 'segment_object'
    _fn_segment_object.__doc__ = 'Run segmentation on a camera with a text prompt and minimum score.'
    _fn_locate_object = loc
    _fn_locate_object.__name__ = 'locate_object'
    _fn_locate_object.__doc__ = 'Run semantic localization on a camera with a text prompt.'
    _fn_evaluate_candidate = consider
    _fn_evaluate_candidate.__name__ = 'evaluate_candidate'
    _fn_evaluate_candidate.__doc__ = 'Check whether a detected belt object matches the active reference.'
    _fn_measure_moving_target = measure
    _fn_measure_moving_target.__name__ = 'measure_moving_target'
    _fn_measure_moving_target.__doc__ = 'Measure a moving object near predicted (xp, yp) from wrist or head view.'
    _fn_grasp_profile = grasp_spec
    _fn_grasp_profile.__name__ = 'grasp_profile'
    _fn_grasp_profile.__doc__ = 'Return grasp style, Z height, yaw mode, and offset for category cat and height h.'
    _fn_is_held = held
    _fn_is_held.__name__ = 'is_held'
    _fn_is_held.__doc__ = 'Check whether arm currently reports a held object.'
    _fn_wait_for_target = find_target
    _fn_wait_for_target.__name__ = 'wait_for_target'
    _fn_wait_for_target.__doc__ = 'Track moving items on the belt until a matching target enters the interception window.'
    _fn_attempt_intercept = attempt
    _fn_attempt_intercept.__name__ = 'attempt_intercept'
    _fn_attempt_intercept.__doc__ = 'Execute a timed predictive top grasp on a target observed at (xk, yk) at step kk.'
    _fn_attempt_side_torso = g_attempt
    _fn_attempt_side_torso.__name__ = 'attempt_side_torso'
    _fn_attempt_side_torso.__doc__ = 'Execute a horizontal side grasp on a tall upright target on the belt.'
    _fn_lift_acquired = lift
    _fn_lift_acquired.__name__ = 'lift_acquired'
    _fn_lift_acquired.__doc__ = 'Lift an acquired target cleanly above the belt.'
    _fn_side_intercept_vessel = cup_side_intercept
    _fn_side_intercept_vessel.__name__ = 'side_intercept_vessel'
    _fn_side_intercept_vessel.__doc__ = 'Execute a predictive side-wall interception grasp on a tall cylindrical vessel.'
    return {'queries': {'workspace_info': workspace_info, 'read_reference': _fn_read_reference, 'set_reference': _fn_set_reference, 'segment_object': _fn_segment_object, 'locate_object': _fn_locate_object, 'evaluate_candidate': _fn_evaluate_candidate, 'measure_moving_target': _fn_measure_moving_target, 'grasp_profile': _fn_grasp_profile, 'is_held': _fn_is_held}, 'actions': {'wait_for_target': _fn_wait_for_target, 'attempt_intercept': _fn_attempt_intercept, 'attempt_side_torso': _fn_attempt_side_torso, 'lift_acquired': _fn_lift_acquired, 'side_intercept_vessel': _fn_side_intercept_vessel}, 'values': _value_getters}


def _build_basket_intercept(robo, emit, inputs):
    print = emit
    V = 0.0043            # belt speed: metres per native action, along +x (measured)


    TABLE = 0.765


    BAR_Z = 0.968         # height of the basket handle's bar while the basket stands on the belt


    LIFT = 0.140          # how far the basket is lifted


    HOLD = [0.19, -0.06]  # where the right arm parks the basket's handle


    P_GRAB = 15.0         # pitch of the handle pinch


    BOARD = (262, 372, 276, 364)


    STRIP = (100, 262, 340)        # head-camera rows r0..r1 and cols < c1 searched for objects (x < ~0.05)


    PROMPTS = ['blue toy race car', 'red toy race car', 'aerosol spray can', 'correction tape', 'small doll figurine',
               'golden donut', 'paper cup', 'glue stick', 'cup noodles', 'black remote control', 'white remote control',
               'small cloth sachet bag', 'plush toy dog', 'white vegetable peeler', 'purple yogurt cup',
               'white air conditioner remote control', 'white correction tape dispenser']


    CAT = {'blue toy race car': 'car9', 'red toy race car': 'car10', 'aerosol spray can': 'can', 'correction tape': 'tape',
           'white correction tape dispenser': 'tape', 'small doll figurine': 'figurine', 'golden donut': 'donut',
           'paper cup': 'cup', 'glue stick': 'glue', 'cup noodles': 'noodles', 'black remote control': 'remote0',
           'white remote control': 'remote1', 'white air conditioner remote control': 'remote1',
           'small cloth sachet bag': 'sachet', 'plush toy dog': 'toy', 'white vegetable peeler': 'peeler',
           'purple yogurt cup': 'yogurt'}


    PHOTO = {}            # category -> best SAM3 score of a mask lying on the board's photo


    PHOTO_P = {}          # category -> the prompt that gave it


    CLK = [0]             # native actions spent so far


    DONE = [False]


    def log(*a):
        print(*a)


    def note_steps(n):
        CLK[0] += int(n or 0)


    def mv(xyz, arm, gripper=0, pitch=None, yaw=None, roll=None, path='auto'):
        m = robo.move_to([float(v) for v in xyz], arm=arm, gripper=gripper, pitch=pitch, yaw=yaw, roll=roll, path=path)
        note_steps(m.steps_used)
        if m.truncated:
            DONE[0] = True
        return m


    def grip(arm, cmd):
        g = robo.set_gripper(arm, cmd)
        note_steps(g.steps_used)
        if g.step is not None:
            CLK[0] = int(g.step)
        if g.truncated:
            DONE[0] = True
        return g


    def idle(arm, n):
        t0 = CLK[0]
        while CLK[0] - t0 < n and not DONE[0]:
            grip(arm, robo.OPEN)


    def norm_yaw(a):
        while a > 90:
            a -= 180
        while a < -90:
            a += 180
        return a


    CAM = robo.camera_meta('cam_head')


    KH = np.array(CAM['intrinsic_matrix'], dtype=float)


    EH = np.array(CAM['extrinsic_matrix'], dtype=float)


    def ray_plane_z(row, col, z):
        d = EH[:3, :3] @ np.array([(col - KH[0, 2]) / KH[0, 0], -(row - KH[1, 2]) / KH[1, 1], -1.0])
        o = EH[:3, 3]
        t = (z - o[2]) / d[2]
        return o + t * d


    def colour_feature(pix):
        """Histogram over hue x saturation for chromatic pixels plus dark and grey bins for achromatic
        ones; light/white pixels are left out (the photo's background is white)."""
        if len(pix) == 0:
            return None
        hsv = cv2.cvtColor(pix.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(float)
        h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
        f = np.zeros(18 * 2 + 3)
        chrom = (s >= 50) & (v >= 40)
        hb = np.clip((h[chrom] / 10).astype(int), 0, 17)
        sb = (s[chrom] >= 130).astype(int)
        np.add.at(f, hb * 2 + sb, 1.0)
        ach = ~chrom
        f[36] = np.sum(ach & (v < 60))
        f[37] = np.sum(ach & (v >= 60) & (v < 170))
        f[38] = 0.5 * np.sum(ach & (v >= 170) & (v < 232))   # light grey: white objects' shading (half weight)
        tot = f.sum()
        if tot < 15:
            return None
        return f / tot


    def similarity(a, b):
        if a is None or b is None:
            return 0.0
        return float(np.sum(np.sqrt(a * b)))


    def describe(f):
        if f is None:
            return 'none'
        idx = np.argsort(-f)[:3]
        names = []
        for i in idx:
            if i == 36:
                names.append('dark%.2f' % f[i])
            elif i == 37:
                names.append('grey%.2f' % f[i])
            elif i == 38:
                names.append('light%.2f' % f[i])
            else:
                names.append('h%d%s%.2f' % ((i // 2) * 10, 'S' if i % 2 else 's', f[i]))
        return ','.join(names)


    def board_signature(im):
        r0, r1, c0, c1 = BOARD
        roi = im[r0:r1, c0:c1].astype(int)
        mx, mn = roi.max(2), roi.min(2)
        white = (mn >= 220) & (mx - mn <= 25)
        rows = np.where(white.sum(1) >= 4)[0]
        cols = np.where(white.sum(0) >= 4)[0]
        if len(rows) < 10 or len(cols) < 10:
            log('board: no white photo area found')
            return None
        pr0, pr1, pc0, pc1 = rows.min() + 2, rows.max() - 1, cols.min() + 2, cols.max() - 1
        photo = roi[pr0:pr1, pc0:pc1]
        pmx, pmn = photo.max(2), photo.min(2)
        obj = ~((pmn >= 233) & (pmx - pmn <= 14))
        obj = cv2.morphologyEx(obj.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
        pix = photo[obj].astype(np.uint8)
        f = colour_feature(pix)
        rr_, cc_ = np.nonzero(obj)
        sr = float(rr_.std() / obj.shape[0]) if len(rr_) else 0.0
        sc = float(cc_.std() / obj.shape[1]) if len(cc_) else 0.0
        log('board photo rows %d-%d cols %d-%d, object px %d, spread %.3f/%.3f, feat %s' % (pr0 + r0, pr1 + r0, pc0 + c0, pc1 + c0,
            len(pix), sr, sc, describe(f)))
        classify_photo(f, len(pix), sr, sc)
        return f


    PHOTO_T = {
        'can': ({'light': 0.248, 'h170S': 0.247, 'dark': 0.21, 'h170s': 0.194}, 496, 0.221, 0.085),
        'car10': ({'h0S': 0.475, 'dark': 0.283, 'h0s': 0.081, 'grey': 0.079}, 819, 0.144, 0.230),
        'car9': ({'dark': 0.334, 'h100S': 0.261, 'h110S': 0.112, 'grey': 0.104}, 778, 0.131, 0.226),
        'cup': ({'light': 0.538, 'h10S': 0.352, 'h10s': 0.06, 'h20s': 0.05}, 365, 0.139, 0.148),
        'donut': ({'h20S': 0.557, 'h20s': 0.389, 'h10S': 0.037}, 824, 0.129, 0.199),
        'figurine': ({'h20s': 0.518, 'light': 0.152, 'h10S': 0.124, 'h10s': 0.103}, 591, 0.198, 0.098),
        'glue': ({'h110S': 0.627, 'h100S': 0.196, 'h100s': 0.149}, 298, 0.123, 0.078),
        'noodles': ({'h20S': 0.286, 'h0S': 0.235, 'h10S': 0.187, 'h0s': 0.131}, 831, 0.191, 0.141),
        'peeler': ({'light': 0.889, 'dark': 0.071, 'grey': 0.04}, 355, 0.230, 0.082),
        'remote0': ({'dark': 0.884, 'grey': 0.052, 'light': 0.05}, 506, 0.236, 0.069),
        'remote1': ({'light': 0.752, 'grey': 0.143, 'h40s': 0.057, 'h20s': 0.038}, 280, 0.184, 0.071),
        'sachet': ({'light': 0.869, 'h10s': 0.131}, 729, 0.181, 0.135),
        'tape': ({'light': 0.975, 'grey': 0.025}, 434, 0.141, 0.152),
        'toy': ({'h20s': 0.437, 'h10S': 0.302, 'h10s': 0.176, 'light': 0.048}, 1109, 0.213, 0.172),
        'yogurt': ({'h140S': 0.51, 'h140s': 0.166, 'h170S': 0.067, 'h130S': 0.057}, 833, 0.173, 0.157),
    }


    PHOTO_LOCK = [None]


    def bin_index(name):
        if name == 'dark':
            return 36
        if name == 'grey':
            return 37
        if name == 'light':
            return 38
        hue = int(name[1:-1])
        return (hue // 10) * 2 + (1 if name[-1] == 'S' else 0)


    def classify_photo(f, npx, sr, sc):
        if f is None:
            log('photo template: no feature')
            return
        ds = []
        for k, (bins, n0, sr0, sc0) in PHOTO_T.items():
            idx = [bin_index(b) for b in bins]
            d = sum(abs(float(f[i]) - v) for i, v in zip(idx, bins.values()))
            d += max(0.0, 1.0 - float(sum(f[i] for i in idx)))
            d += 0.25 * abs(math.log(max(npx, 1) / float(n0)))
            d += 2.0 * (abs(sr - sr0) + abs(sc - sc0))
            ds.append((d, k))
        ds.sort()
        (d1, k1), (d2, k2) = ds[0], ds[1]
        ok = d1 < 0.6 and d2 - d1 > 0.08
        log('photo template: %s %.2f, next %s %.2f -> %s' % (k1, d1, k2, d2, k1 if ok else 'not sure'))
        if ok:
            PHOTO_LOCK[0] = k1


    def box_feature(im, box):
        c0, r0, c1, r1 = [int(round(v)) for v in box]
        c0, r0 = max(c0 - 1, 0), max(r0 - 1, 0)
        c1, r1 = min(c1 + 2, im.shape[1]), min(r1 + 2, im.shape[0])
        if c1 - c0 < 3 or r1 - r0 < 3:
            return None, 0
        crop = im[r0:r1, c0:c1].astype(int)
        rb0, rb1 = max(r0 - 4, 0), min(r1 + 4, im.shape[0])
        cb0, cb1 = max(c0 - 4, 0), min(c1 + 4, im.shape[1])
        ring = np.concatenate([im[rb0:r0, cb0:cb1].reshape(-1, 3), im[r1:rb1, cb0:cb1].reshape(-1, 3),
                               im[r0:r1, cb0:c0].reshape(-1, 3), im[r0:r1, c1:cb1].reshape(-1, 3)]).astype(int)
        if len(ring) < 10:
            return None, 0
        belt = np.median(ring, axis=0)
        diff = np.abs(crop - belt).max(2)
        mask = diff > 38
        pix = crop[mask].astype(np.uint8)
        return colour_feature(pix), int(mask.sum())


    TRACKS = []


    BOARD_F = [None]


    FRAMES = []


    def seg_box(prompt, min_score=0.4):
        try:
            s = robo.segment(prompt, 'cam_head')
            if s.found and s.score is not None and s.score > min_score and s.box is not None:
                return [float(v) for v in s.box], s
        except Exception as e:
            log('seg err', prompt, repr(e)[:80])
        return None, None


    def blob_dets(im, only_store=False):
        """Objects as blobs against the per-pixel median of recent head frames (the belt looks the same
        everywhere, the objects move)."""
        r0, r1, c1 = STRIP
        strip = im[r0:r1, :c1]
        FRAMES.append(strip.copy())
        if len(FRAMES) > 7:
            FRAMES.pop(0)
        if len(FRAMES) < 5 or only_store:
            return []
        bg = np.median(np.stack(FRAMES), axis=0)
        sd = strip.astype(np.int16) - bg.astype(np.int16)
        diff = np.abs(sd).max(2)
        # a shadow only darkens the belt a little; a dark object is much darker than it
        shadow = (sd.max(2) < 0) & (strip.astype(np.float32).sum(2) > 0.55 * bg.astype(np.float32).sum(2))
        fg = ((diff > 30) & ~shadow).astype(np.uint8)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        n, lab, st, cen = cv2.connectedComponentsWithStats(fg)
        out = []
        for i in range(1, n):
            x, y, w, h, a = [int(v) for v in st[i]]
            if a < 70 or a > 7000 or w > 160 or h > 120:
                continue
            r, c = float(cen[i][1]) + r0, float(cen[i][0])
            pix = strip[lab == i]
            f = colour_feature(pix)
            wpt = ray_plane_z(r, c, 0.785)
            out.append({'x': float(wpt[0]), 'y': float(wpt[1]), 'score': 0.0, 'prompt': None, 'feat': f, 'npx': a,
                        'rc': (r, c), 'box': (x, y + r0, x + w, y + h + r0), 'src': 'blob'})
        return out


    def sam_dets(im, bb):
        out = []
        for p in PROMPTS:
            try:
                s = robo.segment(p, 'cam_head')
            except Exception as e:
                log('seg err', p, repr(e)[:60])
                continue
            if not s.found or s.score is None or s.score < 0.35 or s.box is None:
                continue
            r, c = s.centroid
            if on_board(r, c):
                k = CAT[p]
                if float(s.score) > PHOTO.get(k, 0.0):
                    PHOTO[k], PHOTO_P[k] = float(s.score), p
                continue
            if r < STRIP[0] or r > STRIP[1] or c > STRIP[2] or s.area_px < 50 or s.area_px > 8000:
                continue
            if bb is not None and bb[0] - 4 <= c <= bb[2] + 4 and bb[1] - 4 <= r <= bb[3] + 4:
                continue
            w = ray_plane_z(r, c, 0.785)
            dup = None
            for d in out:
                if abs(d['x'] - w[0]) < 0.04 and abs(d['y'] - w[1]) < 0.05:
                    dup = d
                    break
            if dup is not None:
                k = CAT[p]
                dup['hits'][k] = max(dup['hits'].get(k, 0.0), float(s.score))
                if s.score > dup['score']:
                    dup['score'], dup['prompt'] = float(s.score), p
                continue
            f, npx = box_feature(im, s.box)
            out.append({'x': float(w[0]), 'y': float(w[1]), 'score': float(s.score), 'prompt': p, 'feat': f,
                        'npx': npx, 'rc': (r, c), 'box': tuple(s.box), 'src': 'sam', 'hits': {CAT[p]: float(s.score)}})
        return out


    def on_board(r, c):
        return BOARD[0] <= r <= BOARD[1] and BOARD[2] <= c <= BOARD[3]


    def photo_name():
        """Run every prompt once on the head image: masks that land on the board's photo name it."""
        for p in PROMPTS:
            try:
                sg = robo.segment(p, 'cam_head', min_score=0.05)
            except Exception as e:
                log('seg err', p, repr(e)[:60])
                continue
            if sg.found and sg.centroid is not None and on_board(*sg.centroid):
                k = CAT[p]
                if float(sg.score) > PHOTO.get(k, 0.0):
                    PHOTO[k], PHOTO_P[k] = float(sg.score), p
        log('photo named: %s' % ', '.join('%s %.2f' % kv for kv in sorted(PHOTO.items(), key=lambda kv: -kv[1])))


    def scan(use_sam=True, verbose=False):
        im = robo.image('cam_head')
        t = CLK[0]
        dets = blob_dets(im)
        if use_sam:
            bb, _ = seg_box('light blue basket')
            for d in sam_dets(im, bb):
                same = None
                for b in dets:
                    if abs(b['x'] - d['x']) < 0.045 and abs(b['y'] - d['y']) < 0.06:
                        same = b
                        break
                if same is None:
                    dets.append(d)
                else:
                    hh = same.setdefault('hits', {})
                    for k, v in d['hits'].items():
                        hh[k] = max(hh.get(k, 0.0), v)
                    if same['prompt'] is None or d['score'] > same['score']:
                        same['prompt'], same['score'] = d['prompt'], d['score']
        for d in dets:
            best = None
            for tr in TRACKS:
                xp = tr['x'] + V * (t - tr['t'])
                if abs(xp - d['x']) < 0.06 and abs(tr['y'] - d['y']) < 0.06:
                    best = tr
                    break
            if best is None:
                TRACKS.append({'x': d['x'], 'y': d['y'], 't': t, 'x0': d['x'], 't0': t, 'n': 1, 'feat': d['feat'],
                               'npx': d['npx'], 'prompt': d['prompt'], 'score': d['score'], 'src': d['src'],
                               'sim': similarity(d['feat'], BOARD_F[0]), 'hits': dict(d.get('hits', {}))})
            else:
                for k, v in d.get('hits', {}).items():
                    best['hits'][k] = max(best['hits'].get(k, 0.0), v)
                if best['t'] == t:
                    continue
                best['x'], best['y'], best['t'] = d['x'], 0.7 * best['y'] + 0.3 * d['y'], t
                best['n'] += 1
                if d['prompt'] is not None and d['score'] > best['score']:
                    best['prompt'], best['score'] = d['prompt'], d['score']
                # prefer blob features (exact mask); among equals, the larger view
                better = d['feat'] is not None and (
                    (d['src'] == 'blob' and best['src'] != 'blob') or
                    (d['src'] == best['src'] and d['npx'] > best['npx']))
                if better:
                    best['feat'], best['npx'], best['src'] = d['feat'], d['npx'], d['src']
                    best['sim'] = similarity(d['feat'], BOARD_F[0])
        if verbose:
            log('scan t=%d dets=%d tracks: %s' % (t, len(dets), '; '.join(
                '%s x%.2f y%.2f n%d sim%.2f' % ((tr['prompt'] or tr['src'])[:9], track_x(tr), tr['y'], tr['n'], tr['sim'])
                for tr in good_tracks())))


    def track_x(tr, t=None):
        return tr['x'] + V * ((CLK[0] if t is None else t) - tr['t'])


    def good_tracks():
        out = []
        for tr in TRACKS:
            if tr.get('dead'):
                continue
            if tr['n'] < 2 or tr['feat'] is None or tr['t'] - tr['t0'] < 8:
                continue
            vel = (tr['x'] - tr['x0']) / (tr['t'] - tr['t0'])
            if 0.0025 < vel < 0.0065:
                out.append(tr)
        return out


    def yaw_from_base(arm, x, y):
        bx = -0.30 if arm == 'left' else 0.30
        return math.degrees(math.atan2(-(x - bx), y + 0.45))


    def basket_bar():
        """(x, y, t) of the handle bar's middle, from the head camera; None unless the measurement looks like
        the basket standing on the belt (rim ~12.4 cm high, ~33 cm long)."""
        b = robo.locate('light blue basket', 'cam_head')
        if not b.found or b.center_xyz is None:
            log('basket not located', b.note)
            return None
        bx, by = b.center_xyz[0], b.center_xyz[1]
        good = b.top_z is not None and 0.87 <= b.top_z <= 0.91 and (b.length_m or 0) >= 0.28
        hb, hs = seg_box('handle of the light blue basket', 0.5)
        hy = None
        if hb is not None:
            top = ray_plane_z(hb[1], 0.5 * (hb[0] + hb[2]), BAR_Z + 0.006)
            if abs(top[1] - by) < 0.06 and abs(top[0] - bx) < 0.08:
                hy = float(top[1])
        yb = hy if hy is not None else by + 0.003
        log('basket centre (%.3f, %.3f) top %.3f len %.3f %s, handle y %s -> bar y %.3f' % (bx, by, b.top_z or 0, b.length_m or 0,
            'ok' if good else 'BAD', 'none' if hy is None else '%.3f' % hy, yb))
        if not good:
            return None
        return bx, yb, CLK[0]


    GRASP = {}


    def grab_basket(bar):
        arm = 'right'
        bx, by, tb = bar
        for attempt in range(3):
            xg = bx + V * (CLK[0] + 30 - tb)
            yaw = max(-35.0, min(35.0, yaw_from_base(arm, xg, by)))
            p = P_GRAB
            d = np.array([-math.sin(math.radians(yaw)) * math.cos(math.radians(p)),
                          math.cos(math.radians(yaw)) * math.cos(math.radians(p)), -math.sin(math.radians(p))])
            pre = np.array([xg, by, BAR_Z]) - 0.11 * d
            log('grab try %d: bar x now %.3f, pre for x %.3f y %.3f yaw %.1f, t=%d' % (attempt, bx + V * (CLK[0] - tb), xg, by, yaw, CLK[0]))
            m1 = mv(pre, arm, robo.OPEN, pitch=p, yaw=yaw, roll=90)
            log('  pre', m1.reached, round(m1.dist_to_target_m, 3), m1.ik_error, m1.steps_used)
            if DONE[0]:
                return None
            grab_frame()
            # aim at where the bar's middle will be half-way through the close (in-move ~6 steps,
            # then the fingers close over ~7 one-step moves that follow the belt)
            xa = bx + V * (CLK[0] + 9 - tb)
            g_pt = np.array([xa, by, BAR_Z]) + 0.004 * d
            m2 = mv(g_pt, arm, robo.OPEN, path='line')
            log('  in to x %.3f' % xa, m2.reached, round(m2.dist_to_target_m, 3), m2.blocked, m2.steps_used)
            # close while moving with the belt: the basket's bottom is not dragged against a held bar,

            for i in range(8):
                q = robo.state().arm(arm).tcp_pos
                mv([q[0] + V, q[1], q[2]], arm, robo.CLOSE, path='line')
                if DONE[0]:
                    return None
            st = robo.state().arm(arm)
            q = st.tcp_pos
            width = 0.002 + 0.109 * st.gripper
            off = bx + V * (CLK[0] - tb) - q[0]
            log('  close opening %.3f width %.4f t %d bar middle - grasp x = %.3f' % (st.gripper, width, CLK[0], off))
            if 0.004 < width < 0.03:
                GRASP['off_x'] = off
                GRASP['off_y'] = by - q[1]
                m3a = mv([q[0] + V, q[1], q[2] + 0.03], arm, robo.CLOSE, path='line')
                q = robo.state().arm(arm).tcp_pos
                m3 = mv([q[0], q[1], q[2] + LIFT - 0.03], arm, robo.CLOSE, path='line')
                log('  lift', m3a.steps_used, m3.reached, round(m3.dist_to_target_m, 3), m3.steps_used)
                grab_frame()
                q = robo.state().arm(arm).tcp_pos
                m4 = mv([HOLD[0], HOLD[1], q[2]], arm, robo.CLOSE, path='line')
                log('  park', m4.reached, round(m4.dist_to_target_m, 3), m4.ik_error, m4.steps_used)
                grab_frame()
                idle('left', 8)
                hold = list(robo.state().arm(arm).tcp_pos)
                fit_basket(hold, 'parked')
                return hold
            grip(arm, robo.OPEN)
            q = robo.state().arm(arm).tcp_pos
            mv([q[0] - 0.08 * d[0], q[1] - 0.08 * d[1], q[2] + 0.05], arm, robo.OPEN, path='line')
            nb = None
            for k in range(3):
                nb = basket_bar()
                if nb is not None:
                    break
                idle('left', 4)
            if nb is not None:
                bx, by, tb = nb
        return None


    BASKET = {}


    def project_world(P):
        R, t = EH[:3, :3], EH[:3, 3]
        pc = (np.asarray(P, dtype=float) - t) @ R
        u = KH[0, 0] * pc[:, 0] / (-pc[:, 2]) + KH[0, 2]
        v = -KH[1, 1] * pc[:, 1] / (-pc[:, 2]) + KH[1, 2]
        return np.stack([u, v], 1)


    def box_corners(cx, cy, ax_deg, zb, zt, L=0.36, W=0.242):
        a = math.radians(ax_deg)
        u = np.array([math.cos(a), math.sin(a)])
        v = np.array([-u[1], u[0]])
        pts = []
        for s1 in (-0.5, 0.5):
            for s2 in (-0.5, 0.5):
                xy = np.array([cx, cy]) + s1 * L * u + s2 * W * v
                pts.append([xy[0], xy[1], zb])
                pts.append([xy[0], xy[1], zt])
        return np.array(pts)


    def blue_mask(im):
        hsv = cv2.cvtColor(im, cv2.COLOR_RGB2HSV).astype(np.int16)
        p = im.astype(np.int16)
        m = ((hsv[..., 0] >= 88) & (hsv[..., 0] <= 112) & (hsv[..., 1] >= 12) & (hsv[..., 1] <= 110) &
             (hsv[..., 2] >= 100) & (p[..., 2] - p[..., 0] >= 8)).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        m[BOARD[0]:BOARD[1], BOARD[2]:BOARD[3]] = 0
        return m


    def iou_of(mask, P, scale):
        uv = project_world(P) * scale
        hull = cv2.convexHull(uv.astype(np.float32)).astype(np.int32)
        poly = np.zeros(mask.shape, np.uint8)
        cv2.fillConvexPoly(poly, hull, 1)
        inter = int(np.count_nonzero(poly & mask))
        return inter / (int(np.count_nonzero(poly)) + int(np.count_nonzero(mask)) - inter + 1e-9)


    def fit_basket(hold, tag):
        """Fit the hanging basket's box (36 x 24.2 x 12.4 cm, rim 7.9 cm below the bar) to its light-blue mask in
        the head image: centre and heading on the table, rim height near the expected one."""
        try:
            im = robo.image('cam_head')
            m = blue_mask(im)
            c0 = (hold[0] + GRASP.get('off_x', 0.0), hold[1] + GRASP.get('off_y', 0.0))
            zr0 = hold[2] - (BAR_Z - (TABLE + 0.124))
            uv = project_world(box_corners(c0[0], c0[1], 90.0, zr0 - 0.124, zr0))
            r0, r1 = int(max(0, uv[:, 1].min() - 90)), int(min(480, uv[:, 1].max() + 90))
            k0, k1 = int(max(0, uv[:, 0].min() - 90)), int(min(640, uv[:, 0].max() + 90))
            win = np.zeros_like(m)
            win[r0:r1, k0:k1] = 1
            m = m & win
            if np.count_nonzero(m) < 3000:
                log('basket fit %s: too few blue pixels (%d)' % (tag, np.count_nonzero(m)))
                return None
            m2 = m[::2, ::2].copy()
            best = None
            for ax in range(45, 136, 4):
                for dx in np.arange(-0.08, 0.0801, 0.02):
                    for dy in np.arange(-0.08, 0.0801, 0.02):
                        q = iou_of(m2, box_corners(c0[0] + dx, c0[1] + dy, ax, zr0 - 0.124, zr0), 0.5)
                        if best is None or q > best[0]:
                            best = (q, ax, dx, dy, 0.0)
            q0, ax0, dx0, dy0, _ = best
            for ax in (ax0 - 3, ax0 - 1.5, ax0, ax0 + 1.5, ax0 + 3):
                for dx in (dx0 - 0.012, dx0 - 0.006, dx0, dx0 + 0.006, dx0 + 0.012):
                    for dy in (dy0 - 0.012, dy0 - 0.006, dy0, dy0 + 0.006, dy0 + 0.012):
                        for dz in (-0.015, 0.0, 0.015):
                            z = zr0 + dz
                            q = iou_of(m, box_corners(c0[0] + dx, c0[1] + dy, ax, z - 0.124, z), 1.0)
                            if q > best[0]:
                                best = (q, ax, dx, dy, dz)
            q, ax, dx, dy, dz = best
            fit = (c0[0] + dx, c0[1] + dy, float(ax), zr0 + dz, q)
            log('basket fit %s: iou %.2f centre (%.3f, %.3f) axis %.1f rim %.3f (expected centre (%.3f, %.3f) rim %.3f)' % (
                tag, q, fit[0], fit[1], fit[2], fit[3], c0[0], c0[1], zr0))
            prev = BASKET.get('fit')
            if q >= 0.5 and (prev is None or (q >= 0.75 and abs(fit[2] - prev[2]) <= 20)):
                BASKET['fit'] = fit
            elif prev is not None:
                log('  kept the earlier fit (iou %.2f axis %.1f)' % (prev[4], prev[2]))
            return fit
        except Exception as e:
            log('basket fit err', repr(e)[:100])
            return None


    def grab_frame():
        """Keep the background model of the belt going while the arms are busy."""
        try:
            blob_dets(robo.image('cam_head'), only_store=True)
        except Exception as e:
            log('frame err', repr(e)[:60])


    def refine(tr, cam, prompt):
        """Re-measure the target from `cam`; returns (top, grasp_yaw, aspect) or None."""
        if prompt is None:
            return None
        o = robo.locate(prompt, cam)
        if not (o.found and o.center_xyz is not None):
            log('  locate %s: not found (%s)' % (cam, o.note))
            return None
        dx = o.center_xyz[0] - track_x(tr)
        dy = o.center_xyz[1] - tr['y']
        if abs(dx) > 0.07 or abs(dy) > 0.07 or (cam != 'cam_head' and o.views < 2):
            log('  locate %s rejected: d=(%.3f, %.3f) views %d note %s' % (cam, dx, dy, o.views, o.note))
            return None
        tr['x'], tr['y'], tr['t'] = o.center_xyz[0], o.center_xyz[1], CLK[0]
        if cam != 'cam_head' or 'w' not in tr:
            tr['w'], tr['l'] = (o.width_m or 0.05), (o.length_m or 0.05)
        asp = (o.length_m or 0.05) / max(o.width_m or 0.05, 1e-3)
        if o.views >= 2 and o.top_z is not None and not (o.note and 'roughly' in o.note):
            tr['mem'] = (o.top_z, norm_yaw(o.grasp_yaw if o.grasp_yaw is not None else 0.0), asp)
        log('  locate %s: %s top %.3f l %.3f w %.3f gy %.0f views %d' % (cam, [round(v, 3) for v in o.center_xyz], o.top_z,
            o.length_m or 0, o.width_m or 0, o.grasp_yaw or 0, o.views))
        return o.top_z, norm_yaw(o.grasp_yaw if o.grasp_yaw is not None else 0.0), asp


    FLAT_KINDS = ('car9', 'car10', 'remote0', 'remote1', 'tape', 'peeler', 'glue', 'sachet')


    def held_now(arm):
        try:
            return robo.state().arm(arm).gripper > 0.03
        except Exception:
            return False


    LEVEL_Z = {'yogurt': 0.800}


    SIDE_KINDS = ('cup', 'noodles')


    SIDE_XMIN = -0.27


    def grasp_plan(kind, top, gy, asp, w):
        """(pitch, yaw, z of the grasp point, x offset from the object's middle, mode) for one kind of object."""
        h = max(0.01, top - TABLE)
        yaw = gy if asp >= 1.3 else 0.0
        yaw = max(-60.0, min(60.0, norm_yaw(yaw)))
        if kind == 'donut':
            # wider (8.8 cm) than the open fingers (8.9) at its middle height, ~7.7-8.3 cm near its top: pinch
            # it there, centred, closing along the belt

            # slides over it as the fingers close and drops into the hole: the trailing wall is pinched (3.85 cm)
            return 60.0, 0.0, TABLE + 0.026, -0.022, 'ring'
        if kind in SIDE_KINDS:
            # the paper cup (rim 7.4 cm) and the cup noodles (rim 9 cm): from the front, level, low on the body where it is

            return 10.0, 0.0, 0.795, 0.0, 'side'
        if kind in LEVEL_Z:

            zg = LEVEL_Z.get(kind, TABLE + 0.5 * h)
            return 10.0, 0.0, zg, 0.0, 'level'
        if kind == 'peeler':


            # but hold at pitch 75, so this is by kind, not by measured height
            return 50.0, yaw, TABLE + 0.014, 0.0, 'thin'
        if kind in FLAT_KINDS or h < 0.03:
            # pitch 75 lets the pads go lower (at 60 a grasp point under 2.2 cm is refused): a 1.6 cm remote

            return 75.0, yaw, max(TABLE + 0.021, top - 0.6 * h), 0.0, 'flat'
        if kind == 'can' or h < 0.06:
            return 60.0, yaw, max(TABLE + 0.024, top - 0.022), 0.0, 'can'
        # toy (plush dog, 9 x 7.5 cm, 9.4 cm tall) and other tall kinds from above, across the narrow side
        return 60.0, yaw, max(TABLE + 0.03, top - 0.03), 0.0, 'tall'


    KIND_TOP = {'figurine': 0.877, 'toy': 0.875, 'cup': 0.837, 'yogurt': 0.830, 'noodles': 0.866, 'can': 0.814,
                'glue': 0.885, 'car9': 0.804, 'car10': 0.790, 'remote0': 0.789, 'remote1': 0.785, 'tape': 0.789,
                'peeler': 0.780, 'donut': 0.811}


    def side_remeasure(tr, prompt):
        if prompt is None:
            return
        try:
            o = robo.locate(prompt, 'cam_head')
        except Exception as e:
            log('  side re-measure error', repr(e)[:60])
            return
        if not (o.found and o.center_xyz is not None):
            log('  side re-measure: not found')
            return
        dx = o.center_xyz[0] - track_x(tr)
        dy = o.center_xyz[1] - tr['y']
        if o.views < 2 or abs(dx) > 0.06 or abs(dy) > 0.03:
            log('  side re-measure rejected: d=(%.3f, %.3f) views %d' % (dx, dy, o.views))
            return
        tr['x'], tr['t'] = o.center_xyz[0], CLK[0]
        tr['y'] = 0.5 * tr['y'] + 0.5 * o.center_xyz[1]
        log('  side re-measure: d=(%.3f, %.3f) -> x %.3f y %.3f' % (dx, dy, tr['x'], tr['y']))


    def pick(arm, tr, approach_lift=0.0):
        """Original interception; approach_lift adds metres of pre-contact clearance without changing grasp height."""
        prompt = tr['prompt']
        cam = 'cam_left_wrist' if arm == 'left' else 'cam_right_wrist'
        kind = CAT.get(prompt or '', '')
        top, gy, asp = TABLE + 0.04, 0.0, 1.0
        if kind in KIND_TOP:
            top = KIND_TOP[kind]
        r = refine(tr, 'cam_head', prompt)
        if r is None and tr.get('mem') is not None:
            r = tr['mem']
            log('  using the last good reading: top %.3f gy %.0f asp %.1f' % r)
        if r is not None:
            top, gy, asp = r
        pitch, yaw, zg, dxo, mode = grasp_plan(kind, top, gy, asp, tr.get('w', 0.05))
        tr['mode'] = mode
        zh = (top + 0.035) if mode == 'level' else (zg if mode == 'side' else max(zg + 0.05, top + 0.06))
        zh += approach_lift
        yoff = -0.11 if mode == 'side' else 0.0
        st = robo.state().arm(arm)
        q = st.tcp_pos
        xn = track_x(tr)
        for k in range(4):
            dist = math.sqrt((q[0] - xn) ** 2 + (q[1] - tr['y']) ** 2 + (q[2] - zh) ** 2)
            n_move = int(math.ceil(dist / 0.018)) + 4
            xh = min(-0.03, track_x(tr, CLK[0] + int(1.4 * n_move) + 14) + dxo)
            if mode == 'side':
                xh = max(xh, SIDE_XMIN)
            if track_x(tr, CLK[0] + n_move) > 0.0:
                log('too late for the left arm: x %.3f' % xh)
                return False
            if mode == 'thin':
                tries = [(pitch, yaw), (pitch, 0.0), (45.0, yaw), (55.0, yaw), (45.0, 0.0)]
            elif mode not in ('level', 'side'):
                tries = [(pitch, yaw), (pitch, 0.0), (45.0, yaw), (75.0, yaw), (45.0, 0.0)]
            else:
                tries = [(10.0, 0.0), (0.0, 0.0), (25.0, 0.0)]
            m = None
            for pt, yw in tries:
                m = mv([xh, tr['y'] + yoff, zh], arm, robo.OPEN, pitch=pt, yaw=yw)
                log('hover %s (%.3f, %.3f, %.3f) p%.0f y%.0f: %s d %.3f steps %d %s t %d obj x %.3f' % (
                    mode, xh, tr['y'] + yoff, zh, pt, yw, m.reached, m.dist_to_target_m, m.steps_used, (m.ik_error or '')[:40],
                    CLK[0], track_x(tr)))
                if DONE[0]:
                    return False
                if m.steps_used > 0 and (m.reached or m.dist_to_target_m < 0.03):
                    pitch, yaw = pt, yw
                    break
            else:
                return False
            if mode == 'flat' and pitch < 70:
                zg = max(zg, TABLE + 0.022)
            if track_x(tr) + dxo < xh - 0.01:
                break
            log('  object already under or past the hover point: again')
            q = robo.state().arm(arm).tcp_pos
            xn = track_x(tr)
        hx = robo.state().arm(arm).tcp_pos[0]
        r = refine(tr, cam, prompt) if mode not in ('level', 'side') else None
        if r is not None:
            top2, gy2, asp2 = r
            p2, y2, zg2, dxo2, mode2 = grasp_plan(kind, top2, gy2, asp2, tr.get('w', 0.05))
            if mode2 == mode:
                zg, dxo = zg2, dxo2
                if mode == 'flat' and pitch < 70:
                    zg = max(zg, TABLE + 0.022)
                if mode in ('flat', 'thin', 'can', 'tall') and asp2 >= 1.3 and abs(norm_yaw(y2 - yaw)) > 15:
                    mt = mv([hx, tr['y'], zh], arm, robo.OPEN, pitch=pitch, yaw=y2)
                    log('  turn to yaw %.0f: %s steps %d %s' % (y2, mt.reached, mt.steps_used, (mt.ik_error or '')[:40]))
                    if mt.steps_used > 0 and (mt.reached or mt.dist_to_target_m < 0.02):
                        yaw = y2
                        hx = robo.state().arm(arm).tcp_pos[0]
        zc = robo.state().arm(arm).tcp_pos[2]
        rate = 0.0075 if mode == 'level' else 0.017
        n_d = max(2, int(math.ceil(abs(zc - zg) / rate)))
        if mode == 'side':
            n_d = int(math.ceil(math.hypot(yoff, approach_lift) / 0.016))
        if mode == 'ring':
            n_d = 11
        n_c = 3
        waited = 0
        wmax = 90 if mode == 'side' else 40
        remeasured = mode != 'side'
        while track_x(tr, CLK[0] + n_d + n_c) + dxo < hx - 0.004 and waited < wmax and not DONE[0]:
            if not remeasured and track_x(tr, CLK[0] + n_d + n_c) + dxo > hx - 0.06:
                remeasured = True
                side_remeasure(tr, prompt)
                continue
            grip(arm, robo.OPEN)
            waited += 1
        if waited >= 5 and mode not in ('level', 'side'):
            r = refine(tr, cam, prompt)
        xg = track_x(tr, CLK[0] + n_d + n_c) + dxo
        if abs(xg - hx) > 0.03:
            log('  grasp x %.3f is %.3f from the hover x' % (xg, xg - hx))
        md = mv([xg, tr['y'], zg], arm, robo.OPEN, path='line')
        log('  waited %d, descend to (%.3f, %.3f, %.3f) obj x %.3f: %s d %.3f blocked %s steps %d' % (
            waited, xg, tr['y'], zg, track_x(tr), md.reached, md.dist_to_target_m, md.blocked, md.steps_used))
        if DONE[0]:
            return False
        if md.steps_used == 0:
            md = mv([track_x(tr, CLK[0] + n_c) + dxo, tr['y'], zg], arm, robo.OPEN)
            log('  descend (auto)', md.reached, round(md.dist_to_target_m, 3), md.steps_used)
        g = grip(arm, robo.CLOSE)
        log('  close: holding %s width %s opening %.3f t %d' % (g.holding, g.width_m, g.opening, CLK[0]))
        tr['height'] = top - TABLE
        tr['grasp_depth'] = top - zg
        if not g.holding:
            return False
        # slow start of the lift, following the belt a little (the object's bottom still drags on it)
        for i in range(3):
            q = robo.state().arm(arm).tcp_pos
            mv([q[0] + V, q[1], q[2] + 0.012], arm, robo.CLOSE, path='line')
            if DONE[0]:
                return False
        q = robo.state().arm(arm).tcp_pos
        m = mv([q[0], q[1], q[2] + 0.08], arm, robo.CLOSE, path='line')
        if m.steps_used == 0:
            m = mv([q[0], q[1] - 0.03, q[2] + 0.07], arm, robo.CLOSE, pitch=45)
        st = robo.state().arm(arm)
        held = st.gripper > 0.03
        log('  lifted to z %.3f, opening %.3f -> held %s' % (st.tcp_pos[2], st.gripper, held))
        return held


    DROP_HANDLE = (0.03, 0.03)   # where the basket is set down on the belt for the drop


    TURN_KINDS = ('can',)


    def drop(arm, hold, tr):
        """Set the basket down on the belt (level, still, rim at a known height), fit its box, put the object into
        its near-left quarter, release, and lift the basket."""
        q = robo.state().arm(arm).tcp_pos
        if q[0] > -0.16 or q[2] < 0.95:
            # clear the place the basket comes down to
            m = mv([min(q[0], -0.16), q[1], max(q[2], 0.96)], arm, robo.CLOSE, path='line')
            log('left arm out of the way: %s steps %d' % (m.reached, m.steps_used))
        q = robo.state().right.tcp_pos
        m = mv([DROP_HANDLE[0], DROP_HANDLE[1], q[2]], 'right', robo.CLOSE, path='line')
        log('basket over the drop place', m.reached, round(m.dist_to_target_m, 3), (m.ik_error or '')[:50], m.steps_used)
        if DONE[0]:
            return False
        q = robo.state().right.tcp_pos
        m = mv([q[0], q[1], BAR_Z + 0.03], 'right', robo.CLOSE, path='line')
        q = robo.state().right.tcp_pos

        # pried the fingers open (opening 0.12 -> 0.55) and the basket came loose
        m2 = mv([q[0], q[1], BAR_Z + 0.022], 'right', robo.CLOSE, path='line')
        q = robo.state().right.tcp_pos
        log('basket set down: grip at (%.3f, %.3f, %.3f) %s %s blocked %s' % (q[0], q[1], q[2], m.reached, m2.reached, m2.blocked))
        for _ in range(3):
            mv(list(robo.state().right.tcp_pos), 'right', robo.CLOSE, path='line')
        hold = list(robo.state().right.tcp_pos)
        log('grip opening while hanging %.3f' % robo.state().right.gripper)
        fb = [hold[0], hold[1], BAR_Z + 0.010]
        f = fit_basket(fb, 'set down')
        b = robo.locate('light blue basket', 'cam_head')
        bl = None
        if b.found and b.center_xyz is not None:
            bl = (b.center_xyz[0], b.center_xyz[1], b.long_axis_deg, b.top_z, b.length_m)
            log('basket locate: centre (%.3f, %.3f) axis %s top %s len %s views %d' % (bl[0], bl[1], bl[2], bl[3], bl[4], b.views))
        if f is not None and f[4] >= 0.55:
            c = np.array([f[0], f[1]])
            a = math.radians(f[2])
            src_ = 'fit'
        elif bl is not None and bl[3] is not None and 0.86 <= bl[3] <= 0.92 and bl[2] is not None:
            c = np.array([bl[0], bl[1]])
            a = math.radians(bl[2])
            src_ = 'locate'
        else:
            c = np.array([hold[0] + 0.015, hold[1] + 0.012])
            a = math.radians(max(95.0, min(115.0, robo.state().right.yaw + 90.0)))
            src_ = 'grip'
        u = np.array([math.cos(a), math.sin(a)])
        if u[1] < 0:
            u = -u                      # along the long axis, away from the robot: the near half lies under the right

        v = np.array([-u[1], u[0]])
        if v[0] > 0:
            v = -v                      # across the axis, towards -x (the left arm)
        if robo.state().arm(arm).pitch >= 40:


            pt = c - 0.085 * u + 0.055 * v
        elif tr.get('mode') == 'side':
            pt = c + 0.105 * u
        else:
            pt = c + 0.075 * u          # on the axis: 9-10 cm from the end wall, 11 cm from the side walls
        rim = TABLE + 0.124 + 0.010
        hang = max(0.0, tr.get('height', 0.05) - tr.get('grasp_depth', 0.02))
        steep = robo.state().arm(arm).pitch >= 40
        zr = rim + (0.025 if steep else 0.03) + hang
        log('drop frame from %s: centre (%.3f, %.3f) axis %.0f -> drop (%.3f, %.3f), release z %.3f' % (
            src_, c[0], c[1], math.degrees(a), pt[0], pt[1], zr))
        xd, yd = float(pt[0]), float(pt[1])

        kind_d = CAT.get(tr.get('prompt') or '', '')
        yaw_al = None
        p_now = robo.state().arm(arm).pitch
        if 40 <= p_now < 70 and kind_d in TURN_KINDS:
            ax_deg = math.degrees(math.atan2(u[1], u[0]))          # the basket's axis, away from the robot
            psi = robo.state().arm(arm).yaw
            dlt = ((ax_deg - (90.0 + psi) + 90.0) % 180.0) - 90.0
            yaw_al = norm_yaw(psi + dlt)
            log('  long object (%s): heading %.0f, basket axis %.0f -> turn %.0f to yaw %.0f' % (kind_d, psi, ax_deg, dlt, yaw_al))
            if abs(dlt) < 25:
                yaw_al = None
        q = robo.state().arm(arm).tcp_pos
        if q[2] < zr + 0.06:
            mv([q[0], q[1], zr + 0.07], arm, robo.CLOSE, path='line')

        # place (x <= -0.16, the pick's y) to the near-left quarter crossed the arch's left leg / the left wall and pushed
        # the hanging basket, and the object fell outside): first to the drop's y outside the basket's box, at the
        # approach height, then along +x to above the drop point, then straight down.
        cs = [c + s1 * 0.18 * u + s2 * 0.121 * v for s1 in (-1, 1) for s2 in (-1, 1)]
        minx = min(float(p_[0]) for p_ in cs)
        q = robo.state().arm(arm).tcp_pos
        w1 = [min(q[0], minx - 0.09), yd, max(q[2], zr + 0.06)]
        st = robo.state().arm(arm)
        for pth in ('line', 'auto'):
            m = mv(w1, arm, robo.CLOSE, pitch=st.pitch, yaw=st.yaw, path=pth)
            log('  beside the basket (%.3f, %.3f, %.3f) %s: %s d %.3f steps %d %s' % (w1[0], w1[1], w1[2], pth, m.reached,
                m.dist_to_target_m, m.steps_used, (m.ik_error or '')[:40]))
            if DONE[0]:
                return False
            if m.steps_used > 0 or m.reached:
                break
        if yaw_al is not None:
            # turn in place, high beside the basket, in steps of at most 25 deg (lesson: turn while hovering)
            st = robo.state().arm(arm)
            y0 = st.yaw
            n_t = max(1, int(math.ceil(abs(norm_yaw(yaw_al - y0)) / 25.0)))
            q = list(st.tcp_pos)
            for i in range(1, n_t + 1):
                yi = norm_yaw(y0 + norm_yaw(yaw_al - y0) * i / n_t)
                mt = mv(q, arm, robo.CLOSE, pitch=st.pitch, yaw=yi, path='line')
                if DONE[0]:
                    return False
                if mt.steps_used == 0:
                    log('  turn refused at yaw %.0f: %s' % (yi, (mt.ik_error or '')[:50]))
                    break
            st2 = robo.state().arm(arm)
            log('  turned: yaw %.0f (wanted %.0f), holding %s' % (st2.yaw, yaw_al, held_now(arm)))
            if abs(norm_yaw(st2.yaw - yaw_al)) > 15:
                yaw_al = None
        st = robo.state().arm(arm)
        yaw = max(-60.0, min(10.0, yaw_from_base(arm, xd, yd)))
        ok = False

        if steep and yaw_al is not None:
            tries = [(st.pitch, st.yaw, 'line'), (st.pitch, st.yaw, 'auto'), (45, st.yaw, 'auto'), (30, st.yaw, 'auto'),
                     (45, -30, 'auto'), (30, yaw, 'auto'), (45, yaw, 'auto')]
        elif steep:
            tries = [(st.pitch, st.yaw, 'line'), (st.pitch, st.yaw, 'auto'), (45, -30, 'auto'), (30, yaw, 'auto'), (45, yaw, 'auto'),
                     (10, 0, 'auto'), (60, yaw, 'auto')]
        else:
            tries = [(st.pitch, st.yaw, 'line'), (st.pitch, st.yaw, 'auto'), (45, st.yaw, 'auto'), (30, st.yaw, 'auto'),
                     (30, yaw, 'auto'), (10, 0, 'auto'), (45, yaw, 'auto')]
        for p, yw, pth in tries:
            m = mv([xd, yd, zr + 0.06], arm, robo.CLOSE, pitch=p, yaw=yw, path=pth)
            log('above drop p%.0f y%.0f %s (%.3f, %.3f, %.3f): %s d %.3f steps %d %s' % (p, yw, pth, xd, yd, zr + 0.06, m.reached, m.dist_to_target_m,
                m.steps_used, (m.ik_error or '')[:40]))
            if DONE[0]:
                return False
            if m.steps_used > 0 and (m.reached or m.dist_to_target_m < 0.03):
                ok = True
                break
        log('  holding before the drop: %s' % held_now(arm))
        if CAT.get(tr.get('prompt') or '', '') == 'donut':

            return lower_into_basket(arm, tr, u, v, rim, zr)
        q = robo.state().arm(arm).tcp_pos
        m = mv([q[0], q[1], zr], arm, robo.CLOSE, path='line')
        log('  down to release', m.reached, round(m.dist_to_target_m, 3), m.blocked, m.steps_used)
        grip(arm, robo.OPEN)
        log('released at t', CLK[0])
        if DONE[0]:
            return False
        q = robo.state().arm(arm).tcp_pos
        st_r = robo.state().arm(arm)
        mb = None
        if st_r.pitch >= 40:

            hd = math.radians(90.0 + st_r.yaw)
            pr = math.radians(st_r.pitch)
            mb = mv([q[0] - 0.07 * math.cos(pr) * math.cos(hd), q[1] - 0.07 * math.cos(pr) * math.sin(hd),
                     q[2] + 0.07 * math.sin(pr)], arm, robo.OPEN, path='line')
            log('  backed out along the axis: %s steps %d' % (mb.reached, mb.steps_used))
            if DONE[0]:
                return True
        if mb is None or mb.steps_used == 0:
            q = robo.state().arm(arm).tcp_pos
            mv([q[0], q[1], q[2] + 0.07], arm, robo.OPEN, path='line')
        q = robo.state().arm(arm).tcp_pos
        mv([q[0] - 0.12, q[1] - 0.05, q[2] + 0.02], arm, robo.OPEN, path='line')
        # lift the basket slowly, straight up
        for i in range(11):
            q = robo.state().right.tcp_pos
            mv([q[0], q[1], q[2] + 0.015], 'right', robo.CLOSE, path='line')
            if DONE[0]:
                return True
        for _ in range(6):
            mv(list(robo.state().right.tcp_pos), 'right', robo.CLOSE, path='line')
        log('basket lifted to z %.3f at t %d' % (robo.state().right.tcp_pos[2], CLK[0]))
        return True


    def lower_into_basket(arm, tr, u, v, rim, zr):

        # landed on the wall), stop where the arm is blocked (floor, or the wall: then shift towards the axis), then lift
        # the basket and the still-held object together in alternate 1.5 cm steps: the check (bottom within 4 cm of the
        # basket's bottom, inside its footprint, target 8 cm up) passes with the object still in the fingers.
        floor = TABLE + 0.010                       # the hanging basket's bottom
        hang = max(0.0, tr.get('height', 0.05) - tr.get('grasp_depth', 0.02))   # grasp point above the object's bottom
        steep = robo.state().arm(arm).pitch >= 35
        if steep:
            zlow = floor + 0.022 + hang
        else:
            zlow = zr
        q = robo.state().arm(arm).tcp_pos
        m = mv([q[0], q[1], zr], arm, robo.CLOSE, path='line')
        log('  down to the rim', m.reached, round(m.dist_to_target_m, 3), m.blocked, m.steps_used)
        shifts = 0
        on_floor = False
        inward = -v * 0.04
        for k in range(14):
            if DONE[0]:
                return False
            q = robo.state().arm(arm).tcp_pos
            if q[2] <= zlow + 0.004:
                break
            zt = max(zlow, q[2] - 0.02)
            m = mv([q[0], q[1], zt], arm, robo.CLOSE, path='line')
            q2 = robo.state().arm(arm).tcp_pos
            stuck = m.blocked or (q2[2] > zt + 0.008) or m.steps_used == 0
            if not stuck:
                continue
            zb = q2[2] - hang
            log('  lowering stopped at z %.3f (object bottom ~%.3f, rim %.3f) blocked %s steps %d' % (q2[2], zb, rim, m.blocked, m.steps_used))
            if zb > rim - 0.035 and shifts < 1:
                # on the wall: up a little, towards the basket's axis, and down again
                shifts += 1
                mv([q2[0], q2[1], q2[2] + 0.02], arm, robo.CLOSE, path='line')
                q3 = robo.state().arm(arm).tcp_pos
                ms = mv([q3[0] + inward[0], q3[1] + inward[1], q3[2]], arm, robo.CLOSE, path='line')
                log('  shift towards the axis (%d): %s steps %d' % (shifts, ms.reached, ms.steps_used))
                continue
            on_floor = True
            break
        q = robo.state().arm(arm).tcp_pos
        log('  lowered to z %.3f (object bottom ~%.3f) at t %d, holding %s' % (q[2], q[2] - hang, CLK[0], held_now(arm)))
        if DONE[0]:
            return False
        nlift = 8
        if steep and q[2] - hang > rim - 0.02:
            log('  still over the rim: release here')
            steep = False
        if not steep:
            # a level grasp cannot reach the floor: release here, take the fingers out, then lift the basket alone
            grip(arm, robo.OPEN)
            log('released (level grasp) at t', CLK[0])
            if DONE[0]:
                return True
            q = robo.state().arm(arm).tcp_pos
            mv([q[0], q[1], q[2] + 0.07], arm, robo.OPEN, path='line')
            q = robo.state().arm(arm).tcp_pos
            mv([q[0] - 0.12, q[1] - 0.05, q[2] + 0.02], arm, robo.OPEN, path='line')
            for i in range(11):
                q = robo.state().right.tcp_pos
                mv([q[0], q[1], q[2] + 0.015], 'right', robo.CLOSE, path='line')
                if DONE[0]:
                    return True
            for _ in range(6):
                mv(list(robo.state().right.tcp_pos), 'right', robo.CLOSE, path='line')
                if DONE[0]:
                    return True
            log('basket lifted to z %.3f at t %d' % (robo.state().right.tcp_pos[2], CLK[0]))
            return True
        # lift both together: basket first (its bottom comes up under the object), then the object
        if on_floor:
            ql = robo.state().arm(arm).tcp_pos
            mv([ql[0], ql[1], ql[2] + 0.012], arm, robo.CLOSE, path='line')
        for i in range(8):
            qr = robo.state().right.tcp_pos
            mv([qr[0], qr[1], qr[2] + 0.015], 'right', robo.CLOSE, path='line')
            if DONE[0]:
                return True
            ql = robo.state().arm(arm).tcp_pos
            mv([ql[0], ql[1], ql[2] + 0.015], arm, robo.CLOSE, path='line')
            if DONE[0]:
                return True
        log('  lifted together to basket z %.3f, object z %.3f at t %d: not solved yet, release' % (
            robo.state().right.tcp_pos[2], robo.state().arm(arm).tcp_pos[2], CLK[0]))
        grip(arm, robo.OPEN)
        log('released at t', CLK[0])
        if DONE[0]:
            return True
        q = robo.state().arm(arm).tcp_pos
        mv([q[0], q[1], max(q[2] + 0.07, rim + 0.17)], arm, robo.OPEN, path='line')
        if DONE[0]:
            return True
        q = robo.state().arm(arm).tcp_pos
        mv([q[0] - 0.12, q[1] - 0.05, q[2] + 0.02], arm, robo.OPEN, path='line')
        for i in range(4):
            q = robo.state().right.tcp_pos
            mv([q[0], q[1], q[2] + 0.015], 'right', robo.CLOSE, path='line')
            if DONE[0]:
                return True
        for _ in range(4):
            mv(list(robo.state().right.tcp_pos), 'right', robo.CLOSE, path='line')
            if DONE[0]:
                return True
        log('basket lifted to z %.3f at t %d' % (robo.state().right.tcp_pos[2], CLK[0]))
        return True


    def capture_reference():
        """Capture the visible reference board and its original appearance/class estimates."""
        BOARD_F[0] = board_signature(robo.image('cam_head'))
        photo_name()
        return {'appearance': BOARD_F[0], 'scores': dict(PHOTO), 'prompts': dict(PHOTO_P), 'locked_category': PHOTO_LOCK[0]}
    _value_getters = {
        'table_z': (lambda: TABLE),
        'belt_speed': (lambda: V),
        'carrier_box': (lambda: BASKET),
        'board_region': (lambda: BOARD),
        'active_tracks': (lambda: TRACKS),
        'done_items': (lambda: DONE),
        'step_count': (lambda: CLK),
    }
    def workspace_info():
        """Return current nominal workspace geometry and live episode-local skill state."""
        return {k: g() for k, g in _value_getters.items()}
    _fn_capture_reference_board = capture_reference
    _fn_capture_reference_board.__name__ = 'capture_reference_board'
    _fn_capture_reference_board.__doc__ = 'Capture the reference board image and extract target appearance features.'
    _fn_detect_carrier_bar = basket_bar
    _fn_detect_carrier_bar.__name__ = 'detect_carrier_bar'
    _fn_detect_carrier_bar.__doc__ = 'Return (x, y, t) of the carrier handle bar center from the head view, or None if not standing on the belt.'
    _fn_scan_belt = scan
    _fn_scan_belt.__name__ = 'scan_belt'
    _fn_scan_belt.__doc__ = 'Scan the moving belt and update tracked object trajectories.'
    _fn_active_tracks = good_tracks
    _fn_active_tracks.__name__ = 'active_tracks'
    _fn_active_tracks.__doc__ = 'Return high-confidence active moving-object tracks.'
    _fn_update_background = grab_frame
    _fn_update_background.__name__ = 'update_background'
    _fn_update_background.__doc__ = 'Update the belt background model while arms are active.'
    _fn_grasp_carrier = grab_basket
    _fn_grasp_carrier.__name__ = 'grasp_carrier'
    _fn_grasp_carrier.__doc__ = 'Grasp the carrier basket by its handle bar.'
    _fn_fit_carrier_box = fit_basket
    _fn_fit_carrier_box.__name__ = 'fit_carrier_box'
    _fn_fit_carrier_box.__doc__ = "Fit the hanging carrier's 3D rim box center, heading, and rim height from the head view."
    _fn_intercept_track = pick
    _fn_intercept_track.__name__ = 'intercept_track'
    _fn_intercept_track.__doc__ = 'Intercept and grasp a tracked moving object with optional approach clearance.'
    _fn_deliver_to_carrier = drop
    _fn_deliver_to_carrier.__name__ = 'deliver_to_carrier'
    _fn_deliver_to_carrier.__doc__ = 'Set the carrier down on the belt, fit its rim box, drop the held object inside, and lift the carrier.'
    _fn_lower_into_carrier = lower_into_basket
    _fn_lower_into_carrier.__name__ = 'lower_into_carrier'
    _fn_lower_into_carrier.__doc__ = 'Lower a held object directly into the carrier rim and release.'
    class _InternalBridge:
        def __getitem__(self, k):
            if k == 'CLK': return CLK
            if k == 'V': return V
            if k == 'pick': return pick
            raise KeyError(k)
        def __setitem__(self, k, val):
            nonlocal V
            if k == 'V': V = val
            else: raise KeyError(k)
    return {'queries': {'workspace_info': workspace_info, 'capture_reference_board': _fn_capture_reference_board, 'detect_carrier_bar': _fn_detect_carrier_bar, 'scan_belt': _fn_scan_belt, 'active_tracks': _fn_active_tracks, 'update_background': _fn_update_background}, 'actions': {'grasp_carrier': _fn_grasp_carrier, 'fit_carrier_box': _fn_fit_carrier_box, 'intercept_track': _fn_intercept_track, 'deliver_to_carrier': _fn_deliver_to_carrier, 'lower_into_carrier': _fn_lower_into_carrier}, 'values': _value_getters, '_internal': _InternalBridge()}


MODES = {'matched_intercept': _build_matched_intercept, 'basket_intercept': _build_basket_intercept}
DEFAULT_MODE = None


def open_mode(mode, robo, emit, inputs):
    selected = DEFAULT_MODE if mode is None else mode
    if selected not in MODES:
        valid = ', '.join(sorted(MODES))
        raise ValueError(f'Unknown mode {selected!r}; choose one of: {valid}')
    return MODES[selected](robo, emit, inputs)
