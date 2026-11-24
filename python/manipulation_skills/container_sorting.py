# Copyright 2026 ActWeave Contributors.
# Portions adapted from PyRUA-Lean / PyRUA-RSI (Apache-2.0); see THIRD_PARTY_NOTICE
# and licenses/PyRUA-Lean.LICENSE.
"""Multi-object scanning, walled-container sorting, wall/rim recovery, dense box packing, slotted case storage, tray sweeping, and demonstration-ordered sorting."""

import math
import time

from scipy.optimize import linear_sum_assignment
import cv2
import numpy as np
from ._common import wrap180


def _build_category_binning(robo, emit, inputs):
    print = emit
    T0 = time.time()

    TABLE = 0.765

    USED = [0]

    CATS = ['car', 'cam', 'pen', 'watch', 'doll']

    PROMPTS = {
        'car': ['toy car', 'red race car', 'yellow toy tank', 'light blue toy car', 'wooden toy car', 'yellow toy bus'],
        'cam': ['black rectangular device', 'black camera', 'black rectangular object', 'small black box'],
        'pen': ['pen', 'black pen', 'white pen'],
        'watch': ['watch', 'smartwatch', 'silver bracelet', 'green wristwatch'],
        'doll': ['plush toy', 'stuffed animal', 'doll', 'rabbit doll'],
    }

    HALF = {'car': 0.018, 'cam': 0.02, 'pen': 0.008, 'watch': 0.01, 'doll': 0.025, None: 0.015}

    ZG = {'car': 0.785, 'cam': 0.792, 'pen': 0.781, 'watch': 0.783, 'doll': 0.792}

    BX = [-0.28, 0.0, 0.28]

    PARK = {'left': [-0.30, -0.207, 1.10], 'right': [0.30, -0.207, 1.10]}   # pitch 60, yaw 0: out of the head view

    SLOTS = {(0, 'left'): [-0.28, -0.20, -0.36], (2, 'right'): [0.28, 0.20, 0.36],
             (1, 'left'): [-0.08, -0.03, -0.11], (1, 'right'): [0.08, 0.03, 0.11]}

    PEN_SLOTS = {(0, 'left'): [-0.28, -0.25, -0.31], (2, 'right'): [0.28, 0.25, 0.31],
                 (1, 'left'): [-0.03, -0.01, -0.05], (1, 'right'): [0.03, 0.01, 0.05]}

    CAR_SLOTS = {(0, 'left'): [-0.28, -0.23, -0.32], (2, 'right'): [0.28, 0.23, 0.32],
                 (1, 'left'): [-0.05, -0.02, -0.07], (1, 'right'): [0.05, 0.02, 0.07]}

    CLAMP = ('car', 'pen')

    FILLED = set()

    LOSS = [0]

    NSCAN = [0]

    m = robo.camera_meta('cam_head')

    KH = np.array(m['intrinsic_matrix'], float)

    EH = np.array(m['extrinsic_matrix'], float)

    EHI = np.linalg.inv(EH)

    def ray_z(r, c, z):
        d_cam = np.array([(c - KH[0, 2]) / KH[0, 0], -(r - KH[1, 2]) / KH[1, 1], -1.0])
        d = EH[:3, :3] @ d_cam
        o = EH[:3, 3]
        t = (z - o[2]) / d[2]
        return o + t * d

    def rays_z(rr, cc, z):
        d_cam = np.stack([(cc - KH[0, 2]) / KH[0, 0], -(rr - KH[1, 2]) / KH[1, 1], -np.ones_like(rr, dtype=float)], 0)
        d = EH[:3, :3] @ d_cam
        o = EH[:3, 3]
        t = (z - o[2]) / d[2]
        return o[0] + t * d[0], o[1] + t * d[1]

    def proj(P):
        Pc = EHI @ np.array([P[0], P[1], P[2], 1.0])
        return (KH[1, 1] * (-Pc[1]) / (-Pc[2]) + KH[1, 2], KH[0, 0] * Pc[0] / (-Pc[2]) + KH[0, 2])

    _poly = []

    for _x, _y in [(-0.49, -0.30), (0.49, -0.30), (0.49, -0.045), (-0.49, -0.045)]:
        _r, _c = proj((_x, _y, TABLE))
        _poly.append([int(round(_c)), int(round(_r))])

    ROI = np.zeros((480, 640), np.uint8)

    cv2.fillPoly(ROI, [np.array(_poly, np.int32)], 1)

    def mv(xyz, arm, gcmd=0, pitch=None, yaw=None, roll=None, path='auto'):
        r = robo.move_to([float(v) for v in xyz], arm, gripper=gcmd, pitch=pitch, yaw=yaw, roll=roll, path=path)
        USED[0] += int(r.steps_used or 0)
        return r

    def grip(arm, cmd, opening=None):
        if opening is None:
            g = robo.set_gripper(arm, cmd)
        else:
            g = robo.set_gripper(arm, cmd, opening=float(opening))
        USED[0] += int(g.steps_used or 0)
        if g.step is not None:
            USED[0] = max(USED[0], int(g.step))
        return g

    def st(arm):
        s = robo.state()
        return s.left if arm == 'left' else s.right

    def near0(yaw):
        y = (yaw + 180.0) % 360.0 - 180.0
        if y > 90:
            y -= 180
        if y <= -90:
            y += 180
        return y

    def park(arm):
        p = st(arm).tcp_pos
        if math.dist(p, PARK[arm]) < 0.03:
            return True
        if p[2] < 0.86:
            mv([p[0], p[1], 0.90], arm, 0, path='line')
        r = mv(PARK[arm], arm, 0, pitch=60, yaw=0, roll=0)
        if r.dist_to_target_m > 0.03:
            h = robo.home(arm)
            USED[0] += int(h.steps_used or 0)
            r = mv(PARK[arm], arm, 0, pitch=60, yaw=0, roll=0)
        return r.dist_to_target_m < 0.03

    def blobs():
        img = robo.image('cam_head')
        bg = cv2.medianBlur(img, 61)
        diff = np.abs(img.astype(np.int16) - bg.astype(np.int16)).sum(axis=2)
        mk = ((diff > 45) & (ROI > 0)).astype(np.uint8)
        mk = cv2.morphologyEx(mk, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mk = cv2.morphologyEx(mk, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        n, lab, stats, cents = cv2.connectedComponentsWithStats(mk)
        out = []
        for i in range(1, n):
            a = int(stats[i, cv2.CC_STAT_AREA])
            if a < 250 or a > 15000:
                continue
            rr, cc = np.nonzero(lab == i)
            X, Y = rays_z(rr.astype(float), cc.astype(float), TABLE + 0.015)
            x, y = float(np.mean(X)), float(np.mean(Y))
            if y > -0.05:
                continue
            cov = np.cov(np.stack([X, Y]))
            ev, evec = np.linalg.eigh(cov)
            ax = math.degrees(math.atan2(evec[1, 1], evec[0, 1]))
            ln, wd = 4 * math.sqrt(max(ev[1], 1e-9)), 4 * math.sqrt(max(ev[0], 1e-9))
            col = np.median(img[rr, cc], axis=0)
            out.append(dict(i=i, x=x, y=y, a=a, ax=ax, ln=ln, wd=wd, col=col, rc=(int(cents[i][1]), int(cents[i][0]))))
        return out, lab

    def sam_scan():
        dets = []
        for cat in CATS:
            for p in PROMPTS[cat]:
                try:
                    s = robo.segment(p)
                except Exception:
                    continue
                if not s.found or (s.score or 0) < 0.2:
                    continue
                P = ray_z(s.centroid[0], s.centroid[1], TABLE + HALF[cat])
                x, y = float(P[0]), float(P[1])
                if not (-0.48 < x < 0.48 and -0.29 < y < -0.035):
                    continue
                dets.append(dict(cat=cat, p=p, sc=float(s.score), x=x, y=y, rc=s.centroid, a=s.area_px))
        return dets

    TRACKS = []   # dict(x, y, votes, prompts, blob, gone, fails, closed)

    DONE = []     # positions where objects were picked from (not used for matching)

    SPOTS = []    # handover put-down positions

    def best_cat(t, cats=None):
        v = {c: s for c, s in t['votes'].items() if cats is None or c in cats}
        if not v:
            return None, 0.0
        c = max(v, key=v.get)
        return c, v[c]

    def scan(tag):
        dets = sam_scan()
        bl, lab = blobs()
        for t in TRACKS:
            t['seen'] = False
            t['blob'] = None
        # blobs -> tracks
        for b in bl:
            near = [t for t in TRACKS if math.hypot(t['x'] - b['x'], t['y'] - b['y']) < 0.045]
            if near:
                for t in near:
                    t['seen'] = True
                    if t['blob'] is None or math.hypot(t['x'] - b['x'], t['y'] - b['y']) < 0.03:
                        t['blob'] = b
            else:
                nt = dict(x=b['x'], y=b['y'], votes={}, prompts={}, blob=b, gone=0, fails=0, closed=False,
                          seen=True, src='blob')
                if NSCAN[0] > 0 and LOSS[0] == 0 and b['y'] > -0.095 and any(abs(b['x'] - BX[k]) < 0.13 for k in FILLED):
                    nt['real'] = False
                    print('  front phantom (%.2f,%.2f) a%d' % (b['x'], b['y'], b['a']))
                TRACKS.append(nt)
        # detections -> tracks (a detection's own position is better than a merged blob's centre)
        for d in sorted(dets, key=lambda d: -d['sc']):
            r, c = int(d['rc'][0]), int(d['rc'][1])
            li = int(lab[min(max(r, 0), 479), min(max(c, 0), 639)])
            cand = [t for t in TRACKS if math.hypot(t['x'] - d['x'], t['y'] - d['y']) < 0.04]
            if not cand and li > 0:
                cand = [t for t in TRACKS if t['blob'] is not None and t['blob']['i'] == li and not t['votes']]
            if cand:
                t = min(cand, key=lambda t: math.hypot(t['x'] - d['x'], t['y'] - d['y']))
                if d['sc'] > t['votes'].get(d['cat'], 0):
                    t['votes'][d['cat']] = d['sc']
                    t['prompts'][d['cat']] = d['p']
                if d['sc'] >= max(t['votes'].values()) - 1e-6:
                    t['x'], t['y'] = 0.5 * (t['x'] + d['x']), 0.5 * (t['y'] + d['y'])
                    if t['src'] == 'blob':
                        t['x'], t['y'] = d['x'], d['y']
                        t['src'] = 'det'
                t['seen'] = True
            else:
                TRACKS.append(dict(x=d['x'], y=d['y'], votes={d['cat']: d['sc']}, prompts={d['cat']: d['p']},
                                   blob=None, gone=0, fails=0, closed=False, seen=True, src='det'))
        for t in TRACKS:
            if t['src'] == 'blob' and not t['votes'] and t['blob'] is not None and 'real' not in t:
                try:
                    sp = robo.back_project(t['blob']['rc'][0], t['blob']['rc'][1])
                    # phantom: the colour change in front of a filled basket; the pixel's ray meets the basket
                    t['real'] = not (sp.surface == 'object' and sp.xyz[1] > -0.04)
                except Exception:
                    t['real'] = False
                if not t['real']:
                    print('  phantom blob (%.2f,%.2f) a%d' % (t['x'], t['y'], t['blob']['a']))
        NSCAN[0] += 1
        for t in TRACKS:
            t['gone'] = 0 if t['seen'] else t['gone'] + 1
        TRACKS[:] = [t for t in TRACKS if t['gone'] < 2]
        # merge tracks that came together
        keep = []
        for t in sorted(TRACKS, key=lambda t: -best_cat(t)[1]):
            for k in keep:
                if math.hypot(k['x'] - t['x'], k['y'] - t['y']) < 0.03:
                    for c, s in t['votes'].items():
                        if s > k['votes'].get(c, 0):
                            k['votes'][c] = s
                            k['prompts'][c] = t['prompts'][c]
                    break
            else:
                keep.append(t)
        TRACKS[:] = keep
        print('%s %d/%db %s' % (tag, len(TRACKS), len(bl), ' '.join(
            '%s(%.2f,%.2f)%.2f%s' % ((best_cat(t)[0] or '?')[:3], t['x'], t['y'], best_cat(t)[1],
                                     '' if t['blob'] else '*') for t in TRACKS)))

    def hover(arm, x, y, zh, gy, pitches=(90, 80, 70)):
        yaws = [near0(gy), near0(gy) + 180 if near0(gy) <= 0 else near0(gy) - 180]
        for pitch in pitches:
            for yaw in yaws:
                r = mv([x, y, zh], arm, 0, pitch=pitch, yaw=yaw)
                if r.ik_error and r.steps_used == 0:
                    continue
                if r.dist_to_target_m < 0.02:
                    return pitch, yaw
        return None, None

    def look(arm, t, cats):
        """locate prompts of `cats` from the wrist camera (then the head); best reading near the track."""
        cam = 'cam_%s_wrist' % arm
        res = []
        for c in cats:
            ps = [t['prompts'][c]] if c in t['prompts'] else []
            ps += [p for p in PROMPTS[c] if p not in ps][:3 - len(ps)]
            for p in ps:
                for cm in (cam, 'cam_head'):
                    try:
                        s = robo.locate(p, cm)
                    except Exception:
                        continue
                    if not s.found or s.center_xyz is None or (s.score or 0) < 0.25:
                        continue
                    x, y, z = s.center_xyz
                    d = math.hypot(x - t['x'], y - t['y'])
                    if d > 0.05:
                        continue
                    res.append(dict(c=c, sc=float(s.score), d=d, x=x, y=y, top=s.top_z, w=s.width_m,
                                    gy=s.grasp_yaw if s.grasp_yaw is not None else None, p=p, cam=cm[4:6], v=s.views))
                    break
        return res

    def grasp(arm, t, c, categories):
        """If c is unknown, identify the track from the caller's candidate categories before grasping."""
        grip(arm, robo.OPEN, opening=0.85)
        b = t['blob']
        gy0 = (b['ax'] + 90.0) if b is not None else 0.0
        zh = 0.875 if c not in ('doll', 'cam', None) else 0.89
        # thin cylinders (pens): tilt so that the pads reach below the pen's centre line (the pointing-down floor
        # keeps them above it; the pen then pops out on the lift)
        thin = c == 'pen' and t['fails'] >= 1
        pitch, yaw = hover(arm, t['x'], t['y'], zh, gy0, (60, 70, 90) if thin else (90, 80, 70))
        if pitch is None:
            print('  hover unreachable', arm, round(t['x'], 3), round(t['y'], 3))
            return ('unreach',)
        cats = [c] if c is not None else categories
        res = look(arm, t, cats)
        if c is None:
            if not res:
                print('  close-up: nothing near', arm, round(t['x'], 3), round(t['y'], 3))
                return ('noref',)
            best = max(res, key=lambda r: r['sc'] - 2.0 * r['d'])
            c = best['c']
            t['votes'][c] = max(t['votes'].get(c, 0), best['sc'])
            print('  close-up ->', c, '%.2f' % best['sc'], ' '.join('%s%.2f' % (r['c'], r['sc']) for r in res))
            res = [r for r in res if r['c'] == c]
        rf = min(res, key=lambda r: r['d'] - 0.05 * r['sc']) if res else None
        if rf is not None:
            x, y = rf['x'], rf['y']
            gy = rf['gy'] if rf['gy'] is not None else gy0
            top = rf['top'] if rf['top'] else TABLE + 2 * HALF[c]
            w = rf['w'] if rf['w'] else 0.05
            src = '%s/%s v%d' % (rf['p'][:8], rf['cam'], rf['v'])
        elif b is not None:
            x, y, gy, top, w, src = t['x'], t['y'], gy0, TABLE + 2 * HALF[c], min(b['wd'], 0.07), 'blob'
        else:
            print('  no refine, no blob', arm, c)
            return ('noref',)
        zmin = TABLE + 0.0025 + 0.013 * math.sin(math.radians(pitch))   # fingertips just above the table
        zg = max(zmin, min(ZG[c], top - 0.010))
        if c != 'pen' and pitch < 90:
            zg = max(zg, TABLE + 0.022)
        opening = min(1.0, max(0.55, (w + 0.04) / 0.109))
        if c == 'doll':
            opening = 1.0
        if c == 'pen' and y > -0.10:
            opening = min(opening, max(0.3, (w + 0.022) / 0.109))   # far finger clear of the basket wall
        yaw = near0(gy)
        if c == 'doll' and y > -0.085:
            yaw = 0.0   # fingers spread along x, clear of the basket's front wall
        r = mv([x, y, zh], arm, 0, pitch=pitch, yaw=yaw)
        if r.dist_to_target_m > 0.02 or r.orientation_error_deg > 6:
            r = mv([x, y, zh], arm, 0, pitch=pitch, yaw=yaw + (180 if yaw <= 0 else -180))
        grip(arm, robo.OPEN, opening=opening)
        r = mv([x, y, zg], arm, 0, pitch=pitch, path='line')
        if r.steps_used == 0 and r.ik_error:
            r = mv([x, y, zg], arm, 0, pitch=pitch)
        if c in ('pen', 'watch') and r.final_xyz[2] - zg > 0.0018:
            r2 = mv([x, y, zg - 0.001], arm, 0, pitch=pitch, path='line')   # settle again: thin things need the last mm
            if r2.steps_used:
                r = r2
        g = grip(arm, robo.CLOSE)
        print('  grasp %s %s (%.3f,%.3f) p%d top %.3f zg %.3f fz %.3f w %.3f gy %.0f %s hold %s %.3f' % (
            arm, c, x, y, pitch, top, zg, r.final_xyz[2], w, gy, src, g.holding, g.width_m or 0))
        t['x'], t['y'] = x, y
        if not g.holding:
            grip(arm, robo.OPEN)
            mv([x, y, zg + 0.07], arm, robo.OPEN, path='line')
            return ('miss',)
        mv([x, y, max(0.885, zg + 0.10)], arm, robo.CLOSE, path='line')
        if st(arm).gripper < 0.012:
            print('  lost after lift', arm)
            grip(arm, robo.OPEN)
            return ('miss',)
        return ('ok', c, zg)

    SLOT_N = {}


    def place_in_basket(arm, b, zg, c=None):
        key = (b, arm)
        i = SLOT_N.get(key, 0)
        SLOT_N[key] = i + 1
        sl = PEN_SLOTS[key] if c == 'pen' else (CAR_SLOTS[key] if c == 'car' else SLOTS[key])
        xd = sl[i % len(sl)]
        zapp = 0.89 if c == 'pen' else min(0.95, max(0.90, 0.85 + (zg - TABLE) + 0.04))
        s0 = st(arm)
        p0 = s0.tcp_pos
        # clamp: turn the finger line onto the carry heading (y) pointing down, then tilt across it
        opts = [(-90.0, 90.0), (90.0, -90.0)]
        yc, rs = min(opts, key=lambda o: abs(wrap180(o[0] - s0.yaw)))
        roll = 0.0
        if s0.pitch > 80 and c in CLAMP:
            rt = mv([p0[0], p0[1], p0[2]], arm, robo.CLOSE, pitch=90, yaw=yc, path='line')
            if rt.steps_used > 0 and rt.orientation_error_deg < 8:
                roll = rs
            else:
                print('  turn miss', arm, (rt.ik_error or '')[:50])
        if st(arm).gripper < 0.012:
            print('  lost on turn', arm)
            LOSS[0] += 1
            grip(arm, robo.OPEN)
            return False
        rolls = [roll, 0.0] if roll else [0.0]
        r = None
        ok = False
        for rl in rolls:
            for pitch in (60, 50):
                if abs(p0[0] - xd) > 0.12:
                    rw = mv([xd, -0.075, zapp], arm, robo.CLOSE, pitch=pitch, yaw=0, roll=rl, path='line')
                    if rw.steps_used == 0:
                        rw = mv([xd, -0.075, zapp], arm, robo.CLOSE, pitch=pitch, yaw=0, roll=rl)
                    if st(arm).gripper < 0.012:
                        break
                r = mv([xd, 0.05, zapp], arm, robo.CLOSE, pitch=pitch, yaw=0, roll=rl, path='line')
                if r.steps_used == 0 and r.ik_error:
                    r = mv([xd, 0.05, zapp], arm, robo.CLOSE, pitch=pitch, yaw=0, roll=rl)
                if r.dist_to_target_m < 0.03 or st(arm).gripper < 0.012:
                    ok = r.dist_to_target_m < 0.03
                    break
            if ok or st(arm).gripper < 0.012:
                break
        if r is None:
            r = mv([xd, 0.05, zapp], arm, robo.CLOSE, pitch=60, yaw=0, roll=0)
        if r.dist_to_target_m > 0.03:
            print('  carry miss', arm, r.path, r.blocked, (r.ik_error or '')[:60], round(r.dist_to_target_m, 3))
        held = st(arm).gripper >= 0.012
        if held:
            FILLED.add(b)
        else:
            LOSS[0] += 1
        fx, fy, fz = r.final_xyz
        grip(arm, robo.OPEN)
        mv([fx, fy - 0.05, fz + 0.03], arm, robo.OPEN, path='line')
        r2 = mv(PARK[arm], arm, robo.OPEN, pitch=60, yaw=0, roll=0, path='line')
        if r2.dist_to_target_m > 0.03:
            mv([fx, fy - 0.08, fz + 0.06], arm, robo.OPEN, path='line')
        print('  placed %s b%d x %.3f r%d (%.3f,%.3f,%.3f)%s steps %d' % (arm, b, xd, roll, fx, fy, fz, '' if held else ' EMPTY', USED[0]))
        return held

    def put_down(arm, xy, zg):
        mv([xy[0], xy[1], max(0.885, zg + 0.10)], arm, robo.CLOSE, pitch=90)
        r = mv([xy[0], xy[1], zg + 0.004], arm, robo.CLOSE, path='line')
        grip(arm, robo.OPEN)
        mv([xy[0], xy[1], zg + 0.08], arm, robo.OPEN, path='line')
        SPOTS.append(xy)
        print('  put down', arm, 'at (%.3f,%.3f) fz %.3f' % (xy[0], xy[1], r.final_xyz[2]))
    _value_getters = {
        'table_z': (lambda: TABLE),
        'tracks': (lambda: TRACKS),
        'bin_x_centers': (lambda: BX),
        'grasp_heights': (lambda: ZG),
        'categories': (lambda: CATS),
        'filled_bins': (lambda: FILLED),
        'bin_slots': (lambda: SLOTS),
        'compact_slots': (lambda: CAR_SLOTS),
        'elongated_slots': (lambda: PEN_SLOTS),
        'half_widths': (lambda: HALF),
        'detection_prompts': (lambda: PROMPTS),
        'park_poses': (lambda: PARK),
        'step_count': (lambda: USED),
    }
    def workspace_info():
        """Return current nominal workspace geometry and live episode-local skill state."""
        return {k: g() for k, g in _value_getters.items()}
    _fn_scan_items = scan
    _fn_scan_items.__name__ = 'scan_items'
    _fn_scan_items.__doc__ = 'Scan tabletop objects, associate detections to persistent tracks, and update track votes.'
    _fn_best_category = best_cat
    _fn_best_category.__name__ = 'best_category'
    _fn_best_category.__doc__ = 'Return (category, score) for a track among candidate categories.'
    _fn_grasp_item = grasp
    _fn_grasp_item.__name__ = 'grasp_item'
    _fn_grasp_item.__doc__ = 'Identify if category is unknown and grasp a tracked tabletop object with arm.'
    _fn_place_in_bin = place_in_basket
    _fn_place_in_bin.__name__ = 'place_in_bin'
    _fn_place_in_bin.__doc__ = 'Carry a held item over bin index b and release into a clear drop slot.'
    _fn_put_down_item = put_down
    _fn_put_down_item.__name__ = 'put_down_item'
    _fn_put_down_item.__doc__ = 'Set a held item down safely at tabletop position xy.'
    return {'queries': {'workspace_info': workspace_info, 'scan_items': _fn_scan_items, 'best_category': _fn_best_category}, 'actions': {'grasp_item': _fn_grasp_item, 'place_in_bin': _fn_place_in_bin, 'put_down_item': _fn_put_down_item}, 'values': _value_getters}


def _build_boundary_recovery(robo, emit, inputs):
    print = emit
    _in_categories = inputs.get('categories', [])
    _bind_basket_recovery_CATS = list(_in_categories) if _in_categories else ['car', 'cam', 'pen', 'watch', 'doll']
    CATS = _bind_basket_recovery_CATS
    TABLE = 0.765


    BUDGET = 1100


    USED = [0]


    LIMIT = [BUDGET]


    PLACED = {}


    REPAIR = [False]


    RSTAT = dict(rounds=0, misplaced=0, drags=0, placed=0, pushes=0, blobs=0, fallback=0)


    PROMPTS = {
        'car': ['toy car', 'red toy car', 'yellow toy car', 'green toy car', 'white toy car', 'toy van',
                'upside down toy car'],
        'watch': ['watch', 'wristwatch', 'black watch', 'silver watch', 'silver ring', 'white watch'],
        'wooden_toy': ['wooden toy', 'wooden animal toy', 'wooden lion toy', 'white toy horse', 'yellow wooden toy',
                       'wooden rabbit', 'brown wooden animal toy'],
        'pepper': ['pepper', 'red pepper', 'green pepper', 'yellow pepper'],
        'chocolate_bar': ['chocolate bar', 'purple chocolate bar', 'red chocolate bar', 'white chocolate bar',
                          'gold chocolate bar', 'candy bar'],
    }


    TALL = ('pepper', 'wooden_toy')


    for c in CATS:
        if c not in PROMPTS:
            PROMPTS[c] = [c.replace('_', ' ')]


    SLOTS = {('left', 0): [-0.25, -0.31, -0.28, -0.34], ('left', 1): [-0.04, -0.08, -0.06, -0.10],
             ('right', 2): [0.25, 0.31, 0.28, 0.34], ('right', 1): [0.04, 0.08, 0.06, 0.10],
             ('right', 0): [-0.225, -0.205, -0.245], ('left', 2): [0.225, 0.205, 0.245]}


    SLOT_I = {}


    CLEAR = {'left': [-0.30, -0.207, 1.10], 'right': [0.30, -0.207, 1.10]}   # park: pitch 60, yaw 0 (out of the head view)


    def mv(xyz, arm, gcmd=0, pitch=None, yaw=None, roll=None, path='auto'):
        r = robo.move_to([float(v) for v in xyz], arm, gripper=gcmd, pitch=pitch, yaw=yaw, roll=roll, path=path)
        USED[0] += int(r.steps_used or 0)
        return r


    def grip(arm, cmd, opening=None):
        if opening is None:
            g = robo.set_gripper(arm, cmd)
        else:
            g = robo.set_gripper(arm, cmd, opening=float(opening))
        USED[0] += int(g.steps_used or 0)
        if g.step is not None:
            USED[0] = max(USED[0], int(g.step))
        if g.step_limit:
            LIMIT[0] = int(g.step_limit)
        return g


    def st(arm):
        s = robo.state()
        return s.left if arm == 'left' else s.right


    def other(arm):
        return 'right' if arm == 'left' else 'left'


    def near0(yaw):
        y = wrap180(yaw)
        if y > 90:
            y -= 180
        if y <= -90:
            y += 180
        return y


    def to_clear(arm):
        p = st(arm).tcp_pos
        if math.dist(p, CLEAR[arm]) < 0.03:
            return True
        if p[2] < 0.86:
            mv([p[0], p[1], 0.90], arm, 0, path='line')
        r = mv(CLEAR[arm], arm, 0, pitch=60, yaw=0, roll=0)
        if r.dist_to_target_m > 0.03:
            h = robo.home(arm)
            USED[0] += int(h.steps_used or 0)
            r = mv(CLEAR[arm], arm, 0, pitch=60, yaw=0, roll=0)
        return r.dist_to_target_m < 0.03


    def hover(arm, x, y, top, gy):
        zh = max(0.85, top + 0.075)
        yaws = [near0(gy), near0(gy) + 180 if near0(gy) <= 0 else near0(gy) - 180]
        for pitch in (90, 75, 60):
            for yaw in yaws:
                r = mv([x, y, zh], arm, 0, pitch=pitch, yaw=yaw)
                if r.ik_error and r.steps_used == 0:
                    continue
                if r.dist_to_target_m < 0.02:
                    return pitch, yaw
        return None, None


    def refine(arm, o):
        cam = 'cam_%s_wrist' % arm
        prompts = [o['prompts'][o['cat']]] + [p for p in PROMPTS[o['cat']][:2] if p != o['prompts'][o['cat']]]
        for p in prompts:
            try:
                s = robo.locate(p, cam)
            except Exception:
                continue
            if not s.found or s.center_xyz is None or (s.score or 0) < 0.25:
                continue
            x, y, z = s.center_xyz
            if math.hypot(x - o['x'], y - o['y']) > 0.04:
                continue
            return dict(x=x, y=y, top=s.top_z, w=s.width_m, gy=s.grasp_yaw if s.grasp_yaw is not None else o['gy'], p=p)
        return None


    def grasp_z(cat, tops):
        tops = [t for t in tops if t]
        top = min(tops) if tops else None
        if cat in ('watch', 'chocolate_bar', 'car'):
            return 0.780
        if cat == 'pepper':
            return 0.792 if top is None else min(0.798, max(0.786, (TABLE + top) / 2 + 0.004))
        if top is None:
            return 0.792
        return min(0.805, max(0.781, (TABLE + top) / 2 + 0.004))


    def grasp(arm, o):
        """Hover, refine, grasp and lift o with arm. Returns 'ok', 'unreach' or None."""
        grip(arm, robo.OPEN, opening=0.85)  # below 0.9 the library takes the exact yaw
        head_top = o['top']
        pitch, yaw = hover(arm, o['x'], o['y'], min(o['top'] or 0.80, 0.83), o['gy'])
        if pitch is None:
            print('  hover unreachable', arm, round(o['x'], 3), round(o['y'], 3))
            return 'unreach'
        rf = refine(arm, o)
        if rf is not None:
            o.update(x=rf['x'], y=rf['y'], w=rf['w'], gy=rf['gy'])
        zg = grasp_z(o['cat'], [head_top, rf['top'] if rf else None])
        if REPAIR[0] and o['cat'] == 'wooden_toy':
            zg = max(zg, 0.793)
        if o.get('inbasket'):
            zg += 0.005   # the basket floor is ~5 mm above the table
        if o.get('zg'):
            zg = o['zg']
        if pitch < 90 and not o.get('zg'):
            zg = max(zg, TABLE + 0.022)
        w = o['w'] if o['w'] else 0.05
        opening = min(0.88, max(0.55, (w + 0.035) / 0.109))
        gy = near0(o['gy'])
        if o['cat'] == 'pepper' and o['y'] > -0.085:
            gy = 0.0  # round: close across x, the fingers stay clear of the basket front
        grip(arm, robo.OPEN, opening=opening)
        cur = st(arm).tcp_pos
        yaw = gy
        r = mv([o['x'], o['y'], max(cur[2], zg + 0.05)], arm, 0, pitch=pitch, yaw=yaw)
        if r.dist_to_target_m > 0.02 or r.orientation_error_deg > 6:
            yaw = gy + (180 if gy <= 0 else -180)
            r = mv([o['x'], o['y'], max(cur[2], zg + 0.05)], arm, 0, pitch=pitch, yaw=yaw)
        r = mv([o['x'], o['y'], zg], arm, 0, pitch=pitch, path='line')
        if r.steps_used == 0 and r.ik_error:
            r = mv([o['x'], o['y'], zg], arm, 0, pitch=pitch)
        g = grip(arm, robo.CLOSE)
        fz = r.final_xyz[2]
        print('  grasp %s %s (%.3f,%.3f) zg %.3f fz %.3f open %.2f gy %.0f %s hold %s w %.3f st %d' % (
            arm, o['cat'][:5], o['x'], o['y'], zg, fz, opening, gy, 'rf' if rf else 'norf', g.holding, g.width_m or 0, USED[0]))
        if not g.holding:
            grip(arm, robo.OPEN)
            mv([o['x'], o['y'], zg + 0.07], arm, robo.OPEN, path='line')
            return 'phantom' if rf is None else None
        return 'ok'


    def drop_plan(arm, b):
        key = (arm, b)
        i = SLOT_I.get(key, 0)
        xd = SLOTS[key][i % len(SLOTS[key])]
        cross = (arm == 'right' and b == 0) or (arm == 'left' and b == 2)
        if cross:
            bx = 0.30 if arm == 'right' else -0.30
            heading = math.degrees(math.atan2(-(xd - bx), 0.035 + 0.45))
            return key, i, xd, 0.035, heading, (30, 20, 10, 0)
        return key, i, xd, 0.045, 0.0, (60, 50, 45)


    def carry_move(arm, xyz, pd, heading, roll):
        """Move a held object on straight lines only (a joint swing flings it): direct line, else via a
        midpoint at a middle pitch, else (last resort) the library's auto path.  None: pose out of reach."""
        r = mv(xyz, arm, robo.CLOSE, pitch=pd, yaw=heading, roll=roll, path='line')
        if r.steps_used > 0 or not r.ik_error:
            return r
        if 'out of reach' in (r.ik_error or '') or 'every solution' in (r.ik_error or ''):
            return None
        p = st(arm).tcp_pos
        mid = [(p[0] + xyz[0]) / 2, (p[1] + xyz[1]) / 2, max(p[2], xyz[2]) + 0.01]
        r1 = mv(mid, arm, robo.CLOSE, pitch=(90 + pd) / 2, yaw=heading, roll=roll, path='line')
        if r1.steps_used > 0:
            r = mv(xyz, arm, robo.CLOSE, pitch=pd, yaw=heading, roll=roll, path='line')
            if r.steps_used > 0 or not r.ik_error:
                return r
        print('  carry swing', arm, (r.ik_error or '')[:80])
        r = mv(xyz, arm, robo.CLOSE, pitch=pd, yaw=heading, roll=roll, path='auto')
        if r.ik_error and r.steps_used == 0:
            return None
        return r


    def carry_and_drop(arm, b, cat):
        """The object is held at the grasp height, pointing down.  Lift while turning the finger line onto the
        carry heading, carry with a pure tilt about the axis across the finger line, release in the basket."""
        key, i, xd, yd, heading, pitches = drop_plan(arm, b)
        tall = cat in TALL
        zd = 0.905 if tall else 0.885
        s = st(arm)
        yaw_now = s.yaw
        opts = [(wrap180(heading - 90), 90), (wrap180(heading + 90), -90)]
        yc, rsign = min(opts, key=lambda t: abs(wrap180(t[0] - yaw_now)))
        p = s.tcp_pos
        zl = zd - 0.005
        r = None
        lifted = False
        if s.pitch > 85:
            for z in (zl, zl - 0.02, 0.86, 0.845):
                r = mv([p[0], p[1], z], arm, robo.CLOSE, pitch=90, yaw=yc, path='line')
                if r.steps_used > 0 and r.dist_to_target_m < 0.02:
                    lifted = True
                    break
        if not lifted:
            # pointing straight down cannot get high here (far reach) or the grasp was tilted: lift as grasped
            print('  lift+turn miss', arm, round(s.pitch), (r.ik_error or '')[:60] if r else None)
            for z in (0.87, 0.85, 0.83):
                q = st(arm).tcp_pos
                r = mv([q[0], q[1], z], arm, robo.CLOSE, path='line')
                if r.steps_used > 0:
                    break
        if st(arm).gripper < 0.008:
            print('  lost after lift', arm)
            grip(arm, robo.OPEN)
            return False
        ok = None
        r = None
        for rs in (rsign, -rsign, 0):
            for pd in pitches:
                r = carry_move(arm, [xd, yd, zd], pd, heading, rs)
                if r is None:
                    continue
                if r.dist_to_target_m <= 0.03:
                    ok = (pd, rs)
                    break
                if st(arm).gripper < 0.008:
                    break
            if ok is not None or st(arm).gripper < 0.008:
                break
        if st(arm).gripper < 0.008:
            print('  lost in carry', arm, 'at', [round(v, 3) for v in r.final_xyz])
            grip(arm, robo.OPEN)
            return False
        if ok is None:
            # could not get there: put it back on the table under the gripper, let the other arm try
            q = st(arm).tcp_pos
            print('  carry fail', arm, b, [round(v, 3) for v in q], r.ik_error if r else None)
            mv([q[0], min(q[1], -0.09), 0.87], arm, robo.CLOSE, pitch=90)
            q = st(arm).tcp_pos
            mv([q[0], q[1], 0.80 if tall else 0.79], arm, robo.CLOSE, path='line')
            grip(arm, robo.OPEN)
            mv([q[0], q[1], 0.87], arm, robo.OPEN, path='line')
            return 'unreach'
        SLOT_I[key] = i + 1
        PLACED[cat] = PLACED.get(cat, 0) + 1
        if REPAIR[0]:
            RSTAT['placed'] += 1
        fx, fy, fz = r.final_xyz
        grip(arm, robo.OPEN)
        hy = math.radians(heading)
        mv([fx + 0.06 * math.sin(hy), fy - 0.06 * math.cos(hy), fz + 0.03], arm, robo.OPEN, path='line')
        print('  placed %s b%d x %.3f pitch/roll %s final (%.3f,%.3f,%.3f) steps %d' % (arm, b, xd, ok, fx, fy, fz, USED[0]))
        return True


    def process(o, arm):
        b = CATS.index(o['cat'])
        res = grasp(arm, o)
        if res != 'ok':
            return res
        return carry_and_drop(arm, b, o['cat'])


    BX = [-0.28, 0.0, 0.28]


    def wall_risk(o):
        g = math.radians(near0(o['gy']))
        w = o['w'] if o['w'] else 0.05
        half = min(0.048, max(0.03, (w + 0.035) / 2)) + 0.008
        return o['y'] + half * abs(math.sin(g)) > -0.040


    DRAG_SPOTS = []


    def drag_back(arm, o):
        x, y = o['x'], o['y']
        DRAG_SPOTS.append((x, y))
        grip(arm, robo.OPEN)
        zg = 0.781 if o['cat'] not in TALL else max(0.788, min(0.80, grasp_z(o['cat'], [o['top']])))
        r = mv([x, y - 0.036, 0.86], arm, robo.OPEN, pitch=65, yaw=0, roll=0)
        if r.dist_to_target_m > 0.02 or (r.ik_error and r.steps_used == 0):
            print('  drag: no approach', arm, round(x, 3), round(y, 3))
            return None
        rf = refine(arm, o)
        if rf is not None:
            x, y = rf['x'], rf['y']
        yb = y - 0.006
        mv([x, yb, 0.84], arm, robo.OPEN, pitch=65, yaw=0, roll=0, path='line')
        r = mv([x, yb, zg], arm, robo.OPEN, pitch=65, yaw=0, roll=0, path='line')
        fz = r.final_xyz[2]
        g = grip(arm, robo.CLOSE)
        ty = max(y - 0.10, -0.22)
        r2 = mv([x, ty, fz + 0.003], arm, robo.CLOSE, pitch=65, yaw=0, roll=0, path='line')
        grip(arm, robo.OPEN)
        q = st(arm).tcp_pos
        mv([q[0], q[1] - 0.03, 0.88], arm, robo.OPEN, path='line')
        RSTAT['drags'] += 1
        print('  drag %s %s (%.3f,%.3f) %s fz %.3f hold %s -> (%.3f,%.3f) st %d' % (
            arm, o['cat'][:5], x, y, 'rf' if rf else 'norf', fz, g.holding, r2.final_xyz[0], r2.final_xyz[1], USED[0]))
        if rf is None and not g.holding:
            return 'phantom'
        return 'moved'


    def rim_objects():
        out = []
        for cat in CATS:
            for p in PROMPTS[cat][:4]:
                try:
                    s = robo.locate(p)
                except Exception:
                    continue
                if not s.found or s.center_xyz is None or (s.score or 0) < 0.3:
                    continue
                x, y, z = s.center_xyz
                if not (-0.075 < y < 0.02 and z > 0.805 and -0.42 < x < 0.42):
                    continue
                if abs(x - BX[CATS.index(cat)]) > 0.115:
                    continue
                if all(math.hypot(x - o['x'], y - o['y']) > 0.04 for o in out):
                    out.append(dict(x=x, y=y, z=z, cat=cat, p=p))
        return out


    def push_in(o):
        arm = 'left' if o['x'] < 0 else 'right'
        to_clear(other(arm))
        grip(arm, robo.CLOSE)
        x, y = o['x'], o['y']
        r = mv([x, y - 0.07, 0.90], arm, robo.CLOSE, pitch=60, yaw=0, roll=0)
        if r.dist_to_target_m > 0.02:
            print('  push: no approach', arm, round(x, 3), round(y, 3))
            grip(arm, robo.OPEN)
            to_clear(arm)
            return
        RSTAT['pushes'] += 1
        mv([x, y - 0.07, 0.852], arm, robo.CLOSE, pitch=60, yaw=0, roll=0, path='line')
        r = mv([x, max(y + 0.06, 0.04), 0.852], arm, robo.CLOSE, pitch=60, yaw=0, roll=0, path='line')
        print('  push %s %s (%.3f,%.3f,%.3f) -> %s st %d' % (arm, o['cat'][:5], x, y, o['z'],
              [round(v, 3) for v in r.final_xyz], USED[0]))
        mv([x, y - 0.03, 0.92], arm, robo.CLOSE, path='line')
        grip(arm, robo.OPEN)
        to_clear(arm)


    def wall_objects():
        """Objects resting on a basket wall / rim (lost in a carry): seen by the head camera at y > -0.06 with the
        centre above 0.83 (objects inside a basket sit at 0.77-0.82), and not lying inside their own basket."""
        out = []
        for cat in CATS:
            for p in PROMPTS[cat]:
                try:
                    s = robo.locate(p)
                except Exception:
                    continue
                if not s.found or s.center_xyz is None or (s.score or 0) < 0.35:
                    continue
                x, y, z = s.center_xyz
                if not (-0.45 < x < 0.45 and -0.06 < y < 0.13 and 0.83 < z < 0.93):
                    continue
                b = CATS.index(cat)
                if abs(x - BX[b]) < 0.095 and 0.0 < y < 0.11:
                    continue   # inside its own basket (on another object): fine for the check
                for o in out:
                    if math.hypot(o['x'] - x, o['y'] - y) < 0.04:
                        if s.score > o['sc']:
                            o.update(cat=cat, sc=float(s.score), p=p)
                        break
                else:
                    out.append(dict(x=x, y=y, z=z, top=s.top_z, w=s.width_m, cat=cat, sc=float(s.score), p=p,
                                    gy=s.grasp_yaw if s.grasp_yaw is not None else 0.0))
        print(' WALL', ' '.join('%s(%.2f,%.2f,%.3f)%.2f' % (o['cat'][:5], o['x'], o['y'], o['z'], o['sc']) for o in out))
        return out


    def take_wall(o):
        arm = 'left' if o['x'] < 0 else 'right'
        to_clear(other(arm))
        top = o['top'] if o['top'] else o['z'] + 0.015
        zg = max(0.80, min(o['z'], top - 0.012))
        q = dict(x=o['x'], y=o['y'], top=min(top, 0.83), w=o['w'], gy=o['gy'], cat=o['cat'], sc=o['sc'],
                 prompts={o['cat']: o['p']}, votes={o['cat']: o['sc']}, zg=zg)
        RSTAT['wall'] = RSTAT.get('wall', 0) + 1
        try:
            res = process(q, arm)
        except Exception as e:
            print('  ERR', repr(e)[:120])
            res = False
        print(' WALLTAKE %s (%.2f,%.2f) zg %.3f -> %s' % (o['cat'][:5], o['x'], o['y'], zg, res))
        to_clear(arm)
        return res
    _value_getters = {
        'table_z': (lambda: TABLE),
        'bin_x_centers': (lambda: BX),
        'recovery_slots': (lambda: SLOTS),
        'drag_spots': (lambda: DRAG_SPOTS),
        'recovery_status': (lambda: RSTAT),
        'detection_prompts': (lambda: PROMPTS),
        'step_count': (lambda: USED),
    }
    def workspace_info():
        """Return current nominal workspace geometry and live episode-local skill state."""
        return {k: g() for k, g in _value_getters.items()}
    _fn_check_wall_risk = wall_risk
    _fn_check_wall_risk.__name__ = 'check_wall_risk'
    _fn_check_wall_risk.__doc__ = "Check whether a straight-down grasp on item o (with 'gy' key) risks hitting a front bin wall."
    _fn_detect_rim_items = rim_objects
    _fn_detect_rim_items.__name__ = 'detect_rim_items'
    _fn_detect_rim_items.__doc__ = 'Detect objects resting precariously on a bin rim.'
    _fn_detect_wall_items = wall_objects
    _fn_detect_wall_items.__name__ = 'detect_wall_items'
    _fn_detect_wall_items.__doc__ = 'Detect dropped objects resting on or against bin walls (y > -0.06, center z > 0.83).'
    _fn_drag_from_wall = drag_back
    _fn_drag_from_wall.__name__ = 'drag_from_wall'
    _fn_drag_from_wall.__doc__ = "Lean in at pitch 65, close, and slide an object 10 cm toward the robot (never carry from this grasp). Returns 'moved', 'phantom', or failure."
    _fn_push_into_bin = push_in
    _fn_push_into_bin.__name__ = 'push_into_bin'
    _fn_push_into_bin.__doc__ = 'Nudge a rim-perched object inward into its target bin.'
    _fn_retrieve_wall_item = take_wall
    _fn_retrieve_wall_item.__name__ = 'retrieve_wall_item'
    _fn_retrieve_wall_item.__doc__ = 'Retrieve an object resting on a container wall (returned by detect_wall_items) for re-placement.'
    return {'queries': {'workspace_info': workspace_info, 'check_wall_risk': _fn_check_wall_risk, 'detect_rim_items': _fn_detect_rim_items, 'detect_wall_items': _fn_detect_wall_items}, 'actions': {'drag_from_wall': _fn_drag_from_wall, 'push_into_bin': _fn_push_into_bin, 'retrieve_wall_item': _fn_retrieve_wall_item}, 'values': _value_getters}


def _build_dense_packing(robo, emit, inputs):
    print = emit
    TABLE_Z = 0.765


    WALL_TOP = TABLE_Z + 0.100          # box asset: walls 10 cm high, flaps only on the two short ends


    WALL_OFF = 0.081                    # near wall's bottom edge -> box centre, along the box's local x


    BASES = {'left': (-0.30, -0.45), 'right': (0.30, -0.45)}


    OPEN, CLOSE, KEEP = robo.OPEN, robo.CLOSE, robo.KEEP


    STEPS = [0]


    LIMIT = [1300]


    WIND = [0.0]


    PAIR = [False]


    def say(*a):
        print(*a)


    def wrap(a):
        return (a + 180.0) % 360.0 - 180.0


    def dirv(deg):
        return np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg))])


    def arm_st(arm):
        return robo.state().arm(arm)


    def mv(arm, xyz, pitch=None, yaw=None, grip=KEEP, path='line', roll=0.0, quiet=False):
        xyz = [float(v) for v in xyz]
        try:
            m = robo.move_to(xyz, arm=arm, gripper=grip, pitch=pitch, yaw=yaw, roll=roll, path=path)
        except ValueError as e:
            say('  mv ValueError', e)
            return None
        STEPS[0] += m.steps_used
        if not m.reached and not quiet:
            say(f'  mv {arm[0]} ({xyz[0]:+.3f},{xyz[1]:+.3f},{xyz[2]:.3f}) p{pitch} y{yaw} {path}: d={m.dist_to_target_m:.3f} '
                f'o={m.orientation_error_deg:.0f} blk={int(m.blocked)} st={m.steps_used} ik={(m.ik_error or "")[:70]}')
        return m


    def fyaw(arm):
        """The finger line's heading near pitch 90 (column 1 of the end effector's rotation), else the state's yaw."""
        st = arm_st(arm)
        if st.pitch < 75:
            return st.yaw
        w, x, y, z = [float(v) for v in st.eef_quat]
        return math.degrees(math.atan2(-(1 - 2 * (x * x + z * z)), -(2 * (x * y - z * w))))


    def ok(m):
        return m is not None and m.reached


    def grip(arm, cmd, opening=None):
        g = robo.set_gripper(arm, cmd, opening=opening) if opening is not None else robo.set_gripper(arm, cmd)
        STEPS[0] += g.steps_used
        if g.step is not None:
            STEPS[0] = int(g.step)
        if g.step_limit:
            LIMIT[0] = int(g.step_limit)
        return g


    def home(arm):
        h = robo.home(arm)
        STEPS[0] += h.steps_used
        if not h.reached:
            h = robo.home(arm)
            STEPS[0] += h.steps_used
        return h


    def cam(name):
        m = robo.camera_meta(name)
        return np.array(m['intrinsic_matrix'], float), np.array(m['extrinsic_matrix'], float)


    def on_plane(K, E, rows, cols, z):
        rows = np.asarray(rows, float) + 0.5
        cols = np.asarray(cols, float) + 0.5
        d = np.stack([(cols - K[0, 2]) / K[0, 0], -(rows - K[1, 2]) / K[1, 1], -np.ones(len(rows))], 1) @ E[:3, :3].T
        s = (z - E[2, 3]) / d[:, 2]
        return E[:3, 3][None, :] + d * s[:, None]


    def box_mask(im):
        im = im.astype(np.int32)
        r, g, b = im[..., 0], im[..., 1], im[..., 2]
        return (r > 80) & (g * 100 > 66 * r) & (g - b > 25) & (r - g < 70) & (r - g > 5)


    def measure_box():
        """Box pose from the head image: the near wall's bottom edge (lowest cardboard pixel per column) fitted
        as a line on the table; centre = its middle moved WALL_OFF inwards."""
        K, E = cam('cam_head')
        im = robo.image('cam_head')
        hint = None
        try:
            sg = robo.segment('cardboard box')
            if sg.found:
                hint = sg.centroid
        except Exception:
            pass
        m = cv2.morphologyEx(box_mask(im).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, stt, cen = cv2.connectedComponentsWithStats(m, 8)
        best = None
        for i in range(1, n):
            a = stt[i, cv2.CC_STAT_AREA]
            if a < 800:
                continue
            d = 0.0 if hint is None else math.hypot(cen[i][1] - hint[0], cen[i][0] - hint[1])
            key = a - 20.0 * d
            if best is None or key > best[0]:
                best = (key, i)
        if best is None:
            return None
        comp = lab == best[1]
        cols = np.nonzero(comp.any(0))[0]
        low = np.array([np.nonzero(comp[:, c])[0].max() for c in cols])
        P = on_plane(K, E, low, cols, TABLE_Z)[:, :2]
        keep = np.ones(len(P), bool)
        a = b = 0.0
        for it in range(8):
            A = np.c_[P[keep, 0], np.ones(keep.sum())]
            a, b = np.linalg.lstsq(A, P[keep, 1], rcond=None)[0]
            res = P[:, 1] - (a * P[:, 0] + b)
            keep = res < (0.006 if it > 2 else 0.02)
            if keep.sum() < 10:
                return None
        xs = P[keep, 0]
        x0, x1 = float(np.percentile(xs, 1)), float(np.percentile(xs, 99))
        ang = math.degrees(math.atan(a))
        u = dirv(ang)
        nrm = np.array([-u[1], u[0]])
        p0 = np.array([x0, a * x0 + b])
        p1 = np.array([x1, a * x1 + b])
        span = float(np.linalg.norm(p1 - p0))
        mid = 0.5 * (p0 + p1)
        if span < 0.16:   # one end hidden: trust the end that is further from the hint? keep the middle, warn
            say(f'BOX warning: near-wall span only {span:.3f}')
        c = mid + WALL_OFF * nrm
        axis = wrap(ang + 180.0)          # the box's long axis, the direction that points towards -x
        return dict(x=float(c[0]), y=float(c[1]), axis=axis, span=span)


    PROMPTS = {
        'car': ['toy car', 'car', 'model car'],
        'brush': ['electric toothbrush', 'toothbrush'],
        'hammer': ['hammer'],
        'shoe': ['shoe', 'sneaker'],
    }


    PARTS_WRIST = {
        'hammer': [('the head of the hammer', 1.0)],
        'brush': [('the bristles of the toothbrush', 1.0)],
        'shoe': [('the opening of the shoe', -1.0), ('the toe of the shoe', 1.0)],
        'car': [('the windshield of the toy car', 1.0), ('the front bumper of the toy car', 0.3),
                ('the headlights of the toy car', 0.3), ('the taillights of the toy car', -0.3),
                ('the rear window of the toy car', -0.3)],
    }


    PARTS_HEAD = {
        'hammer': [('the head of the hammer', 1.0)],
        'brush': [('the bristles of the toothbrush', 1.0)],
        'shoe': [('the toe of the shoe', 0.5)],
        'car': [],
    }


    def locate_cat(cat, camera, near=None, maxd=0.08):
        best = None
        for p in PROMPTS[cat]:
            try:
                s = robo.locate(p, camera=camera)
            except Exception:
                continue
            if not (s.found and s.center_xyz is not None and s.long_axis_deg is not None):
                continue
            if near is not None and math.hypot(s.center_xyz[0] - near[0], s.center_xyz[1] - near[1]) > maxd:
                continue
            if best is None or (s.score or 0) > (best.score or 0):
                best = s
            if (s.score or 0) > 0.85:
                break
        return best


    def part_votes(cat, camera, cx, cy, ax, L, h, table):
        K, E = cam(camera)
        u = dirv(ax)
        zc = TABLE_Z + 0.5 * h
        tot, txt = 0.0, []
        seen = {}
        for prompt, w in table[cat]:
            try:
                g = robo.segment(prompt, camera=camera)
            except Exception:
                continue
            if not g.found or g.centroid is None:
                continue
            p = on_plane(K, E, [g.centroid[0]], [g.centroid[1]], zc)[0]
            d = float(np.dot(p[:2] - np.array([cx, cy]), u))
            lat = float(abs(np.dot(p[:2] - np.array([cx, cy]), np.array([-u[1], u[0]]))))
            if abs(d) > 0.7 * L or lat > 0.08:
                txt.append(f'{prompt.split()[1][:5]}:far')
                continue
            v = w * (g.score or 0.0) * max(-1.0, min(1.0, d / 0.02))
            if 'windshield' in prompt:
                WIND[0] = float(g.score or 0.0)
            seen[prompt.split()[1]] = (d, v)
            tot += v
            txt.append(f'{prompt.split()[1][:5]}:{d * 100:+.1f}/{g.score:.2f}')
        PAIR[0] = (cat == 'car' and 'windshield' in seen and 'rear' in seen and seen['windshield'][0] * seen['rear'][0] < 0
                   and abs(seen['windshield'][0] - seen['rear'][0]) > 0.02)
        if cat == 'car' and 'windshield' in seen and 'rear' in seen and abs(seen['windshield'][0] - seen['rear'][0]) < 0.01:
            # the two prompts found the same window: neither tells the front
            tot -= seen['windshield'][1] + seen['rear'][1]
            WIND[0] = 0.0
            txt.append('(wind=rear: dropped)')
        return tot, ' '.join(txt)


    GRASP_H = {'hammer': 0.017, 'brush': 0.017, 'car': None, 'shoe': 0.028}


    def grasp_h(o):
        if o['cat'] == 'car':
            frac = 0.55 if not o.get('low_grasp') else 0.38
            return min(0.030, max(0.015, frac * o['h']))
        if o['cat'] == 'shoe' and o.get('low_grasp'):
            return 0.040          # the sole slipped: pinch the upper instead
        return GRASP_H[o['cat']]


    def grasp_offset(o):
        """grasp point along the long axis, from the footprint centre towards the front (m)."""
        return {'hammer': 0.02, 'brush': -0.01, 'car': 0.0, 'shoe': 0.0}[o['cat']]


    def dark_offset(camname, o):
        """Where the dark parts (windows, roof, spoiler) of the object lie along its long axis, in the latest
        image of a wrist camera looking down on it: mean offset of dark pixels / half length (+: towards +axis)."""
        K, E = cam(camname)
        im = robo.image(camname)
        rr, cc = np.mgrid[0:im.shape[0]:2, 0:im.shape[1]:2]
        P = on_plane(K, E, rr.ravel(), cc.ravel(), TABLE_Z + 0.5 * o['h'])
        u = dirv(o['ax'])
        n = np.array([-u[1], u[0]])
        d = P[:, :2] - np.array([o['x'], o['y']])
        along, across = d @ u, d @ n
        inside = (np.abs(along) < 0.5 * o['L']) & (np.abs(across) < 0.5 * max(o['W'], 0.04))
        mx = im[::2, ::2].reshape(-1, 3).max(1)
        dark = inside & (mx < 60)
        if inside.sum() < 200 or dark.sum() < 30:
            return 0.0, 0.0
        return float(along[dark].mean() / (0.5 * o['L'])), float(dark.sum() / inside.sum())


    def look_and_refine(o, arm):
        """Straight-down wrist view (pitch 60, camera 7.75 cm above and 1.4 cm ahead of the grasp point):
        wrist locate + part prompts.  Returns True if the view pose was reached."""
        zt = max(o['top'], TABLE_Z + 0.03) + 0.10
        m = go(arm, [o['x'], o['y'] - 0.014, zt], pitch=60, yaw=0.0, grip=OPEN)
        if not ok(m):
            return False
        camname = 'cam_left_wrist' if arm == 'left' else 'cam_right_wrist'
        s = locate_cat(o['cat'], camname, near=(o['x'], o['y']), maxd=0.07)
        if s is not None:
            o['x'], o['y'] = s.center_xyz[0], s.center_xyz[1]
            if abs(wrap(2 * (s.long_axis_deg - o['ax']))) < 60 or o['L'] < 0.05 or s.views >= 2:
                o['ax'] = s.long_axis_deg
            if s.views >= 2 and s.height_m and 0.01 < s.height_m < 0.12:
                o['h'] = s.height_m
                o['top'] = s.top_z
            o['L'] = max(o['L'], s.length_m or 0.0)
            if s.width_m:
                o['W'] = s.width_m
        WIND[0] = 0.0
        PAIR[0] = False
        v, txt = part_votes(o['cat'], camname, o['x'], o['y'], o['ax'], o['L'], o['h'], PARTS_WRIST)
        o['wind_score'] = WIND[0]
        o['wr_pair'] = PAIR[0]
        if o['cat'] == 'car':
            # the windshield answers well on most cars; where it is weak or absent, the dark mass (canopy,
            # rear window, spoiler) lies towards the rear of the standard-half cars
            off, frac = dark_offset(camname, o)
            ws = o.get('wind_score', 0.0)
            txt += f' dark:{off:+.2f}/{frac:.2f}'
            pair = o.get('wr_pair', False)
            if ws < 0.55 and abs(off) > 0.05 and frac >= 0.12 and not pair:
                v = -max(-1.0, min(1.0, off / 0.15))
                txt += ' (dark decides)'
        o['vote_w'] = v
        o['vote_txt_w'] = txt
        return True


    def relocate(o, arm):
        """Object out of every pitch-90 reach (far middle of the table): grasp it at a tilt along its long axis,
        carry it towards the robot without turning it, put it down there."""
        hz = grasp_h(o)
        bx, by = BASES[arm]
        for heading in (o['ax'], wrap(o['ax'] + 180.0)):
            aw = dirv(heading)
            if aw[1] < -0.2:       # pointing back towards the robot: skip
                continue
            yaw = wrap(heading - 90.0)
            for pitch in (75, 60):
                m = mv(arm, [o['x'], o['y'], TABLE_Z + hz + 0.07], pitch=pitch, yaw=yaw, grip=OPEN, path='auto', quiet=True)
                if not ok(m):
                    continue
                mv(arm, [o['x'], o['y'], TABLE_Z + max(hz, 0.016)], pitch=pitch, yaw=yaw, grip=OPEN, path='line')
                g = grip(arm, CLOSE)
                if not g.holding:
                    grip(arm, OPEN)
                    mv(arm, [o['x'], o['y'], TABLE_Z + hz + 0.07], pitch=pitch, yaw=yaw, grip=OPEN, path='line')
                    continue
                mv(arm, [o['x'], o['y'], TABLE_Z + hz + 0.06], pitch=pitch, yaw=yaw, grip=CLOSE, path='line')
                nx = o['x'] + (0.0 if abs(o['x']) > 0.12 else (0.10 if arm == 'right' else -0.10))
                ny = -0.17
                mv(arm, [nx, ny, TABLE_Z + hz + 0.06], pitch=pitch, yaw=yaw, grip=CLOSE, path='line')
                mv(arm, [nx, ny, TABLE_Z + max(hz, 0.016) + 0.006], pitch=pitch, yaw=yaw, grip=CLOSE, path='line')
                grip(arm, OPEN)
                mv(arm, [nx, ny, TABLE_Z + hz + 0.08], pitch=pitch, yaw=yaw, grip=OPEN, path='line')
                say(f"  relocated {o['cat']} ({o['x']:+.3f},{o['y']:+.3f}) -> ({nx:+.3f},{ny:+.3f}) pitch {pitch}")
                o['x'], o['y'] = nx, ny
                return True
        return False


    def decide_front(o):
        v = o.get('vote_h', 0.0) + o.get('vote_w', 0.0)
        o['front'] = o['ax'] if v >= 0 else wrap(o['ax'] + 180.0)
        say(f"FRONT {o['cat']} ax={o['ax']:+.0f} vote={v:+.2f} -> front={o['front']:+.0f} | head {o.get('vote_txt_h', '')} | wrist {o.get('vote_txt_w', '')}")


    def find_objects():
        """Head-camera locate of the four objects; objects not found there (the arms hide parts of the table,
        and a white object can be confused with them) are searched from survey poses of the wrist cameras."""
        found = {}
        for cat in ['car', 'shoe', 'brush', 'hammer']:
            s = locate_cat(cat, 'cam_head')
            if s is not None and all(math.hypot(s.center_xyz[0] - q.center_xyz[0], s.center_xyz[1] - q.center_xyz[1]) > 0.04
                                     for q, _ in found.values()):
                found[cat] = (s, 'cam_head')
        missing = [c for c in ['car', 'shoe', 'brush', 'hammer'] if c not in found]
        if missing:
            say('head camera missed', missing)
            for arm, pose in (('left', [-0.30, -0.19, 1.00]), ('right', [0.30, -0.19, 1.00])):
                if not missing:
                    break
                m = mv(arm, pose, pitch=60, yaw=0.0, grip=OPEN, path='auto')
                camname = 'cam_left_wrist' if arm == 'left' else 'cam_right_wrist'
                for cat in list(missing):
                    s = locate_cat(cat, camname)
                    if s is not None and all(math.hypot(s.center_xyz[0] - q.center_xyz[0], s.center_xyz[1] - q.center_xyz[1]) > 0.04
                                             for q, _ in found.values()):
                        found[cat] = (s, camname)
                        missing.remove(cat)
                home(arm)
        objs = []
        for cat in ['car', 'shoe', 'brush', 'hammer']:
            if cat not in found:
                say('OBJ', cat, 'not found')
                continue
            s, camname = found[cat]
            o = dict(cat=cat, x=s.center_xyz[0], y=s.center_xyz[1], ax=s.long_axis_deg, L=s.length_m or 0.1,
                     W=s.width_m or 0.03, h=s.height_m or 0.03, top=s.top_z or TABLE_Z + 0.03)
            if o['h'] < 0.012 or o['h'] > 0.12:
                o['h'] = {'car': 0.04, 'shoe': 0.07, 'brush': 0.022, 'hammer': 0.018}[cat]
                o['top'] = TABLE_Z + o['h']
            if camname == 'cam_head':
                v, txt = part_votes(cat, 'cam_head', o['x'], o['y'], o['ax'], o['L'], o['h'], PARTS_HEAD)
                o['vote_h'], o['vote_txt_h'] = v, txt
            objs.append(o)
            say(f"OBJ {cat} ({o['x']:+.3f},{o['y']:+.3f}) ax={o['ax']:+.0f} L={o['L']:.3f} h={o['h']:.3f} v={s.views} sc={s.score:.2f} {camname}")
        return objs


    def box_from_locate(sb):
        a = sb.long_axis_deg % 180.0
        if a > 90.0:
            a -= 180.0
        return dict(x=float(sb.center_xyz[0]), y=float(sb.center_xyz[1]), axis=180.0 + max(-30.0, min(30.0, a)), span=0.0)


    def measure_box_all(place_hint=None, use_wall=True):
        """Near-wall fit (cardboard colour) when it agrees with SAM3; else locate the box from a wrist camera
        looking straight down on it."""
        sb = None
        try:
            sb = robo.locate('cardboard box')
        except Exception:
            pass
        have = sb is not None and sb.found and sb.center_xyz is not None and sb.long_axis_deg is not None
        b = measure_box() if use_wall else None
        if b is not None:
            sane = -0.36 < b['x'] < 0.36 and -0.14 < b['y'] < 0.06 and 0.15 < b['span'] < 0.25
            near = (not have) or sb.views < 2 or math.hypot(b['x'] - sb.center_xyz[0], b['y'] - sb.center_xyz[1]) < 0.08
            if sane and near:
                b['src'] = 'wall'
                return b
            say(f"BOX wall fit rejected ({b['x']:+.3f},{b['y']:+.3f}) span={b['span']:.3f}")
        if not have:
            return None
        b0 = box_from_locate(sb)
        say(f"BOX head locate ({b0['x']:+.3f},{b0['y']:+.3f}) ax={sb.long_axis_deg:+.0f} v={sb.views}")
        arm = 'right' if b0['x'] >= 0 else 'left'
        for z in (1.00, 0.97, 0.94):
            m = mv(arm, [b0['x'], b0['y'] - 0.014, z], pitch=60, yaw=0.0, grip=OPEN, path='auto', quiet=True)
            if ok(m):
                break
        if ok(m):
            camname = 'cam_left_wrist' if arm == 'left' else 'cam_right_wrist'
            try:
                sw = robo.locate('cardboard box', camera=camname)
            except Exception:
                sw = None
            if sw is not None and sw.found and sw.center_xyz is not None and sw.long_axis_deg is not None and \
                    math.hypot(sw.center_xyz[0] - b0['x'], sw.center_xyz[1] - b0['y']) < 0.15:
                b1 = box_from_locate(sw)
                say(f"BOX wrist locate ({b1['x']:+.3f},{b1['y']:+.3f}) ax={sw.long_axis_deg:+.0f} v={sw.views} h={sw.height_m}")
                if abs(wrap(2 * (sw.long_axis_deg - sb.long_axis_deg))) > 40:
                    b1['axis'] = b0['axis']
                b1['src'] = 'wrist'
                home(arm)
                return b1
        home(arm)
        b0['src'] = 'head'
        return b0


    def to_pixel(K, E, P):
        """World point -> (row, col) in the camera image (inverse of on_plane)."""
        Pc = (np.asarray(P, float) - E[:3, 3]) @ E[:3, :3]
        col = K[0, 2] + K[0, 0] * Pc[0] / -Pc[2] - 0.5
        row = K[1, 2] - K[1, 1] * Pc[1] / -Pc[2] - 0.5
        return row, col


    def lowest_points(comp, K, E):
        cols = np.nonzero(comp.any(0))[0]
        if len(cols) < 20:
            return None
        low = np.array([np.nonzero(comp[:, c])[0].max() for c in cols])
        P = on_plane(K, E, low, cols, TABLE_Z)[:, :2]
        return P[np.argsort(P[:, 0])]


    def fit3(P, min_span):
        """RANSAC lines through the bottom-edge points; the near wall's bottom edge is the long line closest to the
        robot (the outward flap's lower edge is the other long one).  A run shorter than the wall (an arm hides one
        end) keeps the end away from the arm on the box's side."""
        if P is None or len(P) < 20:
            return None
        n = len(P)
        rng = np.random.default_rng(0)
        L = []
        for it in range(400):
            i, j = rng.choice(n, 2, replace=False)
            if abs(P[j, 0] - P[i, 0]) < 0.03:
                continue
            a = (P[j, 1] - P[i, 1]) / (P[j, 0] - P[i, 0])
            if abs(a) > 0.6:
                continue
            b = P[i, 1] - a * P[i, 0]
            xs = P[np.abs(P[:, 1] - (a * P[:, 0] + b)) / math.sqrt(1 + a * a) < 0.004, 0]
            if len(xs) < 10:
                continue
            cut = np.nonzero(np.diff(xs) > 0.015)[0]
            st = np.r_[0, cut + 1]
            en = np.r_[cut, len(xs) - 1]
            k = int(np.argmax(xs[en] - xs[st]))
            L.append((float(xs[en[k]] - xs[st[k]]), a, b, float(xs[st[k]]), float(xs[en[k]])))
        if not L:
            return None
        def midy(t):
            return t[1] * 0.5 * (t[3] + t[4]) + t[2]
        pool = [t for t in L if 0.17 <= t[0] <= 0.215] or [t for t in L if min_span <= t[0] < 0.17]
        if not pool:
            return None
        ymin = min(midy(t) for t in pool)
        sp, a, b, x0, x1 = max([t for t in pool if midy(t) < ymin + 0.01], key=lambda t: t[0])
        m = (P[:, 0] >= x0) & (P[:, 0] <= x1) & (np.abs(P[:, 1] - (a * P[:, 0] + b)) < 0.004)
        if m.sum() >= 10:
            a, b = np.linalg.lstsq(np.c_[P[m, 0], np.ones(m.sum())], P[m, 1], rcond=None)[0]
        ang = math.degrees(math.atan(a))
        u = dirv(ang)
        nrm = np.array([-u[1], u[0]])
        p0 = np.array([x0, a * x0 + b])
        p1 = np.array([x1, a * x1 + b])
        span = float(np.linalg.norm(p1 - p0))
        if span < 0.17:
            mid = p0 + 0.0965 * u if 0.5 * (x0 + x1) > 0 else p1 - 0.0965 * u
        else:
            mid = 0.5 * (p0 + p1)
        c = mid + WALL_OFF * nrm
        return dict(x=float(c[0]), y=float(c[1]), axis=wrap(ang + 180.0), span=span)


    def measure_box3(first=True):
        K, E = cam('cam_head')
        im = robo.image('cam_head')
        sg = None
        try:
            sg = robo.segment('cardboard box')
        except Exception:
            sg = None
        rect = None
        if sg is not None and sg.found and sg.box is not None:
            c0, r0, c1, r1 = [float(v) for v in sg.box]
            rect = (max(0.0, c0), max(0.0, r0), min(639.0, c1), min(479.0, r1))
        hint = sg.centroid if (sg is not None and sg.found) else None

        def inside(b):
            if rect is None:
                return True
            r, c = to_pixel(K, E, [b['x'], b['y'], TABLE_Z + 0.05])
            return rect[0] - 10 <= c <= rect[2] + 10 and rect[1] - 10 <= r <= rect[3] + 10

        ymax = 0.03 if first else 0.14

        def sane(b):
            return (b is not None and -0.36 < b['x'] < 0.36 and -0.12 < b['y'] < ymax
                    and abs(wrap(b['axis'] - 180.0)) < 40 and inside(b))

        m = cv2.morphologyEx(box_mask(im).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, stt, cen = cv2.connectedComponentsWithStats(m, 8)
        best = None
        for i in range(1, n):
            a = stt[i, cv2.CC_STAT_AREA]
            if a < 7000 or a > 26000:
                continue
            d = 0.0 if hint is None else math.hypot(cen[i][1] - hint[0], cen[i][0] - hint[1])
            key = a - 20.0 * d
            if best is None or key > best[0]:
                best = (key, i)
        if best is not None:
            b = fit3(lowest_points(lab == best[1], K, E), 0.14)
            if sane(b):
                b['src'] = 'wall'
                b['how'] = 'colour'
                return b
            if b is not None:
                say(f"  colour fit rejected ({b['x']:+.3f},{b['y']:+.3f}) ax={b['axis']:+.0f} span={b['span']:.3f}")
        if rect is not None and rect[2] - rect[0] > 20 and rect[3] - rect[1] > 20:
            x0, y0 = int(max(0, rect[0] - 4)), int(max(0, rect[1] - 4))
            x1, y1 = int(min(639, rect[2] + 4)), int(min(479, rect[3] + 4))
            mk = np.zeros(im.shape[:2], np.uint8)
            bgd = np.zeros((1, 65), np.float64)
            fgd = np.zeros((1, 65), np.float64)
            try:
                cv2.grabCut(np.ascontiguousarray(im[:, :, ::-1]), mk, (x0, y0, x1 - x0, y1 - y0), bgd, fgd, 5,
                            cv2.GC_INIT_WITH_RECT)
                fg = cv2.morphologyEx(((mk == 1) | (mk == 3)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
                n2, lab2, stt2, _ = cv2.connectedComponentsWithStats(fg, 8)
                if n2 >= 2:
                    i2 = 1 + int(np.argmax(stt2[1:, cv2.CC_STAT_AREA]))
                    b = fit3(lowest_points(lab2 == i2, K, E), 0.17)
                    if sane(b):
                        b['src'] = 'wall'
                        b['how'] = 'cut'
                        return b
                    if b is not None:
                        say(f"  cut fit rejected ({b['x']:+.3f},{b['y']:+.3f}) ax={b['axis']:+.0f} span={b['span']:.3f}")
            except Exception as e:
                say('  grabcut failed', repr(e)[:80])
        if not first:
            return None
        b = measure_box_all(use_wall=False)
        if b is not None:
            b['how'] = 'locate'
        return b


    USE90 = ()


    BOXREF = [None]                     # the current box estimate (for keeping swings away from it)


    LANE_U = {'shoe': 0.040, 'car': -0.012, 'hammer': -0.025, 'brush': -0.032}   # box local x of each lane


    DROP_CLEAR = {'shoe': 0.030, 'car': 0.030, 'hammer': 0.045, 'brush': 0.060}  # object bottom above the floor at release


    U_FRONT = -0.084 - 0.075            # local x of the approach point in front of the near wall


    def box_local(box, u, v):
        c = np.array([box['x'], box['y']])
        return c + u * dirv(box['axis'] - 90.0) + v * dirv(box['axis'])


    def to_local(box, p):
        d = np.array([p[0] - box['x'], p[1] - box['y']])
        return float(d @ dirv(box['axis'] - 90.0)), float(d @ dirv(box['axis']))


    def clearance(q, box):
        u, v = to_local(box, q)
        return math.hypot(max(abs(u - 0.001) - 0.090, 0.0), max(abs(v) - 0.155, 0.0))


    def seg_route_needed(p0, p1, box, margin):
        """The straight way p0 -> p1 passes within margin of the box and closer than its two ends are."""
        if box is None:
            return False
        cs = [clearance((1 - t) * np.array(p0[:2], float) + t * np.array(p1[:2], float), box) for t in np.linspace(0, 1, 21)]
        return min(cs) < margin and min(cs) < min(cs[0], cs[-1]) - 0.01


    def seg_clear(p0, p1, box, margin):
        """True when the straight segment p0 -> p1 (xy) stays `margin` away from the box footprint (walls and flaps)."""
        if box is None:
            return True
        for t in np.linspace(0.0, 1.0, 21):
            q = (1 - t) * np.array(p0[:2], float) + t * np.array(p1[:2], float)
            u, v = to_local(box, q)
            dx = max(abs(u - 0.001) - 0.090, 0.0)
            dy = max(abs(v) - 0.155, 0.0)
            if math.hypot(dx, dy) < margin:
                return False
        return True


    def corridor_y(box):
        """A y in front of the box's near wall (and its flaps), with room for an arm and a held object."""
        if box is None:
            return -0.24
        ys = [box_local(box, -0.09, v)[1] for v in (-0.155, 0.0, 0.155)]
        return min(min(ys) - 0.10, -0.22)


    def go(arm, xyz, pitch=None, yaw=None, roll=0.0, grip=KEEP, holding=False, into_box=False):
        """Straight lines that keep clear of the box: when the straight way passes within 6 cm of the box's footprint
        (walls and flaps), go back to a corridor in front of it, across, then out to the target.  A refused line is
        swung (path auto) only with an empty gripper and only when that way is clear of the box too."""
        box = BOXREF[0]
        p = arm_st(arm).tcp_pos
        legs = [list(xyz)]
        if box is not None and not into_box and seg_route_needed(p, xyz, box, 0.06):
            yc = corridor_y(box)
            z = max(p[2], xyz[2], 0.90)
            legs = []
            if p[1] > yc + 0.01:
                legs.append([p[0], yc, z])
            legs.append([xyz[0], yc, z])
            legs.append(list(xyz))
        m = None
        for k, w in enumerate(legs):
            last = k == len(legs) - 1
            m = mv(arm, w, pitch=pitch, yaw=yaw, grip=grip, path='line', roll=roll, quiet=True)
            if ok(m):
                continue
            if m is not None and m.steps_used > 0 and m.dist_to_target_m < 0.03 and not last:
                continue
            q = arm_st(arm).tcp_pos
            if (m is None or m.steps_used == 0) and not holding and seg_clear(q, w, box, 0.07):
                m = mv(arm, w, pitch=pitch, yaw=yaw, grip=grip, path='auto', roll=roll, quiet=True)
                if ok(m):
                    continue
            say(f"  go {arm[0]} leg {k + 1}/{len(legs)} to ({w[0]:+.3f},{w[1]:+.3f},{w[2]:.3f}) failed: "
                f"{'none' if m is None else (m.ik_error or '')[:60]} d={'-' if m is None else round(m.dist_to_target_m, 3)}")
            return m
        return m


    def pick(o, arm, prefer_s, retry=True):
        """Top grasp at pitch 90 across the object's narrow side.  prefer_s = +1: the gripper's z axis along the
        front (yaw = front - 90), -1: against it.  Lift to a carry height.  Returns True when held."""
        hz = grasp_h(o)
        off = grasp_offset(o)
        f = dirv(o['front'])
        gx, gy = o['x'] + off * f[0], o['y'] + off * f[1]
        yaw_g = wrap(o['front'] - 90.0) if prefer_s > 0 else wrap(o['front'] + 90.0)
        opening = 1.0 if o['cat'] in ('shoe', 'car') else 0.7
        grip(arm, OPEN, opening=opening)
        ztop = max(o['top'], TABLE_Z + 0.03) + 0.07
        m = go(arm, [gx, gy, ztop], pitch=90, yaw=yaw_g, grip=KEEP)
        if not ok(m) and m is not None and m.steps_used > 0 and m.dist_to_target_m < 0.015:
            say(f"  hover above {o['cat']} {m.dist_to_target_m:.3f} short: going on")
        elif not ok(m):
            say(f"  {arm} cannot get above {o['cat']} ({gx:+.3f},{gy:+.3f})")
            return False
        def yaw_err():
            e = abs(wrap(fyaw(arm) - yaw_g)) % 180.0
            return min(e, 180.0 - e)
        if yaw_err() > 8:
            say(f"  {arm} yaw {fyaw(arm):+.0f} vs asked {yaw_g:+.0f}: turning again")
            mv(arm, [gx, gy, ztop], pitch=90, yaw=yaw_g, grip=KEEP, path='line', quiet=True)
            if yaw_err() > 8:
                mv(arm, [gx, gy, ztop], pitch=90, yaw=wrap(yaw_g + 180.0), grip=KEEP, path='line', quiet=True)
            if yaw_err() > 8:
                say(f"  {arm} cannot take the grasp yaw")
                return False
        ycur = fyaw(arm)
        m = mv(arm, [gx, gy, TABLE_Z + hz], pitch=90, yaw=ycur, grip=KEEP, path='line')
        if m is None or m.dist_to_target_m > 0.02:
            say(f"  {arm} descent onto {o['cat']} stopped {0 if m is None else m.dist_to_target_m:.3f} short")
            mv(arm, [gx, gy, ztop], pitch=90, grip=KEEP, path='line', quiet=True)
            return False
        g = grip(arm, CLOSE)
        st = arm_st(arm)
        say(f"  grasp {o['cat']} {arm} at ({gx:+.3f},{gy:+.3f},{TABLE_Z + hz:.3f}) yaw={fyaw(arm):+.0f} (asked {yaw_g:+.0f}) "
            f"hold={g.holding} w={g.width_m}")
        if not g.holding:
            grip(arm, OPEN)
            mv(arm, [gx, gy, ztop], pitch=90, grip=OPEN, path='line', quiet=True)
            return False
        o['held_w'] = g.width_m or 0.03
        o['held_off'] = off
        mv(arm, [gx, gy, max(TABLE_Z + hz + 0.10, 0.88)], pitch=90, grip=CLOSE, path='line')
        op = arm_st(arm).gripper
        o['held_open'] = op
        if op < 0.045:
            # slipped out while lifting (seen with cars pinched high on a rounded body): grasp lower next time
            say(f"  {o['cat']} slipped out on the lift (opening {op:.2f})")
            o['low_grasp'] = o.get('low_grasp', 0) + 1
            grip(arm, OPEN)
            if not retry:
                return False
            # it fell from a few cm: look again from above and grasp it again with the same arm
            old = o['front']
            if look_and_refine(o, arm):
                o['front'] = o['ax'] if math.cos(math.radians(o['ax'] - old)) > 0 else wrap(o['ax'] + 180.0)
                say(f"  re-grasp {o['cat']} at ({o['x']:+.3f},{o['y']:+.3f}) ax={o['ax']:+.0f} front={o['front']:+.0f}")
                return pick(o, arm, prefer_s, retry=False)
            return False
        return True


    def s_of(o, arm):
        """+1 when the gripper's z axis (heading yaw + 90 pointing down) is along the object's front."""
        y = fyaw(arm)
        return 1 if math.cos(math.radians(o['front'] - (y + 90.0))) > 0 else -1


    def low_off(o, tilt_deg):
        """How far the held object reaches below the grasp point when tilted by tilt_deg about its long axis."""
        hz = grasp_h(o)
        w = max(o.get('held_w', 0.03), 0.012)
        if o['cat'] == 'hammer':
            w = 0.055            # the head
        t = math.radians(tilt_deg)
        return hz * math.cos(t) + 0.5 * w * math.sin(t)


    def tilt(o, arm, pitch, d, roll, where):
        m = mv(arm, where, pitch=pitch, yaw=d, roll=roll, grip=CLOSE, path='line')
        if not ok(m):
            m = mv(arm, where, pitch=pitch, yaw=d, roll=roll, grip=CLOSE, path='auto')
        return ok(m)


    LANE90 = {'hammer': -0.025, 'brush': -0.032, 'car': -0.010, 'shoe': 0.040}


    def palm_floor(pitch):
        """Lowest point of the palm above the grasp point when pointing along the object's axis at this pitch."""
        t = math.radians(pitch)
        return 0.0585 * math.sin(t) - 0.03 * math.cos(t)


    def place_down(o, arm, box, F, pitch):
        """Place the held object with the fingers across it on both sides (closing line across the box): pitch 90
        straight down, or tilted about the closing line so the gripper points along the object's axis (right arm towards
        the front F, left arm away from it), which reaches further.  Carry it over the near wall (its lowest point 2.5 cm
        above the wall top), out over its lane, straight down until the palm is just above the walls, open a little, lift,
        open fully.  Returns True when placed, None when out of reach (the arm is back where it started)."""
        hz = grasp_h(o)
        off = o.get('held_off', 0.0)
        fdir = dirv(F)
        tilt = math.radians(90.0 - pitch)
        L = max(o.get('L', 0.15), 0.12)
        if pitch >= 89:
            yw = fyaw(arm)
            kw = dict(pitch=90, yaw=yw)
        else:
            yp = F if arm == 'right' else wrap(F + 180.0)
            kw = dict(pitch=pitch, yaw=yp, roll=0.0)
        drop = hz * math.cos(tilt) + 0.5 * L * math.sin(tilt)
        zc = WALL_TOP + 0.025 + max(drop, 0.017)
        if o['cat'] == 'hammer':
            zc += 0.01
        zr = max(WALL_TOP + 0.008 - palm_floor(pitch), TABLE_Z + 0.006 + drop)
        p0 = list(arm_st(arm).tcp_pos)
        yw0 = fyaw(arm)
        if pitch < 89:
            # tilt about the closing line where the arm is (high, in front of the box)
            m = mv(arm, [p0[0], p0[1], max(p0[2], zc)], grip=CLOSE, path='line', quiet=True, **kw)
            if not ok(m):
                mv(arm, p0, pitch=90, yaw=yw0, grip=CLOSE, path='line', quiet=True)
                return None
        base_u = LANE90[o['cat']]
        for du in (0.0, -0.01):
            uu = base_u + du
            q_lane = box_local(box, uu, 0.0) + off * fdir
            q_front = box_local(box, U_FRONT, 0.0) + off * fdir
            m0 = mv(arm, [q_front[0], q_front[1], zc], grip=CLOSE, path='line', quiet=True, **kw)
            if not ok(m0):
                break
            m1 = mv(arm, [q_lane[0], q_lane[1], zc], grip=CLOSE, path='line', quiet=True, **kw)
            if m1 is None or m1.dist_to_target_m > 0.012:
                mv(arm, [q_front[0], q_front[1], zc], grip=CLOSE, path='line', quiet=True, **kw)
                continue
            m2 = mv(arm, [q_lane[0], q_lane[1], zr], grip=CLOSE, path='line', quiet=True, **kw)
            q = arm_st(arm).tcp_pos
            cur = arm_st(arm).gripper
            grip(arm, OPEN, opening=min(1.0, cur + 0.20))
            say(f"  placed-down {o['cat']} {arm} p{pitch} u={uu:+.3f} at ({q[0]:+.3f},{q[1]:+.3f},{q[2]:.3f}) want z {zr:.3f} "
                f"zc {zc:.3f} blk={int(m2.blocked) if m2 is not None else -1} F={F:+.0f}")
            mv(arm, [q[0], q[1], zc + 0.03], grip=KEEP, path='line', quiet=True, **kw)
            grip(arm, OPEN)
            mv(arm, [q_front[0], q_front[1], zc + 0.03], grip=OPEN, path='line', quiet=True, **kw)
            return True
        # out of reach: back to the start pose pointing down
        mv(arm, p0, pitch=90, yaw=yw0, grip=CLOSE, path='line', quiet=True)
        return None


    ROT_CATS = ('car', 'hammer', 'brush')


    ROT_Z = 0.862          # grasp point height for the turn back to pointing straight down, inside the box


    OPEN_ADD = {'car': 0.08, 'hammer': 0.15, 'brush': 0.15, 'shoe': 0.15}


    def jaw_heading(arm):
        """Heading of the horizontal part of the closing line (column 1 of the end effector's rotation), in the
        convention of a pitch-90 yaw."""
        w, x, y, z = [float(v) for v in arm_st(arm).eef_quat]
        return math.degrees(math.atan2(-(1 - 2 * (x * x + z * z)), -(2 * (x * y - z * w))))


    def rotate_release(o, arm, box, q_lane, q_front, zc, pitch, d, roll, uu, F, tried):
        # pointing down, the fingers' outer faces reach 3.8 cm + half the opening from the grasp point across the box:
        # keep them off the walls (inner faces at local x -0.084 / +0.086)
        ext = 0.0378 + 0.5 * 0.1091 * rel_open(o)
        u_rot = min(max(uu, -0.084 + ext + 0.002), 0.086 - ext - 0.002)
        q_lane = np.array(q_lane, float) + (u_rot - uu) * dirv(box['axis'] - 90.0)
        m = mv(arm, [q_lane[0], q_lane[1], ROT_Z], pitch=pitch, yaw=d, roll=roll, grip=CLOSE, path='line', quiet=True)
        if m is None or (m.dist_to_target_m > 0.02 and not m.blocked):
            tried.append('rotz')
            mv(arm, [q_lane[0], q_lane[1], zc], pitch=pitch, yaw=d, roll=roll, grip=CLOSE, path='line', quiet=True)
            return False
        q = arm_st(arm).tcp_pos
        yj = jaw_heading(arm)
        w_, x_, y_, z_ = [float(v) for v in arm_st(arm).eef_quat]
        jh = np.array([2 * (x_ * y_ - z_ * w_), 1 - 2 * (x_ * x_ + z_ * z_)])     # horizontal part of the closing line
        kw = None
        for pt in (90, 75, 62):
            if pt == 90:
                k = dict(pitch=90, yaw=yj)
            else:
                # tilted about the closing line: pointing along the object's axis (right arm towards F, left away)
                ya = wrap(F - 90.0) if arm == 'right' else wrap(F + 90.0)
                jr = np.array([-math.cos(math.radians(ya)), -math.sin(math.radians(ya))])
                k = dict(pitch=pt, yaw=ya, roll=0.0 if float(jr @ jh) > 0 else 180.0)
            zt = max(q[2], ROT_Z + (0.0 if pt == 90 else 0.5 * max(o.get('L', 0.15), 0.12) * math.sin(math.radians(90 - pt))))
            m = mv(arm, [q[0], q[1], zt], grip=CLOSE, path='line', quiet=True, **k)
            if ok(m) or (m is not None and m.steps_used > 0 and m.orientation_error_deg < 6 and m.dist_to_target_m < 0.015):
                kw = k
                break
            tried.append(f'rot{pt}:' + ('none' if m is None else f"{m.orientation_error_deg:.0f}/{m.dist_to_target_m:.3f}/{(m.ik_error or '')[:20]}"))
            if m is not None and m.steps_used > 0:
                mv(arm, [q_lane[0], q_lane[1], ROT_Z], pitch=pitch, yaw=d, roll=roll, grip=CLOSE, path='line', quiet=True)
        if kw is None:
            mv(arm, [q_lane[0], q_lane[1], ROT_Z], pitch=pitch, yaw=d, roll=roll, grip=CLOSE, path='line', quiet=True)
            mv(arm, [q_lane[0], q_lane[1], zc], pitch=pitch, yaw=d, roll=roll, grip=CLOSE, path='line', quiet=True)
            return False
        if kw['pitch'] == 90:
            kw['yaw'] = fyaw(arm)
        yw = kw['yaw']
        q = arm_st(arm).tcp_pos
        zr = max(WALL_TOP + 0.008 - palm_floor(kw['pitch']), TABLE_Z + 0.006 + grasp_h(o))
        m2 = mv(arm, [q[0], q[1], zr], grip=CLOSE, path='line', quiet=True, **kw)
        q = arm_st(arm).tcp_pos
        cur = arm_st(arm).gripper
        o1 = release_open(o, box, q, cur)
        grip(arm, OPEN, opening=o1)
        say(f"  placed {o['cat']} {arm} p{pitch}->{kw['pitch']} u={u_rot:+.3f} at ({q[0]:+.3f},{q[1]:+.3f},{q[2]:.3f}) want z {zr:.3f} "
            f"blk={int(m2.blocked) if m2 is not None else -1} yaw {yj:+.0f}->{yw:+.0f} F={F:+.0f} open {cur:.2f}->{o1:.2f}"
            + (f" tried {' '.join(tried)}" if tried else ''))
        kc = (d, roll) if kw['pitch'] == 90 else None
        clear_release(o, arm, box, q, o1, kc, kw)
        lift_out(arm, arm_st(arm).tcp_pos, q_front, kw, box, kc)
        return True


    def rel_open(o):
        """Opening to release at: well above the grasp width so thin items release without wedging."""
        h = o.get('held_open', 0.2)
        if o['cat'] == 'car':
            return min(0.80, h + 0.15)
        return min(0.75, h + 0.25)


    def release_open(o, box, q, cur):
        u, v = to_local(box, q[:2])
        room = min(0.084 + u, 0.086 - u)
        omax = 2.0 * (room - 0.0378 - 0.001) / 0.1091
        o1 = min(rel_open(o), omax)
        return float(max(min(1.0, cur + OPEN_ADD[o['cat']]), min(1.0, o1)))


    def carried(arm, dz):
        """After a release and a pure lift by dz: close the gripper.  If it closes on something the object came up with
        the fingers.  Returns (carried, width)."""
        g = grip(arm, CLOSE)
        w = g.width_m or 0.0
        return bool(g.holding and w > 0.006), w


    def lift_up(arm, q, dz_list, kc, zmin):
        """Lift as high as the arm reaches from q: pure lifts (orientation kept) to each height in dz_list, then, if
        kc = (yaw, roll) of the carry pose is given, a turn in place about the object's axis to pitch 75 / 60 pointing
        away and the same lifts.  Returns the orientation kwargs used, or None when no lift got above zmin."""
        keep = dict(pitch=None, yaw=None, roll=None)
        opts = [keep]
        if kc is not None:
            opts += [dict(pitch=75, yaw=kc[0], roll=kc[1]), dict(pitch=60, yaw=kc[0], roll=kc[1])]
        for kw in opts:
            if kw is not keep:
                p = arm_st(arm).tcp_pos
                m = mv(arm, [p[0], p[1], p[2]], grip=KEEP, path='line', quiet=True, **kw)
                if m is None or (m.steps_used == 0 and not m.reached):
                    continue
            for z in dz_list:
                mv(arm, [q[0], q[1], z], grip=KEEP, path='line', quiet=True, **kw)
                if arm_st(arm).tcp_pos[2] >= zmin:
                    return kw
        return None


    def clear_release(o, arm, box, q, o1, kc=None, kw_rel=None):
        """Check that the released object stayed down: lift a few cm, close; if the fingers close on it, it was carried:
        lower it again, open all the way (a finger may push a wall: harmless), ease the fingers off the walls, lift and check
        again.  Ends with the gripper open to at least o1 a few cm above the release height."""
        dz = 0.055 if o['cat'] == 'car' else 0.045
        keep = dict(pitch=None, yaw=None, roll=None)
        for attempt in range(3):
            kwu = lift_up(arm, q, [q[2] + dz], kc, q[2] + 0.03)
            z = arm_st(arm).tcp_pos[2]
            if kwu is None:
                say(f'  carry check: lift refused (z {z:.3f})')
                return False
            if kwu.get('pitch') is not None:
                say(f"  carry check lift at pitch {kwu['pitch']}")
            c, w = carried(arm, dz)
            if not c:
                grip(arm, OPEN, opening=o1)
                if attempt:
                    say(f'  carry check {attempt}: released')
                return True
            say(f'  carry check {attempt}: {o["cat"]} came up with the fingers (w {w:.3f})')
            if attempt == 2:
                # still held: put it down again and leave it with the fingers open wide
                mv(arm, [q[0], q[1], q[2]], grip=CLOSE, path='line', quiet=True, **keep)
                grip(arm, OPEN)
                return False
            if kwu.get('pitch') is not None and kw_rel is not None:
                p = arm_st(arm).tcp_pos
                mv(arm, [p[0], p[1], p[2]], grip=CLOSE, path='line', quiet=True, **kw_rel)
                mv(arm, [q[0], q[1], q[2] - 0.004], grip=CLOSE, path='line', quiet=True, **kw_rel)
            else:
                mv(arm, [q[0], q[1], q[2] - 0.004], grip=CLOSE, path='line', quiet=True, **keep)
            grip(arm, OPEN, opening=1.0 if attempt == 0 else 0.85)
            p = arm_st(arm).tcp_pos
            u, v = to_local(box, p[:2])
            room = min(0.084 + u, 0.086 - u)
            o1 = float(min(1.0, max(o1, 2.0 * (room - 0.0378 + 0.004) / 0.1091)))
            grip(arm, OPEN, opening=o1)
            q = p
        return False


    def lift_out(arm, q, q_front, kw0, box, kc=None):
        keep = dict(pitch=None, yaw=None, roll=None)      # None keeps the current angle: a pure lift
        kwu = lift_up(arm, q, [0.95, 0.92, 0.895], kc, 0.885)
        if kwu is not None:
            zz = arm_st(arm).tcp_pos[2]
            if kwu.get('pitch') is not None:
                say(f"  lift out at pitch {kwu['pitch']} to {zz:.3f}")
            grip(arm, OPEN)
            mv(arm, [q_front[0], q_front[1], zz], grip=OPEN, path='line', quiet=True, **kwu)
            return True
        for z, kw in ((0.95, keep), (0.92, keep), (0.895, keep), (0.95, kw0), (0.92, kw0),
                      (0.95, dict(pitch=60, yaw=0.0, roll=0.0)), (0.91, dict(pitch=60, yaw=0.0, roll=0.0)),
                      (0.93, dict(pitch=45, yaw=0.0, roll=0.0))):
            m = mv(arm, [q[0], q[1], z], grip=KEEP, path='line', quiet=True, **kw)
            if ok(m) or (m is not None and m.steps_used > 0 and arm_st(arm).tcp_pos[2] > 0.89):
                zz = arm_st(arm).tcp_pos[2]
                grip(arm, OPEN)
                mv(arm, [q_front[0], q_front[1], zz], grip=OPEN, path='line', quiet=True, **kw)
                return True
        say('  lift out refused at every height: opening and backing out low')
        grip(arm, OPEN)
        p = arm_st(arm).tcp_pos
        mv(arm, [p[0], p[1], p[2] + 0.04], grip=OPEN, path='auto', quiet=True, **kw0)
        return False


    def carry_place(o, arm, box, F):
        """The object is held pointing down with its front at heading F.  Tilt to pitch 60 (or 45) pointing away,
        carry over the near wall (5.5 cm above it where the arm reaches, else lower), lower into the lane, release."""
        d = wrap(F - 180.0)
        s = s_of(o, arm)
        roll = -90.0 if s > 0 else 90.0
        u = LANE_U[o['cat']]
        v = 0.0
        off = o.get('held_off', 0.0)
        fdir = dirv(F)
        p = arm_st(arm).tcp_pos
        ws = [p[0], -0.25, 0.92]
        tried = []
        for pitch in (60, 45):
            if not tilt(o, arm, pitch, d, roll, ws):
                tried.append(f'tilt{pitch}')
                continue
            lo = low_off(o, 90 - pitch)
            q_front = box_local(box, U_FRONT, v) + off * fdir
            for clr in (0.055, 0.035, 0.022):
                zc = WALL_TOP + clr + lo
                m1 = mv(arm, [q_front[0], q_front[1], zc], pitch=pitch, yaw=d, roll=roll, grip=CLOSE, path='line', quiet=True)
                # re-check grip hold during carry since opening reading can read 0 on thin objects
                gchk = grip(arm, CLOSE)
                if not gchk.holding:
                    say(f"  {o['cat']} lost on the way to the box (close again: holding False)")
                    return False
                if not ok(m1):
                    tried.append(f'p{pitch}c{clr:.3f}front')
                    continue
                for du in (0.0, -0.015, -0.03):
                    uu = u + du
                    q_lane = box_local(box, uu, v) + off * fdir
                    m2 = mv(arm, [q_lane[0], q_lane[1], zc], pitch=pitch, yaw=d, roll=roll, grip=CLOSE, path='line', quiet=True)
                    if m2 is None or m2.dist_to_target_m > 0.012:
                        tried.append(f'p{pitch}c{clr:.3f}u{uu:+.3f}:{"blk" if m2 is not None and m2.blocked else "ik"}')
                        if m2 is not None and m2.steps_used > 0:
                            mv(arm, [q_front[0], q_front[1], zc], pitch=pitch, yaw=d, roll=roll, grip=CLOSE, path='line', quiet=True)
                        continue
                    if o['cat'] in ROT_CATS:
                        r = rotate_release(o, arm, box, q_lane, q_front, zc, pitch, d, roll, uu, F, tried)
                        if r:
                            return True
                    zr = TABLE_Z + 0.001 + DROP_CLEAR[o['cat']] + lo
                    m3 = mv(arm, [q_lane[0], q_lane[1], zr], pitch=pitch, yaw=d, roll=roll, grip=CLOSE, path='line', quiet=True)
                    q = arm_st(arm).tcp_pos
                    cur = arm_st(arm).gripper
                    grip(arm, OPEN, opening=min(1.0, cur + (0.30 if o['cat'] in ('shoe', 'car') else 0.25)))
                    say(f"  placed {o['cat']} {arm} p{pitch} c={clr:.3f} u={uu:+.3f} at ({q[0]:+.3f},{q[1]:+.3f},{q[2]:.3f}) "
                        f"want z {zr:.3f} blk2={int(m2.blocked)} blk3={int(m3.blocked) if m3 is not None else -1} F={F:+.0f}"
                        + (f" tried {' '.join(tried)}" if tried else ''))
                    mv(arm, [q[0], q[1], zc + 0.02], pitch=pitch, yaw=d, roll=roll, grip=KEEP, path='line', quiet=True)
                    mv(arm, [q_front[0], q_front[1], zc + 0.02], pitch=pitch, yaw=d, roll=roll, grip=KEEP, path='line', quiet=True)
                    grip(arm, OPEN)
                    return True
            # back out to the tilt spot before trying a steeper tilt
            mv(arm, ws, pitch=pitch, yaw=d, roll=roll, grip=CLOSE, path='line', quiet=True)
        say(f"  {arm} cannot place {o['cat']}: {' '.join(tried)}")
        return False


    def put_down(o, arm, t):
        """Put the held object (pointing down) at t, release, lift."""
        hz = grasp_h(o)
        m = go(arm, [t[0], t[1], 0.88], pitch=90, grip=CLOSE, holding=True)
        if not ok(m):
            say('  transfer spot unreachable for', arm)
            return False
        mv(arm, [t[0], t[1], TABLE_Z + hz + 0.006], pitch=90, grip=CLOSE, path='line')
        grip(arm, OPEN)
        mv(arm, [t[0], t[1], TABLE_Z + hz + 0.09], pitch=90, grip=OPEN, path='line')
        return True


    def take_over(o, arm, t, F, prefer_s):
        """The placing arm takes the object at the transfer spot (front at heading F).  It looks first; when the object
        lies more than 35 deg off the expected line it decides the front again from the part prompts.  One retry."""
        o['front'] = F
        o['ax'] = F if abs(F) <= 90 else wrap(F + 180.0)
        off = o.get('held_off', 0.0)
        fdir = dirv(F)
        o['x'], o['y'] = t[0] - off * fdir[0], t[1] - off * fdir[1]
        o['top'] = TABLE_Z + max(o['h'], 0.02)
        camname = 'cam_left_wrist' if arm == 'left' else 'cam_right_wrist'
        for attempt in range(2):
            yaw_look = wrap(o['front'] - 90.0) if prefer_s > 0 else wrap(o['front'] + 90.0)
            m = go(arm, [o['x'], o['y'], o['top'] + 0.09], pitch=90, yaw=yaw_look, grip=OPEN)
            if ok(m):
                s = locate_cat(o['cat'], camname, near=(o['x'], o['y']), maxd=0.08)
                if s is not None:
                    o['x'], o['y'] = s.center_xyz[0], s.center_xyz[1]
                    a = s.long_axis_deg
                    if abs(wrap(2 * (a - o['ax']))) < 70:
                        o['ax'] = a
                        o['front'] = a if math.cos(math.radians(a - o['front'])) > 0 else wrap(a + 180.0)
                        say(f"  take-over sees {o['cat']} at ({o['x']:+.3f},{o['y']:+.3f}) ax={a:+.0f} front={o['front']:+.0f}")
                    else:
                        o['ax'] = a
                        if s.length_m:
                            o['L'] = max(o['L'], s.length_m)
                        say(f"  take-over sees {o['cat']} turned: ax={a:+.0f}; looking again")
                        o['vote_h'], o['vote_txt_h'] = 0.0, ''
                        look_and_refine(o, arm)
                        decide_front(o)
            if pick(o, arm, prefer_s):
                return True
            home(arm)
        return False


    def place_any(o, arm, box, F):
        if o['cat'] in USE90:
            for pitch in (90, 75, 60):
                r = place_down(o, arm, box, F, pitch)
                if r is not None:
                    return r
            say(f"  place-down out of reach for {o['cat']}: tilting")
        return carry_place(o, arm, box, F)


    def configure_box(box):
        """Set the currently measured box used by the original wall/corridor planner."""
        BOXREF[0] = box
        return box
    _value_getters = {
        'table_z': (lambda: TABLE_Z),
        'wall_top_z': (lambda: WALL_TOP),
        'wall_offset': (lambda: WALL_OFF),
        'box_reference': (lambda: BOXREF),
        'grasp_heights': (lambda: GRASP_H),
        'lane_positions': (lambda: LANE_U),
        'front_lane': (lambda: U_FRONT),
        'rotated_lanes': (lambda: LANE90),
        'rotated_categories': (lambda: ROT_CATS),
        'rotated_z': (lambda: ROT_Z),
        'pair_mapping': (lambda: PAIR),
        'detection_prompts': (lambda: PROMPTS),
        'use_rotated_yaw': (lambda: USE90),
        'drop_clearance': (lambda: DROP_CLEAR),
        'window_bounds': (lambda: WIND),
        'open_extra': (lambda: OPEN_ADD),
        'step_count': (lambda: STEPS),
    }
    def workspace_info():
        """Return current nominal workspace geometry and live episode-local skill state."""
        return {k: g() for k, g in _value_getters.items()}
    _fn_configure_box = configure_box
    _fn_configure_box.__name__ = 'configure_box'
    _fn_configure_box.__doc__ = 'Register the measured container box geometry for wall-clearance planning.'
    _fn_locate_category = locate_cat
    _fn_locate_category.__name__ = 'locate_category'
    _fn_locate_category.__doc__ = 'Locate a target object category from a specified camera near an optional point.'
    _fn_pick_object = pick
    _fn_pick_object.__name__ = 'pick_object'
    _fn_pick_object.__doc__ = 'Top-grasp an object across its narrow side with reachability fallback.'
    _fn_carry_and_pack = carry_place
    _fn_carry_and_pack.__name__ = 'carry_and_pack'
    _fn_carry_and_pack.__doc__ = 'Tilt and carry a held object into the container along heading F avoiding walls.'
    _fn_pack_flexible = place_any
    _fn_pack_flexible.__name__ = 'pack_flexible'
    _fn_pack_flexible.__doc__ = 'Pack a held object using flexible orientation and wall-clearance candidates.'
    _fn_take_over_object = take_over
    _fn_take_over_object.__name__ = 'take_over_object'
    _fn_take_over_object.__doc__ = 'Have the placing arm inspect and re-grasp a staged object at a handover spot.'
    _fn_relocate_reachable = relocate
    _fn_relocate_reachable.__name__ = 'relocate_reachable'
    _fn_relocate_reachable.__doc__ = 'Pull or carry a far-workspace object into a top-graspable staging region.'
    _fn_put_down_object = put_down
    _fn_put_down_object.__name__ = 'put_down_object'
    _fn_put_down_object.__doc__ = 'Set a held object down at transfer spot t, release, and lift.'
    _fn_measure_container_all = measure_box_all
    _fn_measure_container_all.__name__ = 'measure_container_all'
    _fn_measure_container_all.__doc__ = 'Measure container box pose combining wall-color fit and semantic localization.'
    _fn_measure_container_head = measure_box3
    _fn_measure_container_head.__name__ = 'measure_container_head'
    _fn_measure_container_head.__doc__ = 'Estimate container box pose directly from the head view with arms at home.'
    _fn_refine_object_wrist = look_and_refine
    _fn_refine_object_wrist.__name__ = 'refine_object_wrist'
    _fn_refine_object_wrist.__doc__ = 'Take a straight-down wrist image to refine object center and orientation.'
    _fn_detect_objects = find_objects
    _fn_detect_objects.__name__ = 'detect_objects'
    _fn_detect_objects.__doc__ = 'Locate all target tabletop objects, checking under home-arm occlusion if needed.'
    return {'queries': {'workspace_info': workspace_info, 'configure_box': _fn_configure_box, 'locate_category': _fn_locate_category}, 'actions': {'pick_object': _fn_pick_object, 'carry_and_pack': _fn_carry_and_pack, 'pack_flexible': _fn_pack_flexible, 'take_over_object': _fn_take_over_object, 'relocate_reachable': _fn_relocate_reachable, 'put_down_object': _fn_put_down_object, 'measure_container_all': _fn_measure_container_all, 'measure_container_head': _fn_measure_container_head, 'refine_object_wrist': _fn_refine_object_wrist, 'detect_objects': _fn_detect_objects}, 'values': _value_getters}


def _build_slotted_case(robo, emit, inputs):
    print = emit
    T0 = time.time()


    def log_(*a):
        print('[%5.1fs]' % (time.time() - T0), *a)


    SLOT_OFF = {'hammer': (-0.06284, 0.01195), 'wrench': (-0.00193, -0.01300),
                'pliers': (0.08467, -0.01836), 'tape': (0.07706, 0.09270)}


    Z_TABLE = {'hammer': 0.7767, 'wrench': 0.7719, 'pliers': 0.7766, 'tape': 0.7808}


    Z_SLOT = {'hammer': 0.7856, 'wrench': 0.7826, 'pliers': 0.7839, 'tape': 0.7834}


    LEN = {'hammer': 0.228, 'wrench': 0.1668, 'pliers': 0.1545, 'tape': 0.0615}


    HALF_W = {'hammer': 0.039, 'wrench': 0.021, 'pliers': 0.030, 'tape': 0.031}


    BIAS = {'hammer': (-0.0007, -0.0010), 'wrench': (-0.0044, 0.0023), 'pliers': (-0.0007, 0.0022),
            'tape': (0.0024, 0.0035), 'toolbox': (-0.0001, -0.0005)}


    GRASP = {
        'hammer': dict(arm='left', gy=-0.012, sx=0.0005, gz=0.7810, open=0.40),
        'wrench': dict(arm='left', gy=0.015, sx=-0.0037, gz=0.7795, open=0.40),
        'pliers': dict(arm='right', gy=-0.022, sx=0.0, gz=0.7815, open=0.85),
        'tape': dict(arm='right', pitch=60, gy=0.0, sx=0.003, gz=0.7830, open=0.80),
    }


    PITCHES = {'hammer': [80, 75, 70, 65], 'wrench': [70, 65, 60], 'pliers': [90, 85, 80, 75, 70]}


    TB_HALF_X = 0.1372            # toolbox half extent across x (model bounding box)


    WALL_CLEAR = 0.085            # lift of the grasp point to carry a tool's bottom over the wall


    HOVER = 0.006                 # grasp point above its table-grasp height during the hover carry


    PROMPTS = {
        'toolbox': ['teal toolbox', 'toolbox', 'teal tool case', 'teal plastic tray'],
        'hammer': ['hammer', 'the hammer', 'claw hammer'],
        'wrench': ['black and silver tool', 'silver wrench with black handle', 'adjustable wrench',
                   'metal wrench', 'wrench', 'spanner', 'silver tool', 'black handled tool'],
        'pliers': ['pliers', 'yellow handled pliers', 'the pliers'],
        'tape': ['tape measure', 'yellow tape measure', 'yellow box'],
    }


    STEP = 0.01


    NAT = [0, 900]


    def MOVE(*a, **k):
        m = robo.move_to(*a, **k)
        NAT[0] += int(m.steps_used or 0)
        return m


    def GRIP(*a, **k):
        g = robo.set_gripper(*a, **k)
        if g.step is not None:
            NAT[0] = int(g.step)
        else:
            NAT[0] += int(g.steps_used or 0)
        if g.step_limit:
            NAT[1] = int(g.step_limit)
        return g


    def HOME(*a, **k):
        h = robo.home(*a, **k)
        NAT[0] += int(h.steps_used or 0)
        return h


    RX = [-0.45, -0.40, -0.35, -0.30, -0.25, -0.20, -0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15]


    RZ = [0.79, 0.82, 0.85, 0.88]


    YMAX = {
      90: [[0.04, 0.052, 0.059, 0.061, 0.059, 0.052, 0.04, 0.021, -0.004, -0.036, -0.076, -0.13, -0.206], [0.028, 0.04, 0.049, 0.051, 0.049, 0.04, 0.028, 0.008, -0.016, -0.05, -0.092, -0.148, -0.229], [0.008, 0.022, 0.029, 0.033, 0.031, 0.022, 0.008, -0.011, -0.037, -0.071, -0.116, -0.178, -0.25], [-0.011, 0.003, 0.01, 0.014, 0.012, 0.003, -0.011, -0.032, -0.058, -0.095, -0.146, -0.215, -0.25]],
      85: [[0.061, 0.073, 0.08, 0.084, 0.08, 0.073, 0.061, 0.044, 0.019, -0.013, -0.055, -0.109, -0.183], [0.049, 0.063, 0.07, 0.072, 0.07, 0.063, 0.049, 0.031, 0.005, -0.027, -0.071, -0.127, -0.208], [0.035, 0.049, 0.056, 0.059, 0.056, 0.049, 0.035, 0.015, -0.011, -0.044, -0.088, -0.15, -0.239], [0.014, 0.028, 0.038, 0.04, 0.038, 0.028, 0.015, -0.006, -0.034, -0.071, -0.118, -0.187, -0.25]],
      80: [[0.082, 0.096, 0.103, 0.105, 0.103, 0.096, 0.082, 0.065, 0.04, 0.008, -0.032, -0.087, -0.16], [0.072, 0.084, 0.091, 0.095, 0.091, 0.084, 0.072, 0.052, 0.028, -0.006, -0.048, -0.104, -0.185], [0.058, 0.07, 0.079, 0.08, 0.079, 0.072, 0.058, 0.038, 0.012, -0.021, -0.065, -0.127, -0.217], [0.042, 0.054, 0.063, 0.066, 0.063, 0.054, 0.042, 0.021, -0.006, -0.041, -0.088, -0.155, -0.25]],
      75: [[0.105, 0.117, 0.124, 0.128, 0.124, 0.117, 0.105, 0.088, 0.063, 0.031, -0.009, -0.064, -0.138], [0.095, 0.107, 0.114, 0.117, 0.114, 0.107, 0.095, 0.075, 0.051, 0.017, -0.025, -0.079, -0.16], [0.08, 0.095, 0.102, 0.103, 0.102, 0.095, 0.08, 0.061, 0.037, 0.001, -0.043, -0.102, -0.19], [0.065, 0.079, 0.086, 0.089, 0.086, 0.079, 0.065, 0.045, 0.017, -0.018, -0.064, -0.129, -0.232]],
      70: [[0.128, 0.14, 0.147, 0.149, 0.147, 0.14, 0.128, 0.109, 0.086, 0.054, 0.014, -0.039, -0.113], [0.117, 0.13, 0.137, 0.138, 0.137, 0.13, 0.117, 0.098, 0.073, 0.042, -0.0, -0.057, -0.134], [0.103, 0.117, 0.124, 0.126, 0.124, 0.117, 0.103, 0.086, 0.059, 0.026, -0.018, -0.076, -0.162], [0.089, 0.102, 0.11, 0.112, 0.11, 0.102, 0.089, 0.068, 0.042, 0.007, -0.039, -0.102, -0.203]],
      65: [[0.149, 0.161, 0.168, 0.172, 0.168, 0.161, 0.149, 0.131, 0.107, 0.077, 0.037, -0.016, -0.087], [0.138, 0.153, 0.16, 0.161, 0.16, 0.153, 0.138, 0.121, 0.096, 0.065, 0.024, -0.03, -0.108], [0.126, 0.14, 0.147, 0.151, 0.147, 0.14, 0.126, 0.109, 0.082, 0.051, 0.007, -0.051, -0.134], [0.112, 0.126, 0.133, 0.137, 0.133, 0.126, 0.112, 0.093, 0.066, 0.033, -0.013, -0.076, -0.171]],
      60: [[0.17, 0.182, 0.189, 0.193, 0.189, 0.182, 0.17, 0.153, 0.13, 0.1, 0.059, 0.008, -0.062], [0.161, 0.174, 0.181, 0.184, 0.181, 0.174, 0.161, 0.144, 0.119, 0.088, 0.047, -0.006, -0.081], [0.151, 0.163, 0.17, 0.172, 0.17, 0.163, 0.151, 0.131, 0.107, 0.073, 0.031, -0.025, -0.106], [0.137, 0.149, 0.158, 0.16, 0.158, 0.149, 0.137, 0.117, 0.091, 0.058, 0.014, -0.048, -0.138]],
    }


    def ymax(pitch, arm, x, z):
        if arm == 'right':
            x = -x
        x = min(max(x, RX[0]), RX[-1]); z = min(max(z, RZ[0]), RZ[-1])
        i = min(len(RX) - 2, int((x - RX[0]) / 0.05)); fx = (x - RX[i]) / 0.05
        j = 0
        while j < len(RZ) - 2 and z > RZ[j + 1]:
            j += 1
        fz = (z - RZ[j]) / (RZ[j + 1] - RZ[j])
        t = YMAX[pitch]
        a = t[j][i] * (1 - fx) + t[j][i + 1] * fx
        b = t[j + 1][i] * (1 - fx) + t[j + 1][i + 1] * fx
        return a * (1 - fz) + b * fz


    def pick_pitch(name, arm, pts, margin=0.012):
        for p in PITCHES[name]:
            if all(y <= ymax(p, arm, x, z) - margin for x, y, z in pts):
                return p
        return PITCHES[name][-1]


    def sight(name, camera='cam_head', near=None, avoid=(), xside=None, lmin=None, lmax=None, need2=False):
        best = None
        for p in PROMPTS[name]:
            try:
                s = robo.locate(p, camera=camera, min_score=0.15)
            except Exception as e:
                log_('locate error', p, e)
                continue
            if not s.found or s.center_xyz is None:
                continue
            c = s.center_xyz
            why = ''
            if xside == 'left' and c[0] > -0.12:
                why = 'side'
            if xside == 'right' and c[0] < 0.12:
                why = 'side'
            if any(np.hypot(c[0] - a[0], c[1] - a[1]) < 0.035 for a in avoid):
                why = 'other tool'
            if name == 'wrench' and any(abs(c[0] - a[0]) < 0.04 and abs(c[1] - a[1]) < 0.12 for a in avoid):
                why = 'inside the hammer footprint'
            if near is not None and np.hypot(c[0] - near[0], c[1] - near[1]) > 0.05:
                why = 'far from first sight'
            if lmin is not None and not (lmin <= (s.length_m or 0) <= lmax):
                why = 'size %.3f' % (s.length_m or 0)
            if need2 and s.views < 2:
                why = why or 'one view'
            log_('  %s %s %r: c=(%.4f, %.4f) L=%.3f W=%.3f s=%.2f v=%d %s' % (
                name, camera[4:8], p, c[0], c[1], s.length_m or 0, s.width_m or 0, s.score or 0, s.views,
                ('REJ ' + why) if why else 'ok'))
            if why:
                continue
            if best is None or (s.score or 0) > (best.score or 0):
                best = s
            if (s.score or 0) > 0.5:
                break
        return best


    def centre(name, s, use_far_end=False):
        cx, cy = s.center_xyz[0], s.center_xyz[1]

        # toolbox the mask is whole and the far-end estimate was 4-9 mm short (grip off the centre of mass)
        if name == 'hammer' and cx > -0.255 and s.length_m and s.length_m > 0.20:
            use_far_end = False
        # a wrench seen only in part (the near end below the wrist image, or under a gripper): its far end is right
        if name == 'wrench' and s.length_m and s.length_m < 0.15:
            use_far_end = True
        if use_far_end and s.length_m and abs(abs(s.long_axis_deg or 90) - 90) < 15:
            far = cy + s.length_m / 2
            cy = far - LEN[name] / 2
        bx, by = BIAS[name]
        return cx - bx, cy - by


    def mv(arm, xyz, pitch, grip=0, path='line', tag=''):
        m = MOVE([float(v) for v in xyz], arm=arm, gripper=grip, pitch=pitch, yaw=0.0, roll=0.0, path=path)
        if m.path is None or m.note or (m.blocked and not m.reached):
            log_('  mv %s %s -> %s r=%s d=%.4f path=%s blk=%s ik=%s' % (
                tag, arm, np.round(xyz, 3).tolist(), m.reached, m.dist_to_target_m, m.path, m.blocked,
                (m.ik_error or '')[:60]))
        return m


    def opening(arm):
        return robo.state().arm(arm).gripper


    def line(arm, end, pitch, grip, step=STEP, tag='', stop_on_block=False, lost_check=True):
        """Straight line to `end` in pieces of at most `step`; a piece the line cannot follow is tried
        with the auto path.  Returns (last Move, ok)."""
        start = np.array(robo.state().arm(arm).tcp_pos, float)
        end = np.array(end, float)
        n = max(1, int(np.ceil(np.linalg.norm(end - start) / step)))
        m = None
        for k in range(1, n + 1):
            p = start + (end - start) * k / n
            m = mv(arm, p, pitch, grip, tag=tag)
            if m.path is None:
                m = mv(arm, p, pitch, grip, path='auto', tag=tag + ' auto')
                if m.path is None:
                    return m, False
            if m.blocked and stop_on_block:
                return m, True
            if lost_check and grip == robo.CLOSE and opening(arm) < 0.01:
                log_('  %s: LOST the tool after %d/%d steps at %s' % (tag, k, n, np.round(p, 3).tolist()))
                return m, False
        return m, True


    def grasp(name, cx, cy, pitch):
        g = GRASP[name]
        arm = g['arm']
        GRIP(arm, robo.OPEN, opening=g['open'])
        px, py = cx + g['sx'], cy + g['gy']
        m = mv(arm, [px, py, g['gz'] + 0.06], pitch, robo.KEEP, path='auto', tag='above ' + name)
        if m.path is None:
            return None
        mv(arm, [px, py, g['gz']], pitch, robo.KEEP, tag='down ' + name)
        gr = GRIP(arm, robo.CLOSE)
        log_('  %s grip at (%.4f, %.4f) p%d holding=%s width=%s step=%s' % (name, px, py, pitch, gr.holding, gr.width_m, gr.step))
        if not gr.holding:
            GRIP(arm, robo.OPEN, opening=g['open'])
            mv(arm, [px, py, g['gz'] + 0.06], pitch, robo.KEEP, tag='retreat ' + name)
            return None
        return px, py


    def release_up(arm, pitch):
        GRIP(arm, robo.OPEN, opening=0.6)
        GRIP(arm, robo.OPEN)
        cur = robo.state().arm(arm).tcp_pos
        mv(arm, [cur[0], cur[1], cur[2] + 0.06], pitch, robo.OPEN, tag='up')


    def place_direct(name, cx, cy, tb_c):
        g = GRASP[name]
        arm, pitch = g['arm'], g['pitch']
        if grasp(name, cx, cy, pitch) is None:
            return False
        ox, oy = SLOT_OFF[name]
        tx, ty = tb_c[0] + ox + g['sx'], tb_c[1] + oy + g['gy']
        rz = g['gz'] + (Z_SLOT[name] - Z_TABLE[name]) + 0.003
        hz = rz + 0.055
        cur = robo.state().arm(arm).tcp_pos
        m, ok = line(arm, [cur[0], cur[1], hz], pitch, robo.CLOSE, tag='lift ' + name)
        if ok:
            m, ok = line(arm, [tx, ty, hz], pitch, robo.CLOSE, tag='carry ' + name)
        if not ok:
            GRIP(arm, robo.OPEN)
            return False
        m, ok = line(arm, [tx, ty, rz], pitch, robo.CLOSE, tag='lower ' + name, stop_on_block=True)
        log_('  %s lowered to z=%.4f (asked %.4f) opening %.3f' % (name, robo.state().arm(arm).tcp_pos[2], rz, opening(arm)))


        GRIP(arm, robo.OPEN, opening=0.6)
        GRIP(arm, robo.OPEN)
        cur = np.array(robo.state().arm(arm).tcp_pos, float)
        back = np.array([0.0, -math.cos(math.radians(pitch)), math.sin(math.radians(pitch))])
        for d in (0.02, 0.04, 0.06):
            mv(arm, cur + back * d, pitch, robo.OPEN, tag='back out')
        cur = robo.state().arm(arm).tcp_pos
        mv(arm, [cur[0], cur[1], cur[2] + 0.04], pitch, robo.OPEN, tag='up')
        return True


    def place_staged(name, cx, cy, tb_c):
        g = GRASP[name]
        arm = g['arm']
        side = -1 if arm == 'left' else 1
        ox, oy = SLOT_OFF[name]
        tx, ty = tb_c[0] + ox + g['sx'], tb_c[1] + oy + g['gy']           # grasp point over the slot
        px, py = cx + g['sx'], cy + g['gy']                                # grasp point now
        limit = tb_c[0] + side * (TB_HALF_X + HALF_W[name] + 0.020) + g['sx']
        sx_ = max(px, limit) if side < 0 else min(px, limit)               # staging x: beside the wall
        sy_ = ty
        zh = g['gz'] + WALL_CLEAR
        rz = g['gz'] + (Z_SLOT[name] - Z_TABLE[name]) + 0.002
        pts = [(px, py, g['gz'] + 0.06), (sx_, sy_, zh), (tx, ty, zh), (tx, ty, rz)]
        pitch = pick_pitch(name, arm, pts)
        log_('  %s: now (%.4f, %.4f) staging (%.4f, %.4f) slot (%.4f, %.4f) pitch %d' % (name, px, py, sx_, sy_, tx, ty, pitch))
        if grasp(name, cx, cy, pitch) is None:
            return False
        hz = g['gz'] + HOVER
        m, ok = line(arm, [px, py, hz], pitch, robo.CLOSE, tag='hover-up ' + name)
        if ok:
            m, ok = line(arm, [sx_, sy_, hz], pitch, robo.CLOSE, tag='hover ' + name)
        o1 = opening(arm)
        if not ok:
            log_('  %s: hover failed, opening %.3f' % (name, o1))
            GRIP(arm, robo.OPEN)
            return False

        line(arm, [sx_, sy_, g['gz']], pitch, robo.CLOSE, tag='set ' + name, lost_check=False)
        GRIP(arm, robo.OPEN, opening=g['open'])
        gr = GRIP(arm, robo.CLOSE)
        log_('  %s regrip at staging: holding=%s width=%s' % (name, gr.holding, gr.width_m))
        if not gr.holding:
            GRIP(arm, robo.OPEN)
            return False
        m, ok = line(arm, [sx_, sy_, zh], pitch, robo.CLOSE, tag='lift ' + name)
        if ok:
            m, ok = line(arm, [tx, ty, zh], pitch, robo.CLOSE, tag='over ' + name)
        o2 = opening(arm)
        if not ok:
            log_('  %s: lift-over failed, opening %.3f' % (name, o2))
            GRIP(arm, robo.OPEN)
            return False
        m, ok = line(arm, [tx, ty, rz], pitch, robo.CLOSE, step=0.005, tag='lower ' + name, stop_on_block=True)
        fz = robo.state().arm(arm).tcp_pos[2]
        log_('  %s: hover opening %.3f, over slot %.3f, lowered to z=%.4f (asked %.4f) blocked=%s opening %.3f' % (
            name, o1, o2, fz, rz, m.blocked if m else None, opening(arm)))
        release_up(arm, pitch)
        return True


    STAND = {
        'hammer': dict(arm='left', gy=0.080, sx=-0.001, by=-0.114, gz=0.781, open=0.45, low_hw=0.012, rigid=False, cp=40),
        'pliers': dict(arm='right', gy=0.045, sx=0.0, by=-0.079, gz=0.781, open=0.55, low_hw=0.031, rigid=True),
        'wrench': dict(arm='left', gy=0.050, sx=-0.0015, by=-0.0835, gz=0.780, open=0.55, low_hw=0.017, rigid=True),
    }


    Z_FLOOR = 0.770        # slot floor at the tools' ends (toolbox model)


    Z_RIM = 0.815          # toolbox top


    LAY_LIFT = 0.010      # lay-down pivot this far above the floor contact (no dragging)


    BOT_Z = 0.766          # bottom-end pivot height on the table


    def mvp(arm, xyz, pitch, grip, tag='', alts=True):
        """Line move; when the pose is refused, the nearest pitch that is in reach (10-30 deg off).
        Returns the Move; its .pitch is the pitch taken."""
        cands = [pitch]
        if alts:
            for d in (10, 20, 30, 45):
                cands += [pitch - d, pitch + d]
        m = None
        for p in cands:
            if p < -10 or p > 88:
                continue
            m = MOVE([float(v) for v in xyz], arm=arm, gripper=grip, pitch=float(p), yaw=0.0, roll=0.0, path='line')
            if m.path is not None:
                if p != pitch:
                    log_('  mvp %s: pitch %.0f instead of %.0f' % (tag, p, pitch))
                return m
        log_('  mvp %s refused %s p%.0f: %s' % (tag, np.round(xyz, 3).tolist(), pitch, (m.ik_error or '')[:70] if m else ''))
        return m


    def held(arm):
        return opening(arm) > 0.012


    def seg_line(arm, end, pitch, step=0.01, tag='', stop_on_block=False, pitch_to=None):
        """Held straight line in pieces, the pitch going linearly to pitch_to.  (ok, last move)"""
        st = robo.state().arm(arm)
        start = np.array(st.tcp_pos, float); end = np.array(end, float)
        p0 = pitch; p1 = pitch if pitch_to is None else pitch_to
        n = max(1, int(np.ceil(np.linalg.norm(end - start) / step)), int(np.ceil(abs(p1 - p0) / 6.0)))
        m = None
        for k in range(1, n + 1):
            p = start + (end - start) * k / n
            m = mvp(arm, p, p0 + (p1 - p0) * k / n, robo.CLOSE, tag=tag)
            if m.path is None:
                return False, m
            if not held(arm):
                log_('  %s: LOST at %d/%d %s' % (tag, k, n, np.round(p, 3).tolist()))
                return False, m
            if stop_on_block and m.blocked:
                return True, m
        return True, m


    def arc(arm, piv, R, sgn, th0, th1, p0, p1, tag='', dth=5.0):
        """Grip point on a circle about the pivot in the y-z plane: G = piv + R (0, sgn cos th, sin th)."""
        n = max(1, int(np.ceil(abs(th1 - th0) / dth)))
        for k in range(1, n + 1):
            th = th0 + (th1 - th0) * k / n
            t = math.radians(th)
            g = [piv[0], piv[1] + sgn * R * math.cos(t), piv[2] + R * math.sin(t)]
            m = mvp(arm, g, p0 + (p1 - p0) * k / n, robo.CLOSE, tag=tag)
            if m.path is None:
                return False
            if not held(arm):
                log_('  %s: LOST at th %.0f' % (tag, th))
                return False
        return True


    def place_stand(name, cx, cy, tb_c, grip_pitch=85, carry_pitch=None, lay_pitch=None, obstacle=None, open_=None):
        g = dict(STAND[name])
        if open_ is not None:
            g['open'] = open_
        arm = g['arm']
        side = -1 if arm == 'left' else 1
        ox, oy = SLOT_OFF[name]
        sx_, sy_ = tb_c[0] + ox, tb_c[1] + oy                     # slot centre
        gx, gy = cx + g['sx'], cy + g['gy']                        # grip point now
        bx, by = gx, cy + g['by']                                  # bottom end now
        R = math.hypot(g['gy'] - g['by'], g['gz'] - BOT_Z)
        sgn = 1.0 if g['gy'] > g['by'] else -1.0                   # grip on the +y side of the bottom?
        th0 = math.degrees(math.atan2(g['gz'] - BOT_Z, abs(g['gy'] - g['by'])))
        tbx = sx_ + g['sx']                                        # bottom end x over the slot
        tby = sy_ + g['by']
        if carry_pitch is None:
            carry_pitch = 0 if g['rigid'] else g.get('cp', grip_pitch)
        if lay_pitch is None:
            lay_pitch = grip_pitch
        log_('  %s stand: grip (%.4f, %.4f) bottom (%.4f, %.4f) -> slot bottom (%.4f, %.4f) R %.3f' % (
            name, gx, gy, bx, by, tbx, tby, R))
        # grasp
        GRIP(arm, robo.OPEN, opening=g['open'])
        m = mvp(arm, [gx, gy, g['gz'] + 0.06], grip_pitch, robo.KEEP, tag='above')
        if m.path is None:
            return 'unreachable'
        mvp(arm, [gx, gy, g['gz']], grip_pitch, robo.KEEP, tag='down')
        gr = GRIP(arm, robo.CLOSE)
        log_('  %s grip p%d holding=%s width=%s step=%s/%s' % (name, grip_pitch, gr.holding, gr.width_m, gr.step, gr.step_limit))
        if not gr.holding:
            GRIP(arm, robo.OPEN, opening=g['open'])
            mvp(arm, [gx, gy, g['gz'] + 0.06], grip_pitch, robo.KEEP, tag='retreat')
            return 'missed'
        if name == 'pliers' and not (0.021 <= (gr.width_m or 0) <= 0.032):

            log_('  pliers jaw grip width %.4f: not across the jaws, let go' % (gr.width_m or 0))
            GRIP(arm, robo.OPEN, opening=g['open'])
            mvp(arm, [gx, gy, g['gz'] + 0.06], grip_pitch, robo.KEEP, tag='retreat')
            return 'bad grip'
        # stand up about the bottom end
        ok = arc(arm, [bx, by, BOT_Z], R, sgn, th0, 90.0, grip_pitch, carry_pitch, tag='stand ' + name)
        log_('  %s stood up: %s opening %.3f tcp %s' % (name, ok, opening(arm), np.round(robo.state().arm(arm).tcp_pos, 3).tolist()))
        if not ok:
            GRIP(arm, robo.OPEN)
            return 'lost standing'
        zs = BOT_Z + R                                             # grip height, standing on the table
        hov = zs - 0.001                                           # bottom resting on the table: it carries the weight
        ok, m = seg_line(arm, [bx, by, hov], carry_pitch, tag='raise ' + name)
        # hanging just above the table: along y to the slot's y, then along x to beside the wall
        wall = tb_c[0] + side * TB_HALF_X
        stx = wall + side * (g['low_hw'] + 0.015)
        if ok:
            lane = tby
            if obstacle is not None:                               # a tool still on the table in the way
                ox_, oy_ = obstacle
                def hits(lane_):
                    # the three legs: x = bx (by -> lane), y = lane (bx -> stx), x = stx (lane -> tby)
                    legs = [((bx, by), (bx, lane_)), ((bx, lane_), (stx, lane_)), ((stx, lane_), (stx, tby))]
                    bad = 0
                    for (ax, ay), (cx_, cy_) in legs:
                        for t in np.linspace(0, 1, 41):
                            qx, qy = ax + (cx_ - ax) * t, ay + (cy_ - ay) * t
                            if abs(qx - ox_) < 0.066 and abs(qy - oy_) < 0.058:
                                bad += 1
                                break
                    return bad
                if hits(tby):
                    cands = [oy_ + d for d in (-0.08, 0.08, -0.10, 0.10, -0.12, 0.12)]
                    cands = [c for c in cands if -0.30 < c < 0.06]
                    free = [c for c in cands if not hits(c)]
                    lane = free[0] if free else (oy_ - 0.08 if oy_ - 0.08 > -0.30 else oy_ + 0.08)
                    log_('  %s: lane y %.3f around (%.3f, %.3f) free=%s' % (name, lane, ox_, oy_, bool(free)))
            ok, m = seg_line(arm, [bx, lane, hov], carry_pitch, tag='hang-y ' + name)
        if ok:
            ok, m = seg_line(arm, [stx, lane, hov], carry_pitch, tag='hang-x ' + name)
        if ok and lane != tby:
            ok, m = seg_line(arm, [stx, tby, hov], carry_pitch, tag='hang-y2 ' + name)
        log_('  %s at staging: %s opening %.3f' % (name, ok, opening(arm)))
        if not ok:
            GRIP(arm, robo.OPEN)
            return 'lost hanging'
        # re-grip while it stands on the table: the jaws slide down through the pads during the carry
        GRIP(arm, robo.OPEN, opening=0.30)
        mvp(arm, [stx, tby, hov - 0.004], carry_pitch, robo.KEEP, tag='regrip', alts=False)
        gr = GRIP(arm, robo.CLOSE)
        log_('  %s regrip: holding=%s width=%s' % (name, gr.holding, gr.width_m))
        if not gr.holding:
            GRIP(arm, robo.OPEN)
            return 'lost regrip'
        zhi = Z_RIM + R + 0.013
        ok, m = seg_line(arm, [stx, tby, zhi], carry_pitch, step=0.005, tag='lift ' + name)
        if ok:
            ok, m = seg_line(arm, [tbx, tby, zhi], carry_pitch, step=0.005, tag='over ' + name)
        log_('  %s over the slot end: %s opening %.3f' % (name, ok, opening(arm)))
        if not ok:
            GRIP(arm, robo.OPEN)
            return 'lost over wall'
        zd = Z_FLOOR + R - 0.004
        ok, m = seg_line(arm, [tbx, tby, zd], carry_pitch, step=0.005, tag='lower ' + name, stop_on_block=True)
        fz = robo.state().arm(arm).tcp_pos[2]
        log_('  %s lowered to %.4f (floor contact expected %.4f) blocked=%s opening %.3f' % (
            name, fz, Z_FLOOR + R, m.blocked if m else None, opening(arm)))
        if not ok:
            GRIP(arm, robo.OPEN)
            return 'lost lowering'
        # lay down about the bottom end, now in the slot's end recess
        zp = min(fz, Z_FLOOR + R) - R + LAY_LIFT
        th_end = math.degrees(math.asin(max(0.0, min(0.9, (g['gz'] + 0.006 - zp) / R))))
        lay_pitch = carry_pitch + (90.0 - th_end) if g['rigid'] else lay_pitch
        if g.get('drop_th') is not None:
            th_end = g['drop_th']                                  # tip it toward the slot and let go
            lay_pitch = carry_pitch + (90.0 - th_end) if g['rigid'] else lay_pitch
        ok = arc(arm, [tbx, tby, zp], R, sgn, 90.0, th_end, carry_pitch, lay_pitch, tag='lay ' + name)
        st = robo.state().arm(arm)
        log_('  %s laid: %s tcp %s opening %.3f' % (name, ok, np.round(st.tcp_pos, 4).tolist(), opening(arm)))
        GRIP(arm, robo.OPEN, opening=min(1.0, g['open'] + 0.1))
        GRIP(arm, robo.OPEN)
        cur = robo.state().arm(arm).tcp_pos
        mvp(arm, [cur[0], cur[1], cur[2] + 0.06], lay_pitch, robo.OPEN, tag='up')
        return 'placed' if ok else 'lost laying'


    P_HALF = (0.031, 0.0775)


    HOVER_OUT = 0.010


    T_HALF = (0.031, 0.031)


    def pliers_staging(tb_c):
        st = STAND['pliers']
        stx = tb_c[0] + TB_HALF_X + st['low_hw'] + 0.015
        tby = tb_c[1] + SLOT_OFF['pliers'][1] + st['by']
        return stx, tby, tby - st['by']


    def sweep_hits(path, obj, half=P_HALF, ohalf=T_HALF, margin=0.015):
        if obj is None:
            return False
        for (ax, ay), (bx_, by_) in zip(path[:-1], path[1:]):
            for t in np.linspace(0, 1, 41):
                qx, qy = ax + (bx_ - ax) * t, ay + (by_ - ay) * t
                if abs(qx - obj[0]) < half[0] + ohalf[0] + margin and abs(qy - obj[1]) < half[1] + ohalf[1] + margin:
                    return True
        return False


    def hover_route(c, tgt, obj):
        for path in ([c, tgt], [c, (tgt[0], c[1]), tgt], [c, (c[0], tgt[1]), tgt]):
            if not sweep_hits(path, obj):
                return path
        return None


    def place_pliers_hover(cx, cy, tb_c, tape_c):
        g = GRASP['pliers']
        arm = g['arm']
        stx, tby, tcy = pliers_staging(tb_c)
        stx += HOVER_OUT
        route = hover_route((cx, cy), (stx, tcy), tape_c)
        if route is None:
            log_('  pliers hover: no route clear of the tape')
            return None
        px, py = cx + g['sx'], cy + g['gy']
        qx, qy = stx + g['sx'], tcy + g['gy']
        pitch = pick_pitch('pliers', arm, [(px, py, g['gz'] + 0.06), (qx, qy, g['gz'] + HOVER)] +
                           [(r[0] + g['sx'], r[1] + g['gy'], g['gz'] + HOVER) for r in route])
        log_('  pliers hover: from (%.4f, %.4f) to (%.4f, %.4f) via %d legs, pitch %d' % (cx, cy, stx, tcy, len(route) - 1, pitch))
        if grasp('pliers', cx, cy, pitch) is None:
            return 'missed'
        hz = g['gz'] + HOVER
        m, ok = line(arm, [px, py, hz], pitch, robo.CLOSE, tag='p-hover-up')
        for (rx, ry) in route[1:]:
            if not ok:
                break
            m, ok = line(arm, [rx + g['sx'], ry + g['gy'], hz], pitch, robo.CLOSE, tag='p-hover')
        o1 = opening(arm)
        if not ok:
            log_('  pliers hover failed, opening %.3f' % o1)
            GRIP(arm, robo.OPEN)
            return 'lost hover'
        line(arm, [qx, qy, g['gz']], pitch, robo.CLOSE, tag='p-set', lost_check=False)
        GRIP(arm, robo.OPEN)
        cur = np.array(robo.state().arm(arm).tcp_pos, float)
        mv(arm, [cur[0], cur[1], cur[2] + 0.04], pitch, robo.OPEN, tag='p-up')
        ncx, ncy = cur[0] - g['sx'], cur[1] - g['gy']
        log_('  pliers set down at staging: centre (%.4f, %.4f) by reckoning, hover opening %.3f' % (ncx, ncy, o1))
        r = place_stand('pliers', ncx, ncy, tb_c, obstacle=None)
        if r in ('bad grip', 'missed'):
            HOME(arm)
            s5 = sight('pliers', xside='right', lmin=0.12, lmax=0.19, avoid=[tape_c] if tape_c else [])
            if s5 is not None:
                c5 = centre('pliers', s5)
                ax5 = s5.long_axis_deg if s5.long_axis_deg is not None else 0.0
                log_('  pliers re-sighted at (%.4f, %.4f) axis %.0f after a %s jaw grip' % (c5[0], c5[1], ax5, r))
                if abs(abs(ax5) - 90) <= 12:
                    r = place_stand('pliers', c5[0], c5[1], tb_c, obstacle=tape_c)
        return r


    def park_tape(c, dest):
        g = GRASP['tape']
        arm, pitch = g['arm'], g['pitch']
        if grasp('tape', c[0], c[1], pitch) is None:
            return None
        cur = robo.state().arm(arm).tcp_pos
        m, ok = line(arm, [cur[0], cur[1], g['gz'] + 0.035], pitch, robo.CLOSE, tag='park-lift')
        dx, dy = dest[0] + g['sx'], dest[1] + g['gy']
        if ok:
            m, ok = line(arm, [dx, dy, g['gz'] + 0.035], pitch, robo.CLOSE, tag='park-carry')
        if ok:
            line(arm, [dx, dy, g['gz'] + 0.001], pitch, robo.CLOSE, tag='park-lower', stop_on_block=True, lost_check=False)
        release_up(arm, pitch)
        HOME('right')
        s2 = sight('tape', xside='right', near=dest, lmin=0.04, lmax=0.08)
        nc = centre('tape', s2) if s2 is not None else None
        log_('  tape parked: ok %s, seen at %s (dest %s)' % (ok, nc, np.round(dest, 3).tolist()))
        return nc


    def park_tape_cheap(c, dest):
        g = GRASP['tape']
        arm, pitch = g['arm'], g['pitch']
        if grasp('tape', c[0], c[1], pitch) is None:
            return None
        cur = robo.state().arm(arm).tcp_pos
        m, ok = line(arm, [cur[0], cur[1], g['gz'] + 0.035], pitch, robo.CLOSE, step=0.02, tag='park-lift')
        dx, dy = dest[0] + g['sx'], dest[1] + g['gy']
        if ok:
            m, ok = line(arm, [dx, dy, g['gz'] + 0.035], pitch, robo.CLOSE, step=0.05, tag='park-carry')
        if ok:
            line(arm, [dx, dy, g['gz'] + 0.001], pitch, robo.CLOSE, tag='park-lower', stop_on_block=True, lost_check=False)
        GRIP(arm, robo.OPEN, opening=0.6)
        GRIP(arm, robo.OPEN)
        cur = np.array(robo.state().arm(arm).tcp_pos, float)
        back = np.array([0.0, -math.cos(math.radians(pitch)), math.sin(math.radians(pitch))])
        mv(arm, cur + back * 0.04, pitch, robo.OPEN, tag='park back out')
        log_('  tape moved aside: ok %s, set down at (%.4f, %.4f)' % (ok, cur[0] - g['sx'], cur[1] - g['gy']))
        return (cur[0] - g['sx'], cur[1] - g['gy']) if ok else None
    _value_getters = {
        'table_z': (lambda: Z_TABLE),
        'slot_z': (lambda: Z_SLOT),
        'slot_offsets': (lambda: SLOT_OFF),
        'item_lengths': (lambda: LEN),
        'half_widths': (lambda: HALF_W),
        'grasp_bias': (lambda: BIAS),
        'grasp_offsets': (lambda: GRASP),
        'pitches': (lambda: PITCHES),
        'hover_z': (lambda: HOVER),
        'stand_specs': (lambda: STAND),
        'step_count': (lambda: STEP),
    }
    def workspace_info():
        """Return current nominal workspace geometry and live episode-local skill state."""
        return {k: g() for k, g in _value_getters.items()}
    _fn_sight_item = sight
    _fn_sight_item.__name__ = 'sight_item'
    _fn_sight_item.__doc__ = 'Locate a named item with geometric length and exclusion filters.'
    _fn_item_center = centre
    _fn_item_center.__name__ = 'item_center'
    _fn_item_center.__doc__ = 'Compute functional center of a detected elongated item.'
    _fn_select_pick_pitch = pick_pitch
    _fn_select_pick_pitch.__name__ = 'select_pick_pitch'
    _fn_select_pick_pitch.__doc__ = 'Choose a reachable grasp pitch across candidate contact points.'
    _fn_staging_pose = pliers_staging
    _fn_staging_pose.__name__ = 'staging_pose'
    _fn_staging_pose.__doc__ = 'Compute an obstacle-free staging position relative to the case center.'
    _fn_plan_hover_route = hover_route
    _fn_plan_hover_route.__name__ = 'plan_hover_route'
    _fn_plan_hover_route.__doc__ = 'Plan a low-hover path from c to tgt avoiding an obstacle item.'
    _fn_place_direct = place_direct
    _fn_place_direct.__name__ = 'place_direct'
    _fn_place_direct.__doc__ = 'Pick a compact item and carry it directly into its case slot.'
    _fn_place_staged = place_staged
    _fn_place_staged.__name__ = 'place_staged'
    _fn_place_staged.__doc__ = 'Pick and place an elongated item via an intermediate re-orientation stage.'
    _fn_place_upright_staged = place_stand
    _fn_place_upright_staged.__name__ = 'place_upright_staged'
    _fn_place_upright_staged.__doc__ = 'Pick, carry at controlled pitch, and lay an item into its target slot.'
    _fn_place_low_hover = place_pliers_hover
    _fn_place_low_hover.__name__ = 'place_low_hover'
    _fn_place_low_hover.__doc__ = 'Grip across handles, hover 6 mm over table to staging, re-grip, and stand up for slot placement.'
    _fn_park_obstacle = park_tape
    _fn_park_obstacle.__name__ = 'park_obstacle'
    _fn_park_obstacle.__doc__ = 'Temporarily relocate a blocking compact item to a clear tabletop spot.'
    _fn_park_obstacle_fast = park_tape_cheap
    _fn_park_obstacle_fast.__name__ = 'park_obstacle_fast'
    _fn_park_obstacle_fast.__doc__ = 'Quickly lift and shift a blocking compact item out of a hover corridor.'
    return {'queries': {'workspace_info': workspace_info, 'sight_item': _fn_sight_item, 'item_center': _fn_item_center, 'select_pick_pitch': _fn_select_pick_pitch, 'staging_pose': _fn_staging_pose, 'plan_hover_route': _fn_plan_hover_route}, 'actions': {'place_direct': _fn_place_direct, 'place_staged': _fn_place_staged, 'place_upright_staged': _fn_place_upright_staged, 'place_low_hover': _fn_place_low_hover, 'park_obstacle': _fn_park_obstacle, 'park_obstacle_fast': _fn_park_obstacle_fast}, 'values': _value_getters}


def _build_bin_disposal(robo, emit, inputs):
    print = emit
    T_START = time.time()


    _CHAIN = (
        ((0.0, 0.0, 0.0605), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        ((0.02, 0.0, 0.04), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
        ((-0.264, 0.0, 0.0), (3.1416, 0.0, 0.0), (0.0, 1.0, 0.0)),
        ((0.245, 0.0, -0.056), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
        ((0.06775, 0.0005, -0.0865), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        ((0.02895, 0.0, 0.0865), (-3.1416, 0.0, 0.0), (1.0, 0.0, 0.0)),
    )


    _LIM = ((-3.1, 3.1), (-0.2, 3.1), (0.0, 3.1), (-1.75, 1.75), (-1.52, 1.52), (-3.1, 3.1))


    _BASES = {"left": ((-0.3, -0.45, 0.765), 1.5710982518), "right": ((0.3, -0.45, 0.765), 1.5710982518)}


    TABLE_Z = 0.765


    _TX = (-0.70, 0.70)


    _TY = (-0.60, 0.50)


    _EDGE = 0.03


    TCP_OFF = 0.145


    _TIP_OFF = 0.158


    def _rx(a):
        c, s = math.cos(a), math.sin(a)
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


    def _ry(a):
        c, s = math.cos(a), math.sin(a)
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


    def _rz(a):
        c, s = math.cos(a), math.sin(a)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


    def _aa(axis, angle):
        x, y, z = axis
        c, s, t = math.cos(angle), math.sin(angle), 1.0 - math.cos(angle)
        return np.array([[t * x * x + c, t * x * y - s * z, t * x * z + s * y],
                         [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
                         [t * x * z - s * y, t * y * z + s * x, t * z * z + c]])


    def _hom(rot, pos):
        out = np.eye(4)
        out[:3, :3] = rot
        out[:3, 3] = pos
        return out


    _ORIG = tuple(_hom(_rz(r[2]) @ _ry(r[1]) @ _rx(r[0]), p) for p, r, _ in _CHAIN)


    _AX = tuple(np.asarray(a, dtype=float) for _, _, a in _CHAIN)


    _BT = {k: _hom(_rz(yw), p) for k, (p, yw) in _BASES.items()}


    def k_frames(arm, q):
        t = _BT[arm]
        out = []
        for o, ax, a in zip(_ORIG, _AX, q):
            t = t @ o @ _hom(_aa(ax, float(a)), (0.0, 0.0, 0.0))
            out.append(t)
        return out


    def k_fk(arm, q):
        return k_frames(arm, q)[-1]


    def k_tcp(pose):
        return pose[:3, 3] + pose[:3, 0] * TCP_OFF


    def k_orient(pitch, yaw, roll):
        return _rz(math.radians(90.0 + yaw)) @ _ry(math.radians(pitch)) @ _rx(math.radians(roll))


    def _wrap(d):
        return (d + 180.0) % 360.0 - 180.0


    def k_angles(rot):
        pt = rot[:, 0]
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, -pt[2]))))
        hz = math.hypot(pt[0], pt[1])
        if hz < math.sin(math.radians(1.0)):
            jaw = rot[:, 1]
            return pitch, _wrap(math.degrees(math.atan2(-jaw[1], -jaw[0]))), 0.0
        yaw = math.degrees(math.atan2(pt[1], pt[0])) - 90.0
        rest = k_orient(pitch, yaw, 0.0).T @ rot
        return pitch, _wrap(yaw), _wrap(math.degrees(math.atan2(rest[2, 1], rest[1, 1])))


    def k_roterr(a, b):
        c = (np.trace(a.T @ b) - 1.0) / 2.0
        return math.degrees(math.acos(max(-1.0, min(1.0, c))))


    def _rotvec(rot):
        c = (np.trace(rot) - 1.0) / 2.0
        ang = math.acos(max(-1.0, min(1.0, c)))
        if ang < 1e-9:
            return np.zeros(3)
        w = np.array([rot[2, 1] - rot[1, 2], rot[0, 2] - rot[2, 0], rot[1, 0] - rot[0, 1]])
        s = math.sin(ang)
        if s < 1e-6:
            axis = np.sqrt(np.maximum(np.diag(rot) + 1.0, 0.0) / 2.0)
            axis = axis * np.sign(w + (w == 0))
            return axis / np.linalg.norm(axis) * ang
        return w / (2 * s) * ang


    def _jac(arm, q):
        fr = k_frames(arm, q)
        end = fr[-1]
        pt = end[:3, 3] + end[:3, 0] * TCP_OFF
        j = np.zeros((6, 6))
        for i, (t, ax) in enumerate(zip(fr, _AX)):
            a = t[:3, :3] @ ax
            j[:3, i] = np.cross(a, pt - t[:3, 3])
            j[3:, i] = a
        return j, end


    def k_collides(arm, q):
        def over(p):
            return (_TX[0] - _EDGE <= p[0] <= _TX[1] + _EDGE) and (_TY[0] - _EDGE <= p[1] <= _TY[1] + _EDGE)

        fr = k_frames(arm, q)
        for t in fr[1:]:
            if t[2, 3] < TABLE_Z + 0.015 and over(t[:3, 3]):
                return True
        tip = fr[-1][:3, 3] + fr[-1][:3, 0] * _TIP_OFF
        return bool(tip[2] < TABLE_Z + 0.002 and over(tip))


    _LO = np.array([a for a, _ in _LIM])


    _HI = np.array([b for _, b in _LIM])


    def k_solve(arm, target, seed, pos_tol=0.002, rot_tol=1.0, iters=150):
        q = np.array(seed, dtype=float)
        for _ in range(iters):
            j, end = _jac(arm, q)
            pt = end[:3, 3] + end[:3, 0] * TCP_OFF
            dp = target[:3, 3] - pt
            dr = _rotvec(target[:3, :3] @ end[:3, :3].T)
            pe, re_ = float(np.linalg.norm(dp)), math.degrees(float(np.linalg.norm(dr)))
            if pe < pos_tol * 0.25 and re_ < rot_tol * 0.25:
                break
            err = np.concatenate([dp, 0.2 * dr])
            jj = j.copy()
            jj[3:] *= 0.2
            step = jj.T @ np.linalg.solve(jj @ jj.T + 0.02 ** 2 * np.eye(6), err)
            n = float(np.linalg.norm(step))
            if n > 0.25:
                step *= 0.25 / n
            q = np.clip(q + step, _LO, _HI)
        end = k_fk(arm, q)
        pt = end[:3, 3] + end[:3, 0] * TCP_OFF
        pe = float(np.linalg.norm(target[:3, 3] - pt))
        re_ = k_roterr(target[:3, :3], end[:3, :3])
        return q, pe, re_, (pe <= pos_tol and re_ <= rot_tol), k_collides(arm, q)


    _Q0 = np.zeros(6)


    def k_best(arm, target, cur):
        cur = np.array(cur, dtype=float)
        seeds = [cur]
        for d in (math.pi, -math.pi):
            s = cur.copy()
            s[5] += d
            if _LIM[5][0] <= s[5] <= _LIM[5][1]:
                seeds.append(s)
        seeds.append(_Q0.copy())
        rng = np.random.default_rng(0)
        seeds.extend(cur + rng.normal(0.0, 0.6, size=6) for _ in range(6))
        good, miss = [], []
        for s in seeds:
            r = k_solve(arm, target, s)
            (good if r[3] and not r[4] else miss).append(r)
        if good:
            w = np.array([2.0, 2.0, 1.5, 1.0, 1.0, 0.5])
            return min(good, key=lambda r: float(np.sum(w * np.abs(r[0] - cur))))
        return min(miss, key=lambda r: (r[4], r[1] + 0.1 * math.radians(r[2])))


    def _slerp(a, b, t):
        rv = _rotvec(a.T @ b)
        ang = float(np.linalg.norm(rv))
        if ang < 1e-9:
            return a.copy()
        return a @ _aa(rv / ang, ang * t)


    def k_line(arm, q0, target):
        start = k_fk(arm, q0)
        p0 = start[:3, 3] + start[:3, 0] * TCP_OFF
        dist = float(np.linalg.norm(target[:3, 3] - p0))
        turn = k_roterr(start[:3, :3], target[:3, :3])
        n = max(1, math.ceil(dist / 0.02), math.ceil(turn / 8.0))
        q = np.array(q0, dtype=float)
        out = []
        for k in range(1, n + 1):
            t = k / n
            way = np.eye(4)
            way[:3, :3] = _slerp(start[:3, :3], target[:3, :3], t)
            way[:3, 3] = p0 + (target[:3, 3] - p0) * t
            r = k_solve(arm, way, q)
            if not r[3]:
                return out, "reach"
            if r[4]:
                return out, "table"
            if float(np.max(np.abs(r[0] - q))) > 0.6:
                return out, "flip"
            q = r[0]
            out.append(q)
        return out, None


    def k_target(arm, q, xyz, pitch, yaw, roll):
        cur = k_angles(k_fk(arm, q)[:3, :3])
        want = tuple(float(v) if v is not None else c for v, c in zip((pitch, yaw, roll), cur))
        t = np.eye(4)
        t[:3, :3] = k_orient(*want)
        t[:3, 3] = [float(v) for v in xyz]
        return t, want


    def k_steps(q, ways):
        n = 0
        a = np.array(q, dtype=float)
        for w in ways:
            b = np.array(w, dtype=float)
            n += max(1, math.ceil(float(np.max(np.abs(b - a))) / 0.15))
            a = b
        return n


    def swing_clear(arm, q0, q1, zmin):
        """The grasp point and fingertips stay above zmin along a straight joint-space swing."""
        q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
        for t in np.linspace(0.0, 1.0, 13)[1:]:
            q = q0 + (q1 - q0) * t
            pose = k_fk(arm, q)
            if k_tcp(pose)[2] < zmin or (pose[:3, 3] + pose[:3, 0] * _TIP_OFF)[2] < zmin - 0.02:
                return False
            if k_collides(arm, q):
                return False
        return True


    def k_plan(arm, q, xyz, pitch=None, yaw=None, roll=None, path="line", empty=False, zmin=None):
        """What move_to will do: (ok, final joints, est. actions, kind).  Mirrors the library's choice.

        With path 'joint' the swing must also stay above zmin (when given)."""
        target, want = k_target(arm, q, xyz, pitch, yaw, roll)
        cands = [target]
        if empty:
            cands.append(k_target(arm, q, xyz, want[0], want[1], want[2] + 180.0)[0])
        opts = []
        why = None
        for t in cands:
            q1, pe, re_, ok, col = k_best(arm, t, q)
            near = pe <= 0.02 and re_ <= 8.0
            if not ok and not near:
                why = why or "reach"
                continue
            if col:
                why = why or "table"
                continue
            goal = t
            if not ok:
                fq = k_fk(arm, q1)
                goal = np.eye(4)
                goal[:3, :3] = fq[:3, :3]
                goal[:3, 3] = k_tcp(fq)
            if path in ("line", "auto"):
                ways, w = k_line(arm, q, goal)
                if w is None:
                    opts.append((not ok, float(np.sum(np.abs(ways[-1] - np.asarray(q)))), ways, "line"))
                    continue
                if path == "line":
                    why = why or ("line-" + w)
                    continue
            opts.append((not ok, float(np.sum(np.abs(q1 - np.asarray(q)))), [q1], "joint"))
        if not opts:
            return False, None, 0, why
        _, _, ways, kind = min(opts, key=lambda o: (o[0], o[1]))
        if kind == "joint" and zmin is not None and not swing_clear(arm, q, ways[-1], zmin):
            return False, None, 0, "swing-low"
        return True, np.array(ways[-1]), k_steps(q, ways) + 1, kind


    def arm_points(arm, q):
        """Points along an arm's links and gripper (for keeping the two arms apart)."""
        fr = k_frames(arm, q)
        pts = [np.array(_BASES[arm][0])] + [t[:3, 3] for t in fr]
        end = fr[-1]
        pts.append(end[:3, 3] + end[:3, 0] * 0.158)
        out = []
        for p, r in zip(pts[:-1], pts[1:]):
            for t in (0.0, 0.33, 0.66):
                out.append(p + (r - p) * t)
        out.append(pts[-1])
        for s in (-1.0, 1.0):
            out.append(end[:3, 3] + end[:3, 0] * 0.13 + end[:3, 1] * 0.055 * s)
        return np.array(out)


    def arms_apart(arm, q, other_q):
        other = "right" if arm == "left" else "left"
        a, b = arm_points(arm, q), arm_points(other, other_q)
        d = np.min(np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2))
        return d > 0.09


    def swing_clear2(arm, q0, q1, ztab, zbin):
        """A joint swing keeps the grasp point above ztab over the table (x > -0.46) and above zbin elsewhere."""
        q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
        for t in np.linspace(0.0, 1.0, 13)[1:]:
            q = q0 + (q1 - q0) * t
            pose = k_fk(arm, q)
            p = k_tcp(pose)
            tip = pose[:3, 3] + pose[:3, 0] * _TIP_OFF
            lim = ztab if p[0] > -0.46 else zbin
            if p[2] < lim or tip[2] < lim - 0.015 or k_collides(arm, q):
                return False
        return True


    BIN = (-0.62, -0.11)          # dustbin centre; opening about +-0.18 m, rim z 0.725, floor z 0.29


    BASE = {"left": (-0.30, -0.45), "right": (0.30, -0.45)}


    LIMIT = 700


    RESERVE = 30                  # native actions kept for bringing both arms home


    SURVEY = {"left": ([-0.30, -0.34, 1.10], 35.0, -10.0), "right": ([0.30, -0.34, 1.10], 35.0, 10.0)}


    OPEN, CLOSE, KEEP = robo.OPEN, robo.CLOSE, robo.KEEP


    PROMPTS = ["bottle", "white bottle", "pink bottle", "green bottle", "yellow bottle",
               "pale yellow bottle", "blue and white bottle", "cola bottle with red label",
               "black bottle", "beige bottle", "small white bottle", "large white bottle",
               "white bottle lying on the table", "bottle lying on its side", "plastic bottle"]


    USED = [0]


    VARIANT = [0]


    KNOWN = []                    # the other objects of the last scan (for path heights and spots)


    class Stop(Exception):
        pass


    def say(*a):
        print(*a, flush=True)


    def f3(v):
        return "(%.3f,%.3f,%.3f)" % tuple(float(x) for x in v)


    def S():
        return robo.state()


    def qnow(arm):
        return np.array(S().arm(arm).joints, dtype=float)


    def other_of(arm):
        return "right" if arm == "left" else "left"


    def heading(arm, x, y):
        bx, by = BASE[arm]
        return math.degrees(math.atan2(-(x - bx), y - by))


    def spent(r):
        USED[0] += int(getattr(r, "steps_used", 0) or 0)
        step = getattr(r, "step", None)
        if step is not None:
            USED[0] = max(USED[0], int(step))
        if getattr(r, "truncated", False):
            raise Stop("episode over")


    def left_steps():
        return LIMIT - USED[0]


    def path_top(p0, p1, skip=None):
        """Highest top of the known objects within 0.11 m of the straight path p0 -> p1 (xy)."""
        a, b = np.asarray(p0[:2], float), np.asarray(p1[:2], float)
        top = 0.0
        for o in KNOWN:
            if o is skip:
                continue
            c = np.array([o["x"], o["y"]])
            ab = b - a
            t = 0.0 if float(ab @ ab) < 1e-9 else float(np.clip((c - a) @ ab / float(ab @ ab), 0.0, 1.0))
            if np.linalg.norm(a + ab * t - c) < 0.11:
                top = max(top, o["top"])
        return top


    def seg_plan(arm, q, empty, seg, other_q=None):
        xyz, pitch, yaw, roll, mode, grip, ztab, zbin = seg
        if mode == "line":
            ok, q1, est, _ = k_plan(arm, q, xyz, pitch, yaw, roll, "line", empty)
            path = "line"
        else:
            ok, q1, est, kind = k_plan(arm, q, xyz, pitch, yaw, roll, "joint", empty)
            path = "joint"
            if ok and not swing_clear2(arm, q, q1, ztab, zbin):
                ok = False
            z0 = float(k_tcp(k_fk(arm, q))[2])
            x0 = float(k_tcp(k_fk(arm, q))[0])
            line_high = min(z0, xyz[2]) >= ztab - 0.01 or (x0 < -0.46 and xyz[0] < -0.46)
            if line_high:
                okl, ql, estl, _ = k_plan(arm, q, xyz, pitch, yaw, roll, "line", empty)
                if okl and (not ok or estl <= est + 3):
                    ok, q1, est, path = True, ql, estl, "line"
        if ok and other_q is not None and not arms_apart(arm, q1, other_q):
            return False, None, 0, None
        return ok, q1, est, path


    def chain(arm, segs, q=None, empty=None):
        """Simulate segments from the current joints: (ok, est actions, joints at the end)."""
        q = qnow(arm) if q is None else q
        empty = (S().arm(arm).gripper >= 0.9) if empty is None else empty
        oq = qnow(other_of(arm))
        total = 0
        for seg in segs:
            grip = seg[5]
            if grip == CLOSE:
                empty = False
            elif grip == OPEN:
                empty = True
            ok, q, est, _ = seg_plan(arm, q, empty and grip != CLOSE, seg, oq)
            if not ok:
                return False, 0, None
            total += est
        return True, total, q


    def go(arm, seg, tag=""):
        """One checked motion: the Move, or None when the model says it cannot be done."""
        xyz, pitch, yaw, roll, mode, grip, ztab, zbin = seg
        empty = S().arm(arm).gripper >= 0.9 and grip != CLOSE
        ok, _, est, path = seg_plan(arm, qnow(arm), empty, seg, qnow(other_of(arm)))
        if not ok:
            say(f"  x {tag} {arm} {f3(xyz)} p{pitch} y{yaw}")
            return None
        if USED[0] + est > LIMIT - 4:
            raise Stop("no budget for " + tag)
        m = robo.move_to([float(v) for v in xyz], arm=arm, gripper=grip, pitch=pitch, yaw=yaw, roll=roll, path=path)
        spent(m)
        if m.ik_error or not m.reached or m.blocked:
            say(f"  ! {tag} {arm} {f3(m.final_xyz)} d={m.dist_to_target_m:.3f} reached={m.reached} "
                f"blocked={m.blocked} ik={m.ik_error}")
        return m


    def run(arm, segs, tag=""):
        """Execute segments; stops at the first one that cannot be planned (None) or is blocked."""
        m = True
        for i, seg in enumerate(segs):
            m = go(arm, seg, f"{tag}{i}")
            if m is None:
                return None
            if m.blocked:
                return m
        return True


    def L(xyz, pitch=None, yaw=None, roll=None, grip=KEEP):
        return (list(xyz), pitch, yaw, roll, "line", grip, None, None)


    def W(xyz, pitch=None, yaw=None, roll=None, grip=KEEP, ztab=1.0, zbin=0.80):
        return (list(xyz), pitch, yaw, roll, "swing", grip, ztab, zbin)


    def to_survey(arm):
        """To the survey pose: straight up first when low over the table, then a swing that stays high."""
        xyz, p, y = SURVEY[arm]
        st = S().arm(arm)
        if math.dist(st.tcp_pos, xyz) < 0.02:
            return True
        tp = st.tcp_pos
        zt = max(0.86, path_top(tp, xyz) + 0.04)
        up = min(1.05, max(zt + 0.03, tp[2] + 0.05))
        opts = [[W(xyz, p, y, 0.0, KEEP, zt, 0.80)]]
        for pu in (None, 45.0, 30.0, 0.0):
            opts.append([L([tp[0], tp[1], up], pu), W(xyz, p, y, 0.0, KEEP, zt, 0.80)])
        opts.append([L([tp[0], tp[1], 1.05], 30.0), W(xyz, p, y, 0.0, KEEP, max(zt, 1.02), 0.80)])
        for segs in opts:
            ok, est, _ = chain(arm, segs)
            if ok:
                return run(arm, segs, f"survey-{arm}") is True
        say(f"  x no way to the survey pose for {arm}: home first")
        h = robo.home(arm)
        spent(h)
        segs = [W(xyz, p, y, 0.0, KEEP, 0.90, 0.80)]
        if chain(arm, segs)[0]:
            return run(arm, segs, f"survey-{arm}") is True
        return False


    def robo_open(arm):
        r = robo.set_gripper(arm, OPEN)
        spent(r)
        return r


    def reading(s, prompt):
        if not s.found or s.center_xyz is None or s.height_m is None:
            return None
        if (s.score or 0.0) < 0.35:
            return None
        x, y, z = s.center_xyz
        if not (-0.40 < x < 0.62 and -0.36 < y < 0.14):
            return None
        note = s.note or ""
        h = float(s.height_m)
        r = {"x": float(x), "y": float(y), "h": h, "top": float(s.top_z), "views": int(s.views), "note": note,
             "gy": float(s.grasp_yaw or 0.0), "ax": float(s.long_axis_deg or 0.0), "L": float(s.length_m or 0.0),
             "W": float(s.width_m or 0.0), "px": s.centroid, "score": float(s.score), "prompt": prompt,
             "camera": s.camera}
        rough = "roughly" in note
        r["kind"] = "U" if h >= 0.11 else "L"
        r["good"] = s.views >= 2 and (not note or (rough and (h >= 0.13 or h <= 0.09)))
        return r


    def quality(r):
        return (2 if r["good"] else (1 if r["views"] >= 2 else 0), r["score"])


    def scan(tag, min_score=0.2):
        objs = []
        for p in PROMPTS:
            try:
                s = robo.locate(p, min_score=min_score)
            except Exception as e:  # noqa: BLE001
                say(f"  locate {p!r} failed: {e}")
                continue
            r = reading(s, p)
            if r is None:
                continue
            for o in objs:
                same_px = o["px"] and r["px"] and abs(o["px"][0] - r["px"][0]) + abs(o["px"][1] - r["px"][1]) < 26
                if same_px or (o["good"] and r["good"] and math.hypot(o["x"] - r["x"], o["y"] - r["y"]) < 0.04):
                    if quality(r) > quality(o):
                        o.update(r)
                    break
            else:
                objs.append(r)
        objs.sort(key=lambda o: o["x"])
        say(f"[{tag}] t={time.time() - T_START:.0f}s used={USED[0]} found {len(objs)}: " + "; ".join(
            f"{o['prompt']}@({o['x']:.3f},{o['y']:.3f}) h{o['h']:.3f} w{o['W']:.3f} v{o['views']}"
            f"{'' if o['good'] else '?'} {o['kind']}" for o in objs))
        return objs


    def variant(prompt):
        VARIANT[0] += 1
        forms = ["the {}", "a {}", "{} on the table", "the {} on the table", "one {}"]
        return forms[VARIANT[0] % len(forms)].format(prompt)


    def look_and_measure(arm, o):
        """From a pose above the object (its wrist camera looking down on it) measure it again."""
        x, y = o["x"], o["y"]
        cur = S().arm(arm).tcp_pos
        ztab = max(0.90, path_top(cur, (x, y), o) + 0.04)
        done = False
        for look, pitch, yaw in look_pose(arm, o):
            segs = [W(look, pitch, yaw, 0.0, OPEN, min(ztab, look[2] - 0.01), 0.82)]
            if cur[2] < ztab - 0.01:
                segs.insert(0, L([cur[0], cur[1], min(1.05, ztab + 0.02)], grip=OPEN))
            ok, est, _ = chain(arm, segs)
            if ok:
                done = run(arm, segs, "look") is True
                break
        if not done:
            say("  x no look pose")
            return o
        wrist = "cam_left_wrist" if arm == "left" else "cam_right_wrist"
        best = None
        for cam in ("cam_head", wrist):
            for p in (variant(o["prompt"]),):
                try:
                    s = robo.locate(p, camera=cam)
                except Exception as e:  # noqa: BLE001
                    say(f"  look locate failed: {e}")
                    continue
                r = reading(s, o["prompt"])
                if r is None or math.hypot(r["x"] - x, r["y"] - y) > (0.08 if o["good"] else 0.20):
                    continue
                if best is None or quality(r) > quality(best):
                    best = r
        if best is None or quality(best) < quality(o) and o["good"]:
            say(f"  look: keep the scan reading ({x:.3f},{y:.3f})")
            return o
        say(f"  look ({x:.3f},{y:.3f}) -> ({best['x']:.3f},{best['y']:.3f}) h{best['h']:.3f} w{best['W']:.3f} "
            f"v{best['views']} {best['kind']} {best['note'][:24]}")
        return best


    def side_plan(arm, o, q=None):
        """Upright bottle: level (or tilted) fingers come down over it and close at mid-height."""
        x, y, h = o["x"], o["y"], max(0.12, min(o["h"], 0.26))
        zg = TABLE_Z + min(max(0.5 * h, 0.075), 0.115)
        zpre = TABLE_Z + h + 0.035
        yaw = heading(arm, x, y)
        for pitch in (0.0, 20.0, 35.0, 50.0):
            for zp in (zpre, zpre - 0.015):
                segs = [W([x, y, zp], pitch, yaw, 0.0, OPEN, zp - 0.025, 0.80), L([x, y, zg], pitch, yaw, 0.0, OPEN)]
                if not chain(arm, segs, q)[0]:
                    continue
                for lz in (0.05, 0.03):
                    lift = [L([x, y, zg + lz], pitch, yaw, 0.0, CLOSE)]
                    ok, est, _ = chain(arm, segs + lift, q)
                    if ok:
                        return {"kind": "U", "x": x, "y": y, "zg": zg, "pitch": pitch, "yaw": yaw, "h": h,
                                "segs": segs, "lift": lift, "est": est + 4}
        return None


    def top_plan(arm, o, q=None):
        """Lying bottle: fingers from above (or tilted along its axis), closing across its body."""
        x, y = o["x"], o["y"]
        g = o["gy"]
        dia = min(max(o["W"], 0.05), 0.085) if o["good"] else 0.065
        zg = min(0.808, max(0.785, TABLE_Z + 0.5 * dia))
        want = heading(arm, x, y)
        y1, y2 = _wrap(g), _wrap(g + 180.0)
        near = y1 if abs(_wrap(y1 - want)) <= abs(_wrap(y2 - want)) else y2
        ax = math.radians(o["ax"])
        ux, uy = math.cos(ax), math.sin(ax)
        bx, by = BASE[arm]
        if ux * (bx - x) + uy * (by - y) < 0:
            ux, uy = -ux, -uy                     # along the bottle, towards this arm
        for gp in (90.0, 75.0, 60.0):
            for shift in (0.0, 0.03):
                gx, gy_ = x + shift * ux, y + shift * uy
                zz = zg + (0.0 if gp > 89 else 0.004)
                for pre in (0.08, 0.055):
                    segs = [W([gx, gy_, zz + pre], gp, near, 0.0, OPEN, zz + pre - 0.025, 0.80),
                            L([gx, gy_, zz], gp, near, 0.0, OPEN)]
                    if not chain(arm, segs, q)[0]:
                        continue
                    for lp, lz in ((gp, 0.06), (gp, 0.04), (60.0, 0.05), (45.0, 0.05), (gp, 0.025)):
                        lift = [L([gx, gy_, zz + lz], lp, None, None, CLOSE)]
                        ok, est, _ = chain(arm, segs + lift, q)
                        if ok:
                            return {"kind": "L", "x": gx, "y": gy_, "zg": zz, "pitch": gp, "yaw": near, "h": o["h"],
                                    "segs": segs, "lift": lift, "est": est + 4}
        return None


    def grasp_plan(arm, o, q=None):
        return side_plan(arm, o, q) if o["kind"] == "U" else top_plan(arm, o, q)


    def look_pose(arm, o):
        x, y = o["x"], o["y"]
        bx, by = BASE[arm]
        d = math.hypot(x - bx, y - by) or 1.0
        ux, uy = (x - bx) / d, (y - by) / d
        top = o["top"] if o["good"] else TABLE_Z + (0.25 if o["kind"] == "U" or o["views"] < 2 else 0.08)
        zl0 = min(1.08, max(0.96, top + 0.10))
        yaw = heading(arm, x, y)
        return [([x - back * ux, y - back * uy, zl0 + dz], pitch, yaw)
                for back, dz, pitch in ((0.05, 0.0, 45.0), (0.05, 0.0, 55.0), (0.08, 0.03, 35.0), (0.02, -0.04, 45.0),
                                        (0.10, 0.0, 30.0))]


    def pickable(arm, o):
        """Can this arm take the object, starting from a look pose above it?"""
        for xyz, pitch, yaw in look_pose(arm, o)[:3]:
            t, _ = k_target(arm, _Q0, xyz, pitch, yaw, 0.0)
            q1, pe, re_, ok, col = k_best(arm, t, qnow(arm))
            if not ok or col:
                continue
            if not arms_apart(arm, q1, qnow(other_of(arm))):
                continue
            if grasp_plan(arm, o, q1) is not None:
                return True
        return False


    def do_grasp(arm, g):
        """From the look pose: down over it, close, lift a little.  True when something is held."""
        x, y = g["x"], g["y"]
        m = run(arm, g["segs"], "grasp")
        if m is None:
            return False
        if m is not True or S().arm(arm).tcp_pos[2] > g["zg"] + 0.02:
            say("  descent stopped short: abort this grasp")
            p = S().arm(arm).tcp_pos
            go(arm, L([p[0], p[1], p[2] + 0.10], grip=OPEN), "back-up")
            return False
        r = robo.set_gripper(arm, CLOSE)
        spent(r)
        say(f"  close {arm}: holding={r.holding} width={r.width_m}")
        if not r.holding or not (0.03 <= (r.width_m or 0.0) <= 0.10):
            robo_open(arm)
            p = S().arm(arm).tcp_pos
            go(arm, L([p[0], p[1], p[2] + 0.12], grip=OPEN), "back-up")
            return False
        if run(arm, g["lift"], "lift") is not True:
            p = S().arm(arm).tcp_pos
            go(arm, L([p[0], p[1], p[2] + 0.04], grip=CLOSE), "lift2")
        still = S().arm(arm).gripper
        if still < 0.15:
            say(f"  lost it on the lift (opening {still:.2f})")
            robo_open(arm)
            return False
        return True


    def carry_options(g):
        """(carry height, drop height) for what is held."""
        if g["kind"] == "U":
            return g["zg"] + 0.05, max(0.80, g["zg"] - 0.03)
        return 0.86, 0.82


    def drop_in_bin(g):
        """Attempt a drop at the dustbin. True records the attempt, not containment."""
        arm = "left"
        zc, zdrop = carry_options(g)
        st = S().arm(arm)
        p0 = st.tcp_pos
        zc = max(zc, path_top(p0, BIN) + 0.03 + (g["zg"] - TABLE_Z if g["kind"] == "U" else 0.04))
        pitch0 = st.pitch
        chosen = None
        best = None
        for bx, by in (BIN, (-0.58, -0.12), (-0.66, -0.10), (-0.60, -0.17), (-0.60, -0.05)):
            pitches = [pitch0] + [pp for pp in (90.0, 75.0, 60.0, 45.0, 0.0) if abs(pp - pitch0) > 4]
            for pt in pitches:
                for yw in (None, heading(arm, bx, by), 0.0, 30.0, -30.0, 60.0):
                    rl = None if yw is None else 0.0
                    segs = [W([bx, by, zc], pt, yw, rl, CLOSE, zc - 0.02, zdrop),
                            L([bx, by, zdrop], pt, yw, rl, CLOSE)]
                    if p0[2] < zc - 0.01:
                        segs.insert(0, L([p0[0], p0[1], zc], grip=CLOSE))
                    ok, est, _ = chain(arm, segs)
                    if ok and (best is None or est < best):
                        best, chosen = est, segs
                    if chosen is not None and best is not None and best < 25:
                        break
                if chosen is not None:
                    break
            if chosen is not None:
                break
        if chosen is None:
            say("  x no way into the bin: keep holding")
            return False
        run(arm, chosen, "bin")
        robo_open(arm)
        robo_open(arm)
        # straight up out of the way of the falling bottle before any sideways motion
        p = S().arm(arm).tcp_pos
        for pu in (None, 60.0, 45.0):
            if go(arm, L([p[0], p[1], p[2] + 0.07], pu), "bin-up") is not None:
                break
        return True


    SPOTS = [(-0.02, -0.12), (0.02, -0.07), (-0.05, -0.17), (0.04, -0.16), (-0.08, -0.07), (0.0, -0.03)]


    def place_spot(g, others):
        """Right arm, holding: put the bottle down in the middle as it was picked (same pitch)."""
        arm = "right"
        zc, _ = carry_options(g)
        st = S().arm(arm)
        p0, pitch0 = st.tcp_pos, st.pitch
        zp = g["zg"] + 0.006
        for hx, hy in SPOTS:
            if any(math.hypot(o["x"] - hx, o["y"] - hy) < 0.13 for o in others):
                continue
            fake = {"x": hx, "y": hy, "h": g["h"], "top": TABLE_Z + (g["h"] if g["kind"] == "U" else 0.065),
                    "gy": 0.0, "ax": 90.0, "W": 0.065, "good": True, "kind": g["kind"]}
            if not pickable("left", fake):
                continue
            for yw in (None, heading(arm, hx, hy), 0.0, 30.0, -30.0, 60.0, -60.0):
                roll = None if yw is None else 0.0
                segs = [W([hx, hy, zc], pitch0, yw, roll, CLOSE, zc - 0.02, 0.80),
                        L([hx, hy, zp], pitch0, yw, roll, CLOSE)]
                if p0[2] < zc - 0.01:
                    segs.insert(0, L([p0[0], p0[1], zc], grip=CLOSE))
                ok, est, _ = chain(arm, segs)
                if ok:
                    if run(arm, segs, "spot") is None:
                        return None
                    robo_open(arm)
                    st = S().arm(arm)
                    go(arm, L([st.tcp_pos[0], st.tcp_pos[1], st.tcp_pos[2] + 0.07]), "spot-up")
                    return {"x": hx, "y": hy, "kind": g["kind"], "h": g["h"], "yaw": st.yaw}
        say("  no spot to put it down")
        return None


    def left_allowed(o):
        # the left arm reaches far to the right (upright bottles: a level grasp); there its gripper
        # comes near the right arm, which arms_apart() checks pose by pose
        if o["kind"] == "U":
            return o["x"] <= (0.33 if o["y"] > -0.15 else 0.25)
        return o["x"] <= (0.18 if o["y"] > -0.10 else 0.12)


    def pick_arm(o, prefer=None):
        order = ["left", "right"] if prefer != "right" else ["right", "left"]
        for arm in order:
            if arm == "left" and not left_allowed(o):
                continue
            if pickable(arm, o):
                return arm
        if not left_allowed(o) and pickable("left", o):
            return "left"
        return None


    def arm_order(o):
        first = pick_arm(o)
        out = [first] if first else []
        for arm in ("left", "right"):
            if arm not in out and (arm == "right" or left_allowed(o) or not out):
                out.append(arm)
        return out


    def handle(o, others, placed):
        arms = arm_order(o)
        need = 70 if arms and arms[0] == "left" else 130
        if need > left_steps() - RESERVE:
            say(f"  not enough budget for this bottle ({need} > {left_steps() - RESERVE})")
            return "stop"
        g = None
        arm = None
        o2 = o
        for i, arm in enumerate(arms):
            if i > 0 and not pickable(arm, o2):
                continue
            o2 = look_and_measure(arm, o2)
            g = grasp_plan(arm, o2)
            if g is not None:
                break
            say(f"  {arm}: no grasp for {o2['prompt']} at ({o2['x']:.3f},{o2['y']:.3f}) {o2['kind']}")
            to_survey(arm)
        if g is None:
            return "skip"
        say(f"  {arm} takes {o2['prompt']} ({g['x']:.3f},{g['y']:.3f}) {g['kind']} pitch {g['pitch']:.0f} "
            f"yaw {g['yaw']:.0f} zg {g['zg']:.3f} est {g['est']}")
        if not do_grasp(arm, g):
            to_survey(arm)
            return "miss"
        KNOWN[:] = list(others)
        if arm == "left":
            if not drop_in_bin(g):
                # cannot get into the bin from here: put it back down where it was, and give up on it
                p = S().arm(arm).tcp_pos
                go(arm, L([p[0], p[1], g["zg"] + 0.005], grip=CLOSE), "put-back")
                robo_open(arm)
                to_survey(arm)
                return "skip"
            to_survey("left")
            return "drop_attempted"
        res = place_spot(g, others)
        if res is None:
            p = S().arm(arm).tcp_pos
            go(arm, L([p[0], p[1], g["zg"] + 0.005], grip=CLOSE), "put-back")
            robo_open(arm)
        to_survey("right")
        if res is None:
            return "miss"
        placed.append(res)
        return "placed"
    _value_getters = {
        'table_z': (lambda: TABLE_Z),
        'bin_pose': (lambda: BIN),
        'detection_prompts': (lambda: PROMPTS),
        'known_items': (lambda: KNOWN),
        'surface_variant': (lambda: VARIANT),
        'relay_spots': (lambda: SPOTS),
        'survey_poses': (lambda: SURVEY),
        'step_count': (lambda: USED),
    }
    def workspace_info():
        """Return current nominal workspace geometry and live episode-local skill state."""
        return {k: g() for k, g in _value_getters.items()}
    _fn_scan_items = scan
    _fn_scan_items.__name__ = 'scan_items'
    _fn_scan_items.__doc__ = 'Scan tabletop upright items and return clustered candidate detections.'
    _fn_plan_grasp = grasp_plan
    _fn_plan_grasp.__name__ = 'plan_grasp'
    _fn_plan_grasp.__doc__ = 'Compute reachable arm grasp geometry and pitch candidates for item o.'
    _fn_carry_heights = carry_options
    _fn_carry_heights.__name__ = 'carry_heights'
    _fn_carry_heights.__doc__ = 'Return safe carry and drop heights for a grasped item.'
    _fn_inspect_and_measure = look_and_measure
    _fn_inspect_and_measure.__name__ = 'inspect_and_measure'
    _fn_inspect_and_measure.__doc__ = "Move the arm's wrist camera above item o to refine pose and dimensions."
    _fn_execute_grasp = do_grasp
    _fn_execute_grasp.__name__ = 'execute_grasp'
    _fn_execute_grasp.__doc__ = 'Descend from the look pose, close gripper, and lift slightly to test hold.'
    _fn_drop_into_bin = drop_in_bin
    _fn_drop_into_bin.__name__ = 'drop_into_bin'
    _fn_drop_into_bin.__doc__ = 'Carry a held item over the disposal bin and release it.'
    _fn_stage_center = place_spot
    _fn_stage_center.__name__ = 'stage_center'
    _fn_stage_center.__doc__ = 'Place a held item at a clear central relay spot for the opposite arm.'
    _fn_handle_item = handle
    _fn_handle_item.__name__ = 'handle_item'
    _fn_handle_item.__doc__ = 'Measure, grasp, optionally relay across arms, and deposit one item into the bin.'
    return {'queries': {'workspace_info': workspace_info, 'scan_items': _fn_scan_items, 'plan_grasp': _fn_plan_grasp, 'carry_heights': _fn_carry_heights}, 'actions': {'inspect_and_measure': _fn_inspect_and_measure, 'execute_grasp': _fn_execute_grasp, 'drop_into_bin': _fn_drop_into_bin, 'stage_center': _fn_stage_center, 'handle_item': _fn_handle_item}, 'values': _value_getters}


def _build_scoop_transfer(robo, emit, inputs):
    print = emit
    _raw_pc = inputs.get('tray_center')
    _bind_pan_pc = list(_raw_pc)[:2] if _raw_pc is not None else [-0.1, -0.1]
    _raw_alpha = inputs.get('tray_angle')
    _bind_pan_alpha = float(_raw_alpha) if _raw_alpha is not None else 0.0
    _bind_pan_RANDOM = inputs.get('adaptive_surface', False)
    pc = _bind_pan_pc
    alpha = _bind_pan_alpha
    RANDOM = _bind_pan_RANDOM
    TABLE = 0.765


    BUDGET = 1000


    USED = [0]


    class Done(Exception):
        pass


    def P(*a):
        print(*a)


    def fmt(v):
        return '(' + ','.join('%.3f' % float(x) for x in v) + ')'


    def wrap(d):
        return (d + 180.0) % 360.0 - 180.0


    def ang(v):
        return math.degrees(math.atan2(v[1], v[0]))


    def unit(deg):
        r = math.radians(deg)
        return np.array([math.cos(r), math.sin(r)])


    def cam(c='cam_head'):
        m = robo.camera_meta(c)
        return np.array(m['intrinsic_matrix'], float), np.array(m['extrinsic_matrix'], float)


    def pix_ray(K, E, r, c):
        d = np.array([(c - K[0, 2]) / K[0, 0], -(r - K[1, 2]) / K[1, 1], -1.0])
        return E[:3, 3].copy(), E[:3, :3] @ d


    def pix2plane(K, E, r, c, z):
        o, d = pix_ray(K, E, r, c)
        return o + d * ((z - o[2]) / d[2])


    def proj(K, E, p):
        q = E[:3, :3].T @ (np.asarray(p, float) - E[:3, 3])
        return K[1, 2] - K[1, 1] * q[1] / (-q[2]), K[0, 2] + K[0, 0] * q[0] / (-q[2])


    def plane_maps(K, E, z):
        cols, rows = np.meshgrid(np.arange(640), np.arange(480))
        dc = np.stack([(cols - K[0, 2]) / K[0, 0], -(rows - K[1, 2]) / K[1, 1], -np.ones(cols.shape)], -1)
        d = dc @ E[:3, :3].T
        t = (z - E[2, 3]) / d[..., 2]
        return E[0, 3] + t * d[..., 0], E[1, 3] + t * d[..., 1]


    def rect_mask(XY, cx, cy, L, W, a_deg, m):
        X, Y = XY
        u = unit(a_deg)
        dx, dy = X - cx, Y - cy
        al = dx * u[0] + dy * u[1]
        la = -dx * u[1] + dy * u[0]
        return (np.abs(al) < L / 2 + m) & (np.abs(la) < W / 2 + m)


    def mv(arm, xyz, g=0, pitch=None, yaw=None, roll=None, path='auto', tag=''):
        m = robo.move_to([float(v) for v in xyz], arm=arm, gripper=g, pitch=pitch, yaw=yaw, roll=roll, path=path)
        USED[0] += m.steps_used
        if m.reached and not m.blocked and m.ik_error is None and m.path is not None:
            if m.truncated:
                raise Done('truncated during ' + tag)
            return m
        P('  mv %-12s %s %s r=%d d=%.3f %s blk=%d st=%d pyr=%.0f/%.0f/%.0f%s%s' % (
            tag, arm[0], fmt(xyz), m.reached, m.dist_to_target_m, m.path, m.blocked, m.steps_used, m.pitch, m.yaw,
            m.roll, (' IK:' + m.ik_error[:100]) if m.ik_error else '', (' N:' + m.note[:50]) if m.note else ''))
        if m.truncated:
            raise Done('truncated during ' + tag)
        return m


    def grip(arm, cmd, opening=None, tag=''):
        g = robo.set_gripper(arm, cmd, opening=opening) if opening is not None else robo.set_gripper(arm, cmd)
        USED[0] += g.steps_used
        if g.step is not None:
            USED[0] = max(USED[0], int(g.step))
        if cmd == robo.CLOSE:
            P('  grip %-10s %s %s op=%.3f hold=%s w=%s step=%s' % (tag, arm[0], g.commanded, g.opening, g.holding,
                                                                 g.width_m, g.step))
        if g.truncated:
            raise Done('truncated during ' + tag)
        return g


    def bud_point(arm, s, tag):
        try:
            if s is None or s.center_xyz is None or not s.length_m or not s.width_m or s.long_axis_deg is None:
                return None
            L, W = float(s.length_m), float(s.width_m)
            if not (0.025 < L < 0.065) or W > 0.028 or L < 1.45 * W:
                return None
            camn = 'cam_%s_wrist' % arm
            K, E = cam(camn)
            img = robo.image(camn)
            lab = cv2.cvtColor(cv2.GaussianBlur(img, (3, 3), 0), cv2.COLOR_RGB2LAB).astype(np.float32)
            c = np.array(s.center_xyz[:2], float)
            u = unit(float(s.long_axis_deg))
            v = np.array([-u[1], u[0]])
            zs = TABLE + min(0.012, 0.5 * float(s.height_m or 0.02))
            st = 0.002
            ts = np.arange(-L / 2 - 0.03, L / 2 + 0.03 + 1e-9, st)
            ss = np.arange(-W / 2 - 0.03, W / 2 + 0.03 + 1e-9, st)
            T, S = np.meshgrid(ts, ss, indexing='ij')
            Pw = np.stack([c[0] + T * u[0] + S * v[0], c[1] + T * u[1] + S * v[1], np.full(T.shape, zs)], -1).reshape(-1, 3)
            Q = (Pw - E[:3, 3]) @ E[:3, :3]
            dz = -Q[:, 2]
            ok = dz > 0.02
            dzs = np.maximum(dz, 1e-6)
            rr = K[1, 2] - K[1, 1] * Q[:, 1] / dzs
            cc = K[0, 2] + K[0, 0] * Q[:, 0] / dzs
            Hh, Ww = img.shape[0], img.shape[1]
            ok &= (rr >= 0) & (rr <= Hh - 1) & (cc >= 0) & (cc <= Ww - 1)
            ri = np.clip(np.round(rr), 0, Hh - 1).astype(int)
            ci = np.clip(np.round(cc), 0, Ww - 1).astype(int)
            col = lab[ri, ci]
            Tf, Sf = T.reshape(-1), S.reshape(-1)
            inbox = (np.abs(Tf) <= L / 2 + 0.003) & (np.abs(Sf) <= W / 2 + 0.003)
            ring = ok & ((np.abs(Tf) > L / 2 + 0.012) | (np.abs(Sf) > W / 2 + 0.012))
            inner = ok & inbox
            if ring.sum() < 40 or inner.sum() < 0.9 * inbox.sum():
                P('  %s profile: not in view' % tag)
                return None
            ref = np.median(col[ring], 0)
            d = col - ref
            dist = np.sqrt((0.5 * d[:, 0]) ** 2 + d[:, 1] ** 2 + d[:, 2] ** 2)
            thr = max(9.0, float(np.percentile(dist[ring], 90)) + 3.0)
            obj = (inner & (dist > thr)).reshape(len(ts), len(ss))
            width = obj.sum(1) * st
            w3 = np.convolve(width, np.ones(3) / 3.0, 'same')
            tin = np.abs(ts) <= L / 2 + 0.003
            ia = np.where((ts < -0.003) & tin)[0]
            ib = np.where((ts > 0.003) & tin)[0]
            if len(ia) < 3 or len(ib) < 3:
                return None
            wa, wb = float(w3[ia].mean()), float(w3[ib].mean())
            P('  %s profile L %.3f W %.3f halves %.3f / %.3f thr %.0f px %d' % (tag, L, W, wa, wb, thr, int(obj.sum())))
            if max(wa, wb) < 1.35 * max(min(wa, wb), 1e-4) or max(wa, wb) < 0.008:
                return None
            idx = ib if wb > wa else ia
            top = idx[w3[idx] >= 0.85 * float(w3[idx].max())]
            t = float(np.clip(float(np.mean(ts[top])), -(L / 2 - 0.008), L / 2 - 0.008))
            q = c + t * u
            P('  %s bud at %+.3f along: %s' % (tag, t, fmt(q)))
            return q
        except Exception as e:
            P('  bud_point error', repr(e)[:80])
            return None


    def split_blob(sel, X, Y):
        xs, ys = X[sel], Y[sel]
        cx, cy = float(np.median(xs)), float(np.median(ys))
        for gx, gy, gr in GBLOBS:
            if math.hypot(cx - gx, cy - gy) < 0.08:
                keep = sel.copy()
                for gx2, gy2, gr2 in GBLOBS:
                    keep &= ((X - gx2) ** 2 + (Y - gy2) ** 2) > (gr2 + 0.012) ** 2
                n2, lab2 = cv2.connectedComponents(keep.astype(np.uint8), 8)
                return [lab2 == j for j in range(1, n2) if int((lab2 == j).sum()) >= 40]
        pts = np.stack([xs, ys], 1).astype(np.float32)
        if len(pts) < 50:
            return [sel]
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-4)
        _, lab, cen = cv2.kmeans(pts, 2, None, crit, 3, cv2.KMEANS_PP_CENTERS)
        if np.linalg.norm(cen[0] - cen[1]) < 0.025:
            return [sel]
        rr, cc = np.nonzero(sel)
        out = []
        for j in range(2):
            m = np.zeros(sel.shape, bool)
            m[rr[lab[:, 0] == j], cc[lab[:, 0] == j]] = True
            out.append(m)
        return out


    def detect_objects(img, XY, excl, extra_mask=None, tag='', box=(-0.02, 0.44, -0.22, 0.12)):
        X, Y = XY
        roi = (X > box[0]) & (X < box[1]) & (Y > box[2]) & (Y < box[3])
        for (cx, cy, L, W, a_deg, m) in excl:
            u = unit(a_deg)
            dx, dy = X - cx, Y - cy
            al = dx * u[0] + dy * u[1]
            la = -dx * u[1] + dy * u[0]
            roi &= ~((np.abs(al) < L / 2 + m) & (np.abs(la) < W / 2 + m))
        if extra_mask is not None:
            roi &= ~extra_mask
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
        bg = cv2.cvtColor(cv2.medianBlur(img, 45), cv2.COLOR_RGB2LAB).astype(np.float32)
        dL = (lab[..., 0] - bg[..., 0]) * 0.5
        da = lab[..., 1] - bg[..., 1]
        db = lab[..., 2] - bg[..., 2]
        diff = np.sqrt(dL * dL + da * da + db * db)
        mask = (roi & (diff > 20)).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
        objs = []
        for i in range(1, n):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < 25:
                continue
            sel = labels == i
            xs, ys = X[sel], Y[sel]
            ext = max(float(np.percentile(xs, 95) - np.percentile(xs, 5)), float(np.percentile(ys, 95) - np.percentile(ys, 5)))
            if ext > 0.16:
                continue
            parts = [sel] if ext <= 0.08 else split_blob(sel, X, Y)
            for sp in parts:
                pa = int(sp.sum())
                if pa < 25:
                    continue
                xs, ys = X[sp], Y[sp]
                ext2 = max(float(np.percentile(xs, 95) - np.percentile(xs, 5)), float(np.percentile(ys, 95) - np.percentile(ys, 5)))
                if ext2 > 0.14:
                    continue
                rr_, cc_ = np.nonzero(sp)
                r, c = float(rr_.mean()), float(cc_.mean())
                p = pix2plane(KH, EH, r, c, TABLE + 0.012)
                objs.append({'xy': np.array([p[0], p[1]]), 'area': pa, 'ext': ext2, 'px': (int(r), int(c)),
                             'diff': float(np.median(diff[sp]))})
        # merge fragments closer than 2.5 cm
        merged = []
        for o in sorted(objs, key=lambda o: -o['area']):
            for m in merged:
                if np.linalg.norm(m['xy'] - o['xy']) < 0.025:
                    m['area'] += o['area']
                    break
            else:
                merged.append(o)
        P('  detect %s: %d objects: %s' % (tag, len(merged), ' '.join('%s/a%d/e%.2f/d%.0f' % (fmt(o['xy']), o['area'], o['ext'], o['diff']) for o in merged)))
        return merged


    def detect_arrivals(before, image, brush_rect, excluded=(), tag=''):
        def lab(image, smooth):
            filtered = cv2.GaussianBlur(image, (5, 5), 0) if smooth else cv2.medianBlur(image, 45)
            return cv2.cvtColor(filtered, cv2.COLOR_RGB2LAB).astype(np.float32)

        def distance(a, b):
            d = a - b
            return np.sqrt((0.5 * d[..., 0]) ** 2 + d[..., 1] ** 2 + d[..., 2] ** 2)

        first, current = lab(before, True), lab(image, True)
        change = distance(current, first)
        initial_contrast = distance(first, lab(before, False))
        current_contrast = distance(current, lab(image, False))
        X, Y = plane_maps(KH, EH, TABLE + 0.012)
        roi = (X > -0.42) & (X < 0.43) & (Y > -0.41) & (Y < 0.30)
        mask = (roi & (change > 16)).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
        pan_center = pan_pt(pc, alpha, 0.0, -0.053)[:2]
        brush_axis = unit(brush_rect[4])
        out = []
        for i in range(1, n):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < 20:
                continue
            sel = labels == i
            if float(np.median(current_contrast[sel])) < float(np.median(initial_contrast[sel])) + 3.0:
                continue
            xs, ys = X[sel], Y[sel]
            extent = max(float(np.percentile(xs, 95) - np.percentile(xs, 5)),
                         float(np.percentile(ys, 95) - np.percentile(ys, 5)))
            if extent > 0.085:
                continue
            c, r = cents[i]
            q = pix2plane(KH, EH, r, c, TABLE + 0.012)[:2]
            if np.linalg.norm(q - pan_center) < 0.072:
                continue
            if any(math.hypot(q[0] - gx, q[1] - gy) < 0.04 for gx, gy, _ in GBLOBS):
                continue
            if any(np.linalg.norm(q - point) < 0.02 for point in excluded):
                continue
            offset = q - np.array(brush_rect[:2])
            across = brush_axis[0] * offset[1] - brush_axis[1] * offset[0]
            if abs(np.dot(offset, brush_axis)) < 0.14 and abs(across) < 0.045:
                continue
            out.append({'xy': q, 'area': area, 'ext': extent, 'px': (int(r), int(c)),
                        'diff': float(np.median(change[sel])), 'arr': 1})
        P('  arrivals %s: %s' % (tag, ' '.join('%s/a%d/e%.2f' % (fmt(o['xy']), o['area'], o['ext']) for o in out)))
        return out


    def top_grasp(arm, xy, zg, gline, tag=''):
        cands = [(90.0, wrap(gline))]
        for pitch in (78.0, 66.0, 56.0, 46.0):
            yws = sorted([wrap(gline), wrap(gline + 180.0)], key=lambda yw: -math.cos(math.radians(yw)))
            cands.append((pitch, yws[0]))
        grip(arm, robo.OPEN, tag=tag + ' open')
        for pitch, yw in cands:
            m = mvq(arm, (xy[0], xy[1], zg + 0.07), pitch=pitch, yaw=yw)
            if m.path is None:
                m = mv(arm, (xy[0], xy[1], zg + 0.035), pitch=pitch, yaw=yw, tag=tag + ' above')
            if m.path is None:
                continue
            m2 = mv(arm, (xy[0], xy[1], zg), pitch=pitch, yaw=yw, path='line', tag=tag + ' down')
            if m2.path is None or m2.dist_to_target_m > 0.015:
                mv(arm, (xy[0], xy[1], zg + 0.07), path='line', tag=tag + ' back up')
                continue
            g = grip(arm, robo.CLOSE, tag=tag + ' close')
            return g, pitch
        return None, None


    PAN_HALF = [(0.085, -0.14, 0.006), (0.092, -0.10, 0.025), (0.092, -0.05, 0.037), (0.088, -0.03, 0.041),
                (0.075, -0.01, 0.044), (0.062, 0.005, 0.045), (0.05, 0.02, 0.047), (0.03, 0.03, 0.048)]


    PAN_TOP = PAN_HALF + [(-x, y, z) for (x, y, z) in reversed(PAN_HALF)]


    PAN_PTS = np.array(PAN_TOP + [(x, y, 0.0) for (x, y, z) in PAN_TOP], float)


    HANDLE_TOP = [(0.02, 0.03, 0.048), (0.02, 0.14, 0.048), (-0.02, 0.14, 0.048), (-0.02, 0.03, 0.048)]


    HANDLE_PTS = np.array(HANDLE_TOP + [(x, y, 0.036) for (x, y, z) in HANDLE_TOP], float)


    def pan_axes(alpha):
        a = math.radians(alpha)
        m = np.array([math.cos(a), math.sin(a)])      # mouth direction = local -y
        ex = np.array([-math.sin(a), math.cos(a)])
        return ex, -m


    def pan_pt(c, alpha, lx, ly, lz=0.0):
        ex, ey = pan_axes(alpha)
        p = np.asarray(c, float)[:2] + lx * ex + ly * ey
        return np.array([p[0], p[1], TABLE + lz])


    def pan_local(c, alpha, xy):
        ex, ey = pan_axes(alpha)
        d = np.asarray(xy, float)[:2] - np.asarray(c, float)[:2]
        return float(np.dot(d, ex)), float(np.dot(d, ey))


    def proj_many(Pw):
        q = (Pw - EH[:3, 3]) @ EH[:3, :3]
        rows = KH[1, 2] - KH[1, 1] * q[:, 1] / (-q[:, 2])
        cols = KH[0, 2] + KH[0, 0] * q[:, 0] / (-q[:, 2])
        return rows, cols


    def model_world(pts, c, alpha):
        ex, ey = pan_axes(alpha)
        W = np.empty_like(pts)
        W[:, 0] = c[0] + pts[:, 0] * ex[0] + pts[:, 1] * ey[0]
        W[:, 1] = c[1] + pts[:, 0] * ex[1] + pts[:, 1] * ey[1]
        W[:, 2] = TABLE + pts[:, 2]
        return W


    def silhouette(c, alpha, r0, c0, H, W):
        can = np.zeros((H, W), np.uint8)
        for pts in (PAN_PTS, HANDLE_PTS):
            rr, cc = proj_many(model_world(pts, c, alpha))
            hull = cv2.convexHull(np.stack([cc - c0, rr - r0], 1).astype(np.float32))
            cv2.fillConvexPoly(can, np.round(hull).astype(np.int32), 1)
        return can.astype(bool)


    def yellow_mask(img):
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        return (hsv[..., 0] >= 18) & (hsv[..., 0] <= 40) & (hsv[..., 1] >= 35) & (hsv[..., 2] >= 120)


    def colour_mask(img, ref, thr=24.0):
        """pixels whose colour is close to the reference Lab colour (lightness counted half)"""
        lab = cv2.cvtColor(cv2.GaussianBlur(img, (3, 3), 0), cv2.COLOR_RGB2LAB).astype(np.float32)
        d = np.sqrt(((lab[..., 0] - ref[0]) * 0.5) ** 2 + (lab[..., 1] - ref[1]) ** 2 + (lab[..., 2] - ref[2]) ** 2)
        return d < thr


    def fit_dustpan(img, c_guess, a_guess, ignore=None, a_span=55.0, p_span=0.04, tag='', ref=None, thr=24.0, p_step=0.01):
        Y = yellow_mask(img) if ref is None else colour_mask(img, ref, thr)
        half = 0.20 + p_span
        cs = np.array([proj(KH, EH, (c_guess[0] + dx, c_guess[1] + dy, z))
                       for dx in (-half, half) for dy in (-half, half) for z in (TABLE, TABLE + 0.05)])
        r0, r1 = int(max(0, cs[:, 0].min())), int(min(480, cs[:, 0].max()))
        c0, c1 = int(max(0, cs[:, 1].min())), int(min(640, cs[:, 1].max()))
        H, W = r1 - r0, c1 - c0
        if H < 20 or W < 20:
            return None
        valid = np.ones((H, W), bool) if ignore is None else ~ignore[r0:r1, c0:c1]
        M = Y[r0:r1, c0:c1] & valid
        if M.sum() < 300:
            P('  fit %s: only %d yellow px' % (tag, int(M.sum())))
            return None

        def score(c, a):
            S = silhouette(c, a, r0, c0, H, W) & valid
            inter = float((S & M).sum())
            return inter / max(1.0, float((S | M).sum()))

        best = (-1.0, None, None)
        a_lo, a_hi = max(-60.0, a_guess - a_span), min(60.0, a_guess + a_span)
        if a_lo > a_hi:
            a_lo, a_hi = -60.0, 60.0
        for a in np.arange(a_lo, a_hi + 0.1, 5.0):
            for dx in np.arange(-p_span, p_span + 1e-6, p_step):
                for dy in np.arange(-p_span, p_span + 1e-6, p_step):
                    c = (c_guess[0] + dx, c_guess[1] + dy)
                    s = score(c, a)
                    if s > best[0]:
                        best = (s, c, a)
        s0, c, a = best
        for step_p, step_a in ((max(0.005, p_step / 2), 2.5), (0.005, 2.0), (0.0025, 1.0)):
            improved = True
            while improved:
                improved = False
                for (dx, dy, da) in ((step_p, 0, 0), (-step_p, 0, 0), (0, step_p, 0), (0, -step_p, 0), (0, 0, step_a), (0, 0, -step_a)):
                    c2 = (c[0] + dx, c[1] + dy)
                    s = score(c2, a + da)
                    if s > s0 + 1e-4:
                        s0, c, a = s, c2, a + da
                        improved = True
        P('  fit %s: centre %s mouth %.1f deg IoU %.3f (yellow px %d)' % (tag, fmt(c), a, s0, int(M.sum())))
        return np.array(c), float(a), s0


    def mvq(arm, xyz, g=0, pitch=None, yaw=None, roll=None, path='auto'):
        m = robo.move_to([float(v) for v in xyz], arm=arm, gripper=g, pitch=pitch, yaw=yaw, roll=roll, path=path)
        USED[0] += m.steps_used
        if m.truncated:
            raise Done('truncated')
        return m


    DROP_L = (0.0, -0.03)


    RIM = 0.815


    GBLOBS = ((0.330, -0.168, 0.03), (-0.330, -0.168, 0.03), (0.318, -0.208, 0.045), (-0.318, -0.208, 0.045))


    def not_gripper(objs):
        return [o for o in objs if all(np.hypot(o['xy'][0] - gx, o['xy'][1] - gy) > r for gx, gy, r in GBLOBS)]


    def opening_for(w):
        return float(np.clip((w + 0.03 - 0.002) / 0.109, 0.35, 1.0))


    def in_pan_fp(q, m):
        lx, ly = pan_local(pc, alpha, q)
        return (abs(lx) < 0.092 + m and -0.14 - m < ly < 0.03 + m) or (abs(lx) < 0.02 + m and 0.0 < ly < 0.14 + m)


    def wrist_refine(arm, xy, prompts):
        camn = 'cam_%s_wrist' % arm
        best = None
        for p in prompts:
            try:
                s = robo.locate(p, camera=camn)
            except Exception as e:
                continue
            if not s.found or s.center_xyz is None:
                continue
            d = float(np.linalg.norm(np.array(s.center_xyz[:2]) - xy))
            if d < 0.04 and (best is None or d < best[0]):
                best = (d, s)
            if best is not None and best[0] < 0.015:
                break
        return None if best is None else best[1]


    def pan_safe_yaw(q, gl, tag):
        def hits(yw):
            u = unit(yw)
            v = np.array([-u[1], u[0]])
            for sg in (1.0, -1.0):
                for a_ in (0.046, 0.056):
                    for b_ in (-0.009, 0.0, 0.009):
                        if in_pan_fp(q + sg * a_ * u + b_ * v, 0.004):
                            return True
            return False
        if not hits(gl):
            return gl
        ex, ey = pan_axes(alpha)
        cands = sorted([ang(ex), ang(ey)], key=lambda yw: abs((yw - gl + 90.0) % 180.0 - 90.0))
        for yw in cands + [gl + 45.0, gl - 45.0]:
            if not hits(yw):
                P('  %s yaw %.0f -> %.0f (fingers off the dustpan)' % (tag, gl, wrap(yw)))
                return wrap(yw)
        return gl


    def pick(arm, xy, prompts, tag, open_w=None):
        """top grasp of a small object near xy; returns (gripper result, grasp z, width) or None"""
        xy = np.array(xy, float)
        h = 0.02
        gl = 0.0 if arm == 'right' else 0.0
        if open_w is not None:
            grip(arm, robo.OPEN, opening=opening_for(open_w), tag=tag + ' open')
        else:
            grip(arm, robo.OPEN, tag=tag + ' open')
        hov = None
        for (pz, pitch) in ((0.86, 90.0), (0.84, 90.0), (0.86, 70.0), (0.86, 55.0), (0.86, 45.0)):
            m = mvq(arm, (xy[0], xy[1] - (0.0 if pitch == 90 else 0.02), pz), pitch=pitch, yaw=0.0, roll=0.0)
            if m.path is not None and m.dist_to_target_m < 0.03:
                hov = pitch
                break
        if hov is None:
            P('  %s: no hover pose over %s' % (tag, fmt(xy)))
            return None
        s = wrist_refine(arm, xy, prompts)
        if s is not None:
            xy = np.array(s.center_xyz[:2])
            if s.height_m is not None and s.views >= 2:
                h = float(np.clip(s.height_m, 0.012, 0.08))
            gl = s.grasp_yaw if s.grasp_yaw is not None else 0.0
            P('  %s refined %s h %.3f gy %.0f v%d L %s W %s' % (tag, fmt(xy), h, gl, s.views, s.length_m, s.width_m))
            if RANDOM:
                bp = bud_point(arm, s, tag)
                if bp is not None:
                    xy = bp
        if RANDOM:
            gl = pan_safe_yaw(xy, gl, tag)
        zg = TABLE + max(0.016, min(h * 0.5, h - 0.009))
        if RANDOM and h <= 0.036:
            zg = TABLE + 0.015
        for k, dxy in enumerate(((0.0, 0.0), (0.0, 0.0), (0.0, 0.01))):
            if k > 0:
                if USED[0] > BUDGET - 120:
                    break
            tgt = xy + np.array(dxy)
            g, gp = top_grasp(arm, tgt, zg, gl, '%s%d' % (tag, k))
            if g is not None and g.holding and g.width_m is not None and g.width_m > 0.004:
                sa = robo.state().arm(arm)
                z0 = sa.tcp_pos[2]
                if RANDOM:
                    for dzl in (0.006, 0.012):
                        mvq(arm, (sa.tcp_pos[0], sa.tcp_pos[1], z0 + dzl), g=robo.CLOSE, path='line')
                m = mv(arm, (sa.tcp_pos[0], sa.tcp_pos[1], z0 + 0.06), g=robo.CLOSE, path='line', tag=tag + ' lift')
                g2 = grip(arm, robo.CLOSE, tag=tag + ' check')
                if g2.holding:
                    return g2, zg, float(g.width_m)
                P('  %s: lost in the lift' % tag)
            empty = g is not None and not g.holding
            grip(arm, robo.OPEN, tag=tag + ' reopen')
            sa = robo.state().arm(arm)
            mvq(arm, (sa.tcp_pos[0], sa.tcp_pos[1], sa.tcp_pos[2] + 0.05), path='line')
            if k == 0:
                # look again from above
                s = wrist_refine(arm, xy, prompts)
                if s is not None:
                    xy = np.array(s.center_xyz[:2])
                    gl = s.grasp_yaw if s.grasp_yaw is not None else gl
                    if RANDOM:
                        bp = bud_point(arm, s, tag + 'b')
                        if bp is not None:
                            xy = bp
                elif RANDOM and empty:
                    P('  %s: closed on nothing and not seen again: given up' % tag)
                    return None
        return None


    def carry_poses(arm):
        if arm == 'right':
            return ((90.0, None), (75.0, 0.0), (60.0, 0.0), (60.0, 45.0), (45.0, 45.0), (30.0, 45.0), (30.0, 90.0), (0.0, 90.0))
        return ((90.0, None), (75.0, 0.0), (60.0, 0.0), (60.0, -45.0), (45.0, 0.0), (45.0, -45.0), (30.0, 0.0), (0.0, 0.0))


    def arm_mask(arms):
        """Pixels of the head image covered by the given arms' grippers (they look like objects)."""
        m = np.zeros((480, 640), np.uint8)
        st = robo.state()
        for a in arms:
            s = st.arm(a)
            tcp, eef = np.array(s.tcp_pos), np.array(s.eef_pos)
            for f in np.linspace(-0.15, 1.3, 12):
                p = tcp + f * (eef - tcp)
                r, c = proj(KH, EH, p)
                depth = float(-(EH[:3, :3].T @ (p - EH[:3, 3]))[2])
                rad = int(0.05 * KH[0, 0] / max(depth, 0.2))
                if -100 < r < 580 and -100 < c < 740:
                    cv2.circle(m, (int(c), int(r)), rad, 1, -1)
        return m.astype(bool)


    def drop_into_pan(arm, zg, w, tag, try_only=False, brush_rect=None, ref=None):
        nonlocal pc, alpha
        def observe():
            mask = arm_mask(('left', 'right'))
            if brush_rect is not None:
                mask |= rect_mask(plane_maps(KH, EH, TABLE + 0.012), *brush_rect)
            pose = fit_dustpan(robo.image('cam_head'), pc, alpha, ignore=mask, a_span=30.0, p_span=0.10, p_step=0.02,
                               tag=tag, ref=ref, thr=20.0)
            if pose is not None and pose[2] >= (0.6 if ref is None else 0.4):
                return pose[:2]
            measured = robo.locate('yellow dustpan', camera='cam_head')
            if (not measured.found or measured.center_xyz is None or measured.long_axis_deg is None
                    or not (0.22 <= (measured.length_m or 0) <= 0.34 and 0.13 <= (measured.width_m or 0) <= 0.23)
                    or (measured.score or 0) < 0.65 or not -60.0 <= measured.long_axis_deg <= 60.0):
                return None
            center = np.array(measured.center_xyz[:2])
            if measured.width_m <= 0.22:
                return center, float(measured.long_axis_deg)
            if (pose is not None and pose[2] >= 0.20 and measured.views >= 2 and measured.score >= 0.85
                    and np.linalg.norm(center - pose[0]) <= 0.05 and np.linalg.norm(pose[0] - pc) <= 0.04
                    and abs(wrap(pose[1] - alpha)) <= 30.0):
                return pose[:2]

        dz = zg - TABLE                         # object bottom = tcp - dz
        z_carry = max(0.87, RIM + 0.01 + dz)
        pose = observe()
        if pose is None:
            sx, sy, sz = robo.state().arm(arm).tcp_pos
            side = -1 if arm == 'left' else 1
            if side * (sx - pc[0]) >= 0.16:
                return False
            x = pc[0] + side * 0.20
            y = min(sy, pc[1] - 0.18)
            m = mvq(arm, (x, y, max(sz, z_carry)), g=robo.CLOSE, path='line')
            if not m.reached or m.blocked or robo.state().arm(arm).gripper < 0.02:
                return False
            pose = observe()
            if pose is None:
                return False
        pc, alpha = pose
        D = pan_pt(pc, alpha, DROP_L[0], DROP_L[1])[:2]
        sa = robo.state().arm(arm)
        if sa.tcp_pos[2] < z_carry - 0.005:
            m = mvq(arm, (sa.tcp_pos[0], sa.tcp_pos[1], z_carry), g=robo.CLOSE, path='line')
        yaw_x = wrap(alpha + 90.0)               # fingers closing across the pan axis
        if abs(wrap(yaw_x - sa.yaw)) > 90.0:
            yaw_x = wrap(yaw_x + 180.0)
        got = None
        for (pitch, yw) in carry_poses(arm):
            yaw = yaw_x if pitch == 90.0 else yw
            for zc in (z_carry, z_carry - 0.015, z_carry + 0.02):
                m = mvq(arm, (D[0], D[1], zc), g=robo.CLOSE, pitch=pitch, yaw=yaw, roll=0.0)
                if m.path is not None and m.dist_to_target_m < 0.02:
                    got = (pitch, yaw, zc)
                    break
            if got:
                break
        if got is None:
            return False
        pitch = got[0]
        if pitch == 90.0:
            zr = TABLE + 0.016 + dz
            m = mvq(arm, (D[0], D[1], zr), g=robo.CLOSE, path='line')
        else:
            zr = RIM + 0.008 + dz
            if got[2] > zr + 0.005:
                m = mvq(arm, (D[0], D[1], zr), g=robo.CLOSE, path='line')
        sa = robo.state().arm(arm)
        grip(arm, robo.OPEN, opening=opening_for(w), tag=tag + ' release')
        mvq(arm, (sa.tcp_pos[0], sa.tcp_pos[1], max(sa.tcp_pos[2] + 0.05, z_carry)), path='line')
        grip(arm, robo.OPEN, tag=tag + ' open')
        P('  %s dropped at %s pitch %.0f z %.3f' % (tag, fmt(D), pitch, sa.tcp_pos[2]))
        return True


    KH, EH = cam('cam_head')
    _value_getters = {
        'table_z': (lambda: TABLE),
        'tray_center': (lambda: pc),
        'tray_angle': (lambda: alpha),
        'tray_half_extents': (lambda: PAN_HALF),
        'tray_top_z': (lambda: PAN_TOP),
        'handle_top_z': (lambda: HANDLE_TOP),
        'drop_local_xy': (lambda: DROP_L),
        'rim_height': (lambda: RIM),
        'tray_contour': (lambda: PAN_PTS),
        'handle_contour': (lambda: HANDLE_PTS),
        'head_intrinsic': (lambda: KH),
        'head_extrinsic': (lambda: EH),
        'step_count': (lambda: USED),
    }
    def workspace_info():
        """Return current nominal workspace geometry and live episode-local skill state."""
        return {k: g() for k, g in _value_getters.items()}
    def _wrap_fit_tray(img, c_guess, a_guess, ignore=None, a_span=55.0, p_span=0.04, tag='', ref=None, thr=24.0, p_step=0.01):
        nonlocal pc, alpha
        res = fit_dustpan(img, c_guess, a_guess, ignore=ignore, a_span=a_span, p_span=p_span, tag=tag, ref=ref, thr=thr, p_step=p_step)
        if res is not None and res[2] > 0.35:
            pc, alpha = res[0], res[1]
        return res
    _fn_fit_tray = _wrap_fit_tray
    _fn_fit_tray.__name__ = 'fit_tray'
    _fn_fit_tray.__doc__ = 'Fit the open-mouth tray center and orientation (mouth angle in [-60, 60] deg) from head image img ($ref); updates active tray_center/tray_angle on a confident fit.'
    _fn_detect_table_items = detect_objects
    _fn_detect_table_items.__name__ = 'detect_table_items'
    _fn_detect_table_items.__doc__ = 'Detect small tabletop items outside excluded masks and regions.'
    _fn_detect_new_arrivals = detect_arrivals
    _fn_detect_new_arrivals.__name__ = 'detect_new_arrivals'
    _fn_detect_new_arrivals.__doc__ = 'Find small items newly visible on the tabletop by frame differencing.'
    _fn_filter_non_gripper = not_gripper
    _fn_filter_non_gripper.__name__ = 'filter_non_gripper'
    _fn_filter_non_gripper.__doc__ = 'Filter out false detections overlapping the robot grippers.'
    _fn_top_grasp_item = top_grasp
    _fn_top_grasp_item.__name__ = 'top_grasp_item'
    _fn_top_grasp_item.__doc__ = 'Execute a top grasp at xy with specified grasp height and finger alignment.'
    _fn_pick_small_item = pick
    _fn_pick_small_item.__name__ = 'pick_small_item'
    _fn_pick_small_item.__doc__ = 'Refine and top-grasp a small tabletop item near xy.'
    _fn_drop_into_tray = drop_into_pan
    _fn_drop_into_tray.__name__ = 'drop_into_tray'
    _fn_drop_into_tray.__doc__ = 'Re-localize the tray, carry the held item over its interior, and release.'
    return {'queries': {'workspace_info': workspace_info, 'fit_tray': _fn_fit_tray, 'detect_table_items': _fn_detect_table_items, 'detect_new_arrivals': _fn_detect_new_arrivals, 'filter_non_gripper': _fn_filter_non_gripper}, 'actions': {'top_grasp_item': _fn_top_grasp_item, 'pick_small_item': _fn_pick_small_item, 'drop_into_tray': _fn_drop_into_tray}, 'values': _value_getters}


def _build_sequence_sorting(robo, emit, inputs):
    print = emit
    TABLE_Z = 0.765


    B0X = (-0.501, -0.299)


    B0Y = (-0.301, 0.001)


    B1X = (0.249, 0.451)                 # the demonstrator's basket at (0.35, 0.25)


    B1Y = (0.099, 0.401)


    BASKET_TOP = 0.8435


    SLOTS = [(-0.40, -0.215), (-0.40, -0.085), (-0.40, -0.15), (-0.44, -0.20), (-0.44, -0.10)]


    HAND_SPOTS = [(x, y) for y in (-0.20, -0.235, -0.165, -0.26) for x in (0.0, -0.03, 0.03, -0.06, 0.06)]


    PARK = {'left': (-0.30, -0.207, 1.20), 'right': (0.30, -0.207, 1.20)}   # raised, level: off the head image


    HOVER_Z = 0.86


    CARRY_Z = 0.92


    BASES = {'left': (-0.30, -0.45), 'right': (0.30, -0.45)}


    R_Z = [0.785, 0.80, 0.83, 0.86, 0.89, 0.91, 0.93, 0.96]


    R_MAX = [0.514, 0.508, 0.497, 0.478, 0.456, 0.439, 0.416, 0.368]


    CATS = {
        'car': ['toy car', 'toy vehicle', 'small toy tank'],
        'camera': ['black action camera', 'small black camera', 'gopro camera'],
        'phone': ['mobile phone', 'cell phone', 'blue nokia phone'],
        'watch': ['wristwatch', 'watch strap', 'watch'],
        'doll': ['plush toy doll', 'stuffed animal toy', 'toy rabbit'],
    }


    REST = (slice(0, 85), slice(250, 400))   # where the scripted arm rests (image above the far edge)


    def P(*a):
        print(*a)


    def r3(v):
        return [round(float(x), 3) for x in v]


    def cam_of(name):
        m = robo.camera_meta(name)
        return np.array(m['intrinsic_matrix'], float), np.array(m['extrinsic_matrix'], float)


    def project(K, E, pts):
        """world points (N,3) -> (col, row)"""
        pts = np.atleast_2d(np.asarray(pts, float))
        loc = (pts - E[:3, 3]) @ E[:3, :3]
        d = -loc[:, 2]
        return np.stack([K[0, 0] * loc[:, 0] / d + K[0, 2], -K[1, 1] * loc[:, 1] / d + K[1, 2]], 1)


    def on_plane(K, E, rows, cols, z):
        rows = np.asarray(rows, float) + 0.5
        cols = np.asarray(cols, float) + 0.5
        d = np.stack([(cols - K[0, 2]) / K[0, 0], -(rows - K[1, 2]) / K[1, 1], -np.ones(len(rows))], 1) @ E[:3, :3].T
        s = (z - E[2, 3]) / d[:, 2]
        return E[:2, 3][None, :] + d[:, :2] * s[:, None]


    def box_mask(K, E, x0, x1, y0, y1, zs, shape=(480, 640)):
        m = np.zeros(shape, np.uint8)
        pts = []
        for z in zs:
            pts += [[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]]
        q = project(K, E, np.array(pts))
        hull = cv2.convexHull(np.round(q).astype(np.int32))
        cv2.fillConvexPoly(m, hull, 1)
        return m.astype(bool)


    def nonwood(img):
        """pixels that are not the table's wood: deviation from the local (41 px median) wood colour"""
        lab = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2LAB)
        med = np.stack([cv2.medianBlur(np.ascontiguousarray(lab[..., i]), 41) for i in range(3)], 2).astype(np.int16)
        lab = lab.astype(np.int16)
        da = np.abs(lab[..., 1] - med[..., 1])
        db = np.abs(lab[..., 2] - med[..., 2])
        dl = lab[..., 0] - med[..., 0]
        woodish = (np.abs(lab[..., 1] - 145) < 11) & (np.abs(lab[..., 2] - 146) < 14) & (lab[..., 0] > 60) & (lab[..., 0] < 185)
        nw = (da > 9) | (db > 11) | (dl < -50) | (dl > 55)
        return nw & ~woodish | (lab[..., 0] < 55), lab


    def lab_hist(lab, m):
        px = lab[m].astype(float)
        if len(px) < 5:
            return np.ones(4 * 6 * 6) / (4 * 6 * 6)
        h, _ = np.histogramdd(px, bins=(4, 6, 6), range=((0, 256), (80, 180), (80, 180)))
        h = h.ravel() + 1e-3
        return h / h.sum()


    def bhat(p, q):
        return float(-math.log(float(np.sum(np.sqrt(p * q))) + 1e-9))


    def mv(xyz, arm, **kw):
        m = robo.move_to([float(v) for v in xyz], arm=arm, **kw)
        if m.steps_used == 0 and m.ik_error and kw.get('path') == 'line':
            kw2 = dict(kw)
            kw2['path'] = 'auto'
            m = robo.move_to([float(v) for v in xyz], arm=arm, **kw2)
        if not m.reached:
            P('  move %s %s -> %s d=%.3f ori=%.1f blk=%s ik=%s' % (
                arm, r3(xyz), r3(m.final_xyz), m.dist_to_target_m, m.orientation_error_deg, m.blocked,
                (m.ik_error or '')[:60]))
        return m


    def mv_far(xyz, arm, **kw):
        """planar moves are limited to 0.30 m: cut long ones"""
        cur = np.array(robo.state().arm(arm).tcp_pos)
        tgt = np.array(xyz, float)
        dist = float(np.linalg.norm(tgt[:2] - cur[:2]))
        n = int(math.ceil(dist / 0.25)) if dist > 0.25 else 1
        m = None
        for i in range(1, n + 1):
            p = cur + (tgt - cur) * (i / n)
            m = mv(p, arm, **kw)
        return m


    def rise(arm, z=0.97):
        try:
            st = robo.state().arm(arm)
            p = st.tcp_pos
            hx = -0.30 if arm == 'left' else 0.30
            at_home = math.hypot(p[0] - hx, p[1] + 0.207) < 0.03 and abs(p[2] - 0.9215) < 0.03
            if p[2] < z - 0.02 and float(st.gripper) > 0.5 and not at_home:
                robo.move_to([float(p[0]), float(p[1]), float(z)], arm=arm, gripper=robo.OPEN, path='line')
        except Exception as e:
            if 'EpisodeFinished' in repr(type(e)) or 'EpisodeFinished' in repr(e):
                raise
            P('  rise %s failed: %s' % (arm, repr(e)[:60]))


    def go_home(arm):
        if arm in ('left', 'right'):
            rise(arm)
        else:
            rise('left')
            rise('right')
        h = None
        for _ in range(3):
            h = robo.home(arm)
            if h.reached:
                return h
        P('  home %s not reached err %.3f' % (arm, h.max_joint_error_rad))
        return h


    def wrist(arm):
        return 'cam_left_wrist' if arm == 'left' else 'cam_right_wrist'


    def r_of(arm, x, y):
        bx, by = BASES[arm]
        return math.hypot(x - bx, y - by)


    def zmax(arm, x, y, margin=0.012):
        """highest grasp point the arm reaches pointing straight down over (x, y); 0 if none"""
        r = r_of(arm, x, y) + margin
        if r > R_MAX[0]:
            return 0.0
        if r <= R_MAX[-1]:
            return R_Z[-1]
        return float(np.interp(-r, [-v for v in R_MAX], R_Z))


    def reaches(arm, x, y, z=0.80, margin=0.012):
        return zmax(arm, x, y, margin) >= z


    Kh, Eh = cam_of('cam_head')


    I0 = robo.image('cam_head').astype(np.int16)


    FAR_M = box_mask(Kh, Eh, -0.46, 0.33, 0.02, 0.43, [TABLE_Z, TABLE_Z + 0.07])


    B1_M = cv2.dilate(box_mask(Kh, Eh, B1X[0] - 0.01, B1X[1] + 0.01, B1Y[0] - 0.01, B1Y[1] + 0.01,
                               [TABLE_Z, BASKET_TOP + 0.02]).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)


    B0_M = cv2.dilate(box_mask(Kh, Eh, B0X[0] - 0.01, B0X[1] + 0.01, B0Y[0] - 0.01, B0Y[1] + 0.01,
                               [TABLE_Z, BASKET_TOP + 0.02]).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)


    NEAR_M = box_mask(Kh, Eh, -0.40, 0.50, -0.34, 0.01, [TABLE_Z, TABLE_Z + 0.06]) & ~B0_M


    rr, cc = np.nonzero(FAR_M)


    FB = (int(rr.min()), int(rr.max()) + 1, int(cc.min()), int(cc.max()) + 1)   # far box (rows, cols)


    def table_area(K, E, M, z=TABLE_Z + 0.01):
        """area (m^2) of a mask's pixels projected onto a horizontal plane"""
        rr2, cc2 = np.nonzero(M)
        if len(rr2) == 0:
            return 0.0
        a = on_plane(K, E, rr2 - 0.5, cc2 - 0.5, z)
        b = on_plane(K, E, rr2 - 0.5, cc2 + 0.5, z)
        c = on_plane(K, E, rr2 + 0.5, cc2 - 0.5, z)
        u, v = b - a, c - a
        return float(np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]).sum())


    STEP0_HITS = []


    def step0_sam():
        """before anything moves: every category prompt on the head and both wrist cameras; the best mask of
        each is either the near or the far instance; keep where it lies on the table"""
        cams = {}
        for cam in ('cam_head', 'cam_left_wrist', 'cam_right_wrist'):
            try:
                cams[cam] = cam_of(cam)
            except Exception as e:
                P('  camera_meta failed', cam, repr(e)[:60])
        for cam, (K, E) in cams.items():
            for cat, prompts in CATS.items():
                for p in prompts:
                    try:
                        sg = robo.segment(p, camera=cam, min_score=0.25)
                    except Exception as e:
                        P('  segment failed', p, cam, repr(e)[:60])
                        continue
                    if not sg.found or sg.centroid is None:
                        continue
                    r, c = sg.centroid
                    try:
                        xy = on_plane(K, E, [r], [c], TABLE_Z + 0.015)[0]
                    except Exception:
                        continue
                    STEP0_HITS.append({'cat': cat, 'prompt': p, 'score': float(sg.score or 0), 'cam': cam,
                                       'rc': (int(r), int(c)), 'xy': (float(xy[0]), float(xy[1])),
                                       'area': int(sg.area_px)})
        far_hits = [h for h in STEP0_HITS if h['xy'][1] > 0.06]
        P('step-0 SAM3 hits on the far table: ' + '; '.join('%s %.2f %s %s' % (h['cat'], h['score'], h['cam'][4:], r3(h['xy']))
                                                             for h in far_hits))


    def far_labels(far):
        """category scores of each far object from the step-0 hits that land on it"""
        for o in far:
            o['labels'] = {}
        if not far:
            return
        D3 = np.stack([cv2.dilate(o['M'].astype(np.uint8), np.ones((5, 5), np.uint8)) for o in far], axis=2)
        for h in STEP0_HITS:
            if h['xy'][1] < 0.04:
                continue
            idx = None
            if h['cam'] == 'cam_head':
                r, c = h['rc']
                on = [i for i in range(len(far)) if D3[r, c, i]]
                if len(on) == 1:
                    idx = on[0]
            else:
                d = [math.hypot(h['xy'][0] - o['xy'][0], h['xy'][1] - o['xy'][1]) for o in far]
                k = int(np.argmin(d))
                d2 = sorted(d)
                if d2[0] < 0.05 and (len(d2) == 1 or d2[1] > d2[0] + 0.025):
                    idx = k
            if idx is None:
                continue
            lab = far[idx]['labels']
            lab[h['cat']] = max(lab.get(h['cat'], 0.0), h['score'])
        for i, o in enumerate(far):
            P('  far%d labels %s' % (i, {k: round(v, 2) for k, v in o['labels'].items()}))


    FAR_Z = []


    def spread_points(rr2, cc2, n, grid=3):
        """up to n pixels spread over a pixel set (grid-thinned, then farthest-point picks)"""
        sel = (rr2 % grid == 0) & (cc2 % grid == 0)
        pts = np.stack([rr2[sel], cc2[sel]], 1) if sel.sum() >= min(n, 3) else np.stack([rr2, cc2], 1)
        if len(pts) == 0:
            return []
        if len(pts) <= n:
            return [(int(r), int(c)) for r, c in pts]
        cen = pts.mean(0)
        k0 = int(np.argmin(((pts - cen) ** 2).sum(1)))
        out = [k0]
        dmin = ((pts - pts[k0]) ** 2).sum(1).astype(float)
        while len(out) < n:
            j = int(np.argmax(dmin))
            if dmin[j] <= 0:
                break
            out.append(j)
            dmin = np.minimum(dmin, ((pts - pts[j]) ** 2).sum(1))
        return [(int(pts[j][0]), int(pts[j][1])) for j in out]


    def top_z(zs):
        """second-highest of a few height samples (one stray sample on a neighbour does not decide)"""
        if not zs:
            return None
        zs = sorted(zs)
        return zs[-2] if len(zs) >= 3 else zs[-1]


    def far_heights_step0(cap=64):
        nw, lab = nonwood(I0)
        m = (nw & FAR_M & (lab[..., 0] < 80)).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        rr2, cc2 = np.nonzero(m)
        if len(rr2):
            xy = on_plane(Kh, Eh, rr2, cc2, TABLE_Z)
            ok = xy[:, 1] <= 0.37
            rr2, cc2 = rr2[ok], cc2[ok]
        pts = spread_points(rr2, cc2, cap) if len(rr2) else []
        for r, c in pts:
            try:
                sp = robo.back_project(int(r), int(c), camera='cam_head')
            except Exception:
                continue

            # demonstrator arm or a basket rim)
            if sp.surface == 'object' and sp.xyz is not None and TABLE_Z + 0.003 < float(sp.xyz[2]) < 0.85:
                FAR_Z.append((int(r), int(c), float(sp.xyz[2])))
        P('  step-0 far heights: %d of %d dark samples on objects' % (len(FAR_Z), len(pts)))


    FAR_MASKS = []


    def far_height(o):
        if not FAR_Z:
            return None
        M = o['M']
        zs = [z for r, c, z in FAR_Z if M[r, c]]
        if not zs:
            # only samples right next to this mask and to no other far object's
            D = cv2.dilate(M.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
            others = [cv2.dilate(q.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) for q in FAR_MASKS if q is not M]
            zs = [z for r, c, z in FAR_Z if D[r, c] and not any(q[r, c] for q in others)]
        return top_z(zs)


    def near_height(o, lab=None, n=24):
        M = o['M']
        rr2, cc2 = np.nonzero(M)
        if len(rr2) == 0:
            return None
        r_mid = rr2.min() + 0.5 * (rr2.max() - rr2.min())
        up = rr2 <= r_mid
        pts = spread_points(rr2[up], cc2[up], (2 * n) // 3, grid=2) if up.sum() else []
        pts += [p for p in spread_points(rr2, cc2, n - len(pts), grid=2) if p not in pts]
        zs = []
        for r, c in pts:
            try:
                sp = robo.back_project(int(r), int(c), camera='cam_head')
            except Exception:
                continue
            if sp.surface == 'object' and sp.xyz is not None and TABLE_Z + 0.003 < float(sp.xyz[2]) < 0.85:
                zs.append(float(sp.xyz[2]))
        if not zs:
            return None
        zs = sorted(zs)
        return zs[-3] if len(zs) >= 8 else (zs[-2] if len(zs) >= 3 else zs[-1])


    FRAMES = []


    def first_match_end(IE, win=10, need=8):
        """per far pixel: the first frame from which it shows the end image (the object gone) in at least
        `need` of the next `win` frames; a moment's look-alike (an arm's shadow) does not count"""
        r0, r1, c0, c1 = FB
        ref = IE[r0:r1:2, c0:c1:2].astype(np.int16)
        n = len(FRAMES)
        M = np.zeros((n,) + ref.shape[:2], np.uint8)
        for k, f in enumerate(FRAMES):
            M[k] = np.abs(f.astype(np.int16) - ref).max(2) < 20
        cs = np.concatenate([np.zeros((1,) + ref.shape[:2], np.int32), np.cumsum(M, axis=0, dtype=np.int32)], 0)
        big = n + 50
        fme = np.full(ref.shape[:2], big, np.int16)
        for k in range(n):
            hi = min(n, k + win)
            s_k = cs[hi] - cs[k]
            ok = (s_k >= need * (hi - k) / float(win)) & (fme == big) & (M[k] > 0)
            fme[ok] = k + 1

        # too: the resting demonstrator gripper shades its neighbourhood in the start and end images only, so a pixel

        W = np.zeros_like(M)
        for k, f in enumerate(FRAMES):
            lb = cv2.cvtColor(np.ascontiguousarray(f), cv2.COLOR_RGB2LAB).astype(np.int16)
            W[k] = (np.abs(lb[..., 1] - 145) < 11) & (np.abs(lb[..., 2] - 146) < 14) & (lb[..., 0] > 60) & (lb[..., 0] < 185)
        lbE = cv2.cvtColor(np.ascontiguousarray(ref.astype(np.uint8)), cv2.COLOR_RGB2LAB).astype(np.int16)
        woodE = (np.abs(lbE[..., 1] - 145) < 11) & (np.abs(lbE[..., 2] - 146) < 14) & (lbE[..., 0] > 40) & (lbE[..., 0] < 185)
        cw = np.concatenate([np.zeros((1,) + ref.shape[:2], np.int32), np.cumsum(W, axis=0, dtype=np.int32)], 0)
        fw = np.full(ref.shape[:2], big, np.int16)
        for k in range(n):
            hi = min(n, k + win)
            s_k = cw[hi] - cw[k]
            ok = (s_k >= need * (hi - k) / float(win)) & (fw == big) & (W[k] > 0)
            fw[ok] = k + 1
        early = woodE & (W[0] == 0) & (fw < fme - 15)
        full = np.repeat(np.repeat(fme, 2, axis=0), 2, axis=1)[:r1 - r0, :c1 - c0]
        fwf = np.repeat(np.repeat(np.where(woodE & (W[0] == 0), fw, big), 2, axis=0), 2, axis=1)[:r1 - r0, :c1 - c0]
        FW[0] = fwf
        return full


    FW = [None]


    def retime(far):
        if FW[0] is None:
            return far
        r0, r1, c0, c1 = FB
        changed = False
        for o in far:
            m = o['M'][r0:r1, c0:c1]
            v = FW[0][m]
            v = v[v < 30000]
            if len(v) < max(20, 0.3 * m.sum()):
                continue
            tw = float(np.median(v))
            if tw < o['t'] - 15:
                P('  far object at %s: wood-colour time %.0f, end-image time %.0f: taken at %.0f' % (
                    r3(o['xy']), tw, o['t'], tw))
                o['t'] = tw
                changed = True
        if changed:
            far = sorted(far, key=lambda o: o['t'])
        return far


    def watch_demo():
        r0, r1, c0, c1 = FB
        ref = I0[r0:r1, c0:c1]
        Tm = np.zeros((r1 - r0, c1 - c0), np.int16)
        g = robo.set_gripper('right', robo.OPEN)
        s0 = g.step if g.step is not None else 0
        k, ok, peak, n = 0, 0, 0, 0
        trace = []
        prev_rest = None
        rise = []
        for arm in ('left', 'right'):
            bx, _ = BASES[arm]
            for i in range(1, 8):
                rise.append((arm, [bx, -0.207, 0.9215 + DEMO_RISE * i / 7.0]))
        n_last = 0
        while True:
            k += 1
            if rise:
                arm, tgt = rise.pop(0)
                m = robo.move_to([float(v) for v in tgt], arm=arm, gripper=robo.OPEN, pitch=0, yaw=0, roll=0, path='line')
                n = n_last + int(m.steps_used or 0)
                if not rise:
                    P('  arms raised during the demo: %s' % [r3(robo.state().arm(a).tcp_pos) for a in ('left', 'right')])
            else:
                g = robo.set_gripper('left' if (k % 2) else 'right', robo.OPEN)
                n = (g.step - s0) if g.step is not None else n_last + 2
            n_last = n
            img = robo.image('cam_head').astype(np.int16)
            d = np.abs(img[r0:r1, c0:c1] - ref).max(2)
            Tm[d < 20] = k
            FRAMES.append(img[r0:r1:2, c0:c1:2].astype(np.uint8))
            rest_img = img[REST]
            rest = int((np.abs(rest_img - I0[REST]).max(2) > 30).sum())
            still = 0 if prev_rest is None else int((np.abs(rest_img - prev_rest).max(2) > 20).sum())
            prev_rest = rest_img
            peak = max(peak, rest)
            if k % 10 == 0:
                trace.append('%d:%d' % (n, rest))
            if n >= 340 and peak > 1000 and rest < max(250, 0.08 * peak) and still < 60:
                ok += 1
            else:
                ok = 0
            if ok >= 3:
                break
            if n >= 640 or g.truncated:
                P('  demo wait hit the cap')
                break
        for i in range(3):
            robo.set_gripper('left' if (i % 2) else 'right', robo.OPEN)
        P('demo done after %d actions (%d frames, rest peak %d); trace %s' % (n, k, peak, ' '.join(trace[::2])))
        return Tm, k


    def time_modes(t, min_mass, gap=12):
        """removal-time clusters of a set of pixels: runs of frames with pixels, holes shorter than gap"""
        if len(t) == 0:
            return []
        h = np.bincount(t, minlength=int(t.max()) + 1).astype(float)
        hs = np.convolve(h, np.ones(3) / 3.0, mode='same')
        thr = max(1.0, 0.003 * len(t))
        on = np.nonzero(hs >= thr)[0]
        if len(on) == 0:
            return []
        runs = []
        a = b = int(on[0])
        for v in on[1:]:
            v = int(v)
            if v - b <= gap:
                b = v
            else:
                runs.append((a, b))
                a = b = v
        runs.append((a, b))
        return [(a, b, float(h[a:b + 1].sum())) for a, b in runs if h[a:b + 1].sum() >= min_mass]


    def far_objects_peaks(Tm, IE):
        """the five removals as the strongest peaks of the removal times of all changed far pixels"""
        r0, r1, c0, c1 = FB
        dE = np.abs(IE - I0).max(2) > 30
        C = (dE & FAR_M)[r0:r1, c0:c1].astype(np.uint8)
        C = cv2.morphologyEx(C, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        nwE, _ = nonwood(IE)
        nwE = nwE[r0:r1, c0:c1]
        n, lab, st, ce = cv2.connectedComponentsWithStats(cv2.morphologyEx(C, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)),
                                                          connectivity=8)
        keep = np.zeros(C.shape, bool)
        for i in range(1, n):
            if st[i][4] < 30:
                continue
            m = lab == i
            if 1.0 - float(nwE[m].mean()) < 0.45:
                continue
            keep |= m
        keep &= C.astype(bool)
        if keep.sum() < 50:
            return []
        t = Tm[keep].astype(int)
        h = np.bincount(t, minlength=int(t.max()) + 1).astype(float)
        hs = np.convolve(h, np.ones(5) / 5.0, mode='same')
        hw = hs.copy()
        hm = h.copy()
        peaks = []
        while len(peaks) < 8:
            p = int(np.argmax(hw))
            if hw[p] <= 0:
                break
            mass = float(hm[max(0, p - 12):p + 13].sum())
            hw[max(0, p - 18):p + 19] = 0
            hm[max(0, p - 18):p + 19] = 0
            if mass >= 40:
                peaks.append((p, mass))
        peaks.sort(key=lambda pm: -pm[1])
        peaks = sorted(peaks[:5])
        if not peaks:
            return []
        cen = np.array([p for p, _ in peaks], float)
        dist = np.abs(Tm.astype(float)[..., None] - cen[None, None, :])
        idx = np.argmin(dist, axis=2)
        near_t = np.min(dist, axis=2) <= 20
        objs = []
        for k, (p, mass) in enumerate(peaks):
            sel = (keep & (idx == k) & near_t).astype(np.uint8)
            sel = cv2.morphologyEx(sel, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            n2, lab2, st2, ce2 = cv2.connectedComponentsWithStats(sel, connectivity=8)
            if n2 <= 1:
                continue
            big = 1 + int(np.argmax(st2[1:, 4]))
            m = lab2 == big
            for j in range(1, n2):
                if j != big and st2[j][4] >= 20 and math.hypot(ce2[j][0] - ce2[big][0], ce2[j][1] - ce2[big][1]) < 25:
                    m |= lab2 == j
            m &= keep
            if m.sum() < 25:
                continue
            objs.append({'mask': m, 't': float(p), 'area': int(m.sum()), 'mass': mass})
        P('  removal peaks %s' % [(int(p), int(mass)) for p, mass in peaks])
        return objs


    def far_objects(Tm, IE):
        objs = far_objects_peaks(Tm, IE)
        if len(objs) != 5:
            alt = far_objects_blobs(Tm, IE)
            P('  peaks gave %d far objects, blobs %d' % (len(objs), len(alt)))
            if len(alt) == 5 or len(alt) > len(objs):
                return alt
        r0, r1, c0, c1 = FB
        objs.sort(key=lambda o: o['t'])
        for o in objs:
            M = np.zeros((480, 640), bool)
            M[r0:r1, c0:c1] = o['mask']
            rr2, cc2 = np.nonzero(M)
            o['M'] = M
            o['rc'] = (float(rr2.mean()), float(cc2.mean()))
            o['xy'] = on_plane(Kh, Eh, [o['rc'][0]], [o['rc'][1]], TABLE_Z + 0.015)[0]
        return objs


    def far_objects_blobs(Tm, IE):
        r0, r1, c0, c1 = FB
        dE = np.abs(IE - I0).max(2) > 30
        C = (dE & FAR_M)[r0:r1, c0:c1].astype(np.uint8)
        C = cv2.morphologyEx(C, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        C = cv2.morphologyEx(C, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        nwE, _ = nonwood(IE)
        nwE = nwE[r0:r1, c0:c1]
        n, lab, st, ce = cv2.connectedComponentsWithStats(C, connectivity=8)
        objs = []
        for i in range(1, n):
            if st[i][4] < 40:
                continue
            m = lab == i
            woodE = 1.0 - float(nwE[m].mean())
            if woodE < 0.45:
                P('  far comp at (%d,%d) area %d skipped: not wood at the end (%.2f)' % (
                    ce[i][1] + r0, ce[i][0] + c0, st[i][4], woodE))
                continue
            objs.append({'mask': m, 't': float(np.median(Tm[m])), 'area': int(st[i][4])})
        # split components that hold two objects: two clearly different removal times
        out = []
        for o in objs:
            modes = time_modes(Tm[o['mask']].astype(int), max(50, 0.08 * o['area']))
            if len(modes) <= 1:
                if modes:
                    lo, hi = modes[0][0] - 2, modes[0][1] + 2
                    sel = o['mask'] & (Tm >= lo) & (Tm <= hi)
                    if sel.sum() >= 20:
                        o['t'] = float(np.median(Tm[sel]))
                out.append(o)
                continue
            centres = np.array([(m[0] + m[1]) / 2.0 for m in modes])
            tt = Tm.astype(float)
            idx = np.argmin(np.abs(tt[..., None] - centres[None, None, :]), axis=2)
            for k2, md in enumerate(modes):
                sel = o['mask'] & (idx == k2)
                core = sel & (Tm >= md[0] - 2) & (Tm <= md[1] + 2)
                out.append({'mask': sel, 't': float(np.median(Tm[core])) if core.sum() else float(centres[k2]),
                            'area': int(sel.sum())})
            P('  split a far blob into %d (modes %s)' % (len(modes), [(int(a), int(b), int(c)) for a, b, c in modes]))
        objs = out
        # merge fragments: same removal time, close in the image
        while len(objs) > 5:
            best = None
            for i in range(len(objs)):
                for j in range(i + 1, len(objs)):
                    ci = np.argwhere(objs[i]['mask']).mean(0)
                    cj = np.argwhere(objs[j]['mask']).mean(0)
                    dt = abs(objs[i]['t'] - objs[j]['t'])
                    dd = float(np.linalg.norm(ci - cj))
                    score = dt + 0.3 * dd
                    if dt < 12 and dd < 50 and (best is None or score < best[0]):
                        best = (score, i, j)
            if best is None:
                objs.sort(key=lambda o: -o['area'])
                P('  dropping %d small far blobs' % (len(objs) - 5))
                objs = objs[:5]
                break
            _, i, j = best
            a, b = objs[i], objs[j]
            m = a['mask'] | b['mask']
            objs = [o for k2, o in enumerate(objs) if k2 not in (i, j)]
            objs.append({'mask': m, 't': (a['t'] * a['area'] + b['t'] * b['area']) / float(a['area'] + b['area']),
                         'area': int(m.sum())})
        objs.sort(key=lambda o: o['t'])
        full = []
        for o in objs:
            M = np.zeros((480, 640), bool)
            M[r0:r1, c0:c1] = o['mask']
            rr2, cc2 = np.nonzero(M)
            o['M'] = M
            o['rc'] = (float(rr2.mean()), float(cc2.mean()))
            o['xy'] = on_plane(Kh, Eh, [o['rc'][0]], [o['rc'][1]], TABLE_Z + 0.015)[0]
            full.append(o)
        return full


    def sam_hits(min_score=0.2, cats=None):
        """SAM3 per category on the head camera; keep hits on the near table"""
        hits = {}
        for cat, prompts in CATS.items():
            if cats is not None and cat not in cats:
                continue
            for p in prompts:
                try:
                    s = robo.segment(p, camera='cam_head', min_score=min_score)
                except Exception as e:
                    P('  segment failed', p, repr(e)[:60])
                    continue
                if not s.found or s.centroid is None or s.box is None:
                    continue
                r, c = s.centroid
                if not (0 <= r < 480 and 0 <= c < 640) or not NEAR_M[r, c]:
                    P('  sam %s: %r hit (%d,%d) off the near table' % (cat, p, r, c))
                    continue
                bx = [float(v) for v in s.box]
                if bx[2] - bx[0] > 110 or bx[3] - bx[1] > 100:
                    P('  sam %s: %r box too big %s' % (cat, p, [int(v) for v in bx]))
                    continue
                hits[cat] = {'rc': (r, c), 'score': float(s.score or 0), 'box': bx, 'prompt': p}
                break
        return hits


    def grabcut_mask(img, box, pad=14):
        x0, y0, x1, y1 = [int(round(v)) for v in box]
        X0, Y0, X1, Y1 = max(0, x0 - pad), max(0, y0 - pad), min(640, x1 + pad + 1), min(480, y1 + pad + 1)
        crop = np.ascontiguousarray(img[Y0:Y1, X0:X1].astype(np.uint8)[..., ::-1])
        m = np.zeros(crop.shape[:2], np.uint8)
        rx, ry = max(1, x0 - X0 - 2), max(1, y0 - Y0 - 2)
        rw, rh = min(crop.shape[1] - rx - 1, x1 - x0 + 5), min(crop.shape[0] - ry - 1, y1 - y0 + 5)
        M = np.zeros((480, 640), bool)
        try:
            bgd = np.zeros((1, 65), np.float64)
            fgd = np.zeros((1, 65), np.float64)
            cv2.grabCut(crop, m, (int(rx), int(ry), int(rw), int(rh)), bgd, fgd, 4, cv2.GC_INIT_WITH_RECT)
            fg = (m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD)
        except Exception as e:
            P('  grabcut failed', repr(e)[:60])
            fg = np.zeros(crop.shape[:2], bool)
            fg[ry:ry + rh, rx:rx + rw] = True
        M[Y0:Y1, X0:X1] = fg
        return M


    def colour_components(nw, boxes=()):
        m = (nw & ~B0_M & ~B1_M).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        n, labm, st, ce = cv2.connectedComponentsWithStats(m, connectivity=8)
        comps = []
        for i in range(1, n):
            x, y, w, h, a = st[i]
            if a < 120 or a > 5000 or a / float(w * h) < 0.25 or min(w, h) < 8:
                continue
            if x <= 1 or y <= 1 or x + w >= 639 or y + h >= 479:
                continue
            r, c = int(ce[i][1]), int(ce[i][0])
            if not NEAR_M[r, c]:
                continue
            if any(b[0] - 4 <= ce[i][0] <= b[2] + 4 and b[1] - 4 <= ce[i][1] <= b[3] + 4 for b in boxes):
                continue
            comps.append({'M': labm == i, 'area': int(a), 'box': [float(x), float(y), float(x + w - 1), float(y + h - 1)]})
        # pieces of one object (a doll's face and body): boxes within 6 px, together object-sized
        merged = True
        while merged:
            merged = False
            for i in range(len(comps)):
                for j in range(i + 1, len(comps)):
                    a, b = comps[i]['box'], comps[j]['box']
                    if a[0] - 6 <= b[2] and b[0] - 6 <= a[2] and a[1] - 6 <= b[3] and b[1] - 6 <= a[3]:
                        u = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                        if u[2] - u[0] <= 80 and u[3] - u[1] <= 70:
                            comps[i] = {'M': comps[i]['M'] | comps[j]['M'], 'area': comps[i]['area'] + comps[j]['area'],
                                        'box': u}
                            del comps[j]
                            merged = True
                            break
                if merged:
                    break
        for c in comps:
            rr2, cc2 = np.nonzero(c['M'])
            c['rc'] = (float(rr2.mean()), float(cc2.mean()))
        return comps


    def iou(b1, b2):
        ix = max(0.0, min(b1[2], b2[2]) - max(b1[0], b2[0]))
        iy = max(0.0, min(b1[3], b2[3]) - max(b1[1], b2[1]))
        inter = ix * iy
        u = (b1[2] - b1[0]) * (b1[3] - b1[1]) + (b2[2] - b2[0]) * (b2[3] - b2[1]) - inter
        return inter / u if u > 0 else 0.0


    def split_box(nw, h):
        x0, y0, x1, y1 = [int(round(v)) for v in h['box']]
        Bx = np.zeros((480, 640), bool)
        Bx[max(0, y0 - 2):y1 + 3, max(0, x0 - 2):x1 + 3] = True
        M = Bx & nw
        if M.sum() < 30:
            return M, []
        m8 = cv2.morphologyEx(M.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        n, labm, st, ce = cv2.connectedComponentsWithStats(m8, connectivity=8)
        if n <= 2:
            return M, []
        r, c = h['rc']
        d = [math.hypot(ce[i][0] - c, ce[i][1] - r) for i in range(n)]
        core = min(range(1, n), key=lambda i: (0 if labm[min(479, max(0, int(r))), min(639, max(0, int(c)))] == i else 1,
                                               d[i] - 0.02 * st[i][4]))
        keep = labm == core
        cx0, cy0, cw, chh = st[core][:4]
        fullM = M
        rest = []
        for i in range(1, n):
            if i == core:
                continue
            x, y, w, hh, a = st[i]
            gap = max(cx0 - (x + w), x - (cx0 + cw), cy0 - (y + hh), y - (cy0 + chh), 0)
            if a >= 250 and gap >= 8 and d[i] >= 22:
                rest.append(labm == i)
            elif gap <= 10:
                keep |= labm == i
        if not rest:
            return fullM, []
        return keep & M, rest


    def near_objects(IC):
        nw, lab = nonwood(IC)
        hits = sam_hits()
        missing = [c for c in CATS if c not in hits]
        if missing:
            more = sam_hits(0.12, missing)
            for cat, h in more.items():
                P('  sam %s found only at low score %.2f' % (cat, h['score']))
                hits[cat] = h
        cands = []
        extras = []
        for cat, h in sorted(hits.items(), key=lambda kv: -kv[1]['score']):
            dup = [o for o in cands if iou(o['box'], h['box']) > 0.5]
            if dup:
                P('  sam %s (%.2f) is the same object as %s' % (cat, h['score'], dup[0]['cat']))
                continue
            x0, y0, x1, y1 = [int(round(v)) for v in h['box']]
            Bx = np.zeros((480, 640), bool)
            Bx[max(0, y0 - 2):y1 + 3, max(0, x0 - 2):x1 + 3] = True
            M, rest = split_box(nw, h)
            extras += rest
            if (Bx & nw).sum() < 0.25 * Bx.sum():
                M = grabcut_mask(IC, h['box'])
            if M.sum() < 30:
                M = Bx
            rr2, cc2 = np.nonzero(M)
            cands.append({'M': M, 'rc': (float(rr2.mean()), float(cc2.mean())), 'area': int(M.sum()), 'cat': cat,
                          'score': h['score'], 'prompt': h['prompt'], 'box': h['box']})
        for comp in colour_components(nw, [o['box'] for o in cands]):
            r, c = comp['rc']
            inside = [o for o in cands if o['box'][0] - 4 <= c <= o['box'][2] + 4 and o['box'][1] - 4 <= r <= o['box'][3] + 4]
            if inside:
                continue
            comp.update({'cat': None, 'score': 0.0, 'prompt': None})
            cands.append(comp)
        for M in extras:
            rr2, cc2 = np.nonzero(M)
            r, c = float(rr2.mean()), float(cc2.mean())
            if not NEAR_M[int(r), int(c)] or any((o['M'] & M).sum() > 0.3 * M.sum() for o in cands):
                continue
            if any(math.hypot(o['rc'][0] - r, o['rc'][1] - c) < 18 for o in cands):
                continue
            P('  a second object inside a SAM3 box at (%d,%d) a%d' % (r, c, int(M.sum())))
            cands.append({'M': M, 'rc': (r, c), 'area': int(M.sum()), 'cat': None, 'score': 0.0, 'prompt': None,
                          'box': [float(cc2.min()), float(rr2.min()), float(cc2.max()), float(rr2.max())]})
        for o in cands:
            rr2, cc2 = np.nonzero(o['M'])
            pts = on_plane(Kh, Eh, rr2, cc2, TABLE_Z + 0.012)
            o['xy'] = pts.mean(0)
            if len(rr2) >= 10:
                w, v = np.linalg.eigh(np.cov((pts - pts.mean(0)).T))
                o['long_deg'] = math.degrees(math.atan2(v[1, 1], v[0, 1]))
            else:
                o['long_deg'] = 0.0
        P('near cands: ' + '; '.join('(%d,%d) a%d %s %.2f xy%s' % (o['rc'][0], o['rc'][1], o['area'], o['cat'],
                                                                    o['score'], r3(o['xy'])) for o in cands))
        return cands, lab


    def norm_yaw(a):
        while a > 90:
            a -= 180
        while a <= -90:
            a += 180
        return a


    def opening(arm):
        return float(robo.state().arm(arm).gripper)


    def wrist_estimate(arm, obj, radius=0.045, cat_only=False):
        """re-measure the object from the wrist camera above it; accept a reading near the expected place"""
        prompts = []
        if obj.get('prompt'):
            prompts.append(obj['prompt'])
        if obj.get('cat'):
            prompts += [p for p in CATS[obj['cat']] if p not in prompts]
        if not cat_only:
            for c, ps in CATS.items():
                if c != obj.get('cat'):
                    prompts.append(ps[0])
        exp = np.array(obj['xy'])
        for p in prompts:
            try:
                s = robo.locate(p, camera=wrist(arm))
            except Exception as e:
                P('  locate failed', repr(e)[:60])
                continue
            if not s.found or s.center_xyz is None:
                continue
            c = np.array(s.center_xyz[:2])
            dd = float(np.linalg.norm(c - exp))
            if cat_only and (s.views < 2 or (s.score or 0) < 0.45):
                continue
            if dd < radius and (s.score or 0) > 0.25:
                P('  wrist: %s at %s yaw %s top %s views %d (off %.3f)' % (p, r3(c), s.grasp_yaw, s.top_z, s.views, dd))
                return (c, s.grasp_yaw, s.top_z, s.views, p, dd)
        P('  no wrist reading near %s%s' % (r3(exp), ' (wide)' if cat_only else ''))
        return None


    def hover_z(arm, x, y):
        """hover height pointing down over (x, y): 0.86 where the arm reaches it, else as high as it reaches"""
        return float(min(HOVER_Z, max(0.80, zmax(arm, x, y) - 0.004)))


    def unpark(arm):
        """from the raised park pose to a ready pose pointing down beside the arm's base"""
        st = robo.state().arm(arm)
        if st.tcp_pos[2] > 1.10:
            bx, _ = BASES[arm]
            mv([bx, -0.22, 0.94], arm, gripper=robo.OPEN, pitch=90, yaw=0)


    def wall_offset(x, y, yaw, reach=0.060, clear=0.010, cap=0.025):
        ux, uy = abs(math.cos(math.radians(yaw))), abs(math.sin(math.radians(yaw)))
        dx = dy = 0.0
        if B0X[1] < x < B0X[1] + 0.08 and B0Y[0] - 0.03 < y < B0Y[1] + 0.03:      # right wall (x -0.299)
            need = B0X[1] + clear + reach * ux
            if x < need:
                dx = min(cap, need - x)
        if B0X[0] - 0.03 < x < B0X[1] + 0.03:
            if B0Y[0] - 0.08 < y < B0Y[0]:                                          # wall towards the robot (y -0.301)
                need = B0Y[0] - clear - reach * uy
                if y > need:
                    dy = -min(cap, y - need)
            elif B0Y[1] < y < B0Y[1] + 0.08:                                        # far wall (y 0.001)
                need = B0Y[1] + clear + reach * uy
                if y < need:
                    dy = min(cap, need - y)
        return dx, dy


    def pick(arm, obj, tries=3, need_sight=False):
        unpark(arm)
        x, y = float(obj['xy'][0]), float(obj['xy'][1])
        yaw_head = norm_yaw(obj.get('long_deg', 0.0) + 90.0)
        last_yaw = None
        for attempt in range(tries):
            hz = hover_z(arm, x, y)
            mv_far([x, y, hz], arm, gripper=robo.OPEN, pitch=90, yaw=yaw_head if last_yaw is None else last_yaw)
            est = wrist_estimate(arm, obj)
            if est is None and obj.get('cat') and attempt == 0:
                w = wrist_estimate(arm, obj, radius=0.10, cat_only=True)
                if w is not None and zmax(arm, float(w[0][0]), float(w[0][1])) >= 0.785:
                    x, y = float(w[0][0]), float(w[0][1])
                    obj['xy'] = (x, y)
                    P('  wide wrist search: moved to %s' % r3([x, y]))
                    mv_far([x, y, hover_z(arm, x, y)], arm, gripper=robo.OPEN, pitch=90, yaw=yaw_head)
                    est = wrist_estimate(arm, obj)
            if est is None and need_sight:
                P('  nothing seen there: no blind grasp')
                return False
            if est is None and obj.get('stale'):
                P('  nothing seen near %s after a failed grasp: search instead' % r3([x, y]))
                obj['xy'] = (x, y)
                return False
            if est is not None:
                obj['stale'] = False
            top = TABLE_Z + 0.025
            yaw = yaw_head
            if est is not None:
                if est[3] >= 2 or est[5] < 0.015:
                    x, y = float(est[0][0]), float(est[0][1])
                else:
                    P('  one-camera reading %.3f off: keep %s' % (est[5], r3([x, y])))
                if est[1] is not None:
                    yaw = float(est[1])
                if est[2] is not None and est[3] >= 2 and TABLE_Z + 0.008 < est[2] < TABLE_Z + 0.09:
                    top = float(est[2])
            if obj.get('lost_n', 0) % 2 == 1 and attempt == 0:
                yaw = norm_yaw(yaw + 90.0)
                P('  slipped out before: grasp turned to yaw %.0f' % yaw)
            if attempt == 1:
                yaw = norm_yaw(yaw + 90.0) if last_yaw is not None and abs(norm_yaw(yaw - last_yaw)) < 20 else yaw
            elif attempt == 2:
                yaw = norm_yaw(yaw + 45.0)
            last_yaw = yaw
            zg = min(max(top - 0.017, 0.783), 0.83)
            if obj.get('cat') == 'car' or (top - TABLE_Z) > 0.027:
                zg = min(max(top - 0.022, 0.783), 0.83)       # heavy, slippery cars and tall things: deeper
            # only once the object has moved or a descent stopped (first-pass grasps next to the wall all worked)
            ox, oy = wall_offset(x, y, yaw) if (obj.get('refound') or obj.get('lost_n', 0) or obj.get('stopped_n', 0)) else (0.0, 0.0)
            if ox or oy:
                P('  next to our basket\'s wall: grasp point shifted %s' % r3([ox, oy]))
                x, y = x + ox, y + oy
            hz = hover_z(arm, x, y)
            mv([x, y, hz], arm, gripper=robo.OPEN, pitch=90, yaw=yaw, path='line')
            md = mv([x, y, zg], arm, gripper=robo.OPEN, path='line')
            if md.final_xyz[2] > zg + 0.012:
                P('  %s descent stopped at %.3f (wanted %.3f): try another way' % (arm, md.final_xyz[2], zg))
                mv([x, y, hz], arm, gripper=robo.OPEN, path='line')
                obj['stale'] = True
                obj['stopped_n'] = obj.get('stopped_n', 0) + 1
                continue
            g = robo.set_gripper(arm, robo.CLOSE)
            P('  grasp %s #%d at %s z=%.3f yaw %.0f: holding=%s width=%s (native %s/%s)' % (
                arm, attempt, r3([x, y]), zg, yaw, g.holding, g.width_m, g.step, g.step_limit))
            if g.holding and (g.width_m or 0) > 0.008:
                lift(arm, x, y)
                op = opening(arm)
                if op > 0.02:
                    obj['xy'] = (x, y)
                    obj['zg'] = zg
                    obj['gyaw'] = yaw
                    return True
                P('  lost it on the lift (opening %.3f)' % op)
            obj['stale'] = True
            robo.set_gripper(arm, robo.OPEN)
            mv([x, y, hover_z(arm, x, y)], arm, gripper=robo.OPEN, path='line')
        obj['xy'] = (x, y)
        return False


    def carry_to(xy, arm, z=None):
        """carry a held object (orientation left as it is) to above xy at a height the arm reaches there"""
        zc = min(CARRY_Z, zmax(arm, xy[0], xy[1]) - 0.003) if z is None else z
        m = mv_far([xy[0], xy[1], zc], arm, gripper=robo.CLOSE)
        if np.linalg.norm(np.array(m.final_xyz[:2]) - np.array(xy[:2])) > 0.02:
            P('  carry %s to %s failed (at %s)' % (arm, r3(xy), r3(m.final_xyz)))
            m = mv_far([xy[0], xy[1], zc - 0.03], arm, gripper=robo.CLOSE, path='auto')
        return m


    def lift(arm, x, y):
        """straight up as far as the arm reaches here; from far out, towards its base while rising"""
        z1 = min(CARRY_Z, zmax(arm, x, y) - 0.003)
        m = mv([x, y, z1], arm, gripper=robo.CLOSE, path='line')
        if z1 < CARRY_Z - 0.01 or m.final_xyz[2] < z1 - 0.01:
            bx, by = BASES[arm]
            p = np.array(m.final_xyz, float)
            tgt = [p[0] + 0.35 * (bx - p[0]), p[1] + 0.35 * (by - p[1]), CARRY_Z]
            m = mv(tgt, arm, gripper=robo.CLOSE)
            P('  lift %s: reached %s' % (arm, r3(m.final_xyz)))
        return m


    USED_SLOTS = set()


    def choose_slot(obj, k):
        if obj.get('cat') == 'phone':
            order = [1, 2, 0]
        else:
            order = [k % len(SLOTS)] + [i for i in range(len(SLOTS)) if i != k % len(SLOTS)]
        for i in order:
            if i not in USED_SLOTS:
                return i
        return order[0]


    def place_basket(k, obj=None):
        si = choose_slot(obj or {}, k)
        sx, sy = SLOTS[si]
        carry_to([sx, sy], 'left')
        op = opening('left')
        if op < 0.02:
            P('  lost it on the way (opening %.3f)' % op)
            robo.set_gripper('left', robo.OPEN)
            return False
        mv([sx, sy, 0.865], 'left', gripper=robo.CLOSE, path='line')
        robo.set_gripper('left', robo.OPEN)
        mv([sx, sy, CARRY_Z], 'left', gripper=robo.OPEN, path='line')
        USED_SLOTS.add(si)
        P('  placed in basket slot %d at %s' % (si, r3([sx, sy])))
        return True


    def hand_spot(others):
        """a free spot in the middle that both arms reach well: clearance (up to 10 cm), then nearest (0, -0.20)"""
        best, bs = (0.0, -0.20), -9.0
        for s in HAND_SPOTS:
            if r_of('left', s[0], s[1]) > 0.43 or r_of('right', s[0], s[1]) > 0.43:
                continue
            d = min([math.hypot(s[0] - o[0], s[1] - o[1]) for o in others] + [1.0])
            sc = min(d, 0.10) - 0.3 * math.hypot(s[0], s[1] + 0.20)
            if sc > bs:
                best, bs = s, sc
        return best


    def handover(obj, others):
        if not pick('right', obj):
            return False
        hx, hy = hand_spot(others)
        zc = min(CARRY_Z, zmax('right', hx, hy) - 0.003)
        m = carry_to([hx, hy], 'right', zc)
        hx, hy = float(m.final_xyz[0]), float(m.final_xyz[1])
        if not reaches('left', hx, hy, 0.84):
            P('  hand-over spot %s out of the left arm\'s reach' % r3([hx, hy]))
        mv([hx, hy, obj.get('zg', 0.785) + 0.006], 'right', gripper=robo.CLOSE, path='line')
        robo.set_gripper('right', robo.OPEN)
        mv([hx, hy, zc], 'right', gripper=robo.OPEN, path='line')
        go_home('right')
        obj['xy'] = (hx, hy)
        obj['moved'] = True
        obj['stale'] = False
        P('  handed over at %s' % r3([hx, hy]))
        return True


    RSLOTS = [(-0.37, -0.20, (30, 25, 20, 10, 0)), (-0.37, -0.24, (30, 25, 20, 10, 0)), (-0.36, -0.16, (30, 25, 20, 10, 0))]


    RDROP_Z = 0.91


    DEMO_RISE = 0.268


    LCLEAR = (-0.48, -0.30, 1.05)   # left arm out of the right arm's way (pitch 60 yaw 30; IK-checked)


    RSLOT_I = [0]


    def park_left_high():
        st = robo.state().arm('left')
        if st.tcp_pos[2] < 1.0:
            m = mv(LCLEAR, 'left', gripper=robo.OPEN, pitch=60, yaw=30, roll=0)
            if not m.reached:
                mv(PARK['left'], 'left', gripper=robo.OPEN, pitch=0, yaw=0, roll=0)


    def seg_line(arm, xyz, **kw):
        """straight line to xyz in planar pieces of <= 0.24 m (orientation reached on the first piece)"""
        cur = np.array(robo.state().arm(arm).tcp_pos, float)
        tgt = np.array(xyz, float)
        dist = float(np.linalg.norm(tgt[:2] - cur[:2]))
        n = max(1, int(math.ceil(dist / 0.24)))
        m = None
        for i in range(1, n + 1):
            p = cur + (tgt - cur) * (i / n)
            m = robo.move_to([float(v) for v in p], arm=arm, path='line', **kw)
            if m.steps_used == 0 and m.ik_error:
                m = robo.move_to([float(v) for v in p], arm=arm, path='auto', **kw)
                if m.steps_used == 0 and m.ik_error:
                    return m, False
            if opening(arm) < 0.008:
                return m, False
        return m, True


    def cross_place(obj):
        """right arm: pick, lift turning the finger line onto the carry heading, tilt (roll +-90) on the way
        to the right half of our basket, release.  True placed / 'lost' / 'unreach' (put back) / False (no pick)"""
        park_left_high()
        if not pick('right', obj):
            return False
        xd, yd, pitches = RSLOTS[RSLOT_I[0] % len(RSLOTS)]
        heading = math.degrees(math.atan2(-(xd - 0.30), yd + 0.45))
        yaw_now = float(robo.state().arm('right').yaw)
        opts = [(wrap180(heading - 90), 90.0), (wrap180(heading + 90), -90.0)]
        yc, rsign = min(opts, key=lambda t: abs(wrap180(t[0] - yaw_now)))
        p = robo.state().arm('right').tcp_pos
        # finger line onto the heading while pointing down (a turn about the vertical)
        m = robo.move_to([float(p[0]), float(p[1]), float(p[2])], arm='right', gripper=robo.CLOSE, pitch=90, yaw=yc,
                         path='line')
        if opening('right') < 0.008:
            P('  lost it on the turn')
            robo.set_gripper('right', robo.OPEN)
            return 'lost'
        ok = None
        for rs in (rsign, -rsign):
            for pd in pitches:
                m, fine = seg_line('right', [xd, yd, RDROP_Z], gripper=robo.CLOSE, pitch=pd, yaw=heading, roll=rs)
                if opening('right') < 0.008:
                    break
                if fine and m is not None and m.dist_to_target_m <= 0.03:
                    ok = (pd, rs)
                    break
            if ok is not None or opening('right') < 0.008:
                break
        if opening('right') < 0.008:
            P('  lost it in the cross carry at %s' % (r3(robo.state().arm('right').tcp_pos)))
            robo.set_gripper('right', robo.OPEN)
            return 'lost'
        if ok is None:
            q = robo.state().arm('right').tcp_pos
            P('  cross carry failed at %s: put it back' % r3(q))
            x, y = float(q[0]), float(q[1])
            if x < -0.15 or not reaches('right', x, y, 0.84):
                x, y = 0.0, -0.20
            mv_far([x, y, 0.88], 'right', gripper=robo.CLOSE, pitch=90)
            q = robo.state().arm('right').tcp_pos
            mv([q[0], q[1], obj.get('zg', 0.785) + 0.006], 'right', gripper=robo.CLOSE, path='line')
            robo.set_gripper('right', robo.OPEN)
            mv([q[0], q[1], 0.88], 'right', gripper=robo.OPEN, path='line')
            obj['xy'] = (float(q[0]), float(q[1]))
            obj['moved'] = True
            obj['stale'] = False
            return 'unreach'
        RSLOT_I[0] += 1
        fx, fy, fz = m.final_xyz

        # the object, which then rides on it when the arm backs out); let it fall before backing out
        robo.move_to([float(fx), float(fy), float(fz)], arm='right', gripper=robo.CLOSE, roll=0, path='line')
        robo.set_gripper('right', robo.OPEN)
        robo.set_gripper('right', robo.OPEN)
        hy = math.radians(heading)
        robo.move_to([float(fx), float(fy), float(fz + 0.04)], arm='right', gripper=robo.OPEN, path='line')
        robo.move_to([float(fx + 0.06 * math.sin(hy)), float(fy - 0.06 * math.cos(hy)), float(fz + 0.05)], arm='right',
                     gripper=robo.OPEN, path='line')
        P('  right arm dropped it at %s (pitch %d roll %d)' % (r3([fx, fy, fz]), ok[0], ok[1]))
        return True


    IC_REF = [None]


    def observe_demo():
        step0_sam()
        far_heights_step0()
        Tm, nfr = watch_demo()
        IE = robo.image('cam_head').astype(np.int16)
        Tf = first_match_end(IE)
        far = retime(far_objects(Tf, IE))
        P('far objects (removal order): ' + '; '.join('t=%.0f (%d,%d) a%d xy%s' % (
            o['t'], o['rc'][0], o['rc'][1], o['area'], r3(o['xy'])) for o in far))
        far_labels(far)
        # raise both arms out of the head camera's view (normally done during the demonstration)
        for arm in ('left', 'right'):
            if robo.state().arm(arm).tcp_pos[2] > 1.15:
                continue
            m = mv(PARK[arm], arm, gripper=robo.OPEN, pitch=0, yaw=0, roll=0)
            if not m.reached:
                bx, _ = BASES[arm]
                mv([bx, -0.21, 1.05], arm, gripper=robo.OPEN, pitch=0, yaw=0, roll=0)
        IC = robo.image('cam_head').astype(np.int16)
        IC_REF[0] = IC
        near, labC = near_objects(IC)
        _, lab0 = nonwood(I0)
        if len(near) == 0 or len(far) == 0:
            P('nothing to match')
            return
        return {'far': far, 'near': near, 'lab': labC}


    def match_observed(far, near, labC):
        _, lab0 = nonwood(I0)
        if len(near) == 0 or len(far) == 0:
            return None
        nw0, _ = nonwood(I0)
        Fm = [(o['M'] & nw0) if (o['M'] & nw0).sum() >= 0.3 * o['M'].sum() else o['M'] for o in far]
        Fh = [lab_hist(lab0, m) for m in Fm]
        Nh = [lab_hist(labC, o['M']) for o in near]
        for o, h in zip(near, Nh):
            o['hist'] = h
        Fa = [table_area(Kh, Eh, m) for m in Fm]
        Na = [table_area(Kh, Eh, o['M']) for o in near]
        fa_ok = [a for a in Fa if a > 0]
        na_ok = [a for a in Na if a > 0]
        bias = float(np.median(fa_ok) / np.median(na_ok)) if fa_ok and na_ok else 1.0
        bias = min(max(bias, 0.5), 3.0)
        Fd = [float(np.median(lab0[m][:, 0])) < 75 if m.sum() else False for m in Fm]
        Nd = [float(np.median(labC[o['M']][:, 0])) < 75 if o['M'].sum() else False for o in near]
        FAR_MASKS[:] = [o['M'] for o in far]
        Fz = [far_height(o) if Fd[i] else None for i, o in enumerate(far)]
        Nz = [near_height(o) if Nd[j] else None for j, o in enumerate(near)]
        P('heights far %s near %s' % ([None if z is None else round(z, 3) for z in Fz],
                                      [None if z is None else round(z, 3) for z in Nz]))
        D = np.zeros((len(far), len(near)))
        for i in range(len(far)):
            labs = far[i].get('labels', {})
            best = max(labs.items(), key=lambda kv: kv[1]) if labs else (None, 0.0)
            for j in range(len(near)):
                d = bhat(Fh[i], Nh[j]) + (0.15 if near[j]['cat'] is None else 0.0)
                if Fa[i] > 0 and Na[j] > 0:
                    d += 0.3 * abs(math.log(Fa[i] / (bias * Na[j])))
                cj = near[j]['cat']
                if best[0] is not None and best[1] >= 0.35 and cj is not None:
                    if cj == best[0]:
                        d -= 0.1
                    elif labs.get(cj, 0.0) < best[1] - 0.15 and best[1] >= 0.5:


                        d += 0.7
                if Fz[i] is not None and Nz[j] is not None:
                    d += 0.2 * min(abs(Fz[i] - Nz[j]) / 0.01, 2.5)
                D[i, j] = d
        ri, ci = linear_sum_assignment(D)
        order = [near[ci[list(ri).index(i)]] if i in ri else None for i in range(len(far))]
        P('match cost rows (far in order), far areas %s cm2, near areas %s cm2, bias %.2f:' % (
            [int(a * 1e4) for a in Fa], [int(a * 1e4) for a in Na], bias))
        for i in range(len(far)):
            P('  far%d -> near %s (%s) costs %s' % (i, None if order[i] is None else r3(order[i]['xy']),
                                                   None if order[i] is None else order[i]['cat'], np.round(D[i], 2).tolist()))
        return {'order': order, 'costs': D, 'far': far, 'near': near}
    _value_getters = {
        'table_z': (lambda: TABLE_Z),
        'bin_top_z': (lambda: BASKET_TOP),
        'categories': (lambda: CATS),
        'bin_slots': (lambda: SLOTS),
        'rest_roi': (lambda: tuple((s.start, s.stop) for s in REST)),
        'bin0_x': (lambda: B0X),
        'bin0_y': (lambda: B0Y),
        'bin1_x': (lambda: B1X),
        'bin1_y': (lambda: B1Y),
    }
    def workspace_info():
        """Return current nominal workspace geometry and live episode-local skill state."""
        return {k: g() for k, g in _value_getters.items()}
    _fn_match_demonstrated = match_observed
    _fn_match_demonstrated.__name__ = 'match_demonstrated'
    _fn_match_demonstrated.__doc__ = 'Match far-zone demonstrated items to corresponding near-zone tabletop items.'
    _fn_detect_far_items = far_objects
    _fn_detect_far_items.__name__ = 'detect_far_items'
    _fn_detect_far_items.__doc__ = 'Extract demonstrated items and bin assignments from observation frames.'
    _fn_detect_near_items = near_objects
    _fn_detect_near_items.__name__ = 'detect_near_items'
    _fn_detect_near_items.__doc__ = "Detect candidate sortable items in the robot's near workspace."
    _fn_estimate_item_height = near_height
    _fn_estimate_item_height.__name__ = 'estimate_item_height'
    _fn_estimate_item_height.__doc__ = "Estimate an item's height via multi-pixel back-projection."
    _fn_observe_demonstration = observe_demo
    _fn_observe_demonstration.__name__ = 'observe_demonstration'
    _fn_observe_demonstration.__doc__ = 'Wait and capture the sequence of frames during the live demonstration.'
    _fn_watch_demonstration = watch_demo
    _fn_watch_demonstration.__name__ = 'watch_demonstration'
    _fn_watch_demonstration.__doc__ = 'Advance and monitor frames until the demonstration finishes.'
    _fn_pick_item = pick
    _fn_pick_item.__name__ = 'pick_item'
    _fn_pick_item.__doc__ = 'Grasp a matched tabletop item with optional visual refinement.'
    _fn_place_in_bin = place_basket
    _fn_place_in_bin.__name__ = 'place_in_bin'
    _fn_place_in_bin.__doc__ = 'Carry a held item into target bin index k and release.'
    _fn_handover_item = handover
    _fn_handover_item.__name__ = 'handover_item'
    _fn_handover_item.__doc__ = 'Stage a far-side item at a central handover spot for the other arm.'
    _fn_cross_place_item = cross_place
    _fn_cross_place_item.__name__ = 'cross_place_item'
    _fn_cross_place_item.__doc__ = 'Pick and carry an item across the workspace with roll-tilted clearance.'
    return {'queries': {'workspace_info': workspace_info, 'match_demonstrated': _fn_match_demonstrated, 'detect_far_items': _fn_detect_far_items, 'detect_near_items': _fn_detect_near_items, 'estimate_item_height': _fn_estimate_item_height}, 'actions': {'observe_demonstration': _fn_observe_demonstration, 'watch_demonstration': _fn_watch_demonstration, 'pick_item': _fn_pick_item, 'place_in_bin': _fn_place_in_bin, 'handover_item': _fn_handover_item, 'cross_place_item': _fn_cross_place_item}, 'values': _value_getters}


MODES = {'category_binning': _build_category_binning, 'boundary_recovery': _build_boundary_recovery, 'dense_packing': _build_dense_packing, 'slotted_case': _build_slotted_case, 'bin_disposal': _build_bin_disposal, 'scoop_transfer': _build_scoop_transfer, 'sequence_sorting': _build_sequence_sorting}
DEFAULT_MODE = None


def open_mode(mode, robo, emit, inputs):
    selected = DEFAULT_MODE if mode is None else mode
    if selected not in MODES:
        valid = ', '.join(sorted(MODES))
        raise ValueError(f'Unknown mode {selected!r}; choose one of: {valid}')
    return MODES[selected](robo, emit, inputs)
