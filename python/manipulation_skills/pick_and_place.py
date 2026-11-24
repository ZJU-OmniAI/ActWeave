# Copyright 2026 ActWeave Contributors.
# Portions adapted from PyRUA-Lean / PyRUA-RSI (Apache-2.0); see THIRD_PARTY_NOTICE
# and licenses/PyRUA-Lean.LICENSE.
"""Tabletop rigid-body grasping, stacking, covering, rim-vessel transfer, upright ordering, and open-vocabulary pickup."""

import heapq
import math
import re
import time

import cv2
import numpy as np
import scipy.ndimage as ndi
from ._common import wrap180


def _build_block_stacking(robo, emit, inputs):
    print = emit
    T0 = time.time()


    TZ = 0.765


    L, R = 'left', 'right'


    OPEN, CLOSE, KEEP = robo.OPEN, robo.CLOSE, robo.KEEP


    SIZES = (0.030, 0.035, 0.040)


    def f3(v):
        return '(' + ','.join('%.3f' % float(a) for a in v) + ')'


    def say(*a):
        print('[%3.0f] ' % (time.time() - T0) + ' '.join(str(v) for v in a))


    _ZX = [-0.45, -0.40, -0.35, -0.30, -0.25, -0.20, -0.15, -0.10, -0.05, 0.0, 0.05]


    _ZY = [-0.20, -0.15, -0.10, -0.05, 0.0]


    _ZT = [[.98, .98, .98, .98, .98, .98, .98, .97, .96, .94, .91],
           [.97, .98, .98, .98, .98, .98, .97, .96, .94, .92, .88],
           [.95, .96, .96, .96, .96, .96, .95, .94, .91, .88, .83],
           [.92, .93, .94, .94, .94, .93, .92, .90, .86, .82, .78],
           [.86, .88, .89, .89, .89, .88, .86, .83, .79, .77, .76]]


    def zmax(arm, x, y):
        if arm == R:
            x = -x
        x = min(max(x, _ZX[0]), _ZX[-1])
        y = min(max(y, _ZY[0]), _ZY[-1])
        i = max(0, min(len(_ZX) - 2, int(np.searchsorted(_ZX, x) - 1)))
        j = max(0, min(len(_ZY) - 2, int(np.searchsorted(_ZY, y) - 1)))
        tx = (x - _ZX[i]) / (_ZX[i + 1] - _ZX[i])
        ty = (y - _ZY[j]) / (_ZY[j + 1] - _ZY[j])
        a = _ZT[j][i] * (1 - tx) + _ZT[j][i + 1] * tx
        b = _ZT[j + 1][i] * (1 - tx) + _ZT[j + 1][i + 1] * tx
        return a * (1 - ty) + b * ty


    def arm_state(arm):
        st = robo.state()
        return st.left if arm == L else st.right


    def mv(xyz, arm, gripper=KEEP, pitch=None, yaw=None, path='auto', tag=''):
        r = robo.move_to([float(v) for v in xyz], arm=arm, gripper=gripper, pitch=pitch, yaw=yaw, path=path)
        if not r.reached:
            say('MISS', tag, arm[0], f3(xyz), '->', f3(r.final_xyz), 'd=%.3f st=%d' % (r.dist_to_target_m, r.steps_used),
                ('ik:' + r.ik_error[:40]) if r.ik_error else '', 'BLK' if r.blocked else '')
        return r


    def grip(arm, cmd, opening=None):
        if opening is None:
            return robo.set_gripper(arm, cmd)
        return robo.set_gripper(arm, cmd, opening=opening)


    def norm90(a):
        while a > 90.0:
            a -= 180.0
        while a <= -90.0:
            a += 180.0
        return a


    def ray_plane(ke, r, c, z):
        k, e = ke
        d = np.array([(c - k[0, 2]) / k[0, 0], -(r - k[1, 2]) / k[1, 1], -1.0])
        d = e[:3, :3] @ d
        o = e[:3, 3]
        t = (z - o[2]) / d[2]
        return o + t * d


    def project(ke, pts):
        k, e = ke
        loc = (np.asarray(pts, float) - e[:3, 3]) @ e[:3, :3]
        dep = -loc[:, 2]
        return np.stack([-k[1, 1] * loc[:, 1] / dep + k[1, 2], k[0, 0] * loc[:, 0] / dep + k[0, 2]], 1)


    def cube_sil(ke, x, y, s, zb=TZ):
        pts = [[x + dx * s / 2, y + dy * s / 2, zb + dz * s] for dx in (-1, 1) for dy in (-1, 1) for dz in (0, 1)]
        rc = project(ke, pts)
        hull = cv2.convexHull(rc[:, ::-1].astype(np.float32))
        area = float(cv2.contourArea(hull))
        return float(rc[:, 1].max() - rc[:, 1].min()), float(rc[:, 0].max() - rc[:, 0].min()), area


    PROMPTS = ['red cube', 'orange cube', 'yellow cube', 'green cube', 'blue cube', 'purple cube', 'pink cube',
               'white cube', 'small white block', 'gray cube', 'black cube', 'brown cube', 'wooden cube', 'beige cube',
               'cube', 'toy block']


    def sweep(ke, tag):
        out = []
        for p in PROMPTS:
            try:
                sg = robo.segment(p)
            except Exception as e:
                say('segment err', p, str(e)[:50])
                continue
            if not sg.found or sg.centroid is None or sg.box is None:
                continue
            r, c = sg.centroid
            try:
                b = [float(v) for v in np.asarray(sg.box, float).reshape(-1)[:4]]
            except Exception:
                continue
            wo, ho = b[2] - b[0], b[3] - b[1]
            best = None
            for s in SIZES:
                pnt = ray_plane(ke, r, c, TZ + 0.5 * s)
                w, h, a = cube_sil(ke, pnt[0], pnt[1], s)
                e = max(abs(wo - w) / w, abs(ho - h) / h)
                ea = abs(sg.area_px - a) / a
                q = e + 0.5 * ea
                if best is None or q < best[0]:
                    best = (q, s, float(pnt[0]), float(pnt[1]), e, ea)
            q, s, x, y, e, ea = best
            ok = e <= 0.30 and ea <= 0.5 and -0.50 <= x <= 0.50 and -0.30 <= y <= 0.05
            out.append({'p': p, 'x': x, 'y': y, 's': s, 'score': float(sg.score or 0), 'ok': ok, 'e': e, 'ea': ea,
                        'tag': tag, 'area': sg.area_px})
        say(tag, ' '.join('%s%s%s' % (h['p'].split()[0][:4], f3((h['x'], h['y'])), '' if h['ok'] else 'X(%.2f,%.2f)' % (h['e'], h['ea']))
                          for h in out))
        return out


    def cluster(hits):
        cl = []
        for h in sorted(hits, key=lambda h: -h['score']):
            if not h['ok']:
                continue
            for c in cl:
                if math.hypot(c['x0'] - h['x'], c['y0'] - h['y']) < 0.025:
                    c['hits'].append(h)
                    break
            else:
                cl.append({'x0': h['x'], 'y0': h['y'], 'hits': [h]})
        for c in cl:
            hs = c['hits']
            ws = sum(h['score'] for h in hs) or 1.0
            c['x'] = sum(h['x'] * h['score'] for h in hs) / ws
            c['y'] = sum(h['y'] * h['score'] for h in hs) / ws
            ps = []
            for h in sorted(hs, key=lambda h: -h['score']):
                if h['p'] not in ps:
                    ps.append(h['p'])
            c['prompts'] = ps
            c['n'] = len(ps)
            c['score'] = max(h['score'] for h in hs)
            c['s'] = float(np.median([h['s'] for h in hs]))
        cl.sort(key=lambda c: (-c['n'], -c['score']))
        return cl


    def wrist_fix(arm, c, x, y, size):
        cam = 'cam_%s_wrist' % arm
        for p in c['prompts'][:3]:
            try:
                s = robo.locate(p, camera=cam)
            except Exception as e:
                say('wrist err', str(e)[:40])
                continue
            if not s.found or s.center_xyz is None:
                continue
            d = math.hypot(s.center_xyz[0] - x, s.center_xyz[1] - y)
            lm, wm = s.length_m or 0, s.width_m or 0
            hm = s.height_m or 0
            cubeish = 0.018 <= wm and lm <= 0.055 and (s.views < 2 or 0.018 <= hm <= 0.055)
            if d < 0.035 and cubeish:
                gy = s.grasp_yaw
                say('wrist', p, f3(s.center_xyz[:2]), 'd=%.3f v%d h%.3f gy=%s' % (d, s.views, hm, None if gy is None else round(gy)))
                return s.center_xyz[0], s.center_xyz[1], gy, (hm if (s.views >= 2 and s.note is None) else None)
            say('wrist reject', p, f3(s.center_xyz[:2]), 'd=%.3f l%.3f w%.3f h%.3f' % (d, lm, wm, hm))
        return None


    def choose_yaw(gy, x, y, others):
        """Of the two closing directions across the faces, the one with the fewest close neighbours along it."""
        best = None
        for cand in (norm90(gy), norm90(gy + 90.0)):
            a = math.radians(cand)
            pen = 0.0
            for ox, oy in others:
                dx, dy = ox - x, oy - y
                d = math.hypot(dx, dy)
                if d < 1e-6 or d > 0.09:
                    continue
                along = abs(dx * math.cos(a) + dy * math.sin(a)) / d
                pen += along * (0.09 - d)
            q = pen + 0.0005 * abs(cand)
            if best is None or q < best[0]:
                best = (q, cand)
        return best[1]


    def pick(arm, c, size, others):
        x, y = c['x'], c['y']
        top = TZ + size
        zm = zmax(arm, x, y)
        # 90: straight down all the way; 91: hover at pitch 60 (for the wrist view), grasp straight down (the far

        mode = 90 if zm >= 0.87 else (91 if zm >= top + 0.012 else 60)
        ph = 90 if mode == 90 else 60
        pg = 60 if mode == 60 else 90
        opening = min(1.0, (size + 0.030 - 0.002) / 0.109)
        yaw = choose_yaw(0.0, x, y, others) if ph == 90 else 0.0
        grip(arm, OPEN, opening)
        hz = top + (0.075 if ph == 90 else 0.07)
        if ph == 90:
            hz = min(hz, zm - 0.004)
        r = mv([x, y, hz], arm, pitch=ph, yaw=yaw, tag='hover%d' % ph)
        if not r.reached and r.steps_used == 0 and ph == 90:
            ph, pg, yaw, mode = 60, 60, 0.0, 60
            hz = top + 0.07
            r = mv([x, y, hz], arm, pitch=ph, yaw=yaw, tag='hover60')
        if not r.reached and r.steps_used == 0:
            say('pick: no hover pose', f3((x, y)))
            return None
        wmax = size + 0.007
        for attempt in range(3):
            fx = wrist_fix(arm, c, x, y, size)
            yg = 0.0
            if fx is not None:
                x, y = fx[0], fx[1]
                if pg == 90:
                    yg = choose_yaw(fx[2] if fx[2] is not None else 0.0, x, y, others)
                if fx[3] is not None:
                    sw = min(SIZES, key=lambda s: abs(s - fx[3]))
                    if abs(sw - fx[3]) < 0.004:
                        wmax = max(size, sw) + 0.007
            elif pg == 90:
                yg = choose_yaw(0.0, x, y, others)
            gz = max(top - 0.016, TZ + 0.016 + (0.0 if pg == 90 else 0.002))
            tz = top + 0.03
            if pg == 90:
                tz = min(tz, zmax(arm, x, y) - 0.004)
            r = mv([x, y, tz], arm, pitch=pg, yaw=yg, path='line', tag='turn')
            r = mv([x, y, gz], arm, pitch=pg, yaw=yg, path='line', tag='descend')
            gzf = r.final_xyz[2]
            if r.steps_used == 0 or r.dist_to_target_m > 0.008:
                say('descend short', 'p%d d=%.3f' % (pg, r.dist_to_target_m))
                mv([x, y, max(tz, gzf + 0.02)], arm, pitch=pg, yaw=yg, path='line', tag='back')
                if pg == 90:
                    ph, pg, mode = 60, 60, 60
                    hz = top + 0.07
                    mv([x, y, hz], arm, pitch=60, yaw=0.0, tag='hover60b')
                continue
            g = grip(arm, CLOSE)
            w = g.width_m if g.width_m is not None else 0.0
            if g.holding and 0.022 <= w <= wmax:
                if mode == 91:
                    ly = y - 0.05
                    lz = min(top + 0.07, zmax(arm, x, ly) - 0.004)
                    mv([x, ly, lz], arm, gripper=CLOSE, pitch=90, yaw=yg, path='line', tag='lift-back')
                else:
                    lz = top + 0.07
                    if pg == 90:
                        lz = min(lz, zmax(arm, x, y) - 0.004)
                    mv([x, y, lz], arm, gripper=CLOSE, pitch=pg, yaw=yg, path='line', tag='lift')
                op = arm_state(arm).gripper
                say('picked', c['prompts'][0], f3((x, y, gzf)), 'mode%d p%d y%.0f w=%.3f open=%.2f' % (mode, pg, yg, w, op))
                if op < 0.08:
                    say('lost after lift')
                    return None
                return {'h_off': gzf - TZ, 'pitch': pg, 'yaw': yg, 'w': w}
            say('grasp fail holding=%s w=%.3f (try %d)' % (g.holding, w, attempt))
            grip(arm, OPEN, opening)
            mv([x, y, max(tz, gzf + 0.03)], arm, gripper=KEEP, pitch=pg, yaw=yg, path='line', tag='reup')
            if ph != pg:
                mv([x, y, hz], arm, gripper=KEEP, pitch=ph, yaw=0.0, path='line', tag='reup-h')
        return None


    def place(arm, tx, ty, support_top, g, size):
        pitch, yaw, h_off = g['pitch'], g['yaw'], g['h_off']
        pz = support_top + h_off - 0.003          # a light press: the held block rests on the support
        zt = max(0.87, pz + 0.035, TZ + size + h_off + 0.03)
        if pitch == 90:
            zt = min(zt, zmax(arm, tx, ty) - 0.004)
        r = mv([tx, ty, zt], arm, gripper=CLOSE, pitch=pitch, yaw=yaw, path='auto', tag='carry')
        r = mv([tx, ty, pz], arm, gripper=CLOSE, pitch=pitch, yaw=yaw, path='line', tag='lower')
        fin = r.final_xyz
        # open in two steps (fingers just clear of the block, then fully) so that a pad cannot drag it sideways
        grip(arm, OPEN, min(1.0, (size + 0.012 - 0.002) / 0.109))
        gg = grip(arm, OPEN)
        up = min(pz + 0.07, 0.935)
        if pitch == 90:
            up = min(up, zmax(arm, tx, ty) - 0.004)
        mv([fin[0], fin[1], up], arm, gripper=OPEN, path='line', tag='up')
        say('placed', f3(fin), 'target', f3((tx, ty, pz)), 'zt %.3f' % zt, 'BLK' if r.blocked else '', 'step', gg.step)
        return fin


    def step_aside(arm):
        st = arm_state(arm)
        x, y, z = st.tcp_pos
        dx = -0.12 if arm == L else 0.12
        mv([x + dx, y, z], arm, gripper=OPEN, path='line', tag='aside')


    GENERIC = ('cube', 'toy block')


    def measure(ke, c, zb, s, near, rad, tag):
        """xy of block `c` assumed to stand with its bottom at zb, from its own prompts: mask centroid ray cut at its
        mid-height plane, mask box / area checked against the cube's projected outline there."""
        ps = [p for p in c['prompts'] if p not in GENERIC][:4] or list(c['prompts'][:2])
        good, info = [], []
        for p in ps:
            try:
                sg = robo.segment(p)
            except Exception as e:
                continue
            if not sg.found or sg.centroid is None or sg.box is None:
                continue
            try:
                b = [float(v) for v in np.asarray(sg.box, float).reshape(-1)[:4]]
            except Exception:
                continue
            r, cc = sg.centroid[0] + 0.5, sg.centroid[1] + 0.5
            pnt = ray_plane(ke, r, cc, zb + 0.5 * s)
            w, h, a = cube_sil(ke, pnt[0], pnt[1], s, zb)
            e = max(abs((b[2] - b[0]) - w) / w, abs((b[3] - b[1]) - h) / h)
            ea = abs(sg.area_px - a) / a
            d = math.hypot(pnt[0] - near[0], pnt[1] - near[1])
            ok = e <= 0.35 and ea <= 0.6 and d <= rad
            info.append('%s%s%s' % (p.split()[0][:4], f3(pnt[:2]), '' if ok else 'X(%.2f,%.2f,%.3f)' % (e, ea, d)))
            if ok:
                good.append((float(pnt[0]), float(pnt[1])))
        say('meas', tag, 'zb%.3f' % zb, ' '.join(info))
        if not good:
            return None
        return float(np.median([g[0] for g in good])), float(np.median([g[1] for g in good]))
    _value_getters = {
        'table_z': (lambda: TZ),
        'block_sizes': (lambda: SIZES),
        'detection_prompts': (lambda: PROMPTS),
        'generic_prompts': (lambda: GENERIC),
        'start_time': (lambda: T0),
    }
    def workspace_info():
        """Return current nominal workspace geometry and live episode-local skill state."""
        return {k: g() for k, g in _value_getters.items()}
    _fn_scan_blocks = sweep
    _fn_scan_blocks.__name__ = 'scan_blocks'
    _fn_scan_blocks.__doc__ = 'Sweep head camera detections across candidate block classes.'
    _fn_cluster_blocks = cluster
    _fn_cluster_blocks.__name__ = 'cluster_blocks'
    _fn_cluster_blocks.__doc__ = 'Cluster multi-prompt block detections by tabletop XY proximity.'
    _fn_measure_block = measure
    _fn_measure_block.__name__ = 'measure_block'
    _fn_measure_block.__doc__ = 'Estimate block XY center on a given support height plane.'
    _fn_refine_block_wrist = wrist_fix
    _fn_refine_block_wrist.__name__ = 'refine_block_wrist'
    _fn_refine_block_wrist.__doc__ = "Refine block XY position from the arm's wrist camera."
    _fn_pick_block = pick
    _fn_pick_block.__name__ = 'pick_block'
    _fn_pick_block.__doc__ = 'Top-grasp a rigid block avoiding nearby neighbor collisions.'
    _fn_place_block = place
    _fn_place_block.__name__ = 'place_block'
    _fn_place_block.__doc__ = 'Carry a held block onto a target support top and release cleanly.'
    _fn_step_aside = step_aside
    _fn_step_aside.__name__ = 'step_aside'
    _fn_step_aside.__doc__ = 'Move an arm outward to clear the head camera field of view.'
    return {'queries': {'workspace_info': workspace_info, 'scan_blocks': _fn_scan_blocks, 'cluster_blocks': _fn_cluster_blocks, 'measure_block': _fn_measure_block, 'refine_block_wrist': _fn_refine_block_wrist}, 'actions': {'pick_block': _fn_pick_block, 'place_block': _fn_place_block, 'step_aside': _fn_step_aside}, 'values': _value_getters}


def _build_color_ordered_stacking(robo, emit, inputs):
    print = emit
    _bind_colored_cube_ORDER = inputs.get('color_order', [])
    ORDER = _bind_colored_cube_ORDER
    TABLE = 0.765


    EDGE = 0.035


    TOP1 = TABLE + EDGE


    NAMES = ['red', 'orange', 'yellow', 'green', 'cyan', 'blue']


    HUES = np.array([0.0, 43.0, 60.0, 120.0, 180.0, 240.0])


    STEP = [0]


    def P(*a):
        print(*a, flush=True)


    def r3(v):
        return [round(float(x), 3) for x in v]


    def cam(camera):
        m = robo.camera_meta(camera)
        return np.array(m['intrinsic_matrix'], float), np.array(m['extrinsic_matrix'], float)


    def to_plane(K, T, rows, cols, z0):
        rows = np.asarray(rows, float)
        cols = np.asarray(cols, float)
        d = np.stack([(cols - K[0, 2]) / K[0, 0], -(rows - K[1, 2]) / K[1, 1], -np.ones_like(rows)])
        d = T[:3, :3] @ d.reshape(3, -1)
        o = T[:3, 3][:, None]
        s = (z0 - o[2]) / d[2]
        return (o + s * d).T


    def project(K, T, xyz):
        pc = T[:3, :3].T @ (np.asarray(xyz, float) - T[:3, 3])
        if pc[2] >= -1e-6:
            return None
        return K[1, 2] - K[1, 1] * (pc[1] / -pc[2]), K[0, 2] + K[0, 0] * (pc[0] / -pc[2])


    def classify(img):
        a = img.astype(np.float32)
        R, G, B = a[..., 0], a[..., 1], a[..., 2]
        mx = a.max(-1)
        d = mx - a.min(-1)
        dd = np.maximum(d, 1e-3)
        h = np.where(mx == R, (60.0 * (G - B) / dd) % 360.0,
                     np.where(mx == G, 60.0 * (B - R) / dd + 120.0, 60.0 * (R - G) / dd + 240.0))
        diff = np.abs((h[..., None] - HUES + 180.0) % 360.0 - 180.0)
        idx = diff.argmin(-1)
        ok = (mx >= 185) & (diff.min(-1) < 22) & ((d >= 95) | ((idx == 4) & (d >= 45)))
        lab = np.full(mx.shape, -1, np.int16)
        lab[ok] = idx[ok]
        return lab


    def colour_blobs(img, name, min_px=12, lab=None):
        if lab is None:
            lab = classify(img)
        m = lab == NAMES.index(name)
        out = []
        if m.sum() < min_px:
            return out
        L, n = ndi.label(m, structure=np.ones((3, 3)))
        for j in range(1, n + 1):
            rr, cc = np.nonzero(L == j)
            if len(rr) >= min_px:
                out.append((len(rr), rr, cc))
        out.sort(key=lambda b: -b[0])
        return out


    def colour_at(img, rc, rad=3):
        r, c = int(rc[0]), int(rc[1])
        lab = classify(img[max(0, r - rad):r + rad + 1, max(0, c - rad):c + rad + 1])
        v = lab[lab >= 0]
        if len(v) == 0:
            return None
        return NAMES[int(np.bincount(v).argmax())]


    HEAD_Z = TOP1 - 0.004      # height at which a head blob's centroid ray is cut (top face, roughly)


    def head_find(names, level_z=None):
        """Largest blob of each colour in the head image -> (area, xy at the top-face height, rc)."""
        img = robo.image('cam_head')
        lab = classify(img)
        K, T = cam('cam_head')
        found = {}
        for n in names:
            best = None
            z0 = HEAD_Z if level_z is None else level_z.get(n, HEAD_Z)
            for area, rr, cc in colour_blobs(img, n, lab=lab):
                p = to_plane(K, T, [rr.mean()], [cc.mean()], z0)[0]
                if not (-0.6 < p[0] < 0.6 and -0.35 < p[1] < 0.15):
                    continue
                if best is None or area > best[0]:
                    best = (area, p[:2].copy(), (float(rr.mean()), float(cc.mean())))
            if best is not None:
                found[n] = best
        return found


    def mv(arm, xyz, grip=robo.KEEP, pitch=None, yaw=None, path='line', quiet=False):
        # roll 0 whenever the pitch is given: near pitch 90 the library splits a heading into yaw + roll, and a

        roll = 0.0 if pitch is not None else None
        m = robo.move_to([float(v) for v in xyz], arm=arm, gripper=grip, pitch=pitch, yaw=yaw, roll=roll, path=path)
        STEP[0] += int(m.steps_used or 0)
        if not quiet and ((not m.reached) or m.blocked or m.ik_error):
            P(f'  mv {arm} {r3(xyz)} p{pitch} y{yaw if yaw is None else round(yaw, 1)} {path}: ok={m.reached} '
              f'fin={r3(m.final_xyz)} blk={m.blocked} st={m.steps_used} ik={(m.ik_error or "")[:60]}')
        if m.truncated:
            raise RuntimeError('budget spent')
        return m


    def grip(arm, cmd, opening=None):
        g = robo.set_gripper(arm, cmd) if opening is None else robo.set_gripper(arm, cmd, opening=opening)
        if g.step is not None:
            STEP[0] = int(g.step)
        else:
            STEP[0] += int(g.steps_used or 0)
        return g


    def st(arm):
        s = robo.state()
        return s.left if arm == 'left' else s.right


    def norm45(y):
        y = float(y)
        while y > 45:
            y -= 90
        while y <= -45:
            y += 90
        return y


    HOVER_TOL = 0.02      # a hover only has to give the wrist camera its view


    DESC_TOL = 0.006      # a descent must end within 6 mm of the grasp point, else no close


    def off(m):
        return 9.9 if m is None or m.dist_to_target_m is None else float(m.dist_to_target_m)


    def hover(arm, xy, zs, gcmd, yaw, pitches=(90,)):
        """Go above xy (pointing down, or tilted); accept a pose only within HOVER_TOL of the command
        (the library otherwise takes the closest pose within 2 cm).  Returns (Move, z, pitch)."""
        best = None
        for p in pitches:
            for z in zs:
                m = mv(arm, [xy[0], xy[1], z], gcmd, p, yaw, path='auto', quiet=True)
                if m.steps_used and m.steps_used > 0:
                    if off(m) <= HOVER_TOL:
                        return m, z, p
                    P(f'  hover {arm} {r3(xy)} z{z} p{p}: off {off(m):.3f}, fin={r3(m.final_xyz)} blk={m.blocked}')
                    if best is None or off(m) < off(best[0]):
                        best = (m, z, p)
        if best is not None:
            m, z, p = best
            m = mv(arm, [xy[0], xy[1], z], gcmd, p, yaw, path='auto', quiet=True)
            P(f'  hover {arm}: fall back to z{z} p{p} off {off(m):.3f}')
            return m, z, p
        P(f'  hover {arm} {r3(xy)}: out of reach')
        return None, None, None


    def carry(arm, xyz, pitch=None):
        """Move a held block to xyz on a line, trying the equivalent yaws (cube: every 90 deg)."""
        y0 = st(arm).yaw
        opts = [y0, y0 - 90, y0 + 90, y0 + 180]
        for path in ('line', 'auto'):
            for yv in opts:
                m = mv(arm, xyz, robo.CLOSE, pitch, wrap180(yv), path=path, quiet=True)
                if m.steps_used and m.steps_used > 0:
                    if not m.reached:
                        m2 = mv(arm, xyz, robo.CLOSE, pitch, wrap180(yv), path='line', quiet=True)
                        if not m2.reached:
                            P(f'  carry {arm} {r3(xyz)} y{wrap180(yv):.0f} {path}: not reached fin={r3(m2.final_xyz)}')
                            return m2
                        return m2
                    return m
        P(f'  carry {arm} {r3(xyz)}: out of reach')
        return None


    def refine(arm, name, guess):
        """Measure the block of colour `name` near `guess` from the arm's wrist camera."""
        wc = f'cam_{arm}_wrist'
        img = robo.image(wc)
        K, T = cam(wc)
        pr = project(K, T, [guess[0], guess[1], TOP1])
        myb = None
        blobs = colour_blobs(img, name, min_px=40)
        if blobs:
            def dist(b):
                if pr is None:
                    return 0.0
                return float(np.hypot(b[1].mean() - pr[0], b[2].mean() - pr[1]))
            cand = [b for b in blobs if dist(b) < 160]
            if cand:
                myb = max(cand, key=lambda b: b[0] - 3 * dist(b))
        for prompt in (f'the {name} block', f'the {name} cube', f'{name} cube'):
            s = robo.locate(prompt, camera=wc)
            if not (s.found and s.center_xyz is not None):
                continue
            cxy = np.array(s.center_xyz[:2])
            dg = float(np.hypot(*(cxy - guess)))
            col = colour_at(img, s.centroid) if s.centroid is not None else None
            dpx = None
            if myb is not None and s.centroid is not None:
                dpx = float(np.hypot(s.centroid[0] - myb[1].mean(), s.centroid[1] - myb[2].mean()))
            good = dg < 0.04 and col == name and (dpx is None or dpx < 45)
            P(f'  locate {arm} "{prompt}": c={r3(cxy)} gy={s.grasp_yaw} v={s.views} sc={s.score:.2f} '
              f'col={col} dg={dg:.3f} dpx={dpx if dpx is None else round(dpx)} -> {"ok" if good else "no"}')
            if good:
                return cxy, norm45(s.grasp_yaw), 'locate'
        if myb is not None:
            pts = to_plane(K, T, myb[1], myb[2], TOP1)[:, :2]
            ctr = pts.mean(axis=0)
            if float(np.hypot(*(ctr - guess))) < 0.05:
                P(f'  own wrist blob {name}: c={r3(ctr)} px={myb[0]}')
                return ctr, None, 'own'
        P(f'  refine {name}: nothing, keep guess {r3(guess)}')
        return np.array(guess, float), None, 'guess'


    HALF_DIAG = 0.0175 * 1.4143


    def finger_clearance(p, yaw, opening, others):
        """Smallest gap between the open fingers (pointing down at p, closing along yaw) and the
        footprints of the other blocks (discs of the cube's half-diagonal)."""
        u = np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw))])
        v = np.array([-u[1], u[0]])
        inner = 0.001 + 0.0545 * opening
        best = 9.9
        for q in others:
            dq = np.asarray(q, float) - p
            a, b = float(dq @ u), float(dq @ v)
            for s in (1.0, -1.0):
                ac = s * (inner + 0.006)
                da = max(0.0, abs(a - ac) - 0.006)
                db = max(0.0, abs(b) - 0.02)
                best = min(best, math.hypot(da, db) - HALF_DIAG)
        return best


    def grasp_choice(p, gy, others):
        """(yaw, opening): the face pair and the widest opening with the open fingers clear of others."""
        cands = []
        for k, yaw in enumerate((gy, gy + 90 if gy <= 0 else gy - 90)):
            for o in (1.0, 0.75, 0.6, 0.5):
                c = finger_clearance(p, yaw, o, others)
                cands.append((c >= 0.010, o, c, -k, yaw))
        ok = [c for c in cands if c[0]]
        if ok:
            best = max(ok, key=lambda c: (c[1], c[3], c[2]))
        else:
            best = max(cands, key=lambda c: c[2])
        return best[4], best[1], best[2]


    GRASP_Z = TOP1 - 0.017


    HOVER_ZS = (0.88, 0.86, 0.84)


    def pick(arm, name, guess, others):
        """Top grasp of the block near guess. Returns (xy, pitch, grasp height above its bottom)."""
        m, hz, hp = hover(arm, guess, HOVER_ZS, robo.OPEN, 0.0, pitches=(90, 75, 60))
        if m is None:
            raise RuntimeError(f'cannot reach above {name}')
        xy, gy, how = refine(arm, name, guess)
        lower = [p for p in (75, 60) if p < hp]
        tries = 0
        while tries < 3:
            g0 = gy if gy is not None else 0.0
            yaw, opening, clr = grasp_choice(xy, g0, others)
            if opening < 0.99 or clr < 0.01:
                P(f'  grasp choice {name}: yaw {yaw:.1f} opening {opening} clearance {clr:.3f}')
            if opening < 0.99:
                grip(arm, robo.OPEN, opening=opening)
            m1 = mv(arm, [xy[0], xy[1], hz], robo.KEEP, hp, yaw, path='line')
            if m1.steps_used == 0 and m1.ik_error:
                for alt in (yaw + 90, yaw - 90, yaw + 180):
                    m1b = mv(arm, [xy[0], xy[1], hz], robo.KEEP, hp, wrap180(alt), path='line')
                    if m1b.steps_used:
                        m1, yaw = m1b, wrap180(alt)
                        break
            gz = max(GRASP_Z, TABLE + 0.016) if hp >= 89 else max(GRASP_Z, TABLE + 0.021)
            m2 = mv(arm, [xy[0], xy[1], gz], robo.KEEP, hp, yaw, path='line')
            if off(m2) > DESC_TOL and lower:
                P(f'  {name}: descent off {off(m2):.3f} fin={r3(m2.final_xyz)}, back up, try pitch {lower[0]}')
                mv(arm, [xy[0], xy[1], hz], robo.KEEP, path='line')
                hp = lower.pop(0)
                continue
            g = grip(arm, robo.CLOSE)
            tries += 1
            P(f' pick {name} {arm} at {r3(xy)} p{hp} yaw {yaw:.1f} op {opening} ({how}): z={m2.final_xyz[2]:.4f} '
              f'off={off(m2):.3f} hold={g.holding} w={g.width_m} step={STEP[0]}')
            if g.holding and g.width_m is not None and 0.026 < g.width_m < 0.044:
                zg = float(m2.final_xyz[2])
                mv(arm, [xy[0], xy[1], hz], robo.CLOSE, path='line')
                if st(arm).gripper > 0.12:
                    return xy, hp, zg - TABLE
                P(f'  {name} slipped out on the lift')
            grip(arm, robo.OPEN)
            mv(arm, [xy[0], xy[1], hz], robo.OPEN, path='line')
            xy, gy2, how = refine(arm, name, xy)
            gy = gy2 if gy2 is not None else norm45(g0 + 45)
        raise RuntimeError(f'could not grasp {name}')


    def place(arm, xy, support_top, goff, pitch):
        """Lower the held block onto a support whose top is at support_top, at xy; release; lift."""
        cz = max(support_top + goff + 0.045, 0.86)
        m = carry(arm, [xy[0], xy[1], cz], pitch)
        if m is None or m.dist_to_target_m > 0.01:
            raise RuntimeError('could not carry the block over the stack')
        tz = support_top + goff + 0.004
        m = mv(arm, [xy[0], xy[1], tz], robo.CLOSE, path='line')
        P(f' place {arm} at {r3(xy)} tz={tz:.4f} fin={r3(m.final_xyz)} blk={m.blocked} step={STEP[0]}')
        grip(arm, robo.OPEN)
        mv(arm, [xy[0], xy[1], tz + 0.05], robo.OPEN, path='line')
        return np.array(m.final_xyz[:2], float)


    at_home = {'left': True, 'right': True}


    def detect_all():
        seen = head_find(ORDER)
        missing = [n for n in ORDER if n not in seen or seen[n][0] < 60]
        if missing:
            P('hidden/small:', missing, {n: seen[n][0] for n in seen})
            for a, x in (('left', -0.30), ('right', 0.30)):
                mv(a, [x, -0.33, 0.95], robo.OPEN, 90, 0, path='auto')
                at_home[a] = False
            seen2 = head_find(ORDER)
            for n in ORDER:
                if n in seen2 and (n not in seen or seen2[n][0] > seen[n][0]):
                    seen[n] = seen2[n]
        return seen
    _value_getters = {
        'table_z': (lambda: TABLE),
        'block_edge': (lambda: EDGE),
        'color_names': (lambda: NAMES),
        'color_hues': (lambda: HUES),
        'grasp_z': (lambda: GRASP_Z),
        'hover_heights': (lambda: HOVER_ZS),
    }
    def workspace_info():
        """Return current nominal workspace geometry and live episode-local skill state."""
        return {k: g() for k, g in _value_getters.items()}
    _fn_find_colored_blocks = head_find
    _fn_find_colored_blocks.__name__ = 'find_colored_blocks'
    _fn_find_colored_blocks.__doc__ = 'Detect largest color blobs on a tabletop plane in the head view.'
    _fn_refine_colored_block = refine
    _fn_refine_colored_block.__name__ = 'refine_colored_block'
    _fn_refine_colored_block.__doc__ = "Refine a colored block's XY center using the wrist camera."
    _fn_pick_colored_block = pick
    _fn_pick_colored_block.__name__ = 'pick_colored_block'
    _fn_pick_colored_block.__doc__ = 'Top-grasp a colored block near a guessed XY avoiding neighbors.'
    _fn_place_colored_block = place
    _fn_place_colored_block.__name__ = 'place_colored_block'
    _fn_place_colored_block.__doc__ = 'Lower a held colored block onto a support top, release, and lift.'
    _fn_detect_all_colored = detect_all
    _fn_detect_all_colored.__name__ = 'detect_all_colored'
    _fn_detect_all_colored.__doc__ = 'Detect all ordered colored blocks, moving arms aside if occluded.'
    return {'queries': {'workspace_info': workspace_info, 'find_colored_blocks': _fn_find_colored_blocks, 'refine_colored_block': _fn_refine_colored_block}, 'actions': {'pick_colored_block': _fn_pick_colored_block, 'place_colored_block': _fn_place_colored_block, 'detect_all_colored': _fn_detect_all_colored}, 'values': _value_getters}


def _build_shell_covering(robo, emit, inputs):
    print = emit
    T0 = time.time()


    TABLE = 0.765


    GRASP_Z = TABLE + 0.038     # grasp point on a cup standing rim-down on the table (cup ~6.8 cm tall)


    CARRY_Z = 0.875             # grasp point while carrying: cup rim ~3 cm above the 2.5 cm blocks


    HOVER_Z = 0.902


    PLACE_Z = TABLE + 0.040


    USED = [0]


    COLOURS = ('red', 'green', 'blue')


    def P(*a):
        print('[%4.0fs %3d]' % (time.time() - T0, USED[0]), *a)


    def r3(v):
        return [round(float(x), 4) for x in v]


    def mv(xyz, arm, **kw):
        m = robo.move_to([float(v) for v in xyz], arm=arm, **kw)
        USED[0] += m.steps_used
        if m.steps_used == 0 and m.ik_error and kw.get('path') == 'line':
            kw2 = dict(kw)
            kw2['path'] = 'auto'
            P('line refused (%s); auto' % m.ik_error[:80])
            m = robo.move_to([float(v) for v in xyz], arm=arm, **kw2)
            USED[0] += m.steps_used
        if not m.reached:
            P('MOVE', arm, r3(xyz), '->', r3(m.final_xyz), 'blocked', m.blocked, 'ik', (m.ik_error or '')[:80],
              'note', (m.note or '')[:60])
        return m


    def grip(arm, cmd, **kw):
        g = robo.set_gripper(arm, cmd, **kw)
        USED[0] += g.steps_used
        return g


    HOME0 = {}


    s0 = robo.state(0)


    for a in ('left', 'right'):
        HOME0[a] = np.array(s0.arm(a).tcp_pos)


    def at_home(arm):
        s = robo.state()
        return float(np.linalg.norm(np.array(s.arm(arm).tcp_pos) - HOME0[arm])) < 0.03


    def go_home(arm):
        for _ in range(3):
            h = robo.home(arm)
            USED[0] += h.steps_used
            if h.reached:
                return True
        P('home', arm, 'not reached', round(h.max_joint_error_rad, 3))
        return False


    def view(camera='cam_head'):
        m = robo.camera_meta(camera)
        k = np.array(m['intrinsic_matrix'], dtype=float)
        e = np.array(m['extrinsic_matrix'], dtype=float)
        return k, e


    def ray_plane(row, col, z, camera='cam_head'):
        k, e = view(camera)
        fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
        d = np.array([(col - cx) / fx, -(row - cy) / fy, -1.0]) @ e[:3, :3].T
        o = e[:3, 3]
        if d[2] > -1e-6:
            return None
        t = (z - o[2]) / d[2]
        return o + d * t


    def hsv_masks(img):
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        h = hsv[..., 0].astype(int)
        s = hsv[..., 1].astype(int)
        v = hsv[..., 2].astype(int)
        sat = (s > 80) & (v > 40)
        return {
            'red': sat & ((h <= 8) | (h >= 170)),
            'yellow': sat & (h >= 18) & (h <= 36),
            'green': sat & (h >= 42) & (h <= 90),
            'blue': sat & (h >= 98) & (h <= 135),
        }


    def patch_colour(img, rc, r=4):
        row, col = int(rc[0]), int(rc[1])
        p = img[max(0, row - r):row + r + 1, max(0, col - r):col + r + 1]
        ms = hsv_masks(p)
        counts = {c: int(ms[c].sum()) for c in ms}
        best = max(counts, key=counts.get)
        if counts[best] < 5:
            best = None
        counts['rgb'] = [int(v) for v in np.median(p.reshape(-1, 3), axis=0)]
        return best, counts


    def blobs(mask, amin=40, amax=4000):
        n, lab, stats, cents = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
        out = []
        for i in range(1, n):
            a = int(stats[i, cv2.CC_STAT_AREA])
            if amin <= a <= amax:
                out.append((a, float(cents[i, 1]), float(cents[i, 0])))  # area, row, col
        out.sort(reverse=True)
        return out


    def loc(prompt, camera='cam_head'):
        try:
            s = robo.locate(prompt, camera)
        except Exception as exc:  # ToolError
            P('locate error', prompt, str(exc)[:80])
            return None
        if not s.found:
            return None
        return s


    IMG0 = robo.image('cam_head')


    M0 = hsv_masks(IMG0)


    def find_blocks():
        """colour -> dict(xyz, rc) for the three blocks, measured in the head image."""
        sam = {}
        for c in COLOURS:
            best = None
            for p in (c + ' block', c + ' cube'):
                s = loc(p)
                if s is None or s.centroid is None:
                    continue
                pc, counts = patch_colour(IMG0, s.centroid)
                P('sam', p, 'xyz', r3(s.center_xyz) if s.center_xyz else None, 'rc', s.centroid, 'score', round(s.score, 2),
                  'views', s.views, 'pix', pc, counts)
                if pc == c and s.center_xyz is not None:
                    best = s
                    break
                if best is None:
                    best = s
            if best is not None:
                sam[c] = best
        # colour blobs in the head image (block-sized, saturated)
        blob = {}
        for c in COLOURS:
            bl = [b for b in blobs(M0[c], 60, 900)]
            if bl:
                a, row, col = bl[0]
                blob[c] = (row, col, a)
        P('blobs', {c: (round(v[0]), round(v[1]), v[2]) for c, v in blob.items()})
        out = {}
        for c in COLOURS:
            s = sam.get(c)
            ok = False
            if s is not None and s.center_xyz is not None:
                pc, _ = patch_colour(IMG0, s.centroid)
                ok = (pc == c) or (pc is None)
                if not ok and c in blob:
                    # the mask is far from this colour's blob: not this block
                    ok = math.hypot(s.centroid[0] - blob[c][0], s.centroid[1] - blob[c][1]) < 12
            if ok:
                xyz = np.array(s.center_xyz, dtype=float)
                out[c] = dict(xyz=xyz, rc=(float(s.centroid[0]), float(s.centroid[1])), src='sam')
            elif c in blob:
                row, col, a = blob[c]
                xyz = ray_plane(row, col, TABLE + 0.0125)
                out[c] = dict(xyz=np.array(xyz), rc=(row, col), src='blob')
        for c, d in out.items():
            # the block's xy from the ray through its image centre at half the block height (2.5 cm cubes)
            q = ray_plane(d['rc'][0], d['rc'][1], TABLE + 0.0125)
            P('block', c, d['src'], 'xyz', r3(d['xyz']), 'ray', r3(q) if q is not None else None)
        return out


    def find_cups(blocks):
        """list of cup centres (xy) seen in the head image."""
        found = []
        for p in ('left yellow cup', 'middle yellow cup', 'right yellow cup', 'yellow cup', 'upside-down yellow cup'):
            s = loc(p)
            if s is None or s.center_xyz is None:
                continue
            xy = np.array(s.center_xyz[:2], dtype=float)
            P('cup sam', p, r3(xy), 'top', s.top_z, 'views', s.views, 'score', round(s.score, 2))
            if any(np.linalg.norm(xy - f['xy']) < 0.04 for f in found):
                continue
            found.append(dict(xy=xy, prompt=p))
        return found


    def refine_cup(est, prompts, radius=0.03):
        """re-locate a cup near est (xy) from the head camera; the closest reading within radius."""
        best = None
        for p in prompts:
            s = loc(p)
            if s is None or s.center_xyz is None:
                continue
            xy = np.array(s.center_xyz[:2], dtype=float)
            d = float(np.linalg.norm(xy - est))
            if d < radius and (best is None or d < best[0]):
                best = (d, xy, s.views, p)
        if best is None:
            P('refine: none near', r3(est))
            return np.array(est, dtype=float)
        P('refine', best[3], r3(best[1]), 'd', round(best[0], 4), 'views', best[2])
        return best[1]


    def pick_and_place(arm, src, dst, prompts, label):
        """take the cup at src (xy) and put it down at dst (xy). Returns True on a release at dst."""
        other = 'right' if arm == 'left' else 'left'
        if not at_home(other):
            go_home(other)
        grip(arm, robo.OPEN)
        m = mv([src[0], src[1], HOVER_Z], arm, pitch=90, yaw=0, gripper=robo.OPEN)
        xy = refine_cup(np.array(src, dtype=float), prompts)
        for attempt in range(3):
            z = GRASP_Z + 0.006 * attempt
            mv([xy[0], xy[1], z + 0.03], arm, pitch=90, yaw=0, gripper=robo.OPEN, path='line')
            mv([xy[0], xy[1], z], arm, pitch=90, yaw=0, gripper=robo.OPEN, path='line')
            g = grip(arm, robo.CLOSE)
            P(label, 'grasp', attempt, 'holding', g.holding, 'width', g.width_m)
            if g.holding and g.width_m is not None and 0.045 < g.width_m < 0.085:
                break
            grip(arm, robo.OPEN)
            mv([xy[0], xy[1], HOVER_Z], arm, path='line')
            xy = refine_cup(xy, prompts, radius=0.05)
        else:
            P(label, 'GRASP FAILED')
            return False
        mv([xy[0], xy[1], CARRY_Z], arm, gripper=robo.CLOSE, path='line')
        mv([dst[0], dst[1], CARRY_Z], arm, gripper=robo.CLOSE, path='line')
        m = mv([dst[0], dst[1], PLACE_Z], arm, gripper=robo.CLOSE, path='line')
        P(label, 'lowered to', r3(m.final_xyz))
        grip(arm, robo.OPEN)
        mv([dst[0], dst[1], HOVER_Z], arm, gripper=robo.OPEN, path='line')
        return True
    _value_getters = {
        'table_z': (lambda: TABLE),
        'grasp_z': (lambda: GRASP_Z),
        'carry_z': (lambda: CARRY_Z),
        'hover_z': (lambda: HOVER_Z),
        'place_z': (lambda: PLACE_Z),
        'color_names': (lambda: COLOURS),
        'step_count': (lambda: USED),
    }
    def workspace_info():
        """Return current nominal workspace geometry and live episode-local skill state."""
        return {k: g() for k, g in _value_getters.items()}
    _fn_detect_base_blocks = find_blocks
    _fn_detect_base_blocks.__name__ = 'detect_base_blocks'
    _fn_detect_base_blocks.__doc__ = 'Locate colored target blocks on the tabletop from the head view.'
    _fn_detect_covers = find_cups
    _fn_detect_covers.__name__ = 'detect_covers'
    _fn_detect_covers.__doc__ = 'Locate hollow cover shells on the tabletop excluding target block centers.'
    _fn_refine_cover = refine_cup
    _fn_refine_cover.__name__ = 'refine_cover'
    _fn_refine_cover.__doc__ = 'Re-locate a cover shell near an estimated XY position.'
    _fn_pick_and_place_cover = pick_and_place
    _fn_pick_and_place_cover.__name__ = 'pick_and_place_cover'
    _fn_pick_and_place_cover.__doc__ = 'Pick a cover shell at src XY and lower it centered over dst XY.'
    return {'queries': {'workspace_info': workspace_info, 'detect_base_blocks': _fn_detect_base_blocks, 'detect_covers': _fn_detect_covers, 'refine_cover': _fn_refine_cover}, 'actions': {'pick_and_place_cover': _fn_pick_and_place_cover}, 'values': _value_getters}


def _build_structural_stacking(robo, emit, inputs):
    print = emit
    T0 = time.time()


    TZ = 0.765            # table top


    HP = 0.038            # pillar height


    SPLIT_AREA = 1250     # a head-image pillar blob is 680-920 px; two merged ~1550-1650, with a gripper ~2200


    L, R = 'left', 'right'


    OPEN, CLOSE, KEEP = robo.OPEN, robo.CLOSE, robo.KEEP


    STEP = [0]


    def f3(v):
        return '(' + ','.join('%.3f' % float(a) for a in v) + ')'


    def say(*a):
        print('[%3.0fs s%d] ' % (time.time() - T0, STEP[0]) + ' '.join(str(v) for v in a))


    _ZX = [-0.45, -0.40, -0.35, -0.30, -0.25, -0.20, -0.15, -0.10, -0.05, 0.0, 0.05]


    _ZY = [-0.20, -0.15, -0.10, -0.05, 0.0]


    _ZT = [[.98, .98, .98, .98, .98, .98, .98, .97, .96, .94, .91],
           [.97, .98, .98, .98, .98, .98, .97, .96, .94, .92, .88],
           [.95, .96, .96, .96, .96, .96, .95, .94, .91, .88, .83],
           [.92, .93, .94, .94, .94, .93, .92, .90, .86, .82, .78],
           [.86, .88, .89, .89, .89, .88, .86, .83, .79, .77, .76]]


    def zmax(arm, x, y):
        """Highest grasp point the arm reaches pointing straight down at (x, y) (left-arm table, mirrored)."""
        if arm == R:
            x = -x
        x = min(max(x, _ZX[0]), _ZX[-1])
        y = min(max(y, _ZY[0]), _ZY[-1])
        i = max(0, min(len(_ZX) - 2, int(np.searchsorted(_ZX, x) - 1)))
        j = max(0, min(len(_ZY) - 2, int(np.searchsorted(_ZY, y) - 1)))
        tx = (x - _ZX[i]) / (_ZX[i + 1] - _ZX[i])
        ty = (y - _ZY[j]) / (_ZY[j + 1] - _ZY[j])
        a = _ZT[j][i] * (1 - tx) + _ZT[j][i + 1] * tx
        b = _ZT[j + 1][i] * (1 - tx) + _ZT[j + 1][i + 1] * tx
        return a * (1 - ty) + b * ty


    def arm_state(arm):
        st = robo.state()
        return st.left if arm == L else st.right


    def near_yaw(target, arm):
        """The yaw equivalent to `target` for pointing-down fingers (mod 180) closest to the current one."""
        cur = arm_state(arm).yaw
        best = None
        for k in range(-3, 4):
            c = target + 180.0 * k
            if -179.0 <= c <= 179.0 and (best is None or abs(c - cur) < abs(best - cur)):
                best = c
        return best


    def mv(xyz, arm, gripper=KEEP, pitch=None, yaw=None, path='auto', tag=''):
        r = robo.move_to([float(v) for v in xyz], arm=arm, gripper=gripper, pitch=pitch, yaw=yaw, path=path)
        STEP[0] += r.steps_used
        if not r.reached:
            say('MISS', tag, arm, f3(xyz), '->', f3(r.final_xyz), 'd=%.3f' % r.dist_to_target_m,
                'ik=%s' % (r.ik_error[:70] if r.ik_error else None), 'blk' if r.blocked else '')
        return r


    def grip(arm, cmd, opening=None):
        if opening is None:
            g = robo.set_gripper(arm, cmd)
        else:
            g = robo.set_gripper(arm, cmd, opening=opening)
        STEP[0] += g.steps_used
        if g.step is not None:
            STEP[0] = g.step
        return g


    def mv_down(xyz, arm, gripper=KEEP, yaw=None, path='auto', tag='', floor=0.80):
        """Pointing straight down to about xyz; if out of reach, try lower (not below floor)."""
        x, y, z = xyz
        z = min(z, zmax(arm, x, y) - 0.005)
        tries = [z] + [z - dz for dz in (0.015, 0.03, 0.045) if z - dz >= floor]
        r = None
        for zz in tries:
            r = mv([x, y, zz], arm, gripper=gripper, pitch=90, yaw=yaw, path=path, tag=tag)
            if r.reached or r.steps_used > 0:
                return r
        return r


    def mv_exact(xyz, arm, gripper=KEEP, yaw=None, path='line', tag=''):
        """Pointing down to exactly xyz; if out of reach, tilt (pitch 82, 75)."""
        r = None
        for p in (90, 82, 75):
            r = mv(xyz, arm, gripper=gripper, pitch=p, yaw=yaw, path=path, tag=tag)
            if r.reached or r.steps_used > 0:
                return r
        return r


    def home_arm(arm):
        h = None
        for _ in range(3):
            h = robo.home(arm)
            STEP[0] += h.steps_used
            if h.reached:
                return h
        say('HOME not reached', arm, '%.3f' % h.max_joint_error_rad)
        return h


    def cam_KE(cam):
        m = robo.camera_meta(cam)
        return np.array(m['intrinsic_matrix'], float), np.array(m['extrinsic_matrix'], float)


    def pix_to_z(KE, row, col, z):
        K, E = KE
        d = np.array([(col - K[0, 2]) / K[0, 0], -(row - K[1, 2]) / K[1, 1], -1.0])
        d = E[:3, :3] @ d
        o = E[:3, 3]
        s = (z - o[2]) / d[2]
        return o + s * d


    def white_blobs(exclude=()):
        """White pillars in the head image: neutral bright blobs, centroid on the plane 2 cm above the table."""
        img = robo.image('cam_head').astype(int)
        mn = img.min(axis=2)
        mx = img.max(axis=2)
        m = ((mn > 135) & (mx - mn < 24)).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, stats, cents = cv2.connectedComponentsWithStats(m, 8)
        KE = cam_KE('cam_head')
        out = []
        for i in range(1, n):
            a = int(stats[i, 4])
            if a < 120 or a > 2600:
                continue
            parts = [(float(cents[i, 1]), float(cents[i, 0]), a, False)]
            if a > SPLIT_AREA:
                # two pillars side by side, or a pillar merged with the gripper at home: split in two
                ys, xs = np.nonzero(lab == i)
                pts = np.stack([ys, xs], axis=1).astype(np.float32)
                crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
                _, lb, cc = cv2.kmeans(pts, 2, None, crit, 3, cv2.KMEANS_PP_CENTERS)
                lb = lb.ravel()
                parts = []
                for k in range(2):
                    sel = pts[lb == k]
                    if len(sel) < 100:
                        continue
                    parts.append((float(sel[:, 0].mean()), float(sel[:, 1].mean()), int(len(sel)), True))
            for r, c, aa, sp in parts:
                p = pix_to_z(KE, r, c, TZ + 0.02)
                x, y = float(p[0]), float(p[1])
                if not (0.12 <= abs(x) <= 0.49 and -0.26 <= y <= 0.06):
                    continue
                if any(math.hypot(x - ex, y - ey) < 0.05 for ex, ey in exclude):
                    continue
                out.append({'x': x, 'y': y, 'area': aa, 'rc': (int(r), int(c)), 'split': sp, 'big': a})
        out.sort(key=lambda b: -b['area'])
        merged = []
        for b in out:
            if all(math.hypot(b['x'] - o['x'], b['y'] - o['y']) > 0.035 for o in merged):
                merged.append(b)
        return merged


    def loc(prompt, cam='cam_head'):
        try:
            s = robo.locate(prompt, camera=cam)
        except Exception as e:
            say('locate error', prompt, cam, str(e)[:80])
            return None
        if not s.found or s.center_xyz is None:
            return None
        return s


    def ang_diff(a, b, period=180.0):
        d = (a - b + period / 2.0) % period - period / 2.0
        return abs(d)


    def side_ok(s, zhi):
        if s is None:
            return False
        x, y, z = s.center_xyz
        return 0.25 <= abs(x) <= 0.51 and -0.25 <= y <= 0.05 and z < zhi


    def find_side_obj(prompt, zhi, kind):
        """Head-camera reading; if it is not a plausible start position (hidden under a gripper at home),
        look with each wrist camera from above that side, then home the arm."""
        s = loc(prompt)
        if side_ok(s, zhi):
            return s
        say(kind, 'head reading implausible', None if s is None else f3(s.center_xyz),
            None if s is None else s.note)
        for arm in (L, R):
            sgn = -1.0 if arm == L else 1.0
            mv([sgn * 0.37, -0.12, 0.88], arm, pitch=60, tag=kind + '-look')
            best = None
            for cam in ('cam_%s_wrist' % arm, 'cam_head'):
                t = loc(prompt, cam)
                if side_ok(t, zhi) and (t.center_xyz[0] < 0) == (arm == L):
                    best = t
                    break
            home_arm(arm)
            if best is not None:
                # measured again from the head with the arm home: keep the wrist reading's place
                say(kind, 'found by the', arm, 'look', f3(best.center_xyz), best.camera)
                return best
        return None


    def grasp(arm, x, y, top, yaw, prompt, gz, kind, lift_to, opening=None, width_ok=(0.02, 0.105),
              yaw_prior=None, yaw_tol=35.0, refine=True, max_shift=0.04, need_wrist=False, accept=None):
        """Top grasp: open, above at top+7.5cm, re-locate from the wrist camera, descend, close, lift.
        Returns the grasp (x, y, yaw, width, gz) or None."""
        grip(arm, OPEN, opening)
        yaw = near_yaw(yaw, arm)
        r = mv_down([x, y, top + 0.075], arm, yaw=yaw, tag=kind + '-above')
        if r is None or (not r.reached and r.steps_used == 0):
            return None
        if refine:
            s = loc(prompt, 'cam_%s_wrist' % arm)
            if s is not None:
                cx, cy = s.center_xyz[0], s.center_xyz[1]
                d = math.hypot(cx - x, cy - y)
                okpos = d < max_shift and (accept is None or accept(cx, cy))
                if okpos:
                    x, y = cx, cy
                    gy = s.grasp_yaw
                    if gy is not None and (yaw_prior is None or ang_diff(gy, yaw_prior) <= yaw_tol):
                        yaw = gy
                    say(kind, 'wrist', f3((cx, cy)), 'gy=%s' % (None if gy is None else round(gy, 1)),
                        'd=%.3f v=%d' % (d, s.views))
                else:
                    say(kind, 'wrist reading rejected', f3((cx, cy)), 'd=%.3f' % d,
                        's=%s' % (None if s.score is None else round(s.score, 2)), s.note or '')
                    if need_wrist:
                        return None
            else:
                say(kind, 'wrist: not found')
                if need_wrist:
                    return None
        yaw = near_yaw(yaw, arm)
        r = mv([x, y, gz], arm, pitch=90, yaw=yaw, path='line', tag=kind + '-descend')
        if not r.reached and r.steps_used == 0:
            return None
        g = grip(arm, CLOSE)
        w = g.width_m if g.width_m is not None else 0.0
        if not g.holding or not (width_ok[0] <= w <= width_ok[1]):
            say(kind, 'grasp failed holding=%s w=%.3f' % (g.holding, w))
            grip(arm, OPEN)
            mv([x, y, top + 0.06], arm, gripper=OPEN, path='line', tag=kind + '-retreat')
            return None
        lift = min(lift_to, zmax(arm, x, y) - 0.005)
        mv([x, y, lift], arm, gripper=CLOSE, path='line', tag=kind + '-lift')
        st = arm_state(arm)
        say(kind, 'grasped', f3((x, y, gz)), 'yaw=%.1f w=%.3f open=%.2f' % (yaw, w, st.gripper))
        return {'x': x, 'y': y, 'yaw': yaw, 'w': w, 'gz': gz}


    def place(arm, x, y, gz, yaw, carry, kind, side_wp=None):
        """Carry (closed) at height `carry` to above (x, y), go down to gz, open fully, lift."""
        yaw = near_yaw(yaw, arm)
        if side_wp is not None:
            wx, wy = side_wp
            mv_down([wx, wy, carry], arm, gripper=CLOSE, yaw=yaw, tag=kind + '-wp')
        mv_exact([x, y, carry], arm, gripper=CLOSE, yaw=yaw, path='auto', tag=kind + '-carry')
        r = mv_exact([x, y, gz], arm, gripper=CLOSE, yaw=yaw, path='line', tag=kind + '-lower')
        fin = r.final_xyz
        grip(arm, OPEN)
        up = max(gz + 0.012, min(gz + 0.05, zmax(arm, x, y) - 0.003))
        mv_exact([x, y, up], arm, gripper=OPEN, path='line', tag=kind + '-up')
        say(kind, 'placed', f3(fin), 'target', f3((x, y, gz)), 'blocked' if r.blocked else '')
        return fin


    def lift_clear(arm, z):
        st = arm_state(arm)
        x, y, zc = st.tcp_pos
        if zc < z:
            mv([x, y, min(z, zmax(arm, x, y) - 0.005)], arm, gripper=OPEN, path='line', tag='clear')


    def step_aside(arm, dx):
        st = arm_state(arm)
        x, y, z = st.tcp_pos
        mv([x + dx, y, z], arm, gripper=OPEN, path='line', tag='aside')


    placed = []          # xy of pillars in the tower


    used = []            # xy of candidates consumed


    taken = []           # xy where pillars were really grasped


    PILLARS = {L: [], R: []}


    def verify_blob(b):
        """SAM3 from the blob's pixel: a pillar answers with a point on an object 0.77-0.81 m high."""
        try:
            sp = robo.back_project(b['rc'][0], b['rc'][1], 'cam_head')
        except Exception as e:
            return None
        if sp.surface != 'object':
            return False
        z = sp.xyz[2]
        if not (0.770 <= z <= 0.812):
            return False
        if math.hypot(sp.xyz[0] - b['x'], sp.xyz[1] - b['y']) > 0.05:
            return False
        return True


    def survey_pillars():
        """Pillars seen in the head image (arms at home), verified one by one."""
        blobs = white_blobs()
        out = []
        for b in blobs:
            v = verify_blob(b) if b['area'] >= 150 else False
            b['ok'] = v
            out.append(b)
        for arm in (L, R):
            side = [b for b in out if (b['x'] < 0) == (arm == L)]
            side.sort(key=lambda b: (0 if b['ok'] is True else (1 if b['ok'] is None else 2), -b['area']))
            PILLARS[arm] = side
        say('pillars', [(round(b['x'], 3), round(b['y'], 3), b['area'], b['ok'], 'S' if b['split'] else '')
                        for b in out])


    def next_pillars(side, target):
        cands = [c for c in PILLARS[side]
                 if all(math.hypot(c['x'] - u[0], c['y'] - u[1]) > 0.03 for u in used)]
        cands.sort(key=lambda c: (0 if c['ok'] is True else (1 if c['ok'] is None else 2),
                                  math.hypot(c['x'] - target[0], c['y'] - target[1]) if c['ok'] is True
                                  else -c['area']))
        if len(cands) == 0:
            # look again (the scene may have changed); keep only verified blobs away from the tower
            for b in white_blobs(exclude=placed + taken):
                if (b['x'] < 0) == (side == L) and verify_blob(b):
                    b['ok'] = True
                    cands.append(b)
            say('re-survey', side, [(round(c['x'], 3), round(c['y'], 3)) for c in cands])
        return cands


    def move_pillar(arm, tx, ty, support_top, carry, tag):
        prior = -12.5 if arm == L else 12.5
        for attempt in range(3):
            cands = next_pillars(arm, (tx, ty))
            if not cands:
                say(tag, 'no pillar seen on the', arm)
                return False
            c = cands[0]
            used.append((c['x'], c['y']))
            # verified half of a split pair: the k-means centre is right to ~1 mm, and the wrist camera
            # often reads the sibling or both; unverified: only the wrist camera can say where it is
            if c['ok'] is True:
                shift = 0.02 if c.get('split') else 0.04
            else:
                shift = 0.075

            def acc(px, py, _arm=arm):
                # a pillar still on the table on this side, not one already taken
                if abs(px) < 0.15 or (px < 0) != (_arm == L) or not (-0.25 <= py <= 0.05):
                    return False
                return all(math.hypot(px - u[0], py - u[1]) > 0.025 for u in taken)
            g = grasp(arm, c['x'], c['y'], TZ + HP, prior, 'white block', TZ + HP - 0.016, tag, carry,
                      opening=0.8, width_ok=(0.03, 0.072), yaw_prior=prior, yaw_tol=40.0,
                      need_wrist=(c['ok'] is not True), max_shift=shift, accept=acc)
            if g is None:
                continue
            taken.append((g['x'], g['y']))
            # if the grasp landed on another candidate (a split blob's sibling), that one is the used one
            others = [o for o in PILLARS[arm] if o is not c
                      and all(math.hypot(o['x'] - u[0], o['y'] - u[1]) > 0.03 for u in used)]
            if others:
                o = min(others, key=lambda o: math.hypot(o['x'] - g['x'], o['y'] - g['y']))
                if math.hypot(o['x'] - g['x'], o['y'] - g['y']) < 0.6 * math.hypot(c['x'] - g['x'], c['y'] - g['y']):
                    used.remove((c['x'], c['y']))
                    used.append((o['x'], o['y']))
                    say(tag, 'grasp was the sibling candidate', f3((o['x'], o['y'])))
            # held across the narrow side: fingers along x put the long side along y
            pyaw = 0.0 if g['w'] < 0.05 else 90.0
            off = g['gz'] - TZ
            place(arm, tx, ty, support_top + off + 0.003, pyaw, carry, tag)
            placed.append((tx, ty))
            return True
        return False
    _value_getters = {
        'table_z': (lambda: TZ),
        'support_height': (lambda: HP),
        'split_area_px': (lambda: SPLIT_AREA),
        'supports': (lambda: PILLARS),
        'left_arm': (lambda: L),
        'right_arm': (lambda: R),
        'start_time': (lambda: T0),
        'step_count': (lambda: STEP),
    }
    def workspace_info():
        """Return current nominal workspace geometry and live episode-local skill state."""
        return {k: g() for k, g in _value_getters.items()}
    _fn_detect_bright_supports = white_blobs
    _fn_detect_bright_supports.__name__ = 'detect_bright_supports'
    _fn_detect_bright_supports.__doc__ = 'Detect bright vertical support candidates on the tabletop in the head view.'
    _fn_locate_part = loc
    _fn_locate_part.__name__ = 'locate_part'
    _fn_locate_part.__doc__ = 'Locate a structural part by text prompt on a specified camera.'
    _fn_valid_side_region = side_ok
    _fn_valid_side_region.__name__ = 'valid_side_region'
    _fn_valid_side_region.__doc__ = 'Check whether a detected flat/top part lies in a valid tabletop start region.'
    _fn_verify_support = verify_blob
    _fn_verify_support.__name__ = 'verify_support'
    _fn_verify_support.__doc__ = 'Verify a candidate support blob via point-prompted segmentation height.'
    _fn_survey_supports = survey_pillars
    _fn_survey_supports.__name__ = 'survey_supports'
    _fn_survey_supports.__doc__ = 'Survey and verify all vertical support pillars visible in the head view.'
    _fn_grasp_part = grasp
    _fn_grasp_part.__name__ = 'grasp_part'
    _fn_grasp_part.__doc__ = 'Top-grasp a structural part with wrist refinement and width check. Returns (x, y, yaw, width, gz) or None.'
    _fn_place_part = place
    _fn_place_part.__name__ = 'place_part'
    _fn_place_part.__doc__ = 'Carry a held structural part at clearance height, lower to target Z, and release.'
    _fn_lift_clear = lift_clear
    _fn_lift_clear.__name__ = 'lift_clear'
    _fn_lift_clear.__doc__ = 'Lift an arm vertically to a clearance height.'
    _fn_step_aside = step_aside
    _fn_step_aside.__name__ = 'step_aside'
    _fn_step_aside.__doc__ = 'Shift an arm laterally out of the workspace center.'
    _fn_locate_side_part = find_side_obj
    _fn_locate_side_part.__name__ = 'locate_side_part'
    _fn_locate_side_part.__doc__ = 'Locate a side structural part from head view, checking wrist views if hidden under a home gripper.'
    return {'queries': {'workspace_info': workspace_info, 'detect_bright_supports': _fn_detect_bright_supports, 'locate_part': _fn_locate_part, 'valid_side_region': _fn_valid_side_region, 'verify_support': _fn_verify_support, 'survey_supports': _fn_survey_supports}, 'actions': {'grasp_part': _fn_grasp_part, 'place_part': _fn_place_part, 'lift_clear': _fn_lift_clear, 'step_aside': _fn_step_aside, 'locate_side_part': _fn_locate_side_part}, 'values': _value_getters}


def _build_rim_stacking(robo, emit, inputs):
    print = emit
    T0 = time.time()


    TZ = 0.765


    L, R = 'left', 'right'


    OPEN, CLOSE, KEEP = robo.OPEN, robo.CLOSE, robo.KEEP


    SIDE = {L: -1.0, R: 1.0}


    WRIST = {L: 'cam_left_wrist', R: 'cam_right_wrist'}


    PITCH, YAW = 60.0, 0.0


    GROLL = 90.0                           # grasp roll: fingers close in the vertical plane through the bowl centre


    CAM_AHEAD, CAM_UP = 0.014, 0.0775     # wrist camera at pitch 60, roll 0: looks straight down from here


    VIEW_H = 0.17                          # camera height above the rim when measuring a bowl


    RIM_IN = 0.004                         # grasp point inside the near rim's outer edge


    APPROACH_OUT = 0.010                   # descend this much outside the grasp point, then slide in


    PRE_OPEN = 0.40                        # opening before the pinch (the outer finger hangs low when wider)


    PRE_OPEN_LOW = 0.35                    # on bowls lower than 5.5 cm


    REL_ABOVE = 0.050                      # carried near rim above the stack's rim top at release (the closed


    REL_OPEN = 0.60                        # opening that lets the bowl go (outer fingertip then 1 cm outside the rim)


    HOLD_MIN = 0.008                       # gripper opening above this = still holding (closed on nothing: 0.000-0.005)


    SPOTS = [(0.0, -0.15), (0.08, -0.16), (-0.08, -0.16), (0.0, -0.20), (0.12, -0.18), (-0.12, -0.18)]   # central stack spots near the robot


    WRIST_TOP_BIAS = 0.014                 # wrist-camera locate rim readings come out this much too high


    ASIDE = {L: (-0.30, -0.40, 1.10), R: (0.30, -0.40, 1.10)}   # arm out of the head camera's view (pitch 0)


    CLEAR = 0.015                          # carried bowl's bottom above every rim while carrying


    TILT_ALLOW = 0.020                     # extra carry height for a bowl that tips a little in the grip


    NEST = 0.014                           # rim rise per nested bowl (unmeasured)


    S_DEPTH = 0.018                        # grasp point below the rim top (big bowls)


    S_WALL_IN = 0.008                      # grasp point inside the rim's outer edge


    S_INWARD = 0.012                       # release with the grip this much inside the level-nest position


    S_REL_ABOVE = 0.063                    # carried rim top (if level) above the stack's rim top at release


    DEEP_DEPTH = 0.024                     # deep side grasp (thick heavy rims)


    DEEP_WALL_IN = 0.011


    DEEP_MIN_W = 0.024                     # a deep side hold narrower than this is retried deeper


    THICK_W = 0.0125                       # near-pinch width that marks a thick heavy rim


    BIG_D = 0.170                          # box diameter that marks the big bowl model


    BIG_H = 0.069                          # rim height above the table that marks the big bowl model


    MODE = {'side': False, 'deep': False}


    def f3(v):
        return '(' + ','.join('%.3f' % float(a) for a in v) + ')'


    def say(*a):
        print('[%4.0fs] ' % (time.time() - T0) + ' '.join(str(v) for v in a))


    def grip_depth(H):
        """Grasp point below the rim top: shallower on low bowls (the open outer finger hangs ~3.3 cm lower)."""
        return 0.011 if H < 0.055 else 0.013


    _RY = [-0.35, -0.30, -0.25, -0.20, -0.15, -0.10, -0.05, 0.00, 0.05, 0.10, 0.15]


    _RZ = [0.79, 0.85, 0.90, 0.95]


    _XMIN = [[-0.20, -0.20, -0.20, -0.20, -0.15, -0.15, -0.10, -0.10, -0.05, 0.05, 0.10],
             [-0.15, -0.15, -0.15, -0.15, -0.15, -0.10, -0.10, -0.05, 0.00, 0.05, 0.15],
             [-0.15, -0.15, -0.15, -0.15, -0.10, -0.10, -0.05, 0.00, 0.05, 0.10, 0.30],
             [-0.10, -0.10, -0.10, -0.10, -0.10, -0.05, -0.05, 0.00, 0.10, 0.20, 0.60]]


    _XMAX = [[0.65, 0.65, 0.65, 0.65, 0.65, 0.65, 0.65, 0.65, 0.65, 0.55, 0.50],
             [0.65, 0.65, 0.65, 0.65, 0.65, 0.65, 0.65, 0.65, 0.60, 0.55, 0.45],
             [0.65, 0.65, 0.65, 0.65, 0.65, 0.65, 0.65, 0.60, 0.55, 0.50, 0.30],
             [0.65, 0.65, 0.65, 0.65, 0.65, 0.65, 0.65, 0.60, 0.50, 0.40, -0.60]]


    def _interp(tab, y, z):
        y = min(max(y, _RY[0]), _RY[-1])
        z = min(max(z, _RZ[0]), _RZ[-1])
        j = max(0, min(len(_RY) - 2, int(np.searchsorted(_RY, y) - 1)))
        i = max(0, min(len(_RZ) - 2, int(np.searchsorted(_RZ, z) - 1)))
        ty = (y - _RY[j]) / (_RY[j + 1] - _RY[j])
        tz = (z - _RZ[i]) / (_RZ[i + 1] - _RZ[i])
        a = tab[i][j] * (1 - ty) + tab[i][j + 1] * ty
        b = tab[i + 1][j] * (1 - ty) + tab[i + 1][j + 1] * ty
        return a * (1 - tz) + b * tz


    def reach_margin(arm, x, y, z):
        """>= 0 when the arm reaches (x, y, z) at pitch 60 heading +y (approximately)."""
        xx = x if arm == R else -x
        extra = max(0.0, z - 0.95) * 3.0
        lo = _interp(_XMIN, y, z) + extra
        hi = _interp(_XMAX, y, z) - extra
        if y < -0.37:
            return -1.0
        return min(xx - lo, hi - xx)


    def arm_st(arm):
        st = robo.state()
        return st.left if arm == L else st.right


    def mv(arm, xyz, grip=KEEP, path='line', tag='', roll=0.0, keep=False, yaw=YAW, pitch=PITCH):
        """keep=True: arrive with the orientation the gripper has now (held moves)."""
        xyz = [float(v) for v in xyz]
        try:
            if keep:
                m = robo.move_to(xyz, arm=arm, gripper=grip, path=path)
            else:
                m = robo.move_to(xyz, arm=arm, gripper=grip, pitch=pitch, yaw=yaw, roll=roll, path=path)
        except ValueError as e:
            say('mv', tag, 'ValueError', str(e)[:100])
            return None
        if (not m.reached) or m.blocked or m.ik_error:
            say('mv', tag, arm, f3(xyz), 'reached', m.reached, 'd=%.3f' % m.dist_to_target_m,
                'blk', m.blocked, 'path', m.path, 'ik', (m.ik_error or '')[:90], 'note', (m.note or '')[:50])
        return m


    def mv_seg(arm, xyz, grip=KEEP, path='line', tag='', seg=0.24, roll=0.0, keep=False, yaw=YAW, pitch=PITCH):
        """Move in segments of at most `seg` metres in xy (long planar moves are refused)."""
        cur = np.array(arm_st(arm).tcp_pos)
        tgt = np.array(xyz, dtype=float)
        d = float(np.hypot(tgt[0] - cur[0], tgt[1] - cur[1]))
        n = max(1, int(math.ceil(d / seg)))
        m = None
        for k in range(1, n + 1):
            p = cur + (tgt - cur) * (k / n)
            m = mv(arm, p, grip, path, tag + '/%d' % k, roll=roll, keep=keep, yaw=yaw, pitch=pitch)
            if m is None or m.ik_error:
                return m
        return m


    def grip(arm, cmd, opening=None):
        try:
            if opening is None:
                return robo.set_gripper(arm, cmd)
            return robo.set_gripper(arm, cmd, opening=opening)
        except Exception as e:
            say('grip exc', arm, str(e)[:100])
            return None


    def go_home(arm):
        h = None
        for _ in range(3):
            try:
                h = robo.home(arm)
            except Exception as e:
                say('home exc', str(e)[:100])
                return None
            if h.reached or h.truncated:
                return h
        return h


    def cam_meta(cam):
        m = robo.camera_meta(cam)
        return np.array(m['intrinsic_matrix'], dtype=float), np.array(m['extrinsic_matrix'], dtype=float)


    def ray_plane(K, T, r, c, z0):
        d = T[:3, :3] @ np.array([(c - K[0, 2]) / K[0, 0], -(r - K[1, 2]) / K[1, 1], -1.0])
        o = T[:3, 3]
        lam = (z0 - o[2]) / d[2]
        return o + lam * d


    PROMPTS = ['bowl', 'the bowl on the left', 'the bowl on the right', 'the bowl in the middle',
               'the leftmost bowl', 'the rightmost bowl', 'the bowl nearest to the robot',
               'the bowl farthest from the robot', 'a round bowl', 'the bowl closest to the camera', 'an empty bowl']


    EST = {'top': None, 'D': None}


    BUDGET = {'step': 0, 'limit': 795}


    def find_bowls_head(found=None, tag='home'):
        found = [] if found is None else found
        for p in PROMPTS:
            if len(found) >= 3:
                break
            try:
                s = robo.locate(p)
            except Exception as e:
                say('locate exc', p, str(e)[:80])
                continue
            if not s.found or s.center_xyz is None or s.centroid is None or (s.score or 0) < 0.25:
                continue
            D = max(s.length_m or 0.0, s.width_m or 0.0)
            if not (0.07 <= D <= 0.26):
                continue
            b = dict(xyz=np.array(s.center_xyz, dtype=float), rc=s.centroid, score=s.score or 0.0,
                     head_top=s.top_z, head_D=D, head_views=s.views, head_note=s.note, prompt=p)
            dup = None
            for f in found:
                if (math.hypot(f['rc'][0] - b['rc'][0], f['rc'][1] - b['rc'][1]) < 22
                        or np.linalg.norm(f['xyz'][:2] - b['xyz'][:2]) < 0.07):
                    dup = f
                    break
            if dup is not None:
                if (b['head_views'], b['score']) > (dup['head_views'], dup['score']) and not dup.get('refined'):
                    dup.update(b)
                continue
            found.append(b)
            say('head bowl', len(found), tag, p, f3(b['xyz']), 'D=%.3f top=%.3f v=%d sc=%.2f rc=%s note=%s' %
                (D, s.top_z or 0, s.views, b['score'], b['rc'], (s.note or '')[:30]))
        return found


    def arms_aside():
        for arm in (L, R):
            try:
                m = robo.move_to(list(ASIDE[arm]), arm=arm, gripper=KEEP, pitch=0.0, yaw=0.0, roll=0.0, path='auto')
                say('aside', arm, 'reached', m.reached, 'path', m.path, (m.ik_error or '')[:60])
            except ValueError as e:
                say('aside ValueError', str(e)[:80])


    def model_estimates(bowls):
        tops = [b['head_top'] for b in bowls if b.get('head_views', 1) >= 2 and b.get('head_top')
                and not (b.get('head_note') or '') and TZ + 0.035 < b['head_top'] < TZ + 0.10]
        Ds = [b['head_D'] for b in bowls if b.get('head_views', 1) >= 2 and not (b.get('head_note') or '')
              and 0.09 <= b['head_D'] <= 0.21]
        if tops:
            EST['top'] = float(np.median(tops))
        if Ds:
            EST['D'] = float(np.median(Ds))
        say('model estimates from head 2-view readings: top', EST['top'], 'D', EST['D'], 'from', len(tops), len(Ds))


    def eff_top(b):
        if b.get('top_override') is not None:
            return b['top_override']
        if EST['top'] is not None:
            return EST['top']
        if b.get('wrist_top') is not None:
            return b['wrist_top'] - WRIST_TOP_BIAS
        return TZ + 0.06


    def eff_D(b):
        if b.get('box_D') is not None:
            return b['box_D']
        if EST.get('boxD') is not None:
            return EST['boxD']
        if EST['D'] is not None:
            return EST['D']
        if b.get('wrist_D') is not None:
            return min(0.20, b['wrist_D'] + 0.015)
        return 0.15


    def best_view_arm(b, prefer):
        p = view_pose(b)
        order = [prefer, R if prefer == L else L]
        for arm in order:
            if reach_margin(arm, p[0], p[1], p[2]) >= 0.0:
                return arm
        return max(order, key=lambda a: reach_margin(a, p[0], p[1], p[2]))


    def view_pose(b, h=VIEW_H):
        return np.array([b['xyz'][0], b['xyz'][1] - CAM_AHEAD, eff_top(b) + h - CAM_UP])


    def wrist_box(arm, prompt, z_rim, ref_xy):
        """Rim diameter and centre from SAM3's box in the wrist image, projected onto the rim plane."""
        cam = WRIST[arm]
        try:
            s = robo.segment(prompt, cam)
        except Exception as e:
            say('segment exc', str(e)[:80])
            return None
        if not s.found or s.box is None or s.centroid is None:
            return None
        bx = [float(v) for v in list(s.box)[:4]]
        r0, c0 = s.centroid
        if bx[0] - 2 <= c0 <= bx[2] + 2 and bx[1] - 2 <= r0 <= bx[3] + 2:
            col0, row0, col1, row1 = bx
        elif bx[1] - 2 <= c0 <= bx[3] + 2 and bx[0] - 2 <= r0 <= bx[2] + 2:
            row0, col0, row1, col1 = bx
        else:
            return None
        K, T = cam_meta(cam)
        rm, cm = 0.5 * (row0 + row1), 0.5 * (col0 + col1)
        pl = ray_plane(K, T, rm, col0, z_rim)
        pr = ray_plane(K, T, rm, col1, z_rim)
        pt = ray_plane(K, T, row0, cm, z_rim)
        pb = ray_plane(K, T, row1, cm, z_rim)
        Da = float(np.linalg.norm(pl[:2] - pr[:2]))      # across the image (not cut by the fingers)
        Db = float(np.linalg.norm(pt[:2] - pb[:2]))
        cut_a = col0 < 3 or col1 > 636
        cut_b = row0 < 3 or row1 > 476
        ctr = 0.25 * (pl + pr + pt + pb)
        D = None
        if not cut_a and 0.09 <= Da <= 0.21:
            D = Da
        elif not cut_b and 0.09 <= Db <= 0.21:
            D = Db
        say('wrist box', arm, 'Da=%.3f Db=%.3f cut %s %s ctr %s ref %s' % (Da, Db, cut_a, cut_b, f3(ctr[:2]), f3(ref_xy)))
        if D is None:
            return None
        return D, ctr


    def refine(b, arm, tag, maxd=0.07, z_rim=None):
        """Measure bowl b from above with `arm`'s wrist camera: centre, and the rim diameter from the box."""
        p = view_pose(b)
        if reach_margin(arm, p[0], p[1], p[2]) < 0:
            p = view_pose(b, 0.13)
        grip(arm, OPEN)
        m = mv_seg(arm, p, OPEN, 'auto', tag + ':view', roll=0.0)
        if m is None or m.ik_error or m.dist_to_target_m > 0.04:
            say('refine', tag, 'view not reached')
            return False
        for pr in ('bowl', 'a round bowl', 'the bowl below'):
            try:
                s = robo.locate(pr, WRIST[arm])
            except Exception as e:
                say('locate exc', str(e)[:80])
                continue
            if not s.found or s.center_xyz is None:
                continue
            d = float(np.linalg.norm(np.array(s.center_xyz[:2]) - b['xyz'][:2]))
            D = max(s.length_m or 0, s.width_m or 0)
            say('refine', tag, pr, f3(s.center_xyz), 'd=%.3f D=%.3f top=%.3f v=%d sc=%.2f note=%s' %
                (d, D, s.top_z or 0, s.views, s.score or 0, (s.note or '')[:40]))
            if d < maxd and 0.07 <= D <= 0.26:
                b['xyz'] = np.array(s.center_xyz, dtype=float)
                if s.top_z is not None:
                    b['wrist_top'] = s.top_z
                b['wrist_clean'] = (s.views or 1) >= 2 and not (s.note or '')
                b['wrist_D'] = D
                b['refined'] = True
                zr = z_rim if z_rim is not None else eff_top(b)
                wb = wrist_box(arm, pr, zr, b['xyz'][:2])
                if wb is not None:
                    Dbx, ctr = wb
                    if float(np.linalg.norm(ctr[:2] - b['xyz'][:2])) < 0.015:
                        b['box_D'] = Dbx
                        b['xyz'][:2] = 0.5 * (b['xyz'][:2] + ctr[:2])
                return True
        return False


    def carry_z(tops, H, dep, D=0.16, side=False):
        if side:
            # lowest point of a bowl hanging from its side rim tilted by up to ~40 deg (far edge of its foot),
            # below the near rim: (1.4 r) sin 40 + H cos 40
            drop = max(H, 0.9 * (D / 2) + 0.766 * H)
            return max(tops) + CLEAR + drop - dep
        # a level bowl's bottom is H - dep below the grasp point; allow a small tilt
        return max(tops) + CLEAR + TILT_ALLOW + H - dep


    def plan_zc(tops, top, D):
        if MODE['side']:
            return carry_z(tops, top - TZ, S_DEPTH, D, True)
        return carry_z(tops, top - TZ, grip_depth(top - TZ))


    def grasp_point(b, top, D, dr=0.0):
        H = top - TZ
        return np.array([b['xyz'][0], b['xyz'][1] - D / 2 + RIM_IN + dr, top - grip_depth(H)])


    def job_viol_side(b, arm, P, top, D, zc, on_table=False):
        s = SIDE[arm]
        rg = D / 2 - S_WALL_IN
        G = (b['xyz'][0] + s * rg, b['xyz'][1])
        Gp = (P[0] + s * (rg - (0.0 if on_table else S_INWARD)), P[1])
        tz = TZ if on_table else top
        viol = 0.0
        for (x, y, z, w) in ((G[0], G[1], top - S_DEPTH, 1.0), (G[0], G[1] - 0.06, zc, 0.5),
                             (Gp[0], Gp[1], zc, 1.0), (Gp[0], Gp[1], tz + 0.045, 1.0),
                             (b['xyz'][0], b['xyz'][1] - CAM_AHEAD, top + VIEW_H - CAM_UP, 0.3)):
            mg = reach_margin(arm, x, y, z)
            if mg < 0:
                viol += w * (1.0 - mg * 10)
        return viol, math.hypot(G[0] - Gp[0], G[1] - Gp[1])


    def job_viol(b, arm, P, top, D, zc, on_table=False):
        """Reach violations of carrying bowl b with `arm` into a stack (or onto a spot) at P."""
        if MODE['side']:
            return job_viol_side(b, arm, P, top, D, zc, on_table)
        H = top - TZ
        dep = grip_depth(H)
        G = grasp_point(b, top, D)
        gpy = P[1] - (D / 2 - 0.0055)
        zr = (TZ + H - dep + 0.012) if on_table else (top + REL_ABOVE - dep)
        viol = 0.0
        for (x, y, z, w) in ((G[0], G[1] - APPROACH_OUT, G[2], 1.0), (G[0], G[1], zc, 0.5),
                             (P[0], gpy, zc, 1.0), (P[0], gpy, zr, 1.0),
                             (b['xyz'][0], b['xyz'][1] - CAM_AHEAD, top + VIEW_H - CAM_UP, 0.3)):
            mg = reach_margin(arm, x, y, z)
            if mg < 0:
                viol += w * (1.0 - mg * 10)
        return viol, math.hypot(G[0] - P[0], G[1] - gpy)


    def head_project(K, T, p):
        q = T[:3, :3].T @ (np.array(p, dtype=float) - T[:3, 3])
        return int(round(K[1, 2] - K[1, 1] * q[1] / -q[2])), int(round(K[0, 2] + K[0, 0] * q[0] / -q[2]))


    SPOT_OK = {}


    def spot_free(S, D):
        """No clutter where a bowl would stand at spot S: the head camera's back_project around it shows the table."""
        key = (round(S[0], 3), round(S[1], 3))
        if key in SPOT_OK:
            return SPOT_OK[key]
        K, T = cam_meta('cam_head')
        pts = [(S[0], S[1])]
        for r, n in ((0.035, 6), (0.065, 8)):
            for i in range(n):
                a = 2 * math.pi * i / n
                pts.append((S[0] + r * math.cos(a), S[1] + r * math.sin(a)))
        bad = []
        for (x, y) in pts:
            rc = head_project(K, T, [x, y, TZ])
            if not (0 <= rc[0] < 480 and 0 <= rc[1] < 640):
                continue
            try:
                sp = robo.back_project(rc[0], rc[1], 'cam_head')
            except Exception as e:
                continue
            if sp.surface == 'object' and sp.xyz[2] > TZ + 0.017:
                bad.append(f3(sp.xyz))
        ok = len(bad) < 2
        SPOT_OK[key] = ok
        say('spot', key, 'free' if ok else 'occupied: %s' % ' '.join(bad[:4]))
        return ok


    def plan_spot(bowls, banned=(), spots=None):
        """Best plan that first moves one bowl to a central spot: (violations, cost), spot, k, arm, jobs."""
        top, D = eff_top(bowls[0]), eff_D(bowls[0])
        zc = plan_zc([top + NEST], top, D)
        best = None
        for S in (SPOTS if spots is None else spots):
            if S in banned:
                continue
            if any(math.hypot(b['xyz'][0] - S[0], b['xyz'][1] - S[1]) < D + 0.03 for b in bowls):
                continue
            P = np.array([S[0], S[1], TZ + 0.03])
            for k in range(len(bowls)):
                for ak in (L, R):
                    v0, c0 = job_viol(bowls[k], ak, P, top, D, zc, on_table=True)
                    others = [j for j in range(len(bowls)) if j != k]
                    rest = []
                    vsum, csum = v0, c0
                    for j in others:
                        opts = [(job_viol(bowls[j], a, P, top, D, zc), a) for a in (L, R)]
                        (v, c), a = min(opts, key=lambda t: (t[0][0], t[0][1]))
                        vsum += v
                        csum += c
                        rest.append((j, a))
                    key = (round(vsum, 3), csum)
                    if best is None or key < best[0]:
                        best = (key, S, k, ak, rest)
        return best


    def choose_arm(b, P, stack_top):
        top, D = eff_top(b), eff_D(b)
        zc = plan_zc([stack_top, top], top, D)
        opts = []
        for a in (L, R):
            v, c = job_viol(b, a, P, stack_top, D, zc)
            opts.append(((round(v, 3), c + (0.05 if (a == L) != (b['xyz'][0] < P[0]) else 0.0)), a))
        opts.sort()
        return opts[0][1], opts[0][0][0]


    def note_budget(g):
        if g is not None and g.step is not None:
            BUDGET['step'] = g.step
            if g.step_limit:
                BUDGET['limit'] = g.step_limit - 5


    def stack_opposite(b, stack):
        if stack is None:
            return None
        offset = np.array(b['xyz'][:2]) - np.array(stack[:2])
        distance = np.linalg.norm(offset)
        if 0.025 < distance < eff_D(b):
            return offset / distance
        return None


    def stack_clear(point, stack, clearance, travel=None):
        if stack is None:
            return True
        delta = point[:2] - np.asarray(stack[:2])
        if travel is not None:
            delta = delta + np.clip(-(delta @ travel) / (travel @ travel), 0.0, 1.0) * travel
        return np.linalg.norm(delta) > clearance


    def pick_side(b, arm, tag, deep=False, avoid_stack=None):
        s = SIDE[arm]
        if deep:
            tries = [(0.0, 0.0), (0.0, 0.006), (-0.006, 0.010), (0.006, 0.006)]
            depth0, wall_in = DEEP_DEPTH, DEEP_WALL_IN
        else:
            tries = [(0.0, 0.0), (-0.012, 0.0), (0.012, 0.0), (0.0, 0.006)]
            depth0, wall_in = S_DEPTH, S_WALL_IN
        k = 0
        while k < len(tries):
            dr, dz = tries[k]
            top, D = eff_top(b), eff_D(b)
            rg = D / 2 - wall_in + dr
            gz = max(top - depth0 - dz, TZ + 0.023)
            G = np.array([b['xyz'][0] + s * rg, b['xyz'][1], gz])
            if not stack_clear(G, avoid_stack, D / 2 + 0.055):
                k += 1
                continue
            g = grip(arm, OPEN)
            note_budget(g)
            m = mv_seg(arm, G + [0, 0, 0.06], OPEN, 'auto', tag + ':s-above', roll=0.0)
            if m is None or m.ik_error:
                say('pick', tag, 'side above-grasp unreachable')
                return None
            m = mv(arm, G, OPEN, 'line', tag + ':s-down', roll=0.0)
            g = grip(arm, CLOSE)
            PICK['contact'] = True
            if g is None:
                return None
            note_budget(g)
            say('pick', tag, 'side%s try' % ('-deep' if deep else ''), k, 'G', f3(G), 'holding', g.holding,
                'width', g.width_m, 'open %.3f' % g.opening, 'D %.3f' % D)
            if deep and g.holding and g.width_m is not None and g.width_m > 0.045:
                say('pick', tag, 'deep hold %.3f wide: the bowl is not upright, giving up the deep grasp' % g.width_m)
                grip(arm, OPEN)
                mv(arm, G + [0, 0, 0.05], OPEN, 'line', tag + ':s-retreat', roll=0.0)
                return None
            ok_w = g.holding and g.width_m is not None and 0.004 <= g.width_m <= 0.050
            if ok_w and deep and g.width_m < DEEP_MIN_W and k < 2:
                say('pick', tag, 'deep hold too narrow: deeper')
                grip(arm, OPEN)
                mv(arm, G + [0, 0, 0.05], OPEN, 'line', tag + ':s-retreat', roll=0.0)
                k += 1
                continue
            if ok_w:
                if deep:
                    for k5 in range(1, 7):
                        mv(arm, G + [0, 0, 0.005 * k5], CLOSE, 'line', tag + ':s-lift1', roll=0.0)
                else:
                    mv(arm, G + [0, 0, 0.03], CLOSE, 'line', tag + ':s-lift1', roll=0.0)
                op = arm_st(arm).gripper
                say('pick', tag, 'side after lift1 opening %.3f' % op)
                if op > HOLD_MIN:
                    return dict(mode='side', G=G, rg=rg, top=top, H=top - TZ, dep=top - gz, D=D)
                say('pick', tag, 'side lost after lift1')
                grip(arm, OPEN)
                mv(arm, np.array(arm_st(arm).tcp_pos) + [0, 0, 0.04], OPEN, 'line', tag + ':s-retreat', roll=0.0)
                refine(b, arm, tag + ':re')
                k = 3 if k < 3 else k + 1
                continue
            grip(arm, OPEN)
            mv(arm, G + [0, 0, 0.05], OPEN, 'line', tag + ':s-retreat', roll=0.0)
            k += 1
        return None


    PICK = {'contact': False}          # a grasp was closed during this transfer (else: the bowl was out of reach)


    NEAR_FAIL = []                         # bowl positions where the near-rim pinch failed (start there with the side azimuth)


    def yaw_of(h):
        """move_to yaw (deg) of a horizontal pointing direction h: yaw 0 = +y, +90 = -x."""
        return math.degrees(math.atan2(-h[0], h[1]))


    def blocked_short(m):
        return m is not None and m.blocked and not m.reached


    def pick(b, arm, tag, switch=False, avoid_stack=None):
        """Lean-in pinch (pitch 60 towards the bowl centre, roll 90) of the rim at azimuth u: first the near rim
        (u = -y, yaw 0), then the arm's outer side (u = +-x, yaw -+90) when the near pinch is blocked or misses twice."""
        tries = [(0.0, 0.0), (0.008, 0.0), (-0.008, 0.0), (0.0, 0.004)]
        near, side = np.array([0.0, -1.0]), np.array([SIDE[arm], 0.0])
        ai = 0
        away = stack_opposite(b, avoid_stack)
        if away is None and any(math.hypot(b['xyz'][0] - q[0], b['xyz'][1] - q[1]) < 0.04 for q in NEAR_FAIL):
            ai = 1
        k, total, misses, deeper_done = 0, 0, 0, False
        while total < 6 and ai < 2 and k < len(tries):
            total += 1
            away = stack_opposite(b, avoid_stack)
            if ai == 1 and away is not None and away @ side > 0.95:
                break
            u = (near if away is None else away) if ai == 0 else side
            yaw = yaw_of(-u)
            dr, dz = tries[k]
            if deeper_done and dz < 0.004:
                dz = 0.005
            top, D = eff_top(b), eff_D(b)
            H = top - TZ
            dep = grip_depth(H) + dz
            G = np.array([b['xyz'][0] + (D / 2 - RIM_IN - dr) * u[0], b['xyz'][1] + (D / 2 - RIM_IN - dr) * u[1],
                          max(top - dep, TZ + 0.022)])
            travel = u * APPROACH_OUT
            if not stack_clear(G, avoid_stack, D / 2 + 0.030, travel):
                ai, k = ai + 1, 0
                continue
            g = grip(arm, OPEN, PRE_OPEN if H >= 0.055 else PRE_OPEN_LOW)
            note_budget(g)
            Go = G + [*travel, 0.0]
            m = mv_seg(arm, Go + [0, 0, 0.06], KEEP, 'auto', tag + ':above', roll=GROLL, yaw=yaw)
            if m is None or m.ik_error:
                say('pick', tag, 'above-grasp unreachable at yaw %.0f' % yaw)
                ai, k = ai + 1, 0
                continue
            m1 = mv(arm, Go, KEEP, 'line', tag + ':down', roll=GROLL, yaw=yaw)
            m2 = None if blocked_short(m1) else mv(arm, G, KEEP, 'line', tag + ':in', roll=GROLL, yaw=yaw)
            if blocked_short(m1) or (m1 is not None and m1.ik_error) or blocked_short(m2):
                say('pick', tag, 'approach blocked at yaw %.0f: next azimuth' % yaw)
                mv(arm, np.array(arm_st(arm).tcp_pos) + [0, 0, 0.05], KEEP, 'line', tag + ':up', keep=True)
                if ai == 0 and away is None:
                    NEAR_FAIL.append(b['xyz'][:2].copy())
                refine(b, arm, tag + ':rb')
                ai, k = ai + 1, 0
                continue
            g = grip(arm, CLOSE)
            PICK['contact'] = True
            if g is None:
                return None
            note_budget(g)
            st = arm_st(arm)
            say('pick', tag, 'try', total, 'az', ai, 'G', f3(G), 'holding', g.holding, 'width', g.width_m,
                'open %.3f' % g.opening, 'pyr %.0f %.0f %.0f' % (st.pitch, st.yaw, st.roll), 'D %.3f' % D)
            if (switch and g.holding and g.width_m is not None and g.width_m >= THICK_W and D < BIG_D):
                say('pick', tag, 'thick rim (%.4f): switching to the deep side grasp' % g.width_m)
                grip(arm, OPEN, PRE_OPEN)
                mv(arm, G + [u[0] * APPROACH_OUT, u[1] * APPROACH_OUT, 0.003], KEEP, 'line', tag + ':out', keep=True)
                mv(arm, G + [u[0] * APPROACH_OUT, u[1] * APPROACH_OUT, 0.05], KEEP, 'line', tag + ':retreat', keep=True)
                return 'THICK'
            if (tag.startswith('fix') and g.holding and g.width_m is not None and g.width_m < 0.006 and D >= 0.15
                    and not deeper_done):
                # only the lip between the pads (heavy 16 cm bowls drop it at the lift): take it 5 mm deeper
                say('pick', tag, 'lip-only pinch (%.4f): deeper' % g.width_m)
                deeper_done = True
                grip(arm, OPEN, PRE_OPEN if H >= 0.055 else PRE_OPEN_LOW)
                mv(arm, G + [u[0] * APPROACH_OUT, u[1] * APPROACH_OUT, 0.003], KEEP, 'line', tag + ':out', keep=True)
                mv(arm, G + [u[0] * APPROACH_OUT, u[1] * APPROACH_OUT, 0.05], KEEP, 'line', tag + ':retreat', keep=True)
                continue
            if g.holding and g.width_m is not None and 0.003 <= g.width_m <= 0.045:
                mv(arm, G + [0, 0, 0.025], CLOSE, 'line', tag + ':lift1', keep=True)
                op = arm_st(arm).gripper
                say('pick', tag, 'after lift1 opening %.3f' % op)
                if op > HOLD_MIN:
                    off = np.array([u[0], u[1], 0.0]) * (D / 2 - 0.0055)
                    return dict(mode='near', G=G, off=off, u=u, top=top, H=H, dep=dep, D=D)
                say('pick', tag, 'lost after lift1')
                mv(arm, np.array(arm_st(arm).tcp_pos) + [0, 0, 0.04], CLOSE, 'line', tag + ':retreat', keep=True)
                grip(arm, OPEN, PRE_OPEN)
                refine(b, arm, tag + ':re')
                deeper_done = True
                k = 3 if k < 3 else k + 1      # slipped: go deeper next
                continue
            mv(arm, G + [u[0] * APPROACH_OUT, u[1] * APPROACH_OUT, 0.005], CLOSE, 'line', tag + ':out', keep=True)
            mv(arm, G + [u[0] * APPROACH_OUT, u[1] * APPROACH_OUT, 0.05], CLOSE, 'line', tag + ':retreat', keep=True)
            misses += 1
            k += 1
            if misses == 2:
                # the bowl may have been pushed: measure it again, then try the other azimuth
                grip(arm, OPEN)
                refine(b, arm, tag + ':rm')
                if ai == 0 and away is None:
                    NEAR_FAIL.append(b['xyz'][:2].copy())
                ai, k = ai + 1, 0
        return None


    VT_D = 9.000                           # rim diameter from which the vertical pinch + re-tilt is used (16-18 cm bowls)


    VT_IN = 0.008                          # vertical pinch: grasp point inside the near rim's outer edge


    VT_OPEN = 0.50                         # opening before the vertical pinch (fingers 2.8 cm either side)


    VT_TILT = 30.0                         # turn of the gripper towards the bowl centre after the lift (pitch 90 -> 60)


    def vt_depth(H):
        return 0.016 if H >= 0.055 else 0.013


    def pick_vtilt(b, arm, tag):
        tries = [(0.0, 0.0), (0.006, 0.0), (-0.006, 0.0), (0.0, 0.004)]
        u = np.array([0.0, -1.0])
        misses = 0
        for k, (dr, dz) in enumerate(tries):
            top, D = eff_top(b), eff_D(b)
            H = top - TZ
            dep = vt_depth(H) + dz
            rr = D / 2 - VT_IN - dr
            G = np.array([b['xyz'][0] + rr * u[0], b['xyz'][1] + rr * u[1], max(top - dep, TZ + 0.025)])
            g = grip(arm, OPEN, VT_OPEN)
            note_budget(g)
            m = mv_seg(arm, G + [0, 0, 0.07], KEEP, 'auto', tag + ':v-above', roll=GROLL, pitch=90.0)
            if m is None or m.ik_error:
                say('pick', tag, 'vertical above-grasp unreachable')
                return None
            m = mv(arm, G, KEEP, 'line', tag + ':v-down', roll=GROLL, pitch=90.0)
            if blocked_short(m):
                say('pick', tag, 'vertical descent blocked')
                mv(arm, np.array(arm_st(arm).tcp_pos) + [0, 0, 0.05], KEEP, 'line', tag + ':v-up', keep=True)
                refine(b, arm, tag + ':vb')
                continue
            g = grip(arm, CLOSE)
            PICK['contact'] = True
            if g is None:
                return None
            note_budget(g)
            st = arm_st(arm)
            say('pick', tag, 'vertical try', k, 'G', f3(G), 'holding', g.holding, 'width', g.width_m,
                'open %.3f' % g.opening, 'pyr %.0f %.0f %.0f' % (st.pitch, st.yaw, st.roll), 'D %.3f' % D)
            if g.holding and g.width_m is not None and 0.004 <= g.width_m <= 0.045:
                Gl = G + [0, 0, 0.03]
                mv(arm, Gl, CLOSE, 'line', tag + ':v-lift1', keep=True)
                op1 = arm_st(arm).gripper
                # turn towards the bowl centre in 10 deg steps while the hold keeps at least 40% of its opening
                # (16 cm heavy bowls keep ~50% at 30 deg; the thin-lipped model 5 drops to ~10%: it stops earlier)
                th, ops = 0.0, []
                if op1 > HOLD_MIN:
                    for stp in (10.0, 20.0, 30.0):
                        mv(arm, Gl, CLOSE, 'line', tag + ':v-turn', roll=GROLL, pitch=90.0 - stp)
                        op = arm_st(arm).gripper
                        ops.append(round(op, 3))
                        if op < max(0.4 * op1, 0.015):
                            mv(arm, Gl, CLOSE, 'line', tag + ':v-unturn', roll=GROLL, pitch=90.0 - th)
                            break
                        th = stp
                op2 = arm_st(arm).gripper
                say('pick', tag, 'vertical after lift %.3f turns %s -> %.0f deg, now %.3f' % (op1, ops, th, op2))
                if op2 > HOLD_MIN:
                    off = np.array([u[0], u[1], 0.0]) * rr
                    return dict(mode='near', G=G, off=off, u=u, top=top, H=H, dep=dep, D=D, pitch=90.0 - th,
                                extra=0.5 * D * math.sin(math.radians(VT_TILT - th)))
                say('pick', tag, 'vertical lost after the lift')
                grip(arm, OPEN)
                mv(arm, np.array(arm_st(arm).tcp_pos) + [0, 0, 0.04], OPEN, 'line', tag + ':v-retreat', keep=True)
                refine(b, arm, tag + ':vr')
                continue
            grip(arm, OPEN, VT_OPEN)
            mv(arm, G + [0, 0, 0.06], KEEP, 'line', tag + ':v-retreat', keep=True)
            misses += 1
            if misses == 2:
                refine(b, arm, tag + ':vm')
        return None


    def lift_to(arm, G, zc, tag, slow=False):
        """Straight up to zc; out of reach there: as high as possible, back towards the robot, then up."""
        if slow:
            z0 = float(arm_st(arm).tcp_pos[2])
            n = int((zc - z0) / 0.012)
            for k in range(1, n + 1):
                mv(arm, [G[0], G[1], z0 + 0.012 * k], CLOSE, 'line', tag + ':slift', keep=True)
        for z in (zc, zc - 0.02, zc - 0.04):
            m = mv(arm, [G[0], G[1], z], CLOSE, 'line', tag + ':lift', keep=True)
            if m is not None and not m.ik_error and m.dist_to_target_m < 0.02:
                break
        cur = np.array(arm_st(arm).tcp_pos)
        if cur[2] < zc - 0.006:
            mv(arm, [cur[0], cur[1] - 0.07, cur[2]], CLOSE, 'line', tag + ':back', keep=True)
            mv(arm, [cur[0], cur[1] - 0.07, zc], CLOSE, 'line', tag + ':lift2', keep=True)


    def tilt_vec(s, a_deg, al, be):
        """Offset from the grip of a point at radial distance al (towards the far side) and height be above the grip,
        after the bowl turned far side down by a about the horizontal axis across the pinch."""
        a = math.radians(a_deg)
        return np.array([-s * (al * math.cos(a) + be * math.sin(a)), 0.0, -al * math.sin(a) + be * math.cos(a)])


    def place_side(arm, held, P, stack_top, zc, tag, on_table=False):
        s = SIDE[arm]
        rg = held['rg']
        gx = P[0] + s * (rg - (0.0 if on_table else S_INWARD))
        a = held.get('tilt')
        steep = (a is not None and a > 50 and not on_table)
        if steep:
            H, dep = held['H'], held['dep']
            cvec = tilt_vec(s, a, rg, dep - 0.5 * H)
            gx = P[0] - cvec[0]
            low = min(tilt_vec(s, a, 2 * rg, dep)[2], tilt_vec(s, a, rg + 0.3 * held['D'], dep - H)[2])
            zr_steep = stack_top - H + 0.010 + 0.015 - low
            say('place', tag, 'steep bowl (%d deg): grip x %.3f, release z %.3f' % (a, gx, zr_steep))
        gy = P[1]
        Gp = np.array([gx, gy, max(zc, zr_steep + 0.01) if steep else zc])
        slow = MODE['deep'] and not MODE['side']
        m = mv_seg(arm, Gp, CLOSE, 'line', tag + ':carry', roll=0.0, seg=(0.04 if slow else 0.24))
        if m is None or m.ik_error:
            m = mv_seg(arm, Gp, CLOSE, 'auto', tag + ':carry-auto', roll=0.0)
        op = arm_st(arm).gripper
        if op < HOLD_MIN:
            say('place', tag, 'bowl lost during the carry (opening %.3f)' % op)
            grip(arm, OPEN)
            go_home(arm)
            return False
        if on_table:
            zr = TZ + held['H'] - held['dep'] + 0.015
        else:
            zr = stack_top + S_REL_ABOVE - held['dep']
        if steep:
            zr = max(zr_steep, stack_top + 0.01)
        m = mv(arm, [gx, gy, zr], CLOSE, 'line', tag + ':lower', roll=0.0)
        op = arm_st(arm).gripper
        say('place', tag, 'side at', f3([gx, gy, zr]), 'gripper %.3f' % op,
            'blocked' if (m is not None and m.blocked) else '')
        g = grip(arm, OPEN, 0.7)
        note_budget(g)
        cur = np.array(arm_st(arm).tcp_pos)
        mv(arm, cur + [0, 0, 0.07], KEEP, 'line', tag + ':up', roll=0.0)
        grip(arm, OPEN)
        go_home(arm)
        return bool(op >= HOLD_MIN)


    def place(arm, held, P, stack_top, zc, tag, on_table=False):
        if held.get('mode') == 'side':
            return place_side(arm, held, P, stack_top, zc, tag, on_table)
        off = held['off']
        gx = P[0] + off[0]
        gy = P[1] + off[1]
        Gp = np.array([gx, gy, zc])
        m = mv_seg(arm, Gp, CLOSE, 'line', tag + ':carry', keep=True)
        if m is None or m.ik_error:
            m = mv_seg(arm, Gp, CLOSE, 'auto', tag + ':carry-auto', keep=True)
        op = arm_st(arm).gripper
        if op < HOLD_MIN:
            say('place', tag, 'bowl lost during the carry (opening %.3f)' % op)
            grip(arm, OPEN)
            go_home(arm)
            return False
        if on_table:
            zr = TZ + held['H'] - held['dep'] + 0.012
        else:
            zr = stack_top + REL_ABOVE - held['dep']
        m = mv(arm, [gx, gy, zr], CLOSE, 'line', tag + ':lower', keep=True)
        if not on_table and not (m is not None and m.blocked):
            zlow = stack_top + 0.012 - held['dep']
            z = zr
            while z - 0.006 >= zlow - 1e-4:
                z -= 0.006
                m = mv(arm, [gx, gy, z], CLOSE, 'line', tag + ':ease', keep=True)
                if m is not None and m.blocked:
                    cur = np.array(arm_st(arm).tcp_pos)
                    mv(arm, cur + [0, 0, 0.003], CLOSE, 'line', tag + ':unload', keep=True)
                    say('place', tag, 'contact at z %.3f' % z)
                    break
            zr = z
        op = arm_st(arm).gripper
        say('place', tag, 'at', f3([gx, gy, zr]), 'gripper %.3f' % op,
            'blocked' if (m is not None and m.blocked) else '')
        g = grip(arm, OPEN, REL_OPEN)
        note_budget(g)
        cur = np.array(arm_st(arm).tcp_pos)
        u = held.get('u', np.array([0.0, -1.0]))
        bk = np.array([u[0] * 0.015, u[1] * 0.015, 0.0])
        mv(arm, cur + bk, KEEP, 'line', tag + ':back', keep=True)
        mv(arm, cur + bk + [0, 0, 0.06], KEEP, 'line', tag + ':up', keep=True)
        grip(arm, OPEN)
        go_home(arm)
        return bool(op >= HOLD_MIN)


    def transfer(b, arm, P, stack_top, others_tops, tag, on_table=False, avoid_stack=None):
        if not b.get('refined'):
            refine(b, arm, tag)
        if (tag.startswith('fix') and b.get('top_override') is None and b.get('wrist_top') is not None
                and b.get('wrist_clean') and not on_table):

            tw = b['wrist_top'] - WRIST_TOP_BIAS
            if tw > eff_top(b) + 0.012:
                b['top_override'] = min(tw, eff_top(b) + 0.06)
                say('raised bowl', tag, 'rim %.3f (single %.3f)' % (b['top_override'], EST['top'] or 0))
        H = eff_top(b) - TZ
        tops = ([stack_top] if stack_top is not None else []) + others_tops + [TZ + H]
        held = None
        PICK['contact'] = False
        if avoid_stack is None and tag.startswith('fix') and stack_top is not None and not on_table:
            avoid_stack = P
        away = stack_opposite(b, avoid_stack)
        if away is not None:
            held = pick(b, arm, tag, avoid_stack=avoid_stack)
            if held is None:
                held = pick_side(b, arm, tag + 's', deep=MODE['deep'] and not MODE['side'], avoid_stack=avoid_stack)
        elif MODE['side'] or MODE['deep']:
            held = pick_side(b, arm, tag, deep=not MODE['side'])
            if held is None and not MODE['side']:
                held = pick(b, arm, tag + 'n', switch=False)
        elif eff_D(b) >= VT_D:
            held = pick_vtilt(b, arm, tag + 'v')
            if held is None:
                held = pick(b, arm, tag, switch=False)
                if held is None:
                    say('near pinch failed: trying the side-rim grasp')
                    held = pick_side(b, arm, tag + 's', deep=False)
        else:
            held = pick(b, arm, tag, switch=not tag.startswith('fix'))
            if held == 'THICK':
                MODE['deep'] = True
                held = pick_side(b, arm, tag + 'd', deep=True)
                if held is None:
                    held = pick(b, arm, tag + 'n', switch=False)
            elif held is None:
                say('near pinch failed: trying the side-rim grasp')
                held = pick_side(b, arm, tag + 's', deep=False)
        if held is not None:
            if held['mode'] == 'side':
                zc = carry_z(tops, held['H'], held['dep'], held['D'], True)
            else:
                zc = carry_z(tops, held['H'], held['dep']) + held.get('extra', 0.0)
        if held is None:
            say('pick failed', tag, '' if PICK['contact'] else '(out of reach)')
            grip(arm, OPEN)
            go_home(arm)
            return False if PICK['contact'] else 'UNREACH'
        lift_to(arm, held['G'], zc, tag, slow=(held['mode'] == 'side' and MODE['deep'] and not MODE['side']))

        if arm_st(arm).gripper < HOLD_MIN:
            if away is None and held['mode'] == 'near' and 'pitch' not in held and held['u'][1] < 0:
                NEAR_FAIL.append(b['xyz'][:2].copy())
            say('dropped during lift', tag)
            grip(arm, OPEN)
            go_home(arm)
            return False
        return place(arm, held, P, stack_top, zc, tag, on_table)


    RELAY_SPOTS = [(0.0, -0.15), (0.08, -0.16), (-0.08, -0.16), (0.0, -0.20), (0.12, -0.18), (-0.12, -0.18),
                   (0.0, -0.07), (0.10, -0.08), (-0.10, -0.08), (0.0, -0.03)]


    CLEAR_BAND = lambda S: abs(S[0]) <= 0.02 and -0.10 <= S[1] <= -0.02


    def relay(b, P, stack_top, others, tag, v_direct, avoid=()):
        """Bowl b cannot be carried to the stack at P by one arm: the arm that reaches it puts it down on a free central
        spot, the other arm takes it from there to the stack."""
        top, D = eff_top(b), eff_D(b)
        zc = plan_zc([stack_top, top], top, D)
        cands = []
        for S in RELAY_SPOTS:
            if math.hypot(S[0] - P[0], S[1] - P[1]) < D + 0.03:
                continue
            if any(math.hypot(S[0] - q[0], S[1] - q[1]) < D + 0.02 for q in avoid):
                continue
            for A in (L, R):
                Bm = R if A == L else L
                vA, cA = job_viol(b, A, np.array([S[0], S[1], TZ + 0.03]), top, D, zc, on_table=True)
                sb = dict(xyz=np.array([S[0], S[1], b['xyz'][2]]))
                vB, cB = job_viol(sb, Bm, P, stack_top, D, zc)
                cands.append(((round(vA + vB, 3), cA + cB), S, A, Bm))
        cands.sort(key=lambda t: t[0])
        for key, S, A, Bm in cands[:10]:
            if key[0] >= v_direct - 0.2:
                break
            if not CLEAR_BAND(S) and not spot_free(S, D):
                continue
            say('relay', tag, 'via', S, A, '->', Bm, 'viol %.2f (direct %.2f)' % (key[0], v_direct))
            ok = transfer(b, A, np.array([S[0], S[1], TZ]), None, others, tag + 'r1', on_table=True,
                          avoid_stack=P if tag.startswith('fix') else None)
            if ok == 'UNREACH':
                continue
            if not ok:
                return False
            b['xyz'] = np.array([S[0], S[1], b['xyz'][2]])
            b['refined'] = False
            return transfer(b, Bm, P, stack_top, others, tag + 'r2') is True
        return None


    def measure_stack(P, arm, stack_top, tag):
        sb = dict(xyz=np.array(P, dtype=float), top_override=stack_top + NEST)
        ok = refine(sb, arm, tag, maxd=0.06, z_rim=stack_top + NEST)
        newP, newtop = np.array(P, dtype=float), stack_top + NEST
        if ok:
            newP = sb['xyz'].copy()
            sh = newP[:2] - np.array(P, dtype=float)[:2]
            n = float(np.linalg.norm(sh))
            if n > 0.012:
                newP[:2] = np.array(P, dtype=float)[:2] + sh * (0.012 / n)
                say('stack', tag, 'shift %.3f bounded to 0.012' % n)
            wt = sb.get('wrist_top')
            if wt is not None and stack_top - 0.004 < wt - WRIST_TOP_BIAS < stack_top + 0.04:
                newtop = max(stack_top + NEST, wt - WRIST_TOP_BIAS)
        say('stack', tag, f3(newP), 'top %.3f' % newtop)
        return newP, newtop


    STK = {'P': None, 'top': None}


    def classify(bowls):
        if EST['top'] is None:
            b = bowls[0]
            arm = best_view_arm(b, R if b['xyz'][0] > 0 else L)
            refine(b, arm, 'cls')
            go_home(arm)
            if b.get('box_D') is not None:
                EST['boxD'] = b['box_D']
        bd = EST.get('boxD')
        big = (EST['top'] is not None and EST['top'] - TZ >= BIG_H) or (bd is not None and bd >= BIG_D)
        MODE['side'] = bool(big)
        say('classify: top', EST['top'], 'boxD', bd, '-> side mode' if big else '-> near-rim pinch')


    REPL = {'n': 0}


    def replace_top(P, rnd):
        REPL['n'] += 1
        lower_top = STK['top'] - NEST
        b = dict(xyz=np.array(P, dtype=float), fix=True)
        arm, v = choose_arm(b, P, lower_top)
        ok = refine(b, arm, 'top%d' % rnd, maxd=0.06, z_rim=STK['top'])
        if not ok:
            say('replace top', rnd, 'no top bowl seen at the stack')
            go_home(arm)
            return
        wt = b.get('wrist_top')
        tb = (wt - WRIST_TOP_BIAS) if (wt is not None and b.get('wrist_clean')) else STK['top']
        b['top_override'] = min(max(tb, STK['top'] - 0.006), STK['top'] + 0.04)
        say('replace top', rnd, 'top bowl at', f3(b['xyz']), 'off %.3f' % float(np.linalg.norm(b['xyz'][:2] - P[:2])),
            'rim %.3f (stack %.3f)' % (b['top_override'], STK['top']), 'arm', arm)
        ok = transfer(b, arm, P, lower_top, [], 'fixtop%d' % rnd)
        say('replace top', rnd, 'result', ok)


    def configure_stack(position, top, count=1):
        """Set the selected stack's measured position/top and interpreted bowl count."""
        STK.update(P=np.asarray(position, float), top=float(top), n=count)
        return STK


    def update_stack(P, arm, stack_top, tag):
        """Use the original active measurement to update the selected stack geometry."""
        P, stack_top = measure_stack(P, arm, stack_top, tag)
        STK['P'], STK['top'] = P, stack_top
        return P, stack_top
    _value_getters = {
        'table_z': (lambda: TZ),
        'staging_spots': (lambda: SPOTS),
        'grasp_mode': (lambda: MODE),
        'stack_state': (lambda: STK),
        'vessel_estimates': (lambda: EST),
        'nesting_offset': (lambda: NEST),
        'pick_log': (lambda: PICK),
        'realign_log': (lambda: REPL),
        'spot_valid': (lambda: SPOT_OK),
    }
    def workspace_info():
        """Return current nominal workspace geometry and live episode-local skill state."""
        return {k: g() for k, g in _value_getters.items()}
    _fn_configure_stack = configure_stack
    _fn_configure_stack.__name__ = 'configure_stack'
    _fn_configure_stack.__doc__ = 'Register the selected target stack position, top height, and vessel count.'
    _fn_detect_vessels_head = find_bowls_head
    _fn_detect_vessels_head.__name__ = 'detect_vessels_head'
    _fn_detect_vessels_head.__doc__ = 'Detect open-rim vessels on the tabletop from the head camera.'
    _fn_estimate_vessel_models = model_estimates
    _fn_estimate_vessel_models.__name__ = 'estimate_vessel_models'
    _fn_estimate_vessel_models.__doc__ = 'Estimate vessel rim diameters and heights from head detections.'
    _fn_plan_staging_spot = plan_spot
    _fn_plan_staging_spot.__name__ = 'plan_staging_spot'
    _fn_plan_staging_spot.__doc__ = 'Select a central staging spot minimizing reachability violations.'
    _fn_select_arm = choose_arm
    _fn_select_arm.__name__ = 'select_arm'
    _fn_select_arm.__doc__ = 'Choose the best arm and grasp configuration to move vessel b onto stack P.'
    _fn_classify_vessels = classify
    _fn_classify_vessels.__name__ = 'classify_vessels'
    _fn_classify_vessels.__doc__ = 'Inspect vessels to select top-rim vs side-rim grasp geometry.'
    _fn_update_stack = update_stack
    _fn_update_stack.__name__ = 'update_stack'
    _fn_update_stack.__doc__ = 'Actively measure and update the selected stack center and top height.'
    _fn_transfer_vessel = transfer
    _fn_transfer_vessel.__name__ = 'transfer_vessel'
    _fn_transfer_vessel.__doc__ = 'Grasp a vessel by its rim, carry over stack P avoiding obstacles, and nest it.'
    _fn_relay_vessel = relay
    _fn_relay_vessel.__name__ = 'relay_vessel'
    _fn_relay_vessel.__doc__ = 'Transfer an out-of-reach vessel via a free central staging point for the opposite arm.'
    _fn_realign_top_vessel = replace_top
    _fn_realign_top_vessel.__name__ = 'realign_top_vessel'
    _fn_realign_top_vessel.__doc__ = 'Re-measure, re-grasp at its rim, and re-center an off-center top vessel on stack P.'
    _fn_clear_arms = arms_aside
    _fn_clear_arms.__name__ = 'clear_arms'
    _fn_clear_arms.__doc__ = 'Move both arms outward to clear the head camera view.'
    _fn_measure_stack = measure_stack
    _fn_measure_stack.__name__ = 'measure_stack'
    _fn_measure_stack.__doc__ = 'Move an arm over the stack and measure its top surface height.'
    return {'queries': {'workspace_info': workspace_info, 'configure_stack': _fn_configure_stack, 'detect_vessels_head': _fn_detect_vessels_head, 'estimate_vessel_models': _fn_estimate_vessel_models, 'plan_staging_spot': _fn_plan_staging_spot, 'select_arm': _fn_select_arm}, 'actions': {'classify_vessels': _fn_classify_vessels, 'update_stack': _fn_update_stack, 'transfer_vessel': _fn_transfer_vessel, 'relay_vessel': _fn_relay_vessel, 'realign_top_vessel': _fn_realign_top_vessel, 'clear_arms': _fn_clear_arms, 'measure_stack': _fn_measure_stack}, 'values': _value_getters}


def _build_upright_ordering(robo, emit, inputs):
    print = emit
    TABLE_Z = 0.765


    HEIGHTS = [0.050, 0.070, 0.090, 0.110, 0.130]


    LOOK_PITCH = 60.0   # at pitch 60 the wrist camera looks straight down, 7.75 cm above and 1.4 cm ahead


    CAM_UP, CAM_AHEAD = 0.0775, 0.014


    LOOK_H = [0.29, 0.26, 0.23, 0.20]   # camera heights above the table for the looks (first that is reached)


    ZONE_X = (-0.49, 0.49)


    ZONE_Y = (-0.30, -0.01)


    LIM = [1050]


    NA = [0]


    KIND = ["doll"]


    KINDS = {
        "duck": ["yellow duck", "rubber duck", "yellow rubber duck", "small yellow duck", "large yellow duck",
                 "the smallest yellow duck", "the largest yellow duck", "tiny yellow duck", "yellow duck toy"],
        "doll": ["nesting doll", "matryoshka doll", "gold figurine", "red and white doll", "red nesting doll",
                 "green and gold figurine", "small nesting doll", "large nesting doll", "the smallest nesting doll",
                 "the largest nesting doll", "red and gold doll", "tiny doll"],
        "penguin": ["penguin toy", "black and white penguin", "black and white nesting doll", "penguin doll",
                    "small penguin", "large penguin", "black and white owl", "the smallest penguin",
                    "the largest penguin", "black round toy"],
    }


    LOOK_PROMPTS = {"duck": ["yellow duck", "rubber duck", "toy", "yellow toy", "small yellow duck", "duck"],
                    "doll": ["nesting doll", "gold figurine", "the smallest nesting doll", "matryoshka doll", "doll",
                             "green and gold figurine", "red and white doll", "small nesting doll", "figurine", "toy",
                             "painted wooden doll", "green doll"],
                    "penguin": ["penguin toy", "black and white nesting doll", "black and white penguin", "doll",
                                "small penguin", "toy", "the smallest penguin", "figurine", "black and white owl", "nesting doll"]}


    TABLES = {"duck": [[2850, 5950, 10400, 16900, 26300]],
              "doll": [[1300, 2700, 4850, 8300, 13900], [1260, 2500, 4500, 7650, 11600], [2000, 3750, 7050, 10550, 15900]],
              "penguin": [[2000, 3750, 7050, 10550, 15900], [1300, 2700, 4850, 8300, 13900]]}


    OBL_BH = [60.0, 86.0, 118.0, 150.0, 187.0]


    OBL_PITCH, OBL_D = 30.0, 0.26


    def say(*a):
        print(" ".join(str(x) for x in a))


    def r3(v):
        return "(" + ",".join("%.3f" % float(c) for c in v) + ")"


    def count(r):
        try:
            NA[0] += int(r.steps_used or 0)
        except Exception:
            pass
        return r


    def mv(arm, xyz, pitch=None, yaw=None, roll=None, gripper=0, path="line", tag="", quiet=False):
        try:
            r = robo.move_to([float(xyz[0]), float(xyz[1]), float(xyz[2])], arm=arm, gripper=gripper,
                             pitch=pitch, yaw=yaw, roll=roll, path=path)
        except ValueError as e:
            say("  mv", tag, "ValueError", e)
            return None
        count(r)
        if not r.reached and not quiet:
            say("  mv %s %s %s %s d=%.3f%s%s" % (tag, arm, path, r3(xyz), r.dist_to_target_m,
                " ik" if r.ik_error else "", " BLK" if r.blocked else ""))
        return r


    def mv_try(arm, xyz, pitch=None, yaw=None, roll=None, gripper=0, tag=""):
        """line first, then auto"""
        r = mv(arm, xyz, pitch, yaw, roll, gripper, "line", tag, quiet=True)
        if r is not None and (r.reached or r.steps_used > 0 and r.dist_to_target_m < 0.02):
            return r
        if r is None or r.steps_used == 0:
            r = mv(arm, xyz, pitch, yaw, roll, gripper, "auto", tag + "/a")
        return r


    def ok(r, tol=0.02):
        return r is not None and (r.reached or r.dist_to_target_m < tol)


    def grip(arm, cmd, opening=None):
        try:
            if opening is None:
                g = robo.set_gripper(arm, cmd)
            else:
                g = robo.set_gripper(arm, cmd, opening=opening)
            count(g)
            try:
                if g.step is not None:
                    NA[0] = max(NA[0], int(g.step))
                if g.step_limit:
                    LIM[0] = int(g.step_limit)
            except Exception:
                pass
            return g
        except Exception as e:
            say("  grip err", e)
            return None


    AT_SURVEY = {"left": False, "right": False}


    def cam_mats(cam):
        meta = robo.camera_meta(cam)
        return np.array(meta["intrinsic_matrix"], float), np.array(meta["extrinsic_matrix"], float)


    def project(K, Tm, P):
        """world point -> (row, col, depth)"""
        P = np.asarray(P, float)
        pc = (P - Tm[:3, 3]) @ Tm[:3, :3]
        z = -pc[..., 2]
        u = K[0, 2] + K[0, 0] * pc[..., 0] / z
        v = K[1, 2] - K[1, 1] * pc[..., 1] / z
        return v, u, z


    def ray_plane(K, Tm, row, col, zp):
        d = np.array([(col - K[0, 2]) / K[0, 0], -(row - K[1, 2]) / K[1, 1], -1.0])
        dw = Tm[:3, :3] @ d
        o = Tm[:3, 3]
        if abs(dw[2]) < 1e-6:
            return None
        s = (zp - o[2]) / dw[2]
        if s <= 0:
            return None
        return o + s * dw


    class Doll:
        def __init__(self, xyz, obs):
            self.x, self.y = float(xyz[0]), float(xyz[1])
            self.obs = [obs]
            self.h = None        # measured height (locate)
            self.L = None
            self.W = None
            self.score = obs.get("score") or 0.0
            self.prompt = obs.get("prompt")
            self.sam = None      # SAM3 mask area seen straight down from LOOK_H[0] (scaled)
            self.blob = None     # colour-blob area, same scale
            self.looked = False
            self.fresh = False
            self.rank = None
            self.slot = None
            self.done = False
            self.src = obs.get("note") or "sweep"
            self.bh = None       # oblique-look mask box height (px at OBL_D)
            self.oarea = None

        def size3(self):
            h = self.h if self.h else 0.06
            L = self.L if self.L else 0.05
            W = self.W if self.W else 0.04
            return (h * max(L, 0.02) * max(W, 0.02)) ** (1.0 / 3.0)

        def hx(self):
            if self.rank is not None:
                return [0.020, 0.027, 0.034, 0.041, 0.049][self.rank]
            return 0.045

        def hy(self):
            if self.rank is not None:
                return [0.025, 0.034, 0.043, 0.053, 0.063][self.rank]
            return 0.06

        def height(self):
            if self.rank is not None:
                return HEIGHTS[self.rank]
            return self.h if self.h else 0.10

        def __repr__(self):
            return "D[r%s (%.3f,%.3f) sam=%s blob=%s h=%s s=%.2f]" % (self.rank, self.x, self.y,
                int(self.sam) if self.sam else "-", int(self.blob) if self.blob else "-",
                "%.3f" % self.h if self.h else "?", self.score)


    def in_zone(xyz):
        return ZONE_X[0] <= xyz[0] <= ZONE_X[1] and ZONE_Y[0] <= xyz[1] <= ZONE_Y[1]


    def sight_ok(s):
        if not s.found or s.center_xyz is None:
            return False
        if s.score is not None and s.score < 0.3:
            return False
        if not in_zone(s.center_xyz):
            return False
        if s.height_m is not None and (s.height_m < 0.025 or s.height_m > 0.20):
            return False
        if s.length_m is not None and s.length_m > 0.18:
            return False
        return True


    def obs_of(s, prompt, cam):
        return {"xyz": s.center_xyz, "h": s.height_m, "L": s.length_m, "W": s.width_m, "score": s.score,
                "views": s.views, "note": s.note, "prompt": prompt, "cam": cam, "top": s.top_z}


    def add_obs(dolls, s, prompt, cam, merge=0.045):
        o = obs_of(s, prompt, cam)
        best, bd = None, 1e9
        for d in dolls:
            dd = math.hypot(d.x - s.center_xyz[0], d.y - s.center_xyz[1])
            if dd < bd:
                best, bd = d, dd
        if best is not None and bd < merge:
            best.obs.append(o)
            good = (o["views"] or 1) >= 2 and not o["note"]
            if good and (o["score"] or 0) > best.score - 0.2:
                best.x, best.y = float(s.center_xyz[0]), float(s.center_xyz[1])
            if (o["score"] or 0) > best.score:
                best.score, best.prompt = o["score"], prompt
            return False
        dolls.append(Doll(s.center_xyz, o))
        return True


    def safe_locate(prompt, cam):
        try:
            return robo.locate(prompt, camera=cam)
        except Exception as e:
            say("  locate err", prompt, cam, e)
            return None


    def safe_segment(prompt, cam):
        try:
            return robo.segment(prompt, camera=cam)
        except Exception as e:
            say("  segment err", prompt, cam, e)
            return None


    def sweep(kind):
        dolls = []
        for cam in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
            for p in KINDS[kind]:
                s = safe_locate(p, cam)
                if s is not None and sight_ok(s):
                    new = add_obs(dolls, s, p, cam)
                    if new:
                        say("  new %s '%s' %s h=%.3f sc=%.2f v=%d" % (cam[4:], p, r3(s.center_xyz), s.height_m or 0,
                            s.score or 0, s.views))
            if len(dolls) >= 7:
                break
        for d in dolls:
            good = [o for o in d.obs if (o["views"] or 1) >= 2 and not o["note"] and o["h"]]
            src = good if good else [o for o in d.obs if o["h"]]
            if src:
                d.h = float(np.median([o["h"] for o in src]))
                d.L = float(np.median([o["L"] for o in src if o["L"]] or [0.05]))
                d.W = float(np.median([o["W"] for o in src if o["W"]] or [0.04]))
        return dolls


    FINGER_ROWS = 225


    def blob_at(img, rc, cr):
        """area / centroid of the not-table-coloured blob at pixel rc in a straight-down wrist image"""
        im = cv2.GaussianBlur(np.ascontiguousarray(img), (7, 7), 0)
        lab = cv2.cvtColor(im, cv2.COLOR_RGB2LAB).astype(np.float32)
        H, W = lab.shape[:2]
        excl = np.zeros((H, W), bool)
        excl[FINGER_ROWS:, :175] = True
        excl[FINGER_ROWS:, 465:] = True
        band = np.zeros((H, W), bool)
        band[:45, :] = True
        band[:, :45] = True
        band[:, W - 45:] = True
        band[H - 45:, :] = True
        band &= ~excl
        ref = np.median(lab[band], axis=0)
        d = np.sqrt(((lab - ref) ** 2 * np.array([0.35, 1.0, 1.0], np.float32)).sum(2))
        spread = float(np.percentile(d[band], 75))
        thr = max(14.0, 2.5 * spread)
        fg = ((d > thr) & ~excl).astype(np.uint8)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        n, lbl, stats, cents = cv2.connectedComponentsWithStats(fg, 8)
        r0, c0 = int(round(rc[0])), int(round(rc[1]))
        best = None
        for i in range(1, n):
            a = stats[i, cv2.CC_STAT_AREA]
            if a < 300:
                continue
            cy, cx = cents[i][1], cents[i][0]
            dist = math.hypot(cy - r0, cx - c0)
            inside = 0 <= r0 < H and 0 <= c0 < W and lbl[r0, c0] == i
            if not inside and dist > cr:
                continue
            q = (0 if inside else 1, dist)
            if best is None or q < best[0]:
                best = (q, a, (cy, cx), stats[i])
        if best is None:
            return None
        st = best[3]
        touches = st[cv2.CC_STAT_LEFT] <= 1 or st[cv2.CC_STAT_TOP] <= 1 or \
            st[cv2.CC_STAT_LEFT] + st[cv2.CC_STAT_WIDTH] >= W - 1 or st[cv2.CC_STAT_TOP] + st[cv2.CC_STAT_HEIGHT] >= H - 1
        return {"area": float(best[1]), "c": best[2], "w": int(st[cv2.CC_STAT_WIDTH]), "h": int(st[cv2.CC_STAT_HEIGHT]),
                "edge": bool(touches), "thr": thr}


    def look(d, kind, arm, keep_area=False):
        """straight-down wrist look at d from a fixed camera height; area + position"""
        cam = "cam_left_wrist" if arm == "left" else "cam_right_wrist"
        st = robo.state().arm(arm)
        if st.gripper > 0.88 or st.gripper < 0.80:
            grip(arm, robo.OPEN, opening=0.85)    # an opening < 0.9 makes the pose exact (no half turn)
        hc_used, r = None, None
        for hc in LOOK_H:
            r = mv_try(arm, [d.x, d.y - CAM_AHEAD, TABLE_Z + hc - CAM_UP], pitch=LOOK_PITCH, yaw=0.0, roll=0.0, tag="look")
            if ok(r, 0.015):
                hc_used = hc
                break
        if hc_used is None:
            say("  look: no pose for", d)
            return False
        try:
            K, Tm = cam_mats(cam)
            img = np.asarray(robo.image(cam))
        except Exception as e:
            say("  look err", e)
            return False
        cam_z = Tm[2, 3]
        hg = d.height() if d.rank is not None else 0.08
        exp = project(K, Tm, [d.x, d.y, TABLE_Z + 0.5 * hg])
        k = ((LOOK_H[0] - 0.04) / max(0.05, cam_z - TABLE_Z - 0.04)) ** 2   # area as if seen from LOOK_H[0]
        sam = None
        prompts = [d.prompt] + [p for p in LOOK_PROMPTS[kind] if p != d.prompt]
        for p in prompts[:10]:
            s = safe_segment(p, cam)
            if s is None or not s.found or s.centroid is None:
                continue
            off = math.hypot(s.centroid[0] - exp[0], s.centroid[1] - exp[1])
            if off < 75 and s.area_px > 600 and (s.score or 0) > 0.25:
                sam = (s.area_px, s.centroid, s.score, p, off)
                break
        b = blob_at(img, (exp[0], exp[1]), 75)
        # position from the mask centroid (camera nearly straight above: the height assumed hardly matters)
        src = None
        lim = 0.07
        used = False
        if sam is not None:
            src = sam[1]
        elif b is not None and not b["edge"] and blob_plausible(b["area"] * k, d, kind):
            src = b["c"]
            if d.rank is not None:
                lim = 0.02
        if src is not None:
            P = ray_plane(K, Tm, src[0], src[1], TABLE_Z + 0.5 * hg)
            if P is not None and math.hypot(P[0] - d.x, P[1] - d.y) < lim:
                d.x, d.y = float(P[0]), float(P[1])
                d.fresh = True
                used = True
        if not keep_area:
            d.sam = sam[0] * k if sam is not None else None
            d.blob = b["area"] * k if (b is not None and not b["edge"]) else None
            if sam is not None:
                d.prompt = sam[3]
            d.looked = True
        say("  look %s hc=%.2f sam=%s blob=%s -> (%.3f,%.3f)" % (arm[0], hc_used,
            "%d/%.2f/%dpx'%s'" % (sam[0], sam[2], sam[4], sam[3]) if sam else "-",
            "%d%s" % (b["area"], "E" if b["edge"] else "") if b else "-", d.x, d.y))
        if keep_area:
            return used
        return sam is not None or (b is not None and not b["edge"])


    def blob_plausible(a, d, kind):
        """a straight-down blob area (scaled to LOOK_H[0]) that the doll could have"""
        if d.rank is None:
            return area_ok(a, kind)
        lo = 0.45 * min(t[d.rank] for t in TABLES[kind])
        hi = 1.6 * max(t[d.rank] for t in TABLES[kind])
        return lo <= a <= hi


    def oblique(d, kind, arm, refine=False):
        """look at d from the front-above (camera 60 deg down, OBL_D from its middle): box height of a centred mask"""
        cam = "cam_left_wrist" if arm == "left" else "cam_right_wrist"
        hg = d.height() if d.rank is not None else 0.08
        M = np.array([d.x, d.y, TABLE_Z + 0.5 * hg])
        cp = math.radians(OBL_PITCH + 30.0)
        C = M - OBL_D * np.array([0.0, math.cos(cp), -math.sin(cp)])
        pr = math.radians(OBL_PITCH)
        off = -0.0601 * np.array([0, math.cos(pr), -math.sin(pr)]) + 0.0509 * np.array([0, math.sin(pr), math.cos(pr)])
        tcp = C - off
        r = mv_try(arm, list(tcp), pitch=OBL_PITCH, yaw=0.0, roll=0.0, tag="obl")
        gp_used = OBL_PITCH
        if not ok(r, 0.02):
            r = None
            for gp, D in ((42.0, 0.24), (50.0, 0.22)):
                cp2 = math.radians(gp + 30.0)
                C2 = M - D * np.array([0.0, math.cos(cp2), -math.sin(cp2)])
                pr2 = math.radians(gp)
                off2 = -0.0601 * np.array([0, math.cos(pr2), -math.sin(pr2)]) + 0.0509 * np.array([0, math.sin(pr2), math.cos(pr2)])
                r = mv_try(arm, list(C2 - off2), pitch=gp, yaw=0.0, roll=0.0, tag="obl2")
                if ok(r, 0.02):
                    gp_used = gp
                    break
            if not ok(r, 0.02):
                say("  obl: no pose", r3(tcp))
                return False
        try:
            K, Tm = cam_mats(cam)
        except Exception as e:
            say("  obl err", e)
            return False
        exp = project(K, Tm, M)
        dist = float(np.linalg.norm(M - Tm[:3, 3]))
        hit = None
        for p in ([d.prompt] + [q for q in KINDS[kind] if q != d.prompt])[:8]:
            sg = safe_segment(p, cam)
            if sg is None or not sg.found or sg.centroid is None or (sg.score or 0) < 0.5 or sg.box is None:
                continue
            o = math.hypot(sg.centroid[0] - exp[0], sg.centroid[1] - exp[1])
            if o > 60:
                continue
            try:
                bh = float(sg.box[3] - sg.box[1]) * dist / OBL_D
            except Exception:
                continue
            hit = (bh, sg.area_px * (dist / OBL_D) ** 2, sg.score, o, sg.centroid, p)
            break
        if hit is None:
            say("  obl (%.3f,%.3f): no centred mask" % (d.x, d.y))
            return False
        if gp_used == OBL_PITCH:
            d.bh, d.oarea = hit[0], hit[1]
        if not d.fresh or refine:
            h_est = d.height() if d.rank is not None else min(0.14, max(0.045, hit[0] / 1350.0))
            P = ray_plane(K, Tm, hit[4][0], hit[4][1], TABLE_Z + 0.5 * h_est)
            if P is not None and math.hypot(P[0] - d.x, P[1] - d.y) < 0.05:
                d.x, d.y = float(P[0]), float(P[1])
                d.fresh = True
        say("  obl%s (%.3f,%.3f) bh=%.0f a=%d sc=%.2f off=%dpx '%s'" % ("" if gp_used == OBL_PITCH else "@%d" % gp_used, d.x, d.y, hit[0], hit[1], hit[2] or 0, hit[3], hit[5]))
        return True


    def fit_table(vals, tab, sig=0.06, sprior=0.10):
        import itertools
        lv = [math.log(v) for v in vals]
        best = None
        for sub in itertools.combinations(range(5), len(vals)):
            lr = [math.log(tab[k]) for k in sub]
            c = sum(a - b for a, b in zip(lv, lr)) / (len(lv) + (sig / sprior) ** 2)
            res = sum((a - b - c) ** 2 for a, b in zip(lv, lr)) / sig ** 2 + (c / sprior) ** 2
            if best is None or res < best[0]:
                best = (res, sub, c)
        return best


    def fit_ranks(vals, kind):
        """vals: areas (sorted ascending) of some dolls; the increasing ranks that best fit one of the kind's
        absolute area tables (one free scale factor with a prior of ~12%)"""
        import itertools
        lv = [math.log(v) for v in vals]
        best = None
        for ti, tab in enumerate(TABLES[kind]):
            for sub in itertools.combinations(range(5), len(vals)):
                lr = [math.log(tab[k]) for k in sub]
                n = len(lv)
                c = sum(a - b for a, b in zip(lv, lr)) / (n + (0.05 / 0.12) ** 2)   # shrunk scale
                res = sum((a - b - c) ** 2 for a, b in zip(lv, lr)) / 0.05 ** 2 + (c / 0.12) ** 2
                if best is None or res < best[0]:
                    best = (res, sub, c, ti)
        return best


    def area_ok(a, kind):
        """a straight-down SAM3 area that some doll of the kind could have"""
        lo = min(t[0] for t in TABLES[kind]) * 0.55
        hi = max(t[4] for t in TABLES[kind]) * 1.45
        return lo <= a <= hi


    def rank_dolls(dolls, kind):
        n = len(dolls)
        if n != 5:
            order = sorted(dolls, key=lambda d: d.sam or (d.blob or 0) or d.size3() * 1e5)
            for k, d in enumerate(order):
                d.rank = k
            say("rank (n=%d) by area/size" % n)
            return order
        obl = sorted([d for d in dolls if d.bh and 45 < d.bh < 215], key=lambda d: d.bh)
        if kind != "duck" and len(obl) >= 3 and len(obl) < 5:
            # joint assignment: oblique box heights where measured, straight-down SAM areas against the kind's tables,
            # else the 3D height (weak); one shared scale for the box heights
            import itertools
            def cst(d, k, c):
                if d.bh and 45 < d.bh < 215:
                    return (math.log(d.bh / OBL_BH[k]) - c) ** 2 / 0.08 ** 2
                if d.sam and area_ok(d.sam, kind):
                    return min((math.log(d.sam / t[k])) ** 2 for t in TABLES[kind]) / 0.18 ** 2
                if d.h:
                    return (math.log(max(0.02, d.h) / HEIGHTS[k])) ** 2 / 0.5 ** 2
                return 0.0
            bestp = None
            for perm in itertools.permutations(range(5)):
                for c in (-0.06, -0.03, 0.0, 0.03, 0.06):
                    tot = sum(cst(d, k, c) for d, k in zip(dolls, perm)) + (c / 0.05) ** 2
                    if bestp is None or tot < bestp[0]:
                        bestp = (tot, perm, c)
            for d, k in zip(dolls, bestp[1]):
                d.rank = k
            say("rank jointly (cost %.1f, scale %.2f): %s" % (bestp[0], bestp[2], [(int(d.bh) if d.bh else None,
                int(d.sam) if d.sam else None, d.rank) for d in dolls]))
            return sorted(dolls, key=lambda d: d.rank)
        if kind != "duck" and len(obl) >= 3:
            fr = fit_table([d.bh for d in obl], OBL_BH)
            for d, k in zip(obl, fr[1]):
                d.rank = k
            rest = [d for d in dolls if d not in obl]
            free = [k for k in range(5) if k not in fr[1]]
            rest.sort(key=lambda d: d.sam or (d.size3() * 1e5))
            for d, k in zip(rest, free):
                d.rank = k
            say("rank by oblique box (fit %.1f): %s | rest %s" % (fr[0], [(int(d.bh), d.rank) for d in obl],
                [(d.sam, d.rank) for d in rest]))
            return sorted(dolls, key=lambda d: d.rank)
        meas = sorted([d for d in dolls if d.sam], key=lambda d: d.sam)
        # blob areas count as measurements only where they agree with SAM3 on the dolls that have both
        both = [d for d in dolls if d.sam and d.blob]
        rb = None
        if len(both) >= 2:
            rs = [d.sam / d.blob for d in both]
            med = float(np.median(rs))
            if all(abs(math.log(r / med)) < 0.2 for r in rs):
                rb = med
        extra = [d for d in dolls if not d.sam and d.blob and rb is not None and kind == "duck"]
        area = {id(d): d.sam for d in meas}
        for d in extra:
            area[id(d)] = d.blob * rb
        meas = sorted([d for d in dolls if id(d) in area], key=lambda d: area[id(d)])
        rest = sorted([d for d in dolls if id(d) not in area], key=lambda d: d.size3())
        if len(meas) == 5:
            ranks = [0, 1, 2, 3, 4]
            mode = "area"
        elif meas:
            fr = fit_ranks([area[id(d)] for d in meas], kind)
            ranks = list(fr[1])
            mode = "fit%.1f/t%d" % (fr[0], fr[3])
        else:
            ranks = []
            mode = "size3"
        for d, k in zip(meas, ranks):
            d.rank = k
        free = [k for k in range(5) if k not in ranks]
        for d, k in zip(rest, free):
            d.rank = k
        say("rank by %s (blob x%s): %s | rest %s" % (mode, "%.2f" % rb if rb else "-",
            [(int(area[id(d)]), d.rank) for d in meas], [(round(d.size3(), 3), d.rank) for d in rest]))
        return sorted(dolls, key=lambda d: d.rank)


    _ZX = [-0.22, -0.18, -0.15, -0.05, 0.05, 0.15, 0.25, 0.35, 0.45]


    _ZY = [-0.30, -0.25, -0.20, -0.15, -0.10, -0.05, 0.0]


    _ZT = [[0.78, 0.88, 0.92, 1.00, 1.04, 1.04, 1.06, 1.06, 1.04],
           [0.70, 0.86, 0.92, 1.00, 1.06, 1.08, 1.10, 1.10, 1.08],
           [0.70, 0.86, 0.90, 1.00, 1.06, 1.08, 1.10, 1.10, 1.08],
           [0.70, 0.82, 0.88, 1.00, 1.06, 1.10, 1.12, 1.12, 1.10],
           [0.70, 0.78, 0.84, 0.98, 1.04, 1.08, 1.10, 1.10, 1.08],
           [0.70, 0.70, 0.78, 0.94, 1.02, 1.06, 1.08, 1.08, 1.06],
           [0.70, 0.70, 0.78, 0.88, 0.98, 1.04, 1.06, 1.06, 1.04]]


    def zcap(arm, x, y):
        x = -x if arm == "left" else x
        if x < _ZX[0] - 0.01:
            return 0.70
        x = min(max(x, _ZX[0]), _ZX[-1])
        y = min(max(y, _ZY[0]), _ZY[-1])
        i = max(0, min(len(_ZX) - 2, int(np.searchsorted(_ZX, x) - 1)))
        j = max(0, min(len(_ZY) - 2, int(np.searchsorted(_ZY, y) - 1)))
        tx = (x - _ZX[i]) / (_ZX[i + 1] - _ZX[i])
        ty = (y - _ZY[j]) / (_ZY[j + 1] - _ZY[j])
        a = _ZT[j][i] * (1 - tx) + _ZT[j][i + 1] * tx
        b = _ZT[j + 1][i] * (1 - tx) + _ZT[j + 1][i + 1] * tx
        return a * (1 - ty) + b * ty


    CLUTTER = []


    def build_clutter(dolls):
        """grid cells (2 cm) of the table whose head-image pixels are not table-coloured, away from the dolls"""
        del CLUTTER[:]
        try:
            K, Tm = cam_mats("cam_head")
            img = np.asarray(robo.image("cam_head"))
        except Exception as e:
            say("  clutter err", e)
            return
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        bg = np.stack([cv2.medianBlur(np.ascontiguousarray(lab[:, :, c]), 61) for c in range(3)], 2)
        dd = np.sqrt(((lab.astype(np.float32) - bg.astype(np.float32)) ** 2).sum(2))
        fg = (dd > 28).astype(np.uint8)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        for dl in dolls:
            h = dl.height()
            v0, u0, _ = project(K, Tm, [dl.x, dl.y, TABLE_Z])
            v1, u1, _ = project(K, Tm, [dl.x, dl.y, TABLE_Z + h])
            r0 = int(min(v0, v1) - 14); r1 = int(max(v0, v1) + 14)
            c0 = int(min(u0, u1) - 32); c1 = int(max(u0, u1) + 32)
            fg[max(0, r0):max(0, r1), max(0, c0):max(0, c1)] = 0
        H, W = fg.shape
        for x in np.arange(-0.50, 0.501, 0.02):
            for y in np.arange(-0.32, 0.021, 0.02):
                v, u, _ = project(K, Tm, [x, y, TABLE_Z])
                r, c = int(round(float(v))), int(round(float(u)))
                if 2 <= r < H - 2 and 2 <= c < W - 2 and fg[r - 2:r + 3, c - 2:c + 3].mean() > 0.4:
                    CLUTTER.append((float(x), float(y)))
        say("clutter cells:", len(CLUTTER), sorted(set((round(x, 1), round(y, 1)) for x, y in CLUTTER))[:30])


    def body_r(o):
        if o.rank is None:
            return 0.05
        if KIND[0] == "doll":
            return [0.016, 0.022, 0.027, 0.033, 0.039][o.rank]
        return o.hy()


    GX = [round(-0.52 + 0.02 * i, 3) for i in range(53)]


    GY = [round(-0.30 + 0.02 * j, 3) for j in range(16)]


    def plan_carry(d, arm, rel, x0, y0, x1, y1, dolls):
        """-> (waypoints [(x, y)], zc, bad length) for carrying d from (x0, y0) to (x1, y1)"""
        others = [o for o in dolls if o is not d]
        rd = body_r(d)
        nx, ny = len(GX), len(GY)
        zmax = np.zeros((nx, ny))
        hobs = np.zeros((nx, ny))
        for i, x in enumerate(GX):
            for j, y in enumerate(GY):
                zmax[i, j] = zcap(arm, x, y) - 0.025
                h = 0.0
                for o in others:
                    if math.hypot(x - o.x, y - o.y) < rd + body_r(o) + 0.025:
                        h = max(h, o.height())
                if 0 < len(CLUTTER) < 80:
                    for cx, cy in CLUTTER:
                        if abs(x - cx) < rd + 0.02 and abs(y - cy) < rd + 0.02:
                            h = max(h, 0.07)
                hobs[i, j] = h
        zreq = TABLE_Z + rel + hobs + 0.03
        zreq = np.maximum(zreq, TABLE_Z + rel + 0.04)

        def cell(x, y):
            i = int(round((x - GX[0]) / 0.02)); j = int(round((y - GY[0]) / 0.02))
            return min(max(i, 0), nx - 1), min(max(j, 0), ny - 1)

        s0, s1 = cell(x0, y0), cell(x1, y1)

        # actions more lifting and lowering per carry); never below 7 cm (10 cm on cluttered tables) under the doll
        floor = TABLE_Z + rel + (0.07 if len(CLUTTER) < 80 else 0.10)
        zfull = float(max(zreq[s0], zreq[s1], floor))
        ztopr = float(min(zmax[s0], zmax[s1]))
        levels = sorted(set([round(float(v), 3) for v in np.arange(zfull, ztopr + 0.0001, 0.02)] + [round(ztopr, 3)]))
        if levels[0] > ztopr + 1e-6:
            levels = [round(ztopr, 3)]
        zlow = levels[0]
        best = None
        for zc in levels:
            bad = (zreq > zc + 1e-6) | (zmax < zc - 1e-6)
            dist = np.full((nx, ny), 1e9)
            prev = {}
            dist[s0] = 0.0
            pq = [(0.0, s0)]
            while pq:
                dv, c = heapq.heappop(pq)
                if dv > dist[c] + 1e-12:
                    continue
                if c == s1:
                    break
                i, j = c
                for di in (-1, 0, 1):
                    for dj in (-1, 0, 1):
                        if di == 0 and dj == 0:
                            continue
                        a, b = i + di, j + dj
                        if not (0 <= a < nx and 0 <= b < ny):
                            continue
                        L = 0.02 * math.hypot(di, dj)
                        w = L * (41.0 if bad[a, b] else 1.0)
                        if dv + w < dist[a, b] - 1e-12:
                            dist[a, b] = dv + w
                            prev[(a, b)] = c
                            heapq.heappush(pq, (dv + w, (a, b)))
            if dist[s1] >= 1e8:
                continue
            cells = [s1]
            while cells[-1] != s0:
                cells.append(prev[cells[-1]])
            cells.reverse()
            badlen = 0.0
            plen = 0.0
            for k in range(1, len(cells)):
                L = 0.02 * math.hypot(cells[k][0] - cells[k - 1][0], cells[k][1] - cells[k - 1][1])
                plen += L
                near_end = (math.hypot(GX[cells[k][0]] - x0, GY[cells[k][1]] - y0) < 0.045 or
                            math.hypot(GX[cells[k][0]] - x1, GY[cells[k][1]] - y1) < 0.045)
                if bad[cells[k]] and not near_end:
                    badlen += L
            key = (round(badlen, 2), plen + 2.0 * (zc - zlow))
            if best is None or key < best[0]:
                best = (key, cells, zc, badlen, bad)
            if badlen == 0.0 and plen < math.hypot(x1 - x0, y1 - y0) + 0.03:
                break
        if best is None:
            return [(x1, y1)], min(zmax[s0], zmax[s1]), 9.0
        _, cells, zc, badlen, bad = best
        pts = [(GX[i], GY[j]) for i, j in cells]
        pts[0] = (x0, y0)
        pts[-1] = (x1, y1)

        def seg_ok(p, q):
            n = max(2, int(math.hypot(q[0] - p[0], q[1] - p[1]) / 0.01))
            for t in range(1, n):
                x = p[0] + (q[0] - p[0]) * t / n
                y = p[1] + (q[1] - p[1]) * t / n
                if math.hypot(x - x0, y - y0) < 0.045 or math.hypot(x - x1, y - y1) < 0.045:
                    continue
                c = cell(x, y)
                if bad[c]:
                    return False
            return True

        out = []
        k = 0
        while k < len(pts) - 1:
            m = len(pts) - 1
            while m > k + 1 and not seg_ok(pts[k], pts[m]):
                m -= 1
            out.append(pts[m])
            k = m
        return out, float(zc), badlen


    def grasp_geom(d):
        h = d.height()
        rel = 0.80 * h                       # grasp point above the doll's bottom
        width = [0.028, 0.039, 0.050, 0.061, 0.072][d.rank] if d.rank is not None else 0.07
        # the two smallest: pinch near the centre of mass (44% / 50% of the height) so the carry cannot swing them
        # (a 5 cm doll pinched at its head turned ~30 deg in the grip and was put down tilted); the housing still
        # clears their tops there
        if d.rank == 0:
            rel, width = 0.022, 0.038
        elif d.rank == 1:
            rel, width = 0.035, 0.048
        opening = min(1.0, (width + 0.035) / 0.109)
        return rel, opening


    HEAD_KT = []


    def head_refine(d, kind):
        """position of d from a head-camera mask near where it should be (both arms must be clear of it)"""
        try:
            if not HEAD_KT:
                HEAD_KT.append(cam_mats("cam_head"))
            K, Tm = HEAD_KT[0]
        except Exception as e:
            say("  head_refine err", e)
            return False
        hg = d.height()
        exp = project(K, Tm, [d.x, d.y, TABLE_Z + 0.5 * hg])
        prompts = [d.prompt] + [p for p in KINDS[kind] if p != d.prompt][:9]
        for p in prompts:
            s = safe_segment(p, "cam_head")
            if s is None or not s.found or s.centroid is None or (s.score or 0) < 0.25 or s.area_px < 60:
                continue
            off = math.hypot(s.centroid[0] - exp[0], s.centroid[1] - exp[1])
            if off < 30:
                P = ray_plane(K, Tm, s.centroid[0], s.centroid[1], TABLE_Z + 0.5 * hg)
                if P is not None and math.hypot(P[0] - d.x, P[1] - d.y) < 0.05:
                    say("  head refine '%s' off=%dpx (%.3f,%.3f) -> (%.3f,%.3f)" % (p, off, d.x, d.y, P[0], P[1]))
                    d.x, d.y = float(P[0]), float(P[1])
                    return True
        say("  head refine: nothing near", d)
        return False


    def pick(d, arm, kind):
        rel, opening = grasp_geom(d)
        if not d.fresh:
            x0, y0 = d.x, d.y
            hok = head_refine(d, kind)
            if hok and math.hypot(d.x - x0, d.y - y0) < 0.010:
                d.fresh = True
        if not d.fresh:
            if not look(d, kind, arm, keep_area=True):
                say("  pick: no fresh look for", d, "(head %s)" % hok)
                if kind != "duck":
                    bh0, oa0 = d.bh, d.oarea
                    oblique(d, kind, arm, refine=True)
                    d.bh, d.oarea = bh0, oa0
        zg = TABLE_Z + rel
        grip(arm, robo.OPEN, opening=min(opening, 0.88) if opening < 0.9 else 1.0)
        za = max(zg + 0.05, TABLE_Z + d.height() + 0.03)
        if not AT_SURVEY[arm]:
            st = robo.state().arm(arm).tcp_pos
            if math.hypot(st[0] - d.x, st[1] - d.y) > 0.05 and st[2] > za + 0.03:
                mv_try(arm, [d.x, d.y, max(st[2], za)], pitch=LOOK_PITCH, yaw=0.0, roll=0.0, tag="over")
        r = mv_try(arm, [d.x, d.y, za], pitch=LOOK_PITCH, yaw=0.0, roll=0.0, tag="above")
        if not ok(r):
            say("  pick: above not reached", d)
            return None
        r = mv(arm, [d.x, d.y, zg], tag="down")
        if r is None or not ok(r, 0.015):
            say("  pick: descent failed", d, r.blocked if r else None)
            mv(arm, [d.x, d.y, za], tag="back-up")
            d.fresh = False
            return None
        g = grip(arm, robo.CLOSE)
        say("  grip %s op=%.3f w=%s hold=%s" % (arm, g.opening, g.width_m, g.holding))
        if not g.holding:
            grip(arm, robo.OPEN)
            mv(arm, [d.x, d.y, za], tag="miss-up")
            d.fresh = False
            return None
        return zg


    def place(d, arm, zg_pick, X, Y, dolls):
        rel = zg_pick - TABLE_Z
        x_from, y_from = d.x, d.y
        pts, zc, badlen = plan_carry(d, arm, rel, d.x, d.y, X, Y, dolls)
        say("  carry zc=%.3f via %s%s" % (zc, [(round(a, 2), round(b, 2)) for a, b in pts[:-1]],
                                          " BAD %.2f" % badlen if badlen > 0 else ""))
        zc = max(zc, zg_pick + 0.03)
        for k in range(5):
            r = mv(arm, [d.x, d.y, zc], gripper=robo.CLOSE, tag="lift")
            if ok(r, 0.03) or (r is not None and r.steps_used > 0):
                break
            zc -= 0.03
            if zc < zg_pick + 0.02:
                break
        try:
            gop = robo.state().arm(arm).gripper
        except Exception:
            gop = 1.0
        if gop < 0.008:
            say("  lift: gripper empty (%.3f): dropped" % gop)
            grip(arm, robo.OPEN)
            d.fresh = False
            return False
        r = None
        for (qx, qy) in pts:
            r = mv(arm, [qx, qy, zc], gripper=robo.CLOSE, tag="carry")
            if not ok(r, 0.02):
                r = mv(arm, [qx, qy, zc], gripper=robo.CLOSE, path="auto", tag="carry/a")
            if not ok(r, 0.02):
                break
        if not ok(r, 0.02):
            say("  carry failed; putting it down here")
            st = robo.state().arm(arm).tcp_pos
            X, Y = st[0], st[1]

        # (it hangs from the pad line, a pivot) is turned flat onto its base by the table instead of being let go tilted

        zp = TABLE_Z + rel + (0.006 if (d.rank is not None and d.rank <= 1) else -0.006)
        mv(arm, [X, Y, zp], gripper=robo.CLOSE, tag="lower", quiet=True)
        if d.rank is None or d.rank >= 2:
            grip(arm, robo.CLOSE)
        grip(arm, robo.OPEN)
        st = robo.state().arm(arm).tcp_pos
        mv(arm, [st[0], st[1], max(st[2] + 0.07, 0.97)], gripper=robo.OPEN, tag="release-up")
        AT_SURVEY[arm] = False
        d.x, d.y = float(X), float(Y)
        for o in dolls:
            if o is not d and (math.hypot(o.x - X, o.y - Y) < 0.17 or math.hypot(o.x - x_from, o.y - y_from) < 0.15):
                o.fresh = False
        d.fresh = False
        return True


    def arm_for(x):
        return "left" if x < 0 else "right"


    def verify_doll(d, kind):
        X, Yd = d.slot
        d.x, d.y = X, Yd
        d.fresh = False
        arm = arm_for(X)
        newbh = None
        if kind != "duck":
            bh0, oa0 = d.bh, d.oarea
            d.bh = None
            found = oblique(d, kind, arm, refine=True)
            newbh = d.bh
            d.bh, d.oarea = bh0, oa0
            if not found:
                found = look(d, kind, arm, keep_area=True)
        else:
            found = look(d, kind, arm, keep_area=True)
        if not found:
            return "missing", newbh
        if newbh is not None and newbh < 0.72 * OBL_BH[d.rank]:
            return "lying", newbh
        if abs(d.y - Yd) > 0.013 or abs(d.x - X) > 0.03:
            return "off", newbh
        return "ok", newbh


    def configure_kind(kind):
        """Select doll, duck or penguin for both grasp and carry-clearance models."""
        if kind not in ('doll', 'duck', 'penguin'):
            raise ValueError('Expected doll, duck or penguin')
        KIND[0] = kind
        return kind
    _value_getters = {
        'table_z': (lambda: TABLE_Z),
        'zone_x': (lambda: ZONE_X),
        'zone_y': (lambda: ZONE_Y),
        'profiles': (lambda: KINDS),
        'nominal_heights': (lambda: HEIGHTS),
        'look_prompts': (lambda: LOOK_PROMPTS),
        'surface_tables': (lambda: TABLES),
    }
    def workspace_info():
        """Return current nominal workspace geometry and live episode-local skill state."""
        return {k: g() for k, g in _value_getters.items()}
    _fn_configure_profile = configure_kind
    _fn_configure_profile.__name__ = 'configure_profile'
    _fn_configure_profile.__doc__ = 'Select the active upright object shape profile for grasp and clearance models.'
    _fn_sweep_upright_objects = sweep
    _fn_sweep_upright_objects.__name__ = 'sweep_upright_objects'
    _fn_sweep_upright_objects.__doc__ = 'Sweep the tabletop from the head view to detect upright objects.'
    _fn_rank_by_size = rank_dolls
    _fn_rank_by_size.__name__ = 'rank_by_size'
    _fn_rank_by_size.__doc__ = 'Rank detected upright objects from smallest to largest using measured geometry.'
    _fn_build_clutter_map = build_clutter
    _fn_build_clutter_map.__name__ = 'build_clutter_map'
    _fn_build_clutter_map.__doc__ = 'Build a 2 cm tabletop occupancy grid of non-target clutter.'
    _fn_grasp_geometry = grasp_geom
    _fn_grasp_geometry.__name__ = 'grasp_geometry'
    _fn_grasp_geometry.__doc__ = 'Compute grasp height and approach parameters for a detected upright object.'
    _fn_inspect_top_down = look
    _fn_inspect_top_down.__name__ = 'inspect_top_down'
    _fn_inspect_top_down.__doc__ = 'Capture a straight-down wrist view at fixed height to refine XY and area.'
    _fn_inspect_oblique = oblique
    _fn_inspect_oblique.__name__ = 'inspect_oblique'
    _fn_inspect_oblique.__doc__ = 'Capture an oblique wrist view to measure upright object height.'
    _fn_pick_upright = pick
    _fn_pick_upright.__name__ = 'pick_upright'
    _fn_pick_upright.__doc__ = 'Grasp an upright object cleanly without tipping nearby items.'
    _fn_place_upright = place
    _fn_place_upright.__name__ = 'place_upright'
    _fn_place_upright.__doc__ = 'Carry a held upright object along a clutter-free path to target (X, Y) and release.'
    _fn_verify_upright = verify_doll
    _fn_verify_upright.__name__ = 'verify_upright'
    _fn_verify_upright.__doc__ = "Verify an upright object's position and stability after placement."
    return {'queries': {'workspace_info': workspace_info, 'configure_profile': _fn_configure_profile, 'sweep_upright_objects': _fn_sweep_upright_objects, 'rank_by_size': _fn_rank_by_size, 'build_clutter_map': _fn_build_clutter_map, 'grasp_geometry': _fn_grasp_geometry}, 'actions': {'inspect_top_down': _fn_inspect_top_down, 'inspect_oblique': _fn_inspect_oblique, 'pick_upright': _fn_pick_upright, 'place_upright': _fn_place_upright, 'verify_upright': _fn_verify_upright}, 'values': _value_getters}


def _build_open_pickup(robo, emit, inputs):
    print = emit
    _bind_grasp_NAME = inputs['target_name']
    _bind_grasp_LIFT = inputs['lift_height']
    NAME = _bind_grasp_NAME
    LIFT = _bind_grasp_LIFT
    TABLE = 0.765


    BUDGET = 200


    USED = [0]


    LAST = ['right']


    BASE = {'left': (-0.30, -0.45), 'right': (0.30, -0.45)}


    SYN = [
        ('teddy bear', ['teddy bear', 'stuffed bear']),
        ('bunny', ['rabbit', 'stuffed rabbit', 'bunny']),
        ('puppy', ['puppy', 'stuffed dog']),
        ('doll', ['doll', 'toy figure', 'figurine', 'plush toy', 'cartoon toy']),
        ('dove', ['dove', 'bird', 'bird figurine', 'white bird']),
        ('owl', ['owl', 'owl figurine']),
        ('elephant', ['elephant', 'wooden elephant', 'elephant figurine']),
        ('figurine', ['figurine', 'statue']),
        ('corkscrew', ['corkscrew', 'bottle opener', 'wine opener']),
        ('hub', ['usb hub', 'adapter', 'dongle']),
        ('adapter', ['adapter', 'dongle']),
        ('correction tape', ['correction tape', 'tape dispenser', 'white plastic dispenser']),
        ('tape dispenser', ['tape dispenser', 'dispenser']),
        ('packing tape', ['tape roll', 'roll of tape', 'packing tape roll']),
        ('alarm clock', ['alarm clock', 'clock']),
        ('clock', ['clock']),
        ('whisk', ['whisk']),
        ('crimper', ['crimper', 'pliers', 'wire stripper']),
        ('trowel', ['trowel', 'garden trowel', 'small shovel']),
        ('spatula', ['spatula', 'turner']),
        ('shovel', ['shovel', 'spade', 'toy shovel']),
        ('highlighter', ['highlighter', 'marker']),
        ('smartwatch', ['smartwatch', 'watch', 'wristwatch']),
        ('watch', ['watch', 'wristwatch']),
        ('remote', ['remote control', 'remote']),
        ('noodle cup', ['noodle cup', 'instant noodle cup']),
        ('woven box', ['woven box', 'box', 'basket']),
        ('grapes', ['grapes', 'bunch of grapes']),
        ('tiara', ['tiara', 'crown']),
        ('compass', ['drawing compass', 'compass']),
        ('pepper', ['bell pepper', 'pepper']),
        ('waffle', ['waffle', 'cookie', 'biscuit']),
        ('cookie', ['cookie', 'biscuit']),
        ('shell', ['seashell', 'shell']),
        ('glue stick', ['glue stick', 'glue']),
        ('scissors', ['scissors']),
        ('car', ['toy car', 'car']),
        ('power bank', ['power bank', 'battery pack']),
        ('paint roller', ['paint roller', 'roller']),
    ]


    STOP_LEAD = {'and', 'with', 'the', 'a', 'an', 'of', 'c'}


    GENERIC = {'tool', 'bank', 'cluster', 'stick', 'tape', 'band', 'cup', 'box', 'toy', 'adapter', 'holder'}


    def has_word(text, key):
        return re.search(r'(^|[^a-z])' + re.escape(key) + r'($|[^a-z])', text) is not None


    def variants(name):
        """(prompt, weight) pairs, most specific first."""
        n = name.lower().strip()
        out = []

        def add(s, w):
            s = re.sub(r'\s+', ' ', s).strip()
            if s and s not in [p for p, _ in out]:
                out.append((s, w))
        n2 = n.replace('-', ' ')
        core = n2.split(' with ')[0]
        words = core.split()
        head = words[-1] if words else n2
        add(n, 1.0)
        add('the ' + n, 1.0)
        add(n2, 1.0)
        add('the ' + n2, 1.0)
        add(core, 0.95)
        late = []
        for i in range(1, len(words)):
            if words[i] in STOP_LEAD:
                continue
            s = ' '.join(words[i:])
            if len(words) - i == 1:
                late.append(s)
            else:
                add(s, 0.85)
        if head not in GENERIC:
            add('small ' + head, 0.8)
        for k, syns in SYN:
            if has_word(n2, k):
                for s in syns:
                    add(s, 0.7)
        for s in late:
            if s not in GENERIC:
                add(s, 0.6)
        return out


    PROMPTS = variants(NAME)


    def left_budget():
        return BUDGET - USED[0]


    class Done(Exception):
        pass


    def r3(v):
        return tuple(round(float(a), 3) for a in v)


    def mv(xyz, arm, g=0, pitch=None, yaw=None, roll=None, path='auto'):
        r = robo.move_to([float(v) for v in xyz], arm, gripper=g, pitch=pitch, yaw=yaw, roll=roll, path=path)
        USED[0] += int(r.steps_used or 0)
        print('  mv %s %s p=%s y=%s -> %s [%.0f,%.0f,%.0f] oe=%.0f ok=%s st=%d%s%s%s' % (
            arm[0], r3(xyz), pitch, None if yaw is None else round(yaw, 1), r3(r.final_xyz), r.pitch, r.yaw, r.roll,
            r.orientation_error_deg or 0, r.reached, r.steps_used, ' BLK' if r.blocked else '',
            (' ik=' + r.ik_error[:60]) if r.ik_error else '', (' note=' + r.note[:40]) if r.note else ''))
        if r.truncated:
            raise Done('truncated after move')
        return r


    def grip(arm, cmd, opening=None):
        if opening is None:
            g = robo.set_gripper(arm, cmd)
        else:
            g = robo.set_gripper(arm, cmd, opening=opening)
        USED[0] += int(g.steps_used or 0)
        if g.step is not None:
            USED[0] = max(USED[0], int(g.step))
        print('  grip %s %s -> %.3f hold=%s w=%s st=%d' % (arm[0], g.commanded, g.opening, g.holding,
                                                         None if g.width_m is None else round(g.width_m, 4), g.steps_used))
        if g.truncated:
            raise Done('truncated after grip')
        return g


    def go_home(arm):
        h = robo.home(arm)
        USED[0] += int(h.steps_used or 0)
        print('  home %s reached=%s st=%d' % (arm, h.reached, h.steps_used))
        if h.truncated:
            raise Done('truncated after home')
        return h


    def st(arm):
        s = robo.state()
        return s.left if arm == 'left' else s.right


    def line_yaw(a):
        """finger line angle in (-90, 90]"""
        a = wrap180(a)
        if a > 90:
            a -= 180
        if a <= -90:
            a += 180
        return a


    def nat_yaw(arm, x, y):
        """heading (yaw) pointing from the arm's base towards (x, y)"""
        bx, by = BASE[arm]
        return math.degrees(math.atan2(-(x - bx), (y - by)))


    def yaw_options(gy, nat):
        """the two headings with finger line gy, the one nearer the natural heading first"""
        a, b = wrap180(gy), wrap180(gy + 180)
        return [a, b] if abs(wrap180(a - nat)) <= abs(wrap180(b - nat)) else [b, a]


    def sight_str(s):
        if s is None:
            return 'err'
        if not s.found:
            return 'not found'
        c = None if s.center_xyz is None else r3(s.center_xyz)
        return 'sc=%.2f c=%s top=%s L=%s W=%s gy=%s px=%s v=%d%s' % (
            s.score or 0, c, None if s.top_z is None else round(s.top_z, 3),
            None if s.length_m is None else round(s.length_m, 3), None if s.width_m is None else round(s.width_m, 3),
            None if s.grasp_yaw is None else round(s.grasp_yaw, 1), s.centroid, s.views,
            (' note=' + s.note[:40]) if s.note else '')


    def loc(prompt, cam='cam_head', ms=0.1):
        try:
            return robo.locate(prompt, camera=cam, min_score=ms)
        except Exception as e:
            print('  locate error', prompt, cam, e)
            return None


    def good(s):
        return s is not None and s.found and s.center_xyz is not None


    def quality(s):
        """rank readings: two views without a note first"""
        q = (s.score or 0)
        if s.views >= 2:
            q += 0.5
            if not s.note:
                q += 0.3
        return q


    COLOR_WORDS = ['mint green', 'lavender', 'white', 'black', 'gray', 'grey', 'silver', 'metal', 'red', 'orange',
                   'yellow', 'golden', 'gold', 'green', 'blue', 'purple', 'pink', 'cream', 'creamy', 'brown', 'wooden']


    def named_colors(name):
        n = name.lower().replace('-', ' ')
        out = []
        for c in COLOR_WORDS:
            if has_word(n, c) and not any(c in o for o in out):
                out.append(c)
        return out


    COLORS = named_colors(NAME)


    def color_test(c, R, G, B):
        mx = np.maximum(np.maximum(R, G), B)
        mn = np.minimum(np.minimum(R, G), B)
        V = mx / 255.0
        S = (mx - mn) / np.maximum(mx, 1.0)
        d = np.maximum(mx - mn, 1e-6)
        H = np.where(mx == R, (60.0 * (G - B) / d) % 360.0,
                     np.where(mx == G, 60.0 * (B - R) / d + 120.0, 60.0 * (R - G) / d + 240.0))
        if c == 'white':
            return (V > 0.62) & (S < 0.22)
        if c == 'black':
            return V < 0.25
        if c in ('gray', 'grey', 'silver', 'metal'):
            return (S < 0.2) & (V > 0.2) & (V < 0.8)
        if c == 'red':
            return ((H < 20) | (H > 335)) & (S > 0.4) & (V > 0.25)
        if c == 'orange':
            return (H >= 12) & (H < 45) & (S > 0.45) & (V > 0.4)
        if c in ('yellow', 'golden', 'gold'):
            return (H >= 35) & (H < 70) & (S > 0.3) & (V > 0.35)
        if c in ('green', 'mint green'):
            return (H >= 75) & (H < 175) & (S > 0.12) & (V > 0.2)
        if c == 'blue':
            return (H >= 185) & (H < 255) & (S > 0.25) & (V > 0.2)
        if c in ('lavender', 'purple'):
            return (H >= 245) & (H < 310) & (S > 0.1) & (V > 0.3)
        if c == 'pink':
            return ((H >= 300) | (H < 15)) & (S > 0.15) & (S < 0.6) & (V > 0.5)
        if c in ('cream', 'creamy'):
            return (V > 0.6) & (S < 0.35) & (S > 0.05)
        if c in ('brown', 'wooden'):
            return (H >= 10) & (H < 50) & (S > 0.25) & (V > 0.15) & (V < 0.75)
        return None


    def color_factor(img, s):
        """x1.15 when the named colour is clearly at the reading's centroid, x0.8 when it is absent."""
        if not COLORS or img is None or s.centroid is None:
            return 1.0
        r, c = s.centroid
        rad = int(max(3, min(18, 0.3 * math.sqrt(max(s.area_px, 1)))))
        patch = img[max(0, r - rad):r + rad + 1, max(0, c - rad):c + rad + 1].reshape(-1, 3).astype(float)
        if patch.size == 0:
            return 1.0
        best = 0.0
        for col in COLORS:
            t = color_test(col, patch[:, 0], patch[:, 1], patch[:, 2])
            if t is not None:
                best = max(best, float(np.mean(t)))
        if best >= 0.25:
            return 1.15
        if best < 0.04:
            return 0.8
        return 1.0


    def reliability(s):
        f = 1.0 if s.views >= 2 else 0.7
        if s.note and 'arm' in s.note:
            f *= 0.6
        return f


    def scan(tag, cam='cam_head', nmax=10, sure=0.75, prompts=None):
        """run the prompt ladder on one camera; stop at a sure hit (weighted score, two views, no note)."""
        cands = []
        try:
            img = robo.image(cam)
        except Exception:
            img = None
        for i, (p, w) in enumerate((prompts or PROMPTS)[:nmax]):
            s = loc(p, cam)
            if s is not None and s.found:
                nt = s.note or ''
                nt = 'arm' if 'arm' in nt else ('1v' if 'one camera' in nt else ('rgh' if 'rough' in nt else nt[:10]))
                c = None if s.center_xyz is None else (round(s.center_xyz[0], 3), round(s.center_xyz[1], 3))
                print(' %s%s [%s] %.2f %s v%d %s' % (tag[0], cam[4], p, s.score or 0, c, s.views, nt))
            if not good(s):
                continue
            x, y, z = s.center_xyz
            if not (-0.6 < x < 0.6 and -0.32 < y < 0.2):
                continue
            cf = color_factor(img, s)
            c = {'p': p, 'w': w, 's': s, 'v': (s.score or 0) * w * reliability(s) * cf, 'cam': cam, 'tag': tag, 'cf': cf}
            cands.append(c)
            if (s.score or 0) * w >= sure and s.views >= 2 and not s.note and cf >= 1.0:
                c['sure'] = True
                break
        return cands


    def cluster(cands):
        """group readings of the same object by world position (any camera)."""
        groups = []
        for c in sorted(cands, key=lambda c: -quality(c['s'])):
            x, y = c['s'].center_xyz[:2]
            for g in groups:
                if math.hypot(x - g['xy'][0], y - g['xy'][1]) < 0.045:
                    g['m'].append(c)
                    break
            else:
                groups.append({'xy': (x, y), 'm': [c]})
        for g in groups:
            hits = len(set((c['p'], c['cam'], c['tag']) for c in g['m']))
            full = max([reliability(c['s']) for c in g['m'] if c['w'] >= 0.95 and (c['s'].score or 0) >= 0.3] or [0.0])
            g['v'] = max(c['v'] for c in g['m']) + min(0.3, 0.08 * (hits - 1)) + 0.25 * full
            g['best'] = max(g['m'], key=lambda c: quality(c['s']) + 0.3 * c['w'])
            g['prompt'] = max(g['m'], key=lambda c: c['v'] + (0.3 if c['cam'] == 'cam_head' else 0))['p']
            g['sure'] = any(c.get('sure') for c in g['m'])
        groups.sort(key=lambda g: -g['v'])
        return groups


    def refine(arm, prompt, ref_xy, maxd=0.05, wrist_first=False):
        """re-measure from where the arm is; keep the best reading close to the reference.
        wrist_first (the arm is right over the object): a wrist reading wins, keeping the head's height if it is better."""
        if wrist_first:
            w = loc(prompt, 'cam_%s_wrist' % arm, 0.1)
            print('  refine W %s' % sight_str(w))
            if good(w) and (w.score or 0) >= 0.2 and \
                    math.hypot(w.center_xyz[0] - ref_xy[0], w.center_xyz[1] - ref_xy[1]) <= maxd:
                return w
        best = None
        for cam in ('cam_head', 'cam_%s_wrist' % arm):
            s = loc(prompt, cam, 0.1)
            print('  refine %s %s' % (cam[4:9], sight_str(s)))
            if not good(s):
                continue
            d = math.hypot(s.center_xyz[0] - ref_xy[0], s.center_xyz[1] - ref_xy[1])
            if d > maxd:
                continue
            if s.views >= 2 and not s.note:
                return s
            if best is None or quality(s) > quality(best):
                best = s
        return best


    def lift(arm):
        """raise what the arm holds by LIFT + margin, keeping the gripper's orientation."""
        p = st(arm).tcp_pos
        z0 = p[2]
        bx, by = BASE[arm]
        dx, dy = p[0] - bx, p[1] - by
        d = math.hypot(dx, dy)
        k = max(-0.4, min(0.4, (0.36 - d) / max(d, 1e-6)))
        sx, sy = dx * k, dy * k
        tries = [(0, 0, LIFT + 0.06), (0, 0, LIFT + 0.035), (sx, sy, LIFT + 0.06), (0.5 * sx, 0.5 * sy, LIFT + 0.05)]
        m = None
        for ox, oy, dz in tries:
            m = mv([p[0] + ox, p[1] + oy, z0 + dz], arm, robo.CLOSE, path='line')
            if m.steps_used > 0:
                break
        else:
            # partial line (the IK says how far the line stays in reach)
            mm = re.search(r"leaves the arm's reach ([0-9.]+) m", m.ik_error or '')
            if mm and float(mm.group(1)) > 0.03:
                m = mv([p[0], p[1], z0 + float(mm.group(1)) - 0.005], arm, robo.CLOSE, path='line')
            for pt in (70, 55):
                q = st(arm).tcp_pos
                m = mv([q[0], q[1], z0 + LIFT + 0.05], arm, robo.CLOSE, pitch=pt, path='line')
                if m.steps_used > 0:
                    break
            else:
                go_home(arm)
        # not over yet: go further if the hold is still there
        if st(arm).gripper > 0.015:
            q = st(arm).tcp_pos
            if q[2] - z0 < LIFT + 0.04:
                for ox, oy in ((0, 0), (sx, sy)):
                    m2 = mv([q[0] + ox, q[1] + oy, z0 + LIFT + 0.06], arm, robo.CLOSE, path='line')
                    if m2.steps_used > 0:
                        break
        return st(arm).gripper


    def descend(arm, x, y, gz, pt, yw):
        m = mv([x, y, gz], arm, robo.OPEN, pitch=pt, yaw=yw, path='line')
        if m.steps_used == 0:
            m = mv([x, y, gz + 0.008], arm, robo.OPEN, pitch=pt, yaw=yw, path='line')
            if m.steps_used == 0:
                return None
        return m


    def grasp_z(top, pt, deeper=0.0):
        h = max(0.0, top - TABLE)
        zmin = 0.781 if pt >= 85 else 0.779
        return max(zmin, top - min(0.045, max(0.012, 0.45 * h)) - deeper)


    def hover_plans(arm, x, y, top, h, gy, W, L):
        nat = nat_yaw(arm, x, y)
        plans = []
        if y > 0.0 and h >= 0.025:
            plans += [(75, top + 0.06), (60, top + 0.06), (90, top + 0.045), (45, top + 0.06), (60, top + 0.04)]
        elif h < 0.025:
            plans += [(90, top + (0.05 if y > -0.03 else 0.07)), (90, top + 0.04), (90, top + 0.03), (75, top + 0.05),
                      (60, top + 0.05)]
        elif h < 0.07:
            plans += [(90, top + (0.05 if y > -0.03 else 0.07)), (90, top + 0.04), (75, top + 0.06), (60, top + 0.06),
                      (45, top + 0.06)]
        else:
            plans += [(90, top + 0.06), (90, top + 0.04), (75, top + 0.06), (75, top + 0.04), (60, top + 0.06),
                      (60, top + 0.04), (45, top + 0.05)]
        roundish = W > 0.7 * L or W < 0.07
        out = []
        for pt, hz in plans:
            hz = max(hz, 0.82)
            if pt == 90:
                yaws = [line_yaw(gy)]
                if roundish:
                    yaws.append(line_yaw(gy + 90))
            else:
                yaws = yaw_options(gy, nat)
                if roundish:
                    yaws += yaw_options(line_yaw(nat), nat)[:1] + yaw_options(gy + 90, nat)[:1]
            for yw in yaws:
                out.append((pt, yw, hz))
        return out


    def exact(m, tol_d=0.015, tol_o=5.0):
        return m.steps_used > 0 and m.dist_to_target_m < tol_d and (m.orientation_error_deg or 0) < tol_o


    def hover(arm, x, y, top, h, gy, W, L, skip=0):
        """go over the object with the first exactly reachable plan after `skip`; return (plan index, pt, yaw, hz)."""
        plans = hover_plans(arm, x, y, top, h, gy, W, L)
        for i, (pt, yw, hz) in enumerate(plans):
            if i < skip:
                continue
            if left_budget() < 30:
                return None
            m = mv([x, y, hz], arm, robo.OPEN, pitch=pt, yaw=yw)
            if exact(m):
                return i, pt, yw, hz
        return None


    def side_grasp(arm, x, y, top, h, low=False):
        """grasp of a tall object from the arm's side, fingers closing horizontally; low: near its foot."""
        zg = TABLE + (0.035 if low else max(0.03, min(0.6 * h, h - 0.025)))
        nat = nat_yaw(arm, x, y)
        for pt in (0, 15, 30):
            ux, uy = -math.sin(math.radians(nat)), math.cos(math.radians(nat))
            back = 0.10 if low else 0.09
            c = math.cos(math.radians(pt))
            pre = [x - back * c * ux, y - back * c * uy, zg + back * math.sin(math.radians(pt))]
            q = st(arm).tcp_pos
            if math.hypot(q[0] - pre[0], q[1] - pre[1]) > 0.05:
                # clear the object first: over the pre-grasp point, above the object's top
                mv([pre[0], pre[1], max(q[2], top + 0.05)], arm, robo.OPEN, pitch=pt, yaw=nat, roll=0)
            m = mv(pre, arm, robo.OPEN, pitch=pt, yaw=nat, roll=0, path='auto')
            if m.steps_used == 0 or m.dist_to_target_m > 0.025:
                continue
            m = mv([x, y, zg], arm, robo.OPEN, pitch=pt, yaw=nat, roll=0, path='line')
            if m.steps_used == 0:
                continue
            g = grip(arm, robo.CLOSE)
            if g.holding:
                return lift(arm)
            q = st(arm).tcp_pos
            mv([q[0] - 0.05 * ux, q[1] - 0.05 * uy, q[2] + 0.03], arm, robo.OPEN, path='line')
            return 0.0
        return None


    def deep_grasp(arm, x, y, top, h):
        """tall object whose rim stops a top descent (a tapered cup): pitch 60 from the arm's side, TCP on the
        object's axis at ~0.42 of its height where it is narrower; fingers close horizontally."""
        nat = nat_yaw(arm, x, y)
        zg = TABLE + max(0.035, 0.42 * h)
        for pt, yw in ((60, nat), (60, nat + 20), (60, nat - 20), (45, nat)):
            m = mv([x, y, top + 0.05], arm, robo.OPEN, pitch=pt, yaw=yw, roll=0)
            if not exact(m, 0.02, 6.0):
                continue
            print('  deep grasp p=%d y=%.0f z=%.3f' % (pt, yw, zg))
            m = mv([x, y, zg], arm, robo.OPEN, pitch=pt, yaw=yw, roll=0, path='line')
            if m.steps_used == 0:
                continue
            g = grip(arm, robo.CLOSE)
            if g.holding:
                return lift(arm)
            return 0.0
        return None


    def look_above(arm, x, y, top, prompt):
        """an uncertain reading: look straight down with the wrist camera from high up, then re-measure."""
        nat = nat_yaw(arm, x, y)
        ux, uy = -math.sin(math.radians(nat)), math.cos(math.radians(nat))
        for pt, z in ((60, 0.96), (60, 0.93), (45, 0.94)):
            m = mv([x - 0.014 * ux, y - 0.014 * uy, max(z, top + 0.08)], arm, robo.OPEN, pitch=pt, yaw=nat, roll=0)
            if m.steps_used > 0 and m.dist_to_target_m < 0.03:
                return refine(arm, prompt, (x, y), 0.07)
        return None


    def edge_point(arm, x, y, L, W, lad):
        """a point just inside the footprint edge nearest the arm, and the radial finger line there."""
        bx, by = BASE[arm]
        ux, uy = bx - x, by - y
        n = math.hypot(ux, uy)
        ux, uy = ux / n, uy / n
        th = math.radians(lad or 0.0)
        ca = abs(ux * math.cos(th) + uy * math.sin(th))
        sa = math.sqrt(max(0.0, 1 - ca * ca))
        half = 0.5 * (L * ca + W * sa)
        r = max(0.01, half - 0.007)
        return x + r * ux, y + r * uy, line_yaw(math.degrees(math.atan2(uy, ux)))


    def find_again(arm, prompt, ref_xy):
        r = refine(arm, prompt, ref_xy, 0.05, wrist_first=True)
        if r is None:
            r = refine(arm, prompt, ref_xy, 0.16)
        return r


    def attempt(cand, prompt, arm=None, no_look=False):
        s = cand
        x, y, _ = s.center_xyz
        top = s.top_z if s.top_z is not None else TABLE + 0.03
        W = s.width_m or 0.04
        L = s.length_m or W
        lad = s.long_axis_deg if s.long_axis_deg is not None else 0.0
        arm = arm or ('left' if x < 0 else 'right')
        LAST[0] = arm
        gy = line_yaw(s.grasp_yaw if s.grasp_yaw is not None else 0.0)
        h = max(0.0, top - TABLE)
        print('ATTEMPT arm=%s xy=(%.3f,%.3f) top=%.3f h=%.3f L=%.3f W=%.3f gy=%.1f used=%d' % (
            arm, x, y, top, h, L, W, gy, USED[0]))
        grip(arm, robo.OPEN)
        if not no_look and (s.views < 2 or (s.note and 'rough' in s.note)):
            r = look_above(arm, x, y, top, prompt)
            if r is not None:
                x, y, _ = r.center_xyz
                top = r.top_z if r.top_z is not None else top
                W = r.width_m or W
                L = r.length_m or L
                lad = r.long_axis_deg if r.long_axis_deg is not None else lad
                if r.grasp_yaw is not None:
                    gy = line_yaw(r.grasp_yaw)
                h = max(0.0, top - TABLE)
                print('  looked: xy=(%.3f,%.3f) top=%.3f L=%.3f W=%.3f gy=%.1f v=%d' % (x, y, top, L, W, gy, r.views))
        if h > 0.085 and W < 0.045:
            r = side_grasp(arm, x, y, top, h)
            if r is not None:
                return 'wrong' if r > 0.015 else 'miss'
        hv = hover(arm, x, y, top, h, gy, W, L)
        if hv is None:
            print('  no hover pose; side grasp')
            r = side_grasp(arm, x, y, top, h)
            if r is None:
                return 'unreachable'
            return 'wrong' if r > 0.015 else 'miss'
        pi, pt, yw, hz = hv
        r = refine(arm, prompt, (x, y), wrist_first=True)
        if r is not None:
            x, y, _ = r.center_xyz
            top = r.top_z if r.top_z is not None else top
            W = r.width_m or W
            L = r.length_m or L
            lad = r.long_axis_deg if r.long_axis_deg is not None else lad
            if r.grasp_yaw is not None:
                gy = line_yaw(r.grasp_yaw)
                yw = gy if pt == 90 else yaw_options(gy, yw)[0]
        deeper = 0.0
        mode = 'center'
        slips = 0
        shift = 0.0
        tried_side = False
        tried_deep = False
        for k in range(7):
            if left_budget() < 26:
                return 'budget'
            gx, gyy, gyaw = x, y, yw
            if mode == 'edge':
                gx, gyy, ely = edge_point(arm, x, y, L, W, lad)
                gyaw = ely if pt == 90 else yaw_options(ely, yw)[0]
                gz = max(0.781 if pt >= 85 else 0.779, top - 0.013)
                print('  edge pinch at (%.3f,%.3f) line %.1f' % (gx, gyy, gyaw))
                mv([gx, gyy, max(hz, top + 0.04)], arm, robo.OPEN, pitch=pt, yaw=gyaw)
            else:
                gz = grasp_z(top, pt, deeper)
                if shift:
                    gx += shift * math.cos(math.radians(lad))
                    gyy += shift * math.sin(math.radians(lad))
                    print('  shifted grasp (%.3f,%.3f)' % (gx, gyy))
                    mv([gx, gyy, max(hz, top + 0.04)], arm, robo.OPEN, pitch=pt, yaw=gyaw)
            m = descend(arm, gx, gyy, gz, pt, gyaw)
            if m is None or ((m.orientation_error_deg or 0) > 6 and not m.blocked):
                # this orientation cannot come down exactly here: back up, take the next plan
                print('  descent not exact: next plan')
                q = st(arm).tcp_pos
                mv([q[0], q[1], max(q[2], hz)], arm, robo.OPEN, path='line')
                hv = hover(arm, x, y, top, h, gy, W, L, skip=pi + 1)
                if hv is None:
                    return 'unreachable'
                pi, pt, yw, hz = hv
                mode = 'center'
                continue
            g = grip(arm, robo.CLOSE)
            blocked_high = m.blocked and m.final_xyz[2] > gz + 0.02
            thin = h < 0.03 or W < 0.025
            if g.holding or thin:
                hold = lift(arm)
                print('  after lift: gripper %.3f used=%d' % (hold, USED[0]))
                if hold > 0.015:
                    return 'wrong'
            q = st(arm).tcp_pos
            mv([q[0], q[1], max(q[2], hz)], arm, robo.OPEN, path='line')
            r = find_again(arm, prompt, (x, y))
            moved = False
            if r is not None:
                moved = math.hypot(r.center_xyz[0] - x, r.center_xyz[1] - y) > 0.03
                x, y, _ = r.center_xyz
                if r.top_z is not None:
                    top = r.top_z
                W = r.width_m or W
                L = r.length_m or L
                lad = r.long_axis_deg if r.long_axis_deg is not None else lad
                if r.grasp_yaw is not None and (moved or k == 0):
                    gy = line_yaw(r.grasp_yaw)
                    yw = gy if pt == 90 else yaw_options(gy, yw)[0]
            hh = max(0.0, top - TABLE)
            h = hh
            if moved:
                print('  it moved: start over there')
                mode, deeper, shift = 'center', 0.0, 0.0
            elif g.holding:
                slips += 1
                if L < 0.085 and pt == 90:
                    yw = wrap180(yw + 90)
                    print('  slipped: turning the finger line')
                else:
                    shift = (0.12 if slips == 1 else -0.12) * L
                    print('  slipped: shifting along the long axis')
            elif blocked_high and hh > 0.06 and not tried_deep:
                tried_deep = True
                r2 = deep_grasp(arm, x, y, top, hh)
                if r2 is not None and r2 > 0.015:
                    return 'wrong'
                q = st(arm).tcp_pos
                mv([q[0], q[1], max(q[2], top + 0.05)], arm, robo.OPEN, path='line')
            elif blocked_high:
                if W > 0.083 and hh > 0.06 and not tried_side:
                    tried_side = True
                    r2 = side_grasp(arm, x, y, top, hh, low=True)
                    if r2 is not None and r2 > 0.015:
                        return 'wrong'
                    q = st(arm).tcp_pos
                    mv([q[0], q[1], max(q[2], top + 0.05)], arm, robo.OPEN, path='line')
                elif W > 0.083 and mode != 'edge':
                    mode = 'edge'
                elif pt == 90:
                    yw = wrap180(yw + 90)
            elif mode != 'edge' and W > 0.083:
                mode = 'edge'
            else:
                mode = 'center'
                deeper = 0.004
            # come back over it before the next descent
            m = mv([x, y, max(hz, top + 0.04)], arm, robo.OPEN, pitch=pt, yaw=yw)
            if not exact(m):
                hv = hover(arm, x, y, top, h, gy, W, L)
                if hv is None:
                    return 'unreachable'
                pi, pt, yw, hz = hv
        return 'miss'


    def put_down(arm):
        q = st(arm).tcp_pos
        mv([q[0], q[1], max(0.80, q[2] - 0.12)], arm, robo.CLOSE, path='line')
        grip(arm, robo.OPEN)
        q2 = st(arm).tcp_pos
        mv([q2[0], q2[1], q2[2] + 0.08], arm, robo.OPEN, path='line')
    _value_getters = {
        'table_z': (lambda: TABLE),
        'prompt_list': (lambda: PROMPTS),
        'step_count': (lambda: USED),
    }
    def workspace_info():
        """Return current nominal workspace geometry and live episode-local skill state."""
        return {k: g() for k, g in _value_getters.items()}
    _fn_prompt_variants = variants
    _fn_prompt_variants.__name__ = 'prompt_variants'
    _fn_prompt_variants.__doc__ = 'Generate weighted text-prompt variants for a target description.'
    _fn_scan_candidates = scan
    _fn_scan_candidates.__name__ = 'scan_candidates'
    _fn_scan_candidates.__doc__ = 'Run the prompt ladder on a camera and stop on a high-confidence detection.'
    _fn_cluster_candidates = cluster
    _fn_cluster_candidates.__name__ = 'cluster_candidates'
    _fn_cluster_candidates.__doc__ = 'Cluster multi-view detections of the same object by world XY.'
    _fn_refine_candidate = refine
    _fn_refine_candidate.__name__ = 'refine_candidate'
    _fn_refine_candidate.__doc__ = 'Re-measure a candidate object near ref_xy from the current arm pose.'
    _fn_relocate_candidate = find_again
    _fn_relocate_candidate.__name__ = 'relocate_candidate'
    _fn_relocate_candidate.__doc__ = 'Search again near ref_xy if a candidate was displaced.'
    _fn_score_reading = quality
    _fn_score_reading.__name__ = 'score_reading'
    _fn_score_reading.__doc__ = 'Rank candidate readings preferring clean multi-view measurements.'
    _fn_attempt_pickup = attempt
    _fn_attempt_pickup.__name__ = 'attempt_pickup'
    _fn_attempt_pickup.__doc__ = 'Execute a wrist-refined grasp and lift on a candidate ObjectSight $ref (returned by scan_candidates/refine_candidate).'
    _fn_put_down = put_down
    _fn_put_down.__name__ = 'put_down'
    _fn_put_down.__doc__ = 'Lower a held object gently back onto the tabletop and release.'
    return {'queries': {'workspace_info': workspace_info, 'prompt_variants': _fn_prompt_variants, 'scan_candidates': _fn_scan_candidates, 'cluster_candidates': _fn_cluster_candidates, 'refine_candidate': _fn_refine_candidate, 'relocate_candidate': _fn_relocate_candidate, 'score_reading': _fn_score_reading}, 'actions': {'attempt_pickup': _fn_attempt_pickup, 'put_down': _fn_put_down}, 'values': _value_getters}


MODES = {'block_stacking': _build_block_stacking, 'color_ordered_stacking': _build_color_ordered_stacking, 'shell_covering': _build_shell_covering, 'structural_stacking': _build_structural_stacking, 'rim_stacking': _build_rim_stacking, 'upright_ordering': _build_upright_ordering, 'open_pickup': _build_open_pickup}
DEFAULT_MODE = None


def open_mode(mode, robo, emit, inputs):
    selected = DEFAULT_MODE if mode is None else mode
    if selected not in MODES:
        valid = ', '.join(sorted(MODES))
        raise ValueError(f'Unknown mode {selected!r}; choose one of: {valid}')
    return MODES[selected](robo, emit, inputs)
