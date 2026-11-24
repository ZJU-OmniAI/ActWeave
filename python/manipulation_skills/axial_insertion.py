# Copyright 2026 ActWeave Contributors.
# Portions adapted from PyRUA-Lean / PyRUA-RSI (Apache-2.0); see THIRD_PARTY_NOTICE
# and licenses/PyRUA-Lean.LICENSE.
"""Precision axial insertion into hole arrays, deep narrow receptacles, multi-cavity trays, and peg stacks."""

import math
import time

import cv2
import numpy as np
import scipy.ndimage as ndi
from ._common import wrap180


def _build_hole_array(robo, emit, inputs):
    print = emit
    TABLE_Z = 0.765


    PLATE_MID_Z = 0.823          # rack top plate 0.821..0.825


    CONE_LEN = 0.0145


    R_BODY = 0.0140


    TILT = math.radians(2.2)     # a lying tube rests on its cap: axis rises 2.2 deg towards the cap


    G_GRASP = 0.085              # grasp point, metres from the tip along the tube


    TIP_RELEASE_Z = 0.797        # tube lowered to here: its body 1 cm into the hole, through the 4 mm top plate,


    TAMP_ABOVE = 0.897           # a cap top higher than this after letting go: the tube is stuck in the hole


    UNLOAD = 0.003               # then lifted this much (still held) before the fingers open


    CARRY_Z = 0.995


    UP_PITCH = 2.2               # pitch that holds the tube vertical (compensates TILT)


    GRID = np.array([(hx, hy) for hy in (-0.018, 0.018) for hx in (-0.072, -0.036, 0.0, 0.036, 0.072)])


    BASE = {'left': np.array([-0.30, -0.45]), 'right': np.array([0.30, -0.45])}


    HOUSINGS = [np.array([[108, 270], [108, 292], [30, 292], [30, 280], [46, 268], [79, 253]], np.int32),
                np.array([[524, 268], [596, 268], [612, 282], [612, 292], [524, 290]], np.int32)]


    STEPS = [0]


    def say(*a):
        print(*a)


    def deg(r):
        return math.degrees(r)


    def axis_z(g):
        return TABLE_Z + R_BODY + max(0.0, g - CONE_LEN) * math.tan(TILT)


    def cam(camera):
        m = robo.camera_meta(camera)
        return np.array(m['intrinsic_matrix'], float), np.array(m['extrinsic_matrix'], float)


    def to_plane(K, T, rows, cols, z):
        rows = np.asarray(rows, float)
        cols = np.asarray(cols, float)
        d = np.stack([(cols + 0.5 - K[0, 2]) / K[0, 0], -(rows + 0.5 - K[1, 2]) / K[1, 1],
                      -np.ones_like(rows)], -1) @ T[:3, :3].T
        t = (z - T[2, 3]) / d[..., 2]
        return T[:2, 3] + d[..., :2] * t[..., None]


    def to_pix(K, T, P):
        q = (np.asarray(P, float) - T[:3, 3]) @ T[:3, :3]
        dep = -q[..., 2]
        return K[1, 2] - K[1, 1] * q[..., 1] / dep - 0.5, K[0, 2] + K[0, 0] * q[..., 0] / dep - 0.5


    def hsv_masks(img):
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        H = hsv[..., 0].astype(int)
        S = hsv[..., 1].astype(int)
        V = hsv[..., 2].astype(int)
        blue = (H >= 92) & (H <= 112) & (S >= 45) & (V >= 110)
        white = (S <= 45) & (V >= 185)
        orange = (H >= 8) & (H <= 25) & (S >= 60) & (V >= 190)
        return blue, white, orange


    TH_REF = -1.0


    TUBE_TOP = 0.117


    CAP_RIM = 0.105


    CAP_R = 0.0175


    D_AXIS = 0.003


    TH_GRID = np.arange(-16.0, 10.01, 0.25)


    DG_GRID = np.arange(-0.025, 0.0081, 0.001)


    _ANG = np.linspace(0, 2 * math.pi, 48, endpoint=False)


    def cap_rows_obs(img):
        """(top row, bottom row) of the held tube's cap in a wrist image (RGB), central columns."""
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        H = hsv[..., 0].astype(int)
        S = hsv[..., 1].astype(int)
        V = hsv[..., 2].astype(int)
        m = ((H >= 5) & (H <= 25) & (S >= 35) & (V >= 185)).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
        best = None
        for i in range(1, n):
            x, y, w, h, a = st[i]
            if a < 8000 or not (x <= 300 and x + w >= 340):
                continue
            if best is None or a > best[1]:
                best = (i, a)
        if best is None:
            return None
        comp = lab == best[0]
        tops, bots = [], []
        for c in range(306, 335, 2):
            idx = np.nonzero(comp[:, c])[0]
            if len(idx) < 30:
                continue
            tops.append(idx[0])
            bots.append(idx[-1])
        if len(tops) < 6:
            return None
        return float(np.median(tops)), float(np.median(bots)), int(best[1])


    def cap_rows_model(K, T, tcp, yaw_deg, g, to_pix):
        """predicted (top, bottom) rows on the grid TH_GRID x DG_GRID (one vectorised projection)."""
        y = math.radians(yaw_deg)
        h = np.array([-math.sin(y), math.cos(y), 0.0])
        fl = np.array([-math.cos(y), -math.sin(y), 0.0])
        tcp = np.asarray(tcp, float)
        a = np.radians(TH_GRID)[:, None]
        ax = np.cos(a) * np.array([0.0, 0.0, 1.0]) + np.sin(a) * np.cross(fl, [0.0, 0.0, 1.0])
        e1 = np.cos(a) * h + np.sin(a) * np.cross(fl, h)
        base = tcp + D_AXIS * e1
        ring = CAP_R * (np.cos(_ANG)[None, :, None] * e1[:, None, :] + np.sin(_ANG)[None, :, None] * fl[None, None, :])
        hs = np.stack([TUBE_TOP - (g + DG_GRID), CAP_RIM - (g + DG_GRID)], 0)        # (2, nd)
        P = (base[None, :, None, None, :] + ax[None, :, None, None, :] * hs[:, None, :, None, None]
             + ring[None, :, None, :, :])                                            # (2, nt, nd, na, 3)
        r, _ = to_pix(K, T, P)
        return r.min(axis=(0, 3)), r.max(axis=(0, 3))


    def fit_tilt(obs, K, T, tcp, yaw_deg, g, to_pix):
        mt, mb = cap_rows_model(K, T, tcp, yaw_deg, g, to_pix)
        e = (mt - obs[0]) ** 2 + (mb - obs[1]) ** 2
        i, j = np.unravel_index(int(np.argmin(e)), e.shape)
        return float(TH_GRID[i]), float(DG_GRID[j]), float(math.sqrt(e[i, j]))


    def fit_grid(pts):
        pts = np.asarray(pts)
        while True:
            c = pts.mean(0)
            _, _, vt = np.linalg.svd(pts - c)
            ax = vt[0]
            th = math.atan2(ax[1], ax[0])
            A = B = None
            for _ in range(6):
                Rm = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
                pred = c + GRID @ Rm.T
                idx = [int(np.argmin(np.linalg.norm(pred - p, axis=1))) for p in pts]
                A = GRID[idx]
                B = pts
                Am, Bm = A.mean(0), B.mean(0)
                Hm = (A - Am).T @ (B - Bm)
                th = math.atan2(Hm[0, 1] - Hm[1, 0], Hm[0, 0] + Hm[1, 1])
                Rm = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
                c = Bm - Rm @ Am
            res = np.linalg.norm(B - (c + A @ Rm.T), axis=1)
            if float(res.max()) <= .004 or len(pts) <= 4:
                break
            pts = np.delete(pts, int(np.argmax(res)), axis=0)
        while th > math.pi / 2:
            th -= math.pi
        while th <= -math.pi / 2:
            th += math.pi
        return c, th, float(res.max()), len(set(idx))


    def find_rack(img, K, T):
        blue, _, _ = hsv_masks(img)
        blue = blue.astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(blue, 8)
        if n < 2:
            return None
        k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        plate = (lab == k).astype(np.uint8)
        cnts, _ = cv2.findContours(plate, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        hull = cv2.convexHull(max(cnts, key=cv2.contourArea))
        filled = np.zeros_like(plate)
        cv2.fillPoly(filled, [hull], 1)
        holes = (filled & (1 - plate)).astype(np.uint8)
        n2, lab2, st2, cen2 = cv2.connectedComponentsWithStats(holes, 4)
        pts = []
        for i in range(1, n2):
            if 50 <= st2[i, cv2.CC_STAT_AREA] <= 170:
                cx, cy = cen2[i]
                pts.append(to_plane(K, T, cy, cx, PLATE_MID_Z))
        if len(pts) < 4:
            return None
        c, th, res, nmatch = fit_grid(pts)
        if res > .004 or nmatch < 4:
            return None
        return {'c': c, 'th': th, 'res': res, 'n': len(pts), 'nmatch': nmatch}


    def hole_xy(rack, i):
        lx, ly = GRID[i]
        c, s = math.cos(rack['th']), math.sin(rack['th'])
        return rack['c'] + np.array([c * lx - s * ly, s * lx + c * ly])


    def tube_from_points(P, is_orange):
        ctr = P.mean(0)
        _, _, vt = np.linalg.svd(P - ctr, full_matrices=False)
        u = vt[0]
        proj = (P - ctr) @ u
        if is_orange.sum() >= 5:
            if proj[is_orange].mean() < 0:
                u, proj = -u, -proj
        elif u[1] < 0:
            u, proj = -u, -proj
        lo, hi = np.percentile(proj, 0.5), np.percentile(proj, 99.5)
        perp = (P - ctr) @ np.array([-u[1], u[0]])
        return {'tip': ctr + lo * u, 'u': u / np.linalg.norm(u), 'len': float(hi - lo),
                'wid': float(np.percentile(perp, 95) - np.percentile(perp, 5)), 'norange': int(is_orange.sum())}


    def centre(t):
        return t['tip'] + 0.0585 * t['u']


    def tube_components(img, white, K, T, min_area):
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        cap = (hsv[..., 0] >= 5) & (hsv[..., 0] <= 25) & (hsv[..., 1] >= 35) & (hsv[..., 1] <= 135) & (hsv[..., 2] >= 220)
        cr, cc = np.nonzero(cap)
        cap_points = to_plane(K, T, cr, cc, 0.781)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(white.astype(np.uint8), 8)
        out = []
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < max(100, min_area // 2):
                continue
            rows, cols = np.nonzero(labels == i)
            points = to_plane(K, T, rows, cols, 0.781)
            center = points.mean(0)
            _, _, axes = np.linalg.svd(points - center, full_matrices=False)
            axis = axes[0]
            across = np.array([-axis[1], axis[0]])
            along = (points - center) @ axis
            lateral = (points - center) @ across
            lo, hi = np.percentile(along, [.5, 99.5])
            width = np.percentile(lateral, 95) - np.percentile(lateral, 5)
            if not .07 < hi - lo < .135 or not .012 < width < .04:
                continue
            ca = (cap_points - center) @ axis
            cl = abs((cap_points - center) @ across)
            ends = [(ca >= lo - .018) & (ca <= lo + .004) & (cl <= width / 2 + .004),
                    (ca >= hi - .004) & (ca <= hi + .018) & (cl <= width / 2 + .004)]
            selected = max(ends, key=np.count_nonzero)
            count = int(selected.sum())
            if count < 20 or len(rows) + count < min_area:
                continue
            rows = np.r_[rows, cr[selected]]
            cols = np.r_[cols, cc[selected]]
            is_orange = np.r_[np.zeros(len(rows) - count, bool), np.ones(count, bool)]
            out.append((rows, cols, is_orange))
        return out


    def find_tubes_head(img, K, T, rack, arms_home=True):
        _, white, orange = hsv_masks(img)
        m = white.astype(np.uint8)
        if arms_home:
            for poly in HOUSINGS:
                cv2.fillPoly(m, [poly], 0)
        if rack is not None:
            c, s = math.cos(rack['th']), math.sin(rack['th'])
            corners = []
            for lx in (-0.115, 0.115):
                for ly in (-0.06, 0.06):
                    for z in (0.765, 0.83):
                        p = [rack['c'][0] + c * lx - s * ly, rack['c'][1] + s * lx + c * ly, z]
                        r_, c_ = to_pix(K, T, p)
                        corners.append([c_, r_])
            hull = cv2.convexHull(np.array(corners, np.float32)).astype(np.int32)
            cv2.fillPoly(m, [hull], 0)
        m[:100] = 0
        m[420:] = 0
        out = []
        for rr, cc, orr in tube_components(img, m, K, T, 250):
            P = to_plane(K, T, rr, cc, 0.781)
            t = tube_from_points(P, orr)
            t['tip'] = t['tip'] - 0.0014 * t['u']
            t['area'] = len(rr)
            ctr = centre(t)
            if 0.06 < abs(ctr[0]) < 0.6 and -0.4 < ctr[1] < 0.2:
                out.append(t)
        return out


    def find_tubes_cam(camn):
        # every tube a (wrist) camera shows, measured on the plane of a lying tube's axis
        img = robo.image(camn)
        K, T = cam(camn)
        _, white, orange = hsv_masks(img)
        m = white.astype(np.uint8)
        out = []
        for rr, cc, orr in tube_components(img, m, K, T, 300):
            P = to_plane(K, T, rr, cc, 0.781)
            t = tube_from_points(P, orr)
            ctr = centre(t)
            if 0.08 < t['len'] < 0.16 and 0.015 < t['wid'] < 0.045 and 0.06 < abs(ctr[0]) < 0.6 and -0.4 < ctr[1] < 0.2:
                t['area'] = len(rr)
                out.append(t)
        return out


    def tube_quality(t):
        return abs(t['len'] - 0.125) + 2 * abs(t['wid'] - 0.027)


    def find_tube_wrist(arm, expect):
        camn = 'cam_left_wrist' if arm == 'left' else 'cam_right_wrist'
        img = robo.image(camn)
        K, T = cam(camn)
        _, white, orange = hsv_masks(img)
        m = white.astype(np.uint8)
        best = None
        ectr = centre(expect)
        for rr, cc, orr in tube_components(img, m, K, T, 1500):
            P = to_plane(K, T, rr, cc, 0.781)
            t = tube_from_points(P, orr)
            t['tip'] = t['tip'] - 0.0015 * t['u']
            dist = float(np.linalg.norm(centre(t) - ectr))
            cosang = abs(float(t['u'] @ expect['u']))
            if dist < 0.04 and cosang > 0.94 and 0.08 < t['len'] < 0.16:
                if best is None or dist < best[0]:
                    best = (dist, t)
        return None if best is None else best[1]


    def mv(arm, xyz, pitch=None, yaw=None, grip=0, path='line', tag=''):
        m = robo.move_to([float(xyz[0]), float(xyz[1]), float(xyz[2])], arm=arm, gripper=grip,
                         pitch=pitch, yaw=yaw, path=path)
        STEPS[0] += m.steps_used
        if not m.reached or m.blocked or m.ik_error or m.dist_to_target_m > 0.004:
            say('  mv %s %s: reached %s blocked %s dist %.4f err %s' % (
                tag, arm, m.reached, m.blocked, m.dist_to_target_m, (m.ik_error or m.note or '')[:70]))
        return m


    def exact(m, tol=0.003):
        return m.reached and m.dist_to_target_m <= tol


    def grip(arm, cmd, opening=None):
        g = robo.set_gripper(arm, cmd, opening=opening) if opening is not None else robo.set_gripper(arm, cmd)
        STEPS[0] += g.steps_used
        return g


    def heading(yaw_deg):
        a = math.radians(yaw_deg)
        return np.array([-math.sin(a), math.cos(a)])


    def yaw_of(h):
        return deg(math.atan2(-h[0], h[1]))


    def tcp(arm):
        return np.array(robo.state().arm(arm).tcp_pos)


    def conflict(arm, hxy, occupied):
        # an occupied hole behind and beside the gripper lowering a tube into hxy
        hxy = np.asarray(hxy, float)
        hd = (hxy - BASE[arm]) / np.linalg.norm(hxy - BASE[arm])
        f = np.array([hd[1], -hd[0]])
        for o in occupied:
            d = np.asarray(o, float) - hxy
            if -0.09 < d @ hd < 0.01 and abs(d @ f) < 0.085:
                return True
        return False


    def pick_and_insert(arm, tube, hxy):
        u = tube['u']
        yaw_g = yaw_of(u)
        # a partly open gripper is not 'empty': the pose is then taken exactly as asked (no half turn,
        # which would put the cap down when the gripper is levelled) and the fingers reach less wide
        grip(arm, robo.OPEN, opening=0.55)
        hov = g_used = None
        for g in (G_GRASP, 0.075, 0.065, 0.055):
            P = tube['tip'] + g * u
            for hz in (0.865, 0.845, 0.825):
                m = mv(arm, [P[0], P[1], hz], pitch=90, yaw=yaw_g, grip=0, path='auto', tag='hover')
                if exact(m):
                    hov, g_used = hz, g
                    break
            if hov is not None:
                break
        if hov is None:
            say('  no hover pose for this tube')
            return 'nohover'
        w = find_tube_wrist(arm, tube)
        if w is not None:
            dtip = w['tip'] - tube['tip']
            dang = deg(math.atan2(u[0] * w['u'][1] - u[1] * w['u'][0], u @ w['u']))
            say('  wrist refine: dtip (%.1f, %.1f) mm, dang %.1f deg, len %.3f' % (dtip[0] * 1000, dtip[1] * 1000, dang, w['len']))
            tube = dict(tube)
            tube['tip'], tube['u'] = w['tip'], w['u']
            u = tube['u']
            yaw_g = yaw_of(u)
        else:
            say('  wrist refine: tube not found, head estimate kept')
        P = tube['tip'] + g_used * u
        zg = axis_z(g_used) + 0.0005
        m = mv(arm, [P[0], P[1], hov], pitch=90, yaw=yaw_g, grip=0, tag='realign')
        if not exact(m):
            hov = 0.825
            mv(arm, [P[0], P[1], hov], pitch=90, yaw=yaw_g, grip=0, tag='realign2')
        mv(arm, [P[0], P[1], zg], pitch=90, yaw=yaw_g, grip=0, tag='descend')
        zr = tcp(arm)[2]
        g = grip(arm, robo.CLOSE)
        say('  grasp g %.3f yaw %.1f at (%.3f, %.3f): tcp z %.4f, holding %s width %s' % (
            g_used, yaw_g, P[0], P[1], zr, g.holding, g.width_m))
        if not g.holding:
            grip(arm, robo.OPEN)
            mv(arm, [P[0], P[1], hov], grip=-1, tag='up-empty')
            return 'miss'
        d_off = zr - axis_z(g_used)     # the tube's axis lies this far beyond the grasp point
        # lift straight up, only as high as the arm reaches exactly (a lift to a pose out of reach
        # drags the tube over the table and tilts it in the fingers)
        lifted = None
        for zl in (hov, 0.845, 0.825, 0.81):
            if zl > hov + 1e-6:
                continue
            m = mv(arm, [P[0], P[1], zl], grip=1, tag='lift')
            if exact(m, 0.004):
                lifted = zl
                break
        if lifted is None:
            lifted = tcp(arm)[2]
        # turn the fingers (pitch 90: a pure wrist roll) to the radial heading from the arm's base, so
        # that levelling the gripper is a planar motion of the arm (no wrist singularity on the way)
        rad = (P - BASE[arm]) / np.linalg.norm(P - BASE[arm])
        yaw_r = yaw_of(rad)
        mv(arm, [P[0], P[1], lifted], pitch=90, yaw=yaw_r, grip=1, tag='turn')
        up = None
        for dr, zu in ((0.0, 0.955), (0.0, 0.93), (-0.03, 0.955), (0.04, 0.955), (0.08, 0.95)):
            Q = P + dr * rad
            if dr != 0.0:
                m = mv(arm, [Q[0], Q[1], lifted], pitch=90, yaw=yaw_r, grip=1, tag='shift')
                if not exact(m, 0.005):
                    continue
            m = mv(arm, [Q[0], Q[1], zu], pitch=UP_PITCH, yaw=yaw_r, grip=1, tag='upright')
            if m.reached:
                up = (Q, zu)
                break
        if up is None:
            say('  could not turn the tube upright')
            return 'noup'
        if robo.state().arm(arm).gripper < 0.05:
            say('  lost the tube while turning it upright')
            return 'lost'
        # carry: insertion heading from the arm's base to the hole, straight lines only
        hd = (hxy - BASE[arm]) / np.linalg.norm(hxy - BASE[arm])
        yaw_i = yaw_of(hd)
        tgt = hxy - d_off * hd
        m = mv(arm, [tgt[0], tgt[1], CARRY_Z], pitch=UP_PITCH, yaw=yaw_i, grip=1, tag='carry')
        if not m.reached:
            cur = tcp(arm)
            m1 = mv(arm, [cur[0], cur[1], cur[2]], pitch=UP_PITCH, yaw=yaw_i, grip=1, tag='carry-turn')
            if m1.reached:
                m = mv(arm, [tgt[0], tgt[1], CARRY_Z], pitch=UP_PITCH, yaw=yaw_i, grip=1, tag='carry-move')
            if not m.reached:
                mid = (tcp(arm)[:2] + tgt) / 2
                mv(arm, [mid[0], mid[1], CARRY_Z], grip=1, tag='carry-mid')
                m = mv(arm, [tgt[0], tgt[1], CARRY_Z], pitch=UP_PITCH, yaw=yaw_i, grip=1, tag='carry-end')
        if not m.reached:
            say('  could not carry the tube over the hole')
            return 'nocarry'
        if robo.state().arm(arm).gripper < 0.05:
            say('  lost the tube while carrying it')
            return 'lost'
        # measure the held tube's tilt over the hole and undo it by re-pitching the gripper
        dg_used = 0.0
        camn = 'cam_left_wrist' if arm == 'left' else 'cam_right_wrist'
        for it in range(3):
            st = robo.state().arm(arm)
            o = cap_rows_obs(robo.image(camn))
            if o is None:
                say('  tilt: cap not found in the wrist image')
                break
            Kw, Tw = cam(camn)
            th, dg, e = fit_tilt(o, Kw, Tw, st.tcp_pos, st.yaw, g_used, to_pix)
            say('  tilt %d: rows %.0f/%.0f -> th %.2f dg %.0f mm (fit %.1f px), pitch %.1f' % (it, o[0], o[1], th, dg * 1000, e, st.pitch))
            if e > 5.0 or th <= TH_GRID[0] + 0.1 or th >= TH_GRID[-1] - 0.1:
                break
            dg_used = dg if abs(dg) >= 0.003 else 0.0
            if abs(th - TH_REF) <= (1.75 if it == 0 else 1.0):
                break
            newp = st.pitch + (TH_REF - th)
            m2 = mv(arm, [tgt[0], tgt[1], CARRY_Z], pitch=newp, yaw=yaw_i, grip=1, tag='untilt')
            if not m2.reached:
                say('  untilt not reached')
                break
        zrel = TIP_RELEASE_Z + g_used + dg_used
        m = mv(arm, [tgt[0], tgt[1], zrel], grip=1, tag='lower')
        o2 = cap_rows_obs(robo.image(camn))
        if o2 is not None:
            st = robo.state().arm(arm)
            Kw, Tw = cam(camn)
            th2, dg2, e2 = fit_tilt(o2, Kw, Tw, st.tcp_pos, st.yaw, g_used, to_pix)
            say('  lowered: rows %.0f/%.0f -> th %.2f dg %.0f mm (fit %.1f px)' % (o2[0], o2[1], th2, dg2 * 1000, e2))
        # unload before letting go: a tube pressed onto the hole's rim is flung up or jams when the fingers open
        cur = tcp(arm)
        mv(arm, [tgt[0], tgt[1], cur[2] + UNLOAD], grip=1, tag='unload')
        now = tcp(arm)
        say('  release: hole (%.4f, %.4f) tcp (%.4f, %.4f, %.4f) yaw %.1f d_off %.1f mm blocked %s' % (
            hxy[0], hxy[1], now[0], now[1], now[2], yaw_i, d_off * 1000, m.blocked))
        grip(arm, robo.OPEN)
        back = now[:2] - 0.06 * hd
        mv(arm, [back[0], back[1], now[2] + 0.01], grip=-1, tag='back')
        zs = seat_z(arm, hxy)
        if zs is not None and zs[1] >= 0.45 and zs[0] > TAMP_ABOVE:
            # stuck high in the hole: take it again at the same height in the hand, push it down, unload, let go
            say('  tube stuck high: taking it again and pushing it down')
            zg2 = zs[0] - (TUBE_TOP - g_used)
            mv(arm, [back[0], back[1], zg2], grip=-1, tag='re-height')
            mv(arm, [tgt[0], tgt[1], zg2], grip=-1, tag='re-approach')
            g2 = grip(arm, robo.CLOSE)
            if g2.holding:
                m = mv(arm, [tgt[0], tgt[1], zg2 - (zs[0] - 0.887) - 0.003], grip=1, tag='push')
                cur = tcp(arm)
                mv(arm, [tgt[0], tgt[1], cur[2] + UNLOAD], grip=1, tag='unload2')
            grip(arm, robo.OPEN)
            now = tcp(arm)
            mv(arm, [back[0], back[1], now[2] + 0.01], grip=-1, tag='back2')
            seat_z(arm, hxy)
        mv(arm, [back[0], back[1], 0.985], grip=-1, tag='up')
        return 'ok'


    def seat_z(arm, hxy):
        # height of the cap top of a tube standing in the hole at hxy, from the wrist camera (cap as a
        # 35 mm x 12 mm cylinder, fitted by overlap with the orange mask); seated ~0.887
        camn = 'cam_left_wrist' if arm == 'left' else 'cam_right_wrist'
        img = robo.image(camn)
        K, T = cam(camn)
        _, _, orange = hsv_masks(img)
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        m = ((hsv[..., 0] >= 5) & (hsv[..., 0] <= 25) & (hsv[..., 1] >= 35) & (hsv[..., 2] >= 185)).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        best = None
        for z in np.arange(0.870, 0.951, 0.002):
            P = np.vstack([np.column_stack([hxy[0] + CAP_R * np.cos(_ANG), hxy[1] + CAP_R * np.sin(_ANG), np.full(len(_ANG), zz)])
                           for zz in np.linspace(z - 0.012, z, 5)])
            r, c = to_pix(K, T, P)
            ok = (r >= 0) & (r < 480) & (c >= 0) & (c < 640)
            if ok.sum() < 50:
                continue
            hull = cv2.convexHull(np.column_stack([c[ok], r[ok]]).astype(np.float32)).astype(np.int32)
            pm = np.zeros_like(m)
            cv2.fillPoly(pm, [hull], 1)
            near = m & cv2.dilate(pm, np.ones((41, 41), np.uint8))
            iou = float((pm & m).sum()) / max(1.0, float((pm | near).sum()))
            if best is None or iou > best[1]:
                best = (float(z), iou)
        say('  seat: cap top %s' % ('%.3f (overlap %.2f)' % best if best else 'not seen'))
        return best


    def cap_pixels(img, K, T, hxy):
        # orange cap of a seated tube: top at ~0.888 m over the hole
        _, _, orange = hsv_masks(img)
        r, c = to_pix(K, T, [hxy[0], hxy[1], 0.882])
        r, c = int(round(float(r))), int(round(float(c)))
        win = orange[max(0, r - 8):r + 9, max(0, c - 8):c + 9]
        return int(win.sum())
    _value_getters = {
        'table_z': (lambda: TABLE_Z),
        'plate_z': (lambda: PLATE_MID_Z),
        'hole_grid': (lambda: GRID),
        'arm_bases': (lambda: BASE),
        'rod_top_z': (lambda: TUBE_TOP),
        'housings': (lambda: HOUSINGS),
        'grasp_opening': (lambda: G_GRASP),
        'release_z': (lambda: TIP_RELEASE_Z),
        'taper_length': (lambda: CONE_LEN),
        'cap_rim_z': (lambda: CAP_RIM),
        'cap_radius': (lambda: CAP_R),
        'upright_pitch': (lambda: UP_PITCH),
        'step_count': (lambda: STEPS),
    }
    def workspace_info():
        """Return current nominal workspace geometry and live episode-local skill state."""
        return {k: g() for k, g in _value_getters.items()}
    _fn_detect_hole_array = find_rack
    _fn_detect_hole_array.__name__ = 'detect_hole_array'
    _fn_detect_hole_array.__doc__ = 'Fit the multi-hole rack grid frame and origin from an RGB view.'
    _fn_hole_position = hole_xy
    _fn_hole_position.__name__ = 'hole_position'
    _fn_hole_position.__doc__ = 'Return world XY coordinates of hole index i on the fitted rack.'
    _fn_detect_cylinders_head = find_tubes_head
    _fn_detect_cylinders_head.__name__ = 'detect_cylinders_head'
    _fn_detect_cylinders_head.__doc__ = 'Detect cylindrical items on the tabletop in the head image.'
    _fn_detect_cylinders_camera = find_tubes_cam
    _fn_detect_cylinders_camera.__name__ = 'detect_cylinders_camera'
    _fn_detect_cylinders_camera.__doc__ = 'Detect cylindrical items from a named camera view.'
    _fn_score_cylinder = tube_quality
    _fn_score_cylinder.__name__ = 'score_cylinder'
    _fn_score_cylinder.__doc__ = 'Score a detected cylinder candidate by visibility and orientation.'
    _fn_cylinder_center = centre
    _fn_cylinder_center.__name__ = 'cylinder_center'
    _fn_cylinder_center.__doc__ = 'Compute the world center of a detected cylinder.'
    _fn_check_hole_conflict = conflict
    _fn_check_hole_conflict.__name__ = 'check_hole_conflict'
    _fn_check_hole_conflict.__doc__ = 'Check if inserting into hxy with arm conflicts with occupied holes.'
    _fn_insertion_seat_z = seat_z
    _fn_insertion_seat_z.__name__ = 'insertion_seat_z'
    _fn_insertion_seat_z.__doc__ = 'Compute calibrated seating height Z for arm at hole hxy.'
    _fn_pick_and_insert_axial = pick_and_insert
    _fn_pick_and_insert_axial.__name__ = 'pick_and_insert_axial'
    _fn_pick_and_insert_axial.__doc__ = 'Grasp a cylindrical item, align vertically over hole hxy, insert, and seat.'
    return {'queries': {'workspace_info': workspace_info, 'detect_hole_array': _fn_detect_hole_array, 'hole_position': _fn_hole_position, 'detect_cylinders_head': _fn_detect_cylinders_head, 'detect_cylinders_camera': _fn_detect_cylinders_camera, 'score_cylinder': _fn_score_cylinder, 'cylinder_center': _fn_cylinder_center, 'check_hole_conflict': _fn_check_hole_conflict, 'insertion_seat_z': _fn_insertion_seat_z}, 'actions': {'pick_and_insert_axial': _fn_pick_and_insert_axial}, 'values': _value_getters}


def _build_deep_receptacle(robo, emit, inputs):
    print = emit
    _in_working_arm = inputs.get('working_arm', 'left')
    _bind_pen_ARMS = {'a': _in_working_arm} if isinstance(_in_working_arm, str) else dict(_in_working_arm)
    ARMS = _bind_pen_ARMS
    T0 = time.time()


    TABLE_Z = 0.765


    HOLDER_H = 0.12


    RIM = TABLE_Z + HOLDER_H


    HOLDER_RAY_Z = 0.834


    ST = {'steps': 0, 'limit': 1100}


    KNOWN = []        # pens seen so far: dict(x, y, d)


    HXY = {}


    EV = []           # short summary of what happened (printed at the end)


    def P(*a):
        print('[%4.0fs %4d]' % (time.time() - T0, ST['steps']), *a)


    def E(*a):
        s = ' '.join(str(v) for v in a)
        EV.append('[%4d] %s' % (ST['steps'], s))
        P('**', s)


    def f3(v):
        if v is None:
            return 'None'
        return '(%.3f,%.3f,%.3f)' % (v[0], v[1], v[2])


    def nang(a):
        return (a + 180.0) % 360.0 - 180.0


    def unit(deg):
        r = math.radians(deg)
        return np.array([math.cos(r), math.sin(r)])


    def hvec_yaw(yaw):
        """Heading (pointing direction on the table) of a gripper yaw, unit 2-vector."""
        r = math.radians(yaw)
        return np.array([-math.sin(r), math.cos(r)])


    def mv(xyz, arm, gripper=0, pitch=None, yaw=None, roll=None, path='auto', tag='', quiet=True):
        m = robo.move_to([float(v) for v in xyz], arm=arm, gripper=gripper, pitch=pitch, yaw=yaw, roll=roll,
                         path=path)
        ST['steps'] += m.steps_used
        bad = (not m.reached) or m.blocked
        if bad or not quiet:
            P('mv %s %s %s p%s y%s %s -> %s d=%.3f %s pyr=%.0f/%.0f/%.0f st=%d%s%s%s' % (
                tag, arm, f3(xyz), pitch, None if yaw is None else round(yaw, 1), path,
                'ok' if m.reached else 'MISS', m.dist_to_target_m, f3(m.final_xyz), m.pitch, m.yaw, m.roll,
                m.steps_used, ' BLOCKED' if m.blocked else '',
                (' ik=' + m.ik_error[:60]) if m.ik_error else '', (' note=' + m.note[:50]) if m.note else ''))
        return m


    def moved(m, tol=0.02):
        return m.ik_error is None and m.dist_to_target_m < tol


    def grip(arm, cmd, opening=None):
        if opening is None:
            g = robo.set_gripper(arm, cmd)
        else:
            g = robo.set_gripper(arm, cmd, opening=opening)
        ST['steps'] += g.steps_used
        if g.step is not None:
            ST['steps'] = g.step
        if g.step_limit:
            ST['limit'] = g.step_limit
        return g


    def home(arm='both', tries=3):
        h = None
        for _ in range(tries):
            h = robo.home(arm)
            ST['steps'] += h.steps_used
            if h.reached or h.truncated:
                break
        if not h.reached:
            P('home', arm, 'NOT reached, err %.3f' % h.max_joint_error_rad)
        return h


    CAM = {}


    def head_ray(row, col, z):
        """World point at height z on the head camera's ray through pixel (row, col)."""
        if 'K' not in CAM:
            meta = robo.camera_meta('cam_head')
            CAM['K'] = np.array(meta['intrinsic_matrix'], dtype=float)
            CAM['E'] = np.array(meta['extrinsic_matrix'], dtype=float)
        K, Ex = CAM['K'], CAM['E']
        d = np.array([(col - K[0, 2]) / K[0, 0], -(row - K[1, 2]) / K[1, 1], -1.0])
        d = Ex[:3, :3] @ d
        o = Ex[:3, 3]
        t = (z - o[2]) / d[2]
        return o + t * d


    def head_px(p):
        """(row, col) of world point p in the head camera."""
        if 'K' not in CAM:
            head_ray(240, 320, 0.8)
        K, Ex = CAM['K'], CAM['E']
        c = Ex[:3, :3].T @ (np.asarray(p, dtype=float) - Ex[:3, 3])
        if c[2] > -1e-6:
            return None
        col = K[0, 0] * c[0] / -c[2] + K[0, 2]
        row = -K[1, 1] * c[1] / -c[2] + K[1, 2]
        return (row, col)


    def loc(prompt, camera='cam_head'):
        try:
            s = robo.locate(prompt, camera=camera)
        except Exception as e:      # ToolError
            P('locate error', prompt, camera, str(e)[:80])
            return None
        if (not s.found) or s.center_xyz is None:
            return None
        return s


    HOLDER_PROMPTS = ('pen holder', 'orange container', 'orange hexagonal cup', 'pencil cup', 'orange pen holder')


    def holder_estimate(near=None, quiet=False):
        """Holder centre (x, y) from the head camera: ray through the mask centroid at z = 0.835."""
        best = None
        for p in HOLDER_PROMPTS:
            try:
                g = robo.segment(p)
            except Exception as e:
                P('segment error', p, str(e)[:60])
                continue
            if not g.found or g.centroid is None:
                continue
            c = head_ray(g.centroid[0], g.centroid[1], HOLDER_RAY_Z)
            ok_area = 1300 <= g.area_px <= 3600
            ok_xy = -0.10 < c[0] < 0.45 and -0.27 < c[1] < 0.17
            ok_near = near is None or math.hypot(c[0] - near[0], c[1] - near[1]) < 0.06
            if not quiet:
                P('holder seg %-20s sc %.2f area %d -> (%.3f,%.3f)%s' % (p, g.score or 0, g.area_px, c[0], c[1],
                                                                      '' if (ok_area and ok_xy and ok_near) else ' rejected'))
            if not (ok_area and ok_xy and ok_near):
                continue
            if best is None or (g.score or 0) > best[0]:
                best = ((g.score or 0), float(c[0]), float(c[1]), p, g.area_px)
            if (g.score or 0) >= 0.75:
                break
        if best is None:
            # last resort: locate, trusting only a two-camera measurement of the right height
            for p in HOLDER_PROMPTS:
                s = loc(p)
                if s is None:
                    continue
                if s.views >= 2 and s.height_m is not None and abs(s.height_m - HOLDER_H) < 0.02:
                    P('holder from locate', p, f3(s.center_xyz))
                    return (s.center_xyz[0], s.center_xyz[1])
            return None
        return (best[1], best[2])


    def right_yaw_to(x, y):
        return math.degrees(math.atan2(-(x - 0.30), (y + 0.45)))


    def left_yaw_to(x, y):
        return math.degrees(math.atan2(-(x + 0.30), (y + 0.45)))


    def SG():
        return 1.0 if ARMS['a'] == 'left' else -1.0      # mirror sign for yaws and sideways moves


    def WRIST():
        return 'cam_left_wrist' if ARMS['a'] == 'left' else 'cam_right_wrist'


    def ME():
        st = robo.state()
        return st.left if ARMS['a'] == 'left' else st.right


    def yaw_to(x, y):
        return left_yaw_to(x, y) if ARMS['a'] == 'left' else right_yaw_to(x, y)


    def seg_dist(px, py, q):
        u = unit(q['d'])
        v = np.array([px - q['x'], py - q['y']])
        half = (q['L'] or 0.15) / 2.0
        t = min(max(float(np.dot(v, u)), -half), half)
        return float(np.linalg.norm(v - t * u))


    def holder_look(hxy):
        """Look down at the holder with the right wrist camera; a two-camera locate of the right height."""
        hx, hy = hxy
        m = mv([hx, hy - 0.03, 0.985], 'right', pitch=55, yaw=right_yaw_to(hx, hy), roll=0, path='auto', tag='hlook')
        if not moved(m, 0.03):
            return None
        best = None
        for p in HOLDER_PROMPTS[:3]:
            for cam in ('cam_right_wrist', 'cam_head'):
                s = loc(p, camera=cam)
                if s is None or s.views < 2 or s.height_m is None or abs(s.height_m - HOLDER_H) > 0.012:
                    continue
                if s.note:
                    continue
                c = s.center_xyz
                if math.hypot(c[0] - hx, c[1] - hy) > 0.04:
                    continue
                best = (c[0], c[1])
                break
            if best:
                break
        return best


    HOLD = {}


    LADDER = ((10, 0.805), (15, 0.810), (25, 0.815), (35, 0.825), (50, 0.845))


    def grab_holder(hx, hy, ladder):
        """Side grasp of the holder at (hx, hy), the gripper level-ish (low pitch keeps the rail low)."""
        for pitch, zg in ladder:
            yaw = right_yaw_to(hx, hy)
            m = mv([hx, hy, RIM + 0.06], 'right', gripper=robo.OPEN, pitch=pitch, yaw=yaw, roll=0, path='auto',
                   tag='hpre')
            if not moved(m):
                continue
            m = mv([hx, hy, zg], 'right', path='line', tag='hdown')
            if m.ik_error or m.dist_to_target_m > 0.012:
                mv([hx, hy, RIM + 0.06], 'right', path='line', tag='hup')
                continue
            g = grip('right', robo.CLOSE)
            if g.holding and 0.05 < (g.width_m or 0) < 0.105:
                E('holder grasped pitch', pitch, 'z %.3f' % zg, 'width %.3f' % g.width_m, 'at (%.3f,%.3f)' % (hx, hy))
                return (pitch, zg)
            E('holder grasp miss pitch', pitch, 'holding', g.holding, 'width', g.width_m)
            grip('right', robo.OPEN)
            mv([hx, hy, RIM + 0.06], 'right', path='line', tag='hup')
        return None


    def hold_holder(hxy, target):
        hx, hy = hxy
        grip('right', robo.OPEN)
        h2 = holder_look(hxy)
        if h2 is not None:
            E('holder seen from above at (%.3f,%.3f) (head said (%.3f,%.3f))' % (h2[0], h2[1], hx, hy))
            hx, hy = h2
        grasped = grab_holder(hx, hy, LADDER)
        if grasped is None:
            home('right')
            return None
        pitch, zg = grasped
        tx, ty = target
        fx, fy = hx, hy
        if math.hypot(tx - hx, ty - hy) > 0.02:
            m = mv([hx, hy, zg + 0.05], 'right', gripper=robo.CLOSE, path='line', tag='hlift')
            m = None
            for yw in (right_yaw_to(tx, ty), right_yaw_to(hx, hy)):
                for pth in ('line', 'auto'):
                    m = mv([tx, ty, zg + 0.05], 'right', gripper=robo.CLOSE, pitch=pitch, yaw=yw, roll=0, path=pth,
                           tag='hcarry')
                    if moved(m, 0.012):
                        break
                if moved(m, 0.012):
                    break
            fx, fy = m.final_xyz[0], m.final_xyz[1]
            m = mv([fx, fy, zg + 0.002], 'right', gripper=robo.CLOSE, path='line', tag='hset')
            if m.dist_to_target_m > 0.006:
                E('holder set down %.0f mm off (z %.3f)' % (1000 * m.dist_to_target_m, m.final_xyz[2]))
        if pitch > 15:
            # carried at a steep pitch (the rail would stand above the rim): let go and grasp it again low
            grip('right', robo.OPEN)
            mv([fx, fy, RIM + 0.06], 'right', gripper=robo.OPEN, path='line', tag='hup')
            g2 = grab_holder(fx, fy, LADDER[:2])
            if g2 is None:
                g2 = grab_holder(fx, fy, ((pitch, zg),))
            if g2 is None:
                home('right')
                E('holder set down at (%.3f,%.3f), NOT held' % (fx, fy))
                return (fx, fy)
        st = robo.state().right
        HOLD.update(pitch=st.pitch, yaw=st.yaw, xyz=tuple(st.tcp_pos))
        E('holder held at (%.3f,%.3f) pitch %.0f yaw %.0f z %.3f' % (fx, fy, st.pitch, st.yaw, st.tcp_pos[2]))
        return (fx, fy)


    def point_vec(pitch, yaw):
        p, y = math.radians(pitch), math.radians(yaw)
        return np.array([-math.sin(y) * math.cos(p), math.cos(y) * math.cos(p), -math.sin(p)])


    def release_holder():
        """Open the right gripper, back the fingers out along the pointing direction below the rim (pens
        lean out over the rim), lift, go home."""
        if HOLD:
            HOLD['released'] = True
        grip('right', robo.OPEN)
        if HOLD:
            x, y, z = HOLD['xyz']
            pv = point_vec(HOLD['pitch'], HOLD['yaw'])
            out = None
            for d in (0.10, 0.075, 0.05):
                b = [x - d * pv[0], y - d * pv[1], z - d * pv[2]]
                m = mv(b, 'right', gripper=robo.OPEN, path='line', tag='hback')
                if m.ik_error is None and m.dist_to_target_m < 0.02:
                    out = m.final_xyz
                    break
            if out is None:
                E('holder release: could not back off')
                out = robo.state().right.tcp_pos
            # then sideways to the right below the rim before rising: rising straight up next to the holder

            for dx in (0.12, 0.08, 0.05):
                m = mv([out[0] + dx, out[1] - 0.03, out[2] + 0.01], 'right', gripper=robo.OPEN, path='line', tag='hside')
                if m.ik_error is None and m.dist_to_target_m < 0.02:
                    out = m.final_xyz
                    break
            m = mv([out[0], out[1], max(out[2] + 0.10, 0.99)], 'right', gripper=robo.OPEN, path='line', tag='hup')
            if m.ik_error:
                mv([out[0] + 0.04, out[1] - 0.04, max(out[2] + 0.08, 0.97)], 'right', gripper=robo.OPEN,
                   path='auto', tag='hup2')
        home('right')


    PEN_PROMPTS = ('white pen', 'black pen', 'black and gold pen', 'light blue highlighter', 'purple marker',
                   'purple highlighter', 'highlighter', 'marker', 'pen')


    PEN_AREA = (-0.47, 0.06, -0.30, 0.20)     # x0, x1, y0, y1: where pens lie (the holder is kept outside)


    def pen_xy(s):
        """Pen centre: locate's when two cameras measured it, else the centroid ray at z = table + 1 cm."""
        if s.views >= 2 and not (s.note and 'guess' in s.note):
            return s.center_xyz[0], s.center_xyz[1], False
        if s.centroid is None:
            return s.center_xyz[0], s.center_xyz[1], False
        c = head_ray(s.centroid[0], s.centroid[1], TABLE_Z + 0.010)
        return float(c[0]), float(c[1]), True


    def pen_ok(s, hxy):
        if (s.score or 0) < 0.3:
            return False
        x, y, guessed = pen_xy(s)
        if s.length_m is None or not ((0.05 if guessed else 0.10) <= s.length_m <= 0.24):
            return False
        if not guessed:
            if s.width_m is None or s.width_m > 0.05:
                return False
            if s.top_z is not None and s.top_z > 0.83:
                return False
        if not (PEN_AREA[0] < x < PEN_AREA[1] and PEN_AREA[2] < y < PEN_AREA[3]):
            return False
        if hxy is not None:
            dh = math.hypot(x - hxy[0], y - hxy[1])
            if dh < 0.065:
                return False


            if dh < 0.10 and (guessed or s.views < 2 or s.top_z is None or s.top_z > 0.805):
                return False
        return True


    def gap120(a):
        a = a % 360.0
        return 0.0 if a <= 120.0 else min(a - 120.0, 360.0 - a)


    def dir_from(axis, prev=None):
        c1 = axis % 360.0
        c2 = (axis + 180.0) % 360.0
        if prev is None:
            return c1 if gap120(c1) <= gap120(c2) else c2
        return c1 if abs(nang(c1 - prev)) <= abs(nang(c2 - prev)) else c2


    def assign_dir(q):
        best = None
        for k in KNOWN:
            dd = math.hypot(k['x'] - q['x'], k['y'] - q['y'])
            if dd < 0.05 and (best is None or dd < best[0]):
                best = (dd, k)
        if best is not None:
            return dir_from(q['axis'], best[1]['d'])
        hx = HXY.get('h')
        if hx is not None and math.hypot(q['x'] - hx[0], q['y'] - hx[1]) < 0.12:

            L = q['L'] or 0.15
            c1 = q['axis'] % 360.0
            best2 = None
            for c in (c1, (c1 + 180.0) % 360.0):
                u = unit(c)
                ce = (q['x'] - u[0] * L / 2.0, q['y'] - u[1] * L / 2.0)
                dd = math.hypot(ce[0] - hx[0], ce[1] - hx[1])
                if best2 is None or dd < best2[0]:
                    best2 = (dd, c)
            return best2[1]
        return dir_from(q['axis'])


    def forget(x, y, r=0.06):
        for k in list(KNOWN):
            if math.hypot(k['x'] - x, k['y'] - y) < r:
                KNOWN.remove(k)


    def detect_pens(hxy, prompts=PEN_PROMPTS, quiet=False):
        pens = []
        for p in prompts:
            s = loc(p)
            if s is None or not pen_ok(s, hxy):
                continue
            x, y, guessed = pen_xy(s)
            W = s.width_m if not guessed else None
            top = s.top_z if not guessed else None
            L = s.length_m if not guessed else max(s.length_m, 0.14)
            rec = dict(x=x, y=y, axis=s.long_axis_deg, L=L, W=W, top=top, sc=s.score or 0.0,
                       v=s.views if not guessed else 0, prompt=p)
            dup = None
            for q in pens:
                if math.hypot(q['x'] - x, q['y'] - y) < 0.035:
                    dup = q
                    break
            if dup is None:
                pens.append(rec)
            elif rec['v'] > dup['v'] or (rec['v'] == dup['v'] and rec['sc'] > dup['sc'] + 0.05):
                keep = dup['prompt']
                dup.update(rec)
                dup['prompt'] = keep
        for q in pens:
            q['d'] = assign_dir(q)
            if not quiet:
                P('pen %-22s (%.3f,%.3f) ax %.0f d %.0f L %.3f W %s top %s sc %.2f v%d' % (
                    q['prompt'], q['x'], q['y'], q['axis'], q['d'], q['L'], q['W'], q['top'], q['sc'], q['v']))
        return pens


    def refine(q):
        """Re-measure a pen from the pre-grasp pose; only the reading across the pen is trusted when the
        view does not hold the whole pen."""
        for cam in (WRIST(), 'cam_head'):
            s = loc(q['prompt'], camera=cam)
            if s is None:
                continue
            if cam == 'cam_head':
                x, y, guessed = pen_xy(s)
            else:
                x, y = s.center_xyz[0], s.center_xyz[1]
            if math.hypot(x - q['x'], y - q['y']) > 0.03:
                continue
            if s.length_m is None or not (0.08 <= s.length_m <= 0.24) or s.views < 2:
                continue
            if s.note and ('arm' in s.note):
                continue
            d2 = dir_from(s.long_axis_deg, q['d'])
            if abs(nang(d2 - q['d'])) > 20:
                continue
            u = unit(d2)
            dv = np.array([x - q['x'], y - q['y']])
            if s.length_m < 0.9 * (q['L'] or 0.15):
                dv = dv - u * float(np.dot(dv, u))
            if float(np.linalg.norm(dv)) > 0.005 or abs(nang(d2 - q['d'])) > 4:
                E('refine %s moved the pen %.0f mm, %.0f deg' % (cam, 1000 * float(np.linalg.norm(dv)), nang(d2 - q['d'])))
            return q['x'] + dv[0], q['y'] + dv[1], d2
        return None


    def s_top(q):
        """Grasp offset from the centre towards the upper (non-check) end."""
        L = min(max(q['L'] or 0.15, 0.13), 0.19)
        if is_thick(q):
            return max(0.0, L / 2.0 - 0.040)
        if L <= 0.15:
            reach = RIM + 0.018 - BOT_TARGET
            return max(0.0, min(reach - L / 2.0, L / 2.0 - 0.035))
        return 0.0


    def try_top_grasp(q, s_off, pitches=(90,), log=True):
        """Pre-grasp, refine, descend, close.  Returns a grasp dict or None (and 'far' when unreachable)."""
        x, y, d = q['x'], q['y'], q['d']
        w = min(max(q['W'] or 0.03, 0.015), 0.035)
        op = min(max((w + 0.03 - 0.002) / 0.109, 0.35), 0.6)      # < 0.9: the move keeps the yaw asked for
        zg = max(0.7805, (q['top'] or 0.78) - 0.014)
        grip(ARMS['a'], robo.OPEN, opening=op)
        reach = False
        for pitch in pitches:
            yaw = nang(d - 90.0)
            u = unit(d)
            gx, gy = x + s_off * u[0], y + s_off * u[1]
            pre = None
            for zp in (0.85, 0.83, 0.815):
                m = mv([gx, gy, zp], ARMS['a'], pitch=pitch, yaw=yaw, roll=0, path='auto', tag='pre%d' % pitch)
                if moved(m, 0.012):
                    pre = zp
                    break
            if pre is None:
                continue
            reach = True
            r = refine(dict(q, x=x, y=y, d=d))
            if r is not None:
                x, y, d = r
                yaw = nang(d - 90.0)
                u = unit(d)
                gx, gy = x + s_off * u[0], y + s_off * u[1]
                mv([gx, gy, pre], ARMS['a'], pitch=pitch, yaw=yaw, roll=0, path='line', tag='align')
            zgp = zg if pitch >= 89 else zg + 0.003
            m = mv([gx, gy, zgp], ARMS['a'], pitch=pitch, yaw=yaw, roll=0, path='line', tag='down')
            if m.ik_error:
                m = mv([gx, gy, zgp + 0.004], ARMS['a'], pitch=pitch, yaw=yaw, roll=0, path='line', tag='down2')
            if m.ik_error:
                reach = False
                mv([gx, gy, pre], ARMS['a'], path='line', tag='back-up')
                continue
            if m.blocked and m.final_xyz[2] > zgp + 0.008:
                E('grasp descent blocked at z %.3f: miss' % m.final_xyz[2])
                mv([gx, gy, pre], ARMS['a'], path='line', tag='blocked-up')
                return None
            if m.dist_to_target_m > 0.002 and not m.blocked:
                mv([gx, gy, m.target_xyz[2]], ARMS['a'], pitch=pitch, yaw=yaw, roll=0, path='line', tag='settle')
            g = grip(ARMS['a'], robo.CLOSE)
            if g.holding and 0.006 <= (g.width_m or 0) <= 0.05:
                return dict(pitch=pitch, yaw=yaw, d=d, x=x, y=y, gx=gx, gy=gy, zg=zgp, s=s_off, w=g.width_m, op=op)
            E('grasp miss (holding %s width %s)' % (g.holding, g.width_m))
            grip(ARMS['a'], robo.OPEN, opening=op)
            mv([gx, gy, pre], ARMS['a'], path='line', tag='miss-up')
            return None
        return 'far' if not reach else None


    def clear_of_pens(x, y, d, L, others):
        me = dict(x=x, y=y, d=d, L=L)
        u = unit(d)
        for o in others:
            for t in np.linspace(-L / 2, L / 2, 7):
                px, py = x + t * u[0], y + t * u[1]
                if seg_dist(px, py, o) < 0.045:
                    return False
        return True


    def drag_closer(q, others):
        """Slide a pen whose upper-end grasp point is out of a straight-down reach towards the robot."""
        x, y, d = q['x'], q['y'], q['d']
        L = q['L'] or 0.15
        u = unit(d)
        st = s_top(q)
        cands = []
        for dy in (0.0, -0.04, -0.08):
            for dx in (0.0, -0.05, 0.05, -0.10):
                ty = min(y, -0.085 - max(0.0, st * u[1])) + dy
                tx = min(max(x, -0.33), -0.07 - max(0.0, st * u[0])) + dx
                if tx < -0.40 or ty < -0.24:
                    continue
                if clear_of_pens(tx, ty, d, L, others):
                    cands.append((tx, ty))
        if not cands:
            E('drag: no free spot')
            return None
        tx, ty = cands[0]
        w = min(max(q['W'] or 0.03, 0.015), 0.035)
        op = min(max((w + 0.03 - 0.002) / 0.109, 0.35), 0.6)
        zg = max(0.7805, (q['top'] or 0.78) - 0.014)
        grip(ARMS['a'], robo.OPEN, opening=op)
        got = None
        tries = 0
        for pitch in (80, 70, 60, 50, 45):
            for s in (0.0, -L / 4.0, L / 6.0):
                if got or tries >= 2:
                    break
                yaw = nang(d - 90.0)
                gx, gy = x + s * u[0], y + s * u[1]
                pre = None
                for zp in (0.85, 0.83, 0.815):
                    m = mv([gx, gy, zp], ARMS['a'], pitch=pitch, yaw=yaw, roll=0, path='auto', tag='dpre%d' % pitch)
                    if moved(m, 0.012):
                        pre = zp
                        break
                if pre is None:
                    continue
                m = mv([gx, gy, zg + 0.002], ARMS['a'], pitch=pitch, yaw=yaw, roll=0, path='line', tag='ddown')
                if m.ik_error:
                    mv([gx, gy, pre], ARMS['a'], path='line', tag='dback')
                    continue
                tries += 1
                g = grip(ARMS['a'], robo.CLOSE)
                if g.holding and 0.006 <= (g.width_m or 0) <= 0.05:
                    got = (pitch, yaw, gx, gy, pre)
                else:
                    grip(ARMS['a'], robo.OPEN, opening=op)
                    mv([gx, gy, pre], ARMS['a'], path='line', tag='dmiss')
            if got or tries >= 2:
                break
        if got is None:
            E('drag: no grasp')
            return None
        pitch, yaw, gx, gy, pre = got
        mv([gx, gy, zg + 0.045], ARMS['a'], gripper=robo.CLOSE, path='line', tag='dlift')
        ex, ey = gx + (tx - x), gy + (ty - y)
        m = mv([ex, ey, zg + 0.045], ARMS['a'], gripper=robo.CLOSE, path='line', tag='dslide')
        if m.ik_error:
            m = mv([ex, ey, zg + 0.045], ARMS['a'], gripper=robo.CLOSE, path='auto', tag='dslide2')
        fx, fy = m.final_xyz[0], m.final_xyz[1]
        mv([fx, fy, zg + 0.004], ARMS['a'], gripper=robo.CLOSE, path='line', tag='dset')
        grip(ARMS['a'], robo.OPEN, opening=op)
        mv([fx, fy, zg + 0.06], ARMS['a'], path='line', tag='dclear')
        nx, ny = x + (fx - gx), y + (fy - gy)
        forget(x, y, 0.04)
        KNOWN.append(dict(x=nx, y=ny, d=d))
        E('dragged pen from (%.3f,%.3f) to (%.3f,%.3f) at pitch %d' % (x, y, nx, ny, pitch))
        return dict(q, x=nx, y=ny)


    def rotm(pitch, yaw, roll):
        """Gripper orientation (the library's convention: Rz(90 + yaw) Ry(pitch) Rx(roll)); columns are the
        pointing direction, the closing direction and their normal."""
        a, b, c = math.radians(90.0 + yaw), math.radians(pitch), math.radians(roll)
        rz = np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])
        ry = np.array([[math.cos(b), 0.0, math.sin(b)], [0.0, 1.0, 0.0], [-math.sin(b), 0.0, math.cos(b)]])
        rx = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(c), -math.sin(c)], [0.0, math.sin(c), math.cos(c)]])
        return rz @ ry @ rx


    def bottom_offset(th, delta, below, pitch, yaw, roll=0.0):
        """Lower end of a pen grasped at pitch th (axis delta under the grasp point, below m from the grasp
        to the lower end), relative to the grasp point, with the gripper at (pitch, yaw, roll)."""
        R = rotm(pitch, yaw, roll)
        t = math.radians(th)
        axis = R @ np.array([delta * math.sin(t), 0.0, -delta * math.cos(t)])
        up = R @ np.array([math.cos(t), 0.0, math.sin(t)])          # towards the upper end
        return axis - below * up


    FLOOR = 0.795


    BOT_TARGET = FLOOR + 0.009     # the pen's lower end is let go here (no pressing)


    SLOTS = {'thick': ((0.014, 0.010), (-0.013, 0.010), (-0.004, -0.017), (-0.020, -0.012)),
             'thin': ((0.010, -0.020), (-0.018, -0.016), (-0.021, 0.006), (0.017, -0.011))}


    USED = {'thick': 0, 'thin': 0}


    TOPS = []                      # top heights of the pens put in so far


    def ins_yaws(kind, w, hxy):
        nat = yaw_to(hxy[0], hxy[1])
        if kind == 'thick':
            # thin side (2.3-2.5 cm) along x: across the fingers when they closed on it, else along the heading
            first = 0.0 if w < 0.029 else -90.0 * SG()
            return (first, first + 12.0 * SG() if abs(first) > 45 else first - 12.0 * SG(), nat, nat - 20.0 * SG())
        return (nat, nat - 20.0 * SG(), nat + 20.0 * SG(), -90.0 * SG())


    LEAN = 10.0                # deg: each pen is tilted away from the right gripper before release


    FSLOTS = {'thick': ((0.007, -0.0135), (0.007, 0.0135), (-0.010, 0.000), (0.000, 0.000)),
              'thin': ((-0.016, -0.010), (-0.016, 0.010), (0.000, 0.000), (-0.008, 0.000))}


    CAV = (-0.005, -0.010)


    LDIR = {}


    def far_dir():
        """Unit 2-vector pointing away from the right gripper that holds the holder (its pointing direction)."""
        if not HOLD:
            return None
        return hvec_yaw(HOLD['yaw'])


    def lean_far(th, delta, below, phi, yaw_i, fu, lean0=LEAN, corr=0.0):
        """Keep the pen's lower end where it is and tilt the pen LEAN deg towards fu (a pitch and roll change
        about the grasp), so that when let go it falls away from the right gripper."""
        tcp = np.array(ME().tcp_pos, dtype=float)
        bot = tcp + bottom_offset(th, delta, below, phi, yaw_i)
        t = math.radians(th)
        for lean in (lean0, min(lean0, 6.0) - 2.0):
            want = math.sin(math.radians(lean))
            best = None
            for dp in range(-16, 17, 2):
                for dr in range(-16, 17, 2):
                    R = rotm(phi + dp, yaw_i, dr)
                    up = R @ np.array([math.cos(t), 0.0, math.sin(t)])
                    along = float(np.dot(up[:2], fu))
                    side = float(up[0] * fu[1] - up[1] * fu[0])
                    sc = abs(along - want) + 0.7 * abs(side) + 0.002 * (abs(dp) + abs(dr))
                    if best is None or sc < best[0]:
                        best = (sc, dp, dr, along, side)
            sc, dp, dr, along, side = best
            new = bot - bottom_offset(th, delta, below, phi + dp, yaw_i, dr)
            m = mv(list(new + np.array([0.0, 0.0, 0.002])), ARMS['a'], gripper=robo.CLOSE, pitch=phi + dp - corr, yaw=yaw_i,
                   roll=dr, path='line', tag='lean')
            if m.ik_error is None and m.dist_to_target_m < 0.01:
                E('leaned %.0f deg away from the holding gripper (dp %+d dr %+d, along %.2f side %.2f)' % (
                    lean, dp, dr, along, side))
                return True
        E('lean not reachable')
        return False


    def slow_turn(gr, th, below):
        """Lift the pen at its grasp pitch (the yaw may turn: the pen lies flat, gravity does not mind) as high
        as the arm reaches, then lower the pitch in 30 deg line steps at that yaw (a rotation about the closing
        axis, which tips the pen's upper end up) until it hangs vertically, raising the arm again between steps
        when a step is out of reach.  A fast joint-space turn lets a pen gripped near its end slip about the
        closing axis and stay lying in the fingers."""
        c = ME().tcp_pos
        yaw0 = gr['yaw']
        got = None
        for zt in (1.0, 0.97, 0.94, 0.92, 0.90):
            for dy in (0.0, 30.0, -30.0, 60.0, -60.0):
                m = mv([c[0], c[1], zt], ARMS['a'], gripper=robo.CLOSE, pitch=th, yaw=nang(yaw0 + dy), roll=0,
                       path='line', tag='slift')
                if m.ik_error is None and m.dist_to_target_m < 0.015:
                    got = (m.final_xyz[2], nang(yaw0 + dy))
                    break
            if got:
                break
        if got is None:
            st = ME()
            got = (st.tcp_pos[2], yaw0)
            E('slow turn: no lift, turning at z %.3f' % got[0])
        z, yw = got
        c = ME().tcp_pos
        phi = th - 90.0
        done = th
        for p in (th - 30.0, th - 60.0, phi):
            if p >= done - 1 or p < phi - 0.5:
                continue
            ok = False
            for zt in (z, 1.0, 0.97, 0.94):
                if zt < z - 1e-3:
                    continue
                if zt > z + 1e-3:
                    m = mv([c[0], c[1], zt], ARMS['a'], gripper=robo.CLOSE, pitch=done, yaw=yw, roll=0, path='line',
                           tag='sraise')
                    if m.ik_error is not None or m.dist_to_target_m > 0.015:
                        continue
                    z = m.final_xyz[2]
                if z - below * math.sin(math.radians(th - p)) < TABLE_Z + 0.02:
                    continue
                m = mv([c[0], c[1], z], ARMS['a'], gripper=robo.CLOSE, pitch=p, yaw=yw, roll=0, path='line',
                       tag='sturn')
                if m.ik_error is None and m.dist_to_target_m < 0.02:
                    ok = True
                    break
            if not ok:
                break
            done = p
        E('slow turn to pitch %.0f at z %.3f yaw %.0f' % (done, z, yw))
        return done


    def pen_tilt(q, th, delta, below, L, w):
        """Tilt of the held pen about the closing axis, from the head camera: the SAM box of the pen against
        the projected pen for tilts -60..60 deg (0 = where the grasp model puts it).  (alpha, fit, fit0, box)
        or None."""
        try:
            sg = robo.segment(q['prompt'], camera='cam_head')
        except Exception as e:
            P('segment error', str(e)[:60])
            return None
        if (not sg.found) or sg.box is None:
            return None
        try:
            b = [float(v) for v in list(sg.box)[:4]]
        except Exception:
            return None
        if max(b) <= 1.5:
            b = [b[0] * 640, b[1] * 480, b[2] * 640, b[3] * 480]
        c0, r0, c1, r1 = b
        st = ME()
        g = np.array(st.tcp_pos, dtype=float)
        gp = head_px(g)
        if gp is None or not (r0 - 25 <= gp[0] <= r1 + 25 and c0 - 25 <= gp[1] <= c1 + 25):
            return ('off', None, None, b)
        K = CAM['K']
        dist = float(np.linalg.norm(g - CAM['E'][:3, 3]))
        m = K[0, 0] * 0.5 * w / max(dist, 0.2)
        t = math.radians(th)
        best, s0 = None, None
        for a in range(-60, 61, 3):
            R = rotm(st.pitch + a, st.yaw, st.roll)
            low = g + bottom_offset(th, delta, below, st.pitch + a, st.yaw, st.roll)
            up = R @ np.array([math.cos(t), 0.0, math.sin(t)])
            pts = [head_px(low + up * L * k / 8.0) for k in range(9)]
            if any(pp is None for pp in pts):
                continue
            rows = [pp[0] for pp in pts]
            cols = [pp[1] for pp in pts]
            sc = (abs(max(rows) + m - r1) + abs(min(cols) - m - c0) + abs(max(cols) + m - c1)
                  + 0.5 * abs(min(rows) - m - r0))
            if a == 0:
                s0 = sc
            if best is None or sc < best[0]:
                best = (sc, a)
        if best is None or s0 is None:
            return None
        return (best[1], best[0], s0, b)


    def fix_tilt(q, th, delta, below, L, w):
        """Measure the held pen's tilt and turn the gripper pitch to hang it vertically.  Returns the
        correction applied (deg): the gripper's pitch is then (model pitch - correction)."""
        r = pen_tilt(q, th, delta, below, L, w)
        if r is None or r[0] == 'off':
            E('tilt: no reading (%s)' % (('box off the gripper %s' % [round(v) for v in r[3]]) if r else 'not found'))
            return 0.0
        a, sc, s0, b = r
        if abs(a) < 10 or s0 - sc < 10 or sc > 30:
            E('tilt: %+d deg fit %.0f px (vertical %.0f px): kept %s' % (a, sc, s0, [round(v) for v in b]))
            return 0.0
        st = ME()
        c = st.tcp_pos
        m = mv(list(c), ARMS['a'], gripper=robo.CLOSE, pitch=st.pitch - a, yaw=st.yaw, roll=st.roll, path='line',
               tag='tilt')
        if not moved(m, 0.015):
            m = mv([c[0], c[1], c[2] + 0.03], ARMS['a'], gripper=robo.CLOSE, pitch=st.pitch - a, yaw=st.yaw,
                   roll=st.roll, path='line', tag='tilt2')
            if not moved(m, 0.015):
                E('tilt: %+d deg fit %.0f px (vertical %.0f px): correction not reachable' % (a, sc, s0))
                return 0.0
        r2 = pen_tilt(q, th, delta, below, L, w)
        # the model now assumes the gripper at the old pitch: a new reading is relative to the corrected pose
        if r2 is not None and r2[0] != 'off':
            a2 = r2[0]
            E('tilt: %+d deg fit %.0f px (vertical %.0f px): pitch %.0f -> %.0f, now %+d deg' % (
                a, sc, s0, st.pitch, st.pitch - a, a2))
            if abs(a2) > abs(a) and r2[1] < 30:
                mv(list(ME().tcp_pos), ARMS['a'], gripper=robo.CLOSE, pitch=st.pitch, yaw=st.yaw, roll=st.roll,
                   path='line', tag='untilt')
                E('tilt: worse, reverted')
                return 0.0
        else:
            E('tilt: %+d deg fit %.0f px (vertical %.0f px): pitch %.0f -> %.0f' % (a, sc, s0, st.pitch,
                                                                                   st.pitch - a))
        return float(a)


    CNT = {'in': 0}


    EARLY_RELEASE = False


    def leave_pen(fz):
        st = ME()
        c0 = st.tcp_pos
        h = hvec_yaw(st.yaw)
        for d in (0.11, 0.08, 0.06):
            m = mv([c0[0] - d * h[0], c0[1] - d * h[1], c0[2]], ARMS['a'], path='line', tag='back1')
            if m.ik_error is None and m.dist_to_target_m < 0.015:
                c1 = ME().tcp_pos
                m2 = mv([c1[0], c1[1], max(c1[2] + 0.06, 1.0)], ARMS['a'], path='line', tag='up1')
                if m2.ik_error:
                    mv([c1[0], c1[1], c1[2] + 0.04], ARMS['a'], path='line', tag='up1b')
                c2 = ME().tcp_pos
                m3 = mv([c2[0] - 0.08 * SG(), c2[1] - 0.04, c2[2]], ARMS['a'], path='line', tag='away1')
                if m3.ik_error:
                    mv([c2[0] - 0.08 * SG(), c2[1] - 0.04, c2[2]], ARMS['a'], path='auto', tag='away1b')
                return
        E('leave: could not back out first; lifting')
        leave_pen_lift(fz)


    def leave_pen_lift(fz):
        """After opening on a pen standing in the holder: lift straight up until the grasp point is ~7 cm over
        the pen's top, then back out along the gripper's own pointing direction (no finger crosses the pen),
        then away.  A sideways move with the fingers near the top tipped long pens over the rim."""
        st = ME()
        c0 = st.tcp_pos
        h = hvec_yaw(st.yaw)
        top = TOPS[-1] if TOPS else fz + 0.05
        zc = None
        for zt in (top + 0.075, top + 0.06, top + 0.045, top + 0.03):
            if zt <= c0[2] + 0.005:
                zc = c0[2]
                break
            m = mv([c0[0], c0[1], zt], ARMS['a'], path='line', tag='clear')
            if m.ik_error is None and m.dist_to_target_m < 0.012:
                zc = m.final_xyz[2]
                break
        if zc is None:
            m = mv([c0[0], c0[1], c0[2] + 0.04], ARMS['a'], path='line', tag='clear0')
            zc = ME().tcp_pos[2]
            E('leave: lift only to %.3f (pen top ~%.3f)' % (zc, top))
        c1 = ME().tcp_pos
        backed = False
        for d in (0.10, 0.07, 0.045):
            m = mv([c1[0] - d * h[0], c1[1] - d * h[1], c1[2]], ARMS['a'], path='line', tag='back')
            if m.ik_error is None and m.dist_to_target_m < 0.015:
                backed = True
                break
        if not backed:
            E('leave: could not back out along the heading')
        c2 = ME().tcp_pos
        m = mv([c2[0] - 0.08 * SG(), c2[1] - 0.04, max(c2[2], 1.0)], ARMS['a'], path='line', tag='away')
        if m.ik_error:
            mv([c2[0] - 0.08 * SG(), c2[1] - 0.04, c2[2]], ARMS['a'], path='auto', tag='away2')


    def carry(xyz, pitch, yaw, tag):
        m = mv(xyz, ARMS['a'], gripper=robo.CLOSE, pitch=pitch, yaw=yaw, roll=0, path='line', tag=tag + 'L')
        if moved(m, 0.02):
            return m
        c = ME().tcp_pos
        m1 = mv(list(c), ARMS['a'], gripper=robo.CLOSE, pitch=pitch, yaw=yaw, roll=0, path='line', tag=tag + 'R')
        if m1.ik_error is None and m1.dist_to_target_m < 0.015:
            m = mv(xyz, ARMS['a'], gripper=robo.CLOSE, pitch=pitch, yaw=yaw, roll=0, path='line', tag=tag + 'T')
            if moved(m, 0.02):
                return m
        return mv(xyz, ARMS['a'], gripper=robo.CLOSE, pitch=pitch, yaw=yaw, roll=0, path='auto', tag=tag)


    def insert_pen(gr, q, hxy):
        LDIR.clear()
        """Turn the held pen upright, carry it over its slot in the held holder, lower it until its lower end
        is near the floor (the fingers staying above the rim and the pens already in); release."""
        th = gr['pitch']
        L = min(max(q['L'] or 0.15, 0.13), 0.19)
        below = L / 2.0 + gr['s']              # grasp point -> lower (check) end
        w = gr.get('w') or 0.02
        kind = 'thick' if w >= 0.021 else 'thin'
        if q['top'] is not None:
            axis_z = 0.5 * (q['top'] + TABLE_Z)
        else:
            axis_z = TABLE_Z + 0.5 * w
        delta = min(max(gr['zg'] - axis_z, -0.008), 0.008)
        x, y, zg = gr['gx'], gr['gy'], gr['zg']
        for dz in (0.12, 0.10, 0.08, 0.06):
            m = mv([x, y, zg + dz], ARMS['a'], gripper=robo.CLOSE, path='line', tag='lift')
            if m.ik_error is None:
                break
        if ME().gripper < 0.008:
            E('LOST the pen while lifting')
            return False
        done = slow_turn(gr, th, below)
        if done > th - 25 and ARMS['a'] == 'left':
            # not turned at all (the lift and the first pitch step were out of reach here): carry the pen, still
            # lying in the fingers, to where the arm has room and turn it there (a fast joint swing instead would
            # leave it lying in the fingers)
            c = ME().tcp_pos
            for (mx, my) in ((-0.20, -0.15), (-0.13, -0.19), (-0.26, -0.08)):
                m = mv([mx, my, max(c[2], 0.88)], ARMS['a'], gripper=robo.CLOSE, path='line', tag='reloc')
                if moved(m, 0.02):
                    break
            done = slow_turn(gr, th, below)
            E('slow turn retried at (%.2f,%.2f): pitch %.0f' % (ME().tcp_pos[0], ME().tcp_pos[1], done))
            x, y = ME().tcp_pos[0], ME().tcp_pos[1] - 0.02
        if ME().gripper < 0.008:
            E('LOST the pen while turning slowly')
            return False
        maxtop = max(TOPS) if TOPS else 0.0
        bfly = max(RIM + 0.05, maxtop + 0.03)  # the pen's lower end while flying over
        phi = th - 90.0
        up = None
        for zup in (max(1.02, bfly + below), max(1.0, bfly + below - 0.03), 1.0):
            for yaw_r in (-30.0 * SG(), yaw_to(hxy[0], hxy[1]), 0.0, -60.0 * SG()):
                m = carry([x, y + 0.02, zup], phi, yaw_r, 'upright')
                if moved(m, 0.03):
                    up = (phi, yaw_r)
                    break
            if up:
                break
        if up is None:
            E('cannot turn the pen upright')
            return False
        if ME().gripper < 0.008:
            E('LOST the pen while turning')
            return False
        corr = fix_tilt(q, th, delta, below, L, w)
        pc = phi - corr
        k = USED[kind]
        centre = (kind == 'thin' and L >= 0.165 and CNT['in'] == 0 and ARMS['a'] == 'left')
        sl = SLOTS[kind][k % len(SLOTS[kind])]
        B = np.array([hxy[0] + sl[0], hxy[1] + sl[1]])
        fu = far_dir()
        if fu is not None and ARMS['a'] == 'left':
            fv = np.array([fu[1], -fu[0]])
            a_, b_ = (0.0, 0.0) if centre else FSLOTS[kind][k % len(FSLOTS[kind])]
            B = np.array(hxy) + (a_ + CAV[0]) * fu + (b_ + CAV[1]) * fv
            rr = a_ * fu + b_ * fv
            if float(np.linalg.norm(rr)) > 0.005:
                LDIR['v'] = -rr / float(np.linalg.norm(rr))     # lean towards the middle of the cavity
            else:
                LDIR['v'] = fu
        ins = None
        for yaw_i in ins_yaws(kind, w, hxy):
            off = bottom_offset(th, delta, below, phi, yaw_i)
            tx, ty = B[0] - off[0], B[1] - off[1]
            drop = -off[2]
            m = carry([tx, ty, bfly + drop], pc, yaw_i, 'over')
            if moved(m, 0.02):
                ins = (tx, ty, drop, yaw_i, off)
                break
        if ins is None:
            E('cannot reach above the holder')
            return False
        tx, ty, drop, yaw_i, off = ins
        zrel = RIM + 0.018 + 0.045 * math.sin(math.radians(max(0.0, -phi)))   # finger bases above the rim
        z_low = max(zrel, BOT_TARGET + drop)
        m = mv([tx, ty, z_low], ARMS['a'], gripper=robo.CLOSE, path='line', tag='lower')
        if m.ik_error:
            # out of reach: other insertion yaws first, then the lowest reachable height
            cur = ME().tcp_pos
            for yaw_j in ins_yaws(kind, w, hxy):
                if abs(nang(yaw_j - yaw_i)) < 1:
                    continue
                off2 = bottom_offset(th, delta, below, phi, yaw_j)
                tx2, ty2 = B[0] - off2[0], B[1] - off2[1]
                m2 = mv([tx2, ty2, bfly - off2[2]], ARMS['a'], gripper=robo.CLOSE, pitch=pc, yaw=yaw_j, roll=0,
                        path='auto', tag='over2')
                if not moved(m2, 0.02):
                    continue
                z2 = max(zrel, BOT_TARGET - off2[2])
                m3 = mv([tx2, ty2, z2], ARMS['a'], gripper=robo.CLOSE, path='line', tag='lower-y')
                if m3.ik_error is None:
                    m, tx, ty, drop, yaw_i, off, z_low = m3, tx2, ty2, -off2[2], yaw_j, off2, z2
                    break
            if m.ik_error:
                mv([tx, ty, cur[2]], ARMS['a'], gripper=robo.CLOSE, pitch=pc, yaw=yaw_i, roll=0, path='auto', tag='reover')
                for dz in (0.01, 0.02, 0.03, 0.045, 0.06):
                    m4 = mv([tx, ty, z_low + dz], ARMS['a'], gripper=robo.CLOSE, path='line', tag='lower-hi')
                    if m4.ik_error is None:
                        m = m4
                        break
        fz = m.final_xyz[2]
        bottom = fz - drop
        blocked = m.blocked
        note = ''
        if False:
            # landed on another pen: try up to three other spots close by, keep the lowest
            r = B - np.array(hxy)
            nr = float(np.linalg.norm(r)) or 1.0
            ru = r / nr
            perp = np.array([-ru[1], ru[0]])
            cands = [B + 0.011 * perp, B - 0.011 * perp, B - 0.010 * ru]
            cands = [c for c in cands if math.hypot(c[0] - hxy[0], c[1] - hxy[1]) < 0.027]
            best = (bottom, tx, ty, fz, blocked)
            cx, cy, cz = tx, ty, fz
            tried = []
            for c in cands:
                if best[0] <= FLOOR + 0.016:
                    break
                mv([cx, cy, cz + 0.025], ARMS['a'], gripper=robo.CLOSE, path='line', tag='reup')
                tx2, ty2 = c[0] - off[0], c[1] - off[1]
                mv([tx2, ty2, cz + 0.025], ARMS['a'], gripper=robo.CLOSE, path='line', tag='shift')
                m2 = mv([tx2, ty2, z_low], ARMS['a'], gripper=robo.CLOSE, path='line', tag='lower2')
                cx, cy, cz = tx2, ty2, m2.final_xyz[2]
                b2 = cz - drop
                tried.append('%.3f' % b2)
                if b2 < best[0] - 0.004:
                    best = (b2, tx2, ty2, cz, m2.blocked)
            if (abs(best[1] - cx) > 1e-4 or abs(best[2] - cy) > 1e-4):
                mv([cx, cy, cz + 0.025], ARMS['a'], gripper=robo.CLOSE, path='line', tag='reup')
                mv([best[1], best[2], cz + 0.025], ARMS['a'], gripper=robo.CLOSE, path='line', tag='back')
                m3 = mv([best[1], best[2], z_low], ARMS['a'], gripper=robo.CLOSE, path='line', tag='lower3')
                cz = m3.final_xyz[2]
                best = (cz - drop, best[1], best[2], cz, m3.blocked)
            note = ' (landed at %.3f; tried %s)' % (bottom, ' '.join(tried))
            bottom, tx, ty, fz, blocked = best
        if not centre:
            USED[kind] += 1
        TOPS.append((bottom if blocked else FLOOR + 0.01) + L)
        E('pen %s in slot %s%d%s (w %.3f, th %d, yaw %.0f): bottom at %.3f%s%s' % (
            q['prompt'], kind, k, ' CENTRE' if centre else '', w, th, yaw_i, bottom, ' BLOCKED' if blocked else '', note))
        fu = LDIR.get('v') if ARMS['a'] == 'left' else None
        if fu is None:
            fu = far_dir()
        if EARLY_RELEASE and ARMS['a'] == 'left' and HOLD and not HOLD.get('released') and CNT['in'] >= 3:
            E('last pen: the holder is let go before the pen')
            release_holder()
        leaned = False
        if ARMS['a'] == 'left' and far_dir() is not None:


            ld = far_dir() if centre else (LDIR.get('v') if LDIR.get('v') is not None else far_dir())
            leaned = lean_far(th, delta, below, phi, yaw_i, ld, 10.0 if kind == 'thick' else 8.0, corr=corr)
        grip(ARMS['a'], robo.OPEN)
        if leaned:
            # the finger on the lean side holds the pen up: take it away before lifting
            c = ME().tcp_pos
            mv([c[0] + 0.025 * fu[0], c[1] + 0.025 * fu[1], c[2]], ARMS['a'], path='line', tag='unlean')
        leave_pen(fz)
        grip(ARMS['a'], robo.OPEN)
        return True


    def is_thick(q):
        if q['W'] is not None:
            return q['W'] >= 0.022
        p = q['prompt']
        return ('highlighter' in p) or (p == 'purple marker')


    COLS = {'light blue highlighter': ((85, 18, 170), (105, 255, 255), 0.05, 0.018),
            'purple marker': ((120, 60, 40), (170, 255, 255), 0.05, 0.018),
            'white pen': ((0, 0, 205), (180, 28, 255), 0.022, 0.009),
            'black pen': ((0, 0, 0), (180, 255, 50), 0.022, 0.009)}


    def head_rays(rows, cols, z):
        if 'K' not in CAM:
            head_ray(240, 320, 0.8)
        K, Ex = CAM['K'], CAM['E']
        d = np.stack([(cols - K[0, 2]) / K[0, 0], -(rows - K[1, 2]) / K[1, 1], -np.ones_like(rows)], 1)
        d = d @ Ex[:3, :3].T
        o = Ex[:3, 3]
        t = (z - o[2]) / d[:, 2]
        return o[None, :] + t[:, None] * d


    def standing_px(rc, hxy):
        """True when the head camera's ray through pixel rc passes within 3.5 cm of the holder's axis between
        z 0.85 and 1.0: a pen standing (or leaning) in the holder, seen above its rim."""
        for z in (0.85, 0.875, 0.90, 0.925, 0.95, 0.975, 1.0):
            p = head_ray(float(rc[0]), float(rc[1]), z)
            if math.hypot(p[0] - hxy[0], p[1] - hxy[1]) < 0.042:
                return True
        return False


    def near_ok(x, y, hxy, dmax=0.26, rc=None):
        """A lying pen, not one standing in the holder (those project behind it) nor the holder itself."""
        dh = math.hypot(x - hxy[0], y - hxy[1])
        if dh > dmax:
            return False


        # pens standing in it are told apart by the ray through their centroid pixel
        if rc is not None:
            if standing_px(rc, hxy):
                return False
        elif y > hxy[1] + 0.02 and abs(x - hxy[0]) < 0.05:
            return False
        return dh > 0.043


    def colour_pens(hxy, area=(-0.47, 0.40, -0.27, 0.16), dmax=0.26):
        try:
            img = np.asarray(robo.image('cam_head'))
        except Exception as e:
            P('image error', str(e)[:60])
            return []
        if img.ndim != 3 or img.shape[2] < 3:
            return []
        img = np.ascontiguousarray(img[:, :, :3]).astype(np.uint8)
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        arm = np.zeros(img.shape[:2], np.uint8)
        st = robo.state()
        held_r = bool(HOLD) and HOLD.get('xyz') is not None and not HOLD.get('released')
        for nm, a in (('left', st.left), ('right', st.right)):
            pts, rad = [a.tcp_pos, a.eef_pos], 60
            if nm == 'right' and held_r:

                # the tcp, not the holder's surroundings, so pens lying by the held holder can be seen
                pv = point_vec(HOLD['pitch'], HOLD['yaw'])
                t = np.array(a.tcp_pos, dtype=float)
                pts, rad = [t - 0.07 * pv, t - 0.13 * pv, a.eef_pos], 40
            for p in pts:
                px = head_px(p)
                if px is not None and -100 < px[0] < 580 and -100 < px[1] < 740:
                    cv2.circle(arm, (int(px[1]), int(px[0])), rad, 255, -1)
        out = []
        for name, (lo, hi, wmax, zz) in COLS.items():
            m = cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
            m[arm > 0] = 0
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            n, lab, sts, _ = cv2.connectedComponentsWithStats(m)
            for k in range(1, n):
                if sts[k][4] < 50 or sts[k][4] > 4000:
                    continue
                rr, cc = np.nonzero(lab == k)
                w = head_rays(rr.astype(float), cc.astype(float), TABLE_Z + zz)[:, :2]
                c = w.mean(0)
                ev, evec = np.linalg.eigh(np.cov((w - c).T))
                u = evec[:, 1]
                pu = (w - c) @ u
                pv = (w - c) @ evec[:, 0]
                lo_, hi_ = np.percentile(pu, [2, 98])
                L = float(hi_ - lo_) * 1.04
                W = float(np.percentile(pv, 98) - np.percentile(pv, 2)) * 1.04
                mid = c + u * (lo_ + hi_) / 2.0
                x, y = float(mid[0]), float(mid[1])
                if not ((0.08 if name == 'black pen' else 0.10) <= L <= 0.21 and W <= wmax):
                    continue
                if not (area[0] < x < area[1] and area[2] < y < area[3]) or not near_ok(x, y, hxy, dmax,
                                                                                        (rr.mean(), cc.mean())):
                    continue
                if any(math.hypot(o['x'] - x, o['y'] - y) < 0.035 for o in out):
                    continue
                ax = math.degrees(math.atan2(u[1], u[0])) % 180.0
                out.append(dict(x=x, y=y, axis=ax, L=max(L, 0.14), W=None, top=None, sc=0.5, v=0, prompt=name))
        return out


    def lying_pens(hxy):
        """Every pen lying on the table within 26 cm of the holder (outside it): SAM3 prompts + colour blobs.
        Its check end is the end nearer the holder (it fell out of it)."""
        out = []
        for p in PEN_PROMPTS:
            s = loc(p)
            if s is None or (s.score or 0) < 0.3 or s.length_m is None:
                continue
            x, y, guessed = pen_xy(s)
            if not ((0.05 if guessed else 0.10) <= s.length_m <= 0.24):
                continue
            if not guessed:
                if s.width_m is None or s.width_m > 0.05:
                    continue
                if s.top_z is not None and s.top_z > 0.81:
                    continue
            if not (-0.47 < x < 0.40 and -0.27 < y < 0.16) or not near_ok(x, y, hxy, 0.60, s.centroid):
                continue
            if any(math.hypot(q['x'] - x, q['y'] - y) < 0.035 for q in out):
                continue
            out.append(dict(x=x, y=y, axis=s.long_axis_deg, L=s.length_m if not guessed else max(s.length_m, 0.14),
                            W=s.width_m if not guessed else None, top=s.top_z if not guessed else None,
                            sc=s.score or 0.0, v=0 if guessed else s.views, prompt=p))
        for q in colour_pens(hxy, dmax=0.60):
            if any(math.hypot(o['x'] - q['x'], o['y'] - q['y']) < 0.035 for o in out):
                continue
            out.append(q)
        hx, hy = hxy
        for q in out:
            dh = math.hypot(q['x'] - hx, q['y'] - hy)
            kn = None
            for k in KNOWN:
                dd = math.hypot(k['x'] - q['x'], k['y'] - q['y'])
                if dd < 0.05 and (kn is None or dd < kn[0]):
                    kn = (dd, k)
            moved_pen = q['x'] > 0.0 or dh < 0.12
            if kn is not None and not moved_pen:

                # never picked, 18-23 cm from the holder, got the fell-out rule and were turned check end up)
                q['d'] = dir_from(q['axis'], kn[1]['d'])
                how = 'known'
            elif dh > 0.20 and not moved_pen:

                q['d'] = dir_from(q['axis'])
                how = 'gen'
            else:
                u = unit(q['axis'])               # fell out of the holder: its check end is the end nearer it
                if float(np.dot(u, [q['x'] - hx, q['y'] - hy])) < 0:
                    u = -u
                q['d'] = math.degrees(math.atan2(u[1], u[0]))
                how = 'fell'
            q['how'] = how
            P('lying %-22s (%.3f,%.3f) d %.0f (%s) L %.3f W %s v%d, %.0f mm from the holder' % (
                q['prompt'], q['x'], q['y'], q['d'], how, q['L'], None if q['W'] is None else round(q['W'], 3), q['v'],
                1000 * dh))
        return out


    def rail_dist(q, hxy, s_off):
        """Distance from the holder's centre to the finger rail (+-9 cm along the closing line) of a straight-down
        grasp of q at s_off from its centre."""
        u = unit(q['d'])
        gp = np.array([q['x'], q['y']]) + s_off * u
        cl = unit(q['d'] + 90.0)
        return seg_point_dist(np.array(hxy, dtype=float), gp - 0.09 * cl, gp + 0.09 * cl)


    def rail_conflict(q, hxy, s_off=None):
        """The rail stands under the rim when pointing down: it lands on the holder within ~6 cm of its centre."""
        return rail_dist(q, hxy, s_top(q) if s_off is None else s_off) < 0.065


    def clear_offset(q, hxy):
        """A grasp offset near the usual one whose rail clears the holder (None if there is none)."""
        base = s_top(q)
        lo, hi = (base - 0.02, base + 0.012) if is_thick(q) else (-0.025, 0.025)
        cands = sorted((lo + k * 0.0025 for k in range(int(round((hi - lo) / 0.0025)) + 1)), key=lambda s: abs(s - base))
        for s in cands:
            if rail_dist(q, hxy, s) >= 0.065:
                return s
        return None


    def seg_point_dist(c, a, b):
        ab = b - a
        t = min(max(float(np.dot(c - a, ab) / max(float(np.dot(ab, ab)), 1e-9)), 0.0), 1.0)
        return float(np.linalg.norm(c - (a + t * ab)))


    def push_away(q, hxy, arm):
        """Push a pen lying close to the holder away with the closed gripper pointing down, the finger rail
        (+-9 cm along the closing line) kept >= 6 cm from the holder's centre: radially outward (heading radial)
        when there is room between the pen and the holder, else along the pen's own axis (closing line along it).
        Returns the new q or None."""
        hc = np.array(hxy, dtype=float)
        c = np.array([q['x'], q['y']], dtype=float)
        r = c - hc
        dh = float(np.linalg.norm(r))
        r = r / dh
        u = unit(q['d'])
        L = q['L'] or 0.15
        w = 0.03 if is_thick(q) else 0.015
        opts = []
        for kind, dvec, off, cl in (('radial', r, w / 2.0 + 0.016, np.array([-r[1], r[0]])),
                                    ('axial+', u, L / 2.0 + 0.015, u), ('axial-', -u, L / 2.0 + 0.015, -u)):
            st = c - dvec * off
            if float(np.linalg.norm(st - hc)) < 0.065:
                continue
            if seg_point_dist(hc, st - 0.09 * cl, st + 0.09 * cl) < 0.06:
                continue
            dist = 0.08 if kind != 'radial' else min(0.08, max(0.03, 0.16 - dh))
            e = st + dvec * dist
            if not (-0.45 < e[0] < 0.38 and -0.25 < e[1] < 0.14):
                continue
            ce = c + dvec * dist
            if ce[1] > hc[1] + 0.02 and abs(ce[0] - hc[0]) < 0.10:
                continue          # behind the holder: hidden from the head camera and hard to reach
            if arm == 'left' and ce[0] > 0.05:
                continue          # out of the left arm's straight-down reach
            # prefer the push that ends farthest from the holder, and on the arm's own side
            sc = float(np.linalg.norm(c + dvec * dist - hc)) + (0.03 if (dvec[0] < 0) == (arm == 'left') else 0.0)
            heading = np.array([cl[1], -cl[0]]) if kind != 'radial' else r
            opts.append((sc, kind, st, dvec, dist, heading))
        if not opts:
            E('push: no clear way')
            return None
        opts.sort(key=lambda o: -o[0])
        grip(arm, robo.CLOSE)
        for sc, kind, st, dvec, dist, heading in opts[:2]:
            yaw = math.degrees(math.atan2(-heading[0], heading[1]))
            ok = False
            for yw in (yaw, nang(yaw + 180.0)):
                for pitch in (90, 80):
                    m = mv([st[0], st[1], 0.85], arm, gripper=robo.CLOSE, pitch=pitch, yaw=yw, roll=0, path='auto',
                           tag='ppre')
                    if not moved(m, 0.015):
                        continue
                    m = mv([st[0], st[1], 0.787], arm, gripper=robo.CLOSE, path='line', tag='pdown')
                    if m.ik_error or (m.blocked and m.final_xyz[2] > 0.80):
                        mv([st[0], st[1], 0.85], arm, gripper=robo.CLOSE, path='line', tag='pup')
                        continue
                    ok = True
                    break
                if ok:
                    break
            if not ok:
                continue
            e = st + dvec * dist
            m = mv([e[0], e[1], 0.788], arm, gripper=robo.CLOSE, path='line', tag='push')
            moved_by = float(np.linalg.norm(np.array(m.final_xyz[:2]) - st))
            mv([m.final_xyz[0], m.final_xyz[1], 0.86], arm, gripper=robo.CLOSE, path='line', tag='pup2')
            grip(arm, robo.OPEN)
            nq = dict(q)
            k = max(0.0, moved_by - 0.004)
            nq['x'], nq['y'] = q['x'] + dvec[0] * k, q['y'] + dvec[1] * k
            E('pushed %s %s %.0f mm' % (q['prompt'], kind, 1000 * moved_by))
            return nq
        E('push: not reachable')
        grip(arm, robo.OPEN)
        return None


    STAGE = ((0.00, -0.20), (-0.04, -0.19), (0.03, -0.21), (-0.07, -0.20), (0.00, -0.17), (-0.03, -0.15))


    def relocate_right(q, hxy, others):
        ARMS['a'] = 'right'
        try:
            s0 = 0.0
            if rail_dist(q, hxy, 0.0) < 0.065:


                half = max(0.03, (q['L'] or 0.15) / 2.0 - 0.02)
                s0 = None
                for k in range(1, 15):
                    for s in (0.01 * k, -0.01 * k):
                        if abs(s) <= half and rail_dist(q, hxy, s) >= 0.065:
                            s0 = s
                            break
                    if s0 is not None:
                        break
                if s0 is None:
                    E('relocate: the rail would land on the holder at every grasp point')
                    return None
            gr = try_top_grasp(q, s0, pitches=(90, 80, 70, 60))
            flip = False
            if gr == 'far':
                gr = try_top_grasp(dict(q, d=nang(q['d'] + 180.0)), -s0, pitches=(90, 80, 70, 60))
                flip = True
            if not isinstance(gr, dict):
                E('relocate: no grasp (%s)' % gr)
                grip('right', robo.OPEN)
                return None
            spots = []
            for sx, sy in STAGE:
                if math.hypot(sx - hxy[0], sy - hxy[1]) < 0.12:
                    continue
                if all(seg_dist(sx, sy, o) > 0.05 for o in others):
                    spots.append((sx, sy))
            spots = spots or [STAGE[0]]
            zc = None
            for zt in (0.92, 0.90, 0.88, gr['zg'] + 0.09):
                m = mv([gr['gx'], gr['gy'], zt], 'right', gripper=robo.CLOSE, path='line', tag='rhigh')
                if moved(m, 0.015):
                    zc = m.final_xyz[2]
                    break
            if zc is None:
                zc = robo.state().right.tcp_pos[2]
            if gr['gy'] > -0.17:
                m = mv([gr['gx'], -0.21, zc], 'right', gripper=robo.CLOSE, path='line', tag='rway')
                if not moved(m, 0.03):
                    E('relocate: no way towards the robot at z %.3f' % zc)
            fx = fy = None
            for zc2 in (zc, zc - 0.025, zc - 0.05):
                if zc2 < zc - 1e-3:
                    c = robo.state().right.tcp_pos
                    mv([c[0], c[1], zc2], 'right', gripper=robo.CLOSE, path='line', tag='rlower')
                for sp in spots:
                    m = mv([sp[0], sp[1], zc2], 'right', gripper=robo.CLOSE, path='line', tag='rcarry')
                    if moved(m, 0.03):
                        fx, fy = m.final_xyz[0], m.final_xyz[1]
                        break
                if fx is not None:
                    break
            if fx is None:
                c = robo.state().right.tcp_pos
                fx, fy = c[0], c[1]
                E('relocate: no stage spot reached, setting down at (%.3f,%.3f)' % (fx, fy))
            mv([fx, fy, gr['zg'] + 0.004], 'right', gripper=robo.CLOSE, path='line', tag='rset')
            grip('right', robo.OPEN, opening=gr['op'])
            mv([fx, fy, gr['zg'] + 0.07], 'right', path='line', tag='rclear')
            nq = dict(q, x=q['x'] + (fx - gr['gx']), y=q['y'] + (fy - gr['gy']),
                      d=nang(gr['d'] + 180.0) if flip else gr['d'], top=None, v=0)
            E('relocated %s to (%.3f,%.3f)' % (q['prompt'], nq['x'], nq['y']))
            return nq
        finally:
            ARMS['a'] = 'left'
            home('right')


    MISSES = {}


    def regrab_holder(hxy):
        """Grip the holder again with the right arm, coming in along the reverse of its release path (from the
        right, below the rim, then forward along the pointing direction), so no finger crosses the pens' tops."""
        hx, hy = hxy
        grip('right', robo.OPEN)
        tries = []
        if HOLD.get('pitch') is not None:
            tries.append((HOLD['pitch'], HOLD['yaw']))
        tries += [(10.0, right_yaw_to(hx, hy)), (15.0, right_yaw_to(hx, hy) + 15.0), (15.0, right_yaw_to(hx, hy) - 15.0)]
        for pitch, yaw in tries:
            zg = 0.805 if pitch <= 12 else 0.810
            pv = point_vec(pitch, yaw)
            for back in (0.10, 0.075):
                b = np.array([hx, hy, zg]) - back * pv
                ok = False
                for side in (0.10, 0.06, 0.0):
                    s = [b[0] + side, b[1] - 0.03 * (side > 0), b[2] + 0.01]
                    m = mv(s, 'right', gripper=robo.OPEN, pitch=pitch, yaw=yaw, roll=0, path='auto', tag='rgS')
                    if not moved(m, 0.015):
                        continue
                    if side > 0:
                        m = mv(list(b), 'right', gripper=robo.OPEN, path='line', tag='rgB')
                        if not moved(m, 0.012):
                            continue
                    ok = True
                    break
                if not ok:
                    continue
                m = mv([hx, hy, zg], 'right', gripper=robo.OPEN, path='line', tag='rgIn')
                if m.ik_error or m.dist_to_target_m > 0.015:
                    mv(list(b), 'right', gripper=robo.OPEN, path='line', tag='rgOut')
                    continue
                g = grip('right', robo.CLOSE)
                if g.holding and 0.05 < (g.width_m or 0) < 0.105:
                    st = robo.state().right
                    HOLD.update(pitch=st.pitch, yaw=st.yaw, xyz=tuple(st.tcp_pos), released=False)
                    E('holder gripped again pitch %.0f yaw %.0f width %.3f' % (st.pitch, st.yaw, g.width_m))
                    return True
                E('regrab miss: holding %s width %s' % (g.holding, g.width_m))
                grip('right', robo.OPEN)
                mv(list(b), 'right', gripper=robo.OPEN, path='line', tag='rgOut')
                MISSES['n'] = MISSES.get('n', 0) + 1
                if MISSES['n'] >= 2:

                    home('right')
                    return False
        home('right')
        return False
    _value_getters = {
        'table_z': (lambda: TABLE_Z),
        'receptacle_height': (lambda: HOLDER_H),
        'rim_offset': (lambda: RIM),
        'receptacle_xy': (lambda: HXY),
        'arms': (lambda: ARMS),
        'hold_config': (lambda: HOLD),
        'known_items': (lambda: KNOWN),
        'bottom_target': (lambda: BOT_TARGET),
        'insertion_slots': (lambda: SLOTS),
        'free_slots': (lambda: FSLOTS),
        'stage_state': (lambda: STAGE),
        'lead_dir': (lambda: LDIR),
        'count': (lambda: CNT),
        'floor_z': (lambda: FLOOR),
        'prompt_ladder': (lambda: LADDER),
        'start_time': (lambda: T0),
        'step_count': (lambda: USED),
    }
    def workspace_info():
        """Return current nominal workspace geometry and live episode-local skill state."""
        return {k: g() for k, g in _value_getters.items()}
    _fn_estimate_receptacle = holder_estimate
    _fn_estimate_receptacle.__name__ = 'estimate_receptacle'
    _fn_estimate_receptacle.__doc__ = 'Estimate the upright receptacle center XY from the head camera.'
    _fn_detect_slender_items = detect_pens
    _fn_detect_slender_items.__name__ = 'detect_slender_items'
    _fn_detect_slender_items.__doc__ = 'Detect slender cylindrical items using semantic and color cues.'
    _fn_detect_lying_items = lying_pens
    _fn_detect_lying_items.__name__ = 'detect_lying_items'
    _fn_detect_lying_items.__doc__ = 'List slender items lying outside the receptacle within working reach.'
    _fn_clear_grasp_offset = clear_offset
    _fn_clear_grasp_offset.__name__ = 'clear_grasp_offset'
    _fn_clear_grasp_offset.__doc__ = 'Find a grasp offset along a slender item that keeps gripper hardware clear of the rim.'
    _fn_check_rail_conflict = rail_conflict
    _fn_check_rail_conflict.__name__ = 'check_rail_conflict'
    _fn_check_rail_conflict.__doc__ = 'Check whether gripper rail collides with the receptacle rim at s_off.'
    _fn_stabilize_receptacle = hold_holder
    _fn_stabilize_receptacle.__name__ = 'stabilize_receptacle'
    _fn_stabilize_receptacle.__doc__ = 'Side-grasp the receptacle with the support arm, place at target, and keep holding.'
    _fn_release_receptacle = release_holder
    _fn_release_receptacle.__name__ = 'release_receptacle'
    _fn_release_receptacle.__doc__ = 'Open and retract the support arm cleanly away from the receptacle.'
    _fn_try_top_grasp = try_top_grasp
    _fn_try_top_grasp.__name__ = 'try_top_grasp'
    _fn_try_top_grasp.__doc__ = 'Refine from wrist view, descend, and top-grasp a slender item at s_off.'
    _fn_drag_closer = drag_closer
    _fn_drag_closer.__name__ = 'drag_closer'
    _fn_drag_closer.__doc__ = 'Slide an out-of-reach slender item closer toward the robot.'
    _fn_insert_slender_item = insert_pen
    _fn_insert_slender_item.__name__ = 'insert_slender_item'
    _fn_insert_slender_item.__doc__ = 'Carry a grasped slender item over the receptacle mouth and insert vertically.'
    _fn_relocate_right_side = relocate_right
    _fn_relocate_right_side.__name__ = 'relocate_right_side'
    _fn_relocate_right_side.__doc__ = 'Use the right arm to move a far-right item into the left working zone.'
    _fn_push_item_aside = push_away
    _fn_push_item_aside.__name__ = 'push_item_aside'
    _fn_push_item_aside.__doc__ = 'Push a slender item resting right against the receptacle clear for grasping.'
    _fn_reacquire_receptacle = regrab_holder
    _fn_reacquire_receptacle.__name__ = 'reacquire_receptacle'
    _fn_reacquire_receptacle.__doc__ = 'Re-grasp the receptacle with the support arm along the reverse release path.'
    return {'queries': {'workspace_info': workspace_info, 'estimate_receptacle': _fn_estimate_receptacle, 'detect_slender_items': _fn_detect_slender_items, 'detect_lying_items': _fn_detect_lying_items, 'clear_grasp_offset': _fn_clear_grasp_offset, 'check_rail_conflict': _fn_check_rail_conflict}, 'actions': {'stabilize_receptacle': _fn_stabilize_receptacle, 'release_receptacle': _fn_release_receptacle, 'try_top_grasp': _fn_try_top_grasp, 'drag_closer': _fn_drag_closer, 'insert_slender_item': _fn_insert_slender_item, 'relocate_right_side': _fn_relocate_right_side, 'push_item_aside': _fn_push_item_aside, 'reacquire_receptacle': _fn_reacquire_receptacle}, 'values': _value_getters}


def _build_cavity_tray(robo, emit, inputs):
    print = emit
    _bind_egg_holder_arm = inputs['support_arm']
    holder_arm = _bind_egg_holder_arm
    TABLE = 0.7656


    PLATE = 0.8076


    CUP_DX, CUP_DY = 0.0271, 0.0275


    EGG_Z = 0.795


    GRASP_Z = 0.804


    PITCH_IN = 20.0


    Z_IN = 0.830


    def P(*a):
        print(*a, flush=True)


    def f3(v):
        return '(%.3f,%.3f,%.3f)' % tuple(v)


    def cam(camera):
        m = robo.camera_meta(camera)
        return np.array(m['intrinsic_matrix'], float), np.array(m['extrinsic_matrix'], float)


    def ray_z(K, T, r, c, z0):
        d = T[:3, :3] @ np.array([(c - K[0, 2]) / K[0, 0], -(r - K[1, 2]) / K[1, 1], -1.0])
        o = T[:3, 3]
        s = (z0 - o[2]) / d[2]
        return o + s * d


    def wrap(a):
        return (a + 180.0) % 360.0 - 180.0


    def near_equiv(a, ref):
        """the heading equivalent to a (mod 180) that the wrist reaches from ref without crossing +-180"""
        ref = wrap(ref)
        a = wrap(a)
        cands = [c for c in (a - 180.0, a, a + 180.0) if -180.0 < c <= 180.0]
        good = [c for c in cands if abs(c) <= 170.0] or cands
        return min(good, key=lambda c: abs(c - ref))


    ENV = [0]


    DIST = []          # (x, y) of every close / blocked descent: eggs near them may have been turned


    def a180(a):
        return (a + 90.0) % 180.0 - 90.0


    def prior_fold(g):
        """an untouched egg's closing line lies within 51.5..141.5 deg (mod 180): clamp a reading into it"""
        c = 96.5
        if g is None:
            return c
        d = max(-45.0, min(45.0, a180(g - c)))
        return c + d


    def untouched(x, y):
        return all(math.hypot(x - a, y - b) > 0.06 for a, b in DIST)


    def note_steps(r):
        st = getattr(r, 'step', None)
        if st:
            ENV[0] = st
        else:
            ENV[0] += getattr(r, 'steps_used', 0) or 0


    def mv(xyz, arm, tag='', **kw):
        m = robo.move_to([float(v) for v in xyz], arm=arm, **kw)
        note_steps(m)
        if (not m.reached) or m.blocked or m.ik_error:
            P('  mv%s %s fin %s r%d b%d s%d %s' % (tag, f3(xyz), f3(m.final_xyz), m.reached, bool(m.blocked),
                                                  m.steps_used, (m.ik_error or '')[:40]))
        return m


    LASTCMD = {}


    def grip(arm, cmd, opening=None):
        if cmd == robo.OPEN and opening is not None and LASTCMD.get(arm) == robo.OPEN:
            try:
                if robo.state().arm(arm).gripper >= opening - 0.04:
                    return None
            except Exception:
                pass
        LASTCMD[arm] = cmd
        g = robo.set_gripper(arm, cmd, opening=opening) if opening is not None else robo.set_gripper(arm, cmd)
        note_steps(g)
        return g


    def holder_from_head():
        K, T = cam('cam_head')
        im = robo.image('cam_head').astype(int)
        mn = im.min(2)
        mx = im.max(2)
        white = (mn > 150) & (mx - mn < 45)
        white[:120] = False
        white[400:] = False
        lab, n = ndi.label(white)
        best = None
        for i in range(1, n + 1):
            rr, cc = np.nonzero(lab == i)
            if len(rr) < 800:
                continue
            cm = cc.mean()
            if not (180 < cm < 460):
                continue
            if best is None or len(rr) > best[0]:
                best = (len(rr), rr, cc)
        if best is None:
            return None
        _, rr, cc = best
        bot = rr.max()
        cols = cc[rr >= bot - 3]
        pf = ray_z(K, T, bot + 0.5, cols.mean(), TABLE)
        return float(pf[0]) + 0.0017, float(pf[1]) + 0.0614 - 0.0035


    def seg_point(prompt, camera):
        try:
            s = robo.segment(prompt, camera)
        except Exception:
            return None
        if not s.found or s.centroid is None or (s.score or 0) < 0.3:
            return None
        K, T = cam(camera)
        p = ray_z(K, T, s.centroid[0] + 0.5, s.centroid[1] + 0.5, EGG_Z)
        return float(p[0]), float(p[1])


    def loc(prompt, camera):
        try:
            e = robo.locate(prompt, camera)
        except Exception:
            return None
        if e is None or not e.found or e.center_xyz is None:
            return None
        return e


    def find_egg(camera, bx, by):
        """an egg in the basket: (x, y, grasp_yaw or None)"""
        for prompt in ('egg', 'brown egg', 'oval beige egg'):
            p = seg_point(prompt, camera)
            if p is not None and math.hypot(p[0] - bx, p[1] - by) < 0.13:
                e = loc(prompt, camera)
                gy = None
                if e is not None and math.hypot(e.center_xyz[0] - p[0], e.center_xyz[1] - p[1]) < 0.03:
                    gy = e.grasp_yaw
                return p[0], p[1], gy
        return None


    def refine(camera, ex, ey):
        p = seg_point('egg', camera)
        e = loc('egg', camera)
        x, y, gy = ex, ey, None
        if p is not None and math.hypot(p[0] - ex, p[1] - ey) < 0.03:
            x, y = p
        if e is not None and math.hypot(e.center_xyz[0] - x, e.center_xyz[1] - y) < 0.025:
            gy = e.grasp_yaw
        return x, y, gy


    HEAD = {}


    def head_cam():
        if not HEAD:
            K, T = cam('cam_head')
            HEAD['K'], HEAD['T'] = K, T
        return HEAD['K'], HEAD['T']


    def proj(p):
        K, T = head_cam()
        q = T[:3, :3].T @ (np.array(p, float) - T[:3, 3])
        return K[1, 2] - K[1, 1] * q[1] / (-q[2]), K[0, 2] + K[0, 0] * q[0] / (-q[2])


    def sil_zc(cx, cy, row):
        """height of the centre of a 2.1 cm sphere at (cx, cy) whose silhouette top is at image row `row`"""
        K, T = head_cam()
        best = None
        for i in range(100):
            zc = 0.78 + 0.001 * i
            C = np.array([cx, cy, zc])
            v = C - T[:3, 3]
            v = v / np.linalg.norm(v)
            u = np.array([0.0, 0.0, 1.0]) - v * v[2]
            u = u / np.linalg.norm(u)
            r = proj(C + 0.021 * u)[0]
            if best is None or abs(r - row) < best[0]:
                best = (abs(r - row), zc)
        return best[1]


    def egg_blobs(hx, hy):
        """egg-coloured blobs on the holder in the head image: list of (kind, x, y, area, w, h)"""
        K, T = head_cam()
        im = robo.image('cam_head').astype(int)
        R, G, B = im[..., 0], im[..., 1], im[..., 2]
        m = (R > 185) & (G > 145) & (R - B >= 22) & (G - B >= 10)
        pts = [proj([hx + sx * 0.08, hy + sy, z]) for sx in (-1, 1) for sy in (-0.085, 0.055) for z in (0.80, 0.88)]
        r0 = max(0, int(min(p[0] for p in pts)))
        r1 = min(480, int(max(p[0] for p in pts)))
        c0 = max(0, int(min(p[1] for p in pts)))
        c1 = min(640, int(max(p[1] for p in pts)))
        reg = np.zeros(m.shape, bool)
        reg[r0:r1, c0:c1] = True
        m &= reg
        m = ndi.binary_opening(m, iterations=1)
        lab, n = ndi.label(m)
        out = []
        for i in range(1, n + 1):
            rr, cc = np.nonzero(lab == i)
            if len(rr) < 60:
                continue
            p = ray_z(K, T, rr.mean(), cc.mean(), PLATE + 0.012)
            h = rr.max() - rr.min() + 1
            w = cc.max() - cc.min() + 1
            x, y = p[0] - hx, p[1] - hy
            if not (abs(x) < 0.07 and -0.075 < y < 0.05):
                continue
            best = None
            for k, (sx, sy) in enumerate(CUPS):
                d = math.hypot(x - sx * CUP_DX, y - sy * CUP_DY)
                if best is None or d < best[0]:
                    best = (d, k)
            kx, ky = CUPS[best[1]]
            zc = sil_zc(hx + kx * CUP_DX, hy + ky * CUP_DY, rr.min())
            seated = 230 <= len(rr) <= 440 and w <= 26 and best[0] < 0.014 and zc < 0.816
            if not seated and len(rr) < 300:
                continue
            kind = 'S' if seated else ('L' if (len(rr) > 520 or w > 28 or best[0] > 0.014) else 'H')
            out.append(dict(seated=seated, kind=kind, cup=best[1], x=float(p[0]), y=float(p[1]),
                            area=int(len(rr)), w=int(w), h=int(h), d=float(best[0]), zc=float(zc)))
        return out


    def back_yaw(a):
        """the equivalent pointing-down heading whose wrist housing faces the robot (|yaw| > 90): over the holder
        a housing on the far side runs into the open lid and shuts it"""
        a = wrap(a)
        return a if abs(a) > 90 else wrap(a + 180.0)


    def press(arm, px, py):
        """closed fingertips pointing down onto (px, py), down to ~1 cm over the plate"""
        cur = back_yaw(robo.state().arm(arm).yaw)
        grip(arm, robo.CLOSE)
        m = mv([px, py, 0.90], arm, 'P0', pitch=90, yaw=cur, gripper=robo.CLOSE)
        if m.ik_error and m.steps_used == 0:
            return
        m = robo.move_to([px, py, 0.833], arm=arm, pitch=90, gripper=robo.CLOSE, path='line')
        note_steps(m)
        P('  press (%.3f,%.3f) stop %.3f b%d s%d' % (px, py, m.final_xyz[2], bool(m.blocked), m.steps_used))
        m = mv([px, py, 0.90], arm, 'P1', path='line', gripper=robo.CLOSE)
        grip(arm, robo.OPEN, 0.55)


    def hover_basket(arm, bx, by):
        cy0 = robo.state().arm(arm).yaw
        if robo.state().arm(arm).pitch < 80:
            cy0 = 0.0
        c0 = (-math.sin(math.radians(cy0)), math.cos(math.radians(cy0)))
        return mv([bx + 0.036 * c0[0], min(by + 0.036 * c0[1], -0.06), 0.90], arm, 'S', pitch=90, yaw=cy0)


    def table_eggs(hx, hy, bx, by):
        """eggs lying on the table (dropped ones), from the head image: list of (x, y)"""
        K, T = head_cam()
        im = robo.image('cam_head').astype(int)
        R, G, B = im[..., 0], im[..., 1], im[..., 2]
        m = (R > 185) & (G > 145) & (R - B >= 22) & (G - B >= 10)
        m[:100] = False
        m = ndi.binary_opening(m, iterations=1)
        lab, n = ndi.label(m)
        out = []
        for i in range(1, n + 1):
            rr, cc = np.nonzero(lab == i)
            if len(rr) < 120 or len(rr) > 1500:
                continue
            p = ray_z(K, T, rr.mean(), cc.mean(), TABLE + 0.021)
            x, y = float(p[0]), float(p[1])
            if math.hypot(x - bx, y - by) < 0.15:
                continue
            if abs(x - hx) < 0.09 and -0.09 < y - hy < 0.11:
                continue
            if not (-0.45 < x < 0.45 and -0.32 < y < 0.10):
                continue
            out.append((x, y))
        return out


    def egg_width_angle(w):
        """angle (deg) between the closing line and the egg's long axis, from the measured width"""
        a, b = 0.0288, 0.0210
        we = min(max(w + 0.002, 2 * b + 1e-4), 2 * a - 1e-4)
        c2 = ((we / 2) ** 2 - b * b) / (a * a - b * b)
        return math.degrees(math.acos(math.sqrt(min(max(c2, 0.0), 1.0))))


    EA, EB = 0.0288, 0.0210


    CELL = 0.0025


    FZ = 0.810


    FSC = 0.85


    TPLS = []


    def templates():
        if TPLS:
            return TPLS
        a, b = EA * FSC, EB * FSC
        h = int(math.ceil(a / CELL)) + 1
        yy, xx = np.mgrid[-h:h + 1, -h:h + 1] * CELL
        for th in range(0, 180, 6):
            t = math.radians(th)
            u = xx * math.cos(t) + yy * math.sin(t)
            v = -xx * math.sin(t) + yy * math.cos(t)
            TPLS.append((th, ((u / a) ** 2 + (v / b) ** 2 <= 1.0).astype(np.float32)))
        return TPLS


    def find_eggs(im, K, T, bx, by, half=0.12, rmax=0.085, accept=0.45):
        im = im.astype(np.float32)
        R, G, B = im[..., 0], im[..., 1], im[..., 2]
        g = (R + G + B) / 3.0
        mu = ndi.uniform_filter(g, 7)
        sd = np.sqrt(np.maximum(ndi.uniform_filter(g * g, 7) - mu * mu, 0))
        m = (sd < 7.0) & (g > 95) & (R > B + 15)
        m = ndi.binary_fill_holes(m)
        m = ndi.binary_opening(m, structure=np.ones((9, 9), bool))
        lab, n = ndi.label(m)
        if n:
            sz = ndi.sum(m, lab, range(1, n + 1))
            keep = np.zeros(n + 1, bool)
            keep[1:] = sz >= 1200
            m = keep[lab]
        finger = ndi.binary_dilation(g < 45, iterations=4)
        nn = int(round(2 * half / CELL))
        xs = bx - half + CELL * (np.arange(nn) + 0.5)
        ys = by - half + CELL * (np.arange(nn) + 0.5)
        X, Y = np.meshgrid(xs, ys)
        Pw = np.stack([X, Y, np.full_like(X, FZ)], -1) - T[:3, 3]
        q = Pw @ T[:3, :3]
        zz = -q[..., 2]
        zz = np.where(np.abs(zz) < 1e-6, 1e-6, zz)
        r = K[1, 2] - K[1, 1] * q[..., 1] / zz
        c = K[0, 2] + K[0, 0] * q[..., 0] / zz
        ri = np.round(r).astype(int)
        ci = np.round(c).astype(int)
        vis = (zz > 0) & (ri >= 0) & (ri < im.shape[0]) & (ci >= 0) & (ci < im.shape[1])
        ri = np.clip(ri, 0, im.shape[0] - 1)
        ci = np.clip(ci, 0, im.shape[1] - 1)
        grid = np.where(m[ri, ci], 1.0, -1.0).astype(np.float32)
        grid[~vis | finger[ri, ci]] = 0.0
        cand = np.hypot(X - bx, Y - by) < rmax
        a_, b_ = EA * FSC, EB * FSC
        eggs = []
        for it in range(6):
            best = None
            for th, k in templates():
                sc = cv2.filter2D(grid, -1, k, borderType=cv2.BORDER_CONSTANT)
                sc[~cand] = -1e9
                i, j = np.unravel_index(int(np.argmax(sc)), sc.shape)
                if best is None or sc[i, j] > best[0]:
                    best = (float(sc[i, j]), i, j, th, float(k.sum()))
            s0, i, j, th, ns = best
            if s0 < accept * ns:
                break
            ex, ey = float(xs[j]), float(ys[i])
            t = math.radians(th)
            u = (X - ex) * math.cos(t) + (Y - ey) * math.sin(t)
            v = -(X - ex) * math.sin(t) + (Y - ey) * math.cos(t)
            inside = (u / a_) ** 2 + (v / b_) ** 2 <= 1.0
            unk = float((grid[inside] == 0).mean())
            e = dict(x=ex, y=ey, ax=float(th), score=s0 / ns, unk=unk)
            big = (u / (a_ + 0.004)) ** 2 + (v / (b_ + 0.004)) ** 2 <= 1.0
            if unk < 0.15:
                own = big & (grid > 0)
                px, py = X[own], Y[own]
                if len(px) > 30:
                    mx, my = float(px.mean()), float(py.mean())
                    w, V = np.linalg.eigh(np.cov(np.stack([px - mx, py - my])))
                    el = math.sqrt(w[1] / max(w[0], 1e-12))
                    e.update(x=mx, y=my)
                    if el > 1.15:
                        e['ax'] = math.degrees(math.atan2(V[1, 1], V[0, 1])) % 180
            eggs.append(e)
            grid[big] = 0.0
        return eggs


    def rim_fit(im, K, T, gx, gy, R0=0.1067, zr=0.865):
        """basket centre from the far arc of its rim (braided rim -> smooth table), radius known: (cx, cy) or None"""
        g = im.astype(np.float32).mean(2)
        mu = ndi.uniform_filter(g, 7)
        sd = np.sqrt(np.maximum(ndi.uniform_filter(g * g, 7) - mu * mu, 0))
        rs = np.arange(0.085, 0.17, 0.0025)
        pts = []
        for phi in np.radians(np.arange(0, 360, 4)):
            X = gx + rs * math.cos(phi)
            Y = gy + rs * math.sin(phi)
            q = (np.stack([X, Y, np.full_like(X, zr)], -1) - T[:3, 3]) @ T[:3, :3]
            zz = -q[:, 2]
            zz = np.where(np.abs(zz) < 1e-6, 1e-6, zz)
            ri = np.round(K[1, 2] - K[1, 1] * q[:, 1] / zz).astype(int)
            ci = np.round(K[0, 2] + K[0, 0] * q[:, 0] / zz).astype(int)
            ok = (zz > 0) & (ri >= 4) & (ri < im.shape[0] - 4) & (ci >= 4) & (ci < im.shape[1] - 4)
            cnt = 0
            edge = None
            for k in range(len(rs)):
                if not ok[k] or g[ri[k], ci[k]] < 45:
                    break
                if sd[ri[k], ci[k]] < 9.0:
                    cnt += 1
                    if cnt >= 4:
                        edge = rs[k - 3] - 0.00125
                        break
                else:
                    cnt = 0
            if edge is not None and edge > 0.088:
                pts.append((gx + edge * math.cos(phi), gy + edge * math.sin(phi)))
        if len(pts) < 6:
            return None
        Pp = np.array(pts)
        cx, cy = gx, gy
        keep = np.ones(len(Pp), bool)
        for it in range(12):
            d = Pp[keep] - [cx, cy]
            dist = np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-6)
            stp = np.linalg.lstsq(-d / dist[:, None], -(dist - R0), rcond=None)[0]
            cx += float(stp[0])
            cy += float(stp[1])
            keep = np.abs(np.hypot(Pp[:, 0] - cx, Pp[:, 1] - cy) - R0) < 0.008
            if keep.sum() < 6:
                return None
        return cx, cy


    BC = []


    ATT = []     # per grasp attempt: [r mm, nb mm, wall mm, heading mode, outcome]


    def basket_centre(arm, wc, bx, by):
        """measure the basket centre once (fixed geometry): rim fit if it agrees with the mean of four eggs, else that mean"""
        open_full(arm)
        try:
            K, T = cam(wc)
            im = robo.image(wc)
            eg = find_eggs(im, K, T, bx, by, rmax=0.10)
            gx, gy = bx, by
            if len(eg) >= 4:
                # the four eggs lie around the basket centre: of several candidates take the four with the smallest spread
                best = None
                idx = list(range(len(eg)))
                for drop in ([()] if len(eg) == 4 else [(a,) for a in idx] if len(eg) == 5 else [(a, b) for a in idx for b in idx if a < b]):
                    sub = [eg[k] for k in idx if k not in drop]
                    if len(sub) != 4:
                        continue
                    mx = float(np.mean([e['x'] for e in sub]))
                    my = float(np.mean([e['y'] for e in sub]))
                    spread = max(math.hypot(e['x'] - mx, e['y'] - my) for e in sub)
                    if best is None or spread < best[0]:
                        best = (spread, mx, my)
                gx, gy = best[1], best[2]
            rf = rim_fit(im, K, T, gx, gy)
            cx, cy, how = bx, by, 'locate'
            if rf is not None and math.hypot(rf[0] - gx, rf[1] - gy) < (0.015 if len(eg) >= 4 else 0.025):
                cx, cy, how = rf[0], rf[1], 'rim'
            elif len(eg) >= 4:
                cx, cy, how = gx, gy, 'eggs'
            P('basket centre %s (%.3f,%.3f) locate (%.3f,%.3f) eggs %d rim %s' % (how, cx, cy, bx, by, len(eg),
              'none' if rf is None else '(%.3f,%.3f)' % rf))
            BC[:] = [cx, cy]
        except Exception as ex:
            P('  centre EXC', repr(ex)[:80])
            BC[:] = [bx, by]
        return BC[0], BC[1]


    def open_full(arm):
        try:
            if robo.state().arm(arm).gripper >= 0.95:
                return None
        except Exception:
            pass
        LASTCMD[arm] = robo.OPEN
        g = robo.set_gripper(arm, robo.OPEN)
        note_steps(g)
        return g


    def look_eggs(arm, wc, bx, by):
        """every egg the wrist camera sees in the basket, the fingers fully open"""
        open_full(arm)
        try:
            K, T = cam(wc)
            return find_eggs(robo.image(wc), K, T, bx, by)
        except Exception as ex:
            P('  finder EXC', repr(ex)[:80])
            return []


    FING_D = 0.034     # open finger (0.55) centre from the grasp point along the closing line


    FING_H = 0.010     # half width of a finger tip along the egg


    FING_T = 0.004     # half thickness of a finger


    WALL_R = 0.077     # basket floor radius the finger centre may reach (the wall rises from 7.5 cm)


    def a_spawn(ax):
        d = max(-45.0, min(45.0, a180(ax - 6.5)))
        return 6.5 + d


    def clearance(e, eggs, bx, by):
        t = math.radians(e['ax'])
        u = (math.cos(t), math.sin(t))
        c = (-u[1], u[0])
        nb, wall = 1.0, 1.0
        for sg in (-1.0, 1.0):
            for k in (-1.0, -0.5, 0.0, 0.5, 1.0):
                px = e['x'] + sg * FING_D * c[0] + k * FING_H * u[0]
                py = e['y'] + sg * FING_D * c[1] + k * FING_H * u[1]
                wall = min(wall, WALL_R - FING_T - math.hypot(px - bx, py - by))
                for o in eggs:
                    if o is e:
                        continue
                    to = math.radians(o['ax'])
                    du, dv = px - o['x'], py - o['y']
                    a1 = du * math.cos(to) + dv * math.sin(to)
                    b1 = -du * math.sin(to) + dv * math.cos(to)
                    nb = min(nb, (math.sqrt((a1 / EA) ** 2 + (b1 / EB) ** 2) - 1.0) * EB - FING_T)
        return nb, wall


    def choose_egg(eggs, bx, by):
        best = None
        for e in eggs:
            if untouched(e['x'], e['y']):
                e['ax'] = a_spawn(e['ax'])
            nb, wall = clearance(e, eggs, bx, by)
            rr = math.hypot(e['x'] - bx, e['y'] - by)
            tried = 0 if untouched(e['x'], e['y']) else 1
            pen = 0.2 * min(max((-0.005 - wall) / 0.005, 0.0), 2.0)
            pen += 0.12 if rr < 0.035 else 0.05 * max(rr - 0.045, 0.0) / 0.01
            pen += 0.05 * tried
            e.update(nb=nb, wall=wall, r=rr, sc=-pen)
            if best is None or e['sc'] > best['sc']:
                best = e
        return best


    def egg_yaw(e, bx, by, cur):
        a = wrap(e['ax'] - 90.0)
        if abs(a) > 90.0:
            a = wrap(a + 180.0)
        return a, 'fy'


    ROLLED = []


    def roll_in(arm, e, bx, by, gy):
        """roll a lone egg lying near the basket wall towards the centre: closed fingertips on its outer shoulder, pressed
        3 mm into it and moved inward (it rolls about its long axis, about half the fingertip travel)"""
        ux, uy = bx - e['x'], by - e['y']
        n = math.hypot(ux, uy)
        if n < 1e-6:
            return
        ux, uy = ux / n, uy / n
        d = min(max(e['r'] - 0.028, 0.0), 0.028)
        sx, sy = e['x'] - 0.004 * ux, e['y'] - 0.004 * uy
        tx, ty = sx + 1.6 * d * ux, sy + 1.6 * d * uy
        grip(arm, robo.CLOSE)
        m = mv([sx, sy, 0.87], arm, 'R0', pitch=90, yaw=gy, gripper=robo.CLOSE)
        m = mv([sx, sy, 0.831], arm, 'R1', pitch=90, yaw=gy, gripper=robo.CLOSE, path='line')
        z1 = m.final_xyz[2]
        m = mv([tx, ty, 0.831], arm, 'R2', pitch=90, yaw=gy, gripper=robo.CLOSE, path='line')
        m2 = mv([m.final_xyz[0], m.final_xyz[1], 0.90], arm, 'R3', gripper=robo.CLOSE, path='line')
        P('  roll (%.3f,%.3f) r %.3f wall %.3f: press z %.3f, drag %.3f to %s env %d' % (e['x'], e['y'], e['r'], e['wall'], z1,
          1.6 * d, f3(m.final_xyz), ENV[0]))


    def grip_to(arm, opening):
        """set a partial opening from wherever the fingers are (grip() skips opens when already wider)"""
        try:
            if abs(robo.state().arm(arm).gripper - opening) < 0.04:
                return None
        except Exception:
            pass
        LASTCMD[arm] = robo.OPEN
        g = robo.set_gripper(arm, robo.OPEN, opening=opening)
        note_steps(g)
        return g


    def grasp_egg(arm, wc, bx, by, first, hx, hy):
        """Return True on lift, False after failed attempts, or None if no pickup is found or all cups look occupied."""
        cups_seen = {b['cup'] for b in egg_blobs(hx, hy) if b['kind'] in ('S', 'H')}
        if len(cups_seen) == len(CUPS):
            return None
        for attempt in range(4):
            if ENV[0] > 520:
                return False
            dz = 0.0
            close_view = True
            st = robo.state().arm(arm)
            tp = st.tcp_pos
            over = st.pitch > 80 and tp[2] > 0.875 and math.hypot(tp[0] - bx, tp[1] - by) < 0.09
            if not BC:
                if not over:
                    hover_basket(arm, bx, by)
                bx, by = basket_centre(arm, wc, bx, by)
                over = True
            eggs = look_eggs(arm, wc, bx, by) if over else []
            if not eggs:
                hover_basket(arm, bx, by)
                eggs = look_eggs(arm, wc, bx, by)
            if eggs:
                e = choose_egg(eggs, bx, by)
                cur = robo.state().arm(arm).yaw
                gy, how = egg_yaw(e, bx, by, cur)
                ex, ey = e['x'], e['y']
                if len(eggs) == 1 and e['wall'] < -0.008 and e['r'] > 0.045 and not ROLLED and ENV[0] < 470:
                    ROLLED.append(1)
                    roll_in(arm, e, bx, by, gy)
                    eggs = look_eggs(arm, wc, bx, by)
                    if not eggs:
                        hover_basket(arm, bx, by)
                        eggs = look_eggs(arm, wc, bx, by)
                    if not eggs:
                        continue
                    e = choose_egg(eggs, bx, by)
                    cur = robo.state().arm(arm).yaw
                    gy, how = egg_yaw(e, bx, by, cur)
                    ex, ey = e['x'], e['y']
                    how = 'roll'
                ATT.append([e['r'], e['nb'], e['wall'], how[0], '?'])
                P('look %d: %s -> (%.3f,%.3f) ax %.0f r %.3f nb %.3f wall %.3f yaw %.0f %s' % (
                    len(eggs), ' '.join('(%.3f,%.3f,%.0f)' % (o['x'], o['y'], o['ax']) for o in eggs),
                    ex, ey, e['ax'], e['r'], e['nb'], e['wall'], gy, how))
            else:
                ATT.append([0.0, 0.0, 0.0, 's', '?'])
                grip_to(arm, 0.55)
                egg = find_egg(wc, bx, by)
                src = 'wrist'
                if egg is None:
                    egg = find_egg('cam_head', bx, by)
                    src = 'head'
                if egg is None:
                    te = table_eggs(hx, hy, bx, by)
                    if te:
                        te.sort(key=lambda q: math.hypot(q[0] - bx, q[1] - by))
                        egg = (te[0][0], te[0][1], None)
                        src = 'table'
                        dz = -0.009
                        P('  table egg (%.3f,%.3f)' % te[0])
                if egg is None:
                    P('egg: none found')
                    return None
                ex, ey, gy = egg
                cur = robo.state().arm(arm).yaw
                fresh = src != 'table' and untouched(ex, ey)
                if fresh:
                    gy = prior_fold(gy)
                gy = near_equiv(gy if gy is not None else 0.0, cur)
                st = robo.state().arm(arm)
                tp = st.tcp_pos
                close_view = (src == 'wrist' and st.pitch > 80 and tp[2] > 0.875 and
                              math.hypot(tp[0] - ex, tp[1] - ey) < 0.06 and egg[2] is not None)
                if not close_view:
                    m = mv([ex, ey, 0.88], arm, 'A', pitch=90, yaw=gy)
                    ex, ey, gy2 = refine(wc, ex, ey)
                    if gy2 is not None:
                        if fresh and untouched(ex, ey):
                            gy2 = prior_fold(gy2)
                        gy = near_equiv(gy2, gy)
                gy = wrap(gy + (0, 30, -30, 60)[attempt])
            e0 = ENV[0]
            m = mv([ex, ey, 0.87], arm, 'T', pitch=90, yaw=gy)
            tsteps = ENV[0] - e0
            # descend at the heading the arm actually took (it may have come half a turn round: same closing line)
            try:
                gy = near_equiv(gy, robo.state().arm(arm).yaw)
            except Exception:
                pass
            if eggs:
                # a closer look from straight above the chosen egg (fingers still fully open): the detection nearest it
                near = [o for o in look_eggs(arm, wc, bx, by) if math.hypot(o['x'] - ex, o['y'] - ey) < 0.02]
                if near:
                    o = min(near, key=lambda o: math.hypot(o['x'] - ex, o['y'] - ey))
                    dax = a180(o['ax'] - e['ax'])
                    P('  refine (%+.3f,%+.3f) ax %+.0f' % (o['x'] - ex, o['y'] - ey, dax))
                    ex, ey = o['x'], o['y']
                    if abs(dax) < 30.0 and o.get('unk', 1.0) < 0.15:
                        gy = near_equiv(gy + dax, gy)
            grip_to(arm, 0.55)
            m = mv([ex, ey, GRASP_Z + dz], arm, 'D', pitch=90, yaw=gy, path='line')
            gz = m.final_xyz[2]
            gyaw = m.yaw
            DIST.append((ex, ey))
            if gz >= 0.822 + dz:
                # stopped on something well above the egg's equator: such a close was always rejected
                P('egg %d%s (%.3f,%.3f) yaw %.0f gz %.3f hold 0 w 0.000 env %d high t%d' % (attempt, 'v' if close_view else '', ex, ey, gyaw, gz, ENV[0], tsteps))
                ATT[-1][4] = 'B'
                open_full(arm)
                m = mv([ex, ey, 0.90], arm, 'U', path='line')
                continue
            g = grip(arm, robo.CLOSE)
            w = g.width_m or 0.0
            P('egg %d%s (%.3f,%.3f) yaw %.0f gz %.3f hold %d w %.3f env %d t%d' % (attempt, 'v' if close_view else '', ex, ey, gyaw, gz, g.holding, w, ENV[0], tsteps))
            ATT[-1][4] = 'E' if (not g.holding or w < 0.005) else 'n' if w < 0.03 else 'o' if w < 0.047 else 'W'
            tries = 0
            turn = 90.0 - egg_width_angle(w) if w >= 0.047 else 0.0
            while g.holding and w >= 0.047 and gz < 0.82 + dz and tries < 2:
                # across or diagonal to the egg's length: open, rise 1.5 cm, turn to its narrow side, close again
                d = turn if tries == 0 else -2.0 * turn
                tries += 1
                g = grip(arm, robo.OPEN, 0.55)
                m = mv([ex, ey, gz + 0.015], arm, 'W', path='line')
                cur = robo.state().arm(arm).yaw
                m = mv([ex, ey, gz + 0.015], arm, 'W2', pitch=90, yaw=near_equiv(cur + d, cur))
                m = mv([ex, ey, GRASP_Z + dz], arm, 'W3', path='line')
                gz = m.final_xyz[2]
                g = grip(arm, robo.CLOSE)
                w = g.width_m or 0.0
                P('  regrip %+.0f w %.3f gz %.3f' % (d, w, gz))
            if g.holding and 0.030 < w < 0.0475 and gz < 0.822 + dz:
                m = mv([ex, ey, 0.92], arm, 'L', gripper=robo.CLOSE, path='line')
                if robo.state().arm(arm).gripper > 0.2:
                    GZ[0] = gz - dz
                    ATT[-1][4] += 'L'
                    return True
                P('  slipped in lift')
            open_full(arm)
            m = mv([ex, ey, 0.90], arm, 'U', path='line')
        return False


    def seg_box(p, q, x0, x1, y0, y1):
        """does the segment p-q (2D) pass through the box [x0,x1] x [y0,y1]?"""
        for k in range(21):
            t = k / 20.0
            x = p[0] + t * (q[0] - p[0])
            y = p[1] + t * (q[1] - p[1])
            if x0 <= x <= x1 and y0 <= y <= y1:
                return True
        return False


    def carry_to(arm, tx, ty, hx, hy, gr=None):
        if gr is None:
            gr = robo.CLOSE
        p0 = robo.state().arm(arm).tcp_pos
        far = ty > hy
        wy = max(ty - 0.06, -0.25) if far else ty
        legs = []
        if seg_box(p0, (tx, wy), hx - 0.125, hx + 0.125, hy - 0.005, hy + 0.17):
            s = 1.0 if p0[0] > hx else -1.0
            legs.append((hx + s * 0.13, max(min(p0[1], hy - 0.01), -0.25)))
        if far:
            legs.append((tx, wy))
        m = None
        for k, (lx, ly) in enumerate(legs):
            m = mv([lx, ly, 0.92], arm, 'C%d' % k, pitch=PITCH_IN, yaw=0, roll=0, gripper=gr)
            if m.ik_error and m.steps_used == 0:
                break
        # at a far cup stop 2.5 cm short: at 0.92 the finger tips would be ~1 cm from the open lid, which leans a little
        # forward (carries blocked at 0.933-0.937 there, then the lid was shut); the insertion then goes down diagonally
        ay = ty - (0.025 if far else 0.0)
        m = mv([tx, ay, 0.92], arm, 'C', pitch=PITCH_IN, yaw=0, roll=0, gripper=gr, path='line')
        if (m.ik_error and m.steps_used == 0) or m.dist_to_target_m > 0.02:
            m = mv([tx, ay, 0.92], arm, 'Cx', pitch=PITCH_IN, yaw=0, roll=0, gripper=gr)
        return m


    def align_insertion(arm, hx, cx, tx, ty, best, limit):
        sxc = 1 if cx > hx else -1
        for ddx, ddy in ((0.0, 0.004), (-0.005 * sxc, 0.0)):
            if best.final_xyz[2] <= Z_IN + 0.006 or ENV[0] > limit:
                break
            m1 = mv([best.final_xyz[0], best.final_xyz[1], Z_IN + 0.025], arm, 'S0', gripper=robo.CLOSE, path='line')
            m1 = mv([tx + ddx, ty + ddy, Z_IN + 0.025], arm, 'S1', gripper=robo.CLOSE, path='line')
            m2 = robo.move_to([tx + ddx, ty + ddy, Z_IN], arm=arm, pitch=PITCH_IN, yaw=0, roll=0, gripper=robo.CLOSE, path='line')
            note_steps(m2)
            P('  search %+.3f %+.3f fin %s' % (ddx, ddy, f3(m2.final_xyz)))
            if m2.final_xyz[2] < best.final_xyz[2] - 0.002:
                best = m2
            elif m2.final_xyz[2] > best.final_xyz[2] + 0.002:
                m1 = mv([m2.final_xyz[0], m2.final_xyz[1], Z_IN + 0.025], arm, 'S2', gripper=robo.CLOSE, path='line')
                m1 = mv([best.final_xyz[0], best.final_xyz[1], Z_IN + 0.025], arm, 'S3', gripper=robo.CLOSE, path='line')
                best = robo.move_to(list(best.final_xyz), arm=arm, pitch=PITCH_IN, yaw=0, roll=0, gripper=robo.CLOSE, path='line')
                note_steps(best)
            else:
                best = m2
        return best


    def place(arm, hx, hy, cx, cy, syc, bx):
        dah = min(max(GZ[0] - EGG_Z, 0.004), 0.025)
        cp, sp = math.cos(math.radians(PITCH_IN)), math.sin(math.radians(PITCH_IN))
        tx, ty = cx, cy + 0.004 - dah * cp
        m = carry_to(arm, tx, ty, hx, hy)
        level = not (m.ik_error and m.steps_used == 0) and m.dist_to_target_m < 0.02
        if level:
            m = robo.move_to([tx, ty, Z_IN], arm=arm, pitch=PITCH_IN, yaw=0, roll=0, gripper=robo.CLOSE, path='line')
            note_steps(m)
            P('  insert d %.3f to %s fin %s b%d s%d' % (dah, f3([tx, ty, Z_IN]), f3(m.final_xyz), bool(m.blocked), m.steps_used))
            m = align_insertion(arm, hx, cx, tx, ty, m, 600)
        else:
            tx, ty = cx, cy - 0.005
            m = mv([tx, ty, 0.92], arm, 'C0', pitch=0, yaw=0, roll=0, gripper=robo.CLOSE)
            level = not (m.ik_error and m.steps_used == 0) and m.dist_to_target_m < 0.02
            if level:
                m = mv([tx, ty, 0.865], arm, 'R', pitch=0, yaw=0, roll=0, gripper=robo.CLOSE, path='line')
            else:
                tx, ty = cx, cy
                ry = 0.0 if syc < 0 else 178.0
                m = mv([tx, ty, 0.88], arm, 'Cd', pitch=90, yaw=ry, gripper=robo.CLOSE)
                m = mv([tx, ty, 0.865], arm, 'Rd', pitch=90, yaw=ry, gripper=robo.CLOSE, path='line')
        grip(arm, robo.OPEN, 0.6)
        if level:
            for rt, ddy in enumerate((0.0, 0.004)):
                if ENV[0] > 600:
                    break
                # did the egg drop?  close again where it was: an egg that went down is not between the fingers any more
                g = grip(arm, robo.CLOSE)
                P('  release check: hold %d w %.3f' % (g.holding, g.width_m or 0.0))
                if not g.holding:
                    grip(arm, robo.OPEN, 0.6)
                    break
                p0 = m.final_xyz
                m1 = mv([p0[0], p0[1], p0[2] + 0.02], arm, 'Q0', gripper=robo.CLOSE, path='line')
                m = robo.move_to([tx, ty + ddy, Z_IN], arm=arm, pitch=PITCH_IN, yaw=0, roll=0, gripper=robo.CLOSE, path='line')
                note_steps(m)
                P('  reinsert %+.3f fin %s' % (ddy, f3(m.final_xyz)))
                grip(arm, robo.OPEN, 0.6)
        m2 = mv([m.final_xyz[0], m.final_xyz[1] - (0.03 if ty > hy else 0.01), 0.93], arm, 'Up', path='line')
        m2 = mv([tx + (0.10 if bx > tx else -0.10), ty - 0.04, 0.93], arm, 'Bk', path='line')
        return 'lvl' if level else 'dwn', m.final_xyz


    def regrab_h(arm, hx, hy, k, cx, cy):
        """Reseat a high egg; return None for a blocked insertion without opening the gripper."""
        cp = math.cos(math.radians(PITCH_IN))
        dah = 0.012
        tx, ty = cx, cy + 0.004 - dah * cp
        grip(arm, robo.OPEN, 0.6)
        m = carry_to(arm, tx, ty, hx, hy, gr=robo.KEEP)
        if (m.ik_error and m.steps_used == 0) or m.dist_to_target_m > 0.02:
            return False
        m = robo.move_to([tx, ty, Z_IN + 0.004], arm=arm, pitch=PITCH_IN, yaw=0, roll=0, gripper=robo.KEEP, path='line')
        note_steps(m)
        went = False
        for rt in range(2):
            if ENV[0] > 610:
                break
            g = grip(arm, robo.CLOSE)
            P('  regrab cup %d fin %s hold %d w %.3f env %d' % (k, f3(m.final_xyz), g.holding, g.width_m or 0.0, ENV[0]))
            if not g.holding:
                went = rt > 0
                grip(arm, robo.OPEN, 0.6)
                break
            p0 = m.final_xyz
            m1 = mv([p0[0], p0[1], p0[2] + 0.02], arm, 'RQ', gripper=robo.CLOSE, path='line')
            m = robo.move_to([tx, ty + 0.002 * rt, Z_IN], arm=arm, pitch=PITCH_IN, yaw=0, roll=0, gripper=robo.CLOSE, path='line')
            note_steps(m)
            P('  regrab insert fin %s' % f3(m.final_xyz))
            m = align_insertion(arm, hx, cx, tx, ty + 0.002 * rt, m, 610)
            if m.ik_error or m.final_xyz[2] > Z_IN + 0.006:
                return None
            grip(arm, robo.OPEN, 0.6)
        m2 = mv([m.final_xyz[0], m.final_xyz[1] - (0.03 if ty > hy else 0.01), 0.93], arm, 'RU', path='line')
        return went


    CUPS = [(-1 if holder_arm == 'right' else 1, 1), (1 if holder_arm == 'right' else -1, 1), (-1 if holder_arm == 'right' else 1, -1), (1 if holder_arm == 'right' else -1, -1)]


    GZ = [GRASP_Z]


    def close_lid(arm, hx, hy):
        """Attempt the lid push and return home; does not verify the lid position."""
        push_attempted = False
        p0 = robo.state().arm(arm).tcp_pos
        m = mv([p0[0], p0[1], 0.985], arm, 'l0', path='line')
        for pt in (55, 60, 50, 65):
            m = robo.move_to([hx, hy + 0.10, 0.985], arm=arm, pitch=pt, yaw=0, roll=0)
            note_steps(m)
            if m.ik_error or m.dist_to_target_m > 0.03:
                P('  lid over p%d %s %s' % (pt, f3(m.final_xyz), (m.ik_error or '')[:40]))
                continue
            g = grip(arm, robo.CLOSE)
            m = mv([hx, hy + 0.145, 0.925], arm, 'l1', pitch=pt, yaw=0, roll=0, gripper=robo.CLOSE, path='line')
            m = mv([hx, hy + 0.135, 0.895], arm, 'l2', pitch=pt, yaw=0, roll=0, gripper=robo.CLOSE, path='line')
            m = mv([hx, hy + 0.035, 0.891], arm, 'l3', pitch=pt, yaw=0, roll=0, gripper=robo.CLOSE, path='line')
            m = mv([hx, hy + 0.013, 0.976], arm, 'l4', pitch=pt, yaw=0, roll=0, gripper=robo.CLOSE, path='line')
            push_attempted = True
            break
        g = grip(arm, robo.OPEN)
        for k in range(3):
            h = robo.home('both')
            if h.reached:
                break
        P('lid push attempted', push_attempted, 'home', h.reached, 'env', ENV[0])
    _value_getters = {
        'table_z': (lambda: TABLE),
        'plate_z': (lambda: PLATE),
        'cavity_grid': (lambda: CUPS),
        'cavity_dx': (lambda: CUP_DX),
        'cavity_dy': (lambda: CUP_DY),
        'tray_center_ref': (lambda: BC),
        'item_z': (lambda: EGG_Z),
        'grasp_offset_z': (lambda: GZ),
        'grasp_z': (lambda: GRASP_Z),
    }
    def workspace_info():
        """Return current nominal workspace geometry and live episode-local skill state."""
        return {k: g() for k, g in _value_getters.items()}
    _fn_detect_tray_head = holder_from_head
    _fn_detect_tray_head.__name__ = 'detect_tray_head'
    _fn_detect_tray_head.__doc__ = 'Detect the multi-cavity tray position and orientation from the head view.'
    _fn_detect_ovoids = find_eggs
    _fn_detect_ovoids.__name__ = 'detect_ovoids'
    _fn_detect_ovoids.__doc__ = 'Detect convex ovoid objects within a specified search box.'
    _fn_detect_tray_blobs = egg_blobs
    _fn_detect_tray_blobs.__name__ = 'detect_tray_blobs'
    _fn_detect_tray_blobs.__doc__ = 'Detect ovoid blobs currently sitting on or in the cavity tray.'
    _fn_detect_table_ovoids = table_eggs
    _fn_detect_table_ovoids.__name__ = 'detect_table_ovoids'
    _fn_detect_table_ovoids.__doc__ = 'Detect dropped ovoid items resting on the tabletop outside the tray.'
    _fn_plan_grasp_yaw = egg_yaw
    _fn_plan_grasp_yaw.__name__ = 'plan_grasp_yaw'
    _fn_plan_grasp_yaw.__doc__ = 'Compute a collision-free pointing-down grasp yaw for an ovoid object.'
    _fn_grasp_ovoid = grasp_egg
    _fn_grasp_ovoid.__name__ = 'grasp_ovoid'
    _fn_grasp_ovoid.__doc__ = 'Refine and grasp a convex ovoid item and lift clear.'
    _fn_carry_ovoid = carry_to
    _fn_carry_ovoid.__name__ = 'carry_ovoid'
    _fn_carry_ovoid.__doc__ = 'Carry a held ovoid item to staging coordinates approaching from the front around the open lid.'
    _fn_place_in_cavity = place
    _fn_place_in_cavity.__name__ = 'place_in_cavity'
    _fn_place_in_cavity.__doc__ = "Level the held ovoid item over cavity (cx, cy), drop 2-3 cm over plate, and back off sideways. Returns ('lvl'/'dwn', grasp_point)."
    _fn_reseat_high_item = regrab_h
    _fn_reseat_high_item.__name__ = 'reseat_high_item'
    _fn_reseat_high_item.__doc__ = 'Re-grasp and reseat an ovoid sitting too high on a cavity rim.'
    _fn_press_seat = press
    _fn_press_seat.__name__ = 'press_seat'
    _fn_press_seat.__doc__ = 'Gently press downward with closed fingertips at (px, py) to settle an item.'
    _fn_close_tray_lid = close_lid
    _fn_close_tray_lid.__name__ = 'close_tray_lid'
    _fn_close_tray_lid.__doc__ = 'Sweep the hinged tray lid closed and return the arm home.'
    return {'queries': {'workspace_info': workspace_info, 'detect_tray_head': _fn_detect_tray_head, 'detect_ovoids': _fn_detect_ovoids, 'detect_tray_blobs': _fn_detect_tray_blobs, 'detect_table_ovoids': _fn_detect_table_ovoids, 'plan_grasp_yaw': _fn_plan_grasp_yaw}, 'actions': {'grasp_ovoid': _fn_grasp_ovoid, 'carry_ovoid': _fn_carry_ovoid, 'place_in_cavity': _fn_place_in_cavity, 'reseat_high_item': _fn_reseat_high_item, 'press_seat': _fn_press_seat, 'close_tray_lid': _fn_close_tray_lid}, 'values': _value_getters}


def _build_peg_stacking(robo, emit, inputs):
    print = emit
    T0 = time.time()


    L, R = 'left', 'right'


    OPEN, CLOSE, KEEP = robo.OPEN, robo.CLOSE, robo.KEEP


    TZ = 0.765                 # table top


    PH = 0.013                 # piece thickness


    PTOP = TZ + PH             # top face of a piece lying on the table


    PLATE = TZ + 0.0103        # top of the base plate


    GRASP_Z = 0.782            # grasp point when taking a piece from the table


    Z_TRAVEL = 0.865           # hover height of the grasp point (piece bottom 4.8 cm above the table)


    Z_CARRY = 0.90


    def carry_z(zm):
        return max(min(Z_TRAVEL, zm - 0.004), min(Z_CARRY, zm - 0.02))


    REL_GAP = 0.004            # release: grasp point this much above (resting grasp height)


    POLE_SX = [-0.0972, -0.0324, 0.0324, 0.0972]     # peg axes along the base's long side, from its middle


    POLE_TOP = [0.0653, 0.0551, 0.0449, 0.0295]      # peg tops above the table


    STEP = [0]


    BUDGET = 1200


    def say(*a):
        print('[%3.0fs s%d] ' % (time.time() - T0, STEP[0]) + ' '.join(str(v) for v in a))


    def f3(v):
        return '(' + ','.join('%.4f' % float(a) for a in v) + ')'


    def angd(a, b, period):
        d = (a - b + period / 2.0) % period - period / 2.0
        return abs(d)


    def circle_poly(r, n=36):
        t = np.linspace(0, 2 * math.pi, n, endpoint=False)
        return np.stack([r * np.cos(t), r * np.sin(t)], 1)


    def star_poly(ro=0.0309, ri=0.0167):
        pts = []
        for k in range(10):
            a = math.radians(18 + 36 * k)
            r = ro if k % 2 == 0 else ri
            pts.append((r * math.cos(a), r * math.sin(a)))
        return np.array(pts)


    SHAPES = {
        'square': np.array([(-0.0288, -0.0288), (0.0288, -0.0288), (0.0288, 0.0288), (-0.0288, 0.0288)]),
        'rect': np.array([(-0.01445, -0.0289), (0.01445, -0.0289), (0.01445, 0.0289), (-0.01445, 0.0289)]),
        'circle': circle_poly(0.0278),
        'star': star_poly(),
    }


    SYM = {'square': 90.0, 'rect': 180.0, 'circle': 360.0, 'star': 72.0}     # rotational symmetry


    WIDTH = {'square': (0.050, 0.066), 'rect': (0.022, 0.036), 'circle': (0.048, 0.062), 'star': (0.044, 0.058)}


    TYPES = ['star', 'square', 'rect', 'circle']


    def colour_mask(im, t):
        """piece colour masks (RGB uint8 image); the table is brown wood, the base and the arms white / black."""
        hsv = cv2.cvtColor(im, cv2.COLOR_RGB2HSV).astype(np.int16)
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        if t == 'star':        # purple
            m = (h >= 128) & (h <= 162) & (s > 90) & (v > 90)
        elif t == 'square':    # yellow
            m = (h >= 19) & (h <= 38) & (s > 90) & (v > 140)
        elif t == 'rect':      # blue
            m = (h >= 103) & (h <= 128) & (s > 90) & (v > 80)
        else:                  # orange; the wood has the same hue but is darker (V < ~190) and less saturated;
            # a disc at the far left front is washed out by the light (S 145-160 at V ~245)
            o = (h <= 16) | (h >= 176)
            m = o & (((s > 160) & (v > 185)) | ((s > 120) & (v > 200)))
        return m


    def white_mask(im):
        im = im.astype(np.int16)
        return (im.min(2) > 175) & (im.max(2) - im.min(2) < 40)


    def cam_of(name):
        m = robo.camera_meta(name)
        return np.array(m['intrinsic_matrix'], float), np.array(m['extrinsic_matrix'], float)


    def project(K, E, P):
        loc = (np.asarray(P, float) - E[:3, 3]) @ E[:3, :3]
        d = -loc[:, 2]
        return np.stack([K[0, 0] * loc[:, 0] / d + K[0, 2], -K[1, 1] * loc[:, 1] / d + K[1, 2]], 1)


    def circle_face_area(K, E, x, y):
        xy = SHAPES['circle'] + [x, y]
        contour = project(K, E, np.c_[xy, np.full(len(xy), PTOP)])
        return cv2.contourArea(contour.astype(np.float32))


    def on_plane(K, E, rows, cols, z):
        rows = np.asarray(rows, float) + 0.5
        cols = np.asarray(cols, float) + 0.5
        d = np.stack([(cols - K[0, 2]) / K[0, 0], -(rows - K[1, 2]) / K[1, 1], -np.ones(len(rows))], 1) @ E[:3, :3].T
        s = (z - E[2, 3]) / d[:, 2]
        return E[:2, 3][None, :] + d[:, :2] * s[:, None]


    def place_poly(poly, x, y, phi):
        c, s = math.cos(math.radians(phi)), math.sin(math.radians(phi))
        return np.stack([x + c * poly[:, 0] - s * poly[:, 1], y + s * poly[:, 0] + c * poly[:, 1]], 1)


    def render(K, E, parts, pose, box, ss):
        """coverage (0..1 per pixel of box) of the union of prisms parts = [(poly, z_lo, z_hi)] at pose."""
        r0, r1, c0, c1 = box
        can = np.zeros(((r1 - r0) * ss, (c1 - c0) * ss), np.uint8)
        for poly, zlo, zhi in parts:
            xy = place_poly(poly, *pose)
            rings = []
            for z in (zlo, zhi):
                p = project(K, E, np.c_[xy, np.full(len(xy), z)])
                q = (p - [c0, r0]) * ss - 0.5
                rings.append(q)
                cv2.fillPoly(can, [np.round(q * 16).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=4)
            a, b = rings
            n = len(xy)
            quads = [np.round(np.array([a[i], a[(i + 1) % n], b[(i + 1) % n], b[i]]) * 16).astype(np.int32) for i in range(n)]
            cv2.fillPoly(can, quads, 1, lineType=cv2.LINE_8, shift=4)
        return can.reshape(r1 - r0, ss, c1 - c0, ss).mean(axis=(1, 3))


    def search(K, E, parts, obs, known, box, ss, starts, stages):
        def iou(pose):
            cov = render(K, E, parts, pose, box, ss)
            return float((cov * obs).sum()) / max(float((np.maximum(cov, obs) * known).sum()), 1e-6)
        best = None
        for st in starts:
            x0, y0, p0 = st
            cur = (iou((x0, y0, p0)), x0, y0, p0)
            for (dxy, dph, nxy, nph) in stages:
                cand = [cur]
                for ph in p0 + dph * np.arange(-nph, nph + 1):
                    for dx in dxy * np.arange(-nxy, nxy + 1):
                        for dy in dxy * np.arange(-nxy, nxy + 1):
                            cand.append((iou((x0 + dx, y0 + dy, ph)), x0 + dx, y0 + dy, ph))
                cur = max(cand)
                x0, y0, p0 = cur[1:]
            if best is None or cur[0] > best[0]:
                best = cur
        return best


    def fill_holes(m):
        m8 = m.astype(np.uint8)
        cnts, _ = cv2.findContours(m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        out = np.zeros_like(m8)
        cv2.drawContours(out, cnts, -1, 1, thickness=-1)
        return out.astype(bool)


    def components(mask, min_px):
        n, lab, st, ce = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
        return [(lab == i, int(st[i, cv2.CC_STAT_AREA])) for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= min_px]


    def fit_piece(K, E, m, other, t, down=1, fine=True):
        """Fit piece type t to one component mask m (bool, full image); other = pixels of other pieces (unknown).
        Returns (iou, x, y, phi, ratio) or None."""
        if down > 1:
            H, W = m.shape
            h, w = H // down, W // down
            m = m[:h * down, :w * down].reshape(h, down, w, down).mean(axis=(1, 3)) > 0.5
            other = other[:h * down, :w * down].reshape(h, down, w, down).mean(axis=(1, 3)) > 0.5
            K = K.copy()
            K[0, 0] /= down; K[1, 1] /= down; K[0, 2] /= down; K[1, 2] /= down
        rr, cc = np.nonzero(m)
        if len(rr) < 15:
            return None
        xy = on_plane(K, E, rr, cc, TZ + PH * 0.5)
        c = xy.mean(0)
        H, W = m.shape
        span = max(rr.max() - rr.min(), cc.max() - cc.min())
        pad = max(5, int(0.25 * span))
        box = (max(rr.min() - pad, 0), min(rr.max() + pad + 1, H), max(cc.min() - pad, 0), min(cc.max() + pad + 1, W))
        r0, r1, c0, c1 = box
        obs = m[r0:r1, c0:c1].astype(float)
        known = (~other[r0:r1, c0:c1]).astype(float)
        area = (r1 - r0) * (c1 - c0)
        ss = 4 if area < 4000 else (2 if area < 20000 else 1)
        parts = [(SHAPES[t], TZ, PTOP)]
        sym = SYM[t]
        if t == 'circle':
            starts = [(c[0], c[1], 0.0)]
            stages = [(0.003, 0.0, 2, 0), (0.0015, 0.0, 1, 0), (0.0007, 0.0, 1, 0), (0.0003, 0.0, 1, 0)]
        else:
            nst = int(round(sym / 15.0))
            starts = [(c[0], c[1], 15.0 * k) for k in range(nst)]
            stages = [(0.003, 5.0, 1, 1)]
        coarse = [search(K, E, parts, obs, known, box, ss, [s], stages if t != 'circle' else stages[:1]) for s in starts]
        coarse.sort(reverse=True)
        if t == 'circle':
            best = search(K, E, parts, obs, known, box, ss, [coarse[0][1:]], stages[1:] if fine else stages[1:2])
        else:
            st2 = [(0.0015, 2.5, 1, 2), (0.0007, 1.0, 1, 2), (0.0003, 0.4, 1, 1)] if fine else [(0.0015, 2.5, 1, 2)]
            best = search(K, E, parts, obs, known, box, ss, [cc_[1:] for cc_ in coarse[:2]], st2)
        model_px = float(render(K, E, parts, best[1:], box, ss).sum())
        ratio = float(obs.sum()) / max(model_px, 1.0)
        return (best[0], best[1], best[2], wrap180(best[3]) % sym, ratio)


    def base_parts():
        plate = np.array([(-0.1296, -0.0324), (0.1296, -0.0324), (0.1296, 0.0324), (-0.1296, 0.0324)])
        parts = [(plate, TZ, PLATE)]
        for sx, top in zip(POLE_SX, POLE_TOP):
            parts.append((circle_poly(0.0049, 12) + [sx, 0.0], PLATE, TZ + top))
        return parts


    def fit_base(img, K, E):
        wm = white_mask(img)
        best = None
        for m, area in components(wm, 300):
            rr, cc = np.nonzero(m)
            xy = on_plane(K, E, rr, cc, TZ + 0.005)
            c = xy.mean(0)
            if not (-0.08 < c[0] < 0.08 and -0.27 < c[1] < -0.13):
                continue
            if best is None or area > best[1]:
                best = (m, area, c)
        if best is None:
            return None
        m, area, c = best
        rr, cc = np.nonzero(m)
        H, W = m.shape
        pad = 12
        box = (max(rr.min() - pad, 0), min(rr.max() + pad + 1, H), max(cc.min() - pad, 0), min(cc.max() + pad + 1, W))
        r0, r1, c0, c1 = box
        obs = m[r0:r1, c0:c1].astype(float)
        known = np.ones_like(obs)
        parts = base_parts()
        res = []
        for flip in (0.0,):
            starts = [(c[0], c[1], flip + a) for a in (-10.0, 0.0, 10.0)]
            b = search(K, E, parts, obs, known, box, 2, starts,
                       [(0.004, 2.5, 1, 1), (0.002, 1.0, 2, 2), (0.001, 0.4, 1, 2), (0.0005, 0.2, 1, 1)])
            res.append(b)
        # the tallest peg stands at the robot's left (the base turns by at most 15 deg); the pegs are too thin
        # in the head image to tell the two ends apart
        b = res[0]
        return {'iou': b[0], 'x': b[1], 'y': b[2], 'phi': wrap180(b[3]), 'px': area}


    def refit_base(img, K, E, prev):
        """the base fitted again with pieces on it: white pixels near the previous fit, piece pixels unknown."""
        wm = white_mask(img)
        anyp = np.zeros(img.shape[:2], bool)
        for t in TYPES:
            anyp |= colour_mask(img, t)
        anyp = cv2.dilate(anyp.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        sel = np.zeros_like(wm)
        for m, area in components(wm, 20):
            rr, cc = np.nonzero(m)
            c = on_plane(K, E, rr, cc, TZ + 0.005).mean(0)
            if math.hypot(c[0] - prev['x'], c[1] - prev['y']) < 0.15:
                sel |= m
        if sel.sum() < 100:
            return None
        H, W = sel.shape
        P = project(K, E, np.c_[place_poly(np.array([(-0.16, -0.06), (0.16, -0.06), (0.16, 0.06), (-0.16, 0.06)]),
                                           prev['x'], prev['y'], prev['phi']), np.full(4, TZ)])
        r0, r1 = int(max(P[:, 1].min() - 12, 0)), int(min(P[:, 1].max() + 12, H))
        c0, c1 = int(max(P[:, 0].min() - 12, 0)), int(min(P[:, 0].max() + 12, W))
        box = (r0, r1, c0, c1)
        obs = sel[r0:r1, c0:c1].astype(float)
        known = (~anyp[r0:r1, c0:c1]).astype(float)
        b = search(K, E, base_parts()[:1], obs, known, box, 2, [(prev['x'], prev['y'], prev['phi'])],
                   [(0.002, 1.0, 2, 2), (0.001, 0.4, 1, 2), (0.0005, 0.2, 1, 1)])
        return {'iou': b[0], 'x': b[1], 'y': b[2], 'phi': wrap180(b[3])}


    def poles_from(base):
        c, s = math.cos(math.radians(base['phi'])), math.sin(math.radians(base['phi']))
        return [(base['x'] + c * sx, base['y'] + s * sx) for sx in POLE_SX]


    def survey(img, K, E):
        """all pieces in one head image: list of dicts (type, x, y, phi, iou)."""
        masks = {t: colour_mask(img, t) for t in TYPES}
        anyp = np.zeros(img.shape[:2], bool)
        for t in TYPES:
            anyp |= masks[t]
        out = []
        for t in TYPES:
            m0 = cv2.morphologyEx(masks[t].astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
            for m, area in components(m0, 25):
                m = fill_holes(m)
                rr, cc = np.nonzero(m)
                xy = on_plane(K, E, rr, cc, TZ + 0.006).mean(0)
                if not (-0.55 < xy[0] < 0.55 and -0.32 < xy[1] < 0.02):
                    continue
                other = anyp & ~m
                f = fit_piece(K, E, m, other, t)
                if f is None:
                    continue
                iou, x, y, phi, ratio = f
                n = 1
                if ratio > 1.6:          # two pieces touching in the image: count them, fit later from the wrist
                    n = int(round(ratio))
                out.append({'type': t, 'x': x, 'y': y, 'phi': phi, 'iou': iou, 'ratio': ratio, 'n': n, 'px': area})
        return out


    _ZX = [-0.50, -0.45, -0.40, -0.35, -0.30, -0.25, -0.20, -0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15]


    _ZY = [-0.30, -0.25, -0.20, -0.15, -0.10, -0.05, 0.0]


    _ZT = [[0.988, 0.986, 0.979, 0.972, 0.969, 0.972, 0.979, 0.986, 0.988, 0.985, 0.974, 0.954, 0.921, 0.866],
           [0.986, 0.988, 0.987, 0.985, 0.983, 0.985, 0.987, 0.988, 0.986, 0.979, 0.964, 0.94, 0.901, 0.838],
           [0.979, 0.985, 0.988, 0.988, 0.988, 0.988, 0.988, 0.985, 0.979, 0.968, 0.948, 0.919, 0.87, 0.78],
           [0.964, 0.974, 0.98, 0.982, 0.983, 0.982, 0.98, 0.974, 0.964, 0.948, 0.924, 0.885, 0.823, 0.78],
           [0.94, 0.954, 0.963, 0.968, 0.969, 0.967, 0.962, 0.954, 0.94, 0.919, 0.885, 0.836, 0.78, 0.78],
           [0.901, 0.921, 0.933, 0.94, 0.942, 0.94, 0.933, 0.921, 0.901, 0.87, 0.823, 0.78, 0.78, 0.78],
           [0.838, 0.866, 0.885, 0.895, 0.898, 0.895, 0.885, 0.866, 0.838, 0.78, 0.78, 0.78, 0.78, 0.78]]


    def zmax(arm, x, y):
        if arm == R:
            x = -x
        if x > _ZX[-1] + 0.002:          # beyond the table's last column: across the table from this arm, unreachable
            return 0.0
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


    def near_yaw(target, cur, period=180.0, lim=150.0):
        """the yaw equivalent to target (mod period) closest to cur, preferring |yaw| <= lim (wrist range)."""
        cands = [target + period * k for k in range(-4, 5)]
        ok = [c for c in cands if -lim <= c <= lim]
        if not ok:
            ok = [c for c in cands if -178.0 <= c <= 178.0] or [wrap180(target)]
        return min(ok, key=lambda c: abs(c - cur))


    def mv(xyz, arm, gripper=KEEP, pitch=None, yaw=None, path='auto', tag=''):
        r = robo.move_to([float(v) for v in xyz], arm=arm, gripper=gripper, pitch=pitch, yaw=yaw, path=path)
        STEP[0] += r.steps_used
        if not r.reached:
            say('MISS', tag, arm, f3(xyz), '->', f3(r.final_xyz), 'd=%.3f' % r.dist_to_target_m,
                'ik=%s' % (r.ik_error[:60] if r.ik_error else None), 'blk' if r.blocked else '')
        return r


    def mv_down(xyz, arm, gripper=KEEP, yaw=None, path='auto', tag='', floor=0.80):
        """pointing straight down to about xyz; lower if out of reach."""
        x, y, z = xyz
        z = min(z, zmax(arm, x, y) - 0.005)
        r = None
        for zz in [z] + [z - dz for dz in (0.015, 0.03, 0.045) if z - dz >= floor]:
            r = mv([x, y, zz], arm, gripper=gripper, pitch=90, yaw=yaw, path=path, tag=tag)
            if r.reached or r.steps_used > 0:
                return r
        return r


    def grip(arm, cmd, opening=None):
        g = robo.set_gripper(arm, cmd) if opening is None else robo.set_gripper(arm, cmd, opening=opening)
        STEP[0] += g.steps_used
        if g.step is not None:
            STEP[0] = g.step
        return g


    def home_arm(arm):
        h = None
        for _ in range(3):
            h = robo.home(arm)
            STEP[0] += h.steps_used
            if h.reached:
                return h
        return h


    def rot(v, deg):
        c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        return (c * v[0] - s * v[1], s * v[0] + c * v[1])


    def wrist_fit(arm, p, max_d=0.04):
        """refit piece p (prior x, y) from the wrist camera of arm."""
        cam = 'cam_%s_wrist' % arm
        K, E = cam_of(cam)
        im = robo.image(cam)
        t = p['type']
        m0 = colour_mask(im, t)
        if t == 'circle':
            # the disc is often half in the gripper's shadow from above: accept darker orange, but only near the prior
            hsv = cv2.cvtColor(im, cv2.COLOR_RGB2HSV).astype(np.int16)
            hh, ss_, vv = hsv[..., 0], hsv[..., 1], hsv[..., 2]
            relaxed = ((hh <= 16) | (hh >= 176)) & (ss_ > 150) & (vv > 120)
            H_, W_ = im.shape[:2]
            rr_, cc_ = np.mgrid[0:H_:4, 0:W_:4]
            xy_ = on_plane(K, E, rr_.ravel(), cc_.ravel(), PTOP)
            near = (np.hypot(xy_[:, 0] - p['x'], xy_[:, 1] - p['y']) < 0.045).reshape(rr_.shape)
            near = cv2.resize(near.astype(np.uint8), (W_, H_), interpolation=cv2.INTER_NEAREST) > 0
            m0 = m0 | (relaxed & near)
            m0 = cv2.morphologyEx(m0.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
        anyp = np.zeros(im.shape[:2], bool)
        for tt in TYPES:
            anyp |= colour_mask(im, tt)
        anyp |= im.max(2) < 60          # the fingers (black) hide what is behind them
        if G.get('end'):


            for kk in range(4):
                n_ = G['layers'][kk]
                tt = G['inv'].get(kk)
                if n_ <= 0 or tt is None:
                    continue
                px_, py_ = G['poles'][kk]
                try:
                    reg = stack_region(K, E, im.shape[:2], px_, py_, R_OUT[tt] + 0.003, PLATE + PH * n_ + 0.004)
                except Exception:
                    continue
                m0 &= ~reg
                anyp |= reg
        m0 = cv2.morphologyEx(m0.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
        best = None
        for m, area in components(m0, 400):
            rr, cc = np.nonzero(m)
            xy = on_plane(K, E, rr, cc, PTOP).mean(0)
            d = math.hypot(xy[0] - p['x'], xy[1] - p['y'])
            if d < max_d and (best is None or d < best[2]):
                best = (m, area, d)
        if best is None:
            return None
        m = fill_holes(best[0])
        f = fit_piece(K, E, m, anyp & ~m, t, down=2)
        if f is None:
            return None
        return {'iou': f[0], 'x': f[1], 'y': f[2], 'phi': f[3], 'ratio': f[4]}


    STAR_OFF = 0.0058   # a star gripped tip-against-notch sits this far from the grasp point, away from the tip


    def grasp_plan(t, phi, pyaw):
        """closing direction g (deg, mod 180) for piece type t at heading phi, near the place yaw pyaw, and the
        expected offset of the piece centre from the grasp point, in the world (for the star: tip against notch)."""
        if t == 'circle':
            return pyaw, (0.0, 0.0)
        if t == 'star':
            best = None
            for k in range(5):
                tip = phi + 18.0 + 72.0 * k
                if best is None or angd(tip, pyaw, 180.0) < angd(best, pyaw, 180.0):
                    best = tip
            u = (math.cos(math.radians(best)), math.sin(math.radians(best)))
            return best, (-STAR_OFF * u[0], -STAR_OFF * u[1])
        step = {'square': 90.0, 'rect': 180.0}[t]
        best = None
        for k in range(-6, 7):
            g = phi + step * k
            if best is None or angd(g, pyaw, 180.0) < angd(best, pyaw, 180.0):
                best = g
        return best, (0.0, 0.0)


    BIAS = 0.0015       # aim the hole this far from the peg axis towards the middle of the base: every piece then rests


    CENTRE = ('circle', 'square', 'rect')   # centred in the fingers by a first close at 90 deg to the final one


    WIDTH_A = {'circle': (0.048, 0.062), 'square': (0.050, 0.066), 'rect': (0.050, 0.066)}   # first close


    HELD = {}           # arm -> hold of a piece that could not be carried (put back down by put_on_peg)


    OTHERS = []         # the other pieces still on the table (set before every pick)


    BASEPOLY = []       # the base plate (with the stacks on it) as an obstacle for the fingers, mm


    def finger_clear(x, y, ang, margin=0.004):
        """the open fingers, closing along ang (deg) at (x, y), stay margin away from every other piece's outline."""
        a = math.radians(ang)
        u, n = (math.cos(a), math.sin(a)), (-math.sin(a), math.cos(a))
        pts = []
        for side in (1.0, -1.0):
            for d in (0.0445, 0.050, 0.056):
                for e in (-0.011, 0.0, 0.011):
                    pts.append((1000.0 * (x + side * d * u[0] + e * n[0]), 1000.0 * (y + side * d * u[1] + e * n[1])))
        for poly in BASEPOLY:
            for pt in pts:
                if cv2.pointPolygonTest(poly, pt, True) > -1000.0 * margin:
                    return False
        for q in OTHERS:
            if math.hypot(q['x'] - x, q['y'] - y) > 0.11:
                continue
            poly = (1000.0 * place_poly(SHAPES[q['type']], q['x'], q['y'], q['phi'])).astype(np.float32).reshape(-1, 1, 2)
            for pt in pts:
                if cv2.pointPolygonTest(poly, pt, True) > -1000.0 * margin:
                    return False
        return True


    def finger_margin(x, y, ang):
        a = math.radians(ang)
        u, n = (math.cos(a), math.sin(a)), (-math.sin(a), math.cos(a))
        pts = []
        for side in (1.0, -1.0):
            for d in (0.0445, 0.050, 0.056):
                for e in (-0.011, 0.0, 0.011):
                    pts.append((1000.0 * (x + side * d * u[0] + e * n[0]), 1000.0 * (y + side * d * u[1] + e * n[1])))
        polys = list(BASEPOLY)
        for q in OTHERS:
            if math.hypot(q['x'] - x, q['y'] - y) <= 0.11:
                polys.append((1000.0 * place_poly(SHAPES[q['type']], q['x'], q['y'], q['phi'])).astype(np.float32).reshape(-1, 1, 2))
        worst = 1e9
        for poly in polys:
            for pt in pts:
                worst = min(worst, -cv2.pointPolygonTest(poly, pt, True))
        return worst


    def grasp_options(t, phi, pyaw):
        """equivalent closing directions (and piece offsets) for piece t, best first (as grasp_plan)."""
        if t == 'circle':
            return [(pyaw + d, (0.0, 0.0)) for d in (0, 20, -20, 40, -40, 60, -60, 90)]
        if t == 'square':
            g, s = grasp_plan(t, phi, pyaw)
            return [(g, s), (g + 90.0, s)]
        if t == 'star':
            tips = sorted([phi + 18.0 + 72.0 * k for k in range(5)], key=lambda tp: angd(tp, pyaw, 180.0))
            out = []
            for tp in tips:
                uu = (math.cos(math.radians(tp)), math.sin(math.radians(tp)))
                out.append((tp, (-STAR_OFF * uu[0], -STAR_OFF * uu[1])))
            return out
        g, s = grasp_plan(t, phi, pyaw)
        return [(g, s), (g + 90.0, s)]     # rect: across its narrow side, else across its length


    def pick(arm, p, base_phi):
        """hover, refit from the wrist camera, grasp (centring discs, squares and rectangles with a first close at
        90 deg), lift.  Returns the hold (dict) or None."""
        t = p['type']
        if arm_state(arm).gripper < 0.9:
            grip(arm, OPEN)
        pyaw0 = base_phi + 90.0
        g0, s0 = grasp_plan(t, p['phi'], pyaw0)
        turn = 90.0 if t in CENTRE else 0.0
        yaw = near_yaw(g0 + turn, arm_state(arm).yaw)
        r = mv_down([p['x'] - s0[0], p['y'] - s0[1], Z_TRAVEL], arm, yaw=yaw, tag='hover')
        if r is None or (not r.reached and r.steps_used == 0):
            return None
        w = wrist_fit(arm, p)
        x, y, phi = p['x'], p['y'], p['phi']
        d = None if w is None else math.hypot(w['x'] - x, w['y'] - y)
        if t == 'circle':
            # a wrong wrist fit (wood in the mask) is worse than the head fit: the two closes centre the disc anyway
            good = w is not None and 0.8 < w['ratio'] < 1.25 and w['iou'] > 0.8 and d < 0.012
        else:
            good = w is not None and 0.6 < w['ratio'] < 1.5 and ((w['iou'] > 0.75) or (w['iou'] > 0.6 and d < 0.02))
        if good:
            say(t, 'wrist', f3((w['x'], w['y'])), 'phi=%.1f iou=%.2f r=%.2f' % (w['phi'], w['iou'], w['ratio']),
                'shift=%.1fmm' % (1000 * d))
            x, y, phi = w['x'], w['y'], w['phi']
        else:
            say(t, 'wrist fit rejected', None if w is None else (f3((w['x'], w['y'])), round(w['iou'], 2), round(w['ratio'], 2)))
            confirmed = False
            if t != 'circle':
                try:
                    s = robo.locate(PROMPT[t], camera='cam_%s_wrist' % arm)
                    if s.found and s.center_xyz is not None and math.hypot(s.center_xyz[0] - x, s.center_xyz[1] - y) < 0.02:
                        x, y = s.center_xyz[0], s.center_xyz[1]
                        confirmed = True
                        say(t, 'locate', f3((x, y)), 'views', s.views)
                except Exception as e:
                    say('locate error', str(e)[:60])
            if p.get('unconfirmed') and not confirmed:
                return None
        opts = grasp_options(t, phi, pyaw0)
        g, s = opts[0]
        both = [o for o in opts if t in CENTRE and finger_clear(x - o[1][0], y - o[1][1], o[0])
                and finger_clear(x - o[1][0], y - o[1][1], o[0] + 90.0)]
        if both:
            g, s = both[0]
        else:
            for gg, sg in opts:
                if finger_clear(x - sg[0], y - sg[1], gg):
                    g, s = gg, sg
                    break
            else:
                if G.get('end'):


                    g, s = max(opts, key=lambda o: finger_margin(x - o[1][0], y - o[1][1], o[0]))
                    say(t, 'no clear closing direction: best margin %.1f mm' % finger_margin(x - s[0], y - s[1], g))
                else:
                    say(t, 'no clear closing direction: the first')
        gx, gy = x - s[0], y - s[1]
        wfin, wcen = WIDTH[t], WIDTH_A.get(t)
        if t == 'rect' and angd(g, phi, 180.0) > 45.0:      # across its length: the two ranges swap
            wfin, wcen = WIDTH_A['rect'], WIDTH['rect']
            say('rect gripped across its length')
        centre = t in CENTRE and finger_clear(gx, gy, g + 90.0)
        if t in CENTRE and not centre:
            say(t, 'centring close skipped (a neighbour)')
        if centre:
            ya = near_yaw(g + 90.0, arm_state(arm).yaw)
            mv([gx, gy, GRASP_Z + 0.02], arm, pitch=90, yaw=ya, path='line', tag='pre')
            mv([gx, gy, GRASP_Z], arm, pitch=90, yaw=ya, path='line', tag='down')
            g1 = grip(arm, CLOSE)
            w1 = g1.width_m if g1.width_m is not None else 0.0
            lo, hi = wcen
            if not g1.holding or not (lo <= w1 <= hi):
                say(t, 'centring close failed holding=%s w=%.3f' % (g1.holding, w1))
                grip(arm, OPEN)
                mv([gx, gy, Z_TRAVEL], arm, gripper=OPEN, path='line', tag='retreat')
                return None
            grip(arm, OPEN)
            mv([gx, gy, GRASP_Z + 0.016], arm, gripper=OPEN, path='line', tag='c-up')
            yb = near_yaw(g, arm_state(arm).yaw)
            rt = mv([gx, gy, GRASP_Z + 0.016], arm, gripper=OPEN, pitch=90, yaw=yb, path='line', tag='c-turn')
            turned = rt.reached or angd(arm_state(arm).yaw, yb, 180.0) < 5.0
            if not turned:
                say(t, 'centring turn failed: grasp at the first direction')
            mv([gx, gy, GRASP_Z], arm, gripper=OPEN, pitch=90, path='line', tag='c-down')
            lo, hi = wfin if turned else wcen
        else:
            yaw = near_yaw(g, arm_state(arm).yaw)
            mv([gx, gy, GRASP_Z + 0.02], arm, pitch=90, yaw=yaw, path='line', tag='pre')
            mv([gx, gy, GRASP_Z], arm, pitch=90, yaw=yaw, path='line', tag='down')
            lo, hi = wfin
        gr = grip(arm, CLOSE)
        wd = gr.width_m if gr.width_m is not None else 0.0
        if not gr.holding or not (lo <= wd <= hi):
            say(t, 'grasp failed holding=%s w=%.3f' % (gr.holding, wd))
            grip(arm, OPEN)
            mv([gx, gy, Z_TRAVEL], arm, gripper=OPEN, path='line', tag='retreat')
            return None
        st = arm_state(arm)
        hold = {'type': t, 'yaw': st.yaw, 's': s, 'w': wd, 'phi': phi}
        mv([gx, gy, carry_z(zmax(arm, gx, gy) - 0.001)], arm, gripper=CLOSE, path='line', tag='lift')
        say(t, 'grasped w=%.4f yaw=%.1f s=(%.1f,%.1f)mm' % (wd, st.yaw, 1000 * s[0], 1000 * s[1]))

        # table: a wrong offset (a star gripped at a notch instead of a tip: 11.6 mm) put the piece on the stack's

        try:
            hm = held_offset(arm, t)
        except Exception as e:
            hm = None
            say('held error', str(e)[:60])
        if hm is not None:
            sm, ha, sh = hm
            yw0 = arm_state(arm).yaw
            g_ = rot(sm, -yw0)
            sm = rot((g_[0] - HELD_BIAS[0], g_[1] - HELD_BIAS[1]), yw0)     # the measurement's own bias removed
            d = math.hypot(sm[0] - s[0], sm[1] - s[1])
            use = d > HELD_TRUST or t == 'star'
            if t != 'star' and math.hypot(*sm) > 0.012:
                say(t, 'held reading %.1f mm from the grasp point: implausible, the plan kept' % (1000 * math.hypot(*sm)))
                use = False
            if t == 'star' and not (0.0025 <= math.hypot(*sm) <= 0.0095):


                say(t, 'held reading %.1f mm from the grasp point: implausible, the plan kept' % (1000 * math.hypot(*sm)))
                use = False
            yw = arm_state(arm).yaw
            gs, gm = rot(s, -yw), rot(sm, -yw)
            say(t, 'held s=(%.1f,%.1f) meas (%.1f,%.1f) d=%.1fmm grip-frame s (%.1f,%.1f) meas (%.1f,%.1f) hole %dpx%s' % (
                1000 * s[0], 1000 * s[1], 1000 * sm[0], 1000 * sm[1], 1000 * d, 1000 * gs[0], 1000 * gs[1],
                1000 * gm[0], 1000 * gm[1], ha, ' USED' if use else ''))
            if use:
                hold['s'] = sm
                hold['yaw'] = arm_state(arm).yaw
        return hold


    HELD_TRUST = 0.005      # the measured offset replaces the planned one when they differ by more than this (and


    HELD_BIAS = (0.0002, 0.0046)    # the measurement's bias in the gripper frame (x along the closing line, y along the


    HOLE_R = {'star': 0.00523, 'circle': 0.00544, 'square': 0.00555, 'rect': 0.00555}


    def held_offset(arm, t):
        """offset (world xy) of the held piece's hole centre from the grasp point, measured in the wrist image: the hole
        of the piece's colour region that matches the hole's size at the piece's top face; None if not clear."""
        cam = 'cam_%s_wrist' % arm
        K, E = cam_of(cam)
        im = robo.image(cam)
        st = arm_state(arm)
        tcp = st.tcp_pos
        ztop = tcp[2] - 0.004
        m = colour_mask(im, t)
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
        # expected hole size in pixels at the top face
        dist = max(float(E[2, 3] - ztop), 0.02)
        rpx = K[0, 0] * HOLE_R[t] / dist
        best = None
        for c, area in components(m, 1500):
            holes = fill_holes(c) & ~c
            for h, ha in components(holes, 80):
                if ha > 5000:
                    continue
                rr, cc = np.nonzero(h)
                xy = on_plane(K, E, rr, cc, ztop).mean(0)
                off = (float(xy[0] - tcp[0]), float(xy[1] - tcp[1]))
                if math.hypot(*off) > 0.025:
                    continue
                if best is None or area > best[3]:
                    best = (off, ha, '', area)
        if best is None:
            return None

        # then 'corrected' by 13 mm and dropped off the stack); 95th percentiles over 1525 grasps: star 1083, square 1423,
        # rect 2002, circle 1792 px
        if best[1] > HOLE_PX_MAX[t] or best[1] < HOLE_PX_MIN[t]:
            say(t, 'held hole %d px implausible: ignored' % best[1])
            return None
        return best[0], best[1], ' rpx %.0f' % rpx


    HOLE_PX_MAX = {'star': 1700, 'square': 2300, 'rect': 3000, 'circle': 2600}


    HOLE_PX_MIN = {'star': 200, 'square': 280, 'rect': 600, 'circle': 550}


    def place_yaws(t, hyaw, base_phi, w=0.0):
        out, alt = [], []
        for k in range(-3, 4):
            y = base_phi + 90.0 + 180.0 * k
            if -172.0 <= y <= 172.0:
                out.append(y)
            y2 = base_phi + 180.0 * k
            if t == 'rect' and w < 0.04 and -172.0 <= y2 <= 172.0:
                alt.append(y2)
        out.sort(key=lambda y: abs(y - hyaw))
        alt.sort(key=lambda y: abs(y - hyaw))
        return out[:2] + alt[:1]


    def put_on_peg(arm, hold, k, layer, poles, base, slack=0.0):
        """carry the held piece above peg k and lower it onto the stack there; release; lift.
        Returns whether the TCP reached the release height, or None if the carry failed and the piece was set down.
        Verify peg occupancy after release."""
        t = hold['type']
        base_phi = base['phi']
        pxy = poles[k]
        c = (base['x'] - pxy[0], base['y'] - pxy[1])
        n = math.hypot(*c)
        c = (c[0] / n, c[1] / n)
        need = TZ + POLE_TOP[k] + 0.017 + 0.008
        carried = None
        for py in place_yaws(t, hold['yaw'], base_phi, hold.get('w', 0.0)):
            s = rot(hold['s'], py - hold['yaw'])
            tx, ty = pxy[0] + BIAS * c[0] - s[0], pxy[1] + BIAS * c[1] - s[1]
            ztr = carry_z(zmax(arm, tx, ty))
            # coming from the arm's own side, pass above the neighbouring peg first
            nb = k - 1 if arm == L else k + 1
            if 0 <= nb <= 3 and ztr < Z_TRAVEL - 0.002:
                nx, ny = poles[nb]
                mv([nx - s[0], ny - s[1], carry_z(zmax(arm, nx, ny))], arm, gripper=CLOSE,
                   pitch=90, yaw=py, path='auto', tag='carry-nb')
                r = mv([tx, ty, ztr], arm, gripper=CLOSE, pitch=90, yaw=py, path='line', tag='carry')
            else:
                r = mv([tx, ty, ztr], arm, gripper=CLOSE, pitch=90, yaw=py, path='auto', tag='carry')
            if not r.reached and r.steps_used == 0:
                r = mv([tx, ty, ztr - 0.01], arm, gripper=CLOSE, pitch=90, yaw=py, path='auto', tag='carry2')
            fx, fy = r.final_xyz[0], r.final_xyz[1]
            if math.hypot(fx - tx, fy - ty) < 0.006:
                carried = (py, s, tx, ty, ztr)
                break
        if carried is None:
            st = arm_state(arm)
            x, y = st.tcp_pos[0], st.tcp_pos[1]
            mv([x, y, GRASP_Z + 0.004], arm, gripper=CLOSE, path='line', tag='put-back')
            grip(arm, OPEN)
            mv([x, y, Z_TRAVEL], arm, gripper=OPEN, path='line', tag='up')
            hs = rot(hold['s'], arm_state(arm).yaw - hold['yaw'])
            HELD[arm] = (x + hs[0], y + hs[1])
            say(t, 'cannot carry to peg %d: put back at %s' % (k, f3(HELD[arm])))
            return None
        py, s, tx, ty, ztr = carried
        rest = PLATE + PH * layer + 0.017       # grasp point with the piece resting on the stack
        zr = rest + REL_GAP

        # peg 3: 6.2 mm), a release 4-7 mm high leaves only 9-13 mm of the 13 mm hole on the peg, and the opening fingers


        if POLE_TOP[k] - (PLATE - TZ + PH * (layer + 1)) < 0.008:
            zr = rest - 0.001
        zchk = max(zr, rest + REL_GAP)
        r = mv([tx, ty, zr], arm, gripper=CLOSE, pitch=90, yaw=py, path='line', tag='lower')
        fz = r.final_xyz[2]
        ok = fz < zchk + 0.004 + slack
        tries = 0
        offs = [(0.003, 0.0), (-0.003, 0.0), (0.0, 0.003), (0.0, -0.003),
                (0.005, 0.0), (-0.005, 0.0), (0.0, 0.005), (0.0, -0.005)]
        while not ok and tries < len(offs) and STEP[0] < BUDGET - 150:
            dx, dy = offs[tries]
            tries += 1
            mv([tx + dx, ty + dy, fz + 0.006], arm, gripper=CLOSE, path='line', tag='retry-up')
            r = mv([tx + dx, ty + dy, zr], arm, gripper=CLOSE, path='line', tag='retry-down')
            fz = r.final_xyz[2]
            ok = fz < zchk + 0.004 + slack


        grip(arm, OPEN)
        mv([tx, ty, ztr], arm, gripper=OPEN, path='line', tag='up')
        say(t, 'released near peg %d layer %d at %s' % (k, layer, f3((tx, ty))), 'end z=%.4f rest %.4f' % (fz, rest),
            'HEIGHT MET' if ok else 'HIGH', 'tries=%d' % tries, 'ztr %.3f yaw %.0f' % (ztr, py))
        return ok


    def put_down(arm, hold, hxy):
        t = hold['type']
        hy0 = hold['yaw']
        for dyaw in (0.0, 90.0, -90.0, 180.0):
            yaw = hy0 + dyaw
            if yaw > 172.0:
                yaw -= 360.0
            if yaw < -172.0:
                yaw += 360.0
            s = rot(hold['s'], yaw - hy0)
            tx, ty = hxy[0] - s[0], hxy[1] - s[1]
            r1 = mv([tx, ty, Z_TRAVEL], arm, gripper=CLOSE, pitch=90, yaw=yaw, path='auto', tag='to-handover')
            if math.hypot(r1.final_xyz[0] - tx, r1.final_xyz[1] - ty) > 0.01:
                continue
            r = mv([tx, ty, GRASP_Z + 0.003], arm, gripper=CLOSE, pitch=90, yaw=yaw, path='line', tag='set-down')
            if r.final_xyz[2] > GRASP_Z + 0.012 and not r.blocked:
                r = mv([tx, ty, GRASP_Z + 0.003], arm, gripper=CLOSE, pitch=90, yaw=yaw, path='auto', tag='set-down2')
            if r.final_xyz[2] < GRASP_Z + 0.012 or r.blocked:
                grip(arm, OPEN)
                mv([tx, ty, Z_TRAVEL], arm, gripper=OPEN, path='line', tag='up')
                say(t, 'handed over at', f3(hxy), 'yaw %+.0f' % dyaw)
                return {'type': t, 'x': hxy[0], 'y': hxy[1], 'phi': hold['phi'] + dyaw, 'iou': 1.0, 'ratio': 1.0, 'n': 1, 'px': 0}
            mv([r.final_xyz[0], r.final_xyz[1], Z_TRAVEL], arm, gripper=CLOSE, path='line', tag='set-down-up')
        # nowhere to set it down at this spot: lower it as far as it goes where the arm is, then let go
        st = arm_state(arm)
        x, y = st.tcp_pos[0], st.tcp_pos[1]
        r = mv([x, y, GRASP_Z + 0.003], arm, gripper=CLOSE, path='auto', tag='set-down3')
        grip(arm, OPEN)
        mv([r.final_xyz[0], r.final_xyz[1], Z_TRAVEL], arm, gripper=OPEN, path='line', tag='up')
        hs = rot(hold['s'], arm_state(arm).yaw - hy0)
        say(t, 'handover spot unreachable: set down at', f3((r.final_xyz[0] + hs[0], r.final_xyz[1] + hs[1])))
        return {'type': t, 'x': r.final_xyz[0] + hs[0], 'y': r.final_xyz[1] + hs[1], 'phi': hold['phi'], 'iou': 1.0,
                'ratio': 1.0, 'n': 1, 'px': 0}


    PROMPT = {'star': 'purple star stacking piece', 'square': 'yellow square stacking piece',
              'rect': 'blue rectangular stacking piece', 'circle': 'orange circular stacking piece'}


    def candidates(cnt):
        """pole assignments (type -> pole) consistent with the counts: no type has more pieces than its peg takes."""
        import itertools
        out = []
        for perm in itertools.permutations(range(4)):
            m = {t: perm[i] for i, t in enumerate(TYPES)}
            if all(cnt[t] <= 4 - m[t] for t in TYPES):
                out.append(m)
        return out


    G = {}


    def clear_other(arm):
        other = R if arm == L else L
        st = arm_state(other)
        h0 = G.get('home_tcp', {}).get(other)
        if h0 is not None and math.dist(st.tcp_pos, h0) < 0.03:
            return
        if st.gripper < 0.9:
            grip(other, OPEN)
        x, y, z = st.tcp_pos
        if z < 0.90:
            mv([x, y, min(0.93, max(z, zmax(other, x, y) - 0.01))], other, gripper=OPEN, path='line', tag='clear2')
        home_arm(other)


    def squeeze(k, n, shift=0.0018):
        poles, base = G['poles'], G['base']
        px, py = poles[k]
        c = (base['x'] - px, base['y'] - py)
        nn = math.hypot(*c)
        u = (c[0] / nn, c[1] / nn)
        tx, ty = px + BIAS * u[0], py + BIAS * u[1]
        pref = L if px < 0 else R
        for arm in (pref, R if pref == L else L):
            if zmax(arm, tx, ty) < TZ + POLE_TOP[k] + 0.03:
                continue
            zt = carry_z(zmax(arm, tx, ty))
            if zt < TZ + POLE_TOP[k] + 0.025:
                continue
            clear_other(arm)
            y0 = near_yaw(base['phi'] + 90.0, arm_state(arm).yaw)
            yaws = [y0] + [y for y in (y0 + 180.0, y0 - 180.0) if -172.0 <= y <= 172.0]
            over = None
            for yaw in yaws:
                r = mv([tx, ty, zt], arm, gripper=OPEN, pitch=90, yaw=yaw, path='auto', tag='sq-over')
                if math.hypot(r.final_xyz[0] - tx, r.final_xyz[1] - ty) <= 0.006 and abs(r.final_xyz[2] - zt) < 0.01:
                    over = yaw
                    break
                fx, fy, fz = r.final_xyz
                mv([fx, fy, max(fz, min(0.93, zmax(arm, fx, fy) - 0.01))], arm, gripper=OPEN, path='line', tag='sq-abort')
            if over is None:
                say('squeeze peg %d: %s not above it' % (k, arm))
                continue
            zs = [PLATE + 0.017 + 0.002] + [PLATE + PH * i + 0.017 for i in range(1, n)]
            ws = []
            for z in zs:
                mv([tx, ty, z], arm, gripper=OPEN, pitch=90, yaw=over, path='line', tag='sq-down')
                g = grip(arm, CLOSE)
                w = g.width_m if g.width_m is not None else 0.0
                ws.append(round(w, 4))
                if shift and g.holding and w > 0.02:
                    mv([tx + shift * u[0], ty + shift * u[1], z], arm, gripper=CLOSE, path='line', tag='sq-shift')
                grip(arm, OPEN)
            mv([tx, ty, zt], arm, gripper=OPEN, path='line', tag='sq-up')
            say('squeezed peg %d (%d pieces) %s widths %s' % (k, n, arm, ws))
            return ws
        say('squeeze peg %d: no arm' % k)
        return None


    R_OUT = {'square': 0.0407, 'rect': 0.0323, 'circle': 0.0278, 'star': 0.0309}   # outer radius of each outline


    def stack_region(K, E, shape_hw, px, py, r, ztop):
        """head-image pixels of a vertical cylinder of radius r around (px, py) from the table to ztop."""
        a = np.linspace(0, 2 * math.pi, 24, endpoint=False)
        ring = np.stack([px + r * np.cos(a), py + r * np.sin(a)], 1)
        pts = np.concatenate([project(K, E, np.c_[ring, np.full(24, z)]) for z in (TZ, ztop)])
        m = np.zeros(shape_hw, np.uint8)
        cv2.fillConvexPoly(m, np.round(cv2.convexHull(pts.astype(np.float32))).astype(np.int32).reshape(-1, 2), 1)
        return m > 0


    def configure_stack(base, layers, assignment):
        """Set the observed base, current layer counts, and caller-selected shape-to-peg mapping."""
        st0 = robo.state(0)
        G['home_tcp'] = {L: tuple(st0.left.tcp_pos), R: tuple(st0.right.tcp_pos)}
        poles = poles_from(base)
        G.update(layers=list(layers), poles=poles, base=base, fixed=dict(assignment), end=True,
                 inv={v: t for t, v in assignment.items()})
        return G
    _value_getters = {
        'table_z': (lambda: TZ),
        'peg_spacing': (lambda: POLE_SX),
        'peg_top_z': (lambda: POLE_TOP),
        'base_polygon': (lambda: BASEPOLY),
        'shape_names': (lambda: SHAPES),
        'piece_types': (lambda: TYPES),
        'piece_height': (lambda: PH),
        'plate_z': (lambda: PLATE),
        'peg_centers': (lambda: CENTRE),
        'piece_top_z': (lambda: PTOP),
        'grasp_z': (lambda: GRASP_Z),
        'piece_widths': (lambda: WIDTH),
        'hole_radius': (lambda: HOLE_R),
        'outer_radius': (lambda: R_OUT),
        'other_offsets': (lambda: OTHERS),
        'state_grid': (lambda: G),
        'step_count': (lambda: STEP),
    }
    def workspace_info():
        """Return current nominal workspace geometry and live episode-local skill state."""
        return {k: g() for k, g in _value_getters.items()}
    _fn_configure_peg_stack = configure_stack
    _fn_configure_peg_stack.__name__ = 'configure_peg_stack'
    _fn_configure_peg_stack.__doc__ = 'Register the fitted peg base, current layer counts, and shape-to-peg mapping.'
    _fn_fit_peg_base = fit_base
    _fn_fit_peg_base.__name__ = 'fit_peg_base'
    _fn_fit_peg_base.__doc__ = 'Fit the multi-peg base center and yaw from the head view.'
    _fn_refit_peg_base = refit_base
    _fn_refit_peg_base.__name__ = 'refit_peg_base'
    _fn_refit_peg_base.__doc__ = 'Refit the peg base pose after pieces have been placed on it.'
    _fn_survey_pieces = survey
    _fn_survey_pieces.__name__ = 'survey_pieces'
    _fn_survey_pieces.__doc__ = 'Detect and classify all stackable perforated pieces in the head view.'
    _fn_candidate_assignments = candidates
    _fn_candidate_assignments.__name__ = 'candidate_assignments'
    _fn_candidate_assignments.__doc__ = 'Enumerate valid shape-to-peg assignments consistent with observed piece counts.'
    _fn_grasp_options = grasp_options
    _fn_grasp_options.__name__ = 'grasp_options'
    _fn_grasp_options.__doc__ = 'Return ranked symmetry-equivalent grasp yaws and offsets for piece type t.'
    _fn_place_yaws = place_yaws
    _fn_place_yaws.__name__ = 'place_yaws'
    _fn_place_yaws.__doc__ = 'Return ranked carry/place yaws aligned with the peg base (least wrist turn first).'
    _fn_pick_piece = pick
    _fn_pick_piece.__name__ = 'pick_piece'
    _fn_pick_piece.__doc__ = 'Hover, refit from wrist view, and grasp a perforated piece. Returns hold dict or None.'
    _fn_place_on_peg = put_on_peg
    _fn_place_on_peg.__name__ = 'place_on_peg'
    _fn_place_on_peg.__doc__ = 'Carry held piece over peg k, lower onto stack, and release. Returns whether TCP reached release height, or None if carry failed and piece was set down.'
    _fn_put_down_piece = put_down
    _fn_put_down_piece.__name__ = 'put_down_piece'
    _fn_put_down_piece.__doc__ = 'Set a held piece down at tabletop handover point hxy; returns expected pose.'
    _fn_compress_stack = squeeze
    _fn_compress_stack.__name__ = 'compress_stack'
    _fn_compress_stack.__doc__ = 'Gently square and settle stacked pieces on peg k across each layer.'
    _fn_clear_other_arm = clear_other
    _fn_clear_other_arm.__name__ = 'clear_other_arm'
    _fn_clear_other_arm.__doc__ = 'Return the opposite arm home before tight bimanual peg operations.'
    return {'queries': {'workspace_info': workspace_info, 'configure_peg_stack': _fn_configure_peg_stack, 'fit_peg_base': _fn_fit_peg_base, 'refit_peg_base': _fn_refit_peg_base, 'survey_pieces': _fn_survey_pieces, 'candidate_assignments': _fn_candidate_assignments, 'grasp_options': _fn_grasp_options, 'place_yaws': _fn_place_yaws}, 'actions': {'pick_piece': _fn_pick_piece, 'place_on_peg': _fn_place_on_peg, 'put_down_piece': _fn_put_down_piece, 'compress_stack': _fn_compress_stack, 'clear_other_arm': _fn_clear_other_arm}, 'values': _value_getters}


MODES = {'hole_array': _build_hole_array, 'deep_receptacle': _build_deep_receptacle, 'cavity_tray': _build_cavity_tray, 'peg_stacking': _build_peg_stacking}
DEFAULT_MODE = None


def open_mode(mode, robo, emit, inputs):
    selected = DEFAULT_MODE if mode is None else mode
    if selected not in MODES:
        valid = ', '.join(sorted(MODES))
        raise ValueError(f'Unknown mode {selected!r}; choose one of: {valid}')
    return MODES[selected](robo, emit, inputs)
