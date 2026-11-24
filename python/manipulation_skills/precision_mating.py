# Copyright 2026 ActWeave Contributors.
# Portions adapted from PyRUA-Lean / PyRUA-RSI (Apache-2.0); see THIRD_PARTY_NOTICE
# and licenses/PyRUA-Lean.LICENSE.
"""Tight-clearance insertion of thin discs into slots, multi-prong plugs into sockets, keyed blades into keyholes, and threaded nuts onto bolts."""

import math
import time

from scipy import ndimage
import cv2
import numpy as np
from ._common import wrap180, wrap90


def _build_thin_slot(robo, emit, inputs):
    print = emit
    COIN_R = 0.01425     # coin radius


    SLOT_Z = 0.8762      # top of the bank's slot


    TIP = 0.0126         # fingertips beyond the TCP (finger mesh: pads from 0.25 cm behind to 1.26 cm beyond)


    GRASP_Z = 0.7895     # TCP height of the grasp: fingertips ~7 mm below the top of the holder's walls


    GRASP_CMD = 0.7875   # commanded (line descents stop ~2 mm short)


    SMALL_OPENING = 0.026  # closing opening below this: the fingers missed the walls (retry)


    TABLE_Z = 0.765     # table top (asset placement height of the holder / bank / camera stand)


    HOLDER_TOP = 0.7822  # holder top (its asset bbox, 1.71 cm tall, on the table)


    E_SAME = 0.010      # coin centre below the TCP after the regrip, same-side inserts


    XLIM = (-0.46, 0.46)


    YLIM = (-0.23, -0.02)


    VERBOSE = False


    def say(*a):
        print(*a)


    def fmt(v, n=3):
        return '(' + ','.join(('%.' + str(n) + 'f') % float(x) for x in v) + ')'


    def cam(c, step=-1):
        m = robo.camera_meta(c, step=step)
        return np.array(m['intrinsic_matrix'], float), np.array(m['extrinsic_matrix'], float)


    def rays(KE, rows, cols):
        K, E = KE
        rows = np.asarray(rows, float)
        cols = np.asarray(cols, float)
        d = np.stack([(cols - K[0, 2]) / K[0, 0], -(rows - K[1, 2]) / K[1, 1], -np.ones_like(rows)], axis=-1)
        d = d @ E[:3, :3].T
        d = d / np.linalg.norm(d, axis=-1, keepdims=True)
        return E[:3, 3], d


    def on_z(KE, rows, cols, z):
        o, d = rays(KE, rows, cols)
        t = (z - o[2]) / d[..., 2]
        return o + d * t[..., None]


    def on_plane(KE, rows, cols, p0, n):
        o, d = rays(KE, rows, cols)
        t = ((np.asarray(p0, float) - o) @ n) / (d @ n)
        return o + d * t[..., None]


    def to_px(KE, xyz):
        K, E = KE
        pc = (np.asarray(xyz, float) - E[:3, 3]) @ E[:3, :3]
        zz = -pc[..., 2]
        col = K[0, 0] * pc[..., 0] / zz + K[0, 2]
        row = -K[1, 1] * pc[..., 1] / zz + K[1, 2]
        return row, col


    def chans(img):
        return img[:, :, 0].astype(np.int32), img[:, :, 1].astype(np.int32), img[:, :, 2].astype(np.int32)


    def gold_mask(img):
        R, G, B = chans(img)
        return (R > 120) & (G > 60) & (B * 100 < 47 * G) & (R > G)


    def gold_loose(img):
        R, G, B = chans(img)
        return (R > 85) & (G > 40) & (B * 100 < 45 * G) & (R > G)


    def pink_mask(img):
        R, G, B = chans(img)
        return (R > 185) & (R - G > 15) & (B * 10 > 6 * G)


    def dark_mask(img):
        return img.max(axis=2) < 70


    def components(mask, min_px=1, max_px=10 ** 9):
        lab, n = ndimage.label(mask)
        out = []
        for i, sl in enumerate(ndimage.find_objects(lab)):
            if sl is None:
                continue
            sub = lab[sl] == (i + 1)
            k = int(sub.sum())
            if k < min_px or k > max_px:
                continue
            rr, cc = np.nonzero(sub)
            out.append((rr + sl[0].start, cc + sl[1].start, sl))
        return out


    def find_bank():
        for p in ['pink piggy bank', 'pink pig', 'piggy bank']:
            try:
                s = robo.locate(p)
            except Exception as e:
                say('locate err', p, e)
                continue
            if s.found and s.center_xyz is not None and 0.15 < abs(s.center_xyz[0]) < 0.6 and (s.score or 0) > 0.4:
                say('bank', p, fmt(s.center_xyz), 'score %.2f' % s.score)
                return np.array(s.center_xyz[:2])
        img = robo.image('cam_head', step=0)
        m = pink_mask(img)
        m[:150] = False
        rr, cc = np.nonzero(m)
        if len(rr) < 200:
            return None
        pts = on_z(cam('cam_head', 0), rr, cc, 0.83)
        c = np.median(pts[:, :2], axis=0)
        say('bank by colour', fmt(c))
        return c


    def slot_from(camn, step, near, maxd=0.075, bias=0.0):
        """The bank's slot: a dark elongated blob with pink around it, projected onto the slot's height."""
        img = robo.image(camn, step=step)
        KE = cam(camn, step)
        pink = pink_mask(img)
        best = None
        for rr, cc, sl in components(dark_mask(img), 5, 40000):
            r0, r1, c0, c1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
            if r0 == 0 or c0 == 0 or r1 >= 480 or c1 >= 640:
                continue
            pts = on_z(KE, rr, cc, SLOT_Z)[:, :2]
            cxy = pts.mean(0)
            dd = float(np.hypot(*(cxy - near)))
            if dd > maxd or len(pts) < 3:
                continue
            q = pts - cxy
            w, v = np.linalg.eigh(np.cov(q.T))
            ax = v[:, 1]
            u = q @ ax
            t = q @ v[:, 0]
            L = float(u.max() - u.min())
            W = float(t.max() - t.min())
            if L < 0.012 or L > 0.06 or W > 0.02:
                continue
            a0, a1, b0, b1 = max(r0 - 4, 0), min(r1 + 4, 480), max(c0 - 4, 0), min(c1 + 4, 640)
            ring = float(pink[a0:a1, b0:b1].mean())
            if ring < 0.25:
                continue
            mid = cxy + ax * (u.max() + u.min()) / 2
            cost = abs(L - 0.035) * 10 + dd + (0.5 - min(ring, 0.5))
            if best is None or cost < best[0]:
                best = (cost, mid, math.degrees(math.atan2(ax[1], ax[0])), L, W, ring, len(rr))
        if best is None:
            say('slot', camn, 'step', step, 'none')
            return None
        cost, mid, ang, L, W, ring, npx = best
        ang = (ang + 90) % 180 - 90
        a = math.radians(ang)
        nrm = np.array([-math.sin(a), math.cos(a)])
        if nrm[1] < 0:
            nrm = -nrm
        mid = mid + bias * nrm
        say('slot', camn, 'step', step, fmt(mid, 4), 'axis %.1f L %.3f W %.3f ring %.2f px %d' % (ang, L, W, ring, npx))
        return mid, ang, L, W


    def coin_head():
        """Coin position from the head image at step 0: SAM3 candidates checked against gold pixels and the
        region where the holder stands."""
        img = robo.image('cam_head', step=0)
        KE = cam('cam_head', 0)
        gm = gold_mask(img)
        comps = []
        for rr, cc, sl in components(gm, 4, 1500):
            pts = on_z(KE, rr, cc, 0.788)
            c = np.median(pts[:, :2], axis=0)
            if XLIM[0] < c[0] < XLIM[1] and YLIM[0] < c[1] < YLIM[1]:
                comps.append((len(rr), rr, cc, c))
        sam = []
        for p in ['small gold object', 'small golden object', 'the gold and white object', 'gold coin']:
            try:
                s = robo.segment(p)
            except Exception as e:
                say('segment err', e)
                continue
            if s.found and s.centroid is not None:
                sam.append((s.centroid, p))
        pick = None
        for (r, c), p in sam:
            best = None
            for k, rr, cc, w in comps:
                d = np.min(np.hypot(rr - r, cc - c))
                if d < 12 and (best is None or k > best[0]):
                    best = (k, rr, cc, w)
            if best is not None:
                pick = best
                say('coin head via', p)
                break
        if pick is None and comps:
            comps.sort(key=lambda x: -x[0])
            pick = comps[0]
            say('coin head: largest gold blob')
        if pick is None:
            # few gold pixels (coin edge-on or half hidden): looser colour rule, then SAM3's centroid alone
            gl = gold_loose(img)
            for rr, cc, sl in components(gl, 2, 1500):
                pts = on_z(KE, rr, cc, 0.788)
                c = np.median(pts[:, :2], axis=0)
                if XLIM[0] < c[0] < XLIM[1] and YLIM[0] < c[1] < YLIM[1]:
                    near = any(np.min(np.hypot(rr - r, cc - c2)) < 15 for (r, c2), p in sam) if sam else True
                    if near and (pick is None or len(rr) > pick[0]):
                        pick = (len(rr), rr, cc, c)
            if pick is not None:
                say('coin head: loose gold blob')
        if pick is None:
            for (r, c), p in sam:
                w = on_z(KE, np.array([r], float), np.array([c], float), 0.788)[0, :2]
                if XLIM[0] < w[0] < XLIM[1] and YLIM[0] < w[1] < YLIM[1]:
                    rr = np.array([int(r) - 4, int(r) + 4])
                    cc = np.array([int(c) - 4, int(c) + 4])
                    pick = (2, rr, cc, w)
                    say('coin head: SAM3 centroid only', p)
                    break
            if pick is None:
                say('coin head: SAM3', [(tuple(int(v) for v in rc), p) for rc, p in sam], 'comps', len(comps))
        if pick is None:
            return None, None
        k, rr, cc, c = pick
        say('coin head', fmt(c), 'px', k)
        return c, (int(rr.min()), int(rr.max()), int(cc.min()), int(cc.max()))


    def coin_wrist(arm, guess):
        """The coin seen from the wrist camera above it: gold pixels projected onto the holder's top.
        Unbiased when the camera lies in the coin's plane (gripper yaw = coin normal)."""
        camn = 'cam_%s_wrist' % arm
        img = robo.image(camn)
        KE = cam(camn)
        pr, pc = to_px(KE, [guess[0], guess[1], 0.788])
        best = None
        for rr, cc, sl in components(gold_mask(img), 20):
            d = float(np.min(np.hypot(rr - pr, cc - pc)))
            score = len(rr) / (1.0 + d / 30.0)
            if best is None or score > best[0]:
                best = (score, rr, cc, d)
        if best is None:
            say('coin wrist: none')
            return None
        _, rr, cc, d = best
        pts = on_z(KE, rr, cc, 0.7835)[:, :2]
        cxy = pts.mean(0)
        q = pts - cxy
        w, v = np.linalg.eigh(np.cov(q.T))
        ax = v[:, 1]
        u = q @ ax
        L = float(u.max() - u.min())
        mid = cxy + ax * (u.max() + u.min()) / 2
        ang = (math.degrees(math.atan2(ax[1], ax[0])) + 90) % 180 - 90
        say('coin wrist', fmt(mid, 4), 'axis %.1f L %.3f px %d d %.0f' % (ang, L, len(rr), d))
        if 0.015 < L < 0.045 and np.hypot(*(mid - guess)) < 0.04:
            return mid, ang
        return None


    def gold_count(box, pad=2):
        gm = gold_mask(robo.image('cam_head'))
        r0, r1, c0, c1 = box
        return int(gm[max(r0 - pad, 0):r1 + pad + 1, max(c0 - pad, 0):c1 + pad + 1].sum())


    def grip_measure(arm, e):
        """Where the held coin is, from the head camera: gold pixels near where it should hang, intersected
        with the coin's plane (vertical through the TCP, normal along the closing line).  Returns the
        coin centre in world, the number of pixels, and the centre's offsets (along, down) from the TCP."""
        st = robo.state().arm(arm)
        T = np.array(st.tcp_pos, float)
        yw = math.radians(st.yaw)
        pt = math.radians(st.pitch)
        n = np.array([math.cos(yw), math.sin(yw), 0.0])
        u = np.array([-math.sin(yw), math.cos(yw), 0.0])
        pdir = math.cos(pt) * u + np.array([0.0, 0.0, -math.sin(pt)])
        cexp = T + e * pdir
        KE = cam('cam_head')
        img = robo.image('cam_head')
        gm = gold_loose(img)
        r, c = to_px(KE, cexp)
        r0, r1 = max(int(r) - 35, 0), min(int(r) + 35, 480)
        c0, c1 = max(int(c) - 45, 0), min(int(c) + 45, 640)
        rr, cc = np.nonzero(gm[r0:r1, c0:c1])
        if len(rr) < 6:
            return None
        rr = rr + r0
        cc = cc + c0
        P = on_plane(KE, rr + 0.0, cc + 0.0, T, n)
        rel = P - cexp
        a = rel @ u
        z = rel[:, 2]
        ok = (np.abs(a) < 0.03) & (z > -0.022) & (z < 0.02)
        if ok.sum() < 6:
            return None
        rr, cc, a, z = rr[ok], cc[ok], a[ok], z[ok]
        # lowest gold pixel of each column: points on the coin's lower rim; fit a circle of radius R
        cols = {}
        for i in range(len(rr)):
            if cc[i] not in cols or rr[i] > rr[cols[cc[i]]]:
                cols[cc[i]] = i
        idx = np.array(list(cols.values()))
        Pb = on_plane(KE, rr[idx] + 0.5, cc[idx] + 0.0, T, n) - cexp
        ab = Pb @ u
        zb = Pb[:, 2]
        if len(ab) >= 4:
            a_c, z_c = float(np.mean(ab)), float(np.min(zb) + COIN_R)
            for _ in range(20):
                dx = ab - a_c
                dz = zb - z_c
                dist = np.sqrt(dx * dx + dz * dz) + 1e-9
                res = dist - COIN_R
                J = np.stack([-dx / dist, -dz / dist], axis=1)
                sel = zb < z_c       # only the lower half of the rim is a rim
                if sel.sum() < 3:
                    sel = np.ones_like(zb, bool)
                step = np.linalg.lstsq(J[sel], -res[sel], rcond=None)[0]
                a_c += float(step[0])
                z_c += float(step[1])
                if abs(step[0]) + abs(step[1]) < 1e-5:
                    break
        else:
            a_c, z_c = float(np.median(a)), float(np.min(z) + COIN_R)
        centre = cexp + a_c * u + np.array([0.0, 0.0, z_c])
        rel = centre - T
        say('grip', arm, 'centre', fmt(centre, 4), 'px %d rim %d' % (len(rr), len(ab)),
            'from tcp along %.4f down %.4f' % (float(rel @ u), float(-rel[2])))
        return centre, len(rr), float(rel @ u), float(-rel[2])


    DIAG = []


    def diag(tag, P, e, cbox=None):
        """Compact reading: head-camera grip (px, along, down), holder-box gold count, env step."""
        try:
            gm = grip_measure_q(P, e)
            k = gold_count(cbox) if cbox is not None else -1
            st = robo.state().arm(P)
            s = '%s:%s/%s/%s/k%d/o%.3f' % (tag, 'n' if gm is None else gm[1], 'n' if gm is None else '%.1f' % (gm[2] * 1000),
                                         'n' if gm is None else '%.1f' % (gm[3] * 1000), k, st.gripper)
            DIAG.append(s)
            say('D', s)
            return gm
        except Exception as ex:
            say('diag err', repr(ex)[:80])
            return None


    def grip_measure_q(arm, e):
        nonlocal say
        old = say
        say = lambda *a: None
        try:
            return grip_measure(arm, e)
        finally:
            say = old


    def mv(xyz, arm, **kw):
        m = robo.move_to([float(xyz[0]), float(xyz[1]), float(xyz[2])], arm=arm, **kw)
        if m.reached and not m.blocked and not VERBOSE:
            return m
        say('mv', arm[0], fmt(xyz), 'p', kw.get('pitch'), 'y', None if kw.get('yaw') is None else round(kw['yaw'], 1),
            '->', fmt(m.final_xyz), 'ok' if m.reached else 'NO', m.steps_used, (m.ik_error or '')[:50], (m.note or '')[:30],
            'BLOCKED' if m.blocked else '')
        return m


    def near_equiv(target, current):
        a = wrap180(target)
        b = wrap180(target + 180.0)
        return a if abs(wrap180(a - current)) <= abs(wrap180(b - current)) else b


    def tcp(arm):
        return np.array(robo.state().arm(arm).tcp_pos)


    def zee(yaw):
        """Horizontal direction of the wrist camera's offset from the TCP, pointing straight down at yaw."""
        return np.array([-math.sin(math.radians(yaw)), math.cos(math.radians(yaw))])


    def view_slot_from_above(B, near, ang):
        """The empty bank-side arm looks down at the slot (camera along the slot) and measures it."""
        yaw = (ang + 90.0) if B == 'right' else (ang - 90.0)
        ze = zee(yaw)
        tgt = [near[0] + 0.016 * ze[0], near[1] + 0.016 * ze[1], 0.935]
        m = mv(tgt, B, pitch=90, yaw=yaw, path='auto')
        if m.path is None:
            return None
        s = slot_from('cam_%s_wrist' % B, -1, near, maxd=0.05)
        return s


    def view_slot_straight(B, near):
        """The empty bank-side arm at pitch 60: its wrist camera then looks straight down from 7.75 cm above
        and 1.4 cm ahead of the grasp point.  Put the camera ~12 cm above the guessed slot and measure it."""
        robo.set_gripper(B, robo.OPEN, opening=0.6)
        for yaw in (0.0, 180.0):
            h = zee(yaw)
            tgt = [near[0] - 0.014 * h[0], near[1] - 0.014 * h[1], SLOT_Z + 0.12 - 0.0775]
            m = mv(tgt, B, pitch=60, yaw=yaw, path='auto')
            if m.path is None or not m.reached:
                continue
            r = slot_from('cam_%s_wrist' % B, -1, near, maxd=0.05)
            if r is not None:
                return r
        return None


    def mv_line_or_auto(xyz, arm, **kw):
        m = mv(xyz, arm, path='line', **kw)
        if m.path is None and m.steps_used == 0:
            m = mv(xyz, arm, path='auto', **kw)
        return m


    def pick(P, coin, cbox, kbefore, reserve=80, e_target=E_SAME, bank=None):
        """Top grasp of the coin standing in its holder; returns e (coin centre below the TCP) or None."""
        y0 = 90.0 if P == 'right' else -90.0
        zv = 0.875

        def view(c, yaw):
            ze = zee(yaw)
            return mv([c[0] + 0.015 * ze[0], c[1] + 0.015 * ze[1], zv], P, pitch=90, yaw=yaw, path='auto')

        robo.set_gripper(P, robo.OPEN, opening=0.3)
        m = view(coin, y0)
        if m.path is None:
            return 'unreachable'
        axis = None
        r = coin_wrist(P, coin)
        for it in range(2):
            if r is None:
                break
            coin, axis = r
            gy = near_equiv(axis + 90.0, robo.state().arm(P).yaw)
            view(coin, gy)
            r2 = coin_wrist(P, coin)
            if r2 is None:
                break
            dd = abs(wrap180(r2[1] - axis)) if r2 is not None else 0
            r = r2
            if dd < 0.8 and it >= 0:
                coin, axis = r2
                break
        if r is not None:
            coin, axis = r
        if axis is None:
            axis = 0.0
        deeper = 0.0
        small = 0
        for attempt in range(4):
            gy = near_equiv(axis + 90.0, robo.state().arm(P).yaw)
            say('grasp', attempt, P, fmt(coin, 4), 'yaw %.1f' % gy)
            robo.set_gripper(P, robo.OPEN, opening=0.3)
            mv([coin[0], coin[1], 0.835], P, pitch=90, yaw=gy, path='auto')
            mv([coin[0], coin[1], 0.805], P, pitch=90, yaw=gy, path='line')
            # fingertips below the walls' top (they end ~1.3 cm below the TCP; walls top ~0.782)
            tgt = GRASP_CMD - deeper
            for _ in range(3):
                mv([coin[0], coin[1], tgt], P, pitch=90, yaw=gy, path='line')
                z = tcp(P)[2]
                if z <= GRASP_Z - deeper + 0.0012:
                    break
                tgt = max(tgt - 0.7 * (z - GRASP_Z + deeper), 0.7815)
            g = robo.set_gripper(P, robo.CLOSE)
            zg = tcp(P)[2]
            step = g.step if g.step is not None else 0
            say('close opening %.3f holding %s at z %.4f step %s' % (g.opening, g.holding, zg, g.step))
            # the fingers normally stop on the holder's walls (opening 0.026-0.07); a smaller opening means
            # they closed on the coin itself above or beside the walls: 19% of those picks held, 83% of the

            if g.opening < SMALL_OPENING and small < 1 and attempt < 3 and step + 25 + reserve < 300:
                small += 1
                say('fingers missed the walls: retry')
                robo.set_gripper(P, robo.OPEN, opening=0.3)
                mv([coin[0], coin[1], zv], P, pitch=90, yaw=gy, path='line')
                r = coin_wrist(P, coin)
                if r is not None:
                    coin, axis = r
                deeper = 0.0015
                continue
            # slow lift: the fingers slide up the walls and close on the coin once past their top
            ops = []
            zc = HOLDER_TOP + TIP + 0.0007     # fingertips just above the walls' top
            tgt = zc + 0.001
            for _ in range(3):
                mv([coin[0], coin[1], tgt], P, pitch=90, yaw=gy, gripper=robo.CLOSE, path='line')
                z = tcp(P)[2]
                if z >= zc - 0.0004:
                    break
                tgt += (zc - z) + 0.001
            ops.append('%.3f@%.4f' % (robo.state().arm(P).gripper, tcp(P)[2]))
            g2 = robo.set_gripper(P, robo.CLOSE)
            ops.append('closed %.3f' % g2.opening)
            zb = tcp(P)[2]
            zz = zb
            while zz < zg + 0.045 - 0.001:
                zz = min(zz + 0.004, zg + 0.045)
                mv([coin[0], coin[1], zz], P, pitch=90, yaw=gy, gripper=robo.CLOSE, path='line')
            ops.append('%.3f@%.4f' % (robo.state().arm(P).gripper, tcp(P)[2]))
            say('lift openings', ' '.join(ops))
            diag('lift', P, 0.015, cbox)
            # carry it sideways off the holder; then the holder's box in the head image says whether it came along
            q = carry_off(P, coin, gy)
            diag('off', P, 0.015, cbox)
            k = gold_count(cbox)
            if q is not None and k <= max(4, 0.4 * kbefore):
                press(P, q, gy, e_target)
                diag('press', P, e_target)
            t = tcp(P)
            mv([t[0], t[1], 0.90], P, pitch=90, yaw=gy, gripper=robo.CLOSE, path='line')
            e = e_target
            k = gold_count(cbox)
            gm = grip_measure(P, e)
            held = gm is not None and gm[1] >= 8 and abs(gm[2]) < 0.015 and 0.002 < gm[3] < 0.03
            say('holder px %d of %d, held %s' % (k, kbefore, held))
            if k <= max(4, 0.4 * kbefore):
                if held:
                    return gm[3]
                if gm is not None and gm[1] >= 4:
                    return e
                say('coin left the holder; not seen under the gripper: carrying on')
                return e
            # still standing in the holder: open, look again, retry
            st = robo.set_gripper(P, robo.OPEN, opening=0.3)
            if st.step is not None and st.step + 30 + reserve > 300:
                say('no steps left for another grasp')
                return None
            mv([coin[0], coin[1], zv], P, pitch=90, yaw=gy, path='line')
            r = coin_wrist(P, coin)
            if r is not None:
                coin, axis = r
        return None


    def carry_off(P, coin, gy):
        """The coin hangs from the closed pads just above its holder: carry it 4.2 cm along its plane, clear of
        the holder (1.6 cm half-length; the pads reach up to 1.04 cm ahead of the TCP), coin bottom above it."""
        u = zee(gy)
        t0 = tcp(P)
        zc = max(t0[2], HOLDER_TOP + 0.008 + COIN_R + 0.027)
        best = None
        for sgn in (1.0, -1.0):
            q = np.array([coin[0] + sgn * 0.042 * u[0], coin[1] + sgn * 0.042 * u[1]])
            if not (-0.45 < q[0] < 0.45 and -0.26 < q[1] < 0.0):
                continue
            sc = abs(q[0])
            if REGRIP_BANK is not None:
                sc = -float(np.hypot(*(q - REGRIP_BANK)))
            if best is None or sc < best[0]:
                best = (sc, q)
        if best is None:
            say('regrip: no place on the table')
            return None
        q = best[1]
        if zc > t0[2] + 0.001:
            mv([t0[0], t0[1], zc], P, pitch=90, yaw=gy, gripper=robo.CLOSE, path='line')
        a = tcp(P)
        d = float(np.hypot(q[0] - a[0], q[1] - a[1]))
        n = max(1, int(math.ceil(d / 0.006)))
        ok = True
        for k in range(1, n + 1):
            f = k / float(n)
            m = mv([a[0] + f * (q[0] - a[0]), a[1] + f * (q[1] - a[1]), zc], P, pitch=90, yaw=gy, gripper=robo.CLOSE, path='line')
            if m.path is None:
                ok = False
                break
        if not ok:
            m = mv_line_or_auto([q[0], q[1], zc], P, pitch=90, yaw=gy, gripper=robo.CLOSE)
        return np.array(tcp(P)[:2])


    def press(P, q, gy, e_target):
        """Press the held coin onto the table: the table pushes it up between the closed pads until its
        centre is e_target below the TCP (a grip across its widest part instead of its top few mm)."""
        zt = TABLE_Z + COIN_R + e_target
        for _ in range(2):
            mv([q[0], q[1], zt - 0.002], P, pitch=90, yaw=gy, gripper=robo.CLOSE, path='line')
            if tcp(P)[2] < zt + 0.0015:
                break
        z = tcp(P)[2]
        g = robo.set_gripper(P, robo.CLOSE)
        say('regrip %s at %s (target tcp %.4f) opening %.3f step %s' % (P, fmt(tcp(P), 4), zt, g.opening, g.step))
        mv([q[0], q[1], z + 0.04], P, pitch=90, yaw=gy, gripper=robo.CLOSE, path='line')


    REGRIP_BANK = None


    def insert_down(P, slot, e):
        """Bank-side arm, pointing down: coin over the slot, measured, lowered ~1.2-1.5 cm into it
        (fingertips just above the slot's top), released in steps."""
        sxy, sang, sL = slot[:3]
        Y = near_equiv(sang + 90.0, robo.state().arm(P).yaw)
        u = zee(Y)
        a_off = 0.0
        mv_line_or_auto([sxy[0], sxy[1], 0.93], P, pitch=90, yaw=Y, gripper=robo.CLOSE)
        diag('slot', P, e)
        for it in range(3):
            gm = grip_measure(P, e)
            if gm is None:
                break
            if abs(gm[2]) > 0.015 or not (0.003 < gm[3] < 0.035):
                say('grip reading off; ignored')
                break
            a_off, e = gm[2], gm[3]
            t = tcp(P)
            want = np.array([sxy[0] - a_off * u[0], sxy[1] - a_off * u[1]])
            if np.hypot(*(want - t[:2])) < 0.0008:
                break
            mv_line_or_auto([want[0], want[1], t[2]], P, pitch=90, yaw=Y, gripper=robo.CLOSE)
        t = tcp(P)
        want = np.array([sxy[0] - a_off * u[0], sxy[1] - a_off * u[1]])
        if np.hypot(*(want - t[:2])) > 0.003:
            want = t[:2]
        hz = SLOT_Z + 0.004 + COIN_R + e
        mv_line_or_auto([want[0], want[1], hz], P, pitch=90, yaw=Y, gripper=robo.CLOSE)
        lz = SLOT_Z + TIP + 0.0015
        for _ in range(2):
            m = mv_line_or_auto([want[0], want[1], lz - 0.002], P, pitch=90, yaw=Y, gripper=robo.CLOSE)
            if m.blocked or tcp(P)[2] < lz + 0.002:
                break
        say('lowered to %s, coin bottom ~%.4f below the slot top' % (fmt(tcp(P), 4), SLOT_Z - (tcp(P)[2] - e - COIN_R)))
        for op in (0.05, 0.2):
            robo.set_gripper(P, robo.OPEN, opening=op)
        g = robo.set_gripper(P, robo.OPEN)
        say('released at %s opening %.2f step %s of %s' % (fmt(tcp(P), 4), g.opening, g.step, g.step_limit))


    def handover(A, B, e):
        """A holds the coin across its faces, pointing down.  A turns level, pointing at B's side, the
        coin held out ahead of its fingertips over B's half of the table; B comes down over the part of
        the coin beyond A's fingertips (pointing down, heading towards A: its pads reach 0.8 cm towards A
        and 1.04 cm away), closes across the faces; A opens and backs off.  Returns e for B or None."""
        s = 1.0 if B == 'right' else -1.0
        YA = -s * 90.0
        hx = np.array([s, 0.0, 0.0])
        C = np.array([s * 0.10, -0.19, 0.875])
        ta = C - e * hx
        m = mv([ta[0], ta[1], ta[2] + 0.03], A, pitch=0, yaw=YA, roll=0, gripper=robo.CLOSE, path='auto')
        if m.path is None or not m.reached:
            say('direct turn to level failed; via the middle')
            mv_line_or_auto([0.0, -0.19, 0.935], A, pitch=90, gripper=robo.CLOSE)
            m = mv([ta[0], ta[1], ta[2] + 0.03], A, pitch=0, yaw=YA, roll=0, gripper=robo.CLOSE, path='auto')
        if m.path is None:
            say('A cannot turn level at the handover')
            return None
        mv_line_or_auto([ta[0], ta[1], ta[2]], A, pitch=0, yaw=YA, roll=0, gripper=robo.CLOSE)
        T = tcp(A)
        DIAG.append('lvl')
        gm = grip_measure(A, e)
        if gm is not None and 0.005 < gm[2] < 0.035 and abs(gm[3]) < 0.012:
            c = gm[0]
        else:
            say('coin not measured at the handover; assumed', e, 'ahead')
            c = T + e * hx
        tipx = T[0] + s * TIP
        beyond = s * (c[0] - tipx) + COIN_R          # how far the coin reaches past A's fingertips
        bx = tipx + s * 0.0110
        by = T[1]
        bz = c[2] + 0.012
        say('handover: coin %s, A tip x %.4f, coin beyond tips %.4f, B to %s' % (fmt(c, 4), tipx, beyond, fmt([bx, by, bz], 4)))
        if beyond < 0.016:
            bx = tipx + s * 0.0095
        YB = s * 90.0
        robo.set_gripper(B, robo.OPEN, opening=0.3)
        m = mv([bx, by, bz + 0.06], B, pitch=90, yaw=YB, path='auto')
        if m.path is None:
            say('B cannot reach above the handover')
            return None
        ay = robo.state().arm(B).yaw
        if abs(wrap180(ay - YB)) > 90:
            say('B half-turned: pads reach 1.04 cm towards A')
            bx = tipx + s * 0.0134
            mv([bx, by, bz + 0.06], B, pitch=90, yaw=ay, path='line')
        mv_line_or_auto([bx, by, bz], B, pitch=90, gripper=robo.KEEP)
        tb = tcp(B)
        g = robo.set_gripper(B, robo.CLOSE)
        say('B at %s closed opening %.3f' % (fmt(tb, 4), g.opening))
        robo.set_gripper(A, robo.OPEN)
        t = tcp(A)
        mv_line_or_auto([t[0] - s * 0.06, t[1], t[2]], A, gripper=robo.OPEN)
        for _ in range(2):
            if robo.home(A).reached:
                break
        tb = tcp(B)
        mv_line_or_auto([tb[0], tb[1], tb[2] + 0.04], B, gripper=robo.CLOSE)
        eB = bz - c[2]
        gm = grip_measure(B, eB)
        if gm is not None and 0.003 < gm[3] < 0.035 and abs(gm[2]) < 0.02:
            eB = gm[3]
        elif gm is None:
            say('coin not seen under B after the handover')
        return eB


    def insert_tilted(P, slot, e):
        """Coin-side arm reaching over to the far bank: highest pitch that reaches, coin measured, dropped."""
        sxy, sang, sL = slot[:3]
        nrm = sang + 90.0
        Y = wrap180(nrm % 180.0) if P == 'right' else wrap180(nrm % 180.0 - 180.0)
        h = np.array([math.cos(math.radians(Y + 90.0)), math.sin(math.radians(Y + 90.0))])
        mv([0.0, -0.20, 0.935], P, pitch=90, yaw=Y, gripper=robo.CLOSE, path='auto')
        gm = grip_measure(P, e)
        if gm is not None and 0.003 < gm[3] < 0.035:
            e = gm[3]
        done = None
        for p in [70, 60, 50, 45, 40, 35, 30, 25, 20, 15, 10]:
            pr = math.radians(p)
            off = e * math.cos(pr)
            tz = SLOT_Z + 0.006 + COIN_R + e * math.sin(pr)
            m = mv([sxy[0] - off * h[0], sxy[1] - off * h[1], tz + 0.03], P, pitch=p, yaw=Y, gripper=robo.CLOSE, path='auto')
            if m.reached:
                done = p
                break
        if done is None:
            say('no pitch reaches the slot')
        p = done if done is not None else robo.state().arm(P).pitch
        # measure the coin where it hangs now and put its centre over the slot
        for it in range(2):
            gm = grip_measure(P, e)
            if gm is None:
                break
            c = gm[0]
            t = tcp(P)
            dxy = sxy - c[:2]
            if np.hypot(*dxy) < 0.0008:
                break
            if np.hypot(*dxy) > 0.02:
                say('grip reading off; ignored')
                break
            tgt = [t[0] + dxy[0], t[1] + dxy[1], t[2]]
            mv(tgt, P, pitch=p, yaw=Y, gripper=robo.CLOSE, path='line')
        gm = grip_measure(P, e)
        t = tcp(P)
        low = (gm[0][2] - COIN_R) if gm is not None else (t[2] - e * math.sin(math.radians(p)) - COIN_R)
        dz = (SLOT_Z + 0.004) - low
        m = mv([t[0], t[1], t[2] + dz], P, pitch=p, yaw=Y, gripper=robo.CLOSE, path='line')
        g = robo.set_gripper(P, robo.OPEN)
        say('released at %s opening %.2f' % (fmt(tcp(P), 4), g.opening))


    def finish(P, other):
        t = tcp(P)
        mv([t[0], t[1], t[2] + 0.05], P, gripper=robo.OPEN, path='line')
        for _ in range(3):
            if robo.home(P).reached:
                break
        robo.set_gripper(other, robo.OPEN)
        for _ in range(4):
            h = robo.home('both')
            say('home', h.reached, '%.3f' % h.max_joint_error_rad)
            if h.reached:
                break
        # the success check can lag a step: one more harmless step
        g = robo.set_gripper(P, robo.OPEN)
        if g.step is not None:
            STEP[0] = int(g.step)
        say('SUMMARY not solved after home;', ' '.join(DIAG))


    STEP = [0]


    RLOG = []


    def r_mv(xyz, arm, **kw):
        m = mv(xyz, arm, **kw)
        STEP[0] += int(m.steps_used or 0)
        return m


    def r_grip(arm, cmd, opening=None):
        if opening is None:
            g = robo.set_gripper(arm, cmd)
        else:
            g = robo.set_gripper(arm, cmd, opening=opening)
        if g.step is not None:
            STEP[0] = int(g.step)
        else:
            STEP[0] += int(g.steps_used or 0)
        return g


    def r_home(arm):
        h = robo.home(arm)
        STEP[0] += int(h.steps_used or 0)
        return h


    def left_steps():
        return 300 - STEP[0]


    def rsay(*a):
        RLOG.append(' '.join(str(x) for x in a)[:60])
        say('R', *a)


    def flat_find_head(near, bank):
        """A coin lying flat on the table, from the head camera with the arms home: gold blobs on the table plane outside
        the bank's footprint, big enough to be flat (an upright coin in its holder shows ~30-60 px, a flat one ~120-140);
        the one nearest `near` (where the coin was last held)."""
        img = robo.image('cam_head')
        KE = cam('cam_head')
        best = None
        for rr, cc, sl in components(gold_loose(img), 6, 5000):
            pts = on_z(KE, rr, cc, TABLE_Z + 0.001)
            c = pts[:, :2].mean(0)
            if not (-0.55 < c[0] < 0.55 and -0.32 < c[1] < 0.08):
                continue
            db = float(np.hypot(*(c - bank)))
            d = float(np.hypot(*(c - near)))
            if db < 0.105 or len(rr) < 50:
                continue
            if best is None or d < best[0]:
                best = (d, c, len(rr))
        if best is None:
            rsay('flat head: none')
            return None
        rsay('flat head', fmt(best[1], 4), 'px', best[2], 'd %.3f' % best[0])
        return best[1]


    def flat_find_wrist(P, guess):
        camn = 'cam_%s_wrist' % P
        img = robo.image(camn)
        KE = cam(camn)
        pr, pc = to_px(KE, [guess[0], guess[1], TABLE_Z])
        best = None
        for rr, cc, sl in components(gold_loose(img), 30):
            d = float(np.min(np.hypot(rr - pr, cc - pc)))
            sc = len(rr) / (1.0 + d / 30.0)
            if best is None or sc > best[0]:
                best = (sc, rr, cc, d)
        if best is None:
            rsay('flat wrist: none')
            return None
        _, rr, cc, d = best
        pts = on_z(KE, rr, cc, TABLE_Z + 0.0019)[:, :2]
        c = pts.mean(0)
        q = pts - c
        w, v = np.linalg.eigh(np.cov(q.T))
        L1 = float(np.ptp(q @ v[:, 1]))
        L2 = float(np.ptp(q @ v[:, 0]))
        rsay('flat wrist', fmt(c, 4), 'px %d d %.0f ext %.4f x %.4f' % (len(rr), d, L1, L2))
        return c, len(rr), L1, L2


    def look_down_at(P, c):
        yaw = 90.0 if P == 'right' else -90.0
        ze = zee(yaw)
        return r_mv([c[0] + 0.015 * ze[0], c[1] + 0.015 * ze[1], 0.875], P, pitch=90, yaw=yaw, path='auto')


    def pinch_flat(P, c, theta, yaw, s_c=-0.005, open_to=0.45):
        """Gripper tilted `theta` below level heading `yaw`, roll 0 (closing line horizontal); the coin's centre s_c ahead of
        the grasp point (negative: behind it, where the pads' lower back corners touch the table); descend to contact, close."""
        th = math.radians(theta)
        h = np.array([-math.sin(math.radians(yaw)), math.cos(math.radians(yaw))])
        zt = TABLE_Z + 0.0126 * math.sin(th) + 0.0104 * math.cos(th)
        xy = c - s_c * h
        m = r_mv([xy[0], xy[1], zt + 0.03], P, pitch=theta, yaw=yaw, roll=0.0, path='auto')
        if m.path is None or not m.reached:
            return None
        g = r_grip(P, robo.OPEN, opening=open_to)
        if g.opening > open_to + 0.1:
            r_grip(P, robo.CLOSE)
            g = r_grip(P, robo.OPEN, opening=open_to)
        r_mv([xy[0], xy[1], zt + 0.008], P, pitch=theta, yaw=yaw, roll=0.0, gripper=robo.KEEP, path='line')
        zmin = TABLE_Z + 0.002 + 0.0132 * math.sin(th) + 0.0006     # the library's fingertip check
        zc = tcp(P)[2]
        trail = []
        for _ in range(12):
            zn = max(zc - 0.0015, zmin)
            m = r_mv([xy[0], xy[1], zn - 0.0012], P, pitch=theta, yaw=yaw, roll=0.0, gripper=robo.KEEP, path='line')
            z1 = tcp(P)[2]
            trail.append('%.4f%s' % (z1, 'B' if m.blocked else ''))
            if m.path is None or m.blocked or z1 > zc - 0.0006 or zn <= zmin + 1e-6:
                break
            zc = z1
        g = r_grip(P, robo.CLOSE)
        rsay('pinch t%d y%d: descent %s opening %.3f width %s step %s' % (theta, yaw, ' '.join(trail[-3:]), g.opening, g.width_m, g.step))
        return g, xy


    def coin_in_grip(P, hf):
        """The coin held upright by its rim, from P's wrist camera: its gold pixels projected onto vertical planes with normal
        hf (the heading) at offsets dd from the grasp point; the coin's plane is the one where its vertical extent equals its
        diameter.  Returns (centre - TCP) in world coordinates, the plane offset and the pixel count, or None."""
        camn = 'cam_%s_wrist' % P
        img = robo.image(camn)
        KE = cam(camn)
        comps = components(gold_loose(img), 300)
        if not comps:
            rsay('grip wrist: no gold')
            return None
        rr, cc, sl = max(comps, key=lambda t: len(t[0]))
        T = tcp(P)
        n = np.array([hf[0], hf[1], 0.0])
        cd = np.array([-hf[1], hf[0], 0.0])
        ds = np.arange(-0.03, 0.0301, 0.002)
        ext = []
        for dd in ds:
            Pp = on_plane(KE, rr + 0.0, cc + 0.0, T + dd * n, n)
            ext.append(float(Pp[:, 2].max() - Pp[:, 2].min()))
        ext = np.array(ext)
        if not (ext.min() < 2 * COIN_R < ext.max()):
            rsay('grip wrist: extent %.4f-%.4f px %d' % (ext.min(), ext.max(), len(rr)))
            return None
        order = np.argsort(ext)
        dd = float(np.interp(2 * COIN_R, ext[order], ds[order]))
        Pp = on_plane(KE, rr + 0.0, cc + 0.0, T + dd * n, n) - T
        z = Pp[:, 2]
        a = Pp @ cd
        zt, zb = float(z.max()), float(z.min())
        sel = (z > zt - 0.0015) | (z < zb + 0.0015)
        a0 = float(np.mean(a[sel]))
        zc = (zt + zb) / 2.0
        off = dd * n + a0 * cd + np.array([0.0, 0.0, zc])
        rsay('grip wrist: plane %.4f along %.4f down %.4f px %d width %.4f' % (dd, a0, -zc, len(rr), float(np.ptp(a))))
        return off, dd, len(rr)


    def head_check(P, hf, off):
        """Head camera: gold near the expected coin, on the coin's plane: along-slot centre and lowest point (diagnostic)."""
        T = tcp(P)
        KE = cam('cam_head')
        img = robo.image('cam_head')
        r, c = to_px(KE, T + off)
        r0, r1 = max(int(r) - 30, 0), min(int(r) + 30, 480)
        c0, c1 = max(int(c) - 30, 0), min(int(c) + 30, 640)
        rr, cc = np.nonzero(gold_loose(img)[r0:r1, c0:c1])
        if len(rr) < 5:
            return None
        n = np.array([hf[0], hf[1], 0.0])
        cd = np.array([-hf[1], hf[0], 0.0])
        p0 = T + float(off @ n) * n
        Pp = on_plane(KE, rr + r0 + 0.0, cc + c0 + 0.0, p0, n) - T
        a = Pp @ cd
        return len(rr), round(float((a.max() + a.min()) / 2), 4), round(float(Pp[:, 2].min()), 4)


    def rot3(pitch, yaw, roll):
        """The library's gripper rotation for (pitch, yaw, roll) in degrees: Rz(90 + yaw) Ry(pitch) Rx(roll)."""
        a, b, c = math.radians(90.0 + yaw), math.radians(pitch), math.radians(roll)
        Rz = np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])
        Ry = np.array([[math.cos(b), 0.0, math.sin(b)], [0.0, 1.0, 0.0], [-math.sin(b), 0.0, math.cos(b)]])
        Rx = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(c), -math.sin(c)], [0.0, math.sin(c), math.cos(c)]])
        return Rz @ Ry @ Rx


    def flat_repair(P, slot, near, bank):
        sg = 1.0 if P == 'right' else -1.0
        rsay('start step %d left %d' % (STEP[0], left_steps()))
        if left_steps() < 60:
            rsay('not enough steps')
            return False
        c = flat_find_head(near, bank)
        if c is None:
            return False
        a_s = float(slot[1])
        res = None
        for yaw_p in (-sg * 30.0, sg * 30.0):
            if res is not None and left_steps() < 75:
                break
            res = pinch_flat2(P, c, 20, yaw_p)
            if res is None:
                rsay('pinch pose out of reach at yaw', yaw_p)
                continue
            g, xy, cflat, Tc, Rc = res
            wd = g.width_m if g.width_m is not None else 0.0
            if 0.15 < g.opening < 0.32 and 0.025 < wd < 0.0305 and Tc[2] < 0.7795:
                break

            rsay('pinch rejected: opening %.3f width %.4f at z %.4f' % (g.opening, wd, Tc[2]))
            r_grip(P, robo.OPEN, opening=0.45)
            r_mv([xy[0], xy[1], tcp(P)[2] + 0.02], P, gripper=robo.KEEP, path='line')
            res = None
        if res is None:
            return False
        jaw = Rc[:, 1]
        gl = Rc.T @ (np.array([cflat[0], cflat[1], TABLE_Z + 0.00095]) - Tc)
        gl[1] = 0.0                                     # the squeeze centres the coin between the pads
        nl = Rc.T @ np.array([0.0, 0.0, 1.0])
        z0 = tcp(P)[2]
        for k in range(1, 5):
            r_mv([xy[0], xy[1], z0 + 0.005 * k], P, pitch=20, yaw=yaw_p, roll=0.0, gripper=robo.CLOSE, path='line')
        yaw_f = near_equiv(a_s, yaw_p)                  # closing line along the slot, heading away (as pinched)
        Rf = rot3(110, yaw_f, 0.0)
        off = Rf @ gl
        nrm = Rf @ nl
        rsay('grip model: off %s normal %s, step %d' % (fmt(off, 4), fmt(nrm, 2), STEP[0]))
        sxy = np.array(slot[0], float)
        tgt = sxy - off[:2]
        ZU, ZT = 0.912, 0.900
        # climb with the coin flat while moving a third of the way, then one line move that carries it over the slot and
        # turns it upright on the way (the coin's lowest point stays within 1.3 cm of the grasp point)
        t = tcp(P)
        way = [t[0] + 0.35 * (tgt[0] - t[0]), t[1] + 0.35 * (tgt[1] - t[1]), ZU]
        m = r_mv(way, P, pitch=20, yaw=yaw_p, roll=0.0, gripper=robo.CLOSE, path='line')
        if m.path is None:
            m = r_mv(way, P, pitch=20, yaw=yaw_p, roll=0.0, gripper=robo.CLOSE, path='auto')
        m = r_mv([tgt[0], tgt[1], ZT], P, pitch=110, yaw=yaw_f, roll=0.0, gripper=robo.CLOSE, path='line')
        if m.path is None or not m.reached:
            rsay('combined carry-turn refused: in steps')
            m = r_mv([tgt[0], tgt[1], ZU], P, pitch=20, yaw=yaw_p, roll=0.0, gripper=robo.CLOSE, path='line')
            if m.path is None:
                m = r_mv([tgt[0], tgt[1], ZU], P, pitch=20, yaw=yaw_p, roll=0.0, gripper=robo.CLOSE, path='auto')
            if left_steps() < 24:
                rsay('no steps left for the turn')
                return False
            m = r_mv([tgt[0], tgt[1], ZT], P, pitch=110, yaw=yaw_f, roll=0.0, gripper=robo.CLOSE, path='line')
            if m.path is None or not m.reached:
                for p2, y2 in ((60, yaw_p), (90, yaw_f), (110, yaw_f)):
                    m = r_mv([tgt[0], tgt[1], ZT], P, pitch=p2, yaw=y2, roll=0.0, gripper=robo.CLOSE, path='line')
                    if m.path is None:
                        m = r_mv([tgt[0], tgt[1], ZT], P, pitch=p2, yaw=y2, roll=0.0, gripper=robo.CLOSE, path='auto')
        st = robo.state().arm(P)
        hc = head_check(P, np.array([-math.sin(math.radians(yaw_f)), math.cos(math.radians(yaw_f))]), off)
        rsay('turned over slot', fmt(tcp(P), 4), 'p %.1f y %.1f r %.1f opening %.3f step %d head %s' % (st.pitch, st.yaw, st.roll, st.gripper, STEP[0], hc))
        if st.gripper < 0.12:
            rsay('coin lost')
            return False
        # drop height: fingertips 1.5 mm above the slot top (they sit ~4 mm off the coin's plane, over the bank's surface)
        zd = max(SLOT_Z + 0.0015 + 0.0118, SLOT_Z + 0.003 - off[2] + COIN_R)
        m = r_mv([tgt[0], tgt[1], zd - 0.001], P, pitch=110, yaw=yaw_f, roll=0.0, gripper=robo.CLOSE, path='line')
        t = tcp(P)
        rsay('drop at %s coin bottom %.4f above the slot top%s' % (fmt(t, 4), t[2] + off[2] - COIN_R - SLOT_Z, ' BLOCKED' if m.blocked else ''))
        r_grip(P, robo.OPEN, opening=0.45)
        rsay('released, step %d' % STEP[0])
        return True


    def pinch_flat2(P, c, theta, yaw, s_c=-0.005, open_to=0.45):
        """pinch_flat with the opening set before the hover (an open empty gripper may take the half-turned pose, and the
        next move then turns back: 24 actions), and the wrist camera's view of the coin at the hover correcting the aim."""
        th = math.radians(theta)
        h = np.array([-math.sin(math.radians(yaw)), math.cos(math.radians(yaw))])
        zt = TABLE_Z + 0.0126 * math.sin(th) + 0.0104 * math.cos(th)
        g = r_grip(P, robo.OPEN, opening=open_to)
        if g.opening > open_to + 0.1:
            r_grip(P, robo.CLOSE)
            r_grip(P, robo.OPEN, opening=open_to)
        xy = c - s_c * h
        m = r_mv([xy[0], xy[1], zt + 0.03], P, pitch=theta, yaw=yaw, roll=0.0, gripper=robo.KEEP, path='auto')
        if m.path is None or not m.reached:
            return None
        r = flat_find_wrist(P, c)
        if r is not None and np.hypot(*(r[0] - c)) < 0.012 and 0.022 < r[2] < 0.034 and 0.022 < r[3] < 0.034:
            c = r[0]
            xy = c - s_c * h
        r_mv([xy[0], xy[1], zt + 0.008], P, pitch=theta, yaw=yaw, roll=0.0, gripper=robo.KEEP, path='line')
        zmin = TABLE_Z + 0.002 + 0.0132 * math.sin(th) + 0.0006     # the library's fingertip check
        zc = tcp(P)[2]
        trail = []
        for _ in range(12):
            zn = max(zc - 0.0015, zmin)
            m = r_mv([xy[0], xy[1], zn - 0.0012], P, pitch=theta, yaw=yaw, roll=0.0, gripper=robo.KEEP, path='line')
            z1 = tcp(P)[2]
            trail.append('%.4f%s' % (z1, 'B' if m.blocked else ''))
            if m.path is None or m.blocked or z1 > zc - 0.0006 or zn <= zmin + 1e-6:
                break
            zc = z1
        st = robo.state().arm(P)
        Tc = np.array(st.tcp_pos, float)
        Rc = rot3(st.pitch, st.yaw, st.roll)
        g = r_grip(P, robo.CLOSE)
        rsay('pinch t%d y%d: descent %s opening %.3f width %s step %s' % (theta, yaw, ' '.join(trail[-3:]), g.opening, g.width_m, g.step))
        return g, xy, c, Tc, Rc


    def finish_repair(P, slot, near, bank, other):
        try:
            ok = flat_repair(P, slot, near, bank)
        except Exception as ex:
            say('R EXC', repr(ex)[:160])
            ok = False
        for _ in range(4):
            h = r_home('both')
            if h.reached:
                break
        r_grip(P, robo.OPEN)
        say('SUMMARY2 repair %s, still not solved; step %d;' % ('released' if ok else 'not tried / failed', STEP[0]), ' | '.join(RLOG))
    _value_getters = {
        'table_z': (lambda: TABLE_Z),
        'disc_radius': (lambda: COIN_R),
        'slot_z': (lambda: SLOT_Z),
        'grasp_z': (lambda: GRASP_Z),
        'holder_top_z': (lambda: HOLDER_TOP),
        'default_offset': (lambda: E_SAME),
        'tip_offset': (lambda: TIP),
        'recovery_log': (lambda: RLOG),
        'step_count': (lambda: STEP),
    }
    def workspace_info():
        """Return current nominal workspace geometry and live episode-local skill state."""
        return {k: g() for k, g in _value_getters.items()}
    _fn_locate_slot_receptacle = find_bank
    _fn_locate_slot_receptacle.__name__ = 'locate_slot_receptacle'
    _fn_locate_slot_receptacle.__doc__ = 'Locate the slotted receptacle body on the tabletop from the head view.'
    _fn_detect_slot = slot_from
    _fn_detect_slot.__name__ = 'detect_slot'
    _fn_detect_slot.__doc__ = 'Detect the dark elongated insertion slot from a camera view near a reference point.'
    _fn_locate_disc_head = coin_head
    _fn_locate_disc_head.__name__ = 'locate_disc_head'
    _fn_locate_disc_head.__doc__ = 'Locate a standing thin disc from the initial head image.'
    _fn_locate_disc_wrist = coin_wrist
    _fn_locate_disc_wrist.__name__ = 'locate_disc_wrist'
    _fn_locate_disc_wrist.__doc__ = "Refine a standing thin disc's pose from the wrist camera directly above (gripper yaw = disc normal)."
    _fn_locate_flat_disc_head = flat_find_head
    _fn_locate_flat_disc_head.__name__ = 'locate_flat_disc_head'
    _fn_locate_flat_disc_head.__doc__ = 'Detect a fallen thin disc lying flat on the tabletop outside the receptacle footprint.'
    _fn_pick_upright_disc = pick
    _fn_pick_upright_disc.__name__ = 'pick_upright_disc'
    _fn_pick_upright_disc.__doc__ = 'Top-grasp a standing thin disc and return its measured center offset below TCP.'
    _fn_carry_clear = carry_off
    _fn_carry_clear.__name__ = 'carry_clear'
    _fn_carry_clear.__doc__ = 'Translate a grasped thin disc cleanly 4.2 cm along its plane clear of its holder.'
    _fn_inspect_slot_above = view_slot_from_above
    _fn_inspect_slot_above.__name__ = 'inspect_slot_above'
    _fn_inspect_slot_above.__doc__ = 'Position the free arm above the slot aligned with its long axis to measure it.'
    _fn_inspect_slot_straight = view_slot_straight
    _fn_inspect_slot_straight.__name__ = 'inspect_slot_straight'
    _fn_inspect_slot_straight.__doc__ = 'Capture a straight-down wrist measurement of the slot at pitch 60.'
    _fn_insert_vertical = insert_down
    _fn_insert_vertical.__name__ = 'insert_vertical'
    _fn_insert_vertical.__doc__ = 'Align a held disc vertically over the slot, verify, lower into slot, and release in steps.'
    _fn_handover_disc = handover
    _fn_handover_disc.__name__ = 'handover_disc'
    _fn_handover_disc.__doc__ = 'Pass a held thin disc from arm A to arm B for near-side vertical insertion.'
    _fn_insert_angled = insert_tilted
    _fn_insert_angled.__name__ = 'insert_angled'
    _fn_insert_angled.__doc__ = 'Reach across to insert a held disc into a far slot at maximum reachable pitch.'
    _fn_recover_flat_disc = flat_repair
    _fn_recover_flat_disc.__name__ = 'recover_flat_disc'
    _fn_recover_flat_disc.__doc__ = 'After a failed pass, pinch a flat-lying disc across its diameter, turn upright, and re-attempt slot insertion.'
    _fn_complete_slot_recovery = finish_repair
    _fn_complete_slot_recovery.__name__ = 'complete_slot_recovery'
    _fn_complete_slot_recovery.__doc__ = 'Execute full post-drop recovery using the slot-side arm.'
    return {'queries': {'workspace_info': workspace_info, 'locate_slot_receptacle': _fn_locate_slot_receptacle, 'detect_slot': _fn_detect_slot, 'locate_disc_head': _fn_locate_disc_head, 'locate_disc_wrist': _fn_locate_disc_wrist, 'locate_flat_disc_head': _fn_locate_flat_disc_head}, 'actions': {'pick_upright_disc': _fn_pick_upright_disc, 'carry_clear': _fn_carry_clear, 'inspect_slot_above': _fn_inspect_slot_above, 'inspect_slot_straight': _fn_inspect_slot_straight, 'insert_vertical': _fn_insert_vertical, 'handover_disc': _fn_handover_disc, 'insert_angled': _fn_insert_angled, 'recover_flat_disc': _fn_recover_flat_disc, 'complete_slot_recovery': _fn_complete_slot_recovery}, 'values': _value_getters}


def _build_pronged_socket(robo, emit, inputs):
    print = emit
    SOCK_TOP = 0.7844          # top surface of the strip (slot openings)


    CH_MID_Z = 0.7785          # charger lying flat: height of its middle plane


    OUTX = (-0.0295, 0.0070, 0.0435)   # outlet centres along the strip (strip frame; switch at -x)


    BLADE_LEN = 0.0152         # prong length below the charger body


    BODY_LEN = 0.0479          # charger body length (prong base to top end)


    BODY_MID_Y = 0.024         # middle of the charger body above the prong base


    LOC_BIAS = 0.0012          # wrist locate centre lies ~1.2 mm towards the prongs


    FIT_BIAS = (0.0002, 0.0002)


    Z_HOVER = 0.86


    Z_GRASP_CH = 0.783


    STEPS = [0]


    def say(*a):
        print(*a)


    def used(r):
        try:
            STEPS[0] += int(r.steps_used)
        except Exception:
            pass
        return r


    def mv(arm, xyz, quiet=False, **kw):
        m = used(robo.move_to([float(v) for v in xyz], arm=arm, **kw))
        if not quiet and ((not m.reached) or m.blocked or m.ik_error):
            say('  mv %s %s -> reached=%s d=%.4f fin=%s blocked=%s ik=%s note=%s' % (
                arm, np.round(xyz, 4).tolist(), m.reached, m.dist_to_target_m, m.final_xyz, m.blocked,
                (m.ik_error or '')[:90], (m.note or '')[:60]))
        return m


    def grip(arm, cmd, opening=None):
        if opening is None:
            return used(robo.set_gripper(arm, cmd))
        return used(robo.set_gripper(arm, cmd, opening=opening))


    def wrist(arm):
        return 'cam_left_wrist' if arm == 'left' else 'cam_right_wrist'


    def dvec(yaw_deg):
        y = math.radians(yaw_deg)
        return np.array([-math.sin(y), math.cos(y)])


    def rot(theta_deg, v):
        c, s = math.cos(math.radians(theta_deg)), math.sin(math.radians(theta_deg))
        return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


    def tcp(arm):
        return np.array(robo.state().arm(arm).tcp_pos, float)


    def locate(prompts, camera='cam_head', want_len=None):
        best = None
        for p in prompts:
            try:
                s = robo.locate(p, camera)
            except Exception as e:
                say('  locate error', p, repr(e)[:80])
                continue
            if not s.found or s.center_xyz is None:
                continue
            if want_len is not None and s.length_m is not None and not (want_len[0] <= s.length_m <= want_len[1]):
                continue
            if best is None or (s.score or 0) > (best.score or 0):
                best = s
            if (s.score or 0) > 0.5:
                break
        return best


    def fmt(s):
        if s is None:
            return 'None'
        return '(%.4f, %.4f) top %.4f L %.3f W %.3f ax %.1f score %.2f views %d note %s' % (
            s.center_xyz[0], s.center_xyz[1], s.top_z or -1, s.length_m or -1, s.width_m or -1,
            s.long_axis_deg if s.long_axis_deg is not None else -999, s.score or 0, s.views, (s.note or '')[:40])


    CH_PROMPTS = ['the light blue charger', 'the white charger', 'the charger', 'the small light blue rectangular block']


    SO_PROMPTS = ['the white power strip', 'white power strip', 'the power strip']


    def near_yaw(a, expect):
        return min([a, a + 180.0, a - 180.0], key=lambda c: abs(wrap180(c - expect)))


    def charger_yaw(s):
        a = s.long_axis_deg
        for c in (wrap90(a - 90.0), wrap90(a)):
            if abs(c) <= 45.0:
                return c
        return wrap90(a - 90.0)


    def cam(name):
        m = robo.camera_meta(name)
        return np.array(m['intrinsic_matrix'], float), np.array(m['extrinsic_matrix'], float)


    def proj(K, E, P):
        loc = (P - E[:3, 3]) @ E[:3, :3]
        d = -loc[:, 2]
        return K[0, 0] * loc[:, 0] / d + K[0, 2], -K[1, 1] * loc[:, 1] / d + K[1, 2]


    def bilinear(img, col, row):
        c = np.clip(col - 0.5, 0, img.shape[1] - 1.001)
        r = np.clip(row - 0.5, 0, img.shape[0] - 1.001)
        c0 = np.floor(c).astype(int)
        r0 = np.floor(r).astype(int)
        fc = c - c0
        fr = r - r0
        return (img[r0, c0] * (1 - fc) * (1 - fr) + img[r0, c0 + 1] * fc * (1 - fr) +
                img[r0 + 1, c0] * (1 - fc) * fr + img[r0 + 1, c0 + 1] * fc * fr)


    def model_points():
        dark, bright = [], []
        for ox in OUTX:
            for sx, y0, y1 in ((ox - 0.006, 0.0038, 0.0090), (ox + 0.006, 0.0038, 0.0090), (ox, 0.0028, 0.0085)):
                for y in np.linspace(y0, y1, 5):
                    dark.append((sx, y))
            for bx in (ox - 0.003, ox + 0.003):
                for y in np.linspace(0.0040, 0.0090, 4):
                    bright.append((bx, y))
            for bx in (ox - 0.006, ox, ox + 0.006):
                bright.append((bx, 0.0118))
                bright.append((bx, 0.0130))
        return np.array(dark), np.array(bright)


    DARK, BRIGHT = model_points()


    def fit_slots(img, K, E, x0, y0, th0):
        def scores(xs, ys, ts):
            X, Y, Tt = np.meshgrid(xs, ys, ts, indexing='ij')
            X = X.ravel(); Y = Y.ravel(); Tt = Tt.ravel()
            c = np.cos(np.radians(Tt))[:, None]
            s = np.sin(np.radians(Tt))[:, None]

            def world(pts):
                wx = X[:, None] + c * pts[None, :, 0] - s * pts[None, :, 1]
                wy = Y[:, None] + s * pts[None, :, 0] + c * pts[None, :, 1]
                P = np.stack([wx.ravel(), wy.ravel(), np.full(wx.size, SOCK_TOP)], 1)
                cc, rr = proj(K, E, P)
                return bilinear(img, cc, rr).reshape(wx.shape)
            return X, Y, Tt, world(BRIGHT).mean(1) - world(DARK).mean(1)
        xs = x0 + np.arange(-0.003, 0.003 + 1e-9, 0.00025)
        ys = y0 + np.arange(-0.003, 0.003 + 1e-9, 0.00025)
        ts = th0 + np.arange(-1.5, 1.5 + 1e-9, 0.25)
        X, Y, Tt, S = scores(xs, ys, ts)
        i = int(np.argmax(S))
        med = float(np.median(S))
        bx, by, bt = X[i], Y[i], Tt[i]
        xs = bx + np.arange(-0.0003, 0.0003 + 1e-9, 0.00005)
        ys = by + np.arange(-0.0003, 0.0003 + 1e-9, 0.00005)
        ts = bt + np.arange(-0.3, 0.3 + 1e-9, 0.05)
        X, Y, Tt, S2 = scores(xs, ys, ts)
        j = int(np.argmax(S2))
        return float(X[j]), float(Y[j]), float(Tt[j]), float(S2[j]), med


    def measure_strip(arm, xy, expect_yaw):
        """straight-down wrist view (gripper pitch 60, yaw 0) over xy; returns (x, y, yaw) or None"""
        # opening 0.8: the exact pose is taken (a half-turned hand would move the camera), the open
        # fingers stay at the sides of the picture
        grip(arm, robo.OPEN, opening=0.8)
        m = mv(arm, [xy[0], xy[1] - 0.014, 0.887], pitch=60, yaw=0, gripper=robo.KEEP)
        if m.ik_error:
            m = mv(arm, [xy[0], xy[1] - 0.014, 0.90], pitch=60, yaw=0, gripper=robo.KEEP)
        W = locate(SO_PROMPTS, wrist(arm), want_len=(0.13, 0.18))
        say('strip from %s wrist: %s' % (arm, fmt(W)))
        if W is not None and math.hypot(W.center_xyz[0] - xy[0], W.center_xyz[1] - xy[1]) < 0.04:
            x0, y0 = W.center_xyz[0], W.center_xyz[1]
            t0 = near_yaw(W.long_axis_deg, expect_yaw)
        else:
            x0, y0, t0 = xy[0], xy[1], expect_yaw
            W = None
        img = robo.image(wrist(arm)).astype(float).mean(2)
        K, E = cam(wrist(arm))
        fx, fy, ft, fs, med = fit_slots(img, K, E, x0, y0, t0)
        say('slot fit (%.5f, %.5f) yaw %.2f score %.1f median %.1f' % (fx, fy, ft, fs, med))
        if fs > 40.0 and fs > med + 30.0:
            corr = rot(ft, FIT_BIAS)
            return fx + corr[0], fy + corr[1], ft
        if W is not None:
            return x0, y0, t0
        return None


    def grasp_charger(arm, C):
        cx, cy = C.center_xyz[0], C.center_xyz[1]
        phi = charger_yaw(C)
        # opened to 0.8 only: move_to then takes the exact yaw (no half-turned pose)
        grip(arm, robo.OPEN, opening=0.8)
        m = mv(arm, [cx, cy, Z_HOVER], pitch=90, yaw=phi, gripper=robo.KEEP)
        if m.ik_error:
            return None
        W = locate(CH_PROMPTS, wrist(arm), want_len=(0.035, 0.075))
        say('charger from wrist above:', fmt(W))
        if W is not None and math.hypot(W.center_xyz[0] - cx, W.center_xyz[1] - cy) < 0.03:
            cx, cy = W.center_xyz[0], W.center_xyz[1]
            phi = charger_yaw(W)
            mv(arm, [cx, cy, Z_HOVER], pitch=90, yaw=phi, gripper=robo.KEEP, path='line')
        mv(arm, [cx, cy, Z_GRASP_CH], pitch=90, yaw=phi, gripper=robo.KEEP, path='line')
        g = grip(arm, robo.CLOSE)
        st = robo.state().arm(arm)
        say('charger grasp at (%.4f, %.4f, %.4f) yaw %.1f (phi %.1f): holding %s width %s' % (
            st.tcp_pos[0], st.tcp_pos[1], st.tcp_pos[2], st.yaw, phi, g.holding, g.width_m))
        if not g.holding or g.width_m is None or not (0.034 <= g.width_m <= 0.050):
            grip(arm, robo.OPEN)
            mv(arm, [cx, cy, Z_HOVER], gripper=robo.OPEN, path='line')
            return None
        info = {
            'z_off': st.tcp_pos[2] - CH_MID_Z,
            'flipped': abs(wrap180(st.yaw - phi)) > 90.0,
            'y_g': BODY_MID_Y - LOC_BIAS,
        }
        mv(arm, [cx, cy, 0.86], gripper=robo.CLOSE, path='line')
        return info


    def probe_down(arm, p, zt, th, roll, depth=0.0045):
        """lower in 1 mm steps from just above the touch height zt to zt - depth.
        returns (None, z) when it got there (prongs in), (zr, z) with zr the height where it stopped."""
        zc = zt + 0.0015
        zr = tcp(arm)[2]
        while zc >= zt - depth - 1e-6:
            mv(arm, [p[0], p[1], zc], quiet=True, pitch=0, yaw=th, roll=roll, gripper=robo.CLOSE, path='line')
            zr = tcp(arm)[2]
            if zr > zc + 0.001:
                return zr, zr
            zc -= 0.001
        return None, zr


    def insert(arm, info, B, th):
        roll = 180.0 if info['flipped'] else 0.0
        d = dvec(th)
        ax = np.array([math.cos(math.radians(th)), math.sin(math.radians(th))])
        tgt = np.array(B) - info['z_off'] * d
        z_touch = SOCK_TOP + info['y_g'] + BLADE_LEN
        say('insert: outlet (%.4f, %.4f) th %.2f tcp target (%.4f, %.4f) z_touch %.4f roll %.0f' % (
            B[0], B[1], th, tgt[0], tgt[1], z_touch, roll))
        st = tcp(arm)
        mid = (st[:2] + tgt) / 2.0
        mv(arm, [mid[0], mid[1], 0.90], pitch=45, yaw=th, roll=roll, gripper=robo.CLOSE, path='auto')
        m = mv(arm, [tgt[0], tgt[1], z_touch + 0.03], pitch=0, yaw=th, roll=roll, gripper=robo.CLOSE, path='auto')
        if m.ik_error:
            return None
        mv(arm, [tgt[0], tgt[1], z_touch + 0.006], pitch=0, yaw=th, roll=roll, gripper=robo.CLOSE, path='line')
        offs = [(0.0, 0.0), (0.3, 0.0), (-0.3, 0.0), (0.6, 0.0), (-0.6, 0.0), (0.9, 0.0), (-0.9, 0.0),
                (0.0, 0.7), (0.0, -0.7), (1.2, 0.0), (-1.2, 0.0), (0.3, 0.7), (-0.3, 0.7), (0.3, -0.7),
                (-0.3, -0.7), (1.5, 0.0), (-1.5, 0.0), (0.6, 0.7), (-0.6, 0.7), (0.6, -0.7), (-0.6, -0.7),
                (1.8, 0.0), (-1.8, 0.0), (2.2, 0.0), (-2.2, 0.0)]
        for k, (u, v) in enumerate(offs):
            if STEPS[0] > 500:
                break
            p = tgt + (u * 0.001) * ax + (v * 0.001) * d
            mv(arm, [p[0], p[1], z_touch + 0.0025], quiet=True, pitch=0, yaw=th, roll=roll, gripper=robo.CLOSE, path='line')
            stall, zr = probe_down(arm, p, z_touch, th, roll)
            if stall is None:
                say('  probe %d (u %.1f, v %.1f mm): prongs in, tcp z %.4f (touch %.4f)' % (k, u, v, zr, z_touch))
                return p, z_touch
            say('  probe %d (u %.1f, v %.1f mm): touched at %.4f (touch was %.4f)' % (k, u, v, stall, z_touch))
            z_touch = stall
        return None


    def seat(arm, info, p, z_touch, th, B):
        roll = 180.0 if info['flipped'] else 0.0
        # push further in while holding (it may slip in the fingers; the press below finishes it)
        zgoal = z_touch - BLADE_LEN + 0.002
        for zc in np.arange(z_touch - 0.006, zgoal - 1e-6, -0.002):
            mv(arm, [p[0], p[1], zc], quiet=True, pitch=0, yaw=th, roll=roll, gripper=robo.CLOSE, path='line')
            zr = tcp(arm)[2]
            if zr > zc + 0.0015:
                break
        zr = tcp(arm)[2]
        say('  held push: tcp z %.4f (prongs fully in at about %.4f)' % (zr, z_touch - BLADE_LEN))
        grip(arm, robo.OPEN)
        st = tcp(arm)
        mv(arm, [st[0], st[1], st[2] + 0.06], pitch=0, yaw=th, roll=roll, gripper=robo.OPEN, path='line')
        # press the charger's top down with the closed fingers, pointing straight down
        grip(arm, robo.CLOSE)
        top_full = SOCK_TOP + BODY_LEN
        m = mv(arm, [B[0], B[1], top_full + 0.013 + 0.03], pitch=90, yaw=th, gripper=robo.CLOSE, path='auto')
        if m.ik_error:
            say('  press pose unreachable')
            return
        mv(arm, [B[0], B[1], top_full + 0.013 + 0.008], pitch=90, yaw=th, gripper=robo.CLOSE, path='line')
        m = mv(arm, [B[0], B[1], top_full + 0.013 - 0.004], quiet=True, pitch=90, yaw=th, gripper=robo.CLOSE, path='line')
        zr = tcp(arm)[2]
        say('  press: tcp z %.4f (fingertips on a seated charger at %.4f)' % (zr, top_full + 0.013))
        mv(arm, [B[0], B[1], top_full + 0.013 + 0.04], pitch=90, yaw=th, gripper=robo.CLOSE, path='line')
    _value_getters = {
        'socket_top_z': (lambda: SOCK_TOP),
        'plug_mid_z': (lambda: CH_MID_Z),
        'plug_mid_y': (lambda: BODY_MID_Y),
        'grasp_z': (lambda: Z_GRASP_CH),
        'hover_z': (lambda: Z_HOVER),
        'outer_x': (lambda: OUTX),
        'body_length': (lambda: BODY_LEN),
        'prong_length': (lambda: BLADE_LEN),
        'locate_bias': (lambda: LOC_BIAS),
        'fit_bias': (lambda: FIT_BIAS),
        'plug_prompts': (lambda: CH_PROMPTS),
        'socket_prompts': (lambda: SO_PROMPTS),
        'dark_thresh': (lambda: DARK),
        'bright_thresh': (lambda: BRIGHT),
        'step_count': (lambda: STEPS),
    }
    def workspace_info():
        """Return current nominal workspace geometry and live episode-local skill state."""
        return {k: g() for k, g in _value_getters.items()}
    _fn_locate_component = locate
    _fn_locate_component.__name__ = 'locate_component'
    _fn_locate_component.__doc__ = 'Locate a plug or socket strip using semantic prompts and length filtering.'
    _fn_fit_socket_slots = fit_slots
    _fn_fit_socket_slots.__name__ = 'fit_socket_slots'
    _fn_fit_socket_slots.__doc__ = 'Fit outlet slot center and heading inside a wrist view of the socket strip.'
    _fn_estimate_plug_yaw = charger_yaw
    _fn_estimate_plug_yaw.__name__ = 'estimate_plug_yaw'
    _fn_estimate_plug_yaw.__doc__ = 'Extract plug body heading yaw from a semantic detection.'
    _fn_measure_socket_strip = measure_strip
    _fn_measure_socket_strip.__name__ = 'measure_socket_strip'
    _fn_measure_socket_strip.__doc__ = 'Capture a straight-down wrist view over xy and return fitted socket (x, y, yaw).'
    _fn_grasp_plug = grasp_charger
    _fn_grasp_plug.__name__ = 'grasp_plug'
    _fn_grasp_plug.__doc__ = 'Grasp the detected plug body cleanly across its housing (pass full detection C).'
    _fn_insert_plug = insert
    _fn_insert_plug.__name__ = 'insert_plug'
    _fn_insert_plug.__doc__ = 'Align held plug prongs over socket B at heading th and descend into contact.'
    _fn_seat_plug = seat
    _fn_seat_plug.__name__ = 'seat_plug'
    _fn_seat_plug.__doc__ = 'Apply final seated push to fully engage prongs into the socket.'
    return {'queries': {'workspace_info': workspace_info, 'locate_component': _fn_locate_component, 'fit_socket_slots': _fn_fit_socket_slots, 'estimate_plug_yaw': _fn_estimate_plug_yaw}, 'actions': {'measure_socket_strip': _fn_measure_socket_strip, 'grasp_plug': _fn_grasp_plug, 'insert_plug': _fn_insert_plug, 'seat_plug': _fn_seat_plug}, 'values': _value_getters}


def _build_keyed_slot(robo, emit, inputs):
    print = emit
    SLOT_TOP = 0.820


    HOME_O_Z = 0.765 + 0.0775        # key origin (bow centre) height when fully inserted


    HOLE_X = -0.002                  # key axis in the slot frame (round part of the keyhole)


    KH_CENTROID_X = 0.00247          # keyhole outline centroid in the slot frame


    steps_used = [0]


    def rad(d):
        return math.radians(d)


    def Rz(a):
        c, s = math.cos(a), math.sin(a)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


    def Ry(a):
        c, s = math.cos(a), math.sin(a)
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


    def Rx(a):
        c, s = math.cos(a), math.sin(a)
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


    def ori(p, y, r):
        return Rz(rad(90 + y)) @ Ry(rad(p)) @ Rx(rad(r))


    def wrap(d):
        return (d + 180.0) % 360.0 - 180.0


    def angles(R):
        point = R[:, 0]
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, -point[2]))))
        if math.hypot(point[0], point[1]) < math.sin(rad(1.0)):
            jaw = R[:, 1]
            return pitch, wrap(math.degrees(math.atan2(-jaw[1], -jaw[0]))), 0.0
        yaw = math.degrees(math.atan2(point[1], point[0])) - 90.0
        rest = ori(pitch, yaw, 0.0).T @ R
        return pitch, wrap(yaw), wrap(math.degrees(math.atan2(rest[2, 1], rest[1, 1])))


    def qmat(q):
        w, x, y, z = q
        n = math.sqrt(w * w + x * x + y * y + z * z)
        w, x, y, z = w / n, x / n, y / n, z / n
        return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


    def arm_frame(arm):
        a = robo.state().arm(arm)
        return np.array(a.tcp_pos, float), qmat(a.eef_quat)


    def ang2(v):
        return math.degrees(math.atan2(v[1], v[0]))


    def f3(v):
        return '(%s)' % ', '.join('%.4f' % x for x in v)


    def move(arm, xyz, grip=0, pitch=None, yaw=None, roll=None, path='auto', tag=''):
        m = robo.move_to([float(v) for v in xyz], arm=arm, gripper=grip, pitch=pitch, yaw=yaw, roll=roll, path=path)
        steps_used[0] += m.steps_used
        if not m.reached or m.blocked or m.ik_error:
            print('  MOVE %s %s: reached=%s d=%.4f oerr=%.1f blocked=%s ik=%s note=%s final=%s' % (
                tag, arm, m.reached, m.dist_to_target_m, m.orientation_error_deg, m.blocked, m.ik_error, m.note, f3(m.final_xyz)))
        return m


    def grip(arm, cmd, opening=None, tag=''):
        g = robo.set_gripper(arm, cmd, opening=opening) if opening is not None else robo.set_gripper(arm, cmd)
        steps_used[0] += g.steps_used
        print('  GRIP %s %s: open=%.3f holding=%s width=%s step=%s' % (tag, arm, g.opening, g.holding, g.width_m, g.step))
        return g


    def find(prompts, camera='cam_head', ok=None):
        best = None
        for p in prompts:
            try:
                s = robo.locate(p, camera=camera)
            except Exception as e:  # noqa: BLE001
                print('  locate error', p, e)
                continue
            if not s.found or s.center_xyz is None:
                continue
            if ok is not None and not ok(s):
                print('  reject %s %s: c=%s len=%s wid=%s sc=%.2f' % (camera, p, s.center_xyz, s.length_m, s.width_m, s.score or 0))
                continue
            if best is None or (s.score or 0) > (best[1].score or 0):
                best = (p, s)
            if (s.score or 0) > 0.6:
                break
        return best


    def plane_points(cam, z):
        meta = robo.camera_meta(cam)
        K = np.array(meta['intrinsic_matrix'], float)
        E = np.array(meta['extrinsic_matrix'], float)
        rows, cols = np.mgrid[0:480, 0:640]
        d = np.stack([(cols - K[0, 2]) / K[0, 0], -(rows - K[1, 2]) / K[1, 1], -np.ones(rows.shape)], -1) @ E[:3, :3].T
        t = (z - E[2, 3]) / d[..., 2]
        return E[0, 3] + t * d[..., 0], E[1, 3] + t * d[..., 1], t


    def keyhole(cam, sx, sy):
        """Find the dark keyhole on the slot's top in a camera image; returns (origin_xy, u) or None."""
        img = robo.image(cam).astype(np.float32)
        gray = img.mean(2)
        X, Y, t = plane_points(cam, SLOT_TOP)
        roi = (t > 0) & (np.hypot(X - sx, Y - sy) < 0.03)
        if roi.sum() < 200:
            print('  keyhole: roi too small', roi.sum())
            return None
        med = float(np.median(gray[roi]))
        best = None
        for frac in (0.45, 0.35, 0.55):
            dark = (roi & (gray < frac * med)).astype(np.uint8)
            n, lab, stats, cen = cv2.connectedComponentsWithStats(dark, connectivity=8)
            for k in range(1, n):
                if stats[k, cv2.CC_STAT_AREA] < 40:
                    continue
                m = lab == k
                px, py = X[m], Y[m]
                cx, cy = float(px.mean()), float(py.mean())
                if math.hypot(cx - sx, cy - sy) > 0.02:
                    continue
                cov = np.cov(np.stack([px - cx, py - cy]))
                ev, evec = np.linalg.eigh(cov)
                u = evec[:, 1]
                if u[0] < 0:
                    u = -u
                n_ = np.array([-u[1], u[0]])
                s = (px - cx) * u[0] + (py - cy) * u[1]
                w = (px - cx) * n_[0] + (py - cy) * n_[1]
                length = float(s.max() - s.min())
                width = float(w.max() - w.min())
                score = abs(length - 0.0184) + abs(width - 0.0088)
                # asymmetry: the round end (wider) should be at -u
                neg = np.abs(w[s < -0.003]).max() if (s < -0.003).any() else 0
                pos = np.abs(w[s > 0.003]).max() if (s > 0.003).any() else 0
                cand = (score, frac, cx, cy, u, length, width, neg, pos, int(m.sum()))
                if best is None or cand[0] < best[0]:
                    best = cand
            if best is not None and best[0] < 0.006:
                break
        if best is None:
            print('  keyhole: none found (med %.0f)' % med)
            return None
        score, frac, cx, cy, u, length, width, neg, pos, npx = best
        print('  keyhole: c=(%.4f,%.4f) ang=%.1f len=%.1fmm wid=%.1fmm round/narrow=%.1f/%.1fmm px=%d frac=%.2f med=%.0f' % (
            cx, cy, ang2(u), length * 1e3, width * 1e3, neg * 1e3, pos * 1e3, npx, frac, med))
        if length < 0.010 or length > 0.030 or width < 0.004 or width > 0.016:
            print('  keyhole: implausible size')
            return None
        o = np.array([cx, cy]) - KH_CENTROID_X * u
        return o, u


    def key_measure(cam, c_est, zplane=0.774):
        """Own measurement of a key lying flat: bright, unsaturated pixels near c_est, back-projected
        to the key's top plane.  Returns (bow_centre_xy, L) with L from the bow to the tip, or None."""
        img = robo.image(cam).astype(np.float32)
        mx, mn = img.max(2), img.min(2)
        sat = (mx - mn) / np.maximum(mx, 1.0)
        X, Y, t = plane_points(cam, zplane)
        near = (t > 0) & (np.hypot(X - c_est[0], Y - c_est[1]) < 0.045)
        if near.sum() < 50:
            return None
        vals = mx[near]
        for thr_s, thr_v in ((0.22, 0.0), (0.30, 0.0), (0.15, 0.0)):
            vmin = max(90.0, float(np.percentile(vals, 50)) * 1.15)
            m = (near & (sat < thr_s) & (mx > vmin)).astype(np.uint8)
            n, lab, stats, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
            if n < 2:
                continue
            k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            sel = lab == k
            px, py = X[sel], Y[sel]
            if len(px) < 40:
                continue
            cx, cy = px.mean(), py.mean()
            ev, evec = np.linalg.eigh(np.cov(np.stack([px - cx, py - cy])))
            u = evec[:, 1]
            s = (px - cx) * u[0] + (py - cy) * u[1]
            w = (px - cx) * -u[1] + (py - cy) * u[0]
            length = s.max() - s.min()
            lo, hi = s < s.min() + 0.012, s > s.max() - 0.012
            spread_lo = w[lo].max() - w[lo].min() if lo.any() else 0
            spread_hi = w[hi].max() - w[hi].min() if hi.any() else 0
            if spread_hi > spread_lo:            # make -u the bow end
                u, s, w = -u, -s, -w
                spread_lo, spread_hi = spread_hi, spread_lo
            smin, smax = s.min(), s.max()
            bsel = s < smin + 0.0194
            wb = 0.5 * (w[bsel].max() + w[bsel].min())
            bow = np.array([cx, cy]) + (smin + 0.0097) * u + wb * np.array([-u[1], u[0]])
            tsel = s > smax - 0.003
            wt = float(np.mean(w[tsel]))
            tip = np.array([cx, cy]) + smax * u + wt * np.array([-u[1], u[0]])
            L = tip - bow
            dist = float(np.linalg.norm(L))
            L = np.array([L[0], L[1], 0.0]) / max(dist, 1e-6)
            print('  keymask %s: px=%d len=%.1fmm bow/tip spread %.1f/%.1fmm bow=(%.4f,%.4f) tip-bow %.1fmm L=%.1f thr %.2f/%.0f' % (
                cam, len(px), length * 1e3, spread_lo * 1e3, spread_hi * 1e3, bow[0], bow[1], dist * 1e3, ang2(L), thr_s, vmin))
            if 0.040 < length < 0.075 and 0.042 < dist < 0.062 and spread_lo > 0.012:
                return bow, L
        return None


    def key_estimate(cam, c_head, L_head):
        """Bow centre (xy) and L of the key from a wrist camera above it."""
        bow, L = None, None
        r = key_measure(cam, c_head)
        kw = find(KEY_P, camera=cam, ok=lambda s: 0.04 < (s.length_m or 0) < 0.08 and 0.008 < (s.width_m or 0) < 0.035
                  and math.hypot(s.center_xyz[0] - c_head[0], s.center_xyz[1] - c_head[1]) < 0.035)
        if kw is not None:
            s = kw[1]
            la = rad(s.long_axis_deg)
            Lw = np.array([math.cos(la), math.sin(la), 0.0])
            if Lw @ L_head < 0:
                Lw = -Lw
            tw = np.array([Lw[1], -Lw[0], 0.0])
            bow_w = np.array(s.center_xyz[:2]) - 0.0215 * Lw[:2] - 0.0014 * tw[:2]
            print('  locate %s: c=%s len %.4f wid %.4f ax %.1f -> bow (%.4f,%.4f) L %.1f' % (
                cam, f3(s.center_xyz), s.length_m, s.width_m, s.long_axis_deg, bow_w[0], bow_w[1], ang2(Lw)))
            bow, L = bow_w, Lw
        if r is not None:
            bm, Lm = r
            if Lm @ L_head < 0.5:
                print('  keymask direction disagrees, ignored')
            else:
                if bow is not None and np.linalg.norm(bm - bow) > 0.008:
                    print('  keymask and locate disagree by %.1f mm, using keymask' % (np.linalg.norm(bm - bow) * 1e3))
                bow, L = bm, Lm
        return bow, L


    def proj_pts(meta, P3):
        K = np.array(meta['intrinsic_matrix'], float)
        E = np.array(meta['extrinsic_matrix'], float)
        q = (np.asarray(P3, float) - E[:3, 3]) @ E[:3, :3]
        zc = -q[..., 2]
        depth = np.maximum(zc, 0.02)
        return K[1, 2] - K[1, 1] * q[..., 1] / depth, K[0, 2] + K[0, 0] * q[..., 0] / depth, zc


    def wrist_camera(arm):
        return {'left': 'cam_left_wrist', 'right': 'cam_right_wrist'}[arm]


    def hang_fit(arm, o_off):
        """Fit a directed blade from colour contrast in both views. Return (tilt_b, tilt_c, score, tip)."""
        tcp, R = arm_frame(arm)
        piv = tcp + o_off * R[:, 0]
        phi, lean = np.deg2rad(np.meshgrid(np.arange(-15, 106, 3), np.arange(-12, 13, 3))).reshape(2, -1)
        rays = np.stack([np.cos(lean) * np.cos(phi), np.sin(lean), np.cos(lean) * np.sin(phi)], axis=1) @ R.T
        points = piv + np.linspace(0.020, 0.050, 16)[None, :, None] * rays[:, None, :]

        def contrast(cam):
            img = robo.image(cam).astype(np.float32)
            hi, lo = img.max(2), img.min(2)
            white = (hi / 255.0) * np.clip(1.0 - (hi - lo) / np.maximum(hi, 1.0) / 0.35, 0.0, 1.0)
            meta = robo.camera_meta(cam)
            r, c, depth = proj_pts(meta, points)
            dr, dc = r[:, -1] - r[:, 0], c[:, -1] - c[:, 0]
            length = np.hypot(dr, dc)
            scale = np.clip(0.006 * meta['intrinsic_matrix'][0][0] / np.maximum(depth, 0.02), 2.0, 60.0)
            scale /= np.maximum(length[:, None], 1.0)
            sr, sc = dc[:, None] * scale, -dr[:, None] * scale
            rows, cols = np.stack((r, r + sr, r - sr), axis=-1), np.stack((c, c + sc, c - sc), axis=-1)
            inside = (rows >= 1) & (rows < img.shape[0] - 1) & (cols >= 1) & (cols < img.shape[1] - 1)
            valid = (length[:, None] > 8.0) & (depth > 0.02) & inside.all(axis=-1)
            samples = np.zeros(rows.shape)
            samples[valid] = white[rows[valid].astype(int), cols[valid].astype(int)]
            ridge = samples[..., 0] - np.maximum(samples[..., 1], samples[..., 2])
            count = valid.sum(axis=1)
            return np.divide(ridge.sum(axis=1), count, out=np.zeros(len(rays)), where=count >= 6)

        head, wrist = contrast('cam_head'), contrast(wrist_camera(arm))
        supported = (head >= 0.12) & (wrist >= 0.12)
        if not supported.any():
            return None
        score = (head + wrist) / 2
        i = int(np.argmax(np.where(supported, score, -1)))
        dv = rays[i]
        yaw = rad(angles(R)[1] + 90.0)
        across = np.array([math.cos(yaw), math.sin(yaw)])
        jaw = np.array([-across[1], across[0]])
        bh = math.degrees(math.atan2(dv[:2] @ across, -dv[2]))
        bc = math.degrees(math.atan2(dv[:2] @ jaw, -dv[2]))
        sc = float(score[i])
        tip = piv + 0.0524 * dv
        print('  hang fit: tilt_b %d tilt_c %d score %.2f tip-tcp %s' % (bh, bc, sc, f3(tip - tcp)))
        return bh, bc, sc, tip


    def plumb_key(arm, o_off):
        down = np.array([0.0, 0.0, -1.0])
        tcp, R = arm_frame(arm)
        pitch, yaw, roll = angles(R)
        if pitch > 70.0:
            m = move(arm, tcp, grip=robo.CLOSE, pitch=45.0, yaw=yaw, roll=roll, path='line', tag='view blade')
            if not m.reached:
                return None
        fit = hang_fit(arm, o_off)
        for attempt in range(3):
            if fit is None:
                return None
            tcp, R = arm_frame(arm)
            bow = o_off * R[:, 0]
            tip = fit[3] - tcp
            blade = tip - bow
            blade /= np.linalg.norm(blade)
            dot = float(blade @ down)
            if dot >= math.cos(rad(6.0)):
                return angles(R), tip, bow
            if attempt == 2:
                return None
            axis = np.cross(blade, down)
            sine = float(np.linalg.norm(axis))
            if sine > 1e-6:
                axis /= sine
            else:
                axis = R[:, 1] - (R[:, 1] @ blade) * blade
                axis /= np.linalg.norm(axis)
            x, y, z = axis
            K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
            pitch, yaw, roll = angles((np.eye(3) + sine * K + (1.0 - dot) * (K @ K)) @ R)
            m = move(arm, tcp, grip=robo.CLOSE, pitch=pitch, yaw=yaw, roll=roll, path='line', tag='plumb')
            if not m.reached:
                return None
            fit = hang_fit(arm, o_off)


    KEY_P = ['silver key', 'white key', 'the silver key', 'small metal key']


    def insert_one(key0, slot0, arm, receiver_arm):
        A, B = arm, receiver_arm
        sgn = 1.0 if B == 'right' else -1.0
        print('A (key) =', A, ' B (slot) =', B)
        sx, sy = slot0.center_xyz[0], slot0.center_xyz[1]

        # ------------------------------------------------------------------ 2. B looks at the keyhole from above
        kh = None
        for dy, zz in ((0.045, 0.93), (0.03, 0.90)):
            m = move(B, [sx, sy + dy, zz], grip=robo.OPEN, pitch=90, yaw=0, path='auto', tag='B view')
            if m.reached or m.dist_to_target_m < 0.02:
                kh = keyhole(wrist_camera(B), sx, sy)
                if kh is not None:
                    break
        if kh is None:
            slot_o, slot_u = np.array([sx, sy]), np.array([1.0, 0.0])
            print('keyhole NOT found')
        else:
            slot_o, slot_u = kh
        slot_n = np.array([-slot_u[1], slot_u[0]])
        phi_s = ang2(slot_u)
        target_xy = slot_o + HOLE_X * slot_u
        print('slot origin %s yaw %.1f' % (f3(slot_o), phi_s))
        move(B, [sgn * 0.30, -0.20, 0.95], grip=robo.OPEN, pitch=0, yaw=0, roll=0, path='auto', tag='B park')

        # ------------------------------------------------------------------ 3. A grips the bow, lifts it, carries the key towards B
        c = np.array(key0.center_xyz, float)
        la = rad(key0.long_axis_deg or 90.0)
        L = np.array([math.cos(la), math.sin(la), 0.0])
        if L[1] < 0:
            L = -L
        t = np.array([L[1], -L[0], 0.0])
        move(A, [c[0], c[1], 0.86], grip=robo.OPEN, pitch=90, yaw=wrap(ang2(t)), path='auto', tag='A above')
        bow, L2 = key_estimate(wrist_camera(A), c, L)
        if bow is None:
            bow = c[:2] - 0.0215 * L[:2] - 0.0014 * t[:2]
        else:
            L = L2
        t = np.array([L[1], -L[0], 0.0])
        yawA = wrap(ang2(t))
        move(A, [bow[0], bow[1], 0.84], grip=robo.OPEN, pitch=90, yaw=yawA, path='auto', tag='A over bow')
        move(A, [bow[0], bow[1], 0.80], pitch=90, yaw=yawA, path='line', tag='A down1')
        move(A, [bow[0], bow[1], 0.780], pitch=90, yaw=yawA, path='line', tag='A down2')
        g = grip(A, robo.CLOSE, tag='A grasp')
        if not g.holding or g.width_m < 0.012:
            grip(A, robo.OPEN)
            move(A, [bow[0], bow[1], 0.86], pitch=90, yaw=yawA, path='line', tag='A up retry')
            b2, L2 = key_estimate(wrist_camera(A), np.array([bow[0], bow[1], 0.77]) + 0.0215 * L, L)
            if b2 is not None:
                bow, L = b2, L2
                t = np.array([L[1], -L[0], 0.0])
                yawA = wrap(ang2(t))
            move(A, [bow[0], bow[1], 0.80], pitch=90, yaw=yawA, path='line', tag='A down1b')
            move(A, [bow[0], bow[1], 0.7798], pitch=90, yaw=yawA, path='line', tag='A down2b')
            g = grip(A, robo.CLOSE, tag='A grasp2')
        tcpA, RA = arm_frame(A)
        P = np.array([-0.035 * sgn, float(np.clip(tcpA[1], -0.21, -0.13))])
        move(A, [tcpA[0], tcpA[1], 0.84], grip=robo.CLOSE, path='line', tag='A lift')     # key 6 cm up
        move(A, [P[0], P[1], 0.84], grip=robo.CLOSE, path='line', tag='A carry')
        move(A, [P[0], P[1], 0.79], grip=robo.CLOSE, path='line', tag='A lower')
        move(A, [P[0], P[1], 0.781], grip=robo.CLOSE, path='line', tag='A lower2')
        grip(A, robo.OPEN, tag='A release')
        move(A, [P[0], P[1], 0.86], grip=robo.OPEN, path='line', tag='A up')
        hA = robo.home(A)
        steps_used[0] += hA.steps_used
        print('A home', hA.reached, 'step', steps_used[0])

        # ------------------------------------------------------------------ 4. B picks the key up by its bow and lets it swing down
        cP = np.array([P[0], P[1], 0.77]) + 0.0215 * L
        move(B, [cP[0], cP[1], 0.86], grip=robo.OPEN, pitch=90, yaw=wrap(ang2(t)), path='auto', tag='B above key')
        bowB, LB = key_estimate(wrist_camera(B), cP, L)
        if bowB is None:
            bowB, LB = np.array(P), L
        L = LB
        t = np.array([L[1], -L[0], 0.0])
        yawB = wrap(ang2(t))
        print('B: bow (%.4f,%.4f) L %.1f yawB %.1f' % (bowB[0], bowB[1], ang2(L), yawB))
        grip(B, robo.OPEN, opening=0.45, tag='B part open')
        move(B, [bowB[0], bowB[1], 0.84], pitch=90, yaw=yawB, path='auto', tag='B over bow')
        move(B, [bowB[0], bowB[1], 0.80], pitch=90, yaw=yawB, path='line', tag='B down1')
        move(B, [bowB[0], bowB[1], 0.780], pitch=90, yaw=yawB, path='line', tag='B down2')
        gB = grip(B, robo.CLOSE, tag='B grasp')
        if not gB.holding or gB.width_m < 0.012:
            grip(B, robo.OPEN, opening=0.45)
            move(B, [bowB[0], bowB[1], 0.7798], pitch=90, yaw=yawB, path='line', tag='B down2b')
            gB = grip(B, robo.CLOSE, tag='B grasp2')
        tcpB, RB = arm_frame(B)
        move(B, [tcpB[0], tcpB[1], 0.82], grip=robo.CLOSE, path='line', tag='B lift1')
        move(B, [tcpB[0], tcpB[1], 0.90], grip=robo.CLOSE, path='line', tag='B lift2')
        O_OFF = 0.0082
        fit = None
        for dop in (0.004, 0.008, 0.012):
            opening = min(1.0, robo.state().arm(B).gripper + dop)
            grip(B, robo.OPEN, opening=opening, tag='B lighten')
            grip(B, robo.OPEN, opening=opening, tag='B wait')
            gl = grip(B, robo.CLOSE, tag='B lock')
            fit = hang_fit(B, O_OFF)
            if not gl.holding:
                print('  key lost')
                return {'final_state': robo.state(), 'steps_used': steps_used[0]}
            if fit is not None and max(abs(fit[0]), abs(fit[1])) < 25:
                break
        print('step after hang', steps_used[0])

        # ------------------------------------------------------------------ 5. over the keyhole, teeth along the slot's +x, tip onto the hole
        yaw_now = angles(arm_frame(B)[1])[1]
        yaw_ins = wrap(yaw_now + wrap(phi_s - ang2(t)))
        print('teeth %.1f slot %.1f: yaw %.1f -> %.1f' % (ang2(t), phi_s, yaw_now, yaw_ins))
        move(B, [target_xy[0], target_xy[1], 0.93], grip=robo.CLOSE, pitch=90, yaw=yaw_now, path='auto', tag='B over slot')
        m = move(B, [target_xy[0], target_xy[1], 0.93], grip=robo.CLOSE, pitch=90, yaw=yaw_ins, path='line', tag='B turn to slot')
        if not m.reached:
            for yy in (yaw_ins + 360.0, yaw_ins - 360.0):
                m = move(B, [target_xy[0], target_xy[1], 0.93], grip=robo.CLOSE, pitch=90, yaw=yy, path='auto', tag='B turn alt')
                if m.reached:
                    yaw_ins = yy
                    break


        offs = [(0, 0, 0), (0, -0.0015, 0), (0, 0.0015, 0), (0, 0, -3), (0, 0, 3), (-0.0015, 0, 0), (0.0015, 0, 0)]
        failed_yaws = set()
        for i, (ds, dn, dyaw) in enumerate(offs):
            if steps_used[0] > 255:
                break
            if dyaw in failed_yaws:
                continue
            yw = yaw_ins + dyaw
            xy = target_xy + ds * slot_u + dn * slot_n
            tcp, _ = arm_frame(B)
            if tcp[2] < 0.90:
                m = move(B, [tcp[0], tcp[1], 0.90], grip=robo.CLOSE, path='line', tag='up')
                if m.final_xyz[2] < 0.895:
                    break
            tcp, _ = arm_frame(B)
            m = move(B, tcp, grip=robo.CLOSE, pitch=90, yaw=yw, roll=0, path='line', tag='aim')
            pose = plumb_key(B, O_OFF) if m.reached else None
            if pose is None:
                failed_yaws.add(dyaw)
                continue
            (pitch, yaw, roll), rel, bow = pose
            tx, ty = xy - rel[:2]
            z_pre = SLOT_TOP + 0.006 - rel[2]
            z_home = HOME_O_Z - bow[2]
            m = move(B, [tx, ty, z_pre], grip=robo.CLOSE, pitch=pitch, yaw=yaw, roll=roll, path='line', tag='pre')
            if not m.reached:
                continue
            for f in (0.35, 0.7, 1.0):
                z = z_pre * (1 - f) + (z_home - 0.002) * f
                m = move(B, [tx, ty, z], grip=robo.CLOSE, pitch=pitch, yaw=yaw, roll=roll, path='line', tag='in %.2f' % f)
            z = m.final_xyz[2]
            print('try %d: tcp z %.4f (home %.4f) step %d' % (i, z, z_home, steps_used[0]))
            if z - z_home > 0.003:
                continue

            def turn(dyw):
                txy = xy - (Rz(rad(dyw)) @ rel)[:2]
                return move(B, [*txy, z_home - 0.001], grip=robo.CLOSE, pitch=pitch, yaw=yaw + dyw, roll=roll, path='line', tag='turn')

            for dyw in (*range(-8, -62, -8), -62.0):
                if not turn(dyw).reached:
                    break
            dyw = wrap(angles(arm_frame(B)[1])[1] - yaw)
            for d in np.linspace(dyw, 0.0, math.ceil(abs(dyw) / 8.0) + 1)[1:]:
                if not turn(d).reached:
                    break
        print('end: step', steps_used[0], 'B gripper %.3f' % robo.state().arm(B).gripper)
        return {'final_state': robo.state(), 'steps_used': steps_used[0]}
    _value_getters = {
        'slot_top_z': (lambda: SLOT_TOP),
        'blade_params': (lambda: KEY_P),
        'home_z': (lambda: HOME_O_Z),
        'hole_x': (lambda: HOLE_X),
        'slot_centroid_x': (lambda: KH_CENTROID_X),
        'step_count': (lambda: steps_used),
    }
    def workspace_info():
        """Return current nominal workspace geometry and live episode-local skill state."""
        return {k: g() for k, g in _value_getters.items()}
    _fn_detect_keyhole = keyhole
    _fn_detect_keyhole.__name__ = 'detect_keyhole'
    _fn_detect_keyhole.__doc__ = 'Detect the dark keyhole center and axis direction on the lock face.'
    _fn_measure_flat_blade = key_measure
    _fn_measure_flat_blade.__name__ = 'measure_flat_blade'
    _fn_measure_flat_blade.__doc__ = 'Measure a flat-lying keyed blade from bright pixel contrast. Returns (bow_center_xy, L) or None.'
    _fn_estimate_blade_wrist = key_estimate
    _fn_estimate_blade_wrist.__name__ = 'estimate_blade_wrist'
    _fn_estimate_blade_wrist.__doc__ = 'Estimate blade bow center and length from an overhead wrist view.'
    _fn_fit_hanging_blade = hang_fit
    _fn_fit_hanging_blade.__name__ = 'fit_hanging_blade'
    _fn_fit_hanging_blade.__doc__ = 'Estimate hanging blade tilt angles from dual-view color contrast.'
    _fn_align_and_insert_blade = insert_one
    _fn_align_and_insert_blade.__name__ = 'align_and_insert_blade'
    _fn_align_and_insert_blade.__doc__ = 'Grasp the keyed blade, calibrate hang tilt, align with keyhole, and insert.'
    return {'queries': {'workspace_info': workspace_info, 'detect_keyhole': _fn_detect_keyhole, 'measure_flat_blade': _fn_measure_flat_blade, 'estimate_blade_wrist': _fn_estimate_blade_wrist, 'fit_hanging_blade': _fn_fit_hanging_blade}, 'actions': {'align_and_insert_blade': _fn_align_and_insert_blade}, 'values': _value_getters}


def _build_threaded_fastener(robo, emit, inputs):
    print = emit
    TZ = 0.765


    NUT_H = 0.0191


    NUT_TOP = TZ + NUT_H


    ZMID = {'bolt': TZ + 0.0263, 'nut': TZ + 0.0096}


    COLOURS = ['red', 'blue', 'yellow', 'pink', 'white']


    OPEN, CLOSE, KEEP = robo.OPEN, robo.CLOSE, robo.KEEP


    SUM = []


    STEP = [0]


    def say(*a):
        print(*a)


    def summ(*a):
        s = ' '.join(str(x) for x in a)
        SUM.append(s)
        print(s)


    def f3(p):
        return '(%.4f,%.4f,%.4f)' % (p[0], p[1], p[2])


    def f2(p):
        return '(%.4f,%.4f)' % (p[0], p[1])


    def dist(a, b):
        return math.hypot(a[0] - b[0], a[1] - b[1])


    def cam(camera):
        m = robo.camera_meta(camera)
        return np.array(m['intrinsic_matrix'], float), np.array(m['extrinsic_matrix'], float)


    def ray(K, T, r, c):
        d = np.array([(c - K[0, 2]) / K[0, 0], -(r - K[1, 2]) / K[1, 1], -1.0])
        d = T[:3, :3] @ d
        return T[:3, 3].copy(), d / np.linalg.norm(d)


    def ray_z(K, T, r, c, z):
        o, d = ray(K, T, r, c)
        return o + d * ((z - o[2]) / d[2])


    def project(K, T, p):
        pc = T[:3, :3].T @ (np.asarray(p, float) - T[:3, 3])
        dd = -pc[2]
        return (K[1, 2] - K[1, 1] * pc[1] / dd, K[0, 2] + K[0, 0] * pc[0] / dd)


    def cmasks(img):
        I = img.astype(np.int16)
        R, G, B = I[..., 0], I[..., 1], I[..., 2]
        mx = np.maximum(np.maximum(R, G), B)
        mn = np.minimum(np.minimum(R, G), B)
        m = {
            'red': (R > 110) & (R - G > 80) & (R - B > 80),
            'blue': (B > 90) & (B - R > 50) & (B - G > 50),
            'yellow': (R > 120) & (G > 100) & (G - B > 70) & (R - B > 80) & (np.abs(R - G) < 70),
            'pink': (R > 140) & (B > 140) & (R - G > 15) & (B - G > 15) & (np.abs(R - B) < 60),
            'white': (mn > 150) & (mx - mn < 22),
        }
        # pale violet highlights look white: drop white pixels next to violet ones
        pk = cv2.dilate(m['pink'].astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        m['white'] = m['white'] & ~pk
        return m


    def blobs(mask, min_area=20):
        m = mask.astype(np.uint8)
        n, lab, stats, cents = cv2.connectedComponentsWithStats(m, 8)
        out = []
        for i in range(1, n):
            x, y, w, h, a = [int(v) for v in stats[i]]
            if a < min_area:
                continue
            out.append(dict(area=a, box=(x, y, w, h), cen=(float(cents[i][1]), float(cents[i][0])), lab=i))
        return out, lab


    def in_obj_region(x, y):
        return -0.49 <= x <= 0.49 and -0.29 <= y <= -0.01


    def in_bolt_region(x, y):
        return 0.125 <= abs(x) <= 0.375 and -0.222 <= y <= -0.128


    def arm_pixels(K, T):
        """Image points along both grippers (tcp .. eef) for masking the robot's own white parts."""
        st = robo.state()
        pts = []
        for a in ('left', 'right'):
            s = st.arm(a)
            p0 = np.array(s.tcp_pos, float)
            p1 = np.array(s.eef_pos, float)
            for t in np.linspace(-0.15, 1.3, 12):
                p = p0 + t * (p1 - p0)
                try:
                    pts.append(project(K, T, p))
                except Exception:
                    pass
        return pts


    def head_detect(tag, home_pose):
        img = robo.image('cam_head')
        K, T = cam('cam_head')
        ms = cmasks(img)
        roi = np.zeros(img.shape[:2], bool)
        roi[178:352, 25:615] = True
        apx = [] if home_pose else arm_pixels(K, T)
        found = {}
        for c in COLOURS:
            bl, lab = blobs(ms[c] & roi, 20)
            good = []
            for b in bl:
                r, cc = b['cen']
                x, y, w, h = b['box']
                if c == 'white':
                    if home_pose:
                        if (cc < 155 or cc > 485) and 245 <= r <= 318:
                            continue
                    else:
                        if any(math.hypot(r - pr, cc - pc) < 28 for pr, pc in apx):
                            continue
                pn = ray_z(K, T, r, cc, ZMID['nut'])
                pb = ray_z(K, T, r, cc, ZMID['bolt'])
                if not in_obj_region(pn[0], pn[1]):
                    continue
                ri, ci = int(round(r)), int(round(cc))
                solid = bool(lab[min(max(ri, 0), 479), min(max(ci, 0), 639)] == b['lab'])
                b.update(dict(xyn=(float(pn[0]), float(pn[1])), xyb=(float(pb[0]), float(pb[1])), solid=solid,
                              hpx=h, wpx=w, src=tag))
                good.append(b)
            good.sort(key=lambda b: -b['area'])
            found[c] = good
        return found


    def sam_locate(prompts, camera='cam_head', box=None, hmin=None, hmax=None):
        """Try several prompts; accept a result whose centroid lies in `box` (x,y,w,h, image px) when given."""
        best = None
        for p in prompts:
            try:
                r = robo.locate(p, camera)
            except Exception as e:
                say('  locate err', p, repr(e)[:80])
                continue
            if not r.found or r.center_xyz is None:
                continue
            if box is not None:
                rr, cc = r.centroid
                x, y, w, h = box
                if not (x - 4 <= cc <= x + w + 4 and y - 4 <= rr <= y + h + 4):
                    continue
            if hmin is not None and r.views >= 2 and r.height_m is not None and r.height_m < hmin:
                continue
            if hmax is not None and r.views >= 2 and r.height_m is not None and r.height_m > hmax:
                continue
            key = (r.views, r.score or 0)
            if best is None or key > best[0]:
                best = (key, r, p)
        return None if best is None else (best[1], best[2])


    def merge_rounds(f1, f2):
        """Per colour: blobs of the raised-arms image, plus home-image blobs not seen there."""
        out = {}
        for c in COLOURS:
            lst = list(f2[c])
            for b in f1[c]:
                r, cc = b['cen']
                # the home grippers' corners of the head image are seen clear in the second image
                if (cc < 155 or cc > 485) and 245 <= r <= 322:
                    continue
                if all(dist(b['xyn'], o['xyn']) > 0.03 for o in lst):
                    lst.append(b)
            lst.sort(key=lambda b: -b['area'])
            out[c] = lst
        return out


    def classify(found):
        tot = {c: sum(b['area'] for b in found[c][:2]) for c in COLOURS}
        present = [c for c in sorted(COLOURS, key=lambda c: -tot[c]) if tot[c] >= 60][:3]
        out = {}
        for c in present:
            cand = [b for b in found[c] if b['area'] >= 40][:3] or found[c][:1]

            def bscore(b):
                s = 0.0
                if in_bolt_region(*b['xyb']):
                    s += 3.0
                s += 0.2 * (b['hpx'] - 21)
                s += 0.6 if b['solid'] else -0.6
                if b.get('h') is not None:
                    s += 4.0 if b['h'] >= 0.03 else -4.0
                return s
            # SAM3 height of each candidate (views >= 2 only)
            for b in cand:
                res = sam_locate(['%s bolt' % c, '%s nut' % c], box=b['box']) if b['src'] == 'look' else None
                b['h'] = None
                if res is not None and res[0].views >= 2 and res[0].height_m is not None:
                    b['h'] = float(res[0].height_m)
                    b['sam'] = (float(res[0].center_xyz[0]), float(res[0].center_xyz[1]))
            cs = sorted(cand, key=bscore, reverse=True)
            bolt = cs[0] if (in_bolt_region(*cs[0]['xyb']) or (cs[0].get('h') or 0) >= 0.03) else None
            nut = None
            rest = [b for b in cs if b is not bolt and not (bolt is not None and dist(b['xyn'], bolt['xyn']) < 0.03)]
            if rest:
                # the nut is the biggest remaining blob of the colour (small blobs are reflections or fragments)
                nut = max(rest, key=lambda b: b['area'])
            if bolt is None and len(cs) == 1:
                nut = cs[0]
            out[c] = {'bolt': bolt, 'nut': nut}
        return present, out


    def wrist_nut_xy(arm, colour, guess_xy):
        camname = 'cam_%s_wrist' % arm
        img = robo.image(camname)
        K, T = cam(camname)
        ms = cmasks(img)
        bl, lab = blobs(ms[colour], 200)
        if not bl:
            return None, 'no blob'
        pr, pc = project(K, T, [guess_xy[0], guess_xy[1], NUT_TOP])
        best = None
        for b in bl:
            d = math.hypot(b['cen'][0] - pr, b['cen'][1] - pc)
            if best is None or d < best[0]:
                best = (d, b)
        d, b = best
        if d > 120:
            return None, 'blob far %.0f px' % d
        m = (lab == b['lab']).astype(np.uint8)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cn = max(cnts, key=cv2.contourArea)
        fill = np.zeros_like(m)
        cv2.drawContours(fill, [cn], -1, 1, -1)
        ys, xs = np.nonzero(fill)
        r, c = float(ys.mean()), float(xs.mean())
        p = ray_z(K, T, r, c, TZ + 0.012)
        return (float(p[0]), float(p[1])), 'blob a=%d d=%.0f' % (int(fill.sum()), d)


    def mv(arm, xyz, pitch=90.0, yaw=None, grip=KEEP, path='line', tag=''):
        m = robo.move_to([float(xyz[0]), float(xyz[1]), float(xyz[2])], arm=arm, gripper=grip, pitch=pitch,
                         yaw=None if yaw is None else float(yaw), path=path)
        if (not m.reached) or m.blocked or m.ik_error:
            say('  mv[%s] %s t=%s yaw=%s -> f=%s y=%.0f R=%d B=%d s=%d ik=%s' % (
                tag, arm, f3(xyz), None if yaw is None else round(yaw), f3(m.final_xyz), m.yaw, m.reached,
                m.blocked, m.steps_used, (m.ik_error or '')[:50]))
        return m


    def grip(arm, cmd, opening=None):
        if opening is None:
            g = robo.set_gripper(arm, cmd)
        else:
            g = robo.set_gripper(arm, cmd, opening=float(opening))
        if g.step is not None:
            STEP[0] = g.step
        return g


    def mv_held(arm, xyz, yaw=None, tag=''):
        m = mv(arm, xyz, yaw=yaw, grip=CLOSE, path='line', tag=tag)
        if m.ik_error:
            m = mv(arm, xyz, yaw=yaw, grip=CLOSE, path='auto', tag=tag + '-auto')
        return m


    def tcp(arm):
        return np.array(robo.state().arm(arm).tcp_pos, float)


    def other(arm):
        return 'right' if arm == 'left' else 'left'


    def go_home(arm):
        if robo.state().arm(arm).gripper < 0.95:
            grip(arm, OPEN)
        for _ in range(2):
            h = robo.home(arm)
            if h.reached:
                return True
        return False


    def grasp_yaws(xy, others):
        """Grasp yaws closing across the nut's flats, yaw 0 first unless a neighbour is close to a finger."""
        cands = []
        for yaw in (0.0, 60.0, 120.0):
            u = np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw))])
            clear = 1.0
            for o in others:
                for s in (-1, 1):
                    fp = np.array(xy) + s * 0.034 * u
                    clear = min(clear, float(np.linalg.norm(fp - np.array(o))) - 0.021)
            cands.append((min(clear, 0.010), -yaw if yaw == 0.0 else -yaw - 1.0, yaw, clear))
        cands.sort(reverse=True)
        return [(c[2], c[3]) for c in cands]


    def pick_nut(arm, colour, xy, others):
        """Grasp the nut at xy with `arm`.  Returns (ok, grasp_xy, nut_xy, yaw, moved)."""
        grip(arm, OPEN, opening=0.5)
        moved = False
        for yaw, clear in grasp_yaws(xy, others):
            m = mv(arm, [xy[0], xy[1], 0.865], yaw=yaw, path='auto', tag='above-nut')
            if m.steps_used > 0:
                moved = True
            if not m.reached or m.ik_error:
                continue
            nxy, why = wrist_nut_xy(arm, colour, xy)
            if nxy is None or dist(nxy, xy) > 0.03:
                say('  wrist refine failed:', why, nxy)
                nxy = xy
            elif dist(nxy, xy) > 0.004:
                mv(arm, [nxy[0], nxy[1], 0.865], yaw=yaw, tag='re-above')
                n2, why2 = wrist_nut_xy(arm, colour, nxy)
                if n2 is not None and dist(n2, nxy) < 0.01:
                    nxy = n2
            m = mv(arm, [nxy[0], nxy[1], 0.782], yaw=yaw, tag='grasp-down')
            if m.ik_error:
                continue
            g = grip(arm, CLOSE)
            ok = g.holding and g.width_m is not None and 0.028 <= g.width_m <= 0.046
            say('  grasp %s %s nut %s yaw=%.0f w=%s step=%s' % (arm, colour, f2(nxy), yaw, g.width_m, STEP[0]))
            if not ok:
                grip(arm, OPEN, opening=0.5)
                mv(arm, [nxy[0], nxy[1], 0.87], tag='up')
                return False, None, nxy, yaw, True
            gt = tcp(arm)
            mv(arm, [gt[0], gt[1], 0.875], grip=CLOSE, tag='lift')
            return True, (float(gt[0]), float(gt[1])), nxy, yaw, True
        return False, None, None, None, moved


    def place_on_table(arm, xy):
        mv_held(arm, [xy[0], xy[1], 0.875], yaw=0.0, tag='to-H')
        mv(arm, [xy[0], xy[1], 0.787], grip=CLOSE, tag='H-down')
        grip(arm, OPEN)
        mv(arm, [xy[0], xy[1], 0.875], tag='H-up')


    def turn_down(arm, x, y, yaw0, z0, z1, yaw1=-170.0, step=45.0):
        """Turn clockwise (yaw decreasing) from yaw0 to yaw1 while going down from z0 to z1.  Returns the last yaw."""
        n = max(1, int(math.ceil((yaw0 - yaw1) / step)))
        yl = yaw0
        for i in range(1, n + 1):
            yw = yaw0 + (yaw1 - yaw0) * i / n
            z = z0 + (z1 - z0) * i / n
            m = mv(arm, [x, y, z], yaw=yw, grip=CLOSE, tag='turn')
            if m.ik_error:
                break
            yl = float(m.yaw)
        return yl


    def rotate_to(arm, xyz, yaw_from, yaw_to, grip_cmd=KEEP, tag='rot'):
        """Turn the wrist in place in steps of at most 90 deg (a line move takes the short way round)."""
        n = max(1, int(math.ceil(abs(yaw_to - yaw_from) / 90.0)))
        m = None
        for i in range(1, n + 1):
            yw = yaw_from + (yaw_to - yaw_from) * i / n
            m = mv(arm, xyz, yaw=yw, grip=grip_cmd, tag=tag)
            if m.ik_error:
                break
        return m


    def thread(arm, colour, bolt_xy, grasp_xy, nut_xy, yaw0):
        bx, by = bolt_xy
        dx, dy = nut_xy[0] - grasp_xy[0], nut_xy[1] - grasp_xy[1]
        u = np.array([math.cos(math.radians(yaw0)), math.sin(math.radians(yaw0))])
        v = np.array([-u[1], u[0]])
        off = (dx * v[0] + dy * v[1]) * v
        if np.linalg.norm(off) > 0.006:
            off = off / np.linalg.norm(off) * 0.006
        tx, ty = bx - off[0], by - off[1]
        mv_held(arm, [tx, ty, 0.875], yaw=yaw0, tag='to-bolt')
        mv(arm, [tx, ty, 0.845], grip=CLOSE, tag='bolt-down')
        m = mv(arm, [tx, ty, 0.826], grip=CLOSE, tag='contact')
        zc = float(m.final_xyz[2])
        yl = turn_down(arm, tx, ty, yaw0, 0.822, 0.797)
        mp = mv(arm, [tx, ty, 0.786], grip=CLOSE, tag='push')
        zp = float(mp.final_xyz[2])
        info = 'contact=%.4f push=%.4f yaw=%.0f' % (zc, zp, yl)
        grip(arm, OPEN, opening=0.6)
        mv(arm, [tx, ty, 0.855], tag='release-up')
        tops = []
        for k in range(3):
            grip(arm, OPEN, opening=0.248)
            mv(arm, [bx, by, 0.855], tag='tap-above')
            m = mv(arm, [bx, by, 0.795], tag='tap')
            tops.append(float(m.final_xyz[2]) - 0.013)
            mv(arm, [bx, by, 0.855], tag='tap-up')
            if k == 2:
                break
            grip(arm, CLOSE)
            m = mv(arm, [bx, by, 0.786], grip=CLOSE, tag='push-closed')
            tops.append(float(m.final_xyz[2]) - 0.013)
            grip(arm, OPEN, opening=0.6)
            mv(arm, [bx, by, 0.855], tag='up')
        info += ' | taps ' + ' '.join('%.4f' % t for t in tops)
        grip(arm, OPEN)
        mv(arm, [bx, by, 0.87], tag='final-up')
        return info, zp
    _value_getters = {
        'table_z': (lambda: TZ),
        'nut_height': (lambda: NUT_H),
        'nut_top_z': (lambda: NUT_TOP),
        'mid_z': (lambda: ZMID),
        'colors': (lambda: COLOURS),
        'summary_state': (lambda: SUM),
        'step_count': (lambda: STEP),
    }
    def workspace_info():
        """Return current nominal workspace geometry and live episode-local skill state."""
        return {k: g() for k, g in _value_getters.items()}
    _fn_detect_fasteners_head = head_detect
    _fn_detect_fasteners_head.__name__ = 'detect_fasteners_head'
    _fn_detect_fasteners_head.__doc__ = 'Detect colored fasteners on the tabletop from the head view.'
    _fn_locate_in_box = sam_locate
    _fn_locate_in_box.__name__ = 'locate_in_box'
    _fn_locate_in_box.__doc__ = 'Run prompt candidates and accept detections inside an image bounding box.'
    _fn_merge_detections = merge_rounds
    _fn_merge_detections.__name__ = 'merge_detections'
    _fn_merge_detections.__doc__ = 'Merge head detections from home and raised-arm views without duplicates.'
    _fn_classify_fasteners = classify
    _fn_classify_fasteners.__name__ = 'classify_fasteners'
    _fn_classify_fasteners.__doc__ = 'Separate detected fasteners into bolts and nuts by height/size.'
    _fn_measure_nut_wrist = wrist_nut_xy
    _fn_measure_nut_wrist.__name__ = 'measure_nut_wrist'
    _fn_measure_nut_wrist.__doc__ = "Refine a nut's XY center from the wrist camera directly above it."
    _fn_plan_grasp_yaws = grasp_yaws
    _fn_plan_grasp_yaws.__name__ = 'plan_grasp_yaws'
    _fn_plan_grasp_yaws.__doc__ = 'Return collision-free grasp yaws closing across the nut flats.'
    _fn_pick_nut = pick_nut
    _fn_pick_nut.__name__ = 'pick_nut'
    _fn_pick_nut.__doc__ = 'Grasp the colored nut at xy with arm avoiding nearby obstacles.'
    _fn_place_on_surface = place_on_table
    _fn_place_on_surface.__name__ = 'place_on_surface'
    _fn_place_on_surface.__doc__ = 'Set a held nut back onto the tabletop at xy.'
    _fn_thread_fastener = thread
    _fn_thread_fastener.__name__ = 'thread_fastener'
    _fn_thread_fastener.__doc__ = 'Align a held nut over bolt_xy and execute rotational threading onto the shaft.'
    return {'queries': {'workspace_info': workspace_info, 'detect_fasteners_head': _fn_detect_fasteners_head, 'locate_in_box': _fn_locate_in_box, 'merge_detections': _fn_merge_detections, 'classify_fasteners': _fn_classify_fasteners, 'measure_nut_wrist': _fn_measure_nut_wrist, 'plan_grasp_yaws': _fn_plan_grasp_yaws}, 'actions': {'pick_nut': _fn_pick_nut, 'place_on_surface': _fn_place_on_surface, 'thread_fastener': _fn_thread_fastener}, 'values': _value_getters}


MODES = {'thin_slot': _build_thin_slot, 'pronged_socket': _build_pronged_socket, 'keyed_slot': _build_keyed_slot, 'threaded_fastener': _build_threaded_fastener}
DEFAULT_MODE = None


def open_mode(mode, robo, emit, inputs):
    selected = DEFAULT_MODE if mode is None else mode
    if selected not in MODES:
        valid = ', '.join(sorted(MODES))
        raise ValueError(f'Unknown mode {selected!r}; choose one of: {valid}')
    return MODES[selected](robo, emit, inputs)
