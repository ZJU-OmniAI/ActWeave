# Copyright 2026 ActWeave Contributors.
# Portions adapted from PyRUA-Lean / PyRUA-RSI (Apache-2.0); see THIRD_PARTY_NOTICE
# and licenses/PyRUA-Lean.LICENSE.
"""Periodic plunger/button press cycling, clamped block exchange, handheld striker targeting, and thin-tile manipulation."""

import math
import time

import cv2
import numpy as np
import scipy.ndimage as ndi
from ._common import quat_angle_deg


def _build_plunger_cycling(robo, emit, inputs):
    print = emit
    CARD_CENTER = {"left": (-0.15, -0.05, 0.805), "middle": (0.0, -0.05, 0.805)}


    CARD_RIGHT = np.array([1.0, 0.0, 0.0])


    CARD_UP = np.array([0.0, 0.6428, 0.7660])       # the cards lean back at 50 degrees, facing the robot


    CARD_NORMAL = np.array([0.0, -0.7660, 0.6428])


    CARD_HALF = 0.05


    CARD_FACE = 0.0031


    CAP = {"left": (0.797, 0.008, 0.007), "blue": (0.797, 0.008, 0.007), "middle": (0.794, 0.010, 0.010)}


    LEVEL_UP = 0.008              # the near-home level grip of the blue cap


    LEVEL_DOWN = 0.007


    ABOVE_Z = 0.870               # approach height above a button


    LEVEL_RIM_Z = 0.800           # grasp point for the near-home, almost level grip of the blue cap


    N = 24


    TEMPLATES = {
        'lib': {
            1: '0000000019ffff800000000000000004dfffff80000000000000019fffffff800000000000004dffffffff80000000000000cfffd7ffff80000000000000cff912ffff80000000000000cd4002ffff80000000000000500002ffff80000000000000000002ffff80000000000000000002ffff80000000000000000002ffff80000000000000000002ffff80000000000000000002ffff80000000000000000002ffff80000000000000000002ffff80000000000000000002ffff80000000000000000002ffff80000000000000000002ffff80000000000000000002ffff80000000000000000002ffff80000000000000888889ffffc8888800000000ffffffffffffffff00000000ffffffffffffffff00000000ffffffffffffffff0000',
            2: '000000049defeda610000000000002cfffffffffd400000000002dffffffffffff4000000000bfffffdbdfffffd000000003fffff50004effff400000008ffff8000008ffff800000008cdee3000005ffff90000000000000000006ffff8000000000000000000bffff5000000000000000006ffffe100000000000000005fffff700000000000000006fffffb00000000000000008fffffc1000000000000001bfffffb1000000000000002dfffff80000000000000002dffffe50000000000000002dffffd30000000000000001cffffc10000000000000000affffc100000000000000004ffffe200000000000000000cfffffddddddddddd0000000effffffffffffffff0000000effffffffffffffff0000000effffffffffffffff0000',
            3: '000000049cefeda500000000000002bfffffffffd300000000001dfffffffffffe3000000000bfffffcacfffffc000000003ffffe30005fffff200000007ffff5000009ffff500000004789a1000006ffff50000000000000000007ffff3000000000000000001dfffd000000000000001115cffff500000000000000fffffffe5000000000000000fffffd710000000000000000fffffffb4000000000000000abbdfffff70000000000000000004dffff40000000000000000003ffffb0000000000110000000dfffe0000000cdefd0000000dfffe0000000cffff4000002ffffd00000008ffffd30002cffff900000001efffffdbcffffff3000000004fffffffffffff800000000003dfffffffffe600000000000005adeffdb710000000',
            4: '000000000002effffb00000000000000000afffffb00000000000000006ffffffb0000000000000002effffffb000000000000000afffefffb000000000000006fff9cfffb00000000000002effe1dfffb0000000000000afff50dfffb0000000000006fffa00efffb000000000002effe100efffb00000000000afff5000efffb00000000006fffa0000efffb0000000002effe10000efffb000000000afff500000efffb000000006fffa000000efffb00000000efff8777777efffd77700000fffffffffffffffffff00000fffffffffffffffffff00000fffffffffffffffffff0000022222222222efffc2220000000000000000efffb0000000000000000000efffb0000000000000000000efffb0000000000000000000efffb000000',
            5: '00009fffffffffffff9000000000afffffffffffff9000000000bfffffffffffff9000000000cfffd8888888885000000000dfff90000000000000000000efff80000000000000000000ffff70000000000000000001ffff70000000000000000002ffff64adedb7100000000002ffffcfffffffe40000000003ffffffffffffff4000000004ffffffedefffffe100000005ffffe50017fffff60000000266662000007ffffb0000000000000000001ffffd0000000000000000000dfffe0000000000000000000dfffe0000000457860000001ffffd0000000efffe1000007ffff900000009ffffc20006fffff400000002ffffffccefffffa0000000006ffffffffffffc100000000005efffffffffa100000000000016bdffec8300000000',
            6: '0000000017cefec81000000000000005efffffffe40000000000005ffffffffffe200000000002effffcadffffa00000000009ffff5000affff2000000001efff700002db972000000005ffff10000000000000000009fffb0000000000000000000bfff90025651000000000000dfff72bfffffa20000000000efff9efffffffe2000000000ffffffffffffffc000000000fffffe6115effff500000000fffff500003ffffa00000000efffd000000cfffd00000000dfffb0000009fffe00000000bfffc0000009fffe000000007fffe000000bfffd000000003ffff600001efffa000000000cfffe3000affff60000000004fffffbadffffd100000000008fffffffffff40000000000007ffffffffe40000000000000028cefeb710000000',
            7: '0000efffffffffffffff00000000efffffffffffffff00000000efffffffffffffff00000000deeeeeeeeeeeffff0000000000000000000bfff80000000000000000006fffd1000000000000000002efff5000000000000000000afffb0000000000000000005ffff3000000000000000001dfff90000000000000000007fffe1000000000000000002efff80000000000000000009fffe1000000000000000001efff90000000000000000008ffff3000000000000000000dfffc0000000000000000004ffff70000000000000000009ffff3000000000000000000dfffe0000000000000000002ffffb0000000000000000004ffff80000000000000000006ffff60000000000000000008ffff50000000000000000008ffff500000000000',
            8: '00000016adefeda610000000000004efffffffffd400000000004fffffffffffff4000000000dffffb546cffffd000000004ffffc00001dffff300000007ffff7000008ffff600000007ffff5000007ffff600000005ffff7000008ffff400000001efffc00001dfffd0000000005ffffc646cffff400000000004dfffffffffd40000000000004cfffffffb4000000000001bfffffffffffb2000000001cfffe61027ffffd100000007ffff6000006ffff80000000dfffe0000001ffffd0000000ffffd0000000effff0000000ffffd0000000effff0000000effff1000002ffffd0000000affff8000009ffff900000004fffffa646afffff3000000008fffffffffffff700000000006efffffffffe600000000000016adefeda610000000',
            9: '00000005adefec8200000000000003dfffffffff7000000000003efffffffffff80000000000dfffffbadfffff3000000006ffffe30008ffffb00000000affff500000bffff20000000dffff1000005ffff60000000efffe0000003ffff90000000efffe0000002ffffb0000000cffff2000004ffffd00000009ffff800000bffffe00000004fffff7102afffffe00000000cffffffefffffffe000000002dffffffffccfffd0000000002affffff91dfffc0000000000026885100efffa0000000000000000002ffff70000000000010000007ffff3000000039bde300001dfffd000000003ffffc1001affff7000000000cffffebbeffffd10000000003effffffffffe3000000000004effffffffc3000000000000017beffda5000000000',
        },
        'lib_nf': {
            1: '000000000007fffff00000000000000004dffffff0000000000000019ffffffff00000000000005dfffffffff0000000000000efffe6fffff0000000000000eff910fffff0000000000000ec4000fffff0000000000000600000fffff0000000000000000000fffff0000000000000000000fffff0000000000000000000fffff0000000000000000000fffff0000000000000000000fffff0000000000000000000fffff0000000000000000000fffff0000000000000000000fffff0000000000000000000fffff0000000000000000000fffff0000000000000000000fffff0000000000000000000fffff0000000000000000000fffff0000000000000000000fffff0000000000000000000fffff0000000000000000000fffff0000000',
        },
        'dej': {
            1: '0001369cefffff8000000000000effffffffff8000000000000fffffffffff8000000000000fffffffffff8000000000000ffec9afffff8000000000000631005fffff8000000000000000005fffff8000000000000000005fffff8000000000000000005fffff8000000000000000005fffff8000000000000000005fffff8000000000000000005fffff8000000000000000005fffff8000000000000000005fffff8000000000000000005fffff8000000000000000005fffff8000000000000000005fffff8000000000000000005fffff8000000000000000005fffff8000000000000566669fffffb666660000000dffffffffffffffff0000000dffffffffffffffff0000000dffffffffffffffff0000000dffffffffffffffff0000',
            2: '0000158bdeffec9400000000000bffffffffffffc3000000000efffffffffffffe400000000effffffffffffffe10000000effc84347effffff70000000ea30000002efffffb000000030000000007fffffd000000000000000003fffffd000000000000000004fffffa000000000000000009fffff600000000000000004fffffd10000000000000003efffff40000000000000004efffff50000000000000005ffffff60000000000000007fffffe50000000000000009fffffe3000000000000001afffffd2000000000000001cfffffc1000000000000002dfffffb1000000000000000efffffe99999999990000000fffffffffffffffff0000000fffffffffffffffff0000000fffffffffffffffff0000000fffffffffffffffff0000',
            3: '0000158bdeffedb8400000000000effffffffffffd4000000000effffffffffffff400000000effffffffffffffd00000000ed9532248effffff400000003000000003ffffff600000000000000000cfffff600000000000000000cfffff400000000000000004fffffd00000000000333359fffffe300000000000efffffffffa2000000000000effffffffb50000000000000effffffffffc2000000000009aaacfffffffd100000000000000017ffffff7000000000000000007fffffc000000000000000003fffffe000000000000000004fffffe00000093000000001bfffffd000000ffc8532247dffffff8000000ffffffffffffffffe1000000fffffffffffffffe40000000efffffffffffffa200000000047acefffeca620000000',
            4: '00000000000bffffff80000000000000006fffffff8000000000000002efffffff800000000000000bffffffff800000000000006fffffffff80000000000002efffbfffff8000000000000cfffa5fffff8000000000007fffe15fffff800000000003ffff505fffff80000000000cfffa005fffff80000000008fffd1005fffff8000000003ffff40005fffff800000001cfff900005fffff800000008fffd100005fffff80000000ffff4000005fffff80000000ffffeeeeeeefffffeeee0000ffffffffffffffffffff0000ffffffffffffffffffff0000ffffffffffffffffffff00007777777777afffffb777000000000000005fffff8000000000000000005fffff8000000000000000005fffff8000000000000000005fffff800000',
            5: '0002fffffffffffffff400000002fffffffffffffff400000002fffffffffffffff400000002fffffffffffffff400000002ffffe9999999999300000002ffffc0000000000000000002ffffc0000000000000000002ffffc1454310000000000002fffffffffffc710000000002fffffffffffffd4000000002fffffffffffffff400000002ffffeddffffffffd10000002ea5200015dffffff700000001000000001dfffffb000000000000000006fffffe000000000000000003ffffff000000000000000003ffffff000000100000000008fffffd000000e8200000004efffffa000000fffc75335afffffff4000000ffffffffffffffff90000000fffffffffffffffa10000000bffffffffffffe60000000000158bdeffec9510000000',
            6: '00000000059ceffdb840000000000004dffffffffff800000000006ffffffffffff80000000005fffffffffffff8000000002efffff9310148d800000000affffe400000000100000001fffff7000000000000000006ffffe100000000000000000affffb059bca830000000000cffffcdfffffffb200000000effffffffffffffd20000000ffffffffffffffffc0000000fffffff9214dfffff6000000ffffffc00002fffffb000000efffff600000cffffe000000cfffff400000afffff0000009fffff4000009fffff0000005fffff500000bffffd0000001effff900001effff900000008fffff40009fffff400000001dfffffcbefffffa0000000003efffffffffffc100000000002cfffffffff9100000000000005adffec830000000',
            7: '000ffffffffffffffffff000000ffffffffffffffffff000000ffffffffffffffffff000000fffffffffffffffffe000000aaaaaaaaaaadfffff800000000000000000dfffff200000000000000005fffff900000000000000000cfffff300000000000000004fffffb00000000000000000bfffff400000000000000002fffffc000000000000000009fffff500000000000000002fffffd000000000000000008fffff700000000000000001effffe100000000000000007fffff800000000000000000dfffff200000000000000005fffff900000000000000000cfffff300000000000000004fffffb00000000000000000bfffff400000000000000003fffffc000000000000000009fffff500000000000000002fffffd000000000000',
            8: '00000016aceffeca61000000000005effffffffffe50000000006ffffffffffffff600000001efffffebbefffffe10000005fffffc1001cfffff50000008fffff400004fffff70000008fffff100002fffff70000005fffff300003fffff50000001effff90000affffe100000005fffffc77cfffff50000000004cffffffffffc4000000000004dffffffffd400000000002bffffffffffffb100000001dffffe8448effffc10000008fffff300004fffff7000000dffffb000000bffffc000000fffff90000009fffff000000fffff9000000afffff000000effffd000000dffffd000000afffff910019fffffa0000004ffffffebbeffffff400000008ffffffffffffff80000000006effffffffffe60000000000016adeffeda61000000',
            9: '00000017bdffec8200000000000007efffffffff910000000000affffffffffffc1000000008ffffffcbefffffb00000002fffffd2001afffff60000008fffff500001effffd000000cfffff100000afffff400000efffff0000009fffff800000efffff0000009fffffb00000dfffff200000cfffffd00000afffff800003ffffffe000004ffffff7215dffffffe000000bffffffffffffffffe0000001cfffffffffffffffd000000019ffffffffaeffffb00000000027abba721fffff8000000000000000005fffff500000000000000000cffffe100000010000000009fffff800000006e9520025cfffffd100000006fffffffffffffe3000000006ffffffffffffe40000000005fffffffffffa20000000000037bdeffeb82000000000',
        },
        'dej_nf': {
            1: '0000000368befffffe000000000000effffffffffe000000000000fffffffffffe000000000000fffffffffffe000000000000fffca8fffffe000000000000631002fffffe000000000000000002fffffe000000000000000002fffffe000000000000000002fffffe000000000000000002fffffe000000000000000002fffffe000000000000000002fffffe000000000000000002fffffe000000000000000002fffffe000000000000000002fffffe000000000000000002fffffe000000000000000002fffffe000000000000000002fffffe000000000000000002fffffe000000000000000002fffffe000000000000000002fffffe000000000000000002fffffe000000000000000002fffffe000000000000000002fffffe000000',
        },
    }


    def tmpl_arrays():
        out = {}
        for font, tab in TEMPLATES.items():
            for d, s in tab.items():
                a = np.array([int(c, 16) for c in s], np.float32).reshape(N, N) / 15.0
                out.setdefault(int(d), []).append(a)
        return out


    TPL = tmpl_arrays()


    def project(meta, pts):
        K = np.asarray(meta["intrinsic_matrix"], float)
        T = np.asarray(meta["extrinsic_matrix"], float)
        loc = (np.asarray(pts, float) - T[:3, 3]) @ T[:3, :3]
        depth = -loc[..., 2]
        row = -K[1, 1] * loc[..., 1] / depth + K[1, 2]
        col = K[0, 0] * loc[..., 0] / depth + K[0, 2]
        return row, col, depth


    def card_corners(center):
        c = np.asarray(center, float) + CARD_FACE * CARD_NORMAL
        r, u = CARD_HALF * CARD_RIGHT, CARD_HALF * CARD_UP
        return np.array([c - r + u, c + r + u, c + r - u, c - r - u])   # TL, TR, BR, BL as seen


    def rectify(img, meta, center, S=96):
        row, col, depth = project(meta, card_corners(center))
        if np.any(depth <= 0.02):
            return None, "behind"
        src = np.stack([col, row], 1).astype(np.float32)
        H, W = img.shape[:2]
        if src[:, 0].min() < 2 or src[:, 1].min() < 2 or src[:, 0].max() > W - 2 or src[:, 1].max() > H - 2:
            return None, "outside %s" % np.round(src).astype(int).tolist()
        dst = np.array([[0, 0], [S, 0], [S, S], [0, S]], np.float32)
        M = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(img, M, (S, S), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return warped, "card px %.0f" % (src[1, 0] - src[0, 0])


    def normalise(crop):
        h, w = crop.shape
        nw = min(N, max(1, int(round(N * w / float(h)))))
        t = cv2.resize(crop.astype(np.float32), (nw, N), interpolation=cv2.INTER_AREA)
        box = np.zeros((N, N), np.float32)
        x0 = (N - nw) // 2
        box[:, x0:x0 + nw] = t
        return box


    def count_holes(mask):
        inv = np.pad((mask == 0).astype(np.uint8), 1, constant_values=1)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
        holes = 0
        for k in range(1, n):
            x, y, w, h, a = stats[k]
            if x == 0 or y == 0 or x + w >= inv.shape[1] or y + h >= inv.shape[0]:
                continue
            if a >= max(2, 0.004 * mask.size):
                holes += 1
        return holes


    def read_digit(warped):
        S = warped.shape[0]
        g = warped.astype(np.float32)
        gray = 0.299 * g[..., 0] + 0.587 * g[..., 1] + 0.114 * g[..., 2]
        a0, a1 = int(0.10 * S), int(0.90 * S)
        inner = gray[a0:a1, a0:a1]
        bg = float(np.percentile(inner, 70))
        dk = float(np.percentile(inner, 1))
        info = {"bg": round(bg), "dk": round(dk)}
        if bg - dk < 20:
            info.update(digit=None, why="low contrast")
            return info
        dark = np.clip((bg - gray) / (bg - dk), 0, 1)
        mask = (dark > 0.5).astype(np.uint8)
        mask[:a0, :] = 0; mask[a1:, :] = 0; mask[:, :a0] = 0; mask[:, a1:] = 0
        n, lab, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
        keep = []
        for k in range(1, n):
            x, y, w, h, a = stats[k]
            cx, cy = cents[k]
            if a < 0.003 * S * S:
                continue
            if not (0.22 * S < cx < 0.78 * S and 0.15 * S < cy < 0.85 * S):
                continue
            keep.append(k)
        if not keep:
            info.update(digit=None, why="no dark blob")
            return info
        big = max(keep, key=lambda k: stats[k][4])
        bx, by, bw, bh, _ = stats[big]
        sel = [k for k in keep if k == big or (stats[k][1] >= by - 0.15 * bh and stats[k][1] + stats[k][3] <= by + 1.15 * bh)]
        m = np.isin(lab, sel).astype(np.uint8)
        ys, xs = np.nonzero(m)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        mm = cv2.dilate(m, np.ones((3, 3), np.uint8))
        crop = (dark * mm)[y0:y1, x0:x1]
        obs = normalise(crop)
        o = obs.ravel() - obs.mean()
        scores = {}
        for d, arrs in TPL.items():
            best = -1.0
            for t in arrs:
                tt = t.ravel() - t.mean()
                best = max(best, float(o @ tt / (np.linalg.norm(o) * np.linalg.norm(tt) + 1e-9)))
            scores[d] = best
        order = sorted(scores, key=lambda d: -scores[d])
        info.update(digit=order[0], score=round(scores[order[0]], 3), second=order[1],
                    margin=round(scores[order[0]] - scores[order[1]], 3), holes=count_holes(m[y0:y1, x0:x1]),
                    h=int(y1 - y0), w=int(x1 - x0), cy=round((y0 + y1) / 2.0 / S, 2), cx=round((x0 + x1) / 2.0 / S, 2),
                    scores=scores, obs="".join("%x" % v for v in np.clip(np.round(obs * 15), 0, 15).astype(int).ravel()))
        return info


    HOLES = {1: 0, 2: 0, 3: 0, 4: 1, 5: 0, 6: 1, 7: 0, 8: 2, 9: 1}


    def look(camera, card, tag, weight):
        try:
            img = robo.image(camera)
            meta = robo.camera_meta(camera)
        except Exception as e:
            print("look", tag, "error", repr(e)[:120])
            return None
        w, why = rectify(np.asarray(img), meta, CARD_CENTER[card])
        if w is None:
            print("look", tag, card, "no view:", why)
            return None
        r = read_digit(w)
        r["weight"] = weight
        if r.get("digit") is None:
            print("look", tag, card, why, "unread:", r.get("why"), "bg", r.get("bg"), "dk", r.get("dk"))
            return None
        top3 = sorted(r["scores"].items(), key=lambda kv: -kv[1])[:3]
        print("look %s %s %s -> %d score %.3f margin %.3f holes %d (%s) h %d w %d at (%.2f,%.2f) bg %d dk %d top3 %s"
              % (tag, card, why, r["digit"], r["score"], r["margin"], r["holes"], "ok" if HOLES[r["digit"]] == r["holes"] else "MISMATCH",
                 r["h"], r["w"], r["cx"], r["cy"], r["bg"], r["dk"], [(d, round(s, 3)) for d, s in top3]))
        print("obs", tag, card, r["obs"])
        return r


    def decide(card, reads):
        tot = {d: 0.0 for d in range(1, 10)}
        wsum = 0.0
        good = [r for r in reads if r is not None and r["score"] >= 0.7 and HOLES[r["digit"]] == r["holes"]]
        if not good:
            good = [r for r in reads if r is not None]
        for r in good:
            for d, s in r["scores"].items():
                tot[d] += r["weight"] * s
            wsum += r["weight"]
        if wsum == 0:
            return None
        order = sorted(tot, key=lambda d: -tot[d])
        print("decide", card, "->", order[0], "combined", {d: round(tot[d] / wsum, 3) for d in order[:3]})
        return order[0]


    def mv(xyz, arm, **kw):
        m = robo.move_to([float(v) for v in xyz], arm=arm, **kw)
        if (not m.reached) or m.blocked or m.ik_error:
            print("  move", arm, [round(v, 3) for v in xyz], "reached %s dist %.4f ori %.1f blocked %s ik %s note %s final %s"
                  % (m.reached, m.dist_to_target_m, m.orientation_error_deg, m.blocked, m.ik_error, m.note,
                     [round(v, 4) for v in m.final_xyz]))
        return m


    def fine(xyz, arm, **kw):
        """A small move holding the cap; repeated once if the grasp point lags behind."""
        m = robo.move_to([float(v) for v in xyz], arm=arm, gripper=robo.CLOSE, path="line", **kw)
        if m.dist_to_target_m > 0.0015 and not m.truncated:
            m = robo.move_to([float(v) for v in xyz], arm=arm, gripper=robo.CLOSE, path="line", **kw)
        return m


    def grip_cap(arm, xy, label, level=None):
        """Open, come down around the cap, close on its rim.  level: (pitch, yaw) of the near-home grip."""
        x, y = xy
        if level is None:
            ori = dict(pitch=90, yaw=0)
            zg = CAP[label][0]
        else:
            ori = dict(pitch=level[0], yaw=level[1], roll=0)
            zg = LEVEL_RIM_Z
        for attempt in range(2):
            st = robo.state().arm(arm)
            if st.gripper < 0.95:
                robo.set_gripper(arm, robo.OPEN)
            a = mv([x, y, ABOVE_Z], arm, gripper=robo.OPEN, **ori)
            if a.ik_error:
                a = mv([x, y, ABOVE_Z], arm, gripper=robo.OPEN, path="joint", **ori)
                if a.ik_error:
                    return None
            d = mv([x, y, zg], arm, gripper=robo.OPEN, path="line", **ori)
            if level is None and abs(d.final_xyz[2] - zg) > 0.0015:
                d = mv([x, y, zg], arm, gripper=robo.OPEN, path="line", **ori)
            g = robo.set_gripper(arm, robo.CLOSE)
            ok = bool(g.holding and g.width_m and 0.045 < g.width_m < 0.075)
            sa = robo.state().arm(arm)
            print("  grip %s (%s): tcp %s pitch %.1f yaw %.1f roll %.1f note %s holding %s width %s step %s"
                  % (label, "level" if level else "down", [round(v, 4) for v in sa.tcp_pos], sa.pitch, sa.yaw, sa.roll, d.note, g.holding, g.width_m, g.step))
            if ok:
                up, down = (LEVEL_UP, LEVEL_DOWN) if level is not None else CAP[label][1:]
                return (sa.tcp_pos[0], sa.tcp_pos[1], sa.tcp_pos[2], ori, up, down)
            robo.set_gripper(arm, robo.OPEN)
            mv([x, y, ABOVE_Z], arm, gripper=robo.OPEN, path="line", **ori)
            # look again from above with the wrist camera and re-centre
            try:
                s = robo.locate("red button" if label != "blue" else "blue button", camera="cam_%s_wrist" % arm)
                if s.found and s.center_xyz is not None and math.hypot(s.center_xyz[0] - xy[0], s.center_xyz[1] - xy[1]) < 0.02:
                    x, y = s.center_xyz[0], s.center_xyz[1]
                    print("  re-centre %s at (%.4f, %.4f)" % (label, x, y))
            except Exception as e:
                print("  locate error", repr(e)[:80])
        return None


    def cap_up(arm, grip):
        x, y, zg, ori, up, down = grip
        fine([x, y, zg + 0.5 * up], arm)
        return fine([x, y, zg + up], arm)


    def cap_down(arm, grip):
        x, y, zg, ori, up, down = grip
        return fine([x, y, zg - down], arm)


    def cycles(arm, grip, label, n, arm_first=True):
        """With the cap held: up (arms the counter), then n times down (a press) and up."""
        x, y, zg, ori, up, down = grip
        if arm_first:
            u = cap_up(arm, grip)
        zs = []
        for k in range(n):
            d = cap_down(arm, grip)
            u = cap_up(arm, grip)
            zs.append((round(d.final_xyz[2] - zg, 4), round(u.final_xyz[2] - zg, 4)))
        print("  %s x%d (down, up rel. grip): %s" % (label, n, zs))


    def release(arm, grip):
        x, y, zg, ori, up, down = grip
        robo.set_gripper(arm, robo.OPEN)
        mv([x, y, ABOVE_Z], arm, gripper=robo.OPEN, path="line", **ori)


    def home_margin(arm, s0):
        st = robo.state().arm(arm)
        a0 = s0.arm(arm)
        dp = [st.eef_pos[i] - a0.eef_pos[i] for i in range(3)]
        ang = quat_angle_deg(st.eef_quat, a0.eef_quat)
        return dp, ang


    def hold_cap(arm, xy, initial_state):
        # 4) blue once more, from an almost level grip whose link6 counts as home; hold the cap up
        mv([robo.state().arm(arm).tcp_pos[0], robo.state().arm(arm).tcp_pos[1], 0.92], arm, gripper=robo.OPEN, path="line")
        mv([xy[0] + 0.05, xy[1] - 0.05, 0.93], arm, gripper=robo.OPEN, pitch=10, yaw=8, roll=0)
        best = None
        for pitch, yaw in ((10, 8), (6, 10), (14, 6), (0, 9), (18, 4)):
            a = mv([xy[0], xy[1], ABOVE_Z], arm, gripper=robo.OPEN, pitch=pitch, yaw=yaw, roll=0)
            if a.ik_error:
                continue
            dp, ang = home_margin(arm, initial_state)
            # at the grip the link moves down by ABOVE_Z - LEVEL_RIM_Z
            dz = dp[2] - (ABOVE_Z - LEVEL_RIM_Z)
            ok = abs(dp[0]) < 0.135 and abs(dp[1]) < 0.135 and abs(dz) < 0.135 and ang < 17.5
            print("  level pose pitch %d yaw %d: link6 offset %s (dz at grip %.3f) angle %.1f -> %s"
                  % (pitch, yaw, [round(v, 3) for v in dp], dz, ang, "ok" if ok else "out"))
            if ok:
                best = (pitch, yaw)
                break
        if best is None:
            print("no near-home grip pose found")
            best = (10, 8)
        g = grip_cap(arm, xy, "blue", level=best)
        if g is None:
            print("blue cap not gripped level")
            robo.home("both"); return
        dp, ang = home_margin(arm, initial_state)
        print("  gripped level: link6 offset %s angle %.1f" % ([round(v, 3) for v in dp], ang))
        cycles(arm, g, "blue-final", 1)
        sa = robo.state().arm(arm)
        print("  after the final cycle: tcp %s pitch %.1f yaw %.1f roll %.1f" % ([round(v, 4) for v in sa.tcp_pos], sa.pitch, sa.yaw, sa.roll))
        st = robo.state()
        print("still running after the final hold: step", st.step, "truncated", st.truncated)
        dp, ang = home_margin(arm, initial_state)
        print("  final link6 offset %s angle %.1f" % ([round(v, 3) for v in dp], ang))
    _value_getters = {
        'approach_z': (lambda: ABOVE_Z),
        'cap_profiles': (lambda: CAP),
        'level_up_z': (lambda: LEVEL_UP),
        'level_down_z': (lambda: LEVEL_DOWN),
        'rim_z': (lambda: LEVEL_RIM_Z),
    }
    def workspace_info():
        """Return current nominal workspace geometry and live episode-local skill state."""
        return {k: g() for k, g in _value_getters.items()}
    _fn_read_indicator_card = look
    _fn_read_indicator_card.__name__ = 'read_indicator_card'
    _fn_read_indicator_card.__doc__ = "Rectify and read the numeral on an indicator card ('left' or 'middle') from a camera."
    _fn_aggregate_readings = decide
    _fn_aggregate_readings.__name__ = 'aggregate_readings'
    _fn_aggregate_readings.__doc__ = 'Combine weighted multi-view card readings into a consensus count.'
    _fn_home_clearance = home_margin
    _fn_home_clearance.__name__ = 'home_clearance'
    _fn_home_clearance.__doc__ = 'Check orientation clearance of arm relative to initial state s0.'
    _fn_grip_plunger = grip_cap
    _fn_grip_plunger.__name__ = 'grip_plunger'
    _fn_grip_plunger.__doc__ = 'Approach and close around a plunger cap rim at xy.'
    _fn_cycle_press = cycles
    _fn_cycle_press.__name__ = 'cycle_press'
    _fn_cycle_press.__doc__ = 'With the cap held, lift to arm the stroke and execute n press-and-return cycles.'
    _fn_release_plunger = release
    _fn_release_plunger.__name__ = 'release_plunger'
    _fn_release_plunger.__doc__ = 'Open and retract cleanly from a held plunger cap.'
    _fn_hold_plunger = hold_cap
    _fn_hold_plunger.__name__ = 'hold_plunger'
    _fn_hold_plunger.__doc__ = 'Acquire and hold a plunger cap from its initial state.'
    return {'queries': {'workspace_info': workspace_info, 'read_indicator_card': _fn_read_indicator_card, 'aggregate_readings': _fn_aggregate_readings, 'home_clearance': _fn_home_clearance}, 'actions': {'grip_plunger': _fn_grip_plunger, 'cycle_press': _fn_cycle_press, 'release_plunger': _fn_release_plunger, 'hold_plunger': _fn_hold_plunger}, 'values': _value_getters}


def _build_clamped_exchange(robo, emit, inputs):
    print = emit
    def P(*a):
        print(*a, flush=True)


    MAT_Z = 0.770


    TABLE_Z = 0.765


    BLOCK = 0.035


    BTN = (0.0, -0.30)


    ABOVE_Z = 0.870


    CAP_GRIP_Z = 0.794


    CAP_UP = 0.010


    CAP_DOWN = 0.010


    CLAMP_TCP = (0.1278, -0.2320, 0.7991)


    CLAMP_ORI = dict(pitch=10.1, yaw=10.3, roll=7.0)


    CLAMP_PRE_OPENING = 0.25


    WEDGE_XY = (0.063, -0.30)   # block centre on the table: its left face ~1.5 cm from the cap skirt (r 3.03 cm); the finger pushes it there


    def cam(camera='cam_head'):
        m = robo.camera_meta(camera)
        return np.array(m['intrinsic_matrix'], float), np.array(m['extrinsic_matrix'], float)


    def ray_plane(K, T, r, c, z0):
        d = np.array([(c - K[0, 2]) / K[0, 0], -(r - K[1, 2]) / K[1, 1], -1.0])
        d = T[:3, :3] @ d
        o = T[:3, 3]
        s = (z0 - o[2]) / d[2]
        return o + s * d


    def blobs(mask, min_area):
        lab, n = ndi.label(mask)
        out = []
        for i in range(1, n + 1):
            rr, cc = np.nonzero(lab == i)
            if len(rr) >= min_area:
                out.append((len(rr), float(rr.mean()), float(cc.mean())))
        out.sort(reverse=True)
        return out


    def red_mask(img):
        a = img.astype(int)
        R, G, B = a[..., 0], a[..., 1], a[..., 2]
        return (R > 190) & (G < 120) & (B < 120) & (np.abs(G - B) < 22) & (R - G > 110)


    def head_blocks():
        img = robo.image('cam_head')
        K, T = cam('cam_head')
        found = []
        for area, r, c in blobs(red_mask(img), 120)[:4]:
            p = ray_plane(K, T, r, c, MAT_Z + 0.025)
            if -0.35 < p[0] < 0.35 and -0.35 < p[1] < 0.0:
                found.append((area, p[:2]))
        return [f[1] for f in found[:2]], found


    def norm_yaw(y):
        while y > 45:
            y -= 90
        while y < -45:
            y += 90
        return y


    def mv(arm, xyz, grip=robo.KEEP, path='line', **ori):
        m = robo.move_to([float(v) for v in xyz], arm=arm, gripper=grip, path=path, **ori)
        if not m.reached or m.note or m.blocked or m.ik_error:
            P(f'  move {arm} -> {np.round(xyz, 4).tolist()} {ori} reached={m.reached} final={m.final_xyz} '
              f'dist={m.dist_to_target_m} ori={m.orientation_error_deg} blocked={m.blocked} note={m.note} ik={m.ik_error} steps={m.steps_used}')
        return m


    def wrist_fit(arm, guess, top_z):
        """Red pixels of the wrist image (looking down) projected onto the block-top plane; the blob nearest
        guess, fitted with a rectangle: (centre xy, yaw of a side in degrees) or None."""
        camn = f'cam_{arm}_wrist'
        img = robo.image(camn)
        K, T = cam(camn)
        lab, n = ndi.label(red_mask(img))
        best = None
        for i in range(1, n + 1):
            rr, cc = np.nonzero(lab == i)
            if len(rr) < 150:
                continue
            d = np.stack([(cc - K[0, 2]) / K[0, 0], -(rr - K[1, 2]) / K[1, 1], -np.ones_like(rr, dtype=float)])
            d = T[:3, :3] @ d
            sc = (top_z - T[2, 3]) / d[2]
            pts = (T[:3, 3][:, None] + sc * d)[:2].T
            c = pts.mean(axis=0)
            dist = float(np.hypot(c[0] - guess[0], c[1] - guess[1]))
            if dist < 0.04 and (best is None or dist < best[0]):
                best = (dist, pts)
        if best is None:
            return None
        (cx, cy), (w, h), ang = cv2.minAreaRect((best[1] * 1000.0).astype(np.float32))
        P(f'  wrist fit {arm}: ({cx / 1000:.4f}, {cy / 1000:.4f}) side {w:.0f}x{h:.0f} mm angle {ang:.1f}')
        if not (25 < w < 45 and 25 < h < 45):
            return None
        return np.array([cx / 1000.0, cy / 1000.0]), float(ang)


    def refine_block(arm, guess, top_z=MAT_Z + BLOCK):
        best = None
        for prompt in ('the red block', 'the red cube', 'red block'):
            s = robo.locate(prompt, camera=f'cam_{arm}_wrist')
            if s.found and s.center_xyz is not None:
                d = float(np.hypot(s.center_xyz[0] - guess[0], s.center_xyz[1] - guess[1]))
                if d < 0.035 and (best is None or d < best[0]):
                    best = (d, np.array(s.center_xyz[:2]), s.grasp_yaw, s)
                if best is not None and best[0] < 0.015:
                    break
        if best is None:
            f = wrist_fit(arm, guess, top_z)
            if f is not None:
                P(f'  refine {arm}: locate found nothing near {np.round(guess, 3).tolist()}; colour fit {np.round(f[0], 4).tolist()} yaw {f[1]:.1f}')
                return f
            P(f'  refine {arm}: nothing near {np.round(guess, 3).tolist()}')
            return np.array(guess, float), None
        P(f'  refine {arm}: {np.round(best[1], 4).tolist()} yaw {best[2]} (moved {best[0]:.3f}) views {best[3].views}')
        return best[1], best[2]


    def pick(arm, guess, surface_z, yaw_offset=0.0):
        """Grasp the block near guess across two faces.  A closed width near the block's diagonal (fingers
        on the corners) gets a re-grasp turned 45 deg, then one from a colour fit of the wrist image."""
        grasp_z = surface_z + BLOCK - 0.013
        top_z = surface_z + BLOCK
        mv(arm, [guess[0], guess[1], 0.88], robo.OPEN, path='auto', pitch=90, yaw=yaw_offset, roll=0)
        xy, gyaw = refine_block(arm, guess, top_z)
        yaw = (norm_yaw(gyaw) if gyaw is not None else 0.0) + yaw_offset
        for attempt in range(3):
            mv(arm, [xy[0], xy[1], grasp_z + 0.03], robo.OPEN, pitch=90, yaw=yaw, roll=0)
            mv(arm, [xy[0], xy[1], grasp_z], robo.OPEN, pitch=90, yaw=yaw, roll=0)
            g = robo.set_gripper(arm, robo.CLOSE)
            w = g.width_m or 0.0
            P(f'  grasp {arm} at {np.round(xy, 4).tolist()} yaw {yaw:.1f}: holding={g.holding} width={w}')
            if g.holding and 0.028 < w < 0.0465:
                mv(arm, [xy[0], xy[1], 0.86], robo.CLOSE)
                return xy
            if g.holding and 0.028 < w < 0.055 and attempt == 2:
                mv(arm, [xy[0], xy[1], 0.86], robo.CLOSE)
                return xy
            robo.set_gripper(arm, robo.OPEN)
            if g.holding and 0.0465 <= w < 0.055 and attempt == 0:
                yaw = norm_yaw(yaw + 45.0 - yaw_offset) + yaw_offset
                mv(arm, [xy[0], xy[1], grasp_z + 0.03], robo.OPEN)
                continue
            mv(arm, [xy[0], xy[1], 0.88], robo.OPEN)
            f = wrist_fit(arm, xy, top_z)
            if f is not None:
                xy, yaw = f[0], norm_yaw(f[1]) + yaw_offset
            else:
                xy, gyaw = refine_block(arm, xy, top_z)
                yaw = (norm_yaw(gyaw) if gyaw is not None else yaw - yaw_offset) + yaw_offset
        raise RuntimeError(f'could not grasp the block near {guess}')


    def place(arm, xy, surface_z, yaw=None):
        rel = surface_z + BLOCK - 0.013 + 0.004
        ori = dict(pitch=90) if yaw is None else dict(pitch=90, yaw=yaw, roll=0)
        mv(arm, [xy[0], xy[1], 0.86], robo.CLOSE, path='auto', **ori)
        mv(arm, [xy[0], xy[1], rel + 0.03], robo.CLOSE)
        m = mv(arm, [xy[0], xy[1], rel], robo.CLOSE)
        P(f'  placed {arm} at {np.round(xy, 4).tolist()} final {m.final_xyz}')
        robo.set_gripper(arm, robo.OPEN)
        mv(arm, [xy[0], xy[1], 0.86], robo.OPEN)


    def fine(arm, xyz):
        m = robo.move_to([float(v) for v in xyz], arm=arm, gripper=robo.CLOSE, path='line')
        if m.dist_to_target_m > 0.0015 and not m.truncated:
            m = robo.move_to([float(v) for v in xyz], arm=arm, gripper=robo.CLOSE, path='line')
        return m


    def grip_cap(arm, yaw=90):
        x, y = BTN
        ori = dict(pitch=90, yaw=yaw, roll=0)
        for attempt in range(2):
            if robo.state().arm(arm).gripper < 0.95:
                robo.set_gripper(arm, robo.OPEN)
            a = mv(arm, [x, y, ABOVE_Z], robo.OPEN, path='auto', **ori)
            d = mv(arm, [x, y, CAP_GRIP_Z], robo.OPEN, **ori)
            if abs(d.final_xyz[2] - CAP_GRIP_Z) > 0.0015:
                d = mv(arm, [x, y, CAP_GRIP_Z], robo.OPEN, **ori)
            g = robo.set_gripper(arm, robo.CLOSE)
            sa = robo.state().arm(arm)
            P(f'  grip cap {arm}: tcp {np.round(sa.tcp_pos, 4).tolist()} holding {g.holding} width {g.width_m}')
            if g.holding and g.width_m and 0.045 < g.width_m < 0.075:
                return sa.tcp_pos[2]
            robo.set_gripper(arm, robo.OPEN)
            mv(arm, [x, y, ABOVE_Z], robo.OPEN, **ori)
        return None


    def cap_up(arm, zg):
        fine(arm, [BTN[0], BTN[1], zg + 0.5 * CAP_UP])
        return fine(arm, [BTN[0], BTN[1], zg + CAP_UP])


    def cap_down(arm, zg):
        return fine(arm, [BTN[0], BTN[1], zg - CAP_DOWN])


    def release_cap(arm):
        robo.set_gripper(arm, robo.OPEN)
        mv(arm, [BTN[0], BTN[1], ABOVE_Z], robo.OPEN)


    def home_margin(arm, s0):
        st = robo.state().arm(arm)
        a0 = s0.arm(arm)
        dp = [st.eef_pos[i] - a0.eef_pos[i] for i in range(3)]
        return dp, quat_angle_deg(st.eef_quat, a0.eef_quat)


    def head_mat_near(xy, radius=0.05):
        img = robo.image('cam_head').astype(int)
        K, T = cam('cam_head')
        R, G, B = img[..., 0], img[..., 1], img[..., 2]
        beige = (R > 190) & (G > 170) & (B > 130) & (R - B > 25) & (R - B < 90)
        rows, cols = np.nonzero(beige)
        if len(rows) == 0:
            return None
        rows, cols = rows[::2].astype(float), cols[::2].astype(float)
        d = np.stack([(cols - K[0, 2]) / K[0, 0], -(rows - K[1, 2]) / K[1, 1], -np.ones_like(rows)])
        d = T[:3, :3] @ d
        s = (MAT_Z - T[2, 3]) / d[2]
        pts = (T[:3, 3][:, None] + s * d)[:2].T
        near = pts[np.hypot(pts[:, 0] - xy[0], pts[:, 1] - xy[1]) < radius]
        if len(near) < 30:
            return None
        return np.median(near, axis=0)


    def place_wedge():
        """After the swap: the rightmost block goes onto the table against the cap's right side."""
        pos, raw = head_blocks()
        P('blobs before the wedge', [(a, np.round(p, 3).tolist()) for a, p in raw])
        if not pos:
            P('no block seen for the wedge')
            return False
        wedge = max(pos, key=lambda p: p[0])
        pick('right', wedge, MAT_Z, yaw_offset=90.0)
        place('right', WEDGE_XY, TABLE_Z, yaw=90)
        mv('right', [WEDGE_XY[0], WEDGE_XY[1], 0.92], robo.OPEN)
        # check it from straight above: where it lies and whether its faces are square to x
        for attempt in range(2):
            xy, gyaw = refine_block('right', WEDGE_XY, TABLE_Z + BLOCK)
            turn = abs(norm_yaw(gyaw)) if gyaw is not None else 0.0
            off = float(np.hypot(xy[0] - WEDGE_XY[0], xy[1] - WEDGE_XY[1]))
            P(f'  wedge at {np.round(xy, 4).tolist()} (off {off:.4f}) turned {turn:.1f}')
            if off < 0.007 and turn < 12:
                break
            pick('right', xy, TABLE_Z, yaw_offset=90.0)
            place('right', WEDGE_XY, TABLE_Z, yaw=90)
            mv('right', [WEDGE_XY[0], WEDGE_XY[1], 0.92], robo.OPEN)
        return True


    def clamp_ready(s0):
        """Right arm to the clamp pose with the gripper part-open (the -x finger right of the block)."""
        robo.set_gripper('right', robo.CLOSE)
        robo.set_gripper('right', robo.OPEN, opening=CLAMP_PRE_OPENING)
        cx, cy, cz = CLAMP_TCP
        mv('right', [cx, cy, cz + 0.04], robo.KEEP, path='auto', **CLAMP_ORI)
        m = mv('right', [cx, cy, cz], robo.KEEP, **CLAMP_ORI)
        dp, ang = home_margin('right', s0)
        st = robo.state().arm('right')
        P(f'  clamp pose: final {m.final_xyz} reached {m.reached}; link6 offset {np.round(dp, 4).tolist()} '
          f'angle {ang:.1f}; opening {st.gripper:.3f}')
        return m


    def clamp(s0):
        g = robo.set_gripper('right', robo.OPEN)
        dp, ang = home_margin('right', s0)
        P(f'  clamp: opening {robo.state().arm("right").gripper:.3f} (1.0 = missed the block); '
          f'link6 offset {np.round(dp, 4).tolist()} angle {ang:.1f}')
    _value_getters = {
        'table_z': (lambda: TABLE_Z),
        'mat_z': (lambda: MAT_Z),
        'approach_z': (lambda: ABOVE_Z),
        'block_spec': (lambda: BLOCK),
        'retainer_xy': (lambda: BTN),
        'cap_grip_z': (lambda: CAP_GRIP_Z),
        'cap_up_z': (lambda: CAP_UP),
        'cap_down_z': (lambda: CAP_DOWN),
        'wedge_xy': (lambda: WEDGE_XY),
    }
    def workspace_info():
        """Return current nominal workspace geometry and live episode-local skill state."""
        return {k: g() for k, g in _value_getters.items()}
    _fn_detect_blocks_head = head_blocks
    _fn_detect_blocks_head.__name__ = 'detect_blocks_head'
    _fn_detect_blocks_head.__doc__ = 'Detect target tabletop blocks from the head camera.'
    _fn_detect_mat_region = head_mat_near
    _fn_detect_mat_region.__name__ = 'detect_mat_region'
    _fn_detect_mat_region.__doc__ = 'Detect a target mat/pad region near xy within radius.'
    _fn_home_clearance = home_margin
    _fn_home_clearance.__name__ = 'home_clearance'
    _fn_home_clearance.__doc__ = 'Measure arm clearance margin from initial state s0.'
    _fn_pick_block = pick
    _fn_pick_block.__name__ = 'pick_block'
    _fn_pick_block.__doc__ = 'Grasp a block near guess across opposing faces on surface_z (auto-retries 45 deg if corner-gripped).'
    _fn_place_block = place
    _fn_place_block.__name__ = 'place_block'
    _fn_place_block.__doc__ = 'Place a held block at xy on surface_z with optional yaw.'
    _fn_grip_cap = grip_cap
    _fn_grip_cap.__name__ = 'grip_cap'
    _fn_grip_cap.__doc__ = 'Grasp the spring-loaded retainer cap with arm.'
    _fn_raise_cap = cap_up
    _fn_raise_cap.__name__ = 'raise_cap'
    _fn_raise_cap.__doc__ = 'Lift the held retainer cap to release clearance.'
    _fn_lower_cap = cap_down
    _fn_lower_cap.__name__ = 'lower_cap'
    _fn_lower_cap.__doc__ = 'Lower the held retainer cap back down.'
    _fn_release_cap = release_cap
    _fn_release_cap.__name__ = 'release_cap'
    _fn_release_cap.__doc__ = 'Release and retract from the retainer cap.'
    _fn_prepare_clamp = clamp_ready
    _fn_prepare_clamp.__name__ = 'prepare_clamp'
    _fn_prepare_clamp.__doc__ = 'Move the clamping arm to its pre-contact ready pose.'
    _fn_apply_clamp = clamp
    _fn_apply_clamp.__name__ = 'apply_clamp'
    _fn_apply_clamp.__doc__ = 'Close the clamping arm to hold the adjacent block in place.'
    _fn_place_wedge_block = place_wedge
    _fn_place_wedge_block.__name__ = 'place_wedge_block'
    _fn_place_wedge_block.__doc__ = 'Place the remaining block flush against the retainer cap side.'
    return {'queries': {'workspace_info': workspace_info, 'detect_blocks_head': _fn_detect_blocks_head, 'detect_mat_region': _fn_detect_mat_region, 'home_clearance': _fn_home_clearance}, 'actions': {'pick_block': _fn_pick_block, 'place_block': _fn_place_block, 'grip_cap': _fn_grip_cap, 'raise_cap': _fn_raise_cap, 'lower_cap': _fn_lower_cap, 'release_cap': _fn_release_cap, 'prepare_clamp': _fn_prepare_clamp, 'apply_clamp': _fn_apply_clamp, 'place_wedge_block': _fn_place_wedge_block}, 'values': _value_getters}


def _build_tool_striking(robo, emit, inputs):
    print = emit
    _bind_mallet_ARM = inputs.get('working_arm', 'left')
    ARM = _bind_mallet_ARM
    RX = None
    origin = None
    CHAIN = (
        ((0.0, 0.0, 0.0605), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        ((0.02, 0.0, 0.04), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
        ((-0.264, 0.0, 0.0), (3.1416, 0.0, 0.0), (0.0, 1.0, 0.0)),
        ((0.245, 0.0, -0.056), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
        ((0.06775, 0.0005, -0.0865), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        ((0.02895, 0.0, 0.0865), (-3.1416, 0.0, 0.0), (1.0, 0.0, 0.0)),
    )


    LIMITS = ((-3.1, 3.1), (-0.2, 3.1), (0.0, 3.1), (-1.75, 1.75), (-1.52, 1.52), (-3.1, 3.1))


    BASES = {"left": ((-0.3, -0.45, 0.765), 1.5710982518), "right": ((0.3, -0.45, 0.765), 1.5710982518)}


    TABLE_Z = 0.765


    TCP_OFF = 0.145


    TIP_OFF = 0.158


    def rx(a):
        c, s = math.cos(a), math.sin(a)
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


    def ry(a):
        c, s = math.cos(a), math.sin(a)
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


    def rz(a):
        c, s = math.cos(a), math.sin(a)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


    def axis_angle(axis, angle):
        x, y, z = axis
        c, s, t = math.cos(angle), math.sin(angle), 1.0 - math.cos(angle)
        return np.array([[t * x * x + c, t * x * y - s * z, t * x * z + s * y],
                         [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
                         [t * x * z - s * y, t * y * z + s * x, t * z * z + c]])


    def homog(rot, pos):
        out = np.eye(4)
        out[:3, :3] = rot
        out[:3, 3] = pos
        return out


    ORIGINS = [homog(rz(rpy[2]) @ ry(rpy[1]) @ rx(rpy[0]), xyz) for xyz, rpy, ax in CHAIN]


    AXES = [np.array(ax, dtype=float) for xyz, rpy, ax in CHAIN]


    BASE_T = {arm: homog(rz(yw), xyz) for arm, (xyz, yw) in BASES.items()}


    def frames(arm, q):
        t = BASE_T[arm]
        out = []
        for origin, axis, angle in zip(ORIGINS, AXES, q):
            t = t @ origin @ homog(axis_angle(axis, float(angle)), (0.0, 0.0, 0.0))
            out.append(t)
        return out


    def fk(arm, q):
        return frames(arm, q)[-1]


    def orient(pitch, yaw, roll=0.0):
        return rz(math.radians(90.0 + yaw)) @ ry(math.radians(pitch)) @ rx(math.radians(roll))


    def rotvec(rot):
        c = (np.trace(rot) - 1.0) / 2.0
        ang = math.acos(max(-1.0, min(1.0, c)))
        if ang < 1e-9:
            return np.zeros(3)
        w = np.array([rot[2, 1] - rot[1, 2], rot[0, 2] - rot[2, 0], rot[1, 0] - rot[0, 1]])
        s = math.sin(ang)
        if s < 1e-6:
            ax = np.sqrt(np.maximum(np.diag(rot) + 1.0, 0.0) / 2.0)
            ax = ax * np.sign(w + (w == 0))
            return ax / np.linalg.norm(ax) * ang
        return w / (2 * s) * ang


    def rot_err_deg(a, b):
        c = (np.trace(a.T @ b) - 1.0) / 2.0
        return math.degrees(math.acos(max(-1.0, min(1.0, c))))


    def slerp(a, b, t):
        rv = rotvec(a.T @ b)
        ang = float(np.linalg.norm(rv))
        if ang < 1e-9:
            return a.copy()
        return a @ axis_angle(rv / ang, ang * t)


    def jacobian(arm, q, off):
        fr = frames(arm, q)
        end = fr[-1]
        point = end[:3, 3] + end[:3, 0] * off
        jac = np.zeros((6, 6))
        for i, (t, axis) in enumerate(zip(fr, AXES)):
            a = t[:3, :3] @ axis
            jac[:3, i] = np.cross(a, point - t[:3, 3])
            jac[3:, i] = a
        return jac, end


    def collides(arm, q):
        fr = frames(arm, q)
        for t in fr[1:]:
            p = t[:3, 3]
            if p[2] < TABLE_Z + 0.015 and -0.73 <= p[0] <= 0.73 and -0.63 <= p[1] <= 0.53:
                return True
        tip = fr[-1][:3, 3] + fr[-1][:3, 0] * TIP_OFF
        return bool(tip[2] < TABLE_Z + 0.002)


    LO = np.array([v[0] for v in LIMITS])


    HI = np.array([v[1] for v in LIMITS])


    def ik(arm, target, seed, iters=150):
        """Damped least squares, the library's solver (same gains and tolerances)."""
        q = np.array(seed, dtype=float)
        for _ in range(iters):
            jac, end = jacobian(arm, q, TCP_OFF)
            point = end[:3, 3] + end[:3, 0] * TCP_OFF
            dp = target[:3, 3] - point
            dr = rotvec(target[:3, :3] @ end[:3, :3].T)
            if np.linalg.norm(dp) < 0.0005 and math.degrees(np.linalg.norm(dr)) < 0.25:
                break
            err = np.concatenate([dp, 0.2 * dr])
            j = jac.copy()
            j[3:] *= 0.2
            step = j.T @ np.linalg.solve(j @ j.T + 0.0004 * np.eye(6), err)
            n = float(np.linalg.norm(step))
            if n > 0.25:
                step *= 0.25 / n
            q = np.clip(q + step, LO, HI)
        end = fk(arm, q)
        point = end[:3, 3] + end[:3, 0] * TCP_OFF
        pe = float(np.linalg.norm(target[:3, 3] - point))
        re = rot_err_deg(target[:3, :3], end[:3, :3])
        return q, pe, re


    def ik_ok(arm, target, seed):
        q, pe, re = ik(arm, target, seed)
        return (pe <= 0.002 and re <= 1.0 and not collides(arm, q)), q


    SEEDS = [[0.0, 1.6, 1.4, -1.2, 0.0, 0.0], [-0.4, 2.0, 1.6, -1.3, 0.0, 0.0], [0.4, 1.2, 1.0, -0.8, 0.0, 0.0],
             [-0.8, 1.8, 1.5, -1.2, 0.0, 0.0], [0.8, 1.8, 1.5, -1.2, 0.0, 0.0]]


    def solve_pose(arm, target, seeds):
        for s in seeds:
            ok, q = ik_ok(arm, target, s)
            if ok:
                return q
        return None


    def line_ok(arm, q0, target):
        """The library's straight-line path from joints q0 to the target pose: joints at the end, or None."""
        start = fk(arm, q0)
        p0 = start[:3, 3] + start[:3, 0] * TCP_OFF
        dist = float(np.linalg.norm(target[:3, 3] - p0))
        turn = rot_err_deg(start[:3, :3], target[:3, :3])
        n = max(1, math.ceil(dist / 0.02), math.ceil(turn / 8.0))
        q = np.array(q0, dtype=float)
        for k in range(1, n + 1):
            t = k / n
            way = homog(slerp(start[:3, :3], target[:3, :3], t), p0 + (target[:3, 3] - p0) * t)
            ok, q1 = ik_ok(arm, way, q)
            if not ok or float(np.max(np.abs(q1 - q))) > 0.6:
                return None
            q = q1
        return q


    def cam(camera):
        m = robo.camera_meta(camera)
        return np.array(m["intrinsic_matrix"], dtype=float), np.array(m["extrinsic_matrix"], dtype=float)


    def ray(camera_km, row, col):
        k, e = camera_km
        v = np.array([(col - k[0, 2]) / k[0, 0], -(row - k[1, 2]) / k[1, 1], -1.0])
        d = e[:3, :3] @ v
        return e[:3, 3], d / np.linalg.norm(d)


    def project(camera_km, xyz):
        k, e = camera_km
        local = (np.asarray(xyz, float) - e[:3, 3]) @ e[:3, :3]
        depth = -local[2]
        return -k[1, 1] * local[1] / depth + k[1, 2], k[0, 0] * local[0] / depth + k[0, 2], depth


    def triangulate(c1, rc1, c2, rc2):
        o1, d1 = ray(c1, rc1[0], rc1[1])
        o2, d2 = ray(c2, rc2[0], rc2[1])
        a = np.stack([d1, -d2], axis=1)
        t = np.linalg.lstsq(a, o2 - o1, rcond=None)[0]
        p1 = o1 + t[0] * d1
        p2 = o2 + t[1] * d2
        return (p1 + p2) / 2, float(np.linalg.norm(p1 - p2))


    def fmt(v, n=3):
        return "(" + ", ".join(f"{float(x):.{n}f}" for x in v) + ")"


    def state_arm():
        s = robo.state()
        return s.left if ARM == "left" else s.right


    HIT_X = [0.147, 0.104, 0.062, 0.019, -0.022, -0.066, -0.109, -0.152]


    STRIKE_YS = [0.005, 0.015, -0.005, 0.025]


    HEAD_REST_Z = 0.779      # ball centre of the mallet lying on the table


    BALL_R = 0.013


    L_GRIP = 0.05            # grasp point from the ball centre along the handle


    Z_STRIKE = 0.807         # ball centre over a key: beat points (+-1 cm) 1-3.6 cm above the key's hit point (0.779)


    Z_HOVER = 0.870


    BASE_XY = np.array(BASES[ARM][0][:2])


    HEAD = cam("cam_head")


    def key_point(i, ly):
        return origin + RX @ np.array([HIT_X[i], ly])


    GP = 60.0


    def wrap(deg):
        return (deg + 180.0) % 360.0 - 180.0


    def grasp_at(head_xy, hdir):
        g = head_xy + L_GRIP * hdir
        yaw_g = wrap(math.degrees(math.atan2(hdir[1], hdir[0])) + 90.0)
        m = robo.move_to([g[0], g[1], 0.86], arm=ARM, pitch=GP, yaw=yaw_g, gripper=robo.OPEN)
        print("pregrasp", m.reached, fmt(m.final_xyz), m.steps_used, m.note, m.ik_error)
        m = robo.move_to([g[0], g[1], 0.788], arm=ARM, pitch=GP, yaw=yaw_g, path="line")
        print("descend", m.reached, fmt(m.final_xyz), m.steps_used, m.blocked)
        gr = robo.set_gripper(ARM, robo.CLOSE)
        print("close", gr.holding, round(gr.opening, 3), gr.width_m)
        return gr


    def wrist_correct(h_loc):
        """Re-measure the head offset in the hand from the ball in the wrist image (pivot about the closing axis,
        slide along the handle).  Returns the new offset or the old one."""
        camera = "cam_left_wrist" if ARM == "left" else "cam_right_wrist"
        sg = robo.segment("pink ball", camera)
        if not (sg.found and sg.score is not None and sg.score > 0.4 and sg.box is not None):
            print("   wrist: no ball mask")
            return h_loc
        x0, y0, x1, y1 = [float(v) for v in sg.box]
        w = x1 - x0
        hgt = y1 - y0
        if not (50 <= w <= 220):
            print("   wrist: ball box width", round(w), "rejected")
            return h_loc
        if y0 <= 2.0:
            rc = y1 - w / 2.0          # cut by the top of the image: the bottom edge and the width are right
        elif 0.8 <= hgt / w <= 1.25:
            rc = (y0 + y1) / 2.0
        else:
            print("   wrist: ball box", round(w), "x", round(hgt), "not round, rejected")
            return h_loc
        cc = (x0 + x1) / 2.0
        rad = w / 2.0
        s_now = state_arm()
        wr = cam(camera)
        f6 = fk(ARM, s_now.joints)
        tcp_now = f6[:3, 3] + f6[:3, 0] * TCP_OFF
        R6 = f6[:3, :3]
        kf = wr[0][0, 0]

        def predict(h):
            r_, c_, d_ = project(wr, tcp_now + R6 @ h)
            return r_, c_, kf * BALL_R / d_

        r0, c0, rad0 = predict(h_loc)
        err0 = (r0 - rc) ** 2 + 0.25 * (c0 - cc) ** 2 + (rad0 - rad) ** 2
        best = (err0, h_loc)
        for b in np.arange(-25.0, 25.01, 1.0):
            rb = ry(math.radians(b))
            for sc in np.arange(0.84, 1.161, 0.02):
                h = sc * (rb @ h_loc)
                r_, c_, rad_ = predict(h)
                e = (r_ - rc) ** 2 + 0.25 * (c_ - cc) ** 2 + (rad_ - rad) ** 2
                if e < best[0]:
                    best = (e, h)
        e1, h1 = best
        # refine around the best
        for b in np.arange(-1.0, 1.01, 0.25):
            rb = ry(math.radians(b))
            for sc in np.arange(0.985, 1.0151, 0.005):
                h = sc * (rb @ h1)
                r_, c_, rad_ = predict(h)
                e = (r_ - rc) ** 2 + 0.25 * (c_ - cc) ** 2 + (rad_ - rad) ** 2
                if e < best[0]:
                    best = (e, h)
        e1, h1 = best
        shift = float(np.linalg.norm(R6 @ (h1 - h_loc)))
        print(f"   wrist: ball px ({rc:.0f},{cc:.0f}) r {rad:.0f}; model ({r0:.0f},{c0:.0f}) r {rad0:.0f}; fit err {e1:.0f}; head shift {shift * 1000:.1f} mm (z {float((R6 @ (h1 - h_loc))[2]) * 1000:+.1f})")
        if e1 < 80 and 0.002 < shift < 0.025:
            return h1
        return h_loc


    def plan_key(i, q_now, h_loc, roll):
        """(pitch, yaw, strike pose, hover pose, joints at hover) reachable by straight lines from q_now."""
        for ly in STRIKE_YS:
            kxy = key_point(i, ly)
            rr = kxy - BASE_XY
            phi = math.atan2(rr[1], rr[0])
            for pitch in (70.0, 65.0, 60.0, 55.0, 50.0, 45.0):
                for dphi in (0.0, 8.0, -8.0, 16.0, -16.0, 24.0, -24.0):
                    yaw = wrap(math.degrees(phi + math.radians(dphi)) - 90.0)
                    R = orient(pitch, yaw, roll)
                    off = R @ h_loc
                    ts = np.array([kxy[0] - off[0], kxy[1] - off[1], Z_STRIKE - off[2]])
                    th = np.array([kxy[0] - off[0], kxy[1] - off[1], Z_HOVER - off[2]])
                    T_h = homog(R, th)
                    T_s = homog(R, ts)
                    q_h = solve_pose(ARM, T_h, [q_now] + SEEDS)
                    if q_h is None:
                        continue
                    q_s = line_ok(ARM, q_h, T_s)
                    if q_s is None:
                        continue
                    if line_ok(ARM, q_s, T_h) is None:
                        continue
                    return pitch, yaw, ts, th, q_h, ly
        return None


    def go(xyz, pitch, yaw, path, roll):
        m = robo.move_to(list(xyz), arm=ARM, pitch=pitch, yaw=yaw, roll=roll, gripper=robo.CLOSE, path=path)
        if m.ik_error and path == "line":
            print("   line refused:", m.ik_error[:80], "-> auto")
            m = robo.move_to(list(xyz), arm=ARM, pitch=pitch, yaw=yaw, roll=roll, gripper=robo.CLOSE, path="auto")
        return m


    def instrument_frame(X):
        nonlocal RX, origin
        theta = math.radians(X.long_axis_deg + 180.0 + 3.4)
        while theta > math.radians(225):
            theta -= 2 * math.pi
        while theta < math.radians(135):
            theta += 2 * math.pi
        RX = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
        origin = np.array(X.center_xyz[:2]) - RX @ np.array([-0.001, -0.007])
        print("xylophone origin", fmt(origin), "theta", round(math.degrees(theta), 2))
        return {'origin': origin, 'rotation': RX}


    def acquire(head, hd):
        gr = grasp_at(head, hd)
        st = state_arm()
        q_g = np.array(st.joints)
        Rg = fk(ARM, q_g)[:3, :3]
        tcp_g = np.array(st.tcp_pos)
        roll_g = st.roll
        h_local = Rg.T @ (np.array([head[0], head[1], HEAD_REST_Z]) - tcp_g)
        print("grasp tcp", fmt(tcp_g), "angles", round(st.pitch, 1), round(st.yaw, 1), round(roll_g, 1), "h_local", fmt(h_local))
        m = robo.move_to([tcp_g[0], tcp_g[1], 0.875], arm=ARM, gripper=robo.CLOSE, path="line")
        print("lift", m.reached, fmt(m.final_xyz), m.steps_used)

        # ------------------------------------------------------------------ check the head in the hand: head + wrist cameras
        st = state_arm()
        R_now = fk(ARM, st.joints)[:3, :3]
        pred = np.array(st.tcp_pos) + R_now @ h_local
        WR = cam("cam_left_wrist" if ARM == "left" else "cam_right_wrist")
        sh = robo.segment("pink ball", "cam_head")
        sw = robo.segment("pink ball", "cam_left_wrist" if ARM == "left" else "cam_right_wrist")
        if sh.found and sw.found:
            p, gap = triangulate(HEAD, sh.centroid, WR, sw.centroid)
            dd = float(np.linalg.norm(p - pred))
            print("head after lift: predicted", fmt(pred), "triangulated", fmt(p), "gap", round(gap, 4), "diff", round(dd, 4))
            if gap < 0.004 and 0.003 < dd < 0.04:
                h_local = R_now.T @ (p - np.array(st.tcp_pos))
                h_local[1] = 0.0          # the ball is on the handle's axis, centred between the pads
                print("  h_local from the cameras", fmt(h_local))
        else:
            print("head after lift: predicted", fmt(pred), "no triangulation", sh.found, sw.found)
        print("grasp distance", round(float(np.linalg.norm(h_local)), 4), "gripper", round(st.gripper, 3))
        return {'head_offset': h_local, 'roll': roll_g, 'gripper': gr}


    def strike_key(i, h_local, roll):
        t1 = time.time()
        q_now = np.array(state_arm().joints)
        pl = plan_key(i, q_now, h_local, roll)
        if pl is None:
            print(f"key {i}: no plan")
            return None
        pitch, yaw, ts, th, q_h, ly = pl
        m = go(th, pitch, yaw, "auto", roll)
        print(f"key {i}: ly {ly} pitch {pitch} yaw {yaw:.1f} hover {m.reached} {fmt(m.final_xyz)} steps {m.steps_used} ({time.time() - t1:.1f}s)")
        h_new = wrist_correct(h_local)
        if h_new is not h_local:
            h_local = h_new
            pl2 = plan_key(i, np.array(state_arm().joints), h_local, roll)
            if pl2 is not None:
                pitch, yaw, ts, th, q_h, ly = pl2
                m = go(th, pitch, yaw, "line", roll)
                print(f"   re-hover {m.reached} {fmt(m.final_xyz)} steps {m.steps_used}")
        m = go(ts, pitch, yaw, "line", roll)
        print(f"   strike {m.reached} {fmt(m.final_xyz)} steps {m.steps_used} blocked {m.blocked}")
        m = go(th, pitch, yaw, "line", roll)
        st = robo.state()
        print(f"   lift {m.reached} {fmt(m.final_xyz)} steps {m.steps_used} gripper {round(st.left.gripper, 3)} step {st.step}")
        return {'head_offset': h_local, 'last_motion': m, 'state': st}
    _value_getters = {
        'table_z': (lambda: TABLE_Z),
        'working_arm': (lambda: ARM),
        'hit_x': (lambda: HIT_X),
        'strike_ys': (lambda: STRIKE_YS),
        'head_rest_z': (lambda: HEAD_REST_Z),
        'tip_radius': (lambda: BALL_R),
        'grip_offset': (lambda: L_GRIP),
        'strike_z': (lambda: Z_STRIKE),
        'hover_z': (lambda: Z_HOVER),
        'head_state': (lambda: HEAD),
        'grip_point': (lambda: GP),
        'base_xy': (lambda: BASE_XY),
        'tcp_offset': (lambda: TCP_OFF),
        'tip_offset': (lambda: TIP_OFF),
    }
    def workspace_info():
        """Return current nominal workspace geometry and live episode-local skill state."""
        return {k: g() for k, g in _value_getters.items()}
    _fn_calibrate_bar_frame = instrument_frame
    _fn_calibrate_bar_frame.__name__ = 'calibrate_bar_frame'
    _fn_calibrate_bar_frame.__doc__ = 'Register the linear bar-array world frame from its detected pose X.'
    _fn_target_bar_point = key_point
    _fn_target_bar_point.__name__ = 'target_bar_point'
    _fn_target_bar_point.__doc__ = 'Return world XYZ strike point for bar index i with lateral offset ly.'
    _fn_plan_strike = plan_key
    _fn_plan_strike.__name__ = 'plan_strike'
    _fn_plan_strike.__doc__ = 'Plan reachable hover and strike poses for bar index i given striker offset h_loc.'
    _fn_acquire_striker = acquire
    _fn_acquire_striker.__name__ = 'acquire_striker'
    _fn_acquire_striker.__doc__ = 'Grasp a handheld ball-tip striker given head position and handle direction hd.'
    _fn_strike_target = strike_key
    _fn_strike_target.__name__ = 'strike_target'
    _fn_strike_target.__doc__ = 'Hover above bar index i, strike cleanly downward, and rebound.'
    return {'queries': {'workspace_info': workspace_info, 'calibrate_bar_frame': _fn_calibrate_bar_frame, 'target_bar_point': _fn_target_bar_point, 'plan_strike': _fn_plan_strike}, 'actions': {'acquire_striker': _fn_acquire_striker, 'strike_target': _fn_strike_target}, 'values': _value_getters}


def _build_thin_block_flip(robo, emit, inputs):
    print = emit
    T0 = time.time()


    def log_(*a):
        print('[%5.1fs]' % (time.time() - T0), *a)


    TABLE = 0.765


    TW, TT, TH = 0.0449, 0.0328, 0.0647      # tile width (x), thickness, height (standing)


    ROW_Y = -0.15                            # hand row


    BETA = 30.0                              # pitch of the regrasp (pointing towards -x)


    def Rz(a):
        a = math.radians(a); c, s = math.cos(a), math.sin(a)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


    def Ry(a):
        a = math.radians(a); c, s = math.cos(a), math.sin(a)
        return np.array([[c, 0, s], [0, 1.0, 0], [-s, 0, c]])


    def Rx(a):
        a = math.radians(a); c, s = math.cos(a), math.sin(a)
        return np.array([[1.0, 0, 0], [0, c, -s], [0, s, c]])


    def orient(p, y, r):
        return Rz(90 + y) @ Ry(p) @ Rx(r)


    def wrap(d):
        return (d + 180.0) % 360.0 - 180.0


    def angles(R):
        pt = R[:, 0]
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, -pt[2]))))
        if math.hypot(pt[0], pt[1]) < math.sin(math.radians(1.0)):
            jaw = R[:, 1]
            return pitch, wrap(math.degrees(math.atan2(-jaw[1], -jaw[0]))), 0.0
        yaw = math.degrees(math.atan2(pt[1], pt[0])) - 90.0
        rest = orient(pitch, yaw, 0.0).T @ R
        return pitch, wrap(yaw), wrap(math.degrees(math.atan2(rest[2, 1], rest[1, 1])))


    def quat_R(q):
        w, x, y, z = [float(v) for v in q]
        n = math.sqrt(w * w + x * x + y * y + z * z); w, x, y, z = w / n, x / n, y / n, z / n
        return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


    META = robo.camera_meta('cam_head')


    K = np.array(META['intrinsic_matrix'], float)


    E = np.array(META['extrinsic_matrix'], float)


    def project(P):
        pc = E[:3, :3].T @ (np.asarray(P, float) - E[:3, 3])
        d = -pc[2]
        return (K[1, 2] - K[1, 1] * pc[1] / d, K[0, 2] + K[0, 0] * pc[0] / d)


    def box_px(x0, x1, y0, y1, z0, z1):
        pts = [project((x, y, z)) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)]
        rs = [p[0] for p in pts]; cs = [p[1] for p in pts]
        return int(math.floor(min(rs))), int(math.ceil(max(rs))), int(math.floor(min(cs))), int(math.ceil(max(cs)))


    def region_diff(a, b, bx):
        r0, r1, c0, c1 = bx
        r0 = max(r0, 0); c0 = max(c0, 0)
        A = a[r0:r1 + 1, c0:c1 + 1].astype(float); B = b[r0:r1 + 1, c0:c1 + 1].astype(float)
        return float(np.mean(np.abs(A - B))) if A.size else 0.0


    def mv(xyz, arm, grip=0, pitch=None, yaw=None, roll=None, path='line', tag=''):
        r = robo.move_to(list(xyz), arm=arm, gripper=grip, pitch=pitch, yaw=yaw, roll=roll, path=path)
        if not r.reached:
            log_('MOVE', tag, arm, 'not reached', [round(v, 3) for v in r.final_xyz], 'd=%.3f' % r.dist_to_target_m,
                 'rot=%.1f' % r.orientation_error_deg, r.ik_error, r.note, 'blocked' if r.blocked else '')
        return r


    def expose_tile(arm, x, close_gripper=True):
        Z_PUSH = 0.823
        Y_START, Y_END = -0.205, -0.139
        if close_gripper:
            robo.set_gripper(arm, robo.CLOSE)
        before = robo.image('cam_head')
        mv((x, Y_START, 0.875), arm, robo.CLOSE, pitch=90, yaw=90, path='auto', tag='above')
        mv((x, Y_START, Z_PUSH), arm, robo.CLOSE, tag='down')
        r = mv((x, Y_END, Z_PUSH), arm, robo.CLOSE, tag='push')
        mv((x, Y_END, 0.875), arm, robo.CLOSE, tag='up')
        after = robo.image('cam_head')
        fb = box_px(x - 0.015, x + 0.015, ROW_Y - TT / 2, ROW_Y + TT / 2, TABLE, TABLE + TH)
        log_('pushed tile x=%.3f blocked=%s change=%.1f' % (x, r.blocked, region_diff(after, before, fb)))
        return r


    def draw_tile(wall, staging):
        robo.set_gripper('left', robo.OPEN)
        mv((wall[0], wall[1], 0.90), 'left', robo.OPEN, pitch=90, yaw=0, path='auto', tag='wall above')
        mv((wall[0], wall[1], 0.816), 'left', robo.OPEN, tag='wall down')
        g = robo.set_gripper('left', robo.CLOSE)
        log_('wall grasp holding=%s width=%s' % (g.holding, g.width_m))
        mv((wall[0], wall[1], 0.90), 'left', robo.CLOSE, tag='wall up')
        mv((staging[0], staging[1], 0.90), 'left', robo.CLOSE, tag='to S')
        mv((staging[0], staging[1], 0.786), 'left', robo.CLOSE, tag='S down')
        st = robo.state().left
        s_tile = (st.tcp_pos[0], st.tcp_pos[1])
        robo.set_gripper('left', robo.OPEN)
        mv((staging[0], staging[1], 0.90), 'left', robo.OPEN, tag='S up')
        robo.home('left')
        log_('tile left at S', [round(v, 4) for v in s_tile])
        return s_tile


    def stand_tile(s_tile, destination):
        robo.set_gripper('right', robo.OPEN)
        gxp, gyp, gz = s_tile[0] + 0.010, s_tile[1], 0.785
        mv((gxp, gyp, 0.86), 'right', robo.OPEN, pitch=BETA, yaw=90, roll=0, path='auto', tag='S above R')
        mv((gxp, gyp, gz), 'right', robo.OPEN, tag='S down R')
        g = robo.set_gripper('right', robo.CLOSE)
        log_('S grasp holding=%s width=%s' % (g.holding, g.width_m))
        mv((gxp, gyp, 0.90), 'right', robo.CLOSE, tag='S up R')
        mv((0.25, -0.20, 0.90), 'right', robo.CLOSE, tag='to turn')
        R_now = quat_R(robo.state().right.eef_quat)
        p2, y2, r2 = angles(Ry(-90.0) @ R_now)
        log_('turn to', round(p2, 1), round(y2, 1), round(r2, 1))
        mv((0.25, -0.20, 0.90), 'right', robo.CLOSE, pitch=p2, yaw=y2, roll=r2, tag='turn')
        dx = gz - (TABLE + TT / 2)
        tx = destination[0] - dx
        mv((tx, destination[1], 0.88), 'right', robo.CLOSE, tag='over dest')
        mv((tx, destination[1], 0.810), 'right', robo.CLOSE, tag='dest down')
        robo.set_gripper('right', robo.OPEN)
        mv((tx, destination[1], 0.90), 'right', robo.OPEN, tag='dest up')
    _value_getters = {
        'table_z': (lambda: TABLE),
        'row_y': (lambda: ROW_Y),
        'slab_width': (lambda: TW),
        'slab_thickness': (lambda: TT),
        'slab_height': (lambda: TH),
        'pitch_beta': (lambda: BETA),
        'camera_meta': (lambda: META),
        'camera_k': (lambda: K),
        'camera_e': (lambda: E),
        'start_time': (lambda: T0),
    }
    def workspace_info():
        """Return current nominal workspace geometry and live episode-local skill state."""
        return {k: g() for k, g in _value_getters.items()}
    _fn_region_difference = region_diff
    _fn_region_difference.__name__ = 'region_difference'
    _fn_region_difference.__doc__ = 'Compute mean absolute RGB difference between frames a and b inside box bx.'
    _fn_box_pixel_bounds = box_px
    _fn_box_pixel_bounds.__name__ = 'box_pixel_bounds'
    _fn_box_pixel_bounds.__doc__ = 'Project a 3D world bounding box into image pixel bounds.'
    _fn_expose_slab = expose_tile
    _fn_expose_slab.__name__ = 'expose_slab'
    _fn_expose_slab.__doc__ = 'Push or tip a thin slab at row position x to expose its face.'
    _fn_draw_slab = draw_tile
    _fn_draw_slab.__name__ = 'draw_slab'
    _fn_draw_slab.__doc__ = 'Draw a thin slab from a source row position to a staging coordinate.'
    _fn_stand_slab = stand_tile
    _fn_stand_slab.__name__ = 'stand_slab'
    _fn_stand_slab.__doc__ = 'Pick a flat thin slab at s_tile and stand it upright at destination.'
    return {'queries': {'workspace_info': workspace_info, 'region_difference': _fn_region_difference, 'box_pixel_bounds': _fn_box_pixel_bounds}, 'actions': {'expose_slab': _fn_expose_slab, 'draw_slab': _fn_draw_slab, 'stand_slab': _fn_stand_slab}, 'values': _value_getters}


MODES = {'plunger_cycling': _build_plunger_cycling, 'clamped_exchange': _build_clamped_exchange, 'tool_striking': _build_tool_striking, 'thin_block_flip': _build_thin_block_flip}
DEFAULT_MODE = None


def open_mode(mode, robo, emit, inputs):
    selected = DEFAULT_MODE if mode is None else mode
    if selected not in MODES:
        valid = ', '.join(sorted(MODES))
        raise ValueError(f'Unknown mode {selected!r}; choose one of: {valid}')
    return MODES[selected](robo, emit, inputs)
