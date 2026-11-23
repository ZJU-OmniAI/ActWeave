# Copyright 2026 PyRUA-Lean Contributors.
# Licensed under the Apache License, Version 2.0; see licenses/PyRUA-Lean.LICENSE.
# Modified by ActWeave: extracted composable functions; task orchestration excluded.
# Source: PyRUA_RSI/programs/make_kong.py at e754cf43c822b91f4728777a78071fa4e012c371.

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


