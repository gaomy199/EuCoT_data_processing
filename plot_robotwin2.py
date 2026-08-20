"""
RoboTwin 2.0 → LeRobot v2.1 轨迹可视化
用数据集自带的内参/外参，把「EEF+给定 g 反推的夹爪中心」或「末端 EEF」的未来轨迹叠到
head_camera 视频上，验证 estimator 解出的 g 对不对：轨迹/线框贴合画面里真实夹爪 = g 正确。

投影目标 --project：
  gplus  用选定臂 EEF 位姿 + 给定 g 反推的夹爪中心（把 estimator 解出的 g 代进来验证）★主用★
  ee     末端 EEF 本身（不加 g）
  （InternData 版的 tcp 模式已删除：RoboTwin 没有 states.tcp_to_robot_pose 这个真值）

姿态可视化：
  --gripper  在未来轨迹点上画夹爪线框（两指+指尖横杆+朝手腕的杆）——需要 --g
  --axes     在当前点画 EEF 坐标轴 x红/y绿/z蓝
  轨迹只能验证位置，这两个才能验证姿态对不对。

与 InternData-A1 版的关键差异（同 estimator_robotwin2.py）：
  1) 双臂：位姿取自 observation.endpose（14/16 维），按 --arm 切出该臂 7 维。
  2) 无 TCP 真值：删掉 tcp 投影、g 参考、TCP-vs-EEF 诊断；验收看轨迹贴不贴合。
  3) 内参列 observation.<cam>.intrinsic = 拍平 3x3（9 数）→ reshape 得 K。
  4) 外参列 observation.<cam>.extrinsic = extrinsic_cv = world->cam 3x4 [R|t]
     ★ 本来就是 base->cam，直接用，绝不取逆 ★。
  四元数 wxyz（你已确认），scipy 需 xyzw，投影处已重排。

用法：注意要修改手臂是right/left
  python plot_robotwin2.py --root <本体目录> --arm right --episode 0 --project gplus --g <gx gy gz> --gripper --axes
  python plot_robotwin2.py --root .\lerobot_out\robotwin_beat_block_hammer_franka_clean --arm left --episode 47 --project gplus --g 0.14293 0.000129 -0.003412 --gripper --axes --output vis_franka_ep0.mp4
"""
import os
import argparse
import av
import cv2
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R

ENDPOSE_COL = 'observation.endpose'
STATIC_TOL = 1e-4


def slice_arm(endpose_row, arm):
    """双臂 endpose 切单臂 7 维。14=[L7,R7]；16=[L7,Lg,R7,Rg]。"""
    d = len(endpose_row)
    if d == 14:
        return endpose_row[0:7] if arm == 'left' else endpose_row[7:14]
    elif d == 16:
        return endpose_row[0:7] if arm == 'left' else endpose_row[8:15]
    raise ValueError(f"endpose 维度 {d} 非 14/16")


def quat7_to_R(p):
    """p=[x,y,z, qw,qx,qy,qz] -> 3x3 旋转（wxyz->xyzw）"""
    return R.from_quat([p[4], p[5], p[6], p[3]]).as_matrix()


def project_points(points_base, base_to_cam, K):
    """base(=world) 系点 (N,3) -> 像素 (N,2) 和相机系深度 Z"""
    n = points_base.shape[0]
    ph = np.hstack([points_base, np.ones((n, 1))])
    pc = (base_to_cam @ ph.T).T[:, :3]
    Z = pc[:, 2]
    pix = np.full((n, 2), -1.0, dtype=np.float64)
    valid = Z > 1e-6
    if np.any(valid):
        uvd = K @ pc[valid].T
        uvd /= uvd[2, :]
        pix[valid] = uvd[:2, :].T
    return pix, Z


def depth_to_color(Z, vmin, vmax):
    if vmax - vmin < 1e-6:
        vmax = vmin + 1.0
    norm = np.clip((Z - vmin) / (vmax - vmin), 0, 1)
    c = cv2.applyColorMap((norm * 255).astype(np.uint8)[:, None], cv2.COLORMAP_JET)
    return c[:, 0, :]


def ee_plus_g(ee, g):
    """(N,7) EEF 位姿 + 偏移 g(EEF 系) -> (N,3) 夹爪中心 world 系"""
    g = np.asarray(g, dtype=np.float64)
    out = np.zeros((len(ee), 3))
    for i in range(len(ee)):
        R_ee = R.from_quat([ee[i, 4], ee[i, 5], ee[i, 6], ee[i, 3]]).as_matrix()
        out[i] = ee[i, :3] + R_ee @ g
    return out


def gripper_glyph_local(g_dir, open_axis='y', half=0.03, finger=0.05, stem=0.05):
    """在 EEF 系里构造夹爪线框（相对 TCP 点的偏移）。返回 [(p0,p1), ...]。"""
    f = np.asarray(g_dir, dtype=np.float64)
    if np.linalg.norm(f) < 1e-9:
        f = np.array([0., 0., 1.])
    f = f / np.linalg.norm(f)
    o = np.array({'x': [1., 0, 0], 'y': [0, 1., 0], 'z': [0, 0, 1.]}[open_axis], dtype=np.float64)
    o = o - np.dot(o, f) * f
    if np.linalg.norm(o) < 1e-6:
        raise ValueError(f"--open_axis {open_axis} 与夹爪伸出方向平行，请换一个轴")
    o = o / np.linalg.norm(o)
    b = -f
    A = half * o
    B = -half * o
    C = finger * b + half * o
    D = finger * b - half * o
    E = finger * b
    F = (finger + stem) * b
    return [(A, C), (B, D), (C, D), (E, F)]


def draw_gripper(img, tcp_pos, R_ee, segs_local, base_to_cam, K, color):
    for p0, p1 in segs_local:
        w = np.vstack([R_ee @ p0 + tcp_pos, R_ee @ p1 + tcp_pos])
        pix, Z = project_points(w, base_to_cam, K)
        if Z[0] > 0 and Z[1] > 0 and pix[0, 0] >= 0 and pix[1, 0] >= 0:
            cv2.line(img, tuple(pix[0].astype(int)), tuple(pix[1].astype(int)), color, 2)


def draw_axes(img, origin, Rm, base_to_cam, K, length=0.06):
    cols = [(0, 0, 255), (0, 255, 0), (255, 0, 0)]
    names = ['x', 'y', 'z']
    for a in range(3):
        w = np.vstack([origin, origin + Rm[:, a] * length])
        pix, Z = project_points(w, base_to_cam, K)
        if Z[0] > 0 and Z[1] > 0 and pix[0, 0] >= 0 and pix[1, 0] >= 0:
            p0 = tuple(pix[0].astype(int)); p1 = tuple(pix[1].astype(int))
            cv2.line(img, p0, p1, cols[a], 2)
            cv2.putText(img, names[a], p1, cv2.FONT_HERSHEY_SIMPLEX, 0.4, cols[a], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True, help='某本体转换后的 LeRobot 目录（含 data/ meta/ videos/）')
    ap.add_argument('--camera', default='head_camera')
    ap.add_argument('--arm', choices=['left', 'right'], default='right',
                    help='用哪条臂（要和你标定 g 时的 --arm 一致）')
    ap.add_argument('--episode', type=int, default=0)
    ap.add_argument('--project', choices=['gplus', 'ee'], default='gplus',
                    help='gplus=EEF+给定 g 反推的夹爪中心（主用）；ee=末端本身')
    ap.add_argument('--g', nargs=3, type=float, default=None,
                    help='project=gplus 或 --gripper 时用的偏移 g（EEF 系，米），来自 estimator 求解结果')
    ap.add_argument('--gripper', action='store_true', help='画夹爪线框（验证姿态），需 --g')
    ap.add_argument('--axes', action='store_true', help='当前点画 EEF 坐标轴 x红/y绿/z蓝')
    ap.add_argument('--open_axis', choices=['x', 'y', 'z'], default='y',
                    help='夹爪手指开合方向所用的 EEF 轴（默认 y；不贴合就换一个试）')
    ap.add_argument('--future', type=float, default=1.5)
    ap.add_argument('--interval', type=float, default=0.3)
    ap.add_argument('--output', default='vis_robotwin2.mp4')
    args = ap.parse_args()

    if args.project == 'gplus' and args.g is None:
        ap.error("--project gplus 需要 --g gx gy gz（estimator 解出的 g）")
    if args.gripper and args.g is None:
        ap.error("--gripper 需要 --g（RoboTwin 无自带 g 可回退）")

    ep = args.episode
    parquet = os.path.join(args.root, 'data', 'chunk-000', f'episode_{ep:06d}.parquet')
    video = os.path.join(args.root, 'videos', 'chunk-000',
                         f'observation.images.{args.camera}', f'episode_{ep:06d}.mp4')
    df = pd.read_parquet(parquet)
    N = len(df)

    # 内参：拍平 3x3 -> reshape
    icol = f'observation.{args.camera}.intrinsic'
    ecol = f'observation.{args.camera}.extrinsic'
    for c in (icol, ecol, ENDPOSE_COL):
        if c not in df.columns:
            raise ValueError(f"Parquet 缺少列 '{c}'；现有列: {list(df.columns)}")
    K = np.asarray(df[icol].values[0], dtype=np.float64).reshape(3, 3)
    # 外参：extrinsic_cv = world->cam = base->cam，直接用，不取逆
    ext = np.asarray(df[ecol].values[0], dtype=np.float64).reshape(3, 4)
    base_to_cam = np.eye(4)
    base_to_cam[:3, :4] = ext
    print("K =\n", K)
    print("base_to_cam (=自带 extrinsic_cv，未取逆) =\n", np.round(base_to_cam, 4))

    E = np.stack(df[ecol].values).astype(np.float64)
    dev = float(np.abs(E - E[0]).max())
    if dev > STATIC_TOL:
        print(f"⚠ 相机 {args.camera} extrinsic 逐帧变化 {dev:.4g}（非静态，可能选到腕部相机），"
              f"用第 0 帧外参投影会有偏差；标定/可视化请用 head_camera。")

    endpose = np.stack(df[ENDPOSE_COL].values).astype(np.float64)   # (N,14/16)
    ee = np.array([slice_arm(r, args.arm) for r in endpose])        # (N,7)
    R_ees = np.array([quat7_to_R(ee[i]) for i in range(N)])         # (N,3,3)
    print(f"用 --arm={args.arm} 的 EEF 位姿 {N} 帧")

    if args.project == 'ee':
        pts = ee[:, :3]
    else:
        pts = ee_plus_g(ee, args.g)
        print(f"[gplus] 代入 g = {np.round(args.g, 5)}")

    segs_local = None
    if args.gripper:
        segs_local = gripper_glyph_local(np.asarray(args.g), open_axis=args.open_axis)
        print(f"[夹爪线框] 伸出方向取自 g={np.round(args.g, 5)}，开合轴 EEF-{args.open_axis}")

    _, Zall = project_points(pts, base_to_cam, K)
    Zpos = Zall[Zall > 0]
    vmin, vmax = (np.percentile(Zpos, [2, 98]) if len(Zpos) else (0.0, 1.0))

    container = av.open(video)
    vs = container.streams.video[0]
    fps = float(vs.average_rate)
    W = vs.codec_context.width
    H = vs.codec_context.height
    out = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*'mp4v'), fps, (W, H))
    print(f"视频 {W}x{H} @ {fps:.1f}fps, 数据 {N} 帧, 投影目标: {args.project}")

    step = max(1, int(round(args.interval * fps)))
    horizon = int(round(args.future * fps))

    f = 0
    for packet in container.demux(vs):
        for frame in packet.decode():
            img = cv2.cvtColor(frame.to_ndarray(format='rgb24'), cv2.COLOR_RGB2BGR)
            if f < N:
                idxs = list(range(f, min(f + horizon + 1, N), step))
                pix, Z = project_points(pts[idxs], base_to_cam, K)
                col = depth_to_color(Z, vmin, vmax)
                for i in range(len(idxs) - 1):
                    if pix[i, 0] < 0 or pix[i + 1, 0] < 0:
                        continue
                    cv2.line(img, tuple(pix[i].astype(int)), tuple(pix[i + 1].astype(int)),
                             tuple(int(x) for x in col[i]), 2)
                for i in range(len(idxs)):
                    if pix[i, 0] < 0:
                        continue
                    cv2.circle(img, tuple(pix[i].astype(int)), 3, tuple(int(x) for x in col[i]), -1)
                if segs_local is not None:
                    for i, fi in enumerate(idxs):
                        if pix[i, 0] < 0:
                            continue
                        draw_gripper(img, pts[fi], R_ees[fi], segs_local, base_to_cam, K,
                                     tuple(int(x) for x in col[i]))
                if args.axes:
                    draw_axes(img, ee[f, :3], R_ees[f], base_to_cam, K)
                if pix[0, 0] >= 0:
                    cv2.circle(img, tuple(pix[0].astype(int)), 5, (0, 255, 0), 2)  # 当前点绿圈
            out.write(img)
            f += 1
    container.close()
    out.release()
    print("已保存:", args.output)


if __name__ == '__main__':
    main()
