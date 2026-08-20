"""
RoboTwin 2.0 → LeRobot v2.1 版：用人工标注 + 数据集自带内外参，求解
  --solve g          夹爪中心相对 EEF 坐标系的偏移量 g（内外参用现成的）
  --solve extrinsics 反过来：用 g + 标注 PnP 解 base->cam，与自带外参对答案（sanity check）

投影链路：
  EEF 位姿(world) --加偏移 g--> 夹爪中心 TCP(world) --extrinsic_cv(world->cam)--> 相机系 --K--> 像素

与 InternData-A1 版的关键差异：
  1) 内参列 observation.<cam>.intrinsic = 拍平的 3x3（9 个数），reshape 即得 K
     （不再是 [fx,fy,cx,cy]）。
  2) 外参列 observation.<cam>.extrinsic = extrinsic_cv = world->cam 的 3x4 [R|t]，
     ★ 本来就是 base->cam，直接用，绝不能再取逆 ★
     （InternData 存的是"相机在 base 系"，那个才需要取逆）。
  3) RoboTwin 没有 tcp_to_robot_pose → 没有标准答案 g 可对照。
     验收标准就只有重投影 RMSE：小(≈几 px)=约定自洽、g 可信；大=有约定错了(见文末排查)。
  4) endpose 四元数顺序由 EE_QUAT_ORDER 一个开关控制（默认 wxyz，SAPIEN 惯例）。

标注 CSV 列（来自 annotator_robotwin2.py，已是选定臂的 7 维）：
  frame_idx, u, v, ee_x, ee_y, ee_z, ee_qw, ee_qx, ee_qy, ee_qz

用法：
  python estimator_robotwin2.py --root <本体目录> --episode 0 --annotations ann_franka_ep0.csv --solve g
  python estimator_robotwin2.py --root <本体目录> --episode 0 --annotations ann_franka_ep0.csv --solve extrinsics --g <解出的 g 三个数>
  python estimator_robotwin2.py --root .\lerobot_out\robotwin_beat_block_hammer_arx_clean --episode 0 --annotations ann_arx_ep0.csv --solve g
"""
import os
import argparse
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R
from scipy.optimize import least_squares

try:
    import cv2  # 仅外参求解用到 solvePnP；解 g 不需要
except ImportError:
    cv2 = None

EE_CSV_COLS = ['ee_x', 'ee_y', 'ee_z', 'ee_qw', 'ee_qx', 'ee_qy', 'ee_qz']
EE_QUAT_ORDER = "wxyz"          # 数据集 endpose 四元数顺序；经过确认在 wxyz 时RMSE小于5 px
STATIC_TOL = 1e-4               # head_camera 是否逐帧恒定的判定容差


# ---------- 通用 ----------
def quat_to_xyzw(q4):
    """把 CSV 里存的 4 个四元数分量按 EE_QUAT_ORDER 转成 scipy 需要的 xyzw。"""
    q4 = np.asarray(q4, dtype=np.float64)
    if EE_QUAT_ORDER == "wxyz":
        return q4[[1, 2, 3, 0]]
    elif EE_QUAT_ORDER == "xyzw":
        return q4
    raise ValueError(f"未知 EE_QUAT_ORDER={EE_QUAT_ORDER}")


def ee_to_R(ee):
    """ee=[x,y,z, q0,q1,q2,q3] -> 3x3 旋转"""
    return R.from_quat(quat_to_xyzw(ee[3:7])).as_matrix()


def load_camera(parquet_path, camera):
    """从 parquet 读该相机的 K(3x3) 与 base->cam(4x4)。
       ★ extrinsic 是 extrinsic_cv=world->cam，直接就是 base->cam，不取逆 ★"""
    df = pd.read_parquet(parquet_path)
    icol = f'observation.{camera}.intrinsic'   # (9,) 3x3 flat
    ecol = f'observation.{camera}.extrinsic'   # (12,) 3x4 flat, world->cam
    for c in (icol, ecol):
        if c not in df.columns:
            raise ValueError(f"Parquet 缺少列 '{c}'；现有列: {list(df.columns)}")

    K = np.asarray(df[icol].values[0], dtype=np.float64).reshape(3, 3)
    ext = np.asarray(df[ecol].values[0], dtype=np.float64).reshape(3, 4)   # [R|t] world->cam
    base_to_cam = np.eye(4)
    base_to_cam[:3, :4] = ext

    # head_camera 应是静态的：检查 extrinsic 是否逐帧恒定，非恒定就说明相机在动（或选错相机）
    E = np.stack(df[ecol].values).astype(np.float64)   # (T,12)
    dev = float(np.abs(E - E[0]).max())
    if dev > STATIC_TOL:
        print(f"⚠ 相机 {camera} 的 extrinsic 逐帧最大变化 {dev:.4g} > {STATIC_TOL}："
              f"该相机不是静态的（可能选到腕部相机），用第 0 帧外参解 g 会有偏差。"
              f"标定请改用 head_camera。")
    return K, base_to_cam, df


def read_annotations(annotation_csv):
    """返回 [(u, v, ee_pose7), ...]"""
    df = pd.read_csv(annotation_csv)
    for col in ['u', 'v'] + EE_CSV_COLS:
        if col not in df.columns:
            raise ValueError(f"标注 CSV 缺少列: {col}")
    ann = []
    for _, row in df.iterrows():
        ee = row[EE_CSV_COLS].values.astype(np.float64)
        ann.append((float(row['u']), float(row['v']), ee))
    return ann


def project_points(points_cam, K):
    uvd = K @ points_cam.T
    uvd = uvd / uvd[2, :]
    return uvd[:2, :].T


def rot_angle_deg(Ra, Rb):
    cos = (np.trace(Ra.T @ Rb) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


# ---------- 解 g（内外参现成） ----------
def build_residual_g(g, annotations, base_to_cam, K):
    R_B2C = base_to_cam[:3, :3]
    t_B2C = base_to_cam[:3, 3]
    residuals = []
    for u_obs, v_obs, ee in annotations:
        p_G = ee_to_R(ee) @ g + ee[:3]        # 夹爪中心 (world)
        p_C = R_B2C @ p_G + t_B2C             # 相机系
        u_pred, v_pred = project_points(p_C.reshape(1, 3), K)[0]
        residuals.append(u_pred - u_obs)
        residuals.append(v_pred - v_obs)
    return np.array(residuals)


def solve_g(annotation_csv, base_to_cam, K, initial_g=None):
    annotations = read_annotations(annotation_csv)
    print(f"读取到 {len(annotations)} 个标注点")
    if len(annotations) < 4:
        print("！！！点数偏少(<4)，g 可能不稳，建议多标几帧、且夹爪姿态拉开")
    g0 = np.zeros(3) if initial_g is None else np.array(initial_g, dtype=np.float64)
    result = least_squares(build_residual_g, g0,
                           args=(annotations, base_to_cam, K),
                           method='lm', verbose=1)
    g_opt = result.x
    res = build_residual_g(g_opt, annotations, base_to_cam, K)
    err = np.linalg.norm(res.reshape(-1, 2), axis=1)
    rmse = float(np.sqrt(np.mean(err ** 2)))
    print("\n=== 求解 g 结果 ===")
    print(f"g = {np.round(g_opt, 6)}  (m)")
    print(f"重投影 RMSE = {rmse:.3f} px  "
          f"(mean={err.mean():.3f} max={err.max():.3f} std={err.std():.3f})")
    if rmse <= 5:
        print("✅ RMSE 小，约定自洽、g 可信。")
    else:
        print("⚠ RMSE 偏大，先按文末排查：臂选错 / 四元数顺序 / 点太少或姿态没拉开。")
    return g_opt


# ---------- 解外参 base->cam（内参、g 现成，反过来验证） ----------
def _extrinsic_residual(x, objpts, imgpts, K):
    Rm = R.from_rotvec(x[:3]).as_matrix()
    pc = (Rm @ objpts.T).T + x[3:6]
    uvd = (K @ pc.T).T
    uv = uvd[:, :2] / uvd[:, 2:3]
    return (uv - imgpts).ravel()


def solve_extrinsics(annotation_csv, K, g, gt_base_to_cam=None, ransac_px=8.0):
    if cv2 is None:
        raise ImportError("外参求解需要 opencv，请先 pip install opencv-python")

    ann = read_annotations(annotation_csv)
    g = np.asarray(g, dtype=np.float64)
    objpts = np.array([ee_to_R(ee) @ g + ee[:3] for (_, _, ee) in ann], dtype=np.float64)  # (N,3) world
    imgpts = np.array([[u, v] for (u, v, _) in ann], dtype=np.float64)
    N = len(ann)
    print(f"读取到 {N} 个标注点；用 g={np.round(g, 5)} 构造 world 系 3D 点做 PnP")
    if N < 6:
        print("！！！点数偏少(<6)，PnP/外参可能不稳，建议多标且姿态/深度拉开")

    ok, rvec0, tvec0, inliers = cv2.solvePnPRansac(
        objpts.reshape(-1, 1, 3), imgpts.reshape(-1, 1, 2), K, None,
        reprojectionError=ransac_px, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        print("⚠ solvePnPRansac 失败，改用全体点 solvePnP")
        ok, rvec0, tvec0 = cv2.solvePnP(objpts, imgpts, K, None, flags=cv2.SOLVEPNP_ITERATIVE)
        inliers = np.arange(N).reshape(-1, 1)
    inl = inliers.ravel() if inliers is not None else np.arange(N)
    print(f"PnP 内点 {len(inl)}/{N}（离群点已剔除 {N - len(inl)} 个）")

    x0 = np.concatenate([rvec0.ravel(), tvec0.ravel()])
    res = least_squares(_extrinsic_residual, x0,
                        args=(objpts[inl], imgpts[inl], K),
                        method='lm', verbose=1)
    Rbc = R.from_rotvec(res.x[:3]).as_matrix()
    tbc = res.x[3:6]
    base_to_cam = np.eye(4)
    base_to_cam[:3, :3] = Rbc
    base_to_cam[:3, 3] = tbc

    err_all = np.linalg.norm(_extrinsic_residual(res.x, objpts, imgpts, K).reshape(-1, 2), axis=1)
    err_inl = err_all[inl]
    print("\n=== 求解外参 base->cam 结果 ===")
    print(np.round(base_to_cam, 4))
    cam_pos = -Rbc.T @ tbc
    print(f"相机中心(world) = {np.round(cam_pos, 4)}")
    print(f"重投影 RMSE(内点) = {np.sqrt(np.mean(err_inl ** 2)):.3f} px  (全体 max={err_all.max():.3f})")

    if gt_base_to_cam is not None:
        Rgt = gt_base_to_cam[:3, :3]
        tgt = gt_base_to_cam[:3, 3]
        cam_pos_gt = -Rgt.T @ tgt
        ang = rot_angle_deg(Rbc, Rgt)
        dpos_mm = np.linalg.norm(cam_pos - cam_pos_gt) * 1000
        print("\n=== 对照：数据集自带 extrinsic_cv ===")
        print("自带 base->cam =\n", np.round(gt_base_to_cam, 4))
        print(f"旋转误差 = {ang:.3f}°")
        print(f"相机中心误差 = {dpos_mm:.2f} mm")
    return base_to_cam


def main():
    ap = argparse.ArgumentParser(description="RoboTwin2.0→LeRobot v2.1 标定求解 (g / 外参)")
    ap.add_argument('--root', required=True, help='某本体转换后的 LeRobot 目录')
    ap.add_argument('--camera', default='head_camera')
    ap.add_argument('--episode', type=int, default=0)
    ap.add_argument('--annotations', default='annotations.csv')
    ap.add_argument('--solve', choices=['g', 'extrinsics'], default='g')
    ap.add_argument('--initial_g', nargs=3, type=float, default=[0., 0., 0.], help='解 g 的初值')
    ap.add_argument('--g', nargs=3, type=float, default=None,
                    help='解外参时用的 g（一般填 --solve g 解出来的三个数）')
    args = ap.parse_args()

    parquet = os.path.join(args.root, 'data', 'chunk-000', f'episode_{args.episode:06d}.parquet')
    K, base_to_cam, df = load_camera(parquet, args.camera)
    print("K =\n", K)

    if args.solve == 'g':
        print("base_to_cam (=自带 extrinsic_cv，未取逆) =\n", np.round(base_to_cam, 4))
        g_opt = solve_g(args.annotations, base_to_cam, K, initial_g=args.initial_g)
        print("\n（RoboTwin 无 tcp 真值，故无标准答案对照，以上 RMSE 即为验收依据）")
        print("代入 plot 验证（plot 脚本你下一步再改）：")
        print(f"  --g {g_opt[0]:.6f} {g_opt[1]:.6f} {g_opt[2]:.6f}")
    else:
        if args.g is None:
            raise SystemExit("解外参需要 --g（RoboTwin 无 tcp 反算，不能像 InternData 那样自动取 g）")
        solve_extrinsics(args.annotations, K, np.array(args.g, dtype=np.float64),
                         gt_base_to_cam=base_to_cam)


if __name__ == "__main__":
    main()
