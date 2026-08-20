#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
robotwin2_verify_lerobot_v21.py  —  校验 robotwin2_to_lerobot_v21.py 的产出

做三件事：
  1) 读 meta/info.json，打印 codebase_version/fps/features 概览
  2) 抽一条 episode 的 parquet，打印 observation.state / observation.endpose[0]，
     以及内外参（per_frame 从 parquet reshape；meta_once 从 meta/camera.json 读）
  3) 用指定相机的 K + 外参(world→cam)，把左右末端【位置点】和【姿态坐标轴】重投影到
     该相机的首帧上：
       · 点落在夹爪上  → 内外参 + endpose 位置自洽 ✅
       · 三根轴(x红/y绿/z蓝)朝向合理、贴着夹爪 → 四元数顺序对；乱转 → 翻 QUAT_ORDER
     结果存成 PNG。

依赖: pip install -U pandas pyarrow numpy opencv-python
用法: 改下面 CONFIG，然后 python robotwin2_verify_lerobot_v21.py
"""
import os, json, glob
import numpy as np
import pandas as pd
import cv2

# ===================== CONFIG =====================
DATASET_ROOT = r".\lerobot_out\robotwin_beat_block_hammer_aloha_clean"
EPISODE      = 0
FRAME        = -1               # 标注哪一帧：-1=视频中间帧；或填具体帧号(如 60)
CAM          = "head_camera"     # 用哪路相机验；固定相机(head/front)最直观
QUAT_ORDER   = "wxyz"            # RoboTwin/SAPIEN 一般是 wxyz；轴乱转就改 "xyzw"
AXIS_LEN     = 0.05             # 姿态轴长度(米)
# =================================================


def quat_to_R(q, order="wxyz"):
    q = np.asarray(q, float)
    w, x, y, z = (q[0], q[1], q[2], q[3]) if order == "wxyz" else (q[3], q[0], q[1], q[2])
    n = np.sqrt(w*w + x*x + y*y + z*z) or 1.0
    w, x, y, z = w/n, x/n, y/n, z/n
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-w*z),   2*(x*z+w*y)],
        [2*(x*y+w*z),   1-2*(x*x+z*z), 2*(y*z-w*x)],
        [2*(x*z-w*y),   2*(y*z+w*x),   1-2*(x*x+y*y)],
    ])


def project(K, extr, Xw):
    """extr(3,4)=[R|t] world→cam(OpenCV)；返回 (u,v,Z)。Z>0 表示在相机前方。"""
    R, t = extr[:, :3], extr[:, 3]
    Xc = R @ np.asarray(Xw, float) + t
    uvw = K @ Xc
    return uvw[0]/uvw[2], uvw[1]/uvw[2], Xc[2]


def load_cam_params(root, info, cam, row0, T_frame=0):
    """按模式取该相机 K(3,3) 与 extr(3,4)。返回 (K, extr, source_str)。"""
    feats = info["features"]
    if f"observation.{cam}.intrinsic" in feats:          # per_frame：在 parquet 里
        K = np.asarray(row0[f"observation.{cam}.intrinsic"], float).reshape(3, 3)
        extr = np.asarray(row0[f"observation.{cam}.extrinsic"], float).reshape(3, 4)
        return K, extr, "parquet(per_frame)"
    # meta_once：在 meta/camera.json 里
    cj = json.load(open(os.path.join(root, "meta", "camera.json"), encoding="utf-8"))
    K = np.asarray(cj[cam]["intrinsic_cv"], float).reshape(3, 3)
    extr = np.asarray(cj[cam]["extrinsic_cv_world2cam"], float).reshape(3, 4)
    return K, extr, "meta/camera.json(meta_once)"


def split_endpose(ep):
    """endpose(14 或 16) → (left_xyzquat(7), right_xyzquat(7))。"""
    ep = np.asarray(ep, float)
    if ep.shape[0] == 16:            # 左7+夹1+右7+夹1
        return ep[0:7], ep[8:15]
    return ep[0:7], ep[7:14]         # 左7+右7


def main():
    root = DATASET_ROOT
    info = json.load(open(os.path.join(root, "meta", "info.json"), encoding="utf-8"))

    print("=" * 66, "\n[1] info.json")
    for k in ("codebase_version", "robot_type", "fps", "total_episodes",
              "total_frames", "total_tasks"):
        print(f"  {k}: {info.get(k)}")
    mode = "meta_once" if "camera_params_path" in info else "per_frame"
    print(f"  内外参模式: {mode}")
    print("  features:")
    for name, spec in info["features"].items():
        print(f"    {name:42s} {spec['dtype']:7s} {spec.get('shape')}")

    # ---- parquet ----
    pq = os.path.join(root, "data", "chunk-000", f"episode_{EPISODE:06d}.parquet")
    assert os.path.exists(pq), f"找不到 {pq}"
    df = pd.read_parquet(pq)
    fi = (len(df) // 2) if FRAME < 0 else min(FRAME, len(df) - 1)   # 目标帧
    row0 = df.iloc[fi]            # endpose / 内外参都取这一帧，和视频帧对齐
    print("=" * 66, f"\n[2] episode {EPISODE}: {len(df)} 帧，标注第 {fi} 帧，列 {list(df.columns)}")
    state = np.asarray(row0["observation.state"], float)
    endp = np.asarray(row0["observation.endpose"], float)
    print(f"  observation.state[{fi}]  ({state.shape[0]}维): {np.round(state,4)}")
    print(f"  observation.endpose[{fi}]({endp.shape[0]}维): {np.round(endp,4)}")
    lep, rep = split_endpose(endp)
    print(f"    左末端 xyz={np.round(lep[:3],4)}  quat={np.round(lep[3:],4)}")
    print(f"    右末端 xyz={np.round(rep[:3],4)}  quat={np.round(rep[3:],4)}")

    K, extr, src = load_cam_params(root, info, CAM, row0)
    print(f"\n  [{CAM}] 内外参来源: {src}")
    print(f"    K=\n{np.round(K,2)}")
    print(f"    extr(world→cam)=\n{np.round(extr,4)}")

    # ---- 读该相机首帧 ----
    vpath = os.path.join(root, "videos", "chunk-000",
                         f"observation.images.{CAM}", f"episode_{EPISODE:06d}.mp4")
    cap = cv2.VideoCapture(vpath)
    frame, ok = None, False
    for _ in range(fi + 1):          # 顺序读到第 fi 帧，保证精确对齐(seek 对某些编码不准)
        ok, frame = cap.read()
        if not ok:
            break
    cap.release()
    assert ok and frame is not None, f"读不到视频第 {fi} 帧: {vpath}"
    H, W = frame.shape[:2]
    print("=" * 66, f"\n[3] 重投影到 {CAM} 第 {fi} 帧 ({W}x{H})，QUAT_ORDER={QUAT_ORDER}")

    def draw_ee(xyzquat, tag):
        xyz, quat = xyzquat[:3], xyzquat[3:]
        u, v, Z = project(K, extr, xyz)
        inb = (0 <= u < W and 0 <= v < H)
        print(f"  {tag}: 像素=({u:7.1f},{v:7.1f})  Z={Z:+.3f}m  "
              f"{'前方' if Z>0 else '⚠️背后'} {'在画面内' if inb else '⚠️出界'}")
        if Z <= 0:
            return
        p0 = (int(round(u)), int(round(v)))
        # 位置点
        cv2.circle(frame, p0, 7, (0, 0, 255), -1)          # BGR 红点
        cv2.putText(frame, tag, (p0[0]+8, p0[1]-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
        # 姿态轴 x红 y绿 z蓝
        R = quat_to_R(quat, QUAT_ORDER)
        for ax, col in zip(np.eye(3), [(0,0,255), (0,255,0), (255,0,0)]):
            tu, tv, tz = project(K, extr, np.asarray(xyz) + R @ (ax * AXIS_LEN))
            if tz > 0:
                cv2.line(frame, p0, (int(round(tu)), int(round(tv))), col, 2, cv2.LINE_AA)

    draw_ee(lep, "L")
    draw_ee(rep, "R")

    out = os.path.join(root, f"verify_{CAM}_ep{EPISODE}_f{fi}.png")
    cv2.imwrite(out, frame)
    print(f"\n✅ 标注图已存: {out}")
    print("  判读：红点落在夹爪上 → 内外参+位置自洽；三轴(x红/y绿/z蓝)贴着夹爪且朝向合理 →")
    print("       四元数顺序对。若点对但轴乱转，把 QUAT_ORDER 改成另一种再跑。")
    print("  若点完全不在夹爪上：多半是 endpose 参考系≠world(可能是 robot-base) 或 GL/CV 轴向问题。")


if __name__ == "__main__":
    main()