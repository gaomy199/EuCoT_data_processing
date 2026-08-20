#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
robotwin2_to_lerobot_v21.py
  RoboTwin 2.0 原始 HDF5  →  LeRobot v2.1 数据集（自包含，不依赖 lerobot 库）

字段映射（按真实 dump 写死）：
  /joint_action/vector        (T,14)  → observation.state / action   （STATE_SOURCE="joint"）
  /endpose/{left,right}_endpose(T,7)   → observation.endpose          （见 ENDPOSE_WITH_GRIPPER）
  /observation/<cam>/rgb       (T,)    JPEG字节 → 解码 → observation.images.<cam> (video)
  /observation/<cam>/intrinsic_cv (T,3,3) → 内参 K
  /observation/<cam>/extrinsic_cv (T,3,4) → 外参 world→cam (OpenCV [R|t])
  /observation/<cam>/cam2world_gl (T,4,4) → cam→world (OpenGL)
  cam ∈ {front,head,left,right}_camera

两个开关：
  INTR_EXTR_MODE:
     "per_frame" → 内外参逐帧写进每条 parquet（列 observation.<cam>.{intrinsic,extrinsic,cam2world}）
     "meta_once" → 不写进 parquet；只把（episode0 frame0 的）内外参写进 meta/camera.json 一份，
                   并自动检测"是否逐帧恒定 / 是否跨 episode 恒定"，非恒定会大声警告
                   （腕相机外参逐帧变、randomized 配置跨 episode 变，这两种别用 meta_once）
  ENDPOSE_WITH_GRIPPER:
     False → observation.endpose = 左末端7 + 右末端7 = 14（仅位姿）
     True  → observation.endpose = 左7+左夹1 + 右7+右夹1 = 16（位姿+开合标量）
             注意：这里的"夹爪"是 RoboTwin 开合标量，不是 InternData-A1 里要求解的夹爪中心偏移 g。

产出（标准 LeRobot v2.1）：
  OUT/meta/{info.json, tasks.jsonl, episodes.jsonl, episodes_stats.jsonl}[, camera.json]
  OUT/data/chunk-000/episode_000000.parquet ...
  OUT/videos/chunk-000/observation.images.<cam>/episode_000000.mp4 ...

依赖：
  pip install -U h5py numpy pandas pyarrow opencv-python imageio imageio-ffmpeg
"""
import os, re, glob, json
import numpy as np
import h5py
import cv2
import pandas as pd
import imageio.v2 as imageio

# ======================= CONFIG（按需改）=======================
SRC_ROOT   = r".\data\robotwin2_raw_ds\beat_block_hammer\arx-x5_clean_50\arx-x5_clean_50\data"
OUT_ROOT   = r".\lerobot_out\robotwin_beat_block_hammer_arx_clean"
# .\lerobot_out\robotwin_beat_block_hammer_aloha_clean
ROBOT_TYPE = "arx-x5"
# aloha-agilex
FPS        = 30            # ⚠️ RoboTwin 采集帧率，确认后改（错了只影响时间戳/播放速度，不影响能否加载）
TASK_PROMPT = "beat the block with the hammer"   # 兜底指令；解压目录有 instructions/ 会优先用
STATE_SOURCE = "joint"    # "joint"→joint_action/vector(14)；"endpose"→endpose(左7+夹1+右7+夹1=16)
CAMERAS = ["front_camera", "head_camera", "left_camera", "right_camera"]
CHUNK_SIZE = 1000

# —— 本次新增的两个开关 ——
INTR_EXTR_MODE      = "per_frame"   # "per_frame" 或 "meta_once"
ENDPOSE_WITH_GRIPPER = False        # False→endpose 14；True→endpose 16（带开合标量）
CONST_TOL           = 1e-4          # meta_once 判定"恒定"的容差
# =============================================================

CODEBASE_VERSION = "v2.1"


def find_episodes(src):
    files = glob.glob(os.path.join(src, "**", "episode*.hdf5"), recursive=True)
    def idx(p):
        m = re.search(r"episode(\d+)\.hdf5", os.path.basename(p))
        return int(m.group(1)) if m else 0
    return sorted(files, key=idx)


def load_instruction(h5path, fallback):
    m = re.search(r"episode(\d+)\.hdf5", os.path.basename(h5path))
    if m:
        epi = m.group(1)
        base = os.path.dirname(os.path.dirname(h5path))
        for cand in (os.path.join(base, "instructions", f"episode{epi}.json"),
                     os.path.join(base, "instructions", f"episode_{epi}.json")):
            if os.path.exists(cand):
                try:
                    d = json.load(open(cand, encoding="utf-8"))
                    if isinstance(d, dict):
                        for k in ("seen", "unseen", "instructions", "instruction"):
                            v = d.get(k)
                            if isinstance(v, list) and v:
                                return str(v[0])
                            if isinstance(v, str) and v:
                                return v
                    if isinstance(d, list) and d:
                        return str(d[0])
                except Exception:
                    pass
    return fallback


def decode_rgb(byte_scalar):
    buf = np.frombuffer(bytes(byte_scalar), np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def to_even(img):
    h, w = img.shape[:2]
    return img[: h - h % 2, : w - w % 2]


def detect_cameras(f, prefer):
    """从 observation/ 下自动挑出真正带 rgb 的相机组。
    不同本体机位不同（aloha 有 front_camera，franka/ur5 没有），写死 CAMERAS 会 KeyError。
    prefer 里的相机若存在则按 prefer 顺序在前，其余按名字排序追加。"""
    obs = f["observation"]
    found = [name for name in obs.keys()
             if isinstance(obs[name], h5py.Group) and "rgb" in obs[name]]
    return [c for c in prefer if c in found] + sorted(c for c in found if c not in prefer)


def stats_num(arr):
    a = np.asarray(arr, np.float64)
    return {"min": a.min(0).tolist(), "max": a.max(0).tolist(),
            "mean": a.mean(0).tolist(), "std": a.std(0).tolist(), "count": [a.shape[0]]}


def stats_video(frames):
    s = np.stack(frames).astype(np.float64) / 255.0
    per_c = s.reshape(-1, 3)
    def col(f): return [[[float(f(per_c[:, c]))]] for c in range(3)]
    return {"min": col(np.min), "max": col(np.max),
            "mean": col(np.mean), "std": col(np.std), "count": [len(frames)]}


def build_state_action(f):
    if STATE_SOURCE == "endpose":
        le = f["endpose/left_endpose"][()];  lg = f["endpose/left_gripper"][()][:, None]
        re_ = f["endpose/right_endpose"][()]; rg = f["endpose/right_gripper"][()][:, None]
        vec = np.concatenate([le, lg, re_, rg], 1).astype(np.float32)
        names = ([f"left_ee_{i}" for i in range(7)] + ["left_gripper"] +
                 [f"right_ee_{i}" for i in range(7)] + ["right_gripper"])
    else:
        vec = f["joint_action/vector"][()].astype(np.float32)
        D = vec.shape[1]
        if D % 2 == 0:                       # 双臂对称：每臂 D/2 维 = 关节 + 1 夹爪
            arm_j = D // 2 - 1               # aloha/arx/piper(6-DoF)→6；franka/ur5(7-DoF)→7
            names = ([f"left_arm_{i}" for i in range(arm_j)] + ["left_gripper"] +
                     [f"right_arm_{i}" for i in range(arm_j)] + ["right_gripper"])
        else:                                # 兜底：维度不对称就用通用名，保证 len(names)==D
            names = [f"joint_{i}" for i in range(D)]
    return vec, vec.copy(), names


def build_endpose(f):
    le = f["endpose/left_endpose"][()].astype(np.float32)   # (T,7)
    re_ = f["endpose/right_endpose"][()].astype(np.float32)
    if ENDPOSE_WITH_GRIPPER:
        lg = f["endpose/left_gripper"][()][:, None].astype(np.float32)
        rg = f["endpose/right_gripper"][()][:, None].astype(np.float32)
        arr = np.concatenate([le, lg, re_, rg], 1)          # (T,16)
        names = ([f"left_ee_{i}" for i in range(7)] + ["left_gripper"] +
                 [f"right_ee_{i}" for i in range(7)] + ["right_gripper"])
    else:
        arr = np.concatenate([le, re_], 1)                  # (T,14)
        names = [f"left_ee_{i}" for i in range(7)] + [f"right_ee_{i}" for i in range(7)]
    return arr, names


def main():
    global CAMERAS
    eps = find_episodes(SRC_ROOT)
    assert eps, f"没找到 episode*.hdf5，检查 SRC_ROOT: {SRC_ROOT}"
    assert INTR_EXTR_MODE in ("per_frame", "meta_once")
    print(f"发现 {len(eps)} 条 episode；INTR_EXTR_MODE={INTR_EXTR_MODE}  "
          f"ENDPOSE_WITH_GRIPPER={ENDPOSE_WITH_GRIPPER}")

    # —— 按本体自动探测相机（franka/ur5 无 front_camera，写死会 KeyError）——
    with h5py.File(eps[0], "r") as f0:
        CAMERAS = detect_cameras(f0, prefer=CAMERAS)
    assert CAMERAS, "observation/ 下没找到任何带 rgb 的相机组，检查数据结构"
    print(f"本体 {ROBOT_TYPE} 检出相机: {CAMERAS}")

    meta_dir = os.path.join(OUT_ROOT, "meta")
    data_dir = os.path.join(OUT_ROOT, "data", "chunk-000")
    os.makedirs(meta_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)
    for cam in CAMERAS:
        os.makedirs(os.path.join(OUT_ROOT, "videos", "chunk-000",
                                 f"observation.images.{cam}"), exist_ok=True)

    with h5py.File(eps[0], "r") as f0:
        probe = to_even(decode_rgb(f0[f"observation/{CAMERAS[0]}/rgb"][0]))
        VH, VW = probe.shape[:2]
        _, _, ENDNAMES = (build_endpose(f0)[0], None, build_endpose(f0)[1])
    ENDDIM = len(ENDNAMES)

    tasks, task2idx = [], {}
    episodes_meta, episodes_stats = [], []
    global_index = 0
    state_names = None
    # meta_once 用：记录相机参数基准 + 变化幅度
    cam_base = {c: None for c in CAMERAS}     # (intr3x3, extr3x4, c2w4x4) from ep0 f0
    cam_frame_var = {c: 0.0 for c in CAMERAS} # 单 episode 内逐帧最大变化
    cam_ep_var = {c: 0.0 for c in CAMERAS}    # 跨 episode（各自 f0 相对 ep0 f0）最大变化

    for ep_i, h5path in enumerate(eps):
        with h5py.File(h5path, "r") as f:
            T = f["joint_action/vector"].shape[0]
            state, action, state_names = build_state_action(f)
            endpose, _ = build_endpose(f)

            # 读相机参数（两种模式都读，很小）
            cam_params = {}
            for cam in CAMERAS:
                g = f[f"observation/{cam}"]
                cam_params[cam] = (g["intrinsic_cv"][()].astype(np.float32),   # (T,3,3)
                                   g["extrinsic_cv"][()].astype(np.float32),   # (T,3,4)
                                   g["cam2world_gl"][()].astype(np.float32))   # (T,4,4)
                if INTR_EXTR_MODE == "meta_once":
                    intr, extr, c2w = cam_params[cam]
                    if cam_base[cam] is None:  # 基准 = ep0 f0
                        cam_base[cam] = (intr[0], extr[0], c2w[0])
                        cam_frame_var[cam] = float(np.abs(extr - extr[0]).max())
                    cam_ep_var[cam] = max(cam_ep_var[cam],
                                          float(np.abs(extr[0] - cam_base[cam][1]).max()))

            prompt = load_instruction(h5path, TASK_PROMPT)
            if prompt not in task2idx:
                task2idx[prompt] = len(tasks); tasks.append(prompt)
            t_idx = task2idx[prompt]

            # 视频
            vid_stat = {}
            for cam in CAMERAS:
                vpath = os.path.join(OUT_ROOT, "videos", "chunk-000",
                                     f"observation.images.{cam}", f"episode_{ep_i:06d}.mp4")
                w = imageio.get_writer(vpath, fps=FPS, codec="libx264",
                                       macro_block_size=1, ffmpeg_params=["-pix_fmt", "yuv420p"])
                sample, rgb_ds = [], f[f"observation/{cam}/rgb"]
                for t in range(T):
                    img = to_even(decode_rgb(rgb_ds[t]))
                    w.append_data(img)
                    if t % max(1, T // 10) == 0:
                        sample.append(img)
                w.close()
                vid_stat[f"observation.images.{cam}"] = stats_video(sample)

            # parquet
            rows = {
                "observation.state":   [state[t].tolist() for t in range(T)],
                "action":              [action[t].tolist() for t in range(T)],
                "observation.endpose": [endpose[t].tolist() for t in range(T)],
                "timestamp":   [float(t) / FPS for t in range(T)],
                "frame_index": list(range(T)),
                "episode_index": [ep_i] * T,
                "index": list(range(global_index, global_index + T)),
                "task_index": [t_idx] * T,
            }
            if INTR_EXTR_MODE == "per_frame":
                for cam in CAMERAS:
                    intr, extr, c2w = cam_params[cam]
                    rows[f"observation.{cam}.intrinsic"] = [intr[t].reshape(-1).tolist() for t in range(T)]
                    rows[f"observation.{cam}.extrinsic"] = [extr[t].reshape(-1).tolist() for t in range(T)]
                    rows[f"observation.{cam}.cam2world"] = [c2w[t].reshape(-1).tolist() for t in range(T)]
            pd.DataFrame(rows).to_parquet(
                os.path.join(data_dir, f"episode_{ep_i:06d}.parquet"), index=False)

            # stats
            est = {
                "observation.state": stats_num(state),
                "action": stats_num(action),
                "observation.endpose": stats_num(endpose),
                "timestamp": stats_num(np.array(rows["timestamp"])[:, None]),
                "frame_index": stats_num(np.array(rows["frame_index"])[:, None]),
                "episode_index": stats_num(np.array(rows["episode_index"])[:, None]),
                "index": stats_num(np.array(rows["index"])[:, None]),
                "task_index": stats_num(np.array(rows["task_index"])[:, None]),
            }
            est.update(vid_stat)
            if INTR_EXTR_MODE == "per_frame":
                for cam in CAMERAS:
                    intr, extr, c2w = cam_params[cam]
                    est[f"observation.{cam}.intrinsic"] = stats_num(intr.reshape(T, -1))
                    est[f"observation.{cam}.extrinsic"] = stats_num(extr.reshape(T, -1))
                    est[f"observation.{cam}.cam2world"] = stats_num(c2w.reshape(T, -1))

            episodes_stats.append({"episode_index": ep_i, "stats": est})
            episodes_meta.append({"episode_index": ep_i, "tasks": [prompt], "length": T})
            global_index += T
            print(f"  ep{ep_i:04d}: T={T}  task='{prompt[:40]}'")

    # ================= meta =================
    D = len(state_names)
    features = {}
    for cam in CAMERAS:
        features[f"observation.images.{cam}"] = {
            "dtype": "video", "shape": [VH, VW, 3],
            "names": ["height", "width", "channel"],
            "info": {"video.fps": float(FPS), "video.height": VH, "video.width": VW,
                     "video.channels": 3, "video.codec": "h264", "video.pix_fmt": "yuv420p",
                     "video.is_depth_map": False, "has_audio": False}}
    features["observation.state"] = {"dtype": "float32", "shape": [D], "names": state_names}
    features["action"]            = {"dtype": "float32", "shape": [D], "names": state_names}
    features["observation.endpose"] = {"dtype": "float32", "shape": [ENDDIM], "names": ENDNAMES}
    if INTR_EXTR_MODE == "per_frame":
        for cam in CAMERAS:
            features[f"observation.{cam}.intrinsic"] = {"dtype": "float32", "shape": [9], "names": None}
            features[f"observation.{cam}.extrinsic"] = {"dtype": "float32", "shape": [12], "names": None}
            features[f"observation.{cam}.cam2world"] = {"dtype": "float32", "shape": [16], "names": None}
    for k, s in (("timestamp", "float32"), ("frame_index", "int64"),
                 ("episode_index", "int64"), ("index", "int64"), ("task_index", "int64")):
        features[k] = {"dtype": s, "shape": [1], "names": None}

    n_ep, total_frames = len(eps), global_index
    info = {
        "codebase_version": CODEBASE_VERSION, "robot_type": ROBOT_TYPE,
        "total_episodes": n_ep, "total_frames": total_frames, "total_tasks": len(tasks),
        "total_videos": n_ep * len(CAMERAS), "total_chunks": 1, "chunks_size": CHUNK_SIZE,
        "fps": FPS, "splits": {"train": f"0:{n_ep}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": features,
    }
    if INTR_EXTR_MODE == "meta_once":
        info["camera_params_path"] = "meta/camera.json"
    json.dump(info, open(os.path.join(meta_dir, "info.json"), "w", encoding="utf-8"),
              indent=4, ensure_ascii=False)

    with open(os.path.join(meta_dir, "tasks.jsonl"), "w", encoding="utf-8") as fp:
        for i, t in enumerate(tasks):
            fp.write(json.dumps({"task_index": i, "task": t}, ensure_ascii=False) + "\n")
    with open(os.path.join(meta_dir, "episodes.jsonl"), "w", encoding="utf-8") as fp:
        for e in episodes_meta:
            fp.write(json.dumps(e, ensure_ascii=False) + "\n")
    with open(os.path.join(meta_dir, "episodes_stats.jsonl"), "w", encoding="utf-8") as fp:
        for e in episodes_stats:
            fp.write(json.dumps(e, ensure_ascii=False) + "\n")

    # meta_once：写 camera.json + 恒定性检查/警告
    if INTR_EXTR_MODE == "meta_once":
        cam_json, warned = {}, False
        for cam in CAMERAS:
            intr0, extr0, c2w0 = cam_base[cam]
            const_frames = cam_frame_var[cam] <= CONST_TOL
            const_eps = cam_ep_var[cam] <= CONST_TOL
            cam_json[cam] = {
                "intrinsic_cv": intr0.tolist(),                # 3x3
                "extrinsic_cv_world2cam": extr0.tolist(),      # 3x4 [R|t]
                "cam2world_gl": c2w0.tolist(),                 # 4x4
                "note": "values sampled from episode0 frame0",
                "constant_across_frames": bool(const_frames),
                "constant_across_episodes": bool(const_eps),
                "max_extrinsic_dev_within_ep0": cam_frame_var[cam],
                "max_extrinsic_dev_across_eps": cam_ep_var[cam],
            }
            if not (const_frames and const_eps):
                warned = True
                print(f"  ⚠️ [{cam}] 外参非恒定 "
                      f"(帧内Δ={cam_frame_var[cam]:.4g}, 跨epΔ={cam_ep_var[cam]:.4g})："
                      f"meta_once 只存了 ep0f0 一份，会丢失变化 → 该相机建议改用 per_frame")
        json.dump(cam_json, open(os.path.join(meta_dir, "camera.json"), "w", encoding="utf-8"),
                  indent=4, ensure_ascii=False)
        if not warned:
            print("  ✅ 所有相机内外参在帧内与跨 episode 均恒定，meta_once 无信息损失")

    print(f"\n✅ 完成：{n_ep} 条 / {total_frames} 帧 → {OUT_ROOT}")
    print("   meta/{info.json, tasks.jsonl, episodes.jsonl, episodes_stats.jsonl}"
          + ("[, camera.json]" if INTR_EXTR_MODE == "meta_once" else "") + " 已生成")


if __name__ == "__main__":
    main()