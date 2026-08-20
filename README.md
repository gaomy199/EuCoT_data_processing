# RoboTwin 2.0 → LeRobot v2.1 转换与相机标定工具链

把 [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin) 官方原始 XPolicyLab-format HDF5
（带内外参 + 末端位姿）转换成标准 **LeRobot v2.1** 数据集，并在此基础上用「人工标注 + 重投影求解」
标定每个机器人本体的 **夹爪中心偏移 g（TCP 相对 EEF 的平移）**，最后把结果叠回视频做可视化验证。

RoboTwin 2.0 原始数据自带相机内参、外参和末端 EEF 位姿，**唯独没有夹爪中心（TCP）位姿**，
所以本工具链的核心就是：用头相机上人工点的夹爪中心像素 + 已知内外参 + EEF 位姿，反解出 g。

---

## 流水线

```
download_robotwin2_raw.py      1. 从 HuggingFace 下载原始 HDF5（每本体取一个小样本），核查字段
        │
robotwin2_to_lerobot_v21.py    2. 原始 HDF5 → LeRobot v2.1（自动探测相机、自适应关节维度）
        │
robotwin2_verify_lerobot_v21.py 3. 转换后自检（校验产出数据集是否规整）
        │
annotator_robotwin2.py         4. 在 head_camera 视频上人工点夹爪中心 → 标注 CSV
        │
estimator_robotwin2.py         5. 用标注 + 自带内外参重投影求解 g（每本体一个）
        │
plot_robotwin2.py              6. 把 g 反推的夹爪中心轨迹叠回视频，肉眼验证
```

---

## 文件说明

### `download_robotwin2_raw.py` — 下载 + 核查
从 `TianxingChen/RoboTwin2.0` 的 `dataset/<task>/<embodiment>_<config>_<count>.zip` 下载原始
XPolicyLab-format HDF5。数据是**任务优先**布局，本体不是顶层目录。

- `explore()`：扫全库，打印全部任务表 + 按**本体**聚合的 zip 数/大小，并给出「每本体最小 clean 样本」推荐。
- `explore_task("beat_block_hammer")`：只看某任务下的 `<本体>_<配置>` zip。
- `download_samples_per_embodiment()`：每本体各下一个最小 clean 样本，逐个解压并 dump HDF5 字段。
- `inspect_h5(path)`：递归打印结构，判定内参/外参/末端/关节是否齐全，存一帧相机图。

> 注意：某任务目录下的 `demo_clean.zip` **不是第六种机器人**，它是默认基准配置包，本体就是 aloha-agilex，
> 与 `aloha-agilex_clean_50.zip` 重合；按本体采样时跳过它（脚本已自动过滤无 episode 数后缀的包）。

### `robotwin2_to_lerobot_v21.py` — 格式转换（主脚本）
原始 HDF5 → 标准 LeRobot v2.1。**一套代码适配全部 5 种本体**：

- 相机**自动探测**：从 `observation/` 下挑真正带 `rgb` 的相机组（franka/ur5 无 `front_camera`，aloha 才有）。
- 关节维度**自适应**：按 `joint_action/vector` 实际宽度推每臂关节数（6-DoF→14，7-DoF→16）。
- 两个开关：
  - `INTR_EXTR_MODE`：`per_frame`（内外参逐帧写进 parquet）/ `meta_once`（只写一份到 `meta/camera.json`，
    并检查是否逐帧/跨 episode 恒定）。
  - `ENDPOSE_WITH_GRIPPER`：`False`→endpose 14 维（仅位姿）/ `True`→16 维（含开合标量）。

产出标准 LeRobot v2.1：`meta/{info,tasks,episodes,episodes_stats}` + `data/chunk-000/*.parquet` + `videos/.../*.mp4`。

### `robotwin2_verify_lerobot_v21.py` — 转换后自检
对转换产出的 LeRobot v2.1 数据集做规整性校验（meta 一致性、维度、视频/条数对齐等）。
建议每转完一个本体跑一遍再进入标定。具体参数见文件内说明。

### `annotator_robotwin2.py` — 夹爪中心标注器
在 **head_camera**（静态俯视，能看到夹爪）视频上逐帧人工点夹爪中心，把
`(frame_idx, u, v, 选定臂的 EEF 7 维位姿)` 存成 CSV。左键点、`c` 确认、`s` 跳过、`r` 重点、`q` 保存退出。

### `estimator_robotwin2.py` — 求解 g（核心）
用标注 + 数据集自带内外参，最小二乘重投影求解夹爪中心偏移 g：
```
EEF位姿(world) --加 g--> TCP(world) --extrinsic_cv(world→cam)--> 相机系 --K--> 像素
```
- `--solve g`：解 g，输出重投影 RMSE。**RoboTwin 无 TCP 真值，RMSE 就是唯一验收标准**。
- `--solve extrinsics`：反过来用 g + 标注做 PnP 解 base→cam，与自带外参对答案（sanity check）。

### `plot_robotwin2.py` — 可视化验证
把 g 反推的夹爪中心（或末端 EEF）未来轨迹按深度着色叠到 head 视频上，可选画夹爪线框与 EEF 坐标轴。
轨迹/线框贴合画面里真实夹爪 = g 与内外参都对。

---

## 快速开始（以 franka 为例）

```bash
# 1. 探测 + 下载（在 download_robotwin2_raw.py 里改好目标后运行）
python download_robotwin2_raw.py

# 2. 转换（改脚本顶部 SRC_ROOT / OUT_ROOT / ROBOT_TYPE）
python robotwin2_to_lerobot_v21.py

# 3. 自检
python robotwin2_verify_lerobot_v21.py --root .\lerobot_out\robotwin_beat_block_hammer_franka_clean

# 4. 标注（右臂、每 8 帧标一帧，标 8~12 个姿态拉开的点）
python annotator_robotwin2.py --root .\lerobot_out\robotwin_beat_block_hammer_franka_clean ^
    --arm right --episode 0 --interval 8 --output ann_franka_ep0.csv

# 5. 解 g
python estimator_robotwin2.py --root .\lerobot_out\robotwin_beat_block_hammer_franka_clean ^
    --episode 0 --annotations ann_franka_ep0.csv --solve g

# 6. 可视化验证（--g 用上一步解出的三个数）
python plot_robotwin2.py --root .\lerobot_out\robotwin_beat_block_hammer_franka_clean ^
    --arm right --episode 0 --project gplus --g 0.142930 0.000129 -0.003412 ^
    --gripper --axes --output vis_franka_ep0.mp4
```

五个本体各跑一遍 4~6 步，记下各自的 g，就得到「每本体的 TCP 标定值」。

---

## 关键约定（踩过的坑，务必遵守）

| 约定 | 说明 |
|---|---|
| **5 种本体 / 自由度** | aloha-agilex、arx-x5、piper = 6-DoF（单臂 6+1，双臂 14）；franka、ur5 = 7-DoF（单臂 7+1，双臂 16） |
| **双臂 endpose** | `observation.endpose` 是双臂 14 维 `[左7, 右7]`（或 16 维带夹爪标量），标定/可视化前先按 `--arm` 切出该臂 7 维 |
| **四元数顺序** | 一律 **wxyz**（SAPIEN 惯例），scipy `from_quat` 需 xyzw，代码里已重排 |
| **内参格式** | `observation.<cam>.intrinsic` = 拍平的 3×3（9 个数），reshape 即得 K |
| **外参格式 + 方向** | `observation.<cam>.extrinsic` = `extrinsic_cv` = world→cam 的 3×4 `[R\|t]`，**本来就是 base→cam，直接用，绝不取逆** |
| **标定相机** | 只用 **head_camera**（静态俯视）；left/right 是腕部相机、跟着臂动，不能用来标定 |
| **无 TCP 真值** | RoboTwin 没有 `tcp_to_robot_pose`，无标准答案可对 → **重投影 RMSE 就是唯一验收依据**（≲5 px 视为可信） |
| **`--arm` 一致性** | annotator / estimator / plot 三处的臂必须一致，否则轨迹会叠到另一条臂 |

### `--g` 传参小坑
argparse 不认「带负号的科学计数法」（如 `-3.4120e-03` 会被当成选项名，报 `expected 3 arguments`）。
传 `--g` 时用普通小数（`-0.003412`）。estimator 末尾打印的 `--g ...` 那行是 `:.6f` 格式、可直接复制。

---

## 依赖

```bash
pip install -U huggingface_hub h5py numpy pandas pyarrow opencv-python imageio imageio-ffmpeg av scipy
```

- 需在已装好 **LeRobot v2.1** 的环境里运行（转换产出对齐 v2.1，别用 v3.0）。
- 视频解码用 PyAV（原始 av1 / 转换后 h264 都支持）。
- 国内拉 HuggingFace 慢可设 `export HF_ENDPOINT=https://hf-mirror.com`（Windows PowerShell：`$env:HF_ENDPOINT="https://hf-mirror.com"`）。

---

## 数据布局参考

原始下载（HuggingFace）：
```
dataset/<task>/<embodiment>_<config>_<count>.zip
  解压后：<task>/<emb>_<config>_<count>/data/episode*.hdf5 + instructions/episode*.json
```

转换产出（LeRobot v2.1）：
```
<OUT_ROOT>/
├── meta/{info.json, tasks.jsonl, episodes.jsonl, episodes_stats.jsonl}[, camera.json]
├── data/chunk-000/episode_000000.parquet ...
└── videos/chunk-000/observation.images.<cam>/episode_000000.mp4 ...
```
