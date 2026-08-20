"""
RoboTwin 2.0 原始 HDF5 下载 + 解压 + 字段核查

关键改动（本轮）：
  explore() 现在有两种粒度：
    - explore()            —— 扫全库，按【本体】聚合：每个本体有多少 zip、总大小、
                              覆盖多少任务、clean/randomized 各几个，并直接给出
                              "每个本体最小的一个 clean 样本"（正好用来做 TCP 解算 + 可视化验证）
    - explore_task(TASK)   —— 老行为：只列某个任务下的 <本体>_<配置> zip 及大小

  数据源仍是 TianxingChen/RoboTwin2.0 的原始 XPolicyLab-format HDF5
  （带 intrinsic_cv / extrinsic_cv / endpose），而不是 LeRobot v3.0 那个纯关节角版本。

仓库真实结构（约 1.47 TB，任务优先，本体不是顶层目录！）：
  <root>/<task>/<embodiment>_<config>_<count>.zip
    root       : 现役是 "dataset/"；老论文里叫 "RoboTwin2_dataset/"。本脚本自动探测。
    task       : ~50 个（adjust_bottle … turn_switch）
    embodiment : aloha-agilex / arx-x5 / franka / piper / ur5（每任务不一定五种都全）
    config     : clean（每本体每任务 50 条）/ randomized（500 条，域随机）
  例：dataset/beat_block_hammer/aloha-agilex_clean_50.zip  (~229 MB)
  → 想"每个本体下一个小样本"，就挑各本体最小的 clean_50，见 explore() 末尾输出。
  解压后：<task>/<emb>_<config>_<count>/data/episode*.hdf5 + instructions/episode*.json

各本体维度提醒（决定 state/action 用 joint 还是 ee 时看这个）：
  aloha-agilex / arx-x5 / piper = 6-DoF → 单臂 6 关节+1 夹爪=7，双臂 14 维
  franka / ur5                 = 7-DoF → 单臂 7+1=8，双臂 16 维
  原生 HDF5 里 joint_action 和 endpose 都有，两个都会被 dump 出来给你选。

前提：
  pip install -U huggingface_hub h5py numpy opencv-python
  （zip 里有 numpy pickle，HF 会标 pickle 警告，是正常的官方包）

用法：
  1) explore()                       —— 先看全库本体分布 + 每本体推荐样本
  2) 想细看某任务：explore_task("beat_block_hammer")
  3) 单个下载核查：改 TASK / TARGET_ZIP，跑 download_extract_inspect()
  4) 一键每本体各下一个最小 clean 样本：download_samples_per_embodiment()
"""
import os
import re
import glob
import zipfile
from collections import defaultdict

import h5py
import numpy as np
from huggingface_hub import HfApi, hf_hub_download

REPO = "TianxingChen/RoboTwin2.0"
# 现役原始轨迹目录是 dataset/；老论文写的是 RoboTwin2_dataset/。按顺序自动探测。
ROOT_CANDIDATES = ["dataset", "RoboTwin2_dataset"]

TASK       = "beat_block_hammer"                 # explore_task / 单下载时用
TARGET_ZIP = "ur5_clean_50.zip"         # 单下载时用
# aloha-agilex_clean_50.zip arx-x5_clean_50.zip franka_clean_50.zip piper_clean_50.zip ur5_clean_50.zip

DL_DIR = "./data/robotwin2_raw"        # zip 下载到这
DS_DIR = "./data/robotwin2_raw_ds"     # 解压后的 HDF5 放这

# 已知 5 种本体，用来给输出排序；未知的本体名会排在后面（也照样统计，不会漏）
EMB_ORDER = ["aloha-agilex", "arx-x5", "franka", "piper", "ur5"]

api = HfApi()

INTRINSIC_HINTS = ("intrinsic", "camera_matrix", "cam_k")
EXTRINSIC_HINTS = ("extrinsic", "cam2world", "cam_to", "camera_pose", "camera_to")
TCP_HINTS       = ("endpose", "end_effector", "eef", "ee_pose", "tcp")
JOINT_HINTS     = ("joint_action", "joint", "qpos", "arm_")

_ZIP_RE = re.compile(r"^(?P<emb>.+?)_(?P<config>[A-Za-z][A-Za-z\-]*)_(?P<count>\d+)\.zip$")


# ----------------------------------------------------------------------------- #
#  底层：HF 目录树 / 文件名解析 / 根目录探测
# ----------------------------------------------------------------------------- #
def tree(path, recursive=False):
    return list(api.list_repo_tree(REPO, path_in_repo=path, repo_type="dataset",
                                   recursive=recursive))


def _is_dir(entry):
    return type(entry).__name__ == "RepoFolder"


def _is_file(entry):
    return type(entry).__name__ == "RepoFile"


def parse_zip(fname):
    """'aloha-agilex_clean_50.zip' -> ('aloha-agilex', 'clean', 50)。解析不了就走回退切分。"""
    m = _ZIP_RE.match(fname)
    if m:
        return m.group("emb"), m.group("config"), int(m.group("count"))
    stem = fname[:-4] if fname.lower().endswith(".zip") else fname
    parts = stem.split("_")
    count = int(parts.pop()) if parts and parts[-1].isdigit() else None
    config = parts.pop() if parts and not (parts and parts[-1].isdigit()) else None
    emb = "_".join(parts) if parts else stem
    return emb, config, count


def _fmt_size(nbytes):
    if not nbytes:
        return "?"
    for unit, div in (("TB", 1e12), ("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if nbytes >= div:
            return f"{nbytes/div:.1f} {unit}"
    return f"{nbytes} B"


def resolve_root():
    """挑一个真实存在、且下面挂着任务子目录的根。找不到就返回第一个候选。"""
    for cand in ROOT_CANDIDATES:
        try:
            entries = tree(cand)
        except Exception:
            continue
        if any(_is_dir(e) for e in entries):     # 里面有任务子目录 → 就是它
            return cand
    return ROOT_CANDIDATES[0]


def collect_zip_records(root=None):
    """
    递归列 <root>/ 下所有 zip，解析成结构化记录：
      {task, emb, config, count, size, fname, path}
    只跑一次 recursive 列举（约几百条），后面所有聚合都基于它。
    """
    root = root or resolve_root()
    records = []
    for e in api.list_repo_tree(REPO, path_in_repo=root, repo_type="dataset",
                                recursive=True):
        if not _is_file(e) or not e.path.endswith(".zip"):
            continue
        rel = e.path[len(root) + 1:]             # <task>/<zip>
        parts = rel.split("/")
        if len(parts) < 2:                       # 直接挂在 root 下的 zip（非任务数据）跳过
            continue
        task, fname = parts[0], parts[-1]
        emb, config, count = parse_zip(fname)
        # 只保留严格 <emb>_<config>_<count>.zip 的按本体数据；
        # demo_clean.zip / demo_randomized.zip 这类默认配置包（本体=aloha-agilex，
        # 与 aloha-agilex_*_*.zip 重合）没有 episode 数后缀 → count is None，跳过，
        # 免得在按本体聚合时冒出个假的 "demo" 本体、或把 aloha 重复下一遍。
        if count is None:
            continue
        records.append(dict(task=task, emb=emb, config=config, count=count,
                            size=getattr(e, "size", 0) or 0, fname=fname, path=e.path))
    return root, records


def _print_task_table(tasks, ncols=3):
    """把全部任务名按列优先（竖着读是字母序）排成一张带编号的表打印。"""
    if not tasks:
        return
    width = max(len(t) for t in tasks) + 2
    rows = (len(tasks) + ncols - 1) // ncols
    for r in range(rows):
        line = ""
        for c in range(ncols):
            i = c * rows + r          # 列优先：同一列自上而下连续
            if i < len(tasks):
                line += f"{i+1:>3}. {tasks[i]:<{width}}"
        print("  " + line.rstrip())


def _emb_sort_key(emb):
    return (EMB_ORDER.index(emb) if emb in EMB_ORDER else len(EMB_ORDER), emb)


def pick_sample_per_embodiment(records, prefer_config="clean"):
    """
    每个本体挑"最适合做小样本验证"的一个 zip：
    优先 config==prefer_config（clean 更小、50 条足够解 TCP），其中取体积最小的；
    若某本体没有 clean，则退而取该本体所有 zip 里最小的。
    返回 {emb: record}。
    """
    by_emb = defaultdict(list)
    for r in records:
        by_emb[r["emb"]].append(r)
    picks = {}
    for emb, rs in by_emb.items():
        clean = [r for r in rs if (r["config"] or "").lower() == prefer_config]
        pool = clean if clean else rs
        picks[emb] = min(pool, key=lambda r: r["size"] or float("inf"))
    return picks


# ----------------------------------------------------------------------------- #
#  explore：全库按本体聚合（本轮新增的主功能）
# ----------------------------------------------------------------------------- #
def explore():
    """扫全库，按【本体】汇总；末尾直接给出每本体推荐的最小 clean 样本。"""
    print("=" * 78, f"\nREPO: {REPO}\n", "=" * 78, sep="")
    root, records = collect_zip_records()
    print(f"探测到原始轨迹根目录: {root}/")

    if not records:
        print("⚠️ 没在该根目录下解析到任何 <task>/<emb>_<config>_<count>.zip。")
        print("   可能仓库结构又调整了，把 ROOT_CANDIDATES 里加上你在网页 Files 里看到的目录名。")
        return

    tasks = sorted({r["task"] for r in records})
    embs  = sorted({r["emb"]  for r in records}, key=_emb_sort_key)
    total_zip  = len(records)
    total_size = sum(r["size"] for r in records)
    print(f"任务数: {len(tasks)}   zip 总数: {total_zip}   总大小: {_fmt_size(total_size)}")
    print(f"检出本体: {', '.join(embs)}")

    # ---- 全部任务名（表格）----
    print(f"\n---- 全部任务（{len(tasks)} 个）----")
    _print_task_table(tasks, ncols=3)

    # ---- 逐本体汇总表 ----
    print(f"\n---- 各本体汇总 ----")
    hdr = f"  {'本体':<14}{'zip数':>6}{'总大小':>11}{'覆盖任务':>9}   配置分布(个数/合计大小)"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for emb in embs:
        rs = [r for r in records if r["emb"] == emb]
        size_sum = sum(r["size"] for r in rs)
        ntask = len({r["task"] for r in rs})
        cfg = defaultdict(lambda: [0, 0])   # config -> [count, bytes]
        for r in rs:
            c = r["config"] or "?"
            cfg[c][0] += 1
            cfg[c][1] += r["size"]
        cfg_str = "  ".join(
            f"{c}:{n}个/{_fmt_size(b)}"
            for c, (n, b) in sorted(cfg.items())
        )
        print(f"  {emb:<14}{len(rs):>6}{_fmt_size(size_sum):>11}{ntask:>9}   {cfg_str}")

    # ---- 每本体推荐的"最小 clean 小样本"（就是你要下来做 TCP 解算/可视化的那批）----
    picks = pick_sample_per_embodiment(records, prefer_config="clean")
    print(f"\n---- 每本体推荐样本（各下这一个即可，优先 clean、体积最小）----")
    print(f"  {'本体':<14}{'大小':>9}   任务 / zip")
    print("  " + "-" * 60)
    picked_total = 0
    for emb in sorted(picks, key=_emb_sort_key):
        r = picks[emb]
        picked_total += r["size"]
        flag = "" if (r["config"] or "").lower() == "clean" else "  (无 clean，取最小)"
        print(f"  {emb:<14}{_fmt_size(r['size']):>9}   {r['task']}/{r['fname']}{flag}")
    print(f"\n  这批加起来约 {_fmt_size(picked_total)}。")
    print("  → 直接 download_samples_per_embodiment() 一键把上面每行下载+解压+核查。")


# ----------------------------------------------------------------------------- #
#  explore_task：老行为，单任务粒度
# ----------------------------------------------------------------------------- #
def explore_task(task=TASK):
    """列指定任务下的 <本体>_<配置> zip 及大小（老 explore 的行为）。"""
    root = resolve_root()
    print(f"\n---- {root}/{task}/ 下的 zip（本体 × 配置）----")
    for z in tree(f"{root}/{task}"):
        if not _is_file(z):
            continue
        size = getattr(z, "size", None)
        print(f"   {z.path.split('/')[-1]:38s} {_fmt_size(size)}")


# ----------------------------------------------------------------------------- #
#  下载 + 解压 + 核查
# ----------------------------------------------------------------------------- #
def download_extract_inspect(task=TASK, target_zip=TARGET_ZIP, inspect=True):
    root = resolve_root()
    rel = f"{root}/{task}/{target_zip}"
    print("下载:", rel)
    local = hf_hub_download(repo_id=REPO, repo_type="dataset",
                            filename=rel, local_dir=DL_DIR)

    out_dir = os.path.join(DS_DIR, task, target_zip.replace(".zip", ""))
    os.makedirs(out_dir, exist_ok=True)
    print("解压 →", out_dir)
    with zipfile.ZipFile(local) as z:
        z.extractall(out_dir)

    h5s = sorted(glob.glob(os.path.join(out_dir, "**", "*.hdf5"), recursive=True))
    print(f"解压得到 {len(h5s)} 个 hdf5")
    if inspect and h5s:
        inspect_h5(h5s[0])
    return out_dir, h5s


def download_samples_per_embodiment(prefer_config="clean", inspect_first=True):
    """
    每个本体各下一个最小 clean 样本（explore() 末尾那张表），逐个下载+解压，
    并对每个本体的第一个 hdf5 跑一次字段核查。正好喂给你的 TCP 解算+可视化。
    """
    _, records = collect_zip_records()
    picks = pick_sample_per_embodiment(records, prefer_config=prefer_config)
    print(f"将为 {len(picks)} 个本体各下载一个样本：")
    for emb in sorted(picks, key=_emb_sort_key):
        print(f"  {emb:<14} <- {picks[emb]['path']}  ({_fmt_size(picks[emb]['size'])})")

    results = {}
    for emb in sorted(picks, key=_emb_sort_key):
        r = picks[emb]
        print(f"\n{'#'*78}\n# 本体 {emb}: {r['task']}/{r['fname']}\n{'#'*78}")
        out_dir, h5s = download_extract_inspect(task=r["task"], target_zip=r["fname"],
                                                inspect=inspect_first)
        results[emb] = (out_dir, h5s)
    print("\n全部完成。各本体解压目录:")
    for emb, (out_dir, h5s) in results.items():
        print(f"  {emb:<14} {out_dir}  ({len(h5s)} 个 hdf5)")
    return results


def inspect_h5(path):
    """递归 dump 结构 + 判定内外参/末端/关节 + 打印 endpose&joint 样例 + 存一路相机首帧。"""
    print(f"\n{'='*70}\n核查: {path}\n{'='*70}\n---- 结构 ----")
    keys, img_keys = [], []

    def walk(name, obj):
        if isinstance(obj, h5py.Dataset):
            keys.append(name)
            print(f"  {name:52s} shape={str(obj.shape):18s} dtype={obj.dtype}")
            n = name.lower()
            if "rgb" in n or "image" in n or "color" in n:
                img_keys.append(name)

    with h5py.File(path, "r") as f:
        f.visititems(walk)

        def hit(hints):
            return [k for k in keys if any(h in k.lower() for h in hints)]
        r_int, r_ext = hit(INTRINSIC_HINTS), hit(EXTRINSIC_HINTS)
        r_tcp, r_jnt = hit(TCP_HINTS), hit(JOINT_HINTS)

        print("\n---- 调研判定 ----")
        print(f"  内参 intrinsic : {'✅ ' + str(r_int[:4]) if r_int else '❌'}")
        print(f"  外参 extrinsic : {'✅ ' + str(r_ext[:4]) if r_ext else '❌'}")
        print(f"  末端 endpose   : {'✅ ' + str(r_tcp[:4]) if r_tcp else '❌'}")
        print(f"  关节 joint     : {'✅ ' + str(r_jnt[:4]) if r_jnt else '❌'}")
        if r_int and r_ext and r_tcp:
            print("  → 原始 HDF5 内外参 + 末端位姿齐全，转 LeRobot 时把这几项塞进 features 即可。")

        for k in (r_tcp[:2] + r_jnt[:1]):
            try:
                arr = np.asarray(f[k][()])
                print(f"  {k}: shape={arr.shape}  [0]={arr[0] if arr.ndim else arr}")
            except Exception:
                pass

        if img_keys:
            _save_frame(f, img_keys[0], path)
        else:
            print("  (未识别到相机 rgb 数据集，看上面结构手动找)")


def _save_frame(f, key, h5path):
    try:
        import cv2
        raw = f[key][0]
        if f[key].dtype == object or isinstance(raw, (bytes, bytearray, np.void)):
            img = cv2.imdecode(np.frombuffer(bytes(raw), np.uint8), cv2.IMREAD_COLOR)
        else:
            img = np.asarray(raw)  # 若已是 [H,W,3]
        out = os.path.splitext(h5path)[0] + f"__{key.replace('/', '_')}_f0.png"
        cv2.imwrite(out, img)
        print(f"  首帧已存: {out}  (来自 {key})")
    except Exception as e:
        print(f"  (存首帧失败: {e})")


if __name__ == "__main__":
    # explore()
    # explore_task("beat_block_hammer")        # 想细看某任务再解开
    # download_samples_per_embodiment()        # 每本体各下一个最小 clean 样本
    download_extract_inspect()               # 只下 TASK/TARGET_ZIP 那一个