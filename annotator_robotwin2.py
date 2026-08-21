"""
RoboTwin 2.0 → LeRobot v2.1 版：在 head_camera 视频上人工点击夹爪中心，
把 (frame_idx, u, v, 该帧选定臂的 EEF 位姿) 存成 CSV，供 estimator_robotwin2.py 解 g。

与 InternData-A1 版的差异（都在本文件头集中说明）：
  1) 双臂：位姿来源是 observation.endpose（14 维=左7+右7，或 16 维=左7+左夹1+右7+右夹1），
     按 --arm 切出该臂的 7 维 [x,y,z, q0,q1,q2,q3]。
  2) 相机：用 head_camera（静态俯视，能看到夹爪）。left/right_camera 是腕部相机、跟着臂动，
     夹爪在画面里几乎不动，不能用来标定。
  3) 视频：observation.images.<camera>（h264/yuv420p，转换脚本 FPS 默认 30）。
  4) 四元数按数据集原始顺序原样存进 CSV（列名标 wxyz，仅为占位）；
     wxyz↔xyzw 的解释统一放到 estimator 里用 EE_QUAT_ORDER 一个开关控制，避免两处打架。

操作键：鼠标左键点夹爪中心；c 确认并记录，s 跳过，r 重新点，q 退出并保存。

用法：注意要修改手臂是right/left
  python annotator_robotwin2.py --root <本体转换目录> --arm right --episode 0 --interval 8 --scale 4 --output ann_franka_ep0.csv
  python annotator_robotwin2.py --root .\lerobot_out\robotwin_beat_block_hammer_arx_clean --arm left --episode 0 --interval 8 --scale 4 --output ann_arx_ep0.csv
  """
import os
import argparse
import cv2
import numpy as np
import pandas as pd
import av

ENDPOSE_COL = 'observation.endpose'          # 双臂：14 或 16 维
EE_CSV_COLS = ['ee_x', 'ee_y', 'ee_z', 'ee_qw', 'ee_qx', 'ee_qy', 'ee_qz']  # 存该臂 7 维（原始四元数顺序）


def slice_arm(endpose_row, arm):
    """从双臂 endpose 里切出单臂 7 维 [x,y,z,q0,q1,q2,q3]。
       14 维布局=[L7, R7]；16 维布局=[L7, Lg, R7, Rg]（带开合标量）。"""
    d = len(endpose_row)
    if d == 14:
        return endpose_row[0:7] if arm == 'left' else endpose_row[7:14]
    elif d == 16:
        return endpose_row[0:7] if arm == 'left' else endpose_row[8:15]
    else:
        raise ValueError(f"endpose 维度 {d} 非 14/16，无法自动切臂；请检查转换时的 ENDPOSE_WITH_GRIPPER")


class VideoAnnotator:
    def __init__(self, video_path, parquet_path, arm, interval=8, output_csv='annotations.csv', scale=3.0):
        self.video_path = video_path
        self.parquet_path = parquet_path
        self.arm = arm
        self.scale = float(scale)
        self.interval = interval
        self.output_csv = output_csv

        self.container = av.open(video_path)
        self.video_stream = self.container.streams.video[0]
        self.fps = float(self.video_stream.average_rate)
        self.total_frames = self.video_stream.frames or None
        self.width = self.video_stream.codec_context.width
        self.height = self.video_stream.codec_context.height
        print(f"视频: {self.width}x{self.height}, {self.fps:.2f} fps, "
              f"总帧数: {self.total_frames if self.total_frames else '未知'}")

        df = pd.read_parquet(parquet_path)
        if ENDPOSE_COL not in df.columns:
            raise ValueError(f"Parquet 缺少 '{ENDPOSE_COL}' 列；现有列: {list(df.columns)}")
        endpose = np.stack(df[ENDPOSE_COL].values).astype(np.float64)   # (N,14/16)
        self.ee_poses = np.array([slice_arm(r, arm) for r in endpose])  # (N,7) 选定臂
        self.num_poses = self.ee_poses.shape[0]
        print(f"EEF 位姿: {self.num_poses} 帧（{ENDPOSE_COL} 切出 --arm={arm} 的 7 维；四元数按原始顺序）")

        self.annotations = []
        self.current_frame = None
        self.frame_idx = 0
        self.click_point = None
        self.window_name = f'Annotation (head_camera, arm={arm})'
        self.running = True

        cv2.namedWindow(self.window_name)
        cv2.setMouseCallback(self.window_name, self.mouse_callback)

    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.click_point = (int(round(x / self.scale)), int(round(y / self.scale)))
            self.display_frame()

    def get_ee_at_frame(self, frame_idx):
        return self.ee_poses[min(frame_idx, self.num_poses - 1)]

    def display_frame(self):
        if self.current_frame is None:
            return
        img = self.current_frame.copy()
        if self.scale != 1.0:
            img = cv2.resize(img, None, fx=self.scale, fy=self.scale,
                             interpolation=cv2.INTER_LINEAR)
        H = img.shape[0]
        if self.click_point is not None:
            u, v = self.click_point                                    # 原图坐标（存 CSV 用这个）
            du, dv = int(round(u * self.scale)), int(round(v * self.scale))  # 放大后的显示坐标
            cv2.circle(img, (du, dv), 6, (0, 255, 0), -1)
            cv2.putText(img, f"({u}, {v})", (du + 10, dv - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(img, f"Frame {self.frame_idx}  arm={self.arm}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(img, "click gripper center | c=confirm  s=skip  r=reset  q=quit",
                    (10, max(20, H - 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.imshow(self.window_name, img)

    def run(self):
        frame_idx = 0
        self.container.seek(0)
        for packet in self.container.demux(self.video_stream):
            for frame_raw in packet.decode():
                frame_rgb = frame_raw.to_ndarray(format='rgb24')
                frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

                if frame_idx % self.interval == 0:
                    self.current_frame = frame_bgr
                    self.frame_idx = frame_idx
                    self.click_point = None
                    self.display_frame()
                    while True:
                        key = cv2.waitKey(0) & 0xFF
                        if key == ord('q'):
                            self.running = False
                            break
                        elif key == ord('c'):
                            if self.click_point is None:
                                print("未点击任何点，请先点击夹爪中心")
                                continue
                            u, v = self.click_point
                            ee = self.get_ee_at_frame(frame_idx)
                            self.annotations.append((frame_idx, u, v, ee))
                            print(f"Frame {frame_idx}: pixel=({u}, {v}), "
                                  f"ee={np.round(ee, 4).tolist()}")
                            break
                        elif key == ord('s'):
                            print(f"Frame {frame_idx}: skipped")
                            break
                        elif key == ord('r'):
                            self.click_point = None
                            self.display_frame()
                            print("已取消当前点，请重新点击")
                            continue

                    if not self.running:
                        break

                frame_idx += 1
                if self.total_frames and frame_idx >= self.total_frames:
                    break
            if not self.running:
                break

        self.container.close()
        cv2.destroyAllWindows()

        if self.annotations and self.output_csv:
            rows = [[fi, u, v, *ee.tolist()] for (fi, u, v, ee) in self.annotations]
            df_out = pd.DataFrame(rows, columns=['frame_idx', 'u', 'v'] + EE_CSV_COLS)
            df_out.to_csv(self.output_csv, index=False)
            print(f"共 {len(df_out)} 个标注点，已保存至: {self.output_csv}")
        elif self.output_csv:
            print("未标注任何点，不保存文件")


def main():
    ap = argparse.ArgumentParser(description="RoboTwin2.0→LeRobot v2.1 head_camera 夹爪中心标注器")
    ap.add_argument('--root', required=True,
                    help='某本体转换后的 LeRobot 目录（含 data/ meta/ videos/），'
                         '例如 .\\lerobot_out\\robotwin_beat_block_hammer_franka_clean')
    ap.add_argument('--camera', default='head_camera',
                    help='用于标注的相机（默认 head_camera，静态俯视）')
    ap.add_argument('--arm', choices=['left', 'right'], default='right',
                    help='标定哪条臂的夹爪（选动得多、看得清的那条）')
    ap.add_argument('--episode', type=int, default=0)
    ap.add_argument('--interval', type=int, default=8, help='每隔多少帧标一帧')
    ap.add_argument('--output', default='annotations.csv')
    ap.add_argument('--scale', type=float, default=3.0, help='标注窗口放大倍数（不影响存入 CSV 的原图坐标）')
    args = ap.parse_args()

    ep = args.episode
    parquet = os.path.join(args.root, 'data', 'chunk-000', f'episode_{ep:06d}.parquet')
    video = os.path.join(args.root, 'videos', 'chunk-000',
                         f'observation.images.{args.camera}', f'episode_{ep:06d}.mp4')
    VideoAnnotator(video, parquet, args.arm, args.interval, args.output, args.scale).run()


if __name__ == "__main__":
    main()
