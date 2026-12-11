"""跟踪结果的BEV视频：检测框 + 轨迹ID + 历史轨迹尾迹 + 速度

因为 pipeline_pretrained.py 只保存框内点，没有底图时画面只剩框。底图由
extract_background.py 生成（两台雷达各自多帧累积出静态底图，再拼接成一张），
默认按目录约定自动探测，也可以用 --background 显式指定。

配色：白色背景、灰色底图点云、深灰框内点、按类别着色的框/轨迹尾迹。
"""

import os
import argparse
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from tqdm import tqdm
import cv2

CLASS_NAMES = ['person', 'bicycle', 'small vehicle', 'large vehicle', 'other']
# 白底上要够深才看得清（原来黑底用的亮黄/亮绿在白底上几乎看不见）
CLASS_COLORS = {
    0: '#d62728',   # person - 红
    1: '#ff7f0e',   # bicycle - 橙
    2: '#2ca02c',   # small vehicle - 绿
    3: '#1f77b4',   # large vehicle - 蓝
    4: '#9467bd',   # other - 紫
}
BG_COLOR = "white"


def box_corners(x, y, l, w, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    local = np.array([[-l / 2, -w / 2], [l / 2, -w / 2], [l / 2, w / 2], [-l / 2, w / 2]])
    return (np.array([[c, -s], [s, c]]) @ local.T).T + np.array([x, y])


def load_background(path, max_points=150000):
    """加载BEV背景底图，来源见 find_background_h5：旧流程h5 或 extract_background.py 的npy缓存"""
    if not path or not os.path.exists(path):
        return None

    if path.endswith('.npy'):
        a = np.load(path)
    else:
        import h5py, hdf5plugin  # noqa
        with h5py.File(path, 'r') as hf:
            name = hf['frame_index/names'][0].decode()
            a = hf['frames/' + name][:]
        a = a[a[:, 3] > 0.5]
        # 只留静态点，动态目标由检测框负责显示
        if a.shape[1] > 6:
            a = a[a[:, 6] == 0]
        a = a[:, :2]

    if len(a) > max_points:
        a = a[np.random.choice(len(a), max_points, replace=False)]
    return a


def find_background_h5(path):
    """按目录约定找背景源，优先级：
    旧流程全量h5 > 本对的npy缓存 bin/backgrounds/<name>.npy > 当天的底图 <day>/background.npy

    当天底图：pcap对在 bin/2025-09-18/pretrained/ 下时，找 bin/2025-09-18/background.npy。
    同一天雷达位置不变、配准矩阵相同，一张底图可以给当天所有pcap对共用。
    """
    if not path:
        return None
    marker = os.sep + 'pretrained' + os.sep
    if marker not in path:
        return None
    base = os.path.splitext(os.path.basename(path))[0].replace('_tracks', '')

    old_flow = path.replace(marker, os.sep + 'pipeline' + os.sep)
    old_flow = os.path.join(os.path.dirname(old_flow), base + '.h5')
    if os.path.exists(old_flow):
        return old_flow

    npy_cache = os.path.join('bin/backgrounds', base + '.npy')
    if os.path.exists(npy_cache):
        return npy_cache

    day_bg = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(path))), 'background.npy')
    return day_bg if os.path.exists(day_bg) else None


def main(args):
    print(f"加载轨迹: {args.tracks_csv}")
    tracks = pd.read_csv(args.tracks_csv)
    print(f"  {len(tracks)} 条轨迹点, {tracks.track_id.nunique()} 条轨迹, "
          f"{tracks.frame_id.nunique()} 帧")

    points_by_frame = {}
    if args.input_h5 and os.path.exists(args.input_h5):
        import h5py, hdf5plugin  # noqa
        with h5py.File(args.input_h5, 'r') as hf:
            for name in [n.decode() for n in hf['frame_index/names'][:]]:
                d = hf['frames/' + name]
                points_by_frame[int(d.attrs['frame_id'])] = d[:][:, [0, 1, 9]]
        print(f"  框内点云: {len(points_by_frame)} 帧")

    background_h5 = args.background or find_background_h5(args.input_h5) or find_background_h5(args.tracks_csv)
    background = load_background(background_h5) if not args.no_background else None
    if background is not None:
        print(f"  背景底图: {background_h5} ({len(background)} 点)")
    elif not args.no_background:
        print("  背景底图: 未找到，跳过。可先跑 extract_background.py 生成当天的 "
              "background.npy（见 NEW_DAY_GUIDE.md 步骤3.1）")

    frame_ids = sorted(tracks.frame_id.unique())
    if args.max_frames:
        frame_ids = frame_ids[:args.max_frames]

    grouped = {f: g for f, g in tracks.groupby('frame_id')}
    trails = defaultdict(list)

    output = args.output or args.tracks_csv.replace('_tracks.csv', '_tracks_bev.mp4')
    writer = None

    for fid in tqdm(frame_ids, desc="渲染"):
        fig, ax = plt.subplots(figsize=(args.fig_size, args.fig_size))
        ax.set_facecolor(BG_COLOR)

        if background is not None:
            ax.scatter(background[:, 0], background[:, 1], s=args.background_point_size,
                       c=args.background_color, lw=0, alpha=0.8, zorder=1)

        pts = points_by_frame.get(fid)
        if pts is not None and len(pts):
            ax.scatter(pts[:, 0], pts[:, 1], s=1.6, c='#333333', lw=0, alpha=0.75, zorder=2)

        g = grouped[fid]
        live_ids = set(g.track_id)

        # 尾迹：只画当前still活着的轨迹，避免画面越来越乱
        for _, r in g.iterrows():
            trails[r.track_id].append((r.x, r.y))
        for tid in list(trails):
            if tid not in live_ids:
                continue
            tr = np.array(trails[tid][-args.trail_length:])
            if len(tr) > 1:
                lbl = int(g[g.track_id == tid].iloc[0].label)
                ax.plot(tr[:, 0], tr[:, 1], '-', lw=1.3,
                        color=CLASS_COLORS[lbl], alpha=0.55, zorder=3)

        for _, r in g.iterrows():
            color = CLASS_COLORS[int(r.label)]
            ax.add_patch(Polygon(box_corners(r.x, r.y, r.l, r.w, r.yaw),
                                 fill=False, ec=color, lw=1.7, zorder=4))
            txt = f"#{int(r.track_id)}"
            if r.speed >= args.speed_label_min:
                txt += f" {r.speed:.1f}m/s"
            ax.text(r.x, r.y + max(r.w, r.l) / 2 + 0.9, txt, color=color,
                    fontsize=6.5, ha='center', zorder=5)

        ax.set_xlim(args.x_min, args.x_max)
        ax.set_ylim(args.y_min, args.y_max)
        ax.set_aspect('equal')
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color('#999999')

        counts = g.label.value_counts()
        legend = "   ".join(f"{CLASS_NAMES[k]}:{v}" for k, v in sorted(counts.items()))
        ax.set_title(f"frame {fid}   tracks {len(g)}   |   {legend}",
                     color='#222222', fontsize=10, pad=10)
        fig.patch.set_facecolor(BG_COLOR)
        fig.tight_layout()

        fig.canvas.draw()
        img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        plt.close(fig)

        if writer is None:
            h, w = img.shape[:2]
            writer = cv2.VideoWriter(output, cv2.VideoWriter_fourcc(*'mp4v'),
                                     args.fps, (w, h))
        writer.write(img)

    if writer is not None:
        writer.release()
        size_mb = os.path.getsize(output) / 1e6
        print(f"\n视频已生成: {output}")
        print(f"  {len(frame_ids)} 帧 @ {args.fps}fps, {size_mb:.1f} MB")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="跟踪结果BEV视频")
    p.add_argument("--tracks_csv", required=True)
    p.add_argument("--input_h5", default=None, help="检测h5，用于叠加框内点")
    p.add_argument("--background", "--background_h5", dest="background", default=None,
                   help="背景底图：extract_background.py 生成的 .npy（推荐当天的 "
                        "bin/<day>/background.npy），或旧流程h5。不传时按目录约定自动探测")
    p.add_argument("--background_color", default='#8c8c8c', help="底图点云颜色（灰）")
    p.add_argument("--background_point_size", type=float, default=0.9)
    p.add_argument("--no_background", action='store_true', help="禁用背景底图（含自动探测）")
    p.add_argument("--output", default=None)
    p.add_argument("--max_frames", type=int, default=None)
    p.add_argument("--fps", type=int, default=10)
    p.add_argument("--fig_size", type=float, default=11)
    p.add_argument("--trail_length", type=int, default=40)
    p.add_argument("--speed_label_min", type=float, default=0.6,
                   help="速度超过该值才标注，避免静止目标满屏 0.0m/s")
    p.add_argument("--x_min", type=float, default=-55)
    p.add_argument("--x_max", type=float, default=55)
    p.add_argument("--y_min", type=float, default=-55)
    p.add_argument("--y_max", type=float, default=55)
    main(p.parse_args())
