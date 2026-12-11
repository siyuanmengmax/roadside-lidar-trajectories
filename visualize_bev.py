"""
BEV（鸟瞰图）可视化脚本：从pipeline生成的h5和csv文件创建可视化视频

功能：
1. 读取h5文件中的点云数据和聚类结果
2. 读取csv文件中的bbox信息
3. 生成BEV视角的可视化视频
4. 不同聚类簇用不同颜色；白色背景，底图点云灰色
5. 显示bbox和类别标签
"""

import os
import argparse
import h5py
import hdf5plugin  # 需要导入以支持blosc压缩
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import hsv_to_rgb
from tqdm import tqdm
import cv2


# 类别名称和颜色
CLASS_NAMES = ['person', 'bicycle', 'small vehicle', 'large vehicle', 'other']
# 白底上要够深才看得清
CLASS_COLORS = {
    0: '#d62728',   # person - 红色
    1: '#ff7f0e',   # bicycle - 橙色
    2: '#2ca02c',   # small vehicle - 绿色
    3: '#1f77b4',   # large vehicle - 蓝色
    4: '#9467bd',   # other - 紫色
}
BG_COLOR = "white"
TEXT_COLOR = "#222222"


def load_background(path, max_points=150000):
    """加载BEV背景底图，支持两种来源（按 find_background 的回退顺序二选一）：

    - .h5：旧流程（背景建模）留下的同名文件，取一帧、按 dynamic_mask==0 只留静态点
    - .npy：extract_background.py 从原始pcap抽的单帧全量点云（无背景建模，
      动态目标也会混进去，但胜在任何pair都能生成，不需要旧流程）

    pipeline_pretrained.py 的输出只存框内点（省磁盘），所以本脚本单独画的
    'cluster_id == -1' 背景点在预训练流程的h5里永远是空的，画面除了框内目标
    什么都没有，缺少道路/路口的空间参照，因此需要借用别处的全量点云。
    """
    if not path or not os.path.exists(path):
        return None

    if path.endswith('.npy'):
        a = np.load(path)
    else:
        with h5py.File(path, 'r') as hf:
            name = hf['frame_index/names'][0]
            name = name.decode() if isinstance(name, bytes) else name
            a = hf['frames/' + name][:]
        a = a[a[:, 3] > 0.5]  # range，过滤近距离噪点
        if a.shape[1] > 6:
            a = a[a[:, 6] == 0]  # dynamic_mask==0，只留静态点，动态目标由检测框负责显示
        a = a[:, :2]

    if len(a) > max_points:
        a = a[np.random.choice(len(a), max_points, replace=False)]
    return a


def find_background_h5(h5_path):
    """按目录约定找背景源，优先级：
    旧流程全量h5 > 本对的npy缓存 bin/backgrounds/<name>.npy > 当天的底图 <day>/background.npy
    （bin/2025-09-18/pretrained/xxx.h5 -> bin/2025-09-18/background.npy，当天所有pcap对共用一张）
    """
    marker = os.sep + 'pretrained' + os.sep
    if marker not in h5_path:
        return None

    old_flow = h5_path.replace(marker, os.sep + 'pipeline' + os.sep)
    if os.path.exists(old_flow):
        return old_flow

    npy_cache = os.path.join('bin/backgrounds', os.path.basename(h5_path).replace('.h5', '.npy'))
    if os.path.exists(npy_cache):
        return npy_cache

    day_bg = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(h5_path))), 'background.npy')
    return day_bg if os.path.exists(day_bg) else None


def generate_cluster_colors(num_clusters):
    """为聚类簇生成不同的颜色"""
    colors = {}
    for i in range(num_clusters):
        hue = (i * 0.618033988749895) % 1.0  # 黄金比例分布
        saturation = 0.7 + 0.3 * ((i % 3) / 2)
        value = 0.8 + 0.2 * ((i % 5) / 4)
        rgb = hsv_to_rgb([hue, saturation, value])
        colors[i] = rgb
    return colors


def create_rotated_bbox(x, y, w, l, yaw):
    """创建旋转的bbox的四个角点"""
    cos_yaw = np.cos(yaw)
    sin_yaw = np.sin(yaw)

    # bbox的四个角点（相对于中心）
    corners = np.array([
        [-l/2, -w/2],
        [l/2, -w/2],
        [l/2, w/2],
        [-l/2, w/2],
    ])

    # 旋转矩阵
    rotation_matrix = np.array([
        [cos_yaw, -sin_yaw],
        [sin_yaw, cos_yaw]
    ])

    # 旋转并平移
    rotated_corners = corners @ rotation_matrix.T + np.array([x, y])
    return rotated_corners


def render_frame_bev(pcd_array, bboxes_df, frame_id, columns, args, background=None):
    """渲染单帧BEV图像"""
    fig, ax = plt.subplots(1, 1, figsize=(args.fig_width, args.fig_height), dpi=args.dpi)

    # 设置坐标范围
    ax.set_xlim(args.x_min, args.x_max)
    ax.set_ylim(args.y_min, args.y_max)
    ax.set_aspect('equal')
    ax.set_facecolor(BG_COLOR)
    fig.patch.set_facecolor(BG_COLOR)

    # 背景底图（旧流程的静态点云），画在最底层
    if background is not None and len(background):
        ax.scatter(background[:, 0], background[:, 1], c=args.background_color,
                   s=args.background_point_size, alpha=args.background_alpha,
                   marker='.', linewidths=0, zorder=0)

    # 获取列索引
    x_idx = columns.index('x')
    y_idx = columns.index('y')
    cluster_idx = columns.index('cluster_id')

    # 提取坐标和聚类ID
    x = pcd_array[:, x_idx]
    y = pcd_array[:, y_idx]
    cluster_ids = pcd_array[:, cluster_idx].astype(int)

    # 过滤在显示范围内的点
    mask = (x >= args.x_min) & (x <= args.x_max) & (y >= args.y_min) & (y <= args.y_max)
    x = x[mask]
    y = y[mask]
    cluster_ids = cluster_ids[mask]

    # 分离背景点和聚类点
    bg_mask = cluster_ids == -1
    fg_mask = ~bg_mask

    # 绘制背景点（灰色，小点）
    if np.sum(bg_mask) > 0:
        ax.scatter(x[bg_mask], y[bg_mask], c=args.background_color, s=args.bg_point_size,
                   alpha=0.3, marker='.', linewidths=0)

    # 获取当前帧的聚类数量
    unique_clusters = np.unique(cluster_ids[fg_mask])
    unique_clusters = unique_clusters[unique_clusters >= 0]
    cluster_colors = generate_cluster_colors(len(unique_clusters) + 10)

    # 绘制聚类点
    for cluster_id in unique_clusters:
        cluster_mask = cluster_ids == cluster_id
        if np.sum(cluster_mask) > 0:
            color = cluster_colors.get(cluster_id, (0.8, 0.8, 0.8))
            ax.scatter(x[cluster_mask], y[cluster_mask], c=[color], s=args.fg_point_size,
                       alpha=0.8, marker='.', linewidths=0)

    # 获取当前帧的bbox
    frame_bboxes = bboxes_df[bboxes_df['frame_id'] == frame_id]

    # 绘制bbox
    for _, bbox in frame_bboxes.iterrows():
        # 获取bbox参数
        bx, by = bbox['x'], bbox['y']
        bw, bl = bbox['w'], bbox['l']
        yaw = bbox['yaw']
        label = int(bbox['label'])
        cluster_id = int(bbox['cluster_id'])

        # 获取颜色
        if args.color_by_class:
            color = CLASS_COLORS.get(label, '#555555')
        else:
            color = cluster_colors.get(cluster_id, '#555555')

        # 创建旋转的bbox
        corners = create_rotated_bbox(bx, by, bw, bl, yaw)
        polygon = plt.Polygon(corners, fill=False, edgecolor=color,
                              linewidth=args.bbox_linewidth, alpha=0.9)
        ax.add_patch(polygon)

        # 添加类别标签
        if args.show_labels:
            label_text = CLASS_NAMES[label] if label < len(CLASS_NAMES) else 'unknown'
            ax.text(bx, by + bl/2 + 0.5, label_text, fontsize=args.label_fontsize,
                    color=color, ha='center', va='bottom', weight='bold')

    # 添加标题和信息
    ax.set_title(f'Frame {frame_id} | Clusters: {len(frame_bboxes)}',
                 color=TEXT_COLOR, fontsize=12, pad=10)

    # 添加坐标轴标签
    ax.set_xlabel('X (m)', color=TEXT_COLOR, fontsize=10)
    ax.set_ylabel('Y (m)', color=TEXT_COLOR, fontsize=10)
    ax.tick_params(colors=TEXT_COLOR, labelsize=8)

    # 添加网格
    if args.show_grid:
        ax.grid(True, linestyle='--', alpha=0.4, color='#cccccc')

    # 添加图例
    if args.show_legend:
        legend_elements = [plt.Line2D([0], [0], marker='o', color=BG_COLOR,
                                       markerfacecolor=CLASS_COLORS[i], markersize=8,
                                       label=CLASS_NAMES[i], linestyle='None')
                          for i in range(len(CLASS_NAMES))]
        ax.legend(handles=legend_elements, loc='upper right', fontsize=8,
                  facecolor=BG_COLOR, edgecolor='#999999', labelcolor=TEXT_COLOR)

    plt.tight_layout()

    # 转换为numpy数组
    fig.canvas.draw()
    buf = fig.canvas.buffer_rgba()
    img = np.asarray(buf)[:, :, :3]  # 去掉alpha通道，只保留RGB

    plt.close(fig)

    return img


def create_video(h5_path, csv_path, output_path, args):
    """创建BEV可视化视频"""
    print(f"\n{'='*70}")
    print("BEV可视化视频生成")
    print(f"{'='*70}")
    print(f"输入H5: {h5_path}")
    print(f"输入CSV: {csv_path}")
    print(f"输出视频: {output_path}")

    # 读取CSV
    bboxes_df = pd.read_csv(csv_path)
    print(f"读取 {len(bboxes_df)} 个bbox")

    # 背景底图：显式指定优先，否则按目录约定自动探测旧流程的同名h5
    background_h5 = args.background or find_background_h5(h5_path)
    background = load_background(background_h5, max_points=args.background_max_points) \
        if not args.no_background else None
    if background is not None:
        print(f"背景底图: {background_h5} ({len(background)} 点)")
    elif not args.no_background:
        print("背景底图: 未找到，跳过（画面只有框内点）。可先跑 extract_background.py "
              "生成当天的 background.npy（见 NEW_DAY_GUIDE.md 步骤3.1）")

    # 打开H5文件
    with h5py.File(h5_path, 'r') as hf:
        columns = list(hf.attrs['columns'])
        num_frames = hf.attrs['num_frames']
        frame_names = [name.decode('utf-8') if isinstance(name, bytes) else name
                       for name in hf['frame_index/names'][:]]

        print(f"总帧数: {num_frames}")
        print(f"列名: {columns}")

        # 获取第一帧来确定视频尺寸
        first_frame = hf['frames'][frame_names[0]][:]
        test_img = render_frame_bev(first_frame, bboxes_df, 0, columns, args, background)
        height, width = test_img.shape[:2]

        # 初始化视频写入器
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(output_path, fourcc, args.fps, (width, height))

        # 处理每一帧
        for i, frame_name in enumerate(tqdm(frame_names, desc="渲染帧")):
            if args.max_frames and i >= args.max_frames:
                break

            pcd_array = hf['frames'][frame_name][:]
            frame_id = i

            # 渲染帧
            img = render_frame_bev(pcd_array, bboxes_df, frame_id, columns, args, background)

            # BGR转换（OpenCV需要）
            img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            video_writer.write(img_bgr)

        video_writer.release()

    # 检查输出文件
    if os.path.exists(output_path):
        size_mb = os.path.getsize(output_path) / (1024**2)
        print(f"\n{'='*70}")
        print(f"视频生成完成!")
        print(f"{'='*70}")
        print(f"输出文件: {output_path}")
        print(f"文件大小: {size_mb:.1f} MB")
        print(f"帧数: {min(num_frames, args.max_frames) if args.max_frames else num_frames}")
        print(f"帧率: {args.fps} fps")
        print(f"{'='*70}\n")


def main(args):
    # 确定输入文件路径
    if args.input_h5:
        h5_path = args.input_h5
        # 自动推断csv路径
        csv_path = args.input_csv if args.input_csv else h5_path.replace('.h5', '.csv')
    else:
        print("错误: 请指定输入H5文件路径 (--input_h5)")
        return

    if not os.path.exists(h5_path):
        print(f"错误: H5文件不存在: {h5_path}")
        return

    if not os.path.exists(csv_path):
        print(f"错误: CSV文件不存在: {csv_path}")
        return

    # 确定输出路径
    if args.output:
        output_path = args.output
    else:
        basename = os.path.splitext(os.path.basename(h5_path))[0]
        output_path = os.path.join(os.path.dirname(h5_path), f"{basename}_bev.mp4")

    create_video(h5_path, csv_path, output_path, args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BEV可视化视频生成")

    # 输入输出
    parser.add_argument("--input_h5", default="bin/pipeline/OS-1-128_122211001621_1024x20_20250918_080147893076.h5", help="输入H5文件路径")
    parser.add_argument("--input_csv", default=None, help="输入CSV文件路径（默认与H5同名，仅目录/扩展名不同时才需要显式指定）")
    parser.add_argument("--output", help="输出视频路径（默认与H5同名_bev.mp4）")

    # 显示范围
    parser.add_argument("--x_min", type=float, default=-50, help="X轴最小值")
    parser.add_argument("--x_max", type=float, default=50, help="X轴最大值")
    parser.add_argument("--y_min", type=float, default=-50, help="Y轴最小值")
    parser.add_argument("--y_max", type=float, default=50, help="Y轴最大值")

    # 图像设置
    parser.add_argument("--fig_width", type=float, default=12, help="图像宽度（英寸）")
    parser.add_argument("--fig_height", type=float, default=12, help="图像高度（英寸）")
    parser.add_argument("--dpi", type=int, default=100, help="DPI")

    # 背景底图（旧流程的静态点云，让画面有道路/路口参照）
    parser.add_argument("--background", "--background_h5", dest="background", default=None,
                        help="背景底图：extract_background.py 生成的 .npy（推荐当天的 "
                             "bin/<day>/background.npy），或旧流程h5。不传时按目录约定自动探测")
    parser.add_argument("--no_background", action='store_true',
                        help="禁用背景底图（含自动探测）")
    parser.add_argument("--background_max_points", type=int, default=150000)
    parser.add_argument("--background_point_size", type=float, default=0.9)
    parser.add_argument("--background_alpha", type=float, default=0.8)
    parser.add_argument("--background_color", default='#8c8c8c', help="底图点云颜色（灰）")

    # 点和bbox设置
    parser.add_argument("--bg_point_size", type=float, default=0.5, help="背景点大小")
    parser.add_argument("--fg_point_size", type=float, default=2, help="前景点大小")
    parser.add_argument("--bbox_linewidth", type=float, default=2, help="bbox线宽")

    # 标签和颜色
    parser.add_argument("--show_labels", action='store_true', default=True, help="显示类别标签")
    parser.add_argument("--no_labels", dest='show_labels', action='store_false', help="不显示类别标签")
    parser.add_argument("--color_by_class", action='store_true', default=True, help="按类别着色bbox")
    parser.add_argument("--color_by_cluster", dest='color_by_class', action='store_false', help="按聚类着色bbox")
    parser.add_argument("--label_fontsize", type=int, default=8, help="标签字体大小")

    # 其他显示选项
    parser.add_argument("--show_grid", action='store_true', default=True, help="显示网格")
    parser.add_argument("--no_grid", dest='show_grid', action='store_false', help="不显示网格")
    parser.add_argument("--show_legend", action='store_true', default=True, help="显示图例")
    parser.add_argument("--no_legend", dest='show_legend', action='store_false', help="不显示图例")

    # 视频设置
    parser.add_argument("--fps", type=int, default=10, help="视频帧率")
    parser.add_argument("--max_frames", type=int, help="最大处理帧数（用于测试）")

    args = parser.parse_args()

    main(args)
