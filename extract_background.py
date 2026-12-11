"""从原始pcap抽一帧完整点云，当BEV可视化的背景底图。

背景来源本来靠"借用"旧背景建模流程留下的 bin/pipeline/<name>.h5（同一对pcap的
全量点云）。但项目已经转向预训练检测，不再跑旧流程，新处理的每一对都没有这个
可借用的文件（见 render_detections_video.py / render_tracks_video.py 的 find_background_h5）。

这个脚本不跑检测、不跑背景建模，只解码一帧原始点云、做和 src/detection/pair_pipeline.py
完全一样的坐标变换（source_ground -> merge_matrix -> 世界系；target_ground 本身
就是世界系），拼成一份 (N,2) 的 xy 点，缓存成 .npy。跟旧流程背景的区别是：这一帧
里恰好在动的目标（车/人）也会被当成静态点画出来，不如旧流程干净，但足够看出路面/
建筑轮廓，且几秒钟就能生成，不需要重跑整条重流程。

用法：
    # 从已有的检测h5读source/target pcap文件名，自动去 raw/source、raw/target 里找
    python extract_background.py --day 2025-09-18            # 自动挑一对
    python extract_background.py --h5 output/<日期>/detections/<name>.h5

    # 或显式指定
    python extract_background.py --source_pcap raw/source/xxx.pcap --source_json raw/source/xxx.json \\
                                 --target_pcap raw/target/yyy.pcap --target_json raw/target/yyy.json
"""

import os
import glob
import argparse

import h5py
import numpy as np

from src.utils.io import ensure_directory
from src.utils.layout import fill_paths, day_paths
from src.utils.pcap_pairs import scan_pcap_folder


def find_pcap_json(basename, search_dirs):
    """按文件名在给定目录里找 pcap 及其配对的 json。

    json 的时间戳后缀跟 pcap 不是同一个（json 是采集开始前的metadata dump，
    差几百毫秒），不能简单 .replace('.pcap','.json')。复用 src/utils/pcap_pairs.py
    里 scan_pcap_folder 已经写好的"前缀匹配+找时间戳最近的json"逻辑，跟批处理
    脚本配对pcap用的是同一套规则。
    """
    for d in search_dirs:
        for info in scan_pcap_folder(d):
            if info['filename'] == basename:
                return info['pcap_path'], info['json_path']
    return None, None


def resolve_paths_from_h5(h5_path, search_dirs):
    with h5py.File(h5_path, 'r') as hf:
        source_pcap = hf.attrs.get('source_pcap')
        target_pcap = hf.attrs.get('target_pcap')
    if not source_pcap or not target_pcap:
        raise ValueError(f"{h5_path} 的 attrs 里没有 source_pcap/target_pcap，"
                         "可能不是 src/detection/pair_pipeline.py 的输出，改用显式参数指定路径")

    source_pcap_path, source_json_path = find_pcap_json(source_pcap, search_dirs)
    target_pcap_path, target_json_path = find_pcap_json(target_pcap, search_dirs)
    if not source_pcap_path or not target_pcap_path:
        missing = source_pcap if not source_pcap_path else target_pcap
        raise FileNotFoundError(f"在 {search_dirs} 里找不到 {missing}（含同名.json）")
    return source_pcap_path, source_json_path, target_pcap_path, target_json_path


def accumulate_static_xy(frames_xy, voxel_size, static_ratio):
    """多帧累积 + 占据频率过滤，得到一台雷达的静态底图。

    把每帧的 xy 落到 voxel_size 的BEV网格里，统计每个格子在多少帧里被占据。
    建筑、路缘、路面这类静态结构几乎每帧都在；经过的车/人只在少数几帧里占据
    同一个格子，比例达不到 static_ratio 就被滤掉。比单帧底图干净（单帧会把那一
    瞬间路上的车也画成背景），也比单帧更密（不同帧的扫描线落点不完全重合）。

    :return: (M, 2) float32，每个静态格子取格子中心一个点
    """
    counts = {}
    for xy in frames_xy:
        cells = np.unique(np.floor(xy / voxel_size).astype(np.int64), axis=0)
        for key in map(tuple, cells):
            counts[key] = counts.get(key, 0) + 1

    need = max(1, int(np.ceil(static_ratio * len(frames_xy))))
    keep = np.array([k for k, c in counts.items() if c >= need], dtype=np.int64).reshape(-1, 2)
    return ((keep + 0.5) * voxel_size).astype(np.float32)


def merge_backgrounds(maps, voxel_size):
    """把两台雷达各自的底图拼接成一张：拼接后按同一网格去重，重叠区不会重复加密"""
    merged = np.row_stack([m for m in maps if len(m)])
    cells = np.unique(np.floor(merged / voxel_size).astype(np.int64), axis=0)
    return ((cells + 0.5) * voxel_size).astype(np.float32)


def extract_background_maps(source_pcap_path, source_json_path, target_pcap_path, target_json_path,
                            matrices, cache_dir, num_frames, frame_stride,
                            voxel_size, static_ratio, min_range):
    """抽 num_frames 帧（每隔 frame_stride 帧取一帧），分别生成source/target两台雷达的
    静态底图（都已变换到世界坐标系），再拼接成一张。

    :return: dict(source=(N,2), target=(M,2), merged=(K,2))
    """
    # 延迟导入：pair_pipeline 会连带导入 PretrainedDetector（torch/OpenPCDet），
    # 只有真正要抽帧时才付这个加载成本（只做CPU解码+坐标变换，不占GPU）
    from src.detection.pair_pipeline import CachedDualLidarPcapReader, build_frame_points, INPUT_COLUMNS

    # keep_pair：被跳过的帧不做XYZLut投影，跳帧几乎不花时间
    reader = CachedDualLidarPcapReader(
        source_pcap_path, source_json_path, target_pcap_path, target_json_path,
        cache_dir=cache_dir, keep_pair=lambda i: i % frame_stride == 0,
    )

    r_idx = INPUT_COLUMNS.index('range')
    per_lidar = {0: [], 1: []}          # 0=source 1=target，与 build_frame_points 的 lidar_id 一致
    first_time = last_time = None
    for source_pcd, target_pcd, aligned_time, _, _ in reader.get_aligned_scan_pairs(INPUT_COLUMNS):
        if source_pcd is None or target_pcd is None:
            continue
        _, _, world = build_frame_points(
            source_pcd, target_pcd,
            matrices['source_ground'], matrices['target_ground'], matrices['merge'],
            source_lidar_id=0, target_lidar_id=1,
        )
        # range 过近的是无回波/近场噪点（无回波点会全部堆在雷达自身位置上）
        world = world[world[:, r_idx] > min_range]
        for lid in per_lidar:
            per_lidar[lid].append(world[world[:, -1] == lid][:, :2])

        first_time = first_time or aligned_time
        last_time = aligned_time
        n = len(per_lidar[0])
        print(f"\r  已取 {n}/{num_frames} 帧 ({aligned_time})", end='', flush=True)
        if n >= num_frames:
            break
    print()

    if not per_lidar[0]:
        raise RuntimeError("没能读到任何对齐帧，检查pcap是否有重叠、matrices是否匹配")
    if len(per_lidar[0]) < num_frames:
        print(f"  [提示] pcap重叠部分只够取 {len(per_lidar[0])} 帧（要求 {num_frames}）")
    print(f"  时间跨度: {first_time} ~ {last_time}")

    source_map = accumulate_static_xy(per_lidar[0], voxel_size, static_ratio)
    target_map = accumulate_static_xy(per_lidar[1], voxel_size, static_ratio)
    merged = merge_backgrounds([source_map, target_map], voxel_size)
    return {'source': source_map, 'target': target_map, 'merged': merged}


def pick_longest_h5(detections_dir):
    """没指定 --h5 时，取检测目录里最大的 h5（通常就是重叠最长的那对，够取30秒）"""
    import glob
    h5s = glob.glob(os.path.join(detections_dir, '*.h5'))
    if not h5s:
        raise FileNotFoundError(f"{detections_dir} 里没有检测结果 h5，先跑批量检测，或用 --h5 指定")
    best = max(h5s, key=os.path.getsize)
    print(f"未指定 --h5，自动选用最大的一对: {os.path.basename(best)}")
    return best


def main(args):
    fill_paths(args, {'source_folder': 'source_folder', 'target_folder': 'target_folder',
                      'merge_matrix_path': 'merge_matrix_path',
                      'source_ground_matrix_path': 'source_ground_matrix_path',
                      'target_ground_matrix_path': 'target_ground_matrix_path',
                      'cache_dir': 'cache_dir', 'output': 'background_path'},
               {'source_folder': 'raw/source', 'target_folder': 'raw/target',
                'merge_matrix_path': 'output/merge_matrix.npy',
                'source_ground_matrix_path': 'output/source_ground_matrix.npy',
                'target_ground_matrix_path': 'output/target_ground_matrix.npy',
                'cache_dir': 'output/ts_cache'})
    if args.day and not args.h5 and not args.source_pcap:
        args.h5 = pick_longest_h5(day_paths(args.day)['detections_dir'])
    search_dirs = [args.source_folder, args.target_folder]

    if args.h5:
        source_pcap_path, source_json_path, target_pcap_path, target_json_path = \
            resolve_paths_from_h5(args.h5, search_dirs)
        output = args.output or os.path.join(
            'output/backgrounds', os.path.basename(args.h5).replace('.h5', '.npy'))
    else:
        required = [args.source_pcap, args.source_json, args.target_pcap, args.target_json]
        if not all(required):
            raise ValueError("要么传 --h5，要么把 --source_pcap/--source_json/"
                             "--target_pcap/--target_json 都传全")
        source_pcap_path, source_json_path = args.source_pcap, args.source_json
        target_pcap_path, target_json_path = args.target_pcap, args.target_json
        if not args.output:
            raise ValueError("显式指定pcap路径时必须同时给 --output")
        output = args.output

    print(f"Source: {source_pcap_path}")
    print(f"Target: {target_pcap_path}")

    matrices = {
        'source_ground': np.load(args.source_ground_matrix_path),
        'target_ground': np.load(args.target_ground_matrix_path),
        'merge': np.load(args.merge_matrix_path),
    }

    maps = extract_background_maps(source_pcap_path, source_json_path,
                                   target_pcap_path, target_json_path,
                                   matrices, args.cache_dir, args.num_frames, args.frame_stride,
                                   args.voxel_size, args.static_ratio, args.min_range)

    ensure_directory(os.path.dirname(output) or '.')
    stem = output[:-4] if output.endswith('.npy') else output
    np.save(stem + '_source.npy', maps['source'])
    np.save(stem + '_target.npy', maps['target'])
    np.save(stem + '.npy', maps['merged'])
    print(f"source雷达底图: {stem}_source.npy ({len(maps['source'])} 点)")
    print(f"target雷达底图: {stem}_target.npy ({len(maps['target'])} 点)")
    print(f"拼接后底图:     {stem}.npy ({len(maps['merged'])} 点)  <- 可视化脚本用这个")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="从原始pcap抽一帧点云做BEV背景底图")
    parser.add_argument("--day", default=None,
                        help="录制日期，如 2025-09-18：路径都按目录约定推出，底图写到 "
                             "output/<日期>/background/background.npy；不给 --h5 时自动挑最大的一对")
    parser.add_argument("--h5", default=None,
                        help="已有的检测h5，自动从attrs读source/target pcap文件名去raw/source、"
                             "raw/target里找。与下面四个显式参数二选一")
    parser.add_argument("--source_pcap", default=None)
    parser.add_argument("--source_json", default=None)
    parser.add_argument("--target_pcap", default=None)
    parser.add_argument("--target_json", default=None)

    parser.add_argument("--source_folder", default=None)
    parser.add_argument("--target_folder", default=None)

    parser.add_argument("--merge_matrix_path", default=None)
    parser.add_argument("--source_ground_matrix_path", default=None)
    parser.add_argument("--target_ground_matrix_path", default=None)
    parser.add_argument("--cache_dir", default=None,
                        help="时间戳索引缓存目录，跟pipeline_pretrained.py共用同一份缓存")

    parser.add_argument("--output", default=None,
                        help="输出.npy路径，--h5模式下默认 output/backgrounds/<name>.npy")
    parser.add_argument("--num_frames", type=int, default=30,
                        help="累积多少帧来生成底图")
    parser.add_argument("--frame_stride", type=int, default=20,
                        help="每隔多少帧取一帧（原始雷达是20Hz）。默认30帧x20=覆盖约30秒，跨度越长，"
                             "等红灯这类短暂停留的车越不容易被当成背景")
    parser.add_argument("--voxel_size", type=float, default=0.15,
                        help="BEV网格边长（米），也决定底图的点密度")
    parser.add_argument("--static_ratio", type=float, default=0.3,
                        help="格子在至少这个比例的帧里被占据才算静态背景。调高=更干净但"
                             "远处稀疏区域会丢点；调低=更完整但可能残留移动目标")
    parser.add_argument("--min_range", type=float, default=0.5,
                        help="过滤距离雷达过近的点（米），去掉无回波点和近场噪点")

    main(parser.parse_args())
