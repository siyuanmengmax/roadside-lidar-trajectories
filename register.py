import os
import numpy as np
import argparse

from src.utils.io import transform_pcd
from src.utils.visualization import fuse_visualize
from src.preprocessing import find_register_matrix, find_ground_matrix
from src.utils.layout import fill_paths

def load_frame_from_pcap(args):
    """直接从pcap文件夹里自动挑一对有时间重叠的pcap，解码其中一帧。

    配准只需要一帧，不用再把pcap转成成千上万个.bin。解码用的是检测流程
    (src/detection/pair_pipeline.py) 同一个读取器，配准看到的点云跟检测时完全一致。
    这里不加时间偏移：配准靠的是建筑/地面等静态结构，两台雷达差零点几秒没有影响。
    """
    from src.utils.pcap_pairs import scan_pcap_folder, find_overlapping_pairs
    from src.utils.pcap_reader import CachedDualLidarPcapReader
    from src.detection.pair_pipeline import INPUT_COLUMNS

    pairs = find_overlapping_pairs(scan_pcap_folder(args.source_folder),
                                   scan_pcap_folder(args.target_folder))
    if not pairs:
        raise RuntimeError(f"{args.source_folder} 和 {args.target_folder} 里找不到时间上有重叠的pcap对")
    if args.pair_index >= len(pairs):
        raise ValueError(f"--pair_index {args.pair_index} 超出范围（共 {len(pairs)} 对）")

    one_file, two_file, start, end = pairs[args.pair_index]
    print(f"共 {len(pairs)} 对有重叠的pcap，使用第 {args.pair_index} 对（重叠 {(end - start).total_seconds():.0f} 秒）:")
    print(f"  Source: {one_file['filename']}")
    print(f"  Target: {two_file['filename']}")

    # 目标帧之前的帧不做XYZLut投影，跳过很快
    want = args.frame_index
    reader = CachedDualLidarPcapReader(
        one_file['pcap_path'], one_file['json_path'], two_file['pcap_path'], two_file['json_path'],
        cache_dir=args.cache_dir, keep_pair=lambda i: i == want,
    )
    frame = None
    for source_pcd, target_pcd, aligned_time, _, _ in reader.get_aligned_scan_pairs(INPUT_COLUMNS):
        if source_pcd is not None and target_pcd is not None:
            frame = (source_pcd, target_pcd, aligned_time)
            break
    if frame is None:
        raise RuntimeError(f"这一对的重叠部分不到 {want} 帧，把 --frame_index 调小，"
                           f"或用 --pair_index 换一对")
    print(f"  取第 {want} 帧（{frame[2]}）")
    return frame[0], frame[1]


def save_params(args, path):
    """记下这次配准用的初始值，下次（或下一天）可以从这里抄"""
    import json
    with open(path, 'w') as f:
        json.dump({'angle': args.angle, 'x_offset': args.x_offset, 'y_offset': args.y_offset,
                   'pair_index': args.pair_index, 'frame_index': args.frame_index,
                   'source_folder': args.source_folder, 'target_folder': args.target_folder},
                  f, indent=2, ensure_ascii=False)
    print(f"初始参数已记录到 {path}")


def main(args):
    os.makedirs(args.output_folder_path, exist_ok=True)
    source_arrays, target_arrays = load_frame_from_pcap(args)

    range_idx = args.columns.index('range')
    print(f'Source shape: {source_arrays.shape} before filtering')
    print(f'Target shape: {target_arrays.shape} before filtering')
    source_arrays = source_arrays[source_arrays[:, range_idx] > 0]
    target_arrays = target_arrays[target_arrays[:, range_idx] > 0]
    print(f'Source shape: {source_arrays.shape} after filtering')
    print(f'Target shape: {target_arrays.shape} after filtering')

    source_ground_matrix_path = os.path.join(args.output_folder_path, f'source_ground_matrix.npy')
    target_ground_matrix_path = os.path.join(args.output_folder_path, f'target_ground_matrix.npy')
    # merge_ground_matrix_path = os.path.join(args.output_folder_path, f'merge_ground_matrix.npy')
    merge_matrix_path = os.path.join(args.output_folder_path, f'merge_matrix.npy')
    if args.redo_ground:
        args.redo = True
        for p in (source_ground_matrix_path, target_ground_matrix_path):
            if os.path.exists(p):
                os.remove(p)
    if args.redo and os.path.exists(merge_matrix_path):
        os.remove(merge_matrix_path)

    if os.path.exists(source_ground_matrix_path):
        source_ground_matrix = np.load(source_ground_matrix_path)
    else:
        source_ground_matrix = find_ground_matrix.main(source_arrays)
        np.save(source_ground_matrix_path, source_ground_matrix)
    if os.path.exists(target_ground_matrix_path):
        target_ground_matrix = np.load(target_ground_matrix_path)
    else:
        target_ground_matrix = find_ground_matrix.main(target_arrays)
        np.save(target_ground_matrix_path, target_ground_matrix)
    source_array = transform_pcd(source_arrays, source_ground_matrix)
    target_array = transform_pcd(target_arrays, target_ground_matrix)
    if os.path.exists(merge_matrix_path):
        print(f"{merge_matrix_path} 已存在，只显示红蓝叠加图复核。要用新的初始值重新配准，加 --redo")
        merge_matrix = np.load(merge_matrix_path)
        source_array = transform_pcd(source_array, merge_matrix)
        fuse_visualize(source_array, target_array)
    else:
        initial_params = {"angle": args.angle, "x_offset": args.x_offset, "y_offset": args.y_offset}
        print(f"初始值: angle={args.angle}°（逆时针为正） x_offset={args.x_offset} m  y_offset={args.y_offset} m")
        merge_matrix = find_register_matrix.manual_registration(source_array, target_array, initial_params)
        if args.refine:
            merge_matrix = find_register_matrix.gicp_registration(source_array, target_array, merge_matrix)
            np.save(merge_matrix_path, merge_matrix)
            save_params(args, os.path.join(args.output_folder_path, 'registration_params.json'))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Register source point cloud to target point cloud."
    )
    parser.add_argument("--day", default=None,
                        help="录制日期，如 2025-09-18。自动用 raw/<日期>/source、raw/<日期>/target，"
                             "输出到 output/<日期>/registration/；单独给的路径参数优先")
    parser.add_argument("--output_folder_path", default=None, help="配准矩阵的输出目录")
    # 直接给两个pcap文件夹，自动挑一对、取一帧
    parser.add_argument("--source_folder", default=None, help="source雷达的pcap文件夹，如 raw/2025-09-18/source")
    parser.add_argument("--target_folder", default=None, help="target雷达的pcap文件夹，如 raw/2025-09-18/target")
    parser.add_argument("--pair_index", type=int, default=0,
                        help="用第几对有重叠的pcap（按时间排序，0=最早的一对）")
    parser.add_argument("--cache_dir", default=None,
                        help="时间戳索引缓存目录，建议跟批量检测的 --cache_dir 一致（复用缓存）")
    columns = ['x', 'y', 'z', 'range', 'reflectivity', 'near_ir']
    parser.add_argument("--columns", default=columns, help="Columns to read from PCD files")
    # 配准初始值：只需大致对上，剩下交给GICP精修。每天在命令行里给，不用改代码
    parser.add_argument("--angle", type=float, default=0.0,
                        help="source绕z轴旋转的角度（度），逆时针为正")
    parser.add_argument("--x_offset", type=float, default=0.0, help="旋转后沿x方向平移（米）")
    parser.add_argument("--y_offset", type=float, default=0.0, help="旋转后沿y方向平移（米）")
    parser.add_argument("--redo", action="store_true",
                        help="忽略已有的 merge_matrix.npy，用当前初始值重新配准（地面矩阵沿用）")
    parser.add_argument("--redo_ground", action="store_true",
                        help="连地面拟合也重做（包含 --redo）")
    parser.add_argument("--refine", type=bool, default=True, help= "refine the registration")
    parser.add_argument("--frame_index", type=int, default=100,
                        help="取对齐后的第几帧来配准（20Hz，100≈第5秒）")
    args = parser.parse_args()
    fill_paths(args, {'source_folder': 'source_folder', 'target_folder': 'target_folder',
                      'output_folder_path': 'registration_dir', 'cache_dir': 'cache_dir'})
    if not (args.source_folder and args.target_folder and args.output_folder_path):
        parser.error("请给 --day，或者同时给 --source_folder、--target_folder、--output_folder_path")
    main(args)