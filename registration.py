import os
import numpy as np
import argparse

from src.utils.io import transform_pcd
from src.utils.visualization import fuse_visualize
from src.preprocessing import find_register_matrix, find_ground_matrix

def load_frame_from_pcap(args):
    """直接从pcap文件夹里自动挑一对有时间重叠的pcap，解码其中一帧。

    配准只需要一帧，不用再把pcap转成成千上万个.bin。解码用的是检测流程
    (pipeline_pretrained.py) 同一个读取器，配准看到的点云跟检测时完全一致。
    这里不加时间偏移：配准靠的是建筑/地面等静态结构，两台雷达差零点几秒没有影响。
    """
    from src.utils.pcap_pairs import scan_pcap_folder, find_overlapping_pairs
    from src.utils.pcap_reader import CachedDualLidarPcapReader
    from pipeline_pretrained import INPUT_COLUMNS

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
    merge_matrix_path = os.path.join(args.output_folder_path, f'merge_matrix.npy')
    if os.path.exists(merge_matrix_path):
        merge_matrix = np.load(merge_matrix_path)
        source_array = transform_pcd(source_array, merge_matrix)
        fuse_visualize(source_array, target_array)
    else:
        merge_matrix = find_register_matrix.manual_registration(source_array, target_array, args.initial_params)
        if args.refine:
            merge_matrix = find_register_matrix.gicp_registration(source_array, target_array, merge_matrix)
            np.save(merge_matrix_path, merge_matrix)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Register source point cloud to target point cloud."
    )
    parser.add_argument("--output_folder_path", default=f"bin", help="Folder to save output files")
    # 直接给两个pcap文件夹，自动挑一对、取一帧
    parser.add_argument("--source_folder", required=True, help="source雷达的pcap文件夹，如 pcap/day2/one")
    parser.add_argument("--target_folder", required=True, help="target雷达的pcap文件夹，如 pcap/day2/two")
    parser.add_argument("--pair_index", type=int, default=0,
                        help="用第几对有重叠的pcap（按时间排序，0=最早的一对）")
    parser.add_argument("--cache_dir", default=None,
                        help="时间戳索引缓存目录，建议跟批量检测的 --cache_dir 一致（复用缓存）")
    columns = ['x', 'y', 'z', 'range', 'reflectivity', 'near_ir']
    parser.add_argument("--columns", default=columns, help="Columns to read from PCD files")
    initial_params = {
        "angle": 140, # rotation angle in degrees by clockwise
        "x_offset": 1,
        "y_offset": 12
    }
    parser.add_argument("--initial_params", default=initial_params, help="initial parameters for registration")
    parser.add_argument("--refine", type=bool, default=True, help= "refine the registration")
    parser.add_argument("--frame_index", type=int, default=100,
                        help="取对齐后的第几帧来配准（20Hz，100≈第5秒）")
    args = parser.parse_args()
    main(args)