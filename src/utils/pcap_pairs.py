"""扫描两台雷达的 pcap 文件夹，按文件名时间给 pcap 配对（找时间上有重叠的对）。

原样搬自旧流程的 batch_pipeline.py，批量检测、配准、底图生成都用这一套配对规则。
"""

import os
import re
from datetime import datetime, timedelta
from typing import List, Tuple, Dict


def parse_pcap_name(filename: str) -> Tuple[datetime, str]:
    """从pcap文件名中解析起始时间戳"""
    match = re.search(r'_(\d{8})_(\d{12,})', filename)
    if not match:
        raise ValueError(f"无法从文件名解析时间戳: {filename}")

    date_str = match.group(1)
    time_str = match.group(2)

    dt = datetime(
        int(date_str[0:4]), int(date_str[4:6]), int(date_str[6:8]),
        int(time_str[0:2]), int(time_str[2:4]), int(time_str[4:6]),
        int(time_str[6:12]) if len(time_str) >= 12 else 0
    )
    return dt, f"{date_str}_{time_str}"


def scan_pcap_folder(folder_path: str) -> List[Dict]:
    """扫描文件夹中的所有pcap文件"""
    files_info = []

    for filename in os.listdir(folder_path):
        if filename.endswith('.pcap'):
            pcap_path = os.path.join(folder_path, filename)

            # 找到对应的json文件
            base_pattern = '_'.join(filename.split('_')[:-1])
            json_files = [f for f in os.listdir(folder_path)
                         if f.endswith('.json') and f.startswith(base_pattern.rsplit('_', 1)[0])]

            json_path = None
            if json_files:
                pcap_time, _ = parse_pcap_name(filename)
                best_json = None
                min_diff = float('inf')

                for jf in json_files:
                    try:
                        json_time, _ = parse_pcap_name(jf)
                        diff = abs((pcap_time - json_time).total_seconds())
                        if diff < min_diff:
                            min_diff = diff
                            best_json = jf
                    except:
                        continue

                if best_json:
                    json_path = os.path.join(folder_path, best_json)

            if json_path is None:
                continue

            try:
                start_time, timestamp_str = parse_pcap_name(filename)
                file_size = os.path.getsize(pcap_path)

                files_info.append({
                    'pcap_path': pcap_path,
                    'json_path': json_path,
                    'filename': filename,
                    'start_time': start_time,
                    'timestamp_str': timestamp_str,
                    'file_size': file_size,
                    'end_time': None
                })
            except:
                continue

    files_info.sort(key=lambda x: x['start_time'])

    # 计算结束时间
    for i in range(len(files_info)):
        if i < len(files_info) - 1:
            files_info[i]['end_time'] = files_info[i + 1]['start_time']
        else:
            estimated_frames = files_info[i]['file_size'] / (2.5 * 1024 * 1024)
            estimated_duration = estimated_frames / 20
            files_info[i]['end_time'] = files_info[i]['start_time'] + timedelta(seconds=estimated_duration)

    return files_info


def find_overlapping_pairs(one_files: List[Dict], two_files: List[Dict]) -> List[Tuple[Dict, Dict, datetime, datetime]]:
    """找到有时间重叠的文件对"""
    overlapping_pairs = []

    for one_file in one_files:
        for two_file in two_files:
            overlap_start = max(one_file['start_time'], two_file['start_time'])
            overlap_end = min(one_file['end_time'], two_file['end_time'])
            overlap_duration = (overlap_end - overlap_start).total_seconds()

            if overlap_duration > 1:
                overlapping_pairs.append((one_file, two_file, overlap_start, overlap_end))

    overlapping_pairs.sort(key=lambda x: x[2])
    return overlapping_pairs


def get_output_filename(one_file: Dict, two_file: Dict) -> str:
    """生成输出文件名：使用时间更晚的那个pcap文件名"""
    if one_file['start_time'] > two_file['start_time']:
        base_name = one_file['filename'].replace('.pcap', '.h5')
    else:
        base_name = two_file['filename'].replace('.pcap', '.h5')
    return base_name
