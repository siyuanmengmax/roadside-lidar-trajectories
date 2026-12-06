"""双雷达检测框的晚融合（late fusion）与框内点归属

流程：
1. 每台雷达在自己的地面归一化坐标系下推理
2. 把框刚体变换到世界系（= target 的地面坐标系）
3. 世界系里做 BEV IoU 匹配，成对的框合并，孤立的框保留
4. 把合并后的点云按框归属打上 cluster_id，供下游 MulTrack3D 使用
"""

import numpy as np
from scipy.spatial import cKDTree


def transform_boxes(boxes, matrix):
    """把 (K,7) 的框 [x,y,z,dx,dy,dz,heading] 用 4x4 刚体矩阵变换到另一坐标系。

    merge_matrix 实测是近乎纯 yaw 的刚体变换（倾斜 <1°），所以朝向角直接加上
    矩阵的 yaw 分量即可。
    """
    if len(boxes) == 0:
        return boxes.reshape(0, 7)
    out = boxes.copy()
    centers = np.column_stack([out[:, :3], np.ones(len(out))])
    out[:, :3] = (matrix @ centers.T).T[:, :3]
    out[:, 6] = out[:, 6] + np.arctan2(matrix[1, 0], matrix[0, 0])
    return out


def _box_corners_2d(box):
    """框在BEV上的四个角点，(4,2)"""
    x, y, dx, dy, yaw = box[0], box[1], box[3], box[4], box[6]
    c, s = np.cos(yaw), np.sin(yaw)
    local = np.array([[-dx / 2, -dy / 2], [dx / 2, -dy / 2],
                      [dx / 2, dy / 2], [-dx / 2, dy / 2]])
    rot = np.array([[c, -s], [s, c]])
    return (rot @ local.T).T + np.array([x, y])


def bev_iou(box_a, box_b):
    """两个框的旋转BEV IoU"""
    import cv2

    rect_a = ((float(box_a[0]), float(box_a[1])),
              (float(box_a[3]), float(box_a[4])), float(np.degrees(box_a[6])))
    rect_b = ((float(box_b[0]), float(box_b[1])),
              (float(box_b[3]), float(box_b[4])), float(np.degrees(box_b[6])))

    ret, pts = cv2.rotatedRectangleIntersection(rect_a, rect_b)
    if ret == cv2.INTERSECT_NONE or pts is None:
        return 0.0

    inter = abs(cv2.contourArea(pts))
    area_a = box_a[3] * box_a[4]
    area_b = box_b[3] * box_b[4]
    union = area_a + area_b - inter
    return float(np.clip(inter / union, 0.0, 1.0)) if union > 0 else 0.0


def _merge_pair(box_a, score_a, box_b, score_b):
    """把两台雷达对同一目标的框加权合并。权重用各自的置信度。"""
    wa, wb = float(score_a), float(score_b)
    total = wa + wb
    merged = (box_a * wa + box_b * wb) / total

    # 朝向角要按圆周平均，且先消解 heading 的 ±pi 二义性
    yaw_a, yaw_b = box_a[6], box_b[6]
    if abs(np.arctan2(np.sin(yaw_a - yaw_b), np.cos(yaw_a - yaw_b))) > np.pi / 2:
        yaw_b += np.pi
    merged[6] = np.arctan2(wa * np.sin(yaw_a) + wb * np.sin(yaw_b),
                           wa * np.cos(yaw_a) + wb * np.cos(yaw_b))
    return merged


def late_fuse(detections, matrices, iou_thresh=0.3):
    """把多台雷达各自的检测结果融合到世界系。

    :param detections: list of dict，PretrainedDetector.infer 的输出，
                       每个含 'boxes'/'scores'/'labels'/'project_labels'
    :param matrices: list of 4x4，把对应雷达的坐标系变换到世界系
    :param iou_thresh: 判定两台雷达看到同一目标的 BEV IoU 阈值
    :return: dict，含
        'boxes'          (K,7) 世界系
        'scores'         (K,)  融合置信度
        'labels'         (K,)  nuScenes 类别名
        'project_labels' (K,)
        'num_sensors'    (K,)  该目标被几台雷达检出 —— 跨雷达一致性，可作质量信号
        'agreement'      (K,)  成对时为两框的 BEV IoU，孤立时为 0
    """
    world = []
    for det, mat in zip(detections, matrices):
        world.append({
            'boxes': transform_boxes(det['boxes'], mat),
            'scores': det['scores'],
            'labels': det['labels'],
            'project_labels': det['project_labels'],
        })

    if len(world) == 1:
        d = world[0]
        n = len(d['boxes'])
        return {**d, 'num_sensors': np.ones(n, np.int32), 'agreement': np.zeros(n, np.float32)}

    a, b = world[0], world[1]
    na, nb = len(a['boxes']), len(b['boxes'])

    # 只在同类之间匹配，避免把行人和自行车合成一个
    pairs = []
    for i in range(na):
        for j in range(nb):
            if a['project_labels'][i] != b['project_labels'][j]:
                continue
            iou = bev_iou(a['boxes'][i], b['boxes'][j])
            if iou >= iou_thresh:
                pairs.append((iou, i, j))

    # 贪心按IoU从高到低配对，每个框只用一次
    pairs.sort(reverse=True)
    used_a, used_b = set(), set()
    matched = []
    for iou, i, j in pairs:
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        matched.append((iou, i, j))

    boxes, scores, labels, plabels, nsens, agree = [], [], [], [], [], []

    for iou, i, j in matched:
        sa, sb = a['scores'][i], b['scores'][j]
        boxes.append(_merge_pair(a['boxes'][i], sa, b['boxes'][j], sb))
        # 两台独立检出 -> 按独立证据合并置信度
        scores.append(1.0 - (1.0 - sa) * (1.0 - sb))
        labels.append(a['labels'][i] if sa >= sb else b['labels'][j])
        plabels.append(a['project_labels'][i])
        nsens.append(2)
        agree.append(iou)

    for src, used in ((a, used_a), (b, used_b)):
        for i in range(len(src['boxes'])):
            if i in used:
                continue
            boxes.append(src['boxes'][i])
            scores.append(float(src['scores'][i]))
            labels.append(src['labels'][i])
            plabels.append(int(src['project_labels'][i]))
            nsens.append(1)
            agree.append(0.0)

    if not boxes:
        return {'boxes': np.zeros((0, 7), np.float32), 'scores': np.zeros(0, np.float32),
                'labels': np.array([], dtype=object), 'project_labels': np.zeros(0, np.int32),
                'num_sensors': np.zeros(0, np.int32), 'agreement': np.zeros(0, np.float32)}

    order = np.argsort(scores)[::-1]
    return {
        'boxes': np.asarray(boxes, np.float32)[order],
        'scores': np.asarray(scores, np.float32)[order],
        'labels': np.asarray(labels, dtype=object)[order],
        'project_labels': np.asarray(plabels, np.int32)[order],
        'num_sensors': np.asarray(nsens, np.int32)[order],
        'agreement': np.asarray(agree, np.float32)[order],
    }


def assign_points_to_boxes(points_xyz, boxes):
    """给每个点标上所属框的编号，框外的点为 -1。

    三级筛选：所有框的并集AABB粗筛 -> KD-tree 外接球筛 -> 精确的框内判定，
    避免在全量点云上建树或做 O(点数 × 框数) 的扫描。

    :param points_xyz: (N,3)
    :param boxes: (K,7) 世界系，应按置信度降序（框重叠时高分框优先占点）
    :return: (N,) int32，值域 [-1, K-1]
    """
    cluster_id = np.full(len(points_xyz), -1, dtype=np.int32)
    if len(boxes) == 0 or len(points_xyz) == 0:
        return cluster_id

    # 先按所有框的并集AABB粗筛。全场26万点里通常只有百分之几落在框附近，
    # 直接对全量点建KD-tree是主要开销。
    radii = 0.5 * np.linalg.norm(boxes[:, 3:6], axis=1)
    lo = (boxes[:, :3] - radii[:, None]).min(axis=0)
    hi = (boxes[:, :3] + radii[:, None]).max(axis=0)
    near = np.all((points_xyz >= lo) & (points_xyz <= hi), axis=1)
    idx_map = np.flatnonzero(near)
    if idx_map.size == 0:
        return cluster_id
    subset = points_xyz[idx_map]

    tree = cKDTree(subset)

    for k, box in enumerate(boxes):
        x, y, z, dx, dy, dz, yaw = box[:7]
        radius = 0.5 * float(np.sqrt(dx ** 2 + dy ** 2 + dz ** 2))
        cand = np.asarray(tree.query_ball_point([x, y, z], radius), dtype=np.int64)
        if cand.size == 0:
            continue

        d = subset[cand] - np.array([x, y, z])
        c, s = np.cos(-yaw), np.sin(-yaw)
        lx = d[:, 0] * c - d[:, 1] * s
        ly = d[:, 0] * s + d[:, 1] * c
        inside = (np.abs(lx) <= dx / 2) & (np.abs(ly) <= dy / 2) & (np.abs(d[:, 2]) <= dz / 2)

        # cand 是 subset 里的下标，要映回原始点云的下标
        take = idx_map[cand[inside]]
        # 框重叠时先写入的框优先；boxes 按置信度降序传入即可让高分框赢
        cluster_id[take] = np.where(cluster_id[take] < 0, k, cluster_id[take])

    return cluster_id


# 按类别的框内最少点数。行人/两轮车本身点就少 —— OS-1-128 在40m处一个行人
# 大约只有14个点，用统一的高阈值会把远处行人全部误杀，所以分开设。
DEFAULT_MIN_POINTS = {
    'pedestrian': 5,
    'bicycle': 5,
    'motorcycle': 5,
    'car': 20,
    'truck': 20,
    'bus': 20,
    'trailer': 20,
    'construction_vehicle': 20,
}


def filter_by_point_count(fused, cluster_id, min_points=5):
    """丢掉框内点数不足的检测（远处稀疏区的幻觉框主要靠这个滤掉）。

    :param min_points: int（所有类别统一）或 dict（类别名 -> 阈值，缺省类用5）
    :return: (filtered_fused, remapped_cluster_id, counts)
    """
    n_boxes = len(fused['boxes'])
    if n_boxes == 0:
        return fused, cluster_id, np.zeros(0, np.int32)

    counts = np.bincount(cluster_id[cluster_id >= 0], minlength=n_boxes).astype(np.int32)

    if isinstance(min_points, dict):
        thresholds = np.array([min_points.get(str(l), 5) for l in fused['labels']], dtype=np.int32)
    else:
        thresholds = np.full(n_boxes, int(min_points), dtype=np.int32)
    keep = counts >= thresholds

    remap = np.full(n_boxes, -1, dtype=np.int32)
    remap[keep] = np.arange(int(keep.sum()), dtype=np.int32)

    new_cluster = np.where(cluster_id >= 0, remap[np.clip(cluster_id, 0, None)], -1).astype(np.int32)
    new_cluster[cluster_id < 0] = -1

    out = {k: (v[keep] if isinstance(v, np.ndarray) and len(v) == n_boxes else v)
           for k, v in fused.items()}
    return out, new_cluster, counts[keep]