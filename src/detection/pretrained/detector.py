"""预训练3D检测器封装（基于OpenPCDet）

把每台雷达的地面归一化点云喂给预训练模型，返回该雷达自身坐标系下的检测框。
坐标系约定见 `PretrainedDetector.infer` 的docstring。
"""

import os
import sys
from pathlib import Path

import numpy as np

# OpenPCDet 仓库位置：不复制进本项目，用 --openpcdet_root 或环境变量 OPENPCDET_ROOT 指定
OPENPCDET_ENV = 'OPENPCDET_ROOT'
DEFAULT_OPENPCDET_ROOT = os.environ.get(OPENPCDET_ENV)


def resolve_openpcdet_root(path=None):
    """确定 OpenPCDet 仓库根目录：显式传入 > 环境变量 OPENPCDET_ROOT。

    在命令行入口解析完参数后立刻调用，找不到就在启动时报错，
    而不是等批处理跑到加载模型那一步才失败。
    """
    root = path or os.environ.get(OPENPCDET_ENV)
    if not root:
        raise RuntimeError(
            f"没有指定 OpenPCDet 仓库路径。请设置环境变量 {OPENPCDET_ENV}，例如\n"
            f"  export {OPENPCDET_ENV}=/path/to/OpenPCDet\n"
            f"或在命令行加 --openpcdet_root /path/to/OpenPCDet")
    root = Path(root).expanduser()
    if not (root / 'pcdet').is_dir():
        raise FileNotFoundError(f"{root} 不像 OpenPCDet 仓库根目录（下面没有 pcdet/ 文件夹）")
    return str(root)

# nuScenes 激光雷达离地高度，模型的z回归是照这个学的
NUSCENES_LIDAR_HEIGHT = 1.84

# nuScenes 10类 -> 本项目标签(见 render_detections_video.py 的 CLASS_NAMES)
# 0=person 1=bicycle 2=small vehicle 3=large vehicle 4=other
NUSCENES_TO_PROJECT = {
    'pedestrian': 0,
    'bicycle': 1,
    'motorcycle': 1,
    'car': 2,
    'truck': 3,
    'bus': 3,
    'trailer': 3,
    'construction_vehicle': 3,
    'barrier': 4,
    'traffic_cone': 4,
}

# 路侧场景里没有意义、且极易误检的类
DEFAULT_DROP_CLASSES = ('barrier', 'traffic_cone')


def _install_numpy_aliases():
    """OpenPCDet 0.6 早于 numpy 2，仍在用被移除的 np.int/np.float 等别名。"""
    for alias, target in (('int', int), ('float', float), ('bool', bool), ('object', object)):
        if not hasattr(np, alias):
            setattr(np, alias, target)


class PretrainedDetector:
    """OpenPCDet 预训练检测器的批量推理封装。

    用法::

        det = PretrainedDetector(cfg_file, ckpt_path)
        results = det.infer([source_cloud, target_cloud])   # 一次前向，两台雷达
    """

    def __init__(self, cfg_file, ckpt_path,
                 openpcdet_root=None,
                 z_sensor_offset=NUSCENES_LIDAR_HEIGHT,
                 score_thresh=0.45,
                 drop_classes=DEFAULT_DROP_CLASSES,
                 point_cloud_range=None,
                 device='cuda'):
        """
        :param cfg_file: 相对 OpenPCDet tools/ 的配置路径，
                         如 'cfgs/nuscenes_models/cbgs_voxel0075_voxelnext.yaml'
        :param ckpt_path: .pth 权重路径
        :param z_sensor_offset: 地面归一化点云要下移多少米，使地面落到模型期望的高度。
                                nuScenes 模型用 1.84（其传感器离地高度）。
        :param score_thresh: 置信度阈值
        :param drop_classes: 直接丢弃的类别名
        :param point_cloud_range: 覆盖配置里的检测范围 [xmin,ymin,zmin,xmax,ymax,zmax]
        """
        self.openpcdet_root = Path(resolve_openpcdet_root(openpcdet_root))
        self.z_sensor_offset = float(z_sensor_offset)
        self.score_thresh = float(score_thresh)
        self.drop_classes = set(drop_classes or ())
        self.device = device

        if str(self.openpcdet_root) not in sys.path:
            sys.path.insert(0, str(self.openpcdet_root))

        _install_numpy_aliases()

        import torch
        from pcdet.config import cfg, cfg_from_yaml_file
        from pcdet.models import build_network
        from pcdet.utils import common_utils

        self.torch = torch

        # OpenPCDet 的 yaml 用相对 tools/ 的 _BASE_CONFIG_ 路径，必须切过去加载
        tools_dir = self.openpcdet_root / 'tools'
        cwd = os.getcwd()
        os.chdir(tools_dir)
        try:
            cfg_from_yaml_file(str(cfg_file), cfg)
        finally:
            os.chdir(cwd)

        if point_cloud_range is not None:
            cfg.DATA_CONFIG.POINT_CLOUD_RANGE = list(point_cloud_range)

        self.cfg = cfg
        self.class_names = list(cfg.CLASS_NAMES)
        self.point_cloud_range = np.array(cfg.DATA_CONFIG.POINT_CLOUD_RANGE, dtype=np.float32)

        logger = common_utils.create_logger()
        self.dataset = _InMemoryDataset(cfg.DATA_CONFIG, self.class_names, logger)
        self.model = build_network(model_cfg=cfg.MODEL,
                                   num_class=len(self.class_names),
                                   dataset=self.dataset)
        self.model.load_params_from_file(filename=str(ckpt_path), logger=logger, to_cpu=True)
        self.model.to(device).eval()

        # 模型输入特征维度：nuScenes 系模型是 [x,y,z,intensity,timestamp]
        self.num_point_features = cfg.DATA_CONFIG.get('NUM_POINT_FEATURES', {}).get('use_dim', 5)
        if isinstance(self.num_point_features, (list, tuple)):
            self.num_point_features = len(self.num_point_features)

    def prepare_cloud(self, pcd_array, columns):
        """把项目的点云数组转成模型输入格式。

        :param pcd_array: (N, M) 数组，**已经过该雷达的 ground_matrix 变换**
                          （地面在 z=0），但尚未变换到世界系
        :param columns: 列名列表，需含 'x','y','z','range','reflectivity'
        :return: (N, num_point_features) float32

        注意 intensity 用的是**原始 0-255 反射率**，不做归一化 —— nuScenes 的
        intensity 就是 0-255，除以255会让该通道失效（实测等价于全零输入）。
        """
        z_idx = columns.index('z')
        r_idx = columns.index('range')
        refl_idx = columns.index('reflectivity')

        valid = pcd_array[:, r_idx] > 0.5
        arr = pcd_array[valid]

        pts = np.zeros((len(arr), self.num_point_features), dtype=np.float32)
        pts[:, 0] = arr[:, columns.index('x')]
        pts[:, 1] = arr[:, columns.index('y')]
        pts[:, 2] = arr[:, z_idx] - self.z_sensor_offset
        if self.num_point_features > 3:
            pts[:, 3] = arr[:, refl_idx]
        # 第5维在 nuScenes 里是多帧累积的时间差，单帧推理恒为0
        return pts, valid

    def preprocess(self, clouds):
        """体素化 + 打包成 batch。**纯CPU**，实测约占单帧耗时的 20%。

        单独暴露出来是为了让批处理的生产者线程提前做掉，不占 GPU 的关键路径。

        :param clouds: list of (N, num_point_features) float32，每个都在**该雷达
                       自身的地面归一化坐标系**下、且已减去 z_sensor_offset
        :return: batch dict（仍在CPU上）
        """
        self.dataset.clouds = clouds
        return self.dataset.collate_batch([self.dataset[i] for i in range(len(clouds))])

    def infer_batch(self, batch):
        """对 preprocess 的输出做前向。这一步才真正用到GPU。

        :return: 见 infer 的说明
        """
        torch = self.torch
        from pcdet.models import load_data_to_gpu

        load_data_to_gpu(batch)
        with torch.no_grad():
            preds, _ = self.model.forward(batch)

        names = np.array(self.class_names)
        out = []
        for d in preds:
            boxes = d['pred_boxes'].cpu().numpy()
            scores = d['pred_scores'].cpu().numpy()
            labels = names[d['pred_labels'].cpu().numpy() - 1]

            keep = scores >= self.score_thresh
            if self.drop_classes:
                keep &= ~np.isin(labels, list(self.drop_classes))
            boxes, scores, labels = boxes[keep], scores[keep], labels[keep]

            if len(boxes):
                boxes = boxes.copy()
                boxes[:, 2] += self.z_sensor_offset   # 还原到地面 z=0 的坐标系

            out.append({
                'boxes': boxes,
                'scores': scores,
                'labels': labels,
                'project_labels': np.array([NUSCENES_TO_PROJECT.get(c, 4) for c in labels],
                                           dtype=np.int32),
            })
        return out

    def infer(self, clouds):
        """preprocess + infer_batch 的便捷封装（CPU与GPU串行，适合单帧调试）。

        :param clouds: list of (N, num_point_features) float32，每个都在**该雷达
                       自身的地面归一化坐标系**下、且已减去 z_sensor_offset
        :return: list of dict，每个含
                 'boxes'  (K,7) [x,y,z,dx,dy,dz,heading]，z已加回 z_sensor_offset，
                                即回到该雷达的地面归一化坐标系（地面 z=0）
                 'scores' (K,)
                 'labels' (K,) nuScenes 类别名
                 'project_labels' (K,) 本项目的整数标签
        """
        return self.infer_batch(self.preprocess(clouds))


class _InMemoryDataset:
    """最小化的 DatasetTemplate 子类，直接吃内存里的点云数组。

    延迟到运行时才继承 DatasetTemplate（需要先把 OpenPCDet 加进 sys.path）。
    """

    def __new__(cls, dataset_cfg, class_names, logger=None):
        from pcdet.datasets import DatasetTemplate

        class _Impl(DatasetTemplate):
            def __init__(self, dataset_cfg, class_names, logger):
                super().__init__(dataset_cfg=dataset_cfg, class_names=class_names,
                                 training=False, root_path=Path('.'), logger=logger)
                self.clouds = []

            def __len__(self):
                return len(self.clouds)

            def __getitem__(self, index):
                return self.prepare_data({'points': self.clouds[index],
                                          'frame_id': str(index)})

        return _Impl(dataset_cfg, class_names, logger)
