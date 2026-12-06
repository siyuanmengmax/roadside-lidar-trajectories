"""轻量级基于bbox的3D多目标跟踪（AB3DMOT 风格）

相比 MulTrack3D 的多点跟踪：多点方案是为了补偿无监督聚类的碎裂/粘连 —— 同一目标
可能这帧一个cluster、下帧裂成两个，所以要每个cluster采多点做冗余、再用投票把多个
tracker归并回一个object。换成预训练检测器后每个目标直接给一个干净的框，一个目标
一个track即可，那套归并机制不再需要。

状态向量: [x, y, z, yaw, l, w, h, vx, vy, vz]，恒速模型。
"""

import numpy as np

from src.detection.pretrained.fusion import bev_iou

# label: 0=person, 1=bicycle, 2=small vehicle, 3=large vehicle, 4=other
# （对应 tracking_pretrained.py 里的 CLASS_NAMES）

# 关联距离兜底（米）。原先所有类别统一 2.0m 对行人过宽松——正常人一帧(0.1s)
# 位移约12-20cm，2m相当于允许瞬间关联到20m/s外的检测，一旦误关联会带偏恒速
# 卡尔曼的速度估计并自我强化式发散。见 memory: visualization-tracking-bugs。
DEFAULT_DIST_GATE = {0: 0.6, 1: 1.2, 2: 3.0, 3: 4.0, 4: 2.0}

# 硬性最大速度限幅（m/s），KF更新后夹住水平速度，防止个别帧误关联把速度估计
# 拖到无界发散。数值留足正常运动的余量，只用来兜底极端情况。
MAX_SPEED = {0: 4.0, 1: 8.0, 2: 30.0, 3: 30.0, 4: 15.0}


class ConstantVelocityKF:
    """恒速模型卡尔曼滤波器。

    只对位置(x,y,z)建速度；朝向和尺寸按随机游走处理（观测直接平滑）。
    手写而非用 filterpy，是为了让这个跟踪器零额外依赖。
    """

    DIM = 10  # x, y, z, yaw, l, w, h, vx, vy, vz

    def __init__(self, box, dt=0.1, pos_std=0.5, vel_std=2.0, meas_std=0.3):
        self.dt = dt
        self.x = np.zeros(self.DIM, np.float64)
        self.x[:7] = box[:7][[0, 1, 2, 6, 3, 4, 5]]  # [x,y,z,yaw,l,w,h]

        self.F = np.eye(self.DIM)
        self.F[0, 7] = self.F[1, 8] = self.F[2, 9] = dt

        self.H = np.zeros((7, self.DIM))
        self.H[:7, :7] = np.eye(7)

        self.P = np.eye(self.DIM)
        self.P[:7, :7] *= pos_std ** 2
        self.P[7:, 7:] *= vel_std ** 2 * 10   # 初始速度完全未知，给大不确定度

        self.Q = np.eye(self.DIM)
        self.Q[:3, :3] *= (pos_std * dt) ** 2
        self.Q[3, 3] = np.radians(10) ** 2     # 朝向的过程噪声
        self.Q[4:7, 4:7] *= 0.01               # 尺寸基本不变
        self.Q[7:, 7:] *= (vel_std * dt) ** 2

        self.R = np.eye(7) * meas_std ** 2
        self.R[3, 3] = np.radians(15) ** 2     # 朝向观测噪声较大

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x

    def update(self, box):
        z = box[:7][[0, 1, 2, 6, 3, 4, 5]].astype(np.float64)

        # 朝向的 ±pi 二义性：把观测折到离当前估计最近的那一侧，避免车辆掉头式跳变
        dyaw = np.arctan2(np.sin(z[3] - self.x[3]), np.cos(z[3] - self.x[3]))
        if abs(dyaw) > np.pi / 2:
            z[3] += np.pi
            dyaw = np.arctan2(np.sin(z[3] - self.x[3]), np.cos(z[3] - self.x[3]))
        z[3] = self.x[3] + dyaw

        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(self.DIM) - K @ self.H) @ self.P

    @property
    def box(self):
        """还原成 [x,y,z,dx,dy,dz,heading] 格式"""
        s = self.x
        return np.array([s[0], s[1], s[2], s[4], s[5], s[6], s[3]], np.float32)

    @property
    def velocity(self):
        return self.x[7:10].copy()

    def clip_horizontal_speed(self, max_speed):
        """夹住水平速度(vx,vy)，超速时按比例缩放而非截断方向"""
        speed = np.hypot(self.x[7], self.x[8])
        if speed > max_speed:
            scale = max_speed / speed
            self.x[7] *= scale
            self.x[8] *= scale


class Track:
    """单条轨迹"""

    _next_id = 0

    def __init__(self, box, score, label, class_name, num_sensors, dt):
        self.kf = ConstantVelocityKF(box, dt=dt)
        self.track_id = Track._next_id
        Track._next_id += 1

        self.label = label
        self.class_name = class_name
        self.hits = 1
        self.age = 0
        self.time_since_update = 0
        self.confirmed = False
        self.score = float(score)
        self.max_num_sensors = int(num_sensors)
        self.max_speed = MAX_SPEED.get(label, MAX_SPEED[4])
        self.history = []

    def predict(self):
        self.kf.predict()
        self.age += 1
        self.time_since_update += 1
        return self.kf.box

    def update(self, box, score, num_sensors):
        self.kf.update(box)
        self.kf.clip_horizontal_speed(self.max_speed)
        self.hits += 1
        self.time_since_update = 0
        # 置信度取滑动平均，单帧抖动不至于让轨迹质量剧烈波动
        self.score = 0.7 * self.score + 0.3 * float(score)
        self.max_num_sensors = max(self.max_num_sensors, int(num_sensors))

    @staticmethod
    def reset_ids():
        Track._next_id = 0


class BBox3DTracker:
    """基于检测框的3D多目标跟踪器

    关联用 BEV IoU + 中心距离兜底（行人框太小，位移一大 IoU 直接归零，
    光靠 IoU 会频繁断迹）。同类之间才允许关联。
    """

    def __init__(self, dt=0.1, iou_thresh=0.1, dist_gate=None,
                 max_age=5, min_hits=3, require_dual_sensor_birth=False):
        """
        :param dt: 帧间隔（秒），10Hz 输出对应 0.1
        :param iou_thresh: 关联的 BEV IoU 下限
        :param dist_gate: IoU 为0时，中心距离小于该值(米)仍可关联。
               None（默认）时按类别用 DEFAULT_DIST_GATE（行人收紧、车辆放宽）；
               传单个 float 会覆盖所有类别为同一个值（等价于旧行为）；
               也可以直接传 {label: gate} 字典自定义。
        :param max_age: 连续多少帧没匹配上就删除轨迹
        :param min_hits: 连续命中多少帧才确认轨迹（抑制单帧误检成迹）
        :param require_dual_sensor_birth: 只允许双雷达一致的检测新建轨迹。
               对本项目要谨慎开启 —— source 雷达视野被建筑遮挡，双雷达一致率
               只有约8%，开启会丢掉大量真目标
        """
        self.dt = dt
        self.iou_thresh = iou_thresh
        if dist_gate is None:
            self.dist_gate = dict(DEFAULT_DIST_GATE)
        elif isinstance(dist_gate, dict):
            self.dist_gate = dist_gate
        else:
            self.dist_gate = {label: float(dist_gate) for label in DEFAULT_DIST_GATE}
        self.max_age = max_age
        self.min_hits = min_hits
        self.require_dual_sensor_birth = require_dual_sensor_birth
        self.tracks = []

    def _affinity(self, track_box, det_box, label):
        """关联亲和度，越大越像同一个目标；返回 None 表示不可关联"""
        iou = bev_iou(track_box, det_box)
        if iou >= self.iou_thresh:
            return 1.0 + iou           # IoU 命中优先于距离兜底

        gate = self.dist_gate.get(label, self.dist_gate.get(4, 2.0))
        dist = np.hypot(track_box[0] - det_box[0], track_box[1] - det_box[1])
        if dist <= gate:
            return 1.0 - dist / gate
        return None

    def update(self, boxes, scores, labels, class_names, num_sensors):
        """处理一帧检测。

        :return: list of dict，本帧所有已确认轨迹的状态
        """
        predicted = [t.predict() for t in self.tracks]

        # 贪心关联：所有(轨迹,检测)配对按亲和度降序，每个只用一次
        candidates = []
        for ti, track in enumerate(self.tracks):
            for di in range(len(boxes)):
                if track.label != labels[di]:
                    continue
                aff = self._affinity(predicted[ti], boxes[di], track.label)
                if aff is not None:
                    candidates.append((aff, ti, di))
        candidates.sort(reverse=True)

        used_t, used_d = set(), set()
        for aff, ti, di in candidates:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            self.tracks[ti].update(boxes[di], scores[di], num_sensors[di])

        # 未匹配的检测起新轨迹
        for di in range(len(boxes)):
            if di in used_d:
                continue
            if self.require_dual_sensor_birth and num_sensors[di] < 2:
                continue
            self.tracks.append(Track(boxes[di], scores[di], labels[di],
                                     class_names[di], num_sensors[di], self.dt))

        # 淘汰太久没更新的轨迹
        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]

        for t in self.tracks:
            if not t.confirmed and t.hits >= self.min_hits:
                t.confirmed = True

        return [
            {
                'track_id': t.track_id,
                'label': t.label,
                'class_name': t.class_name,
                'box': t.kf.box,
                'velocity': t.kf.velocity,
                'score': t.score,
                'hits': t.hits,
                'age': t.age,
                'time_since_update': t.time_since_update,
                'max_num_sensors': t.max_num_sensors,
            }
            for t in self.tracks
            if t.confirmed and t.time_since_update == 0
        ]
