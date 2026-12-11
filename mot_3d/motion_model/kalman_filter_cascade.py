import numpy as np
from filterpy.kalman import KalmanFilter, ExtendedKalmanFilter
from scipy.linalg import block_diag


# 假设BBox类已经定义并包含必要的方法
# from your_module import BBox

class BBox:
    def __init__(self, px, py, pz, theta, l, w, h, s):
        self.px = px
        self.py = py
        self.pz = pz
        self.theta = theta
        self.l = l
        self.w = w
        self.h = h
        self.s = s

    @staticmethod
    def bbox2array(bbox):
        # 假设速度信息在索引7,8,9
        return np.array([bbox.px, bbox.py, bbox.pz, bbox.theta, bbox.l, bbox.w, bbox.h, 0, 0, 0])

    @staticmethod
    def array2bbox(arr):
        return BBox(px=arr[0], py=arr[1], pz=arr[2], theta=arr[3], l=arr[4], w=arr[5], h=arr[6], s=1.0)


class CascadeFilter:
    def __init__(self, initial_bbox, inst_type, time_stamp, covariance='default'):
        # 初始化Kalman Filter (KF) 处理3D目标检测
        self.kf = KalmanFilter(dim_x=6, dim_z=7)
        # 状态向量 [px, py, pz, vx, vy, vz]
        self.kf.x[:6] = BBox.bbox2array(initial_bbox)[:6].reshape((6, 1))

        # 状态转移矩阵 F for KF (假设线性运动模型)
        self.dt_kf = 1 / 10  # 3D检测的时间步长 (10Hz)
        self.kf.F = np.array([
            [1, 0, 0, self.dt_kf, 0, 0],
            [0, 1, 0, 0, self.dt_kf, 0],
            [0, 0, 1, 0, 0, self.dt_kf],
            [0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 1]
        ])

        # 观测矩阵 H for KF
        self.kf.H = np.array([
            [1, 0, 0, 0, 0, 0],  # px
            [0, 1, 0, 0, 0, 0],  # py
            [0, 0, 1, 0, 0, 0],  # pz
            [0, 0, 0, 1, 0, 0],  # vx
            [0, 0, 0, 0, 1, 0],  # vy
            [0, 0, 0, 0, 0, 1],  # vz
            [0, 0, 0, 0, 0, 0]  # s (score, 未使用)
        ])

        # 观测噪声矩阵 R for KF
        self.kf.R = np.eye(7) * 1.0  # 根据实际传感器噪声调整

        # 协方差矩阵 P for KF
        self.kf.P *= 10.
        self.kf.P[3:, 3:] *= 1000.  # 高不确定性对速度

        # 过程噪声矩阵 Q for KF
        self.kf.Q = np.eye(6) * 0.1  # 根据实际情况调整

        # 初始化Extended Kalman Filter (EKF) 处理UWB测距
        self.ekf = ExtendedKalmanFilter(dim_x=5, dim_z=2)
        # 状态向量 [x, y, v, psi, psi_dot]
        # 初始位置由KF提供，速度初始为KF的速度模，psi和psi_dot初始为0
        v_initial = np.linalg.norm(self.kf.x[3:6].flatten())
        psi_initial = np.arctan2(self.kf.x[4], self.kf.x[3]) if self.kf.x[3] != 0 else 0
        self.ekf.x = np.array([self.kf.x[0, 0], self.kf.x[1, 0], v_initial, psi_initial, 0.0]).reshape((5, 1))

        # 状态转移矩阵 F for EKF (CTRV模型)
        self.delta_t_ekf = 1 / 120  # UWB的时间步长 (120Hz)
        self.ekf.F = np.eye(5)

        # 过程噪声矩阵 Q for EKF
        sigma_a = 1.0  # 加速度噪声标准差
        sigma_psi_ddot = 0.1  # 航向角加速度噪声标准差
        G = np.array([
            [0.5 * np.cos(psi_initial) * self.delta_t_ekf ** 2, 0],
            [0.5 * np.sin(psi_initial) * self.delta_t_ekf ** 2, 0],
            [self.delta_t_ekf, 0],
            [0, 0.5 * self.delta_t_ekf ** 2],
            [0, self.delta_t_ekf]
        ])
        self.ekf.Q = G @ np.diag([sigma_a ** 2, sigma_psi_ddot ** 2]) @ G.T

        # 观测噪声矩阵 R for EKF
        self.ekf.R = np.diag([1.0 ** 2, 1.0 ** 2])  # 根据UWB测距噪声调整

        # 初始化协方差矩阵 P for EKF
        self.ekf.P = np.eye(5) * 500.  # 初始不确定性

        # 历史记录
        self.history_kf = [initial_bbox]
        self.history_ekf = []

        # UWB锚点位置（假设已知）
        self.A0 = np.array([0, -1.0])  # 锚点 A0 位置
        self.A1 = np.array([0, 1.0])  # 锚点 A1 位置
        self.delta_h = 0.5  # 高度差，可根据实际情况调整

    def predict_kf(self):
        self.kf.predict()
        return self.kf.x.copy()

    def update_kf(self, det_bbox):
        """
        更新KF，处理3D目标检测结果
        """
        z = BBox.bbox2array(det_bbox)[:7].reshape((7, 1))
        self.kf.update(z)
        self.history_kf.append(det_bbox)
        return self.kf.x.copy()

    def predict_ekf(self):
        """
        EKF的预测步骤，基于CTRV模型
        """
        x, y, v, psi, psi_dot = self.ekf.x.flatten()

        if psi_dot != 0:
            x_pred = x + (v / psi_dot) * (np.sin(psi + psi_dot * self.delta_t_ekf) - np.sin(psi))
            y_pred = y + (v / psi_dot) * (-np.cos(psi + psi_dot * self.delta_t_ekf) + np.cos(psi))
            psi_pred = psi + psi_dot * self.delta_t_ekf
        else:
            x_pred = x + v * np.cos(psi) * self.delta_t_ekf
            y_pred = y + v * np.sin(psi) * self.delta_t_ekf
            psi_pred = psi

        v_pred = v  # 假设速度恒定
        psi_dot_pred = psi_dot  # 假设航向变化率恒定

        self.ekf.x = np.array([x_pred, y_pred, v_pred, psi_pred, psi_dot_pred]).reshape((5, 1))
        self.ekf.predict()
        return self.ekf.x.copy()

    def h_function(self, x):
        """
        测量函数 h(x) for EKF
        """
        # UWB测距与x, y相关，考虑高度差
        x_pos = x[0]
        y_pos = x[1]

        d1 = np.sqrt((x_pos - self.A0[0]) ** 2 + (y_pos - self.A0[1]) ** 2 + self.delta_h ** 2)
        d2 = np.sqrt((x_pos - self.A1[0]) ** 2 + (y_pos - self.A1[1]) ** 2 + self.delta_h ** 2)

        return np.array([d1, d2])

    def jacobian_h(self, x):
        """
        计算测量函数 h(x) 的雅可比矩阵 Ck
        """
        x_pos, y_pos = x[0], x[1]

        d1 = np.sqrt((x_pos - self.A0[0]) ** 2 + (y_pos - self.A0[1]) ** 2 + self.delta_h ** 2)
        d2 = np.sqrt((x_pos - self.A1[0]) ** 2 + (y_pos - self.A1[1]) ** 2 + self.delta_h ** 2)

        if d1 == 0 or d2 == 0:
            raise ValueError("Division by zero in Jacobian computation")

        Ck = np.array([
            [(x_pos - self.A0[0]) / d1, (y_pos - self.A0[1]) / d1, 0, 0, 0],
            [(x_pos - self.A1[0]) / d2, (y_pos - self.A1[1]) / d2, 0, 0, 0]
        ])

        return Ck

    def update_ekf(self, uwb_distances):
        """
        更新EKF，处理UWB测距数据
        """

        def hx(x):
            return self.h_function(x)

        def Hx(x):
            return self.jacobian_h(x)

        self.ekf.H = Hx
        z = np.array(uwb_distances).reshape((2, 1))
        self.ekf.update(z, HJacobian=Hx, Hx=hx)
        self.history_ekf.append(self.ekf.x.copy())
        return self.ekf.x.copy()

    def update(self, det_bbox=None, uwb_distances=None):
        """
        级联滤波器的更新步骤
        """
        if uwb_distances is not None:
            # 处理UWB数据
            self.predict_ekf()
            ekf_state = self.update_ekf(uwb_distances)

        if det_bbox is not None:
            # 处理3D检测数据
            kf_state = self.update_kf(det_bbox)

            # 使用KF的输出初始化/更新EKF的先验
            self.ekf.x[0, 0] = kf_state[0]
            self.ekf.x[1, 0] = kf_state[1]
            self.ekf.x[2, 0] = np.linalg.norm(kf_state[3:6])  # 速度模
            self.ekf.x[3, 0] = np.arctan2(kf_state[4], kf_state[3]) if kf_state[3] != 0 else 0.0  # 航向角
            # 保持psi_dot不变
            # 重新计算过程噪声矩阵 Q based on新的psi
            self.ekf.Q = np.array([
                [0.5 * np.cos(self.ekf.x[3, 0]) * self.delta_t_ekf ** 2, 0],
                [0.5 * np.sin(self.ekf.x[3, 0]) * self.delta_t_ekf ** 2, 0],
                [self.delta_t_ekf, 0],
                [0, 0.5 * self.delta_t_ekf ** 2],
                [0, self.delta_t_ekf]
            ]) @ np.diag([1.0 ** 2, 0.1 ** 2]) @ np.array([
                [0.5 * np.cos(self.ekf.x[3, 0]) * self.delta_t_ekf ** 2, 0],
                [0.5 * np.sin(self.ekf.x[3, 0]) * self.delta_t_ekf ** 2, 0],
                [self.delta_t_ekf, 0],
                [0, 0.5 * self.delta_t_ekf ** 2],
                [0, self.delta_t_ekf]
            ]).T

        return self.ekf.x.copy()

    def get_fused_state(self):
        """
        获取融合后的状态
        """
        return self.ekf.x.copy()


# 使用示例
if __name__ == "__main__":
    import time

    # 初始化
    initial_bbox = BBox(px=0, py=0, pz=0, theta=0, l=2, w=1, h=1.5, s=1.0)
    cascade_filter = CascadeFilter(initial_bbox, inst_type='car', time_stamp=0)

    # 模拟一系列检测和测距数据
    detections = [
        BBox(px=1, py=1, pz=0, theta=0.1, l=2, w=1, h=1.5, s=0.9),
        BBox(px=2, py=2, pz=0, theta=0.2, l=2, w=1, h=1.5, s=0.85),
        BBox(px=3, py=3, pz=0, theta=0.3, l=2, w=1, h=1.5, s=0.8),
        # 添加更多的检测数据
    ]

    uwb_measurements = [
        [5.0, 5.5], [5.1, 5.4], [5.2, 5.3], [5.3, 5.2],
        [5.4, 5.1], [5.5, 5.0], [5.6, 4.9], [5.7, 4.8],
        [5.8, 4.7], [5.9, 4.6], [6.0, 4.5], [6.1, 4.4],
        [6.2, 4.3], [6.3, 4.2], [6.4, 4.1], [6.5, 4.0],
        # 添加更多的UWB测距数据
    ]

    # 模拟时间步，UWB频率为120Hz，3D检测为10Hz
    # 每12个UWB测距对应1个3D检测
    num_steps = max(len(uwb_measurements), len(detections) * 12)
    detection_interval = 12  # 每12个UWB步骤有1个3D检测
    detection_idx = 0

    for step in range(num_steps):
        # 获取当前UWB测距数据
        if step < len(uwb_measurements):
            uwb = uwb_measurements[step]
        else:
            uwb = [6.5 + 0.1 * step, 4.0 - 0.1 * step]  # 模拟后续UWB数据

        # 检查是否有3D检测数据需要处理
        if (step % detection_interval == 0) and (detection_idx < len(detections)):
            det_bbox = detections[detection_idx]
            detection_idx += 1
        else:
            det_bbox = None

        # 更新级联滤波器
        fused_state = cascade_filter.update(det_bbox=det_bbox, uwb_distances=uwb)
        print(f"Step {step + 1}: 融合后的状态: {fused_state.flatten()}")

        # 模拟时间步长
        # time.sleep(1/120)  # 可选，实际应用中根据传感器频率同步

