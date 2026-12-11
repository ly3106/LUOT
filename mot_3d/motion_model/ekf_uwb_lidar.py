# -*- coding: utf-8 -*-
# _用于测量运行时间
# _用于删除SimpleTrack的程序，保留LUOT数据记录
"""
（中）
使用FilterPy库的扩展卡尔曼滤波器例程，仅使用UWB传感器

参考资料:
- [CSDN 博客](https://adamshan.blog.csdn.net/article/details/78265754#comments_24751354)
- [GitHub 仓库](https://github.com/yaodix/sensor_fusion)
- [Kalman-and-Bayesian-Filters-in-Python](https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python/blob/master/experiments/ekfloc2.py)
- [filterpy.kalman.EKF源码](https://filterpy.readthedocs.io/en/stable/_modules/filterpy/kalman/EKF.html)

创建日期: 2015年5月25日 18:18:54
原作者: rlabbe

修改日期: 2024年12月25日 10:00:00 +08:00
修改人: Li

(EN)
Extended Kalman Filter Demo using FilterPy with UWB only

References:
- [CSDN Blog](https://adamshan.blog.csdn.net/article/details/78265754#comments_24751354)
- [GitHub Repository](https://github.com/yaodix/sensor_fusion)
- [Kalman-and-Bayesian-Filters-in-Python](https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python/blob/master/experiments/ekfloc2.py)
- [Source code for filterpy.kalman.EKF](https://filterpy.readthedocs.io/en/stable/_modules/filterpy/kalman/EKF.html)

Created on: May 25, 2015 18:18:54
Original Author: rlabbe

Modified on: Dec 25, 2024 10:00:00 +08:00
Modified by: Li
"""

import numpy as np
import matplotlib.pyplot as plt
import math
import os
from filterpy.kalman import ExtendedKalmanFilter
from data_loader import UwbLoader, PoseLoader
from mot_3d.motion_model.bilateration import get_global_xy
from scipy.stats import chi2
from configs.kitti_uwb_configs.config import SensorType, UwbBaseline, VehicleParams, EKFParams, MotionModel
from tools.get_npz_target import load_lidar_with_timestamp, dict2np
import heapq
import time


class CtrvEKF(ExtendedKalmanFilter):
    def __init__(self, dim_x, dim_z, Q_w, dt=1.):
        super(CtrvEKF, self).__init__(dim_x=dim_x, dim_z=dim_z)
        self.dt = dt
        self.Q_w = Q_w                  # 过程噪声协方差矩阵，分别为σ_a^2, σ_yaw_dd^2
        self.last_timestamp = None      # 上一次观测的时间戳，s
        self.current_timestamp = None   # 当前观测的时间戳，s
        self.ekf_cycle_count = 0        # EKF进行预测并更新整个循环的数量

    # 覆盖predict_x函数，实现自定义的非线性状态转移
    def predict_x(self, u=0):
        self.F = self.jacobian_F()
        self.x = self.state_transition()
        self.Q = self.set_Q()

    def predict_update(self, *args, **kwargs):
        raise NotImplementedError("The predict_update method is not available for this class.")

    def update(self, z, HJacobian, Hx, R=None, args=(), hx_args=(),
               residual=np.subtract):
        super().update(z, HJacobian, Hx, R, args, hx_args, residual)
        self.x[3, 0] = self.normalize_angle(self.x[3, 0])
        self.x_post = self.x.copy()

    # FIXME：父类的 update 方法中没有计算 SI ，但是仓库中最新的master分支中已经有了这个方法，所以下一个版本（1.4.6）应该就不需要重写该方法了
    @property
    def mahalanobis(self):
        self.SI = np.linalg.inv(self.S)
        return super().mahalanobis

    def state_transition(self, dt = None):
        """CTRV运动模型的非线性状态转移函数

        :param dt: 时间步长
        :return: 新的状态向量
        """
        x, y, v_mag, yaw, yaw_rate = self.x
        if dt is None:
            dt = self.dt

        if abs(yaw_rate) > 0.0001:
            x_new = x + (v_mag / yaw_rate) * (math.sin(yaw + yaw_rate * dt) - math.sin(yaw))
            y_new = y + (v_mag / yaw_rate) * (-math.cos(yaw + yaw_rate * dt) + math.cos(yaw))
        else:
            # 当yaw_rate接近0时，近似直线运动
            x_new = x + v_mag * math.cos(yaw) * dt
            y_new = y + v_mag * math.sin(yaw) * dt
        v_new = v_mag
        yaw_new = yaw + yaw_rate * dt
        yaw_new = self.normalize_angle(yaw_new)
        yaw_rate_new = yaw_rate
        return np.array([x_new, y_new, v_new, yaw_new, yaw_rate_new])

    def jacobian_F(self, dt = None):
        """
        计算CTRV模型的雅可比矩阵 F

        参数:
        :param dt: 时间步长

        返回:
        numpy.ndarray: 雅可比矩阵 F (5x5)
        """
        _, _, v_mag, yaw, yaw_rate = self.x.flatten()
        if dt is None:
            dt = self.dt

        # 初始化雅可比矩阵为单位矩阵
        F = np.eye(5)

        # 处理转向率不为零的情况
        if abs(yaw_rate) > 1e-4:
            sin_yaw = math.sin(yaw)
            cos_yaw = math.cos(yaw)
            sin_yaw_new = math.sin(yaw + yaw_rate * dt)
            cos_yaw_new = math.cos(yaw + yaw_rate * dt)

            # 偏导数计算
            dpx_dyaw = (v_mag / yaw_rate) * (cos_yaw_new - cos_yaw)
            dpx_dv = (1 / yaw_rate) * (sin_yaw_new - sin_yaw)
            dpx_dyaw_rate = (v_mag / (yaw_rate ** 2)) * (sin_yaw - sin_yaw_new) + (v_mag * dt / yaw_rate) * cos_yaw_new

            dpy_dyaw = (v_mag / yaw_rate) * (sin_yaw_new - sin_yaw)
            dpy_dv = (1 / yaw_rate) * (-cos_yaw_new + cos_yaw)
            dpy_dyaw_rate = (v_mag / (yaw_rate ** 2)) * (-cos_yaw + cos_yaw_new) + (v_mag * dt / yaw_rate) * sin_yaw_new

            dyaw_dyaw_rate = dt

            # 填充雅可比矩阵 F
            F[0, 2] = dpx_dv
            F[0, 3] = dpx_dyaw
            F[0, 4] = dpx_dyaw_rate

            F[1, 2] = dpy_dv
            F[1, 3] = dpy_dyaw
            F[1, 4] = dpy_dyaw_rate

            F[3, 4] = dyaw_dyaw_rate

        else:
            # 处理转向率接近零的情况（直线运动）
            sin_yaw = math.sin(yaw)
            cos_yaw = math.cos(yaw)

            # 位置对速度和偏航的偏导数
            dpx_dv = dt * cos_yaw
            dpx_dyaw = -v_mag * dt * sin_yaw

            dpy_dv = dt * sin_yaw
            dpy_dyaw = v_mag * dt * cos_yaw

            # 偏航对转向率的偏导数
            dyaw_dyaw_rate = dt

            # 填充雅可比矩阵 F
            F[0, 2] = dpx_dv
            F[0, 3] = dpx_dyaw

            F[1, 2] = dpy_dv
            F[1, 3] = dpy_dyaw

            F[3, 4] = dyaw_dyaw_rate

        return F

    def set_Q(self, dt = None):
        """
        设置过程噪声协方差矩阵 Q
        """
        if dt is None:
            dt = self.dt
        psi = self.x[3, 0]
        G = np.zeros((self.dim_x, self.Q_w.shape[0]))
        G[0, 0] = 0.5 * dt ** 2 * np.cos(psi)
        G[1, 0] = 0.5 * dt ** 2 * np.sin(psi)
        G[2, 0] = dt
        G[3, 1] = 0.5 * dt ** 2
        G[4, 1] = dt

        Q = G @ self.Q_w @ G.T
        return Q

    # （中）角度标准化函数，整个预测和测量更新过程中，所有角度量的数值都应该控制在[-pi, pi].
    # (EN) Function to normalize angles to [-pi, pi]
    @staticmethod
    def normalize_angle(radian):
        return (radian + np.pi) % (2 * np.pi) - np.pi

    @staticmethod
    def normalize_angle_2(radian):
        while (radian > np.pi or radian < -np.pi):
            if radian > np.pi:
                radian = radian - 2 * np.pi
            if radian < -np.pi:
                radian = radian + 2 * np.pi
        return radian

    # 使用while循环确保范围
    @staticmethod
    def normalize_angle_alt(radian):
        """
        另一种实现方式，将角度标准化到[-π, π]区间
        参数:
            angle: 输入角度（弧度）
        返回:
            标准化后的角度（弧度）
        """
        result = radian
        while result > math.pi:
            result -= 2 * math.pi
        while result < -math.pi:
            result += 2 * math.pi
        return result

    # 使用三角函数
    @staticmethod
    def normalize_angle_trig(radian):
        """
        使用反正切函数标准化角度到[-π, π]
        参数:
            angle: 输入角度（弧度）
        返回:
            标准化后的角度（弧度）
        """
        return np.arctan2(np.sin(radian), np.cos(radian))

    def residual(self, z, hx):
        y = z - hx                                  # x, y, psi
        y[2, 0] = self.normalize_angle(y[2, 0])     # FIXME: 如果psi下标索变动，需要修改此处
        return y


class CtrvEkfLidarUwb(CtrvEKF):
    def __init__(self, dim_x, dim_z_lidar, dim_z_uwb, Q_w, P, R_lidar, R_uwb, dt=1.):
        super(CtrvEkfLidarUwb, self).__init__(dim_x=dim_x, dim_z=1, Q_w=Q_w, dt=dt)
        self.P = P
        self.R_lidar = R_lidar  # 激光雷达的观测噪声协方差矩阵
        self.R_uwb = R_uwb      # UWB基站的观测噪声协方差矩阵
        self.dim_z_lidar = dim_z_lidar
        self.dim_z_uwb = dim_z_uwb
        self.outlier_detector = self.outlier_detector_residual # outlier_detector_mahalanobis

    def init_states(self, merged_iter):
        timestamp, source, data = next(merged_iter)
        if source == SensorType.UWB_WITH_POSE:
            initial_state = self.init_state_with_uwb(data)
            print("使用UWB数据的初始状态:\n", initial_state)

        elif source == SensorType.LIDAR:
            initial_state = self.init_state_with_lidar(data)
            print("使用LiDAR数据的初始状态:\n", initial_state)
        else:
            raise ValueError("未定义的数据来源。")
        self.x = initial_state.reshape([self.dim_x, 1])
        self.last_timestamp = self.current_timestamp = timestamp

    def init_state_with_uwb(self, posetxyyaw_d1d2):
        data = posetxyyaw_d1d2
        anchor_pose_xyyaw = list(data['position'][:2]) + [data['yaw']]
        d1, d2 = data['distances'][0], data['distances'][1]
        x1_tag, y1_tag = get_global_xy(d1, d2, anchor_pose_xyyaw, VehicleParams.DELTA_H.value, UwbBaseline.A1A2_HALF.value)

        initial_state = np.zeros(self.dim_x)  # 状态向量: [px, py, v_mag, yaw, yaw_rate]
        initial_state[0] = x1_tag  # UWB Tag的x坐标
        initial_state[1] = y1_tag  # UWB Tag的y坐标
        initial_state[2] = EKFParams.INIT_VEL.value  # 初始速度 # 1.389 0.01
        initial_state[3] = 0.0  # 初始航向角
        initial_state[4] = 0.0  # 初始航向角速度
        initial_state[0] += VehicleParams.LENGTH_VEHICLE2TAG.value * np.cos(initial_state[3])  # 平移为车辆坐标系的x坐标
        initial_state[1] += VehicleParams.LENGTH_VEHICLE2TAG.value * np.sin(initial_state[3])  # 平移为车辆坐标系的y坐标
        return initial_state

    def init_state_with_lidar(self, bbox_txyzolwhs):
        initial_state = np.zeros(self.dim_x)  # 状态向量: [px, py, v, yaw, yaw_rate]
        initial_state[0] = bbox_txyzolwhs[1]  # BBox的x坐标
        initial_state[1] = bbox_txyzolwhs[2]  # BBox的y坐标
        initial_state[2] = EKFParams.INIT_VEL.value  # 初始速度 # 1.389 0.01
        initial_state[3] = bbox_txyzolwhs[4]  # 初始航向角
        initial_state[4] = 0.0  # 初始航向角速度
        print("使用LiDAR数据的初始状态:", initial_state)
        return initial_state

    def outlier_detector_mahalanobis(self, R, ekf_cycle_count, uwb_pose_2d, z):
        x = self.state_transition(self.dt)
        z_hat = self.H_uwb_ctrv(x, uwb_pose_2d)
        delta_z = z - z_hat.reshape(-1, 1)
        H = self.H_jacobian_uwb_ctrv(self.x, uwb_pose_2d)
        S = H @ self.P @ H.T + R
        D_square = delta_z.T @ np.linalg.inv(S) @ delta_z
        df = delta_z.shape[0] # 自由度 2
        alpha = 0.01 # 1.0e-14 # 0.000000000001  # 显著性水平
        critical_value = chi2.ppf(1 - alpha, df)  # 计算临界值
        if np.any(D_square > critical_value) and ekf_cycle_count >= EKFParams.OUTLIER_INIT_CYCLE.value:
            return True
        else:
            return False

    def outlier_detector_residual(self, R, ekf_cycle_count, uwb_pose_2d, z):
        x = self.state_transition(self.dt)
        z_hat = self.H_uwb_ctrv(x, uwb_pose_2d)
        delta_z = np.abs(z - z_hat.reshape(-1, 1))
        if (np.any(delta_z > 37.5 * np.sqrt(np.diag(R).reshape(-1, 1))) and
                ekf_cycle_count >= EKFParams.OUTLIER_INIT_CYCLE.value):
            return True
        else:
            return False

    @staticmethod
    def H_uwb_ctrv(x, pose_ac):
        """
        自定义非线性观测函数 h1 和 h2。
        x: 状态向量 (长度至少为4)
        pose_ac: 接收器姿态 [x_ac, y_ac, psi_ac]
        Returns:
            np.array: 包含两个观测值 [h1, h2]
        """
        # 提取状态变量
        x_k = x[0]
        y_k = x[1]
        psi_k = x[3]

        # 提取接收器姿态
        x_ac_k = pose_ac[0]
        y_ac_k = pose_ac[1]
        psi_ac_k = pose_ac[2]  # 确认索引为2，假设pose_ac = [x_ac, y_ac, psi_ac]

        # 提取辅助信息
        l_v2T = VehicleParams.LENGTH_VEHICLE2TAG.value
        a = UwbBaseline.A1A2_HALF.value
        delta_h = VehicleParams.DELTA_H.value

        # 计算 h1
        term1_h1 = x_k - l_v2T * np.cos(psi_k) - x_ac_k - a * np.sin(psi_ac_k)
        term2_h1 = y_k - l_v2T * np.sin(psi_k) - y_ac_k + a * np.cos(psi_ac_k)
        h1 = np.sqrt(term1_h1 ** 2 + term2_h1 ** 2 + delta_h ** 2)

        # 计算 h2
        term1_h2 = x_k - l_v2T * np.cos(psi_k) - x_ac_k + a * np.sin(psi_ac_k)
        term2_h2 = y_k - l_v2T * np.sin(psi_k) - y_ac_k - a * np.cos(psi_ac_k)
        h2 = np.sqrt(term1_h2 ** 2 + term2_h2 ** 2 + delta_h ** 2)

        return np.array([h1, h2])

    def H_jacobian_uwb_ctrv(self, x, pose_ac):
        """
        计算自定义非线性观测函数 h1 和 h2 的雅可比矩阵 C_k。
        x: 状态向量 (长度至少为4)
        pose_ac: 接收器姿态 [x_ac, y_ac, psi_ac]
        Returns:
            np.array: 2x5 或 2x10 雅可比矩阵
        """
        # 提取状态变量
        x_k = x[0]
        y_k = x[1]
        psi_k = x[3]

        # 提取接收器姿态
        x_ac_k = pose_ac[0]
        y_ac_k = pose_ac[1]
        psi_ac_k = pose_ac[2]  # 确认索引为2，假设pose_ac = [x_ac, y_ac, psi_ac]

        # 提取辅助信息
        l_v2T = VehicleParams.LENGTH_VEHICLE2TAG.value
        a = UwbBaseline.A1A2_HALF.value
        delta_h = VehicleParams.DELTA_H.value

        # 计算 h1 和 h2
        term1_h1 = x_k - l_v2T * np.cos(psi_k) - x_ac_k - a * np.sin(psi_ac_k)
        term2_h1 = y_k - l_v2T * np.sin(psi_k) - y_ac_k + a * np.cos(psi_ac_k)
        h1 = np.sqrt(term1_h1 ** 2 + term2_h1 ** 2 + delta_h ** 2)

        term1_h2 = x_k - l_v2T * np.cos(psi_k) - x_ac_k + a * np.sin(psi_ac_k)
        term2_h2 = y_k - l_v2T * np.sin(psi_k) - y_ac_k - a * np.cos(psi_ac_k)
        h2 = np.sqrt(term1_h2 ** 2 + term2_h2 ** 2 + delta_h ** 2)

        # 防止除以零
        if h1 == 0:
            h1 = 1e-5
        if h2 == 0:
            h2 = 1e-5

        # 计算 h1 的偏导数
        dh1_dx = term1_h1 / h1
        dh1_dy = term2_h1 / h1
        dh1_dpsi = (l_v2T * ((x_k - x_ac_k) * np.sin(psi_k) -
                             (y_k - y_ac_k) * np.cos(psi_k) -
                             a * np.cos(psi_ac_k - psi_k))) / h1

        # 计算 h2 的偏导数
        dh2_dx = term1_h2 / h2
        dh2_dy = term2_h2 / h2
        dh2_dpsi = (l_v2T * ((x_k - x_ac_k) * np.sin(psi_k) -
                             (y_k - y_ac_k) * np.cos(psi_k) +
                             a * np.cos(psi_ac_k - psi_k))) / h2

        # 构建雅可比矩阵 C_k
        C_k = np.zeros((self.dim_z_uwb, len(x)))
        # h1 的偏导数
        C_k[0, 0] = dh1_dx  # ∂h1/∂x
        C_k[0, 1] = dh1_dy  # ∂h1/∂y
        C_k[0, 3] = dh1_dpsi  # ∂h1/∂ψ

        # h2 的偏导数
        C_k[1, 0] = dh2_dx  # ∂h2/∂x
        C_k[1, 1] = dh2_dy  # ∂h2/∂y
        C_k[1, 3] = dh2_dpsi  # ∂h2/∂ψ

        return C_k

    @staticmethod
    def H_lidar(x, l, pose_lidar_mems=None):
        """
        自定义激光雷达（LiDAR）非线性观测函数 h_L。

        观测函数表达式为:
            h_L (x_k) = [
                x_k + (l/2 - l_v2r) * cos(psi_k)- x_m,
                y_k + (l/2 - l_v2r) * sin(psi_k) - y_m,
                psi_k - psi_m
            ]

        参数:
            x (np.array): 状态向量 (长度至少为5)
            l (float): 目标车辆的检测结果中的车辆长度
            pose_lidar_mems (list or np.array): MEMS LiDAR姿态 [x_m, y_m, z_m, psi_m]

        Returns:
            np.array: 包含三个观测值 [h1, h2, h3]
        """
        # 提取状态变量
        x_k = x[0]
        y_k = x[1]
        psi_k = x[3]

        # 提取接收器姿态
        if pose_lidar_mems is None:
            pose_lidar_mems = [0., 0., 0., 0.]
        x_m_k = pose_lidar_mems[0]
        y_m_k = pose_lidar_mems[1]
        psi_m_k = pose_lidar_mems[3]

        # 提取辅助信息
        l_v2r = VehicleParams.LENGTH_VEHICLE2REAR.value

        # 计算观测函数 h_L
        h1 = x_k + (l / 2 - l_v2r) * np.cos(psi_k) - x_m_k   # x_b MEMS LiDAR坐标系下的检测目标坐标
        h2 = y_k + (l / 2 - l_v2r) * np.sin(psi_k) - y_m_k   # y_b
        h3 = psi_k - psi_m_k                                 # psi_b

        return np.array([h1, h2, h3])

    def H_jacobian_lidar(self, x, l):
        """
        计算激光雷达（LiDAR）非线性观测函数 h_L 的雅可比矩阵 C_k。

        雅可比矩阵表达式为:
            C_k = [
                [1, 0, 0, (l_v2r - l/2) * sin(psi_k), 0],
                [0, 1, 0, (l/2 - l_v2r) * cos(psi_k), 0],
                [0, 0, 0, 1, 0]
            ]

        参数:
            x (np.array): 状态向量 (长度至少为5)
            l (float): 目标车辆的检测结果的长度

        Returns:
            np.array: 3xN 雅可比矩阵 (N为状态向量的长度)
        """
        psi_k = x[3]

        # 提取辅助信息
        l_v2r = VehicleParams.LENGTH_VEHICLE2REAR.value

        # 计算常数项
        delta = l / 2 - l_v2r

        # 构建雅可比矩阵 C_k
        C_k = np.zeros((self.dim_z_lidar, len(x)))

        # h1 对状态向量的偏导数
        C_k[0, 0] = 1  # ∂h1/∂x_k
        C_k[0, 3] = - delta * np.sin(psi_k)

        # h2 对状态向量的偏导数
        C_k[1, 1] = 1  # ∂h2/∂y_k
        C_k[1, 3] = delta * np.cos(psi_k)

        # h3 对状态向量的偏导数
        C_k[2, 3] = 1  # ∂h3/∂psi_k

        return C_k

    def predict_update_lidar(self, timestamp, z, l=None, pose_lidar_mems_xyzo=None):
        self.current_timestamp = timestamp
        self.dt = self.current_timestamp - self.last_timestamp
        # EKF预测
        self.predict()
        self.dim_z = self.dim_z_lidar
        self.R = self.R_lidar
        # 进行测量更新
        self.update(
            z,
            HJacobian=self.H_jacobian_lidar, args=l,
            Hx=self.H_lidar, hx_args=(l, pose_lidar_mems_xyzo),
            residual=self.residual
        )
        self.last_timestamp = self.current_timestamp
        self.current_timestamp = None
        self.ekf_cycle_count += 1

    def predict_update_uwb(self, timestamp, z, uwb_pose_2d):
        self.current_timestamp = timestamp
        is_outlier = self.outlier_detector(self.R_uwb, self.ekf_cycle_count, uwb_pose_2d, z)
        if is_outlier:
            return is_outlier
        self.dt = self.current_timestamp - self.last_timestamp
        self.predict()
        self.dim_z = self.dim_z_uwb
        self.R = self.R_uwb
        # 进行测量更新
        self.update(
            z,
            HJacobian=self.H_jacobian_uwb_ctrv, args=(uwb_pose_2d,),
            Hx=self.H_uwb_ctrv, hx_args=(uwb_pose_2d,)
        )
        self.last_timestamp = self.current_timestamp
        self.current_timestamp = None
        self.ekf_cycle_count += 1
        return is_outlier


class CtrvCvBoxEkfLidarUwb(CtrvEkfLidarUwb):
    def __init__(self, dim_x, dim_z_lidar, dim_z_uwb, Q_w, P, R_lidar, R_uwb, dt=1.):
        super(CtrvCvBoxEkfLidarUwb, self).__init__(dim_x=dim_x, dim_z_lidar=dim_z_lidar, dim_z_uwb=dim_z_uwb, Q_w=Q_w,
                                                   P=P, R_lidar=R_lidar, R_uwb=R_uwb, dt=dt)

    def state_transition(self, dt = None):
        """CTRV运动模型的非线性状态转移函数

        :param dt: 时间步长
        :return: 新的状态向量
        """
        x, y, v_mag, yaw, yaw_rate, z, v_z, l, w, h = self.x
        if dt is None:
            dt = self.dt

        if abs(yaw_rate) > 0.0001:
            x_new = x + (v_mag / yaw_rate) * (math.sin(yaw + yaw_rate * dt) - math.sin(yaw))
            y_new = y + (v_mag / yaw_rate) * (-math.cos(yaw + yaw_rate * dt) + math.cos(yaw))
        else:
            # 当yaw_rate接近0时，近似直线运动
            x_new = x + v_mag * math.cos(yaw) * dt
            y_new = y + v_mag * math.sin(yaw) * dt
        v_new = v_mag
        yaw_new = yaw + yaw_rate * dt
        yaw_new = self.normalize_angle(yaw_new)
        yaw_rate_new = yaw_rate
        z_new = z + v_z * dt
        return np.array([x_new, y_new, v_new, yaw_new, yaw_rate_new, z_new, v_z, l, w, h])

    def jacobian_F(self, dt = None):
        """
        计算运动模型的雅可比矩阵 F

        参数:
        :param dt: 时间步长

        返回:
        numpy.ndarray: 雅可比矩阵 F (10x10)
        """
        _, _, v_mag, yaw, yaw_rate, z, _, _, _, _ = self.x.flatten()
        if dt is None:
            dt = self.dt

        # 初始化雅可比矩阵为单位矩阵
        F = self.F

        # 处理转向率不为零的情况
        if abs(yaw_rate) > 1e-4:
            sin_yaw = math.sin(yaw)
            cos_yaw = math.cos(yaw)
            sin_yaw_new = math.sin(yaw + yaw_rate * dt)
            cos_yaw_new = math.cos(yaw + yaw_rate * dt)

            # 偏导数计算
            dpx_dyaw = (v_mag / yaw_rate) * (cos_yaw_new - cos_yaw)
            dpx_dv = (1 / yaw_rate) * (sin_yaw_new - sin_yaw)
            dpx_dyaw_rate = (v_mag / (yaw_rate ** 2)) * (sin_yaw - sin_yaw_new) + (v_mag * dt / yaw_rate) * cos_yaw_new

            dpy_dyaw = (v_mag / yaw_rate) * (sin_yaw_new - sin_yaw)
            dpy_dv = (1 / yaw_rate) * (-cos_yaw_new + cos_yaw)
            dpy_dyaw_rate = (v_mag / (yaw_rate ** 2)) * (-cos_yaw + cos_yaw_new) + (v_mag * dt / yaw_rate) * sin_yaw_new

            dyaw_dyaw_rate = dt
            dz_dvz = dt

            # 填充雅可比矩阵 F
            F[0, 2] = dpx_dv
            F[0, 3] = dpx_dyaw
            F[0, 4] = dpx_dyaw_rate

            F[1, 2] = dpy_dv
            F[1, 3] = dpy_dyaw
            F[1, 4] = dpy_dyaw_rate

            F[3, 4] = dyaw_dyaw_rate
            F[5, 6] = dz_dvz

        else:
            # 处理转向率接近零的情况（直线运动）
            sin_yaw = math.sin(yaw)
            cos_yaw = math.cos(yaw)

            # 位置对速度和偏航的偏导数
            dpx_dv = dt * cos_yaw
            dpx_dyaw = -v_mag * dt * sin_yaw

            dpy_dv = dt * sin_yaw
            dpy_dyaw = v_mag * dt * cos_yaw

            dyaw_dyaw_rate = dt
            dz_dvz = dt

            # 填充雅可比矩阵 F
            F[0, 2] = dpx_dv
            F[0, 3] = dpx_dyaw

            F[1, 2] = dpy_dv
            F[1, 3] = dpy_dyaw

            F[3, 4] = dyaw_dyaw_rate

            F[5, 6] = dz_dvz

        return F

    def set_Q(self, dt = None):
        """
        设置过程噪声协方差矩阵 Q
        """
        if dt is None:
            dt = self.dt
        psi = self.x[3, 0]
        G = np.zeros((self.dim_x, self.Q_w.shape[0]))
        G[0, 0] = 0.5 * dt ** 2 * np.cos(psi)
        G[1, 0] = 0.5 * dt ** 2 * np.sin(psi)
        G[2, 0] = dt
        G[3, 1] = 0.5 * dt ** 2
        G[4, 1] = dt
        G[5, 2] = 0.5 * dt ** 2
        G[6, 2] = dt

        Q = G @ self.Q_w @ G.T
        return Q

    @staticmethod
    def H_lidar(x, l=None, pose_lidar_mems=None):
        """
        自定义激光雷达（LiDAR）非线性观测函数 h_L。

        新观测函数表达式为:
        h_L(x_k) = [
            x_k + (l_k/2 - l_v2r) * cos(ψ_k) - x_m_k,
            y_k + (l_k/2 - l_v2r) * sin(ψ_k) - y_m_k,
            z_k - z_m_k,
            ψ_k - ψ_m_k,
            l_k,
            w_k,
            h_k
        ]

        参数:
            x (np.array): 状态向量 [x, y, v, ψ, ψ̇, z, v_z, l, w, h]
            l (float): 目标车辆的检测结果中的车辆长度
            pose_lidar_mems (list or np.array): MEMS LiDAR姿态 [x_m, y_m, z_m, psi_m]

        Returns:
            np.array: 包含七个观测值 [h1, h2, h3, h4, h5, h6, h7]
        """

        # 提取状态变量
        x_k, y_k, _, psi_k, _, z_k, _, l_k, w_k, h_k = x
        if l is not None:
            l_k = np.atleast_1d(l).ravel()

        # 提取MEMS LiDAR姿态
        if pose_lidar_mems is None:
            pose_lidar_mems = [0., 0., 0., 0.]
        x_m_k = pose_lidar_mems[0]
        y_m_k = pose_lidar_mems[1]
        z_m_k = pose_lidar_mems[2]
        psi_m_k = pose_lidar_mems[3]

        # 提取辅助信息
        l_v2r = VehicleParams.LENGTH_VEHICLE2REAR.value

        # 计算观测函数 h_L
        h1 = x_k + (l_k / 2 - l_v2r) * np.cos(psi_k) - x_m_k # x_b MEMS LiDAR坐标系下的检测目标坐标
        h2 = y_k + (l_k / 2 - l_v2r) * np.sin(psi_k) - y_m_k # y_b
        h3 = z_k - z_m_k                                     # z_b
        h4 = psi_k - psi_m_k                                 # ψ_b
        h5 = l_k
        h6 = w_k
        h7 = h_k

        return np.array([h1, h2, h3, h4, h5, h6, h7])

    def H_jacobian_lidar(self, x, l=None):
        """
        计算激光雷达（LiDAR）非线性观测函数 h_L 的雅可比矩阵 C_k。

        新雅可比矩阵表达式为:
        C_L,k = [
            [1, 0, 0, (l_v2r-l/2)*sin(ψ_k), 0, 0, 0, 1/2*cos(ψ_k), 0, 0],
            [0, 1, 0, (l/2-l_v2r)*cos(ψ_k), 0, 0, 0, 1/2*sin(ψ_k), 0, 0],
            [0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 1]
        ]

        参数:
            x (np.array): 状态向量 [x, y, v, ψ, ψ̇, z, v_z, l, w, h]
            l (float): 目标车辆的检测结果的长度

        Returns:
            np.array: 7x10 雅可比矩阵
        """
        # 提取状态变量
        psi_k = x[3]  # ψ
        l_k = x[7]  # l
        if l is not None:
            l_k = np.atleast_1d(l).ravel()

        # 提取辅助信息
        l_v2r = VehicleParams.LENGTH_VEHICLE2REAR.value

        # 构建雅可比矩阵 C_k (7x10)
        C_k = np.zeros((self.dim_z_lidar, len(x)))

        # h1 对状态向量的偏导数
        C_k[0, 0] = 1  # ∂h1/∂x_k
        C_k[0, 3] = (l_v2r - l_k / 2) * np.sin(psi_k)  # ∂h1/∂ψ_k
        C_k[0, 7] = 0.5 * np.cos(psi_k)  # ∂h1/∂l_k

        # h2 对状态向量的偏导数
        C_k[1, 1] = 1  # ∂h2/∂y_k
        C_k[1, 3] = (l_k / 2 - l_v2r) * np.cos(psi_k)  # ∂h2/∂ψ_k
        C_k[1, 7] = 0.5 * np.sin(psi_k)  # ∂h2/∂l_k

        # h3 对状态向量的偏导数
        C_k[2, 5] = 1  # ∂h3/∂z_k
        # h4 对状态向量的偏导数
        C_k[3, 3] = 1  # ∂h4/∂ψ_k
        # h5 对状态向量的偏导数
        C_k[4, 7] = 1  # ∂h5/∂l_k
        # h6 对状态向量的偏导数
        C_k[5, 8] = 1  # ∂h6/∂w_k
        # h7 对状态向量的偏导数
        C_k[6, 9] = 1  # ∂h7/∂h_k

        return C_k

    def residual(self, z, hx):
        y = z - hx                                  # x, y, z, psi, l, w, h
        y[3, 0] = self.normalize_angle(y[3, 0])     # FIXME: 如果psi下标索引变动，需要修改此处
        return y

    def init_state_with_uwb(self, posetxyyaw_d1d2):
        initial_state = super().init_state_with_uwb(posetxyyaw_d1d2)
        initial_state[5] = -VehicleParams.HEIGHT_MEMS_LIDAR2GROUND.value # 初始z
        initial_state[6] = 0.0  # 初始v_z
        initial_state[7] = VehicleParams.LENGTH.value  # 初始l
        initial_state[8] = VehicleParams.WIDTH.value  # 初始w
        initial_state[9] = VehicleParams.HEIGHT.value  # 初始h
        return initial_state

    def init_state_with_lidar(self, bbox_txyzolwhs):
        initial_state = super().init_state_with_lidar(bbox_txyzolwhs)
        initial_state[5] = bbox_txyzolwhs[3] # 初始z
        initial_state[6] = 0.0  # 初始v_z
        initial_state[7] = bbox_txyzolwhs[5] # 初始l
        initial_state[8] = bbox_txyzolwhs[6] # 初始w
        initial_state[9] = bbox_txyzolwhs[7] # 初始h
        return initial_state

    def compute_innovation_matrix(self):
        """ compute the innovation matrix for association with mahalonobis distance
        """
        return np.matmul(np.matmul(self.H, self.P), self.H.T) + self.R

def process_loaders(uwb_loader, pose_loader, timestamp_bbox_np):
    """
    合并并处理 UWB、Pose 和边界框数据。
    """

    # 定义标签化生成器

    def tagged_uwb_and_pose_loader(uwb_loader, pose_loader):
        for step, (uwb_d, uwb_pose) in enumerate(zip(uwb_loader, pose_loader)):
            assert len(uwb_d) == 1 and len(uwb_pose) == 1
            uwb_d = uwb_d[0]
            uwb_pose = uwb_pose[0]
            assert uwb_d['timestamp_s'] == uwb_pose['timestamp_s']
            uwb_d.update(uwb_pose)
            yield (uwb_d['timestamp_s'], SensorType.UWB_WITH_POSE, uwb_d)

    def tagged_bbox_loader(bbox_np):
        for row in bbox_np:
            timestamp = row[0]
            yield (timestamp, SensorType.LIDAR, row)

    # 创建带标签的迭代器
    uwb_and_pose_iter = tagged_uwb_and_pose_loader(uwb_loader, pose_loader)
    bbox_iter = tagged_bbox_loader(timestamp_bbox_np)

    # 使用 heapq.merge 按时间戳合并所有迭代器
    merged_iter = heapq.merge(uwb_and_pose_iter, bbox_iter)
    return merged_iter


def main_():
    global timestamp_all, \
        px, py, vx, vy, v, psi, \
        gpx, gpy, gvx, gvy, \
        bix, biy, tx, ty, \
        lidar_measurements_list
    # 预分配用于保存结果
    timestamp_all = []
    px = []
    py = []
    vx = []
    vy = []
    v = []
    psi = []

    gpx = []
    gpy = []
    gvx = []
    gvy = []
    bix = []
    biy = []
    tx = []
    ty = []

    lidar_measurements_list = []

    is_outlier = []

    current_dir = os.path.dirname(os.path.abspath(__file__))  # 获取当前Python文件的目录

    # 读取UWB基站位姿
    pose_file = os.path.join(current_dir, '../../datasets/uwb/pose_uwb_in_velodyne0_kiss_icp_at_uwb_anchors.xlsx')
    pose_loader = PoseLoader(pose_file, batch_size=1)
    print(f"UWB基站位姿加载完成，共有 {len(pose_loader)} 条记录")

    # 读取UWB观测数据
    uwb_file = os.path.join(current_dir, '../../datasets/uwb/uwb_distances.xlsx')
    anchors_position = [VehicleParams.ANCHOR1_XYZ.value, VehicleParams.ANCHOR2_XYZ.value]  # UWB基站/锚点位置
    uwb_loader = UwbLoader(uwb_file, anchors_position, batch_size=1)
    print("UWB观测数据加载完成，共有 {} 条记录".format(len(uwb_loader)))

    timestamp_bbox, target_ids = load_lidar_with_timestamp()
    timestamp_bbox_np = dict2np(timestamp_bbox)
    print("激光雷达数据加载完成，共有 {} 条记录".format(len(timestamp_bbox_np)))

    current_time = 0.
    # 1593681371.257934189
    start_time = 1593681370.855861162  # 1593681370.459983395 # FIXME：自动处理这个问题

    merged_iter = process_loaders(uwb_loader, pose_loader, timestamp_bbox_np)
    while current_time < start_time:
        current_time, _, _ = next(merged_iter)

    # 初始化EKF
    ekf = CtrvEkfLidarUwb(dim_x=MotionModel.DIM_X_CTRV.value, dim_z_lidar=len(MotionModel.R_LIDAR_CTRV.value),
                          dim_z_uwb=len(MotionModel.R_UWB.value), Q_w=np.diag(MotionModel.QW_CTRV.value),
                          P=np.array(MotionModel.P_CTRV.value), R_lidar=np.diag(MotionModel.R_LIDAR_CTRV.value),
                          R_uwb=np.diag(MotionModel.R_UWB.value), dt=0.05)
    ekf.init_states(merged_iter)

    for timestamp, source, data in merged_iter:
        if source == SensorType.UWB_WITH_POSE:
            # 处理 UWB 和 Pose 数据
            uwb_with_pose_data = data
            uwb_pose_2d = uwb_with_pose_data['position'][:2] + (uwb_with_pose_data['yaw'],)
            # 提取测距数据
            distances = uwb_with_pose_data['distances']
            z = np.array(distances).reshape(-1, 1)

            # 提取真值
            g_x = 0  # uwb_with_pose_data['true_x']
            g_y = 0  # uwb_with_pose_data['true_y']
            g_v_x = 0  # uwb_with_pose_data['true_vx']
            g_v_y = 0  # uwb_with_pose_data['true_vy']

            bi_x, bi_y = get_global_xy(z[0], z[1], uwb_pose_2d, VehicleParams.DELTA_H.value,
                                       UwbBaseline.A1A2_HALF.value)
            bix.append(bi_x.item())
            biy.append(bi_y.item())
            # moving = np.sqrt((bi_x-ekf.x[0,0])**2 +
            #                  (bi_y-ekf.x[1,0])**2)
            # if moving > aux_info['v_max'] * dt:
            #     continue

            is_outlier.append(ekf.predict_update_uwb(timestamp, z, uwb_pose_2d))
            if is_outlier[-1]:
                continue
            # 平移为UWB Tag在全局坐标系下的位置
            x_T_k = ekf.x[0, 0] - VehicleParams.LENGTH_VEHICLE2TAG.value * np.cos(ekf.x[3, 0])
            y_T_k = ekf.x[1, 0] - VehicleParams.LENGTH_VEHICLE2TAG.value * np.sin(ekf.x[3, 0])

            # 保存状态
            measurements = z.flatten().tolist()
            save_states(timestamp, ekf.x.ravel().tolist(), g_x, g_y, g_v_x, g_v_y, x_T_k, y_T_k)
            # print(f"处理自带 Pose 的 UWB 数据: 时间戳={uwb_with_pose_data['timestamp_s']}, 数据={uwb_with_pose_data}")

        elif source == SensorType.LIDAR:
            # 处理边界框数据
            bbox_txyzolwhs = data
            z = np.array(bbox_txyzolwhs[[1, 2, 4]]).reshape(-1, 1)

            # 提取真值
            g_x = 0  # bbox_txyzolwhs['true_x']
            g_y = 0  # bbox_txyzolwhs['true_y']
            g_v_x = 0  # bbox_txyzolwhs['true_vx']
            g_v_y = 0  # bbox_txyzolwhs['true_vy']

            # 计算时间差
            ekf.predict_update_lidar(timestamp, z, bbox_txyzolwhs[5], None) # FIXME：补全[0., 0., 0., 0.]占位符
            # 平移为UWB Tag在全局坐标系下的位置
            x_T_k = ekf.x[0, 0] - VehicleParams.LENGTH_VEHICLE2TAG.value * np.cos(ekf.x[3, 0])
            y_T_k = ekf.x[1, 0] - VehicleParams.LENGTH_VEHICLE2TAG.value * np.sin(ekf.x[3, 0])

            # 保存状态
            measurements = z.flatten().tolist()[0:2]
            save_states(timestamp, ekf.x.ravel().tolist(), g_x, g_y, g_v_x, g_v_y, x_T_k, y_T_k)
            lidar_measurements_list.append(bbox_txyzolwhs)
            # print(f"处理边界框数据: 时间戳={bbox_timestamp}, 数据={bbox_row}")
        else:
            raise ValueError("未定义的数据来源。")

    # 计算RMSE
    print("RMSE:")
    print("Position X:", rmse(np.array(px), np.array(gpx)))
    print("Position Y:", rmse(np.array(py), np.array(gpy)))
    print("Velocity X:", rmse(np.array(vx), np.array(gvx)))
    print("Velocity Y:", rmse(np.array(vy), np.array(gvy)))

    # 将结果写入输出文件
    stack = [px, py, vx, vy, gpx, gpy, gvx, gvy, tx, ty]
    stack = np.array(stack).T
    output_file = os.path.join(current_dir, '../../datasets/uwb/output_uwb.csv')
    np.savetxt(output_file, stack, delimiter=',',
               header='px,py,vx,vy,gpx,gpy,gvx,gvy,tx,ty', comments='', fmt='%.6f')
    print("结果已保存至:", output_file)

    lidar_measurements_list = np.array(lidar_measurements_list)
    draw_result(is_outlier, target_ids, timestamp_bbox)


def main():
    global timestamp_all, \
        px, py, vx, vy, v, psi, pz, vz, l, w, h, \
        gpx, gpy, gvx, gvy, \
        bix, biy, tx, ty, \
        lidar_measurements_list
    # 预分配用于保存结果
    timestamp_all = []
    px = []
    py = []
    vx = []
    vy = []
    v = []
    psi = []
    pz = []
    vz = []
    l = []
    w = []
    h = []

    gpx = []
    gpy = []
    gvx = []
    gvy = []
    bix = []
    biy = []
    tx = []
    ty = []

    lidar_measurements_list = []

    is_outlier = []

    current_dir = os.path.dirname(os.path.abspath(__file__))  # 获取当前Python文件的目录

    # 读取UWB基站位姿
    pose_file = os.path.join(current_dir, '../../datasets/uwb/pose_uwb_in_velodyne0_kiss_icp_at_uwb_anchors.xlsx')
    pose_loader = PoseLoader(pose_file, batch_size=1)
    print(f"UWB基站位姿加载完成，共有 {len(pose_loader)} 条记录")

    # 读取UWB观测数据
    uwb_file = os.path.join(current_dir, '../../datasets/uwb/uwb_distances.xlsx')
    anchors_position = [VehicleParams.ANCHOR1_XYZ.value, VehicleParams.ANCHOR2_XYZ.value]  # UWB基站/锚点位置
    uwb_loader = UwbLoader(uwb_file, anchors_position, batch_size=1)
    print("UWB观测数据加载完成，共有 {} 条记录".format(len(uwb_loader)))

    timestamp_bbox, target_ids = load_lidar_with_timestamp()
    timestamp_bbox_np = dict2np(timestamp_bbox)
    print("激光雷达数据加载完成，共有 {} 条记录".format(len(timestamp_bbox_np)))

    # 1593681371.257934189
    start_time = 1593681370.855861162  # 1593681370.459983395 # FIXME：自动处理这个问题

    merged_iter = process_loaders(uwb_loader, pose_loader, timestamp_bbox_np)
    for current_time, _, _ in merged_iter:
        if current_time >= start_time:
            break

    # 初始化EKF
    ekf = CtrvCvBoxEkfLidarUwb(dim_x=MotionModel.DIM_X_CTRV_ZCV_3DBBOX.value,
                               dim_z_lidar=len(MotionModel.R_LIDAR_CTRV_3DBBOX.value),
                               dim_z_uwb=len(MotionModel.R_UWB.value), Q_w=np.diag(MotionModel.QW_CTRV_ZCV.value),
                               P=np.array(MotionModel.P_CTRV_ZCV_3DBBOX.value),
                               R_lidar=np.diag(MotionModel.R_LIDAR_CTRV_3DBBOX.value),
                               R_uwb=np.diag(MotionModel.R_UWB.value), dt=0.05)
    ekf.init_states(merged_iter)

    for timestamp, source, data in merged_iter:
        if source == SensorType.UWB_WITH_POSE:
            # 处理 UWB 和 Pose 数据
            uwb_with_pose_data = data
            uwb_pose_2d = list(uwb_with_pose_data['position'][:2]) + [uwb_with_pose_data['yaw']]

            # 提取测距数据
            distances = uwb_with_pose_data['distances']
            z = np.array(distances).reshape(-1, 1)

            # 提取真值
            g_x = 0  # uwb_with_pose_data['true_x']
            g_y = 0  # uwb_with_pose_data['true_y']
            g_v_x = 0  # uwb_with_pose_data['true_vx']
            g_v_y = 0  # uwb_with_pose_data['true_vy']

            bi_x, bi_y = get_global_xy(z[0], z[1], uwb_pose_2d, VehicleParams.DELTA_H.value,
                                           UwbBaseline.A1A2_HALF.value)
            bix.append(bi_x.item())
            biy.append(bi_y.item())
            # moving = np.sqrt((bi_x-ekf.x[0,0])**2 +
            #                  (bi_y-ekf.x[1,0])**2)
            # if moving > aux_info['v_max'] * dt:
            #     continue

            start = time.perf_counter()
            is_outlier.append(ekf.predict_update_uwb(timestamp, z, uwb_pose_2d))
            end = time.perf_counter()
            print(f"UWB运行时间: {timestamp:.9f} {end - start:.9f} 秒")
            if is_outlier[-1]:
                continue
            # 平移为UWB Tag在全局坐标系下的位置
            x_T_k = ekf.x[0, 0] - VehicleParams.LENGTH_VEHICLE2TAG.value * np.cos(ekf.x[3, 0])
            y_T_k = ekf.x[1, 0] - VehicleParams.LENGTH_VEHICLE2TAG.value * np.sin(ekf.x[3, 0])

            # 保存状态
            measurements = z.flatten().tolist()
            save_states_ctrv_zcv_3dbbox(timestamp, ekf.x.ravel().tolist(), g_x, g_y, g_v_x, g_v_y, x_T_k, y_T_k)
            # print(f"处理自带 Pose 的 UWB 数据: 时间戳={uwb_with_pose_data['timestamp_s']}, 数据={uwb_with_pose_data}")

        elif source == SensorType.LIDAR:
            # 处理边界框数据
            bbox_txyzolwhs = data
            z = np.array(bbox_txyzolwhs[1:8]).reshape(-1, 1)

            # 提取真值
            g_x = 0  # bbox_txyzolwhs['true_x']
            g_y = 0  # bbox_txyzolwhs['true_y']
            g_v_x = 0  # bbox_txyzolwhs['true_vx']
            g_v_y = 0  # bbox_txyzolwhs['true_vy']

            # 计算时间差
            start = time.perf_counter()
            ekf.predict_update_lidar(timestamp, z, None, None) # FIXME：补全[0., 0., 0., 0.]占位符
            end = time.perf_counter()
            print(f"LIDAR运行时间: {timestamp:.9f} {end - start:.9f} 秒")
            # 平移为UWB Tag在全局坐标系下的位置
            x_T_k = ekf.x[0, 0] - VehicleParams.LENGTH_VEHICLE2TAG.value * np.cos(ekf.x[3, 0])
            y_T_k = ekf.x[1, 0] - VehicleParams.LENGTH_VEHICLE2TAG.value * np.sin(ekf.x[3, 0])

            # 保存状态
            measurements = z.flatten().tolist()[0:2]
            save_states_ctrv_zcv_3dbbox(timestamp, ekf.x.ravel().tolist(), g_x, g_y, g_v_x, g_v_y, x_T_k, y_T_k)
            lidar_measurements_list.append(bbox_txyzolwhs)
            # print(f"处理边界框数据: 时间戳={bbox_timestamp}, 数据={bbox_row}")
        else:
            raise ValueError("未定义的数据来源。")

    # 计算RMSE
    print("RMSE:")
    print("Position X:", rmse(np.array(px), np.array(gpx)))
    print("Position Y:", rmse(np.array(py), np.array(gpy)))
    print("Velocity X:", rmse(np.array(vx), np.array(gvx)))
    print("Velocity Y:", rmse(np.array(vy), np.array(gvy)))

    # 将结果写入输出文件
    stack = [px, py, vx, vy, gpx, gpy, gvx, gvy, tx, ty]
    stack = np.array(stack).T
    output_file = os.path.join(current_dir, '../../datasets/uwb/output_uwb.csv')
    np.savetxt(output_file, stack, delimiter=',',
               header='px,py,vx,vy,gpx,gpy,gvx,gvy,tx,ty', comments='', fmt='%.6f')
    print("结果已保存至:", output_file)

    lidar_measurements_list = np.array(lidar_measurements_list)
    # draw_result(is_outlier, target_ids, timestamp_bbox)
    draw_result_ctrv_zcv_3dbbox(is_outlier, target_ids, timestamp_bbox)


def save_states(timestamp, ss, gpx_val, gpy_val, gvx_val, gvy_val, t_x, t_y):
    timestamp_all.append(timestamp)
    px.append(ss[0])
    py.append(ss[1])
    vx.append(np.cos(ss[3]) * ss[2])
    vy.append(np.sin(ss[3]) * ss[2])
    v.append(ss[2])
    psi.append(ss[3])

    gpx.append(gpx_val)
    gpy.append(gpy_val)
    gvx.append(gvx_val)
    gvy.append(gvy_val)
    tx.append(t_x)
    ty.append(t_y)


def save_states_ctrv_zcv_3dbbox(timestamp, ss, gpx_val, gpy_val, gvx_val, gvy_val, t_x, t_y):
    timestamp_all.append(timestamp)
    px.append(ss[0])
    py.append(ss[1])
    vx.append(np.cos(ss[3]) * ss[2])
    vy.append(np.sin(ss[3]) * ss[2])
    v.append(ss[2])
    psi.append(ss[3])
    pz.append(ss[5])
    vz.append(ss[6])
    l.append(ss[7])
    w.append(ss[8])
    h.append(ss[9])

    gpx.append(gpx_val)
    gpy.append(gpy_val)
    gvx.append(gvx_val)
    gvy.append(gvy_val)
    tx.append(t_x)
    ty.append(t_y)


def draw_result(is_outlier, target_ids, timestamp_bbox):
    global bix, biy
    # 绘图部分
    plt.figure(figsize=(8.27, 4))
    plt.plot(gpx, gpy, label='Ground Truth', color='g')
    plt.plot(bix, biy, label='Bilateration', color='b')
    bix = np.array(bix)
    biy = np.array(biy)
    is_outlier = np.array(is_outlier)
    plt.scatter(bix[is_outlier], biy[is_outlier], label='Eliminated', color='r', facecolors='none', marker='D')

    # 定义颜色映射，以区分不同的目标
    # 使用一个足够大的颜色映射以应对多个ID
    cmap = plt.cm.get_cmap('tab20', len(target_ids))
    for idx, id_ in enumerate(target_ids):
        traj = timestamp_bbox[id_]
        if traj:  # 确保该ID有轨迹数据
            traj = np.array(traj)
            plt.plot(traj[:, 1], traj[:, 2], marker='.', color=cmap(idx), label=f'ID {id_}')

    plt.plot(px, py, label='EKF', color='r')
    plt.plot(tx, ty, label='EKF UWB Tag', color='c')
    plt.legend(ncol=3)
    plt.xlabel('$x$ (m)')
    plt.ylabel('$y$ (m)')
    plt.title('Extended Kalman Filter Tracking Trajectory')
    plt.grid(True)
    plt.axis('equal')
    plt.tight_layout()
    plt.tick_params(direction='in')

    fig, (ax_rad, ax_tri) = plt.subplots(2, 1, figsize=(8.27, 8))
    ax_rad.plot(timestamp_all, psi, label='EKF Yaw')
    ax_rad.plot(timestamp_all, np.unwrap(psi), label='Unwrapped Yaw')
    ax_rad.legend()
    ax_rad.set_xlabel('Time (s)')
    ax_rad.set_ylabel('Yaw (rad)')
    ax_rad.set_title('(a) EKF Yaw')
    ax_rad.grid(True)
    ax_rad.tick_params(direction='in')
    y_ticks = np.arange(-1.5 * np.pi, 1.5 * np.pi, 0.5 * np.pi)
    ax_rad.set_yticks(y_ticks)
    ax_rad.set_yticklabels([f'{int(y / np.pi)}π' if y % np.pi == 0 else f'{y / np.pi:.1f}π' for y in y_ticks])

    ax_tri.plot(timestamp_all, np.cos(psi), label='EKF cos(Yaw)')
    ax_tri.plot(timestamp_all, np.sin(psi), label='EKF sin(Yaw)')
    ax_tri.legend()
    ax_tri.set_xlabel('Time (s)')
    ax_tri.set_ylabel('Amplitude')
    ax_tri.set_title('(b) Trigonometric Yaw')
    ax_tri.grid(True)
    ax_tri.tick_params(direction='in')

    fig.tight_layout()
    plt.figure(figsize=(8.27, 4))
    plt.plot(timestamp_all, v, label='EKF $v$', color='g')
    plt.legend()
    plt.xlabel('Time (s)')
    plt.ylabel('$v$ (m/s)')
    plt.title('EKF $v$')
    plt.grid(True)
    plt.tight_layout()
    plt.tick_params(direction='in')
    plt.show()


def draw_result_ctrv_zcv_3dbbox(is_outlier, target_ids, timestamp_bbox):
    global bix, biy
    # 绘图部分
    plt.figure(figsize=(8.27, 4))
    plt.plot(gpx, gpy, label='Ground Truth', color='g')
    plt.plot(bix, biy, label='Bilateration', color='b')
    bix = np.array(bix)
    biy = np.array(biy)
    is_outlier = np.array(is_outlier)
    plt.scatter(bix[is_outlier], biy[is_outlier], label='Eliminated', color='r', facecolors='none', marker='D')

    # 定义颜色映射，以区分不同的目标
    # 使用一个足够大的颜色映射以应对多个ID
    cmap = plt.cm.get_cmap('tab20', len(target_ids))
    for idx, id_ in enumerate(target_ids):
        traj = timestamp_bbox[id_]
        if traj:  # 确保该ID有轨迹数据
            traj = np.array(traj)
            plt.plot(traj[:, 1], traj[:, 2], marker='.', color=cmap(idx), label=f'ID {id_}')

    plt.plot(px, py, label='EKF', color='r')
    plt.plot(tx, ty, label='EKF UWB Tag', color='c')
    plt.legend(ncol=3)
    plt.xlabel('$x$ (m)')
    plt.ylabel('$y$ (m)')
    plt.title('Extended Kalman Filter Tracking Trajectory')
    plt.grid(True)
    plt.axis('equal')
    plt.tight_layout()
    plt.tick_params(direction='in')

    fig, (ax_rad, ax_tri) = plt.subplots(2, 1, figsize=(8.27, 8))
    ax_rad.plot(timestamp_all, psi, label='EKF Yaw')
    ax_rad.plot(timestamp_all, np.unwrap(psi), label='Unwrapped Yaw')
    ax_rad.legend()
    ax_rad.set_xlabel('Time (s)')
    ax_rad.set_ylabel('Yaw (rad)')
    ax_rad.set_title('(a) EKF Yaw')
    ax_rad.grid(True)
    ax_rad.tick_params(direction='in')
    y_ticks = np.arange(-1.5 * np.pi, 1.5 * np.pi, 0.5 * np.pi)
    ax_rad.set_yticks(y_ticks)
    ax_rad.set_yticklabels([f'{int(y / np.pi)}π' if y % np.pi == 0 else f'{y / np.pi:.1f}π' for y in y_ticks])

    ax_tri.plot(timestamp_all, np.cos(psi), label='EKF cos(Yaw)')
    ax_tri.plot(timestamp_all, np.sin(psi), label='EKF sin(Yaw)')
    ax_tri.legend()
    ax_tri.set_xlabel('Time (s)')
    ax_tri.set_ylabel('Amplitude')
    ax_tri.set_title('(b) Trigonometric Yaw')
    ax_tri.grid(True)
    ax_tri.tick_params(direction='in')
    fig.tight_layout()

    fig2, (ax_v, ax_psi, ax_z, ax_vz) = plt.subplots(4, 1, figsize=(8.27, 8))

    # plt.figure(figsize=(8.27, 4))
    ax_v.plot(timestamp_all, v, label='EKF $v$', color=cmap(2))
    ax_v.legend()
    ax_v.set_xlabel('Time (s)')
    ax_v.set_ylabel('$v$ (m/s)')
    ax_v.set_title('EKF $v$')
    ax_v.grid(True)
    # plt.tight_layout()
    ax_v.tick_params(direction='in')

    ax_psi.plot(timestamp_all, psi, label='EKF $\psi$', color=cmap(3))
    ax_psi.legend()
    ax_psi.set_xlabel('Time (s)')
    ax_psi.set_ylabel('$\psi$ (rad/s)')
    ax_psi.set_title('EKF $\psi$')
    ax_psi.grid(True)
    ax_psi.tick_params(direction='in')

    # plt.figure(figsize=(8.27, 4))
    ax_z.plot(timestamp_all, pz, label='EKF $p_z$', color=cmap(4))
    ax_z.legend()
    ax_z.set_xlabel('Time (s)')
    ax_z.set_ylabel('$p_z$ (m)')
    ax_z.set_title('EKF $p_z$')
    ax_z.grid(True)
    # plt.tight_layout()
    ax_z.tick_params(direction='in')

    ax_vz.plot(timestamp_all, vz, label='EKF $v_z$', color=cmap(5))
    ax_vz.legend()
    ax_vz.set_xlabel('Time (s)')
    ax_vz.set_ylabel('$v_z$ (m/s)')
    ax_vz.set_title('EKF $v_z$')
    ax_vz.grid(True)
    ax_vz.tick_params(direction='in')

    fig2.tight_layout()

    fig3, (ax_l, ax_w, ax_h) = plt.subplots(3, 1, figsize=(8.27, 8))

    ax_l.plot(timestamp_all, l, label='EKF $l$', color=cmap(6))
    ax_l.legend()
    ax_l.set_xlabel('Time (s)')
    ax_l.set_ylabel('$l$ (m)')
    ax_l.set_title('EKF $l$')
    ax_l.grid(True)
    ax_l.tick_params(direction='in')

    ax_w.plot(timestamp_all, w, label='EKF $w$', color=cmap(7))
    ax_w.legend()
    ax_w.set_xlabel('Time (s)')
    ax_w.set_ylabel('$w$ (m)')
    ax_w.set_title('EKF $w$')
    ax_w.grid(True)
    ax_w.tick_params(direction='in')

    ax_h.plot(timestamp_all, h, label='EKF $h$', color=cmap(8))
    ax_h.legend()
    ax_h.set_xlabel('Time (s)')
    ax_h.set_ylabel('$h$ (m)')
    ax_h.set_title('EKF $h$')
    ax_h.grid(True)
    ax_h.tick_params(direction='in')

    fig3.tight_layout()

    plt.show()


# 计算RMSE函数
def rmse(estimates, actual):
    return np.sqrt(np.mean((estimates - actual) ** 2))


if __name__ == "__main__":
    main()
