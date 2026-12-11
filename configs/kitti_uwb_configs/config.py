from enum import Enum
import numpy as np


class SensorType(Enum):
    UWB_WITH_POSE = 'uwb_with_pose'
    UWB = 'uwb'
    LIDAR = 'lidar'


class UwbBaseline(Enum):
    A1A2_HALF = 0.475 # A1、A2基站之间的距离的一半


class VehicleParams(Enum):
    ANCHOR1_XYZ = (0.0, -UwbBaseline.A1A2_HALF.value, 0.0) # UWB基站/锚点位置
    ANCHOR2_XYZ = (0.0, UwbBaseline.A1A2_HALF.value, 0.0)

    LENGTH = 4.631              # 领航车辆长度
    WIDTH = 1.789               # 领航车辆宽度
    HEIGHT = 1.495              # 领航车辆高度
    LENGTH_VEHICLE2TAG = 0.78855    # 领航车辆车辆坐标系到UWB标签坐标系在x轴上的距离
    LENGTH_VEHICLE2REAR = 0.96778   # 领航车辆车辆坐标系到车辆尾部在x轴上的距离
    LENGTH_TAG2REAR = 0.17923       # 领航车辆UWB标签坐标系到车辆尾部在x轴上的距离
    DELTA_H = 0.42213               # UWB基站/锚点坐标系与UWB标签坐标系的高度差（忽略路面引起的该值的波动）

    HEIGHT_MEMS_LIDAR2GROUND = 0.6578 # MEMS LiDAR坐标系距离地面的高度，单位m



class MotionModel(Enum):
    LIDAR_KF = 'kf'
    UWB_EKF = 'ekf'

    # STD_UWB_D1 = 0.03727 # UWB d1距离观测噪声标准差，σ_d1 m
    # STD_UWB_D2 = 0.03621 # UWB d2距离观测噪声标准差，σ_d2 m
    # STD_LIDAR_3DBBOX_X = 0.1469 # LiDAR 3D目标检测x坐标观测噪声标准差，σ_x m
    # STD_LIDAR_3DBBOX_Y = 0.0646 # LiDAR 3D目标检测y坐标观测噪声标准差，σ_y m
    # STD_LIDAR_3DBBOX_Z = 0.0428 # LiDAR 3D目标检测z坐标观测噪声标准差，σ_z m
    # STD_LIDAR_3DBBOX_O = 0.2593 # LiDAR 3D目标检测航向角yaw/omega观测噪声标准差，σ_yaw rad
    # STD_LIDAR_3DBBOX_L = 0.2095 # LiDAR 3D目标检测长l观测噪声标准差，σ_l m
    # STD_LIDAR_3DBBOX_W = 0.0470 # LiDAR 3D目标检测宽w观测噪声标准差，σ_w m
    # STD_LIDAR_3DBBOX_H = 0.0398 # LiDAR 3D目标检测高h观测噪声标准差，σ_h m
    # STD_LIDAR_3DBBOX_SCORE = 0.1041 # LiDAR 3D目标检测评分score观测噪声标准差，σ_score 1

    R_UWB = (0.03727**2, 0.03621**2)                    # UWB观测噪声协方差矩阵对角线，分别为σ_d1^2, σ_d2^2
    R_LIDAR_CTRV = (0.1469 ** 2, 0.0646 ** 2, 0.2593 ** 2)    # LiDAR 3D目标检测观测噪声协方差矩阵对角线，分别为σ_x^2, σ_y^2, σ_yaw^2
    # LiDAR 3D目标检测观测噪声协方差矩阵对角线，分别为σ_x^2, σ_y^2, σ_yaw^2, σ_l^2, σ_w^2, σ_h^2
    R_LIDAR_CTRV_3DBBOX = (0.1469**2, 0.0646**2, 0.0428**2, 0.2593**2, 0.2095**2, 0.0470**2, 0.0398**2)


    # STD_CTRV_NOISE_A = 0.24797 * 10 # 2.0 # 过程噪声标准差 for acceleration, m/s^2
    # STD_CTRV_NOISE_YAW_DD = 0.19911 * 10 # 0.3 # 过程噪声标准差 for yaw acceleration, rad/s^2

    QW_CTRV = ((0.24797 * 10)**2, (0.19911 * 10)**2) # CTRV 过程噪声协方差矩阵对角线，分别为σ_a^2, σ_yaw_dd^2
    # CTRV_ZCV过程噪声协方差矩阵对角线，分别为σ_a^2, σ_yaw_dd^2, σ_az^2
    QW_CTRV_ZCV = ((0.24797 * 3) ** 2, (0.19911 * 3) ** 2, 0.1 ** 2)
    QW_CTRV_ZCV_UWB = ((0.24797 * 10) ** 2, (0.19911 * 10) ** 2, 0.1 ** 2)

    DIM_X_CTRV = 5 # CTRV状态向量（x）维度
    DIM_X_CTRV_ZCV_3DBBOX = 10 # CTRV_ZCV_3DBBOX状态向量维度

    P_CTRV = tuple((np.eye(5) * 0.1).tolist()) # initial state covariance
    P_CTRV_ZCV_3DBBOX = tuple((np.eye(10) * 0.1).tolist()) # initial state covariance


class EKFParams(Enum):
    INIT_VEL = 0.001 # 初始速度
    OUTLIER_INIT_CYCLE = 10 # EKF正常运行该周期后,才进行异常值检测和剔除

class FitPUwb(Enum):
    X = 0.2747
    Y = 0.0296