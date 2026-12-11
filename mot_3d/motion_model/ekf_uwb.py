# -*- coding: utf-8 -*-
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
from mot_3d.motion_model.bilateration import perform_bilateration, rotate_2d, get_horizontal_distance
from scipy.stats import chi2


# （中）角度标准化函数，整个预测和测量更新过程中，所有角度量的数值都应该控制在[-pi, pi].
# (EN) Function to normalize angles to [-pi, pi]
def normalize_angle(psi):
    while (psi > np.pi or psi < -np.pi):
        if psi > np.pi:
            psi = psi - 2 * np.pi
        if psi < -np.pi:
            psi = psi + 2 * np.pi
    return psi


def state_transition(y, dt):
    """CTRV运动模型的非线性状态转移函数

    :param y: 状态向量 [px, py, v, yaw, yaw_rate]
    :param dt: 时间步长
    :return: 新的状态向量
    """
    px, py, v, yaw, yaw_rate = y
    if abs(yaw_rate) > 0.0001:
        px_new = px + (v / yaw_rate) * (math.sin(yaw + yaw_rate * dt) - math.sin(yaw))
        py_new = py + (v / yaw_rate) * (-math.cos(yaw + yaw_rate * dt) + math.cos(yaw))
    else:
        # 当yaw_rate接近0时，近似直线运动
        px_new = px + v * math.cos(yaw) * dt
        py_new = py + v * math.sin(yaw) * dt
    v_new = v
    yaw_new = yaw + yaw_rate * dt
    yaw_new = normalize_angle(yaw_new)
    yaw_rate_new = yaw_rate
    return np.array([px_new, py_new, v_new, yaw_new, yaw_rate_new])

def jacobian_F(state, dt):
    """
    计算CTRV模型的雅可比矩阵 F

    参数:
    state (numpy.ndarray): 状态向量 [px, py, v, yaw, yaw_rate]

    返回:
    numpy.ndarray: 雅可比矩阵 F (5x5)
    """
    px, py, v, yaw, yaw_rate = state.flatten()

    # 初始化雅可比矩阵为单位矩阵
    F = np.eye(5)

    # 处理转向率不为零的情况
    if abs(yaw_rate) > 1e-4:
        sin_yaw = math.sin(yaw)
        cos_yaw = math.cos(yaw)
        sin_yaw_new = math.sin(yaw + yaw_rate * dt)
        cos_yaw_new = math.cos(yaw + yaw_rate * dt)

        # 偏导数计算
        dpx_dyaw = (v / yaw_rate) * (cos_yaw_new - cos_yaw)
        dpx_dv = (1 / yaw_rate) * (sin_yaw_new - sin_yaw)
        dpx_dyaw_rate = (v / (yaw_rate**2)) * (sin_yaw - sin_yaw_new) + (v * dt / yaw_rate) * cos_yaw_new

        dpy_dyaw = (v / yaw_rate) * (sin_yaw_new - sin_yaw)
        dpy_dv = (1 / yaw_rate) * (-cos_yaw_new + cos_yaw)
        dpy_dyaw_rate = (v / (yaw_rate**2)) * (-cos_yaw + cos_yaw_new) + (v * dt / yaw_rate) * sin_yaw_new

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
        dpx_dyaw = -v * dt * sin_yaw

        dpy_dv = dt * sin_yaw
        dpy_dyaw = v * dt * cos_yaw

        # 偏航对转向率的偏导数
        dyaw_dyaw_rate = dt

        # 填充雅可比矩阵 F
        F[0, 2] = dpx_dv
        F[0, 3] = dpx_dyaw

        F[1, 2] = dpy_dv
        F[1, 3] = dpy_dyaw

        F[3, 4] = dyaw_dyaw_rate

    return F

def H_uwb_ctrv(x, pose_ac, aux_info):
    """
    自定义非线性观测函数 h1 和 h2。
    x: 状态向量 (长度至少为4)
    pose_ac: 接收器姿态 [x_ac, y_ac, psi_ac]
    aux_info: 包含必要辅助信息的字典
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
    l_v2T = aux_info.get('l_v2T', 1.0)  # 默认值为1.0
    a = aux_info.get('a', 0.0)
    delta_h = aux_info.get('delta_h', 1.0)  # 默认值为1.0

    # 计算 h1
    term1_h1 = x_k - l_v2T * np.cos(psi_k) - x_ac_k - a * np.sin(psi_ac_k)
    term2_h1 = y_k - l_v2T * np.sin(psi_k) - y_ac_k + a * np.cos(psi_ac_k)
    h1 = np.sqrt(term1_h1**2 + term2_h1**2 + delta_h**2)

    # 计算 h2
    term1_h2 = x_k - l_v2T * np.cos(psi_k) - x_ac_k + a * np.sin(psi_ac_k)
    term2_h2 = y_k - l_v2T * np.sin(psi_k) - y_ac_k - a * np.cos(psi_ac_k)
    h2 = np.sqrt(term1_h2**2 + term2_h2**2 + delta_h**2)

    return np.array([h1, h2])

def H_jacobian_uwb_ctrv(x, dim_z, pose_ac, aux_info):
    """
    计算自定义非线性观测函数 h1 和 h2 的雅可比矩阵 C_k。
    x: 状态向量 (长度至少为4)
    pose_ac: 接收器姿态 [x_ac, y_ac, psi_ac]
    aux_info: 包含必要辅助信息的字典
    Returns:
        np.array: 2x10 雅可比矩阵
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
    l_v2T = aux_info.get('l_v2T', 1.0)
    a = aux_info.get('a', 0.0)
    delta_h = aux_info.get('delta_h', 1.0)

    # 计算 h1 和 h2
    term1_h1 = x_k - l_v2T * np.cos(psi_k) - x_ac_k - a * np.sin(psi_ac_k)
    term2_h1 = y_k - l_v2T * np.sin(psi_k) - y_ac_k + a * np.cos(psi_ac_k)
    h1 = np.sqrt(term1_h1**2 + term2_h1**2 + delta_h**2)

    term1_h2 = x_k - l_v2T * np.cos(psi_k) - x_ac_k + a * np.sin(psi_ac_k)
    term2_h2 = y_k - l_v2T * np.sin(psi_k) - y_ac_k - a * np.cos(psi_ac_k)
    h2 = np.sqrt(term1_h2**2 + term2_h2**2 + delta_h**2)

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
    C_k = np.zeros((dim_z, len(x)))
    # h1 的偏导数
    C_k[0, 0] = dh1_dx      # ∂h1/∂x
    C_k[0, 1] = dh1_dy      # ∂h1/∂y
    C_k[0, 3] = dh1_dpsi    # ∂h1/∂ψ

    # h2 的偏导数
    C_k[1, 0] = dh2_dx      # ∂h2/∂x
    C_k[1, 1] = dh2_dy      # ∂h2/∂y
    C_k[1, 3] = dh2_dpsi    # ∂h2/∂ψ

    return C_k

def set_Q(dt, std_a, std_yaw_dd, psi):
    """
    设置过程噪声协方差矩阵 Q
    """
    G = np.zeros((5, 2))
    G[0, 0] = 0.5 * dt**2 * np.cos(psi)
    G[1, 0] = 0.5 * dt**2 * np.sin(psi)
    G[2, 0] = dt
    G[3, 1] = 0.5 * dt**2
    G[4, 1] = dt

    Q_v = np.diag([std_a**2, std_yaw_dd**2])
    Q = G @ Q_v @ G.T
    return Q


class CTRVEKF(ExtendedKalmanFilter):
    def __init__(self, dim_x, dim_z, dt=1.):
        super(CTRVEKF, self).__init__(dim_x=dim_x, dim_z=dim_z)
        self.dt = dt

    # 覆盖predict_x函数，实现自定义的非线性状态转移
    def predict_x(self, u=0):
        self.F = jacobian_F(self.x, self.dt)
        self.x = state_transition(self.x, self.dt)


def savestates(ss, gpx_val, gpy_val, gvx_val, gvy_val, measurements, bi_x, bi_y, t_x, t_y):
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
    measurements_list.append(measurements)
    bix.append(bi_x)
    biy.append(bi_y)
    tx.append(t_x)
    ty.append(t_y)


def main():

    current_dir = os.path.dirname(os.path.abspath(__file__)) # 获取当前Python文件的目录

    # 读取UWB基站位姿
    pose_file = os.path.join(current_dir, '../../datasets/uwb/pose_uwb_in_velodyne0_kiss_icp_at_uwb_anchors.xlsx')
    pose_loader = PoseLoader(pose_file, batch_size=1)
    anchor_pose = []
    for batch in pose_loader:
        for data in batch:
            timestamp_s_ac, x_ac, y_ac, psi_ac = (data['timestamp_s'],) + data['position'][:2] + (data['yaw'],)
            anchor_pose.append((timestamp_s_ac, x_ac, y_ac, psi_ac))
    print("UWB基站位姿加载完成，共有 {} 条记录".format(len(anchor_pose)))

    # 创建位姿数据的迭代器
    pose_iter = iter(anchor_pose)
    try:
        current_pose = next(pose_iter)
    except StopIteration:
        raise ValueError("位姿数据为空或格式不正确。")

    # 读取UWB观测数据
    uwb_file = os.path.join(current_dir, '../../datasets/uwb/uwb_distances.xlsx')
    anchors_position = [(0.0, -0.475, 0.0), (0.0, 0.475, 0.0)]  # UWB基站/锚点位置
    uwb_loader = UwbLoader(uwb_file, anchors_position, batch_size=1)
    print("UWB观测数据加载完成，共有 {} 条记录".format(len(uwb_loader)))

    aux_info = { # NOTE: 修改该值获取方式
        'v_max': 300, # m/s
        'l_v2T': 0., # 0.78855
        'a': anchors_position[1][1],
        'delta_h': 0.42213
    }

    # 初始化
    first_measurement = next(iter(uwb_loader))  # 使用第一条UWB测距数据初始化状态
    first_measurement = first_measurement[0]

    # 使用第一条测距数据初始化位置（基于两个基站的距离）
    if len(first_measurement['distances']) < 2:
        raise ValueError("需要至少两个基站来初始化位置。")
    # d1 = first_measurement['distances'][0]
    # d2 = first_measurement['distances'][1]
    # init_state(anchor_pose, anchors_position, aux_info, d1, d2, dim_x)

    # 预分配用于保存结果
    global px, py, vx, vy, v, psi, gpx, gpy, gvx, gvy, measurements_list, bix, biy, tx, ty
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

    measurements_list = []

    # 初始化EKF
    dim_x = 5
    dim_z = 2
    ekf = CTRVEKF(dim_x=dim_x, dim_z=dim_z, dt=0.05)
    ekf.P[:2, :2] *= 0.1 # 初始不确定性
    ekf.P[2:, 2:] *= 0.1 # 500.  # 初始不确定性
    ekf.R = np.array([[0.03727, 0.], # 观测噪声协方差矩阵
                      [0., 0.03621]])
    std_noise_a = 0.24797 * 10 # 2.0  # 过程噪声标准差 for acceleration m/s^2
    std_noise_yaw_dd = 0.19911 * 10 # 0.3  # 过程噪声标准差 for yaw acceleration rad/s^2

    # 主循环
    # current_time = first_measurement['timestamp_s']
    current_time = 0.
    # 1593681371.257934189
    start_time = 1593681370.855861162 # 1593681370.459983395
    is_state_initialized = True
    ekf_cycle_count = 0

    for step, batch in enumerate(uwb_loader):
        for data in batch:
            data_timestamp = data['timestamp_s']
            pose_timestamp = current_pose[0]  # current_pose = (timestamp_s_ac, x_ac, y_ac, psi_ac)

            if data_timestamp < pose_timestamp:
                continue
            elif data_timestamp > pose_timestamp:
                try:
                    current_pose = next(pose_iter)
                    pose_timestamp = current_pose[0]
                except StopIteration:
                    break

                if data_timestamp < pose_timestamp:
                    continue
                elif data_timestamp > pose_timestamp:
                    raise ValueError("UWB数据和位姿数据的时间戳不同步。")

            if data_timestamp < start_time:
                continue
            assert data_timestamp == pose_timestamp
            if is_state_initialized:
                initial_state = init_state(anchor_pose, anchors_position, aux_info, data['distances'][0], data['distances'][1], dim_x)
                ekf.x = initial_state.reshape([dim_x, 1])
                is_state_initialized = False
                current_time = data_timestamp
                continue

            # 提取测距数据
            distances = data['distances']
            z = np.array(distances).reshape(-1, 1)

            # 提取真值
            g_x = 0 # data['true_x']
            g_y = 0 # data['true_y']
            g_v_x = 0 # data['true_vx']
            g_v_y = 0 # data['true_vy']

            d1 = get_horizontal_distance(z[0], aux_info['delta_h'])
            d2 = get_horizontal_distance(z[1], aux_info['delta_h'])
            bi_x, bi_y = perform_bilateration(anchors_position[1][1], d1, d2)
            rotated_bi_x, rotated_bi_y = rotate_2d(bi_x, bi_y, current_pose[3]) # 计算旋转后的坐标
            bi_x = rotated_bi_x + current_pose[1] # 将旋转后的坐标与当前姿态的位置相加
            bi_y = rotated_bi_y + current_pose[2]
            # moving = np.sqrt((bi_x-ekf.x[0,0])**2 +
            #                  (bi_y-ekf.x[1,0])**2)

            # 计算时间差
            dt = data['timestamp_s'] - current_time
            # if moving > aux_info['v_max'] * dt:
            #     continue
            ekf.dt = dt
            x_temp = ekf.x
            ekf.predict_x()
            z_hat = H_uwb_ctrv(ekf.x, current_pose[1:4], aux_info)
            ekf.x = x_temp
            delta_z = np.abs(z - z_hat.reshape(-1, 1))
            # if np.any(delta_z > 7.5 * np.diag(ekf.R).reshape(-1, 1)) and ekf_cycle_count >= 3:
            #     continue
            delta_z = z - z_hat.reshape(-1, 1)
            H = H_jacobian_uwb_ctrv(ekf.x, dim_z, current_pose[1:4], aux_info)
            S = H @ ekf.P @ H.T + ekf.R
            D_square = delta_z.T @ np.linalg.inv(S) @ delta_z
            df = 2 # 自由度
            alpha = 0.05 # 显著性水平
            critical_value = chi2.ppf(1 - alpha, df) # 计算临界值
            if np.any(D_square > critical_value) and ekf_cycle_count >= 3:
                continue
            current_time = data['timestamp_s']

            # 设置过程噪声协方差矩阵 Q
            ekf.Q = set_Q(ekf.dt, std_noise_a, std_noise_yaw_dd, ekf.x[3, 0])

            # EKF预测
            ekf.predict()
            # 进行测量更新
            ekf.update(
                z,
                HJacobian=lambda x: H_jacobian_uwb_ctrv(
                    x, dim_z,
                    current_pose[1:4],
                    aux_info
                ),
                Hx=lambda x: H_uwb_ctrv(
                    x,
                    current_pose[1:4],
                    aux_info
                )
            )
            ekf.x[3, 0] = normalize_angle(ekf.x[3, 0])
            ekf_cycle_count += 1
            # 平移为UWB Tag在全局坐标系下的位置
            x_T_k = ekf.x[0,0] - aux_info['l_v2T'] * np.cos(ekf.x[3,0])
            y_T_k = ekf.x[1,0] - aux_info['l_v2T'] * np.sin(ekf.x[3,0])

            # 保存状态
            measurements = z.flatten().tolist()
            savestates(ekf.x.ravel().tolist(), g_x, g_y, g_v_x, g_v_y, measurements, bi_x.item(), bi_y.item(), x_T_k, y_T_k)

    # 计算RMSE
    print("RMSE:")
    print("Position X:", rmse(np.array(px), np.array(gpx)))
    print("Position Y:", rmse(np.array(py), np.array(gpy)))
    print("Velocity X:", rmse(np.array(vx), np.array(gvx)))
    print("Velocity Y:", rmse(np.array(vy), np.array(gvy)))

    # 将结果写入输出文件
    measurements_array = np.array(measurements_list)
    stack = [px, py, vx, vy, measurements_array[:, 0], measurements_array[:, 1], gpx, gpy, gvx, gvy, bix, biy]
    stack = np.array(stack).T
    output_file = os.path.join(current_dir, '../../datasets/uwb/output_uwb.csv')
    np.savetxt(output_file, stack, delimiter=',',
               header='px,py,vx,vy,dis1,dis2,gpx,gpy,gvx,gvy,bix,biy', comments='', fmt='%.6f')
    print("结果已保存至:", output_file)

    # 绘图部分
    plt.figure(figsize=(10, 8))
    plt.plot(gpx, gpy, label='True Trajectory', color='g')
    plt.plot(bix, biy, label='Bilateration Trajectory', color='b')
    plt.plot(px, py, label='EKF Trajectory', color='r')
    plt.plot(tx, ty, label='EKF UWB Tag Trajectory', color='c')
    plt.legend()
    plt.xlabel('X position (m)')
    plt.ylabel('Y position (m)')
    plt.title('Extended Kalman Filter Tracking with UWB')
    plt.grid(True)
    plt.axis('equal')
    plt.show()

    plt.figure(figsize=(10, 8))
    plt.plot(psi, label='EKF Yaw', color='g')
    plt.plot(np.cos(psi), label='EKF cos(Yaw)', color='b')
    plt.plot(np.sin(psi), label='EKF sin(Yaw)', color='r')
    plt.legend()
    plt.xlabel('Index')
    plt.ylabel('Yaw (rad)')
    plt.title('EKF Yaw')
    plt.grid(True)
    plt.show()

    plt.figure(figsize=(10, 8))
    plt.plot(v, label='EKF v', color='g')
    plt.legend()
    plt.xlabel('Index')
    plt.ylabel('v (m/s)')
    plt.title('EKF v')
    plt.grid(True)
    plt.show()


def init_state(anchor_pose, anchors_position, aux_info, d1, d2, dim_x):
    initial_state = np.zeros(dim_x)  # 状态向量: [px, py, v, yaw, yaw_rate]
    d1 = get_horizontal_distance(d1, aux_info['delta_h'])
    d2 = get_horizontal_distance(d2, aux_info['delta_h'])
    _, x1_A, y1_A, r1_A = anchor_pose[0]
    x1_T, y1_T = perform_bilateration(anchors_position[1][1], np.array(d1), np.array(d2))
    x1_T, y1_T = rotate_2d(x1_T, y1_T, r1_A)
    initial_state[0] = x1_A + x1_T  # UWB Tag的x坐标
    initial_state[1] = y1_A + y1_T  # UWB Tag的y坐标
    initial_state[2] = 1.389  # 初始速度
    initial_state[3] = 0.0  # 初始航向角
    initial_state[4] = 0.0  # 初始航向角速度
    initial_state[0] += aux_info['l_v2T'] * np.cos(initial_state[3])  # 平移为车辆坐标系的x坐标
    initial_state[1] += aux_info['l_v2T'] * np.sin(initial_state[3])  # 平移为车辆坐标系的y坐标
    print("初始状态:", initial_state)
    return initial_state


# 计算RMSE函数
def rmse(estimates, actual):
    return np.sqrt(np.mean((estimates - actual) ** 2))

if __name__ == "__main__":
    main()
