import numpy as np
import matplotlib.pyplot as plt
from filterpy.kalman import ExtendedKalmanFilter
from filterpy.common import Q_discrete_white_noise


def state_transition(x, dt):
    A = np.array([
        [1, 0, dt, 0],
        [0, 1, 0, dt],
        [0, 0, 1, 0],
        [0, 0, 0, 1]
    ])
    return A @ x


def state_transition_jacobian(x, dt):
    F = np.array([
        [1, 0, dt, 0],
        [0, 1, 0, dt],
        [0, 0, 1, 0],
        [0, 0, 0, 1]
    ])
    return F


def radar_measurement(x):
    x_e, x_n, v_e, v_n = x
    range_ = np.sqrt(x_e ** 2 + x_n ** 2)
    bearing = np.arctan2(x_n, x_e)
    return np.array([range_, bearing])


def radar_measurement_jacobian(x):
    x_e, x_n, v_e, v_n = x
    range_sq = x_e ** 2 + x_n ** 2
    range_ = np.sqrt(range_sq)

    if range_sq == 0:
        raise ValueError("Range is zero, cannot compute Jacobian.")

    H = np.array([
        [x_e / range_, x_n / range_, 0, 0],
        [-x_n / range_sq, x_e / range_sq, 0, 0]
    ])
    return H


def gps_measurement(x):
    x_e, x_n, v_e, v_n = x
    return np.array([x_e, x_n])


def gps_measurement_jacobian(x):
    H = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0]
    ])
    return H


def generate_true_states(Ts, total_time=185):
    num_steps = int(total_time / Ts) + 1
    t = np.linspace(0, total_time, num_steps)
    x_true = np.zeros((num_steps, 4))  # [x_e, x_n, v_e, v_n]

    # 初始状态
    x_true[0, :] = [100, 100, 0, 0]

    for i in range(1, num_steps):
        current_time = t[i]
        prev_state = x_true[i - 1, :]

        # 更新速度根据时间段
        if current_time < 20:
            v_n = 50
            v_e = prev_state[2]
        elif current_time < 45:
            v_e = 40
            v_n = prev_state[3]
        elif current_time < 85:
            v_n = -25
            v_e = prev_state[2]
        else:
            v_e = -10
            v_n = prev_state[3]

        # 更新位置
        x_e_new = prev_state[0] + v_e * Ts
        x_n_new = prev_state[1] + v_n * Ts
        x_true[i, :] = [x_e_new, x_n_new, v_e, v_n]

    return t, x_true


def generate_measurements(t, x_true, Ts):
    radar_rate = 20  # 20 Hz
    gps_rate = 1  # 1 Hz
    radar_Ts = 1 / radar_rate
    gps_Ts = 1 / gps_rate

    num_steps = len(t)
    radar_measurements = []
    gps_measurements = []

    for i in range(num_steps):
        current_time = t[i]
        state = x_true[i, :]

        # 雷达测量（20 Hz）
        if i % int(radar_Ts / Ts) == 0:
            y_radar = radar_measurement(state)
            # 添加 5% 非加性噪声
            y_radar_noisy = np.array([
                y_radar[0] * (1 + 0.05 * np.random.randn()),
                y_radar[1] * (1 + 0.05 * np.random.randn())
            ])
            radar_measurements.append((current_time, y_radar_noisy))

        # GPS测量（1 Hz）
        if i % int(gps_Ts / Ts) == 0:
            y_gps = gps_measurement(state)
            # 添加加性噪声，协方差为 [10^2, 0; 0, 10^2]
            gps_noise = np.random.randn(2) * 10
            y_gps_noisy = y_gps + gps_noise
            gps_measurements.append((current_time, y_gps_noisy))

    return radar_measurements, gps_measurements


def setup_ekf(Ts):
    ekf = ExtendedKalmanFilter(dim_x=4, dim_z=2)

    # 初始状态
    ekf.x = np.array([100, 100, 0, 0])

    # 初始协方差
    ekf.P = np.eye(4) * 10

    # 状态转移矩阵
    ekf.F = np.array([
        [1, 0, Ts, 0],
        [0, 1, 0, Ts],
        [0, 0, 1, 0],
        [0, 0, 0, 1]
    ])

    # 过程噪声协方差 Q
    # 假设 w 的协方差为 [0.2, 0; 0, 0.2]
    Q = np.array([
        [0.2, 0],
        [0, 0.2]
    ])
    G = np.array([
        [Ts / 2, 0],
        [0, Ts / 2],
        [1, 0],
        [0, 1]
    ])
    ekf.Q = G @ Q @ G.T

    # 测量噪声协方差
    ekf.R_radar = np.array([
        [0.05 ** 2, 0],
        [0, 0.05 ** 2]
    ])
    ekf.R_gps = np.array([
        [10 ** 2, 0],
        [0, 10 ** 2]
    ])

    return ekf


def run_ekf(ekf, t, radar_measurements, gps_measurements, Ts):
    num_steps = len(t)
    x_est = np.zeros((num_steps, 4))
    x_est[0, :] = ekf.x

    radar_idx = 0
    gps_idx = 0
    num_radar = len(radar_measurements)
    num_gps = len(gps_measurements)

    for i in range(1, num_steps):
        current_time = t[i]
        ekf.predict()

        # 检查是否有雷达测量
        if radar_idx < num_radar and np.isclose(current_time, radar_measurements[radar_idx][0], atol=Ts / 2):
            z = radar_measurements[radar_idx][1]
            ekf.update(z, HJacobian=radar_measurement_jacobian,
                       Hx=radar_measurement, R=ekf.R_radar)
            radar_idx += 1

        # 检查是否有 GPS 测量
        if gps_idx < num_gps and np.isclose(current_time, gps_measurements[gps_idx][0], atol=Ts / 2):
            z = gps_measurements[gps_idx][1]
            ekf.update(z, HJacobian=gps_measurement_jacobian,
                       Hx=gps_measurement, R=ekf.R_gps)
            gps_idx += 1

        x_est[i, :] = ekf.x

    return x_est


def plot_results(t, x_true, x_est):
    plt.figure(figsize=(12, 8))

    # 东向位置
    plt.subplot(2, 2, 1)
    plt.plot(t, x_true[:, 0], label='True East Position')
    plt.plot(t, x_est[:, 0], label='Estimated East Position')
    plt.xlabel('Time [s]')
    plt.ylabel('East Position [m]')
    plt.legend()
    plt.grid()

    # 北向位置
    plt.subplot(2, 2, 2)
    plt.plot(t, x_true[:, 1], label='True North Position')
    plt.plot(t, x_est[:, 1], label='Estimated North Position')
    plt.xlabel('Time [s]')
    plt.ylabel('North Position [m]')
    plt.legend()
    plt.grid()

    # 东向速度
    plt.subplot(2, 2, 3)
    plt.plot(t, x_true[:, 2], label='True East Velocity')
    plt.plot(t, x_est[:, 2], label='Estimated East Velocity')
    plt.xlabel('Time [s]')
    plt.ylabel('East Velocity [m/s]')
    plt.legend()
    plt.grid()

    # 北向速度
    plt.subplot(2, 2, 4)
    plt.plot(t, x_true[:, 3], label='True North Velocity')
    plt.plot(t, x_est[:, 3], label='Estimated North Velocity')
    plt.xlabel('Time [s]')
    plt.ylabel('North Velocity [m/s]')
    plt.legend()
    plt.grid()

    plt.tight_layout()
    plt.show()


def main():
    Ts = 0.05  # 采样时间 0.05 秒 (20 Hz)
    total_time = 185  # 总时间 185 秒

    # 生成真实状态
    t, x_true = generate_true_states(Ts, total_time)

    # 生成测量数据
    radar_measurements, gps_measurements = generate_measurements(t, x_true, Ts)

    # 配置 EKF
    ekf = setup_ekf(Ts)

    # 运行 EKF
    x_est = run_ekf(ekf, t, radar_measurements, gps_measurements, Ts)

    # 绘制结果
    plot_results(t, x_true, x_est)


if __name__ == "__main__":
    main()
