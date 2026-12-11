import numpy as np

def perform_bilateration(baseline_half, d0, d1, x=1.):
    """
    (中) 根据两个基站与目标的距离，利用双边定位算法计算目标的二维坐标估计值。
    参数:
      baseline_half: 两个基站之间距离的一半。
      d0: 目标到第一个基站的距离，可为标量或数组。
      d1: 目标到第二个基站的距离，可为标量或数组。
      x: 用于确定x方向符号的辅助输入，默认为1。
    返回:
      estimated_x_positions: 估计的x坐标值。
      estimated_y_positions: 估计的y坐标值。

    (EN) Computes estimated 2D coordinates of a target using bilateration based on distances from two base stations.
    Parameters:
      baseline_half: Half the distance between the two base stations.
      d0: Distance from the target to the first base station (scalar or array).
      d1: Distance from the target to the second base station (scalar or array).
      x: Auxiliary input used to determine the sign of the x-coordinate, default is 1.
    Returns:
      estimated_x_positions: The estimated x-coordinate(s) of the target.
      estimated_y_positions: The estimated y-coordinate(s) of the target.
    """

    estimated_y_positions = (d0 ** 2 - d1 ** 2) / (4 * baseline_half)
    x_squared = d0 ** 2 - (estimated_y_positions + baseline_half) ** 2
    estimated_x_positions = np.zeros_like(x_squared)
    sign_x = np.sign(x)
    # Valid mask
    valid_mask = x_squared >= 0
    sqrt_x_squared = np.sqrt(np.maximum(x_squared, 0))
    estimated_x_positions[valid_mask] = sign_x * sqrt_x_squared[valid_mask]
    # Handle invalid mask
    invalid_mask = ~valid_mask
    if np.any(invalid_mask):
        # Apply conditions using vectorized operations
        condition1 = invalid_mask & ((d0 + d1) <= 2 * baseline_half)
        condition2 = invalid_mask & ((d1 + 2 * baseline_half) <= d0)
        condition3 = invalid_mask & ((d0 + 2 * baseline_half) <= d1)

        # Condition 1: Tag is between the two base stations
        estimated_y_positions[condition1] = ((-baseline_half + d0[condition1]) + (baseline_half - d1[condition1])) / 2.0
        # Condition 2: Tag is to the left of both base stations
        estimated_y_positions[condition2] = ((-baseline_half + d0[condition2]) + (baseline_half + d1[condition2])) / 2.0
        # Condition 3: Tag is to the right of both base stations
        estimated_y_positions[condition3] = ((-baseline_half - d0[condition3]) + (baseline_half - d1[condition3])) / 2.0
        # Unmatched conditions
        unmatched_mask = invalid_mask & ~(condition1 | condition2 | condition3)
        estimated_y_positions[unmatched_mask] = np.nan

        # Set estimated_x_positions to 0 for invalid cases
        estimated_x_positions[invalid_mask] = 0.0
    return estimated_x_positions, estimated_y_positions


def rotate_2d(x, y, theta):
    """
    (中)对二维坐标点进行旋转变换。
    参数:
      x: x坐标值，可以是标量或数组。
      y: y坐标值，可以是标量或数组。
      theta: 旋转角度，单位为弧度。
    返回:
      rotated_x: 旋转后的x坐标值。
      rotated_y: 旋转后的y坐标值。

    (EN) Rotates 2D coordinates by a given angle.
    Parameters:
      x: The x-coordinate(s), scalar or array.
      y: The y-coordinate(s), scalar or array.
      theta: Rotation angle in radians.
    Returns:
      rotated_x: The rotated x-coordinate(s).
      rotated_y: The rotated y-coordinate(s).
    """

    rotated_x = x * np.cos(theta) - y * np.sin(theta)
    rotated_y = x * np.sin(theta) + y * np.cos(theta)
    return rotated_x, rotated_y


def get_horizontal_distance(hypotenuse: float, height: float=0.) -> float:
    """
    (中)根据斜距和高度差计算水平距离。
    参数:
      hypotenuse (float): 斜距，即实际测量的距离。
      height (float): 高度差。
    返回:
      float: 计算得到的水平距离。

    (EN) Computes the horizontal distance given the hypotenuse and height difference.
    Parameters:
      hypotenuse (float): The measured distance (hypotenuse).
      height (float): The height difference.
    Returns:
      float: The calculated horizontal distance.
    """
    horizontal_distance = np.sqrt(hypotenuse ** 2 - height ** 2)
    return horizontal_distance


def get_global_xy(d1, d2, anchor_pose_xyyaw, height, baseline_half):
    """
    (中)根据测距数据和基站位姿，计算UWB标签在全局坐标系下的二维坐标。
    参数:
      d1: 与第一个基站的距离（包括斜距），可为标量或数组。
      d2: 与第二个基站的距离（包括斜距），可为标量或数组。
      anchor_pose_xyyaw: 基站的全局位姿，以 (x, y, yaw) 表示，其中 yaw 为旋转角度（弧度）。
      height: 高度差，用于计算水平距离。
      baseline_half: 两个基站之间距离的一半。
    返回:
      (x1_tag, y1_tag): UWB标签在全局坐标系下的x和y坐标。

    (EN) Computes the global 2D coordinates of a UWB tag based on range measurements and the base station's pose.
    Parameters:
      d1: Distance to the first base station (including the hypotenuse), scalar or array.
      d2: Distance to the second base station (including the hypotenuse), scalar or array.
      anchor_pose_xyyaw: Global pose of the base station provided as (x, y, yaw), where yaw is the rotation angle in radians.
      height: Height difference used to compute the horizontal distance.
      baseline_half: Half the distance between the two base stations.
    Returns:
      (x1_tag, y1_tag): The global x and y coordinates of the UWB tag.
    """

    d1 = get_horizontal_distance(d1, height)
    d2 = get_horizontal_distance(d2, height)
    x1_tag, y1_tag = perform_bilateration(baseline_half, np.array(d1), np.array(d2))
    anchor_pose_xyyaw = np.atleast_2d(anchor_pose_xyyaw)
    x1_ach, y1_ach, r1_ach = anchor_pose_xyyaw.T #if anchor_pose_xyyaw.shape[0] > 1 else anchor_pose_xyyaw.flatten()
    # x1_ach, y1_ach, r1_ach = anchor_pose_xyyaw
    x1_tag, y1_tag = rotate_2d(x1_tag, y1_tag, r1_ach)
    x1_tag += x1_ach  # UWB Tag的全局x坐标
    y1_tag += y1_ach  # UWB Tag的全局y坐标
    return x1_tag, y1_tag