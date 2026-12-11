import numpy as np
import matplotlib.pyplot as plt
import os
import json

def load_lidar_with_timestamp():
    # 定义要提取的目标ID列表
    target_ids = [0, 144, 160, 165, 170, 172, 179, 675, 736] # [0, 136, 152, 157, 162, 164, 171, 665, 726] for LOAM+LeGO-LOAM

    # 加载npz文件
    # 请确保替换'summary_folder'和'segment_name'为实际的文件夹路径和文件名
    summary_folder = '/home/bit202/Programs/SimpleTrack/mot_results/kitti_uwb/debug_3_切换为KISS-ICP/summary/car/'  # 替换为实际路径
    segment_name = 'scene-0001'  # 替换为实际文件名
    # npz_path = os.path.join(summary_folder, f'{segment_name}.npz')
    npz_path = '/home/bit202/output.npz'
    timestamp_path = '/home/bit202/Programs/SimpleTrack/datasets/kitti/ts_info/scene-0001.json'

    data = np.load(npz_path, allow_pickle=True)

    try:
        with open(timestamp_path, 'r', encoding='utf-8') as file:
            timestamps_us = json.load(file)
            timestamps_s = np.array(timestamps_us) * 1e-6 # Convert μs to s
    except json.JSONDecodeError as json_err:
        print(f"JSON 解码错误: {json_err}")
    except Exception as e:
        print(f"加载文件时发生错误: {e}")

    # 提取各个数组
    ids = data['ids']  # 列表的列表，包含字符串ID
    bboxes = data['bboxes']  # 列表的列表，包含NumPy数组的边界框数据
    # states和types未使用，可以忽略或根据需要处理
    # states = data['states']
    # types = data['types']

    # 创建一个字典来存储每个目标ID的中心点坐标
    timestamp_bbox = {id_: [] for id_ in target_ids}

    # 遍历每一帧的检测
    for frame_idx, (frame_ids, frame_bboxes) in enumerate(zip(ids, bboxes)):
        # 遍历每个检测
        for id_str, bbox in zip(frame_ids, frame_bboxes):
            try:
                # 解析ID字符串，提取'_'后的部分作为数值ID
                numerical_id = int(id_str.split('_')[-1])
            except (IndexError, ValueError):
                # 如果ID格式不正确，跳过该检测
                continue

            # 检查是否是目标ID
            if numerical_id in target_ids:
                # 假设bbox的前两个元素是x和y坐标
                x = bbox[0]
                y = bbox[1]
                z = bbox[2]
                o = bbox[3]
                l = bbox[4]
                w = bbox[5]
                h = bbox[6]
                score = bbox[7]
                # 计算中心点（如果有width和height信息，可以调整）
                # 例如，如果bbox = [x, y, z, o, l, w, h, score], 则：
                # center_x = x + w / 2
                # center_y = y + h / 2
                # 这里假设仅使用x和y作为中心点
                center_x = x
                center_y = y
                # 将中心点添加到对应ID的轨迹中
                timestamp_bbox[numerical_id].append((timestamps_s[frame_idx], center_x, center_y, z, o, l, w, h, score))
    return timestamp_bbox, target_ids


def dict2np(timestamp_bbox):
    # 转换为 NumPy 数组
    all_data = [item for sublist in timestamp_bbox.values() for item in sublist]
    timestamp_bbox_np = np.array(all_data)
    return timestamp_bbox_np

def main():
    timestamp_bbox, target_ids = load_lidar_with_timestamp()
    timestamp_bbox_np = dict2np(timestamp_bbox)

    # 绘制轨迹图
    plt.figure(figsize=(12, 4))

    # 定义颜色映射，以区分不同的目标
    # 使用一个足够大的颜色映射以应对多个ID
    cmap = plt.cm.get_cmap('tab20', len(target_ids))
    arrow_cmap = plt.cm.get_cmap('viridis', len(target_ids)+1)

    for idx, id_ in enumerate(target_ids):
        traj = timestamp_bbox[id_]
        if traj:  # 确保该ID有轨迹数据
            traj = np.array(traj)
            plt.plot(traj[:, 1], traj[:, 2], color=cmap(idx), label=f'ID {id_}') # marker='.',
            # 可选：标记每个点
            # plt.scatter(traj[:, 0], traj[:, 1], color=cmap(idx))

            # 提取方向角，计算箭头的 dx 和 dy
            angles = traj[:, 4]  # 方向角（弧度）
            dx = np.cos(angles)  # 箭头在x方向上的分量
            dy = np.sin(angles)  # 箭头在y方向上的分量
            # 使用 quiver 绘制航向角
            plt.quiver(traj[:, 1], traj[:, 2], dx, dy, angles='xy', scale_units='xy', scale=2,
                       color=arrow_cmap(idx+1), headwidth=12, headaxislength=18, headlength=20, width=0.0015)

    plt.title('Object Trajectories')
    plt.xlabel('X (m)')
    plt.ylabel('Y (m)')
    plt.legend(ncol=4)
    plt.grid(True)
    plt.axis('equal')
    plt.show()

if __name__ == '__main__':
    main()