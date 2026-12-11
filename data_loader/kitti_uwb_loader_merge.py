from configs.kitti_uwb_configs.config import SensorType
import heapq

def kitti_uwbd_loader(lidar_loader, uwb_loader):
    """
    合并并处理 UWB d1 d2、和LiDAR数据。
    """

    # 定义标签化生成器
    def tagged_lidar_loader(lidar_loader):
        for row in lidar_loader:
            yield row['time_stamp'], SensorType.LIDAR, row

    def tagged_uwb_loader(uwb_loader):
        for uwb_d in uwb_loader:
            assert len(uwb_d) == 1
            uwb_d = uwb_d[0]
            yield uwb_d['timestamp_s'], SensorType.UWB, uwb_d

    # 创建带标签的迭代器
    lidar_iter = tagged_lidar_loader(lidar_loader)
    uwb_iter = tagged_uwb_loader(uwb_loader)

    # 使用 heapq.merge 按时间戳合并所有迭代器
    merged_iter = heapq.merge(lidar_iter, uwb_iter)
    return merged_iter


def kitti_uwb_loader(lidar_loader, uwb_loader, pose_loader):
    """
    合并并处理 UWB、Anchor Pose 和LiDAR 3D 目标检测数据。
    """

    # 定义标签化生成器
    def tagged_lidar_loader(lidar_loader):
        for row in lidar_loader:
            yield row['time_stamp'], SensorType.LIDAR, row

    def tagged_uwb_and_pose_loader(uwb_loader, pose_loader):
        for step, (uwb_d, uwb_pose) in enumerate(zip(uwb_loader, pose_loader)):
            assert len(uwb_d) == 1 and len(uwb_pose) == 1
            uwb_d = uwb_d[0]
            uwb_pose = uwb_pose[0]
            assert uwb_d['timestamp_s'] == uwb_pose['timestamp_s']
            uwb_d.update(uwb_pose)
            yield (uwb_d['timestamp_s'], SensorType.UWB_WITH_POSE, uwb_d)

    # 创建带标签的迭代器
    lidar_iter = tagged_lidar_loader(lidar_loader)
    uwb_and_pose_iter = tagged_uwb_and_pose_loader(uwb_loader, pose_loader)

    # 使用 heapq.merge 按时间戳合并所有迭代器
    merged_iter = heapq.merge(uwb_and_pose_iter, lidar_iter)
    return merged_iter

class KittiUwbLoader:
    """处理和合并不同传感器数据的类（UWB、LiDAR、Pose）"""

    def __init__(self, lidar_loader, uwb_loader, pose_loader=None):
        """
        初始化数据加载器
        Args:
            lidar_loader: LiDAR数据加载器
            uwb_loader: UWB数据加载器
            pose_loader: Pose数据加载器（可选）
        """
        self.lidar_loader = lidar_loader
        self.uwb_loader = uwb_loader
        self.pose_loader = pose_loader
        self.merged_iter = self._create_merged_iterator()

    def _tagged_lidar_loader(self):
        """生成带标签的LiDAR数据迭代器"""
        for row in self.lidar_loader:
            yield row['time_stamp'], SensorType.LIDAR, row

    def _tagged_uwb_loader(self):
        """生成带标签的UWB数据迭代器"""
        for uwb_d in self.uwb_loader:
            assert len(uwb_d) == 1
            uwb_d = uwb_d[0]
            yield uwb_d['timestamp_s'], SensorType.UWB, uwb_d

    def _tagged_uwb_and_pose_loader(self):
        """生成带标签的UWB和Pose合并数据迭代器"""
        for step, (uwb_d, uwb_pose) in enumerate(zip(self.uwb_loader, self.pose_loader)):
            assert len(uwb_d) == 1 and len(uwb_pose) == 1
            uwb_d = uwb_d[0]
            uwb_pose = uwb_pose[0]
            assert uwb_d['timestamp_s'] == uwb_pose['timestamp_s']
            uwb_d.update(uwb_pose)
            yield uwb_d['timestamp_s'], SensorType.UWB_WITH_POSE, uwb_d

    def _create_merged_iterator(self):
        """创建按时间戳合并的迭代器"""
        lidar_iter = self._tagged_lidar_loader()

        if self.pose_loader is None:
            # 只有UWB和LiDAR的情况
            uwb_iter = self._tagged_uwb_loader()
            return heapq.merge(lidar_iter, uwb_iter)
        else:
            # 有UWB、Pose和LiDAR的情况
            uwb_and_pose_iter = self._tagged_uwb_and_pose_loader()
            return heapq.merge(uwb_and_pose_iter, lidar_iter)

    def __iter__(self):
        """使类可迭代"""
        return self.merged_iter

    def __next__(self):
        """支持next()操作"""
        return next(self.merged_iter)

# 使用示例：
# 情况1：只有LiDAR和UWB
# loader = KittiUwbLoader(lidar_loader, uwb_loader)
# for timestamp, sensor_type, data in loader:
#     # 处理数据
#     pass

# 情况2：包含LiDAR、UWB和Pose
# loader = KittiUwbLoader(lidar_loader, uwb_loader, pose_loader)
# for timestamp, sensor_type, data in loader:
#     # 处理数据
#     pass