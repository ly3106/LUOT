import openpyxl
from scipy.spatial.transform import Rotation

class PoseLoader:
    def __init__(self, xlsx_file, batch_size=1):
        """
        初始化 PoseLoader 类。

        :param xlsx_file: Excel 文件的路径
        :param batch_size: 每个批次加载的数据量
        """
        self.xlsx_file = xlsx_file
        self.batch_size = batch_size
        self.data = []
        self._load_xlsx()
        self.current_index = 0  # 用于迭代的当前索引

    def _load_xlsx(self):
        """
        加载 Excel 文件并解析数据。
        """
        wb = openpyxl.load_workbook(self.xlsx_file)
        sheet = wb.active  # 默认读取活动表单

        # 获取标题行（假设第一行为标题）
        headers = [cell.value for cell in sheet[1]]
        # 创建一个字典，将标题名称映射到列索引
        header_dict = {header: idx for idx, header in enumerate(headers)}

        # 读取数据，跳过标题行
        for row in sheet.iter_rows(min_row=2, values_only=True):
            # 提取各个字段的数据
            timestamp_s = int(row[header_dict['timestamp_s']])
            timestamp_ns = int(row[header_dict['timestamp_ns']])
            time_trimmed = float(row[header_dict['time_trimmed']])
            relative_time = float(row[header_dict['relative_time']])
            position_x = float(row[header_dict['position_x']])
            position_y = float(row[header_dict['position_y']])
            position_z = float(row[header_dict['position_z']])
            orientation_x = float(row[header_dict['orientation_x']])
            orientation_y = float(row[header_dict['orientation_y']])
            orientation_z = float(row[header_dict['orientation_z']])
            orientation_w = float(row[header_dict['orientation_w']])

            # 合并时间戳（秒和纳秒）
            timestamp_us = timestamp_s * 1_000_000 + timestamp_ns // 1_000
            timestamp = timestamp_us / 1_000_000  # 转换为秒的浮点数

            quat = [orientation_x, orientation_y, orientation_z, orientation_w]
            rotation = Rotation.from_quat(quat) # quaternion is scalar-last order – (x, y, z, w)
            euler = rotation.as_euler('zyx', degrees=False) # 将四元数转换为欧拉角，顺序为 'zyx' 对应于偏航、俯仰、滚转
            yaw = euler[0] # 提取绕 Z 轴的角度（偏航角）

            # 使用字典保存数据
            self.data.append({
                'timestamp_s': timestamp,
                # 'time_trimmed': time_trimmed,
                # 'relative_time': relative_time,
                'position': (position_x, position_y, position_z),
                'orientation': (orientation_x, orientation_y, orientation_z, orientation_w),
                'yaw': yaw
            })

    def __len__(self):
        """
        返回数据的总长度。
        """
        return len(self.data)

    def __iter__(self):
        """
        初始化迭代器。
        """
        self.current_index = 0  # 迭代开始时重置索引
        return self

    def __next__(self):
        """
        返回下一个批次的数据。
        """
        if self.current_index >= len(self.data):
            raise StopIteration
        start = self.current_index
        end = min(self.current_index + self.batch_size, len(self.data))
        self.current_index = end
        return self.data[start:end]


def main():
    import os

    # 获取当前 Python 文件的目录
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # 基于当前 Python 文件目录构建相对路径
    xlsx_file = os.path.join(current_dir, '../datasets/uwb/pose_uwb_in_velodyne0_kiss_icp_at_uwb_anchors.xlsx')  # NOTE：请根据实际文件名修改
    batch_size = 1  # 设置批量大小

    # 创建 PoseLoader 实例
    pose_loader = PoseLoader(xlsx_file, batch_size)

    # 遍历数据批次并打印
    for batch in pose_loader:
        for data in batch:
            print(f"Timestamp: {data['timestamp_s']} s")
            # print(f"Time Trimmed: {data['time_trimmed']} s")
            # print(f"Relative Time: {data['relative_time']} s")
            print(f"Position (x, y, z): {data['position']}")
            print(f"Orientation (x, y, z, w): {data['orientation']}")
            print(f"Yaw: {data['yaw']}")
            print('-' * 50)


if __name__ == "__main__":
    main()
