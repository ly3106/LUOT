import openpyxl


class UwbLoader:
    def __init__(self, xlsx_file, anchor_positions, batch_size=1):
        self.xlsx_file = xlsx_file
        self.anchor_positions = anchor_positions
        self.batch_size = batch_size
        self.data = []
        self._load_xlsx()
        self.current_index = 0  # 用于 next 方法的当前索引

    def _load_xlsx(self):
        wb = openpyxl.load_workbook(self.xlsx_file)
        sheet = wb.active  # 默认读取活动表单
        # 获取标题行（假设第一行为标题）
        headers = [cell.value for cell in sheet[1]]
        # 创建一个字典，将标题名称映射到列索引
        header_dict = {header: idx for idx, header in enumerate(headers)}
        # 读取数据，跳过标题行
        for row in sheet.iter_rows(min_row=2, values_only=True):
            # 通过标题名称获取列数据
            timestamp_s = int(row[header_dict['timestamp_s']])
            timestamp_ns = int(row[header_dict['timestamp_ns']])
            timestamp_us = timestamp_s * 1_000_000 + timestamp_ns // 1_000
            timestamp_s_ = timestamp_us / 1_000_000
            distances = [float(row[header_dict[f'distance{j + 1}_m']]) for j in range(len(self.anchor_positions))]

            # 使用字典保存数据
            self.data.append({
                'timestamp_s': timestamp_s_,
                'distances': distances
            })

    def __len__(self):
        return len(self.data)

    def __iter__(self):
        self.current_index = 0  # 迭代开始时重置索引
        return self

    def __next__(self):
        if self.current_index >= len(self.data):
            raise StopIteration
        start = self.current_index
        end = min(self.current_index + self.batch_size, len(self.data))
        self.current_index = end
        return self.data[start:end]


def main():
    import os
    # 获取当前Python文件的目录
    current_dir = os.path.dirname(__file__)
    # 基于当前Python文件目录构建相对路径
    xlsx_file = os.path.join(current_dir, '../datasets/uwb/uwb_distances.xlsx')
    anchor_positions = [(0.0, -0.475, 0.0), (0.0, 0.475, 0.0)]  # 示例锚点位置
    batch_size = 1  # 设置批量大小

    data_loader = UwbLoader(xlsx_file, anchor_positions, batch_size)

    for batch in data_loader:
        for data in batch:
            print(f"Timestamp (s): {data['timestamp_s']}, Distances: {data['distances']}")


if __name__ == "__main__":
    main()
