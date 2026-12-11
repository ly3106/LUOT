import os
import json
import argparse

# 创建解析器
# Create the parser
parser = argparse.ArgumentParser(description="Generate JSON file containing filenames in a specified directory")

# 添加参数
# Add arguments
parser.add_argument('--input', type=str, default='../../datasets/kitti/pc/bin',
                    help='Input directory path (default: ./datasets/kitti/pc/bin)')
parser.add_argument('--output', type=str, default='../../datasets/kitti/token_info/file_names.json',
                    help='Output JSON file path (default: ./datasets/kitti/token_info/file_names.json)')

# 解析参数
# Parse arguments
args = parser.parse_args()

# 获取输入输出路径
# Get input and output paths
input_path = args.input
output_path = args.output

# 获取文件夹下所有文件的文件名
# Get all filenames in the directory
file_names = [f for f in os.listdir(input_path) if os.path.isfile(os.path.join(input_path, f))]

# 将文件名列表转换为JSON格式
# Convert the list of filenames to JSON format
json_data = json.dumps(file_names, indent=4)

# 将JSON数据写入文件
# Write JSON data to file
with open(output_path, "w") as json_file:
    json_file.write(json_data)

print(f"文件名已成功写入 {output_path}")
print(f"Filenames have been successfully written to {output_path}")
