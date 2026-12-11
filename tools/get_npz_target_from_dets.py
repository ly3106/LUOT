
"""
本程序通过比较结果 npz 文件中 `bbox` 中的 `score` 与原始 npz 文件中的低精度 KITTI 原始 3D 目标检测结果中的 `score`，
将具有相同 `score` 的数据视为同一个检测目标。
然后，将原始 npz 文件中的 `bboxes` 数据转换并替换结果 npz 文件中的数据，
最终输出一个新的 npz 文件。
"""


import numpy as np
import os
import json
from scipy.spatial.transform import Rotation as R
import argparse
from pathlib import Path


def load_result_npz(result_npz_path):
    # 加载结果npz文件
    result_data = np.load(result_npz_path, allow_pickle=True)
    ids = result_data['ids']
    bboxes = result_data['bboxes']
    # states = result_data['states']
    types = result_data['types']
    return ids, bboxes, types


def load_original_npz(original_npz_path):
    # 加载原始npz文件
    original_data = np.load(original_npz_path, allow_pickle=True)
    original_bboxes = original_data['bboxes']
    return original_bboxes


def match_bboxes(ids, result_bboxes, types, original_bboxes):
    # 匹配结果和原始npz中的bbox，基于score进行匹配
    matched_bboxes = []
    matched_ids = []
    matched_types = []

    # 同步遍历结果npz和原始npz中的bbox
    for result_frame_ids, result_frame_bboxes, result_frame_types, original_frame_bboxes in zip(ids, result_bboxes, types, original_bboxes):
        matched_frame_bboxes = []
        matched_frame_ids = []
        matched_frame_types = []

        # 对应位置的bbox比较
        for result_id, result_bbox, result_type in zip(result_frame_ids, result_frame_bboxes, result_frame_types):
            result_score = result_bbox[7]  # 从结果npz中的bbox获取score
            for original_bbox in original_frame_bboxes:
                try:
                    original_score = original_bbox[10]  # 从原始npz中的bbox获取score
                except (IndexError, TypeError) as e:
                    print(f"Skipping invalid bbox: {e}")
                    break

                if result_score == original_score: # np.isclose(result_score, original_score, atol=1e-2):  # 基于score匹配
                    r = R.from_quat(
                        [original_bbox[7], original_bbox[8], original_bbox[9], original_bbox[6]])  # scalar-last (x, y, z, w) format
                    yaw = r.as_euler('zyx', degrees=False)[0]  # 这里返回的是偏航角（绕z轴的旋转）弧度
                    # 将原始npz中的bbox数据转为结果npz的格式
                    matched_bbox = [
                        original_bbox[0],  # x
                        original_bbox[1],  # y
                        original_bbox[2],  # z
                        yaw,  # 偏航角 o
                        original_bbox[4],  # l
                        original_bbox[3],  # w
                        original_bbox[5],  # h
                        original_bbox[10],  # score
                    ]
                    matched_frame_bboxes.append(matched_bbox)
                    matched_frame_ids.append(result_id)
                    matched_frame_types.append(result_type)
                    break
        matched_bboxes.append(matched_frame_bboxes)
        matched_ids.append(matched_frame_ids)
        matched_types.append(matched_frame_types)
    return matched_ids, matched_bboxes, matched_types


def save_new_npz(output_path, ids, matched_bboxes, matched_types):
    ids = np.array(ids, dtype=object)  # 如果 ids 是不规则的，可以设置 dtype=object
    matched_bboxes = np.array(matched_bboxes, dtype=object)  # 如果 matched_bboxes 是不规则的
    matched_types = np.array(matched_types, dtype=object)  # 如果 matched_types 是不规则的
    # 保存新的npz文件
    np.savez(output_path, ids=ids, bboxes=matched_bboxes, types=matched_types)


def main(data_folder, result_npz_path=None):
    data_root = Path(data_folder).expanduser().resolve()
    project_root = Path(__file__).resolve().parents[1]

    # 已有跟踪结果：默认使用原来的实验结果，也允许通过参数指定
    if result_npz_path is None:
        result_npz_path = (
            project_root
            / "mot_results/kitti_uwb"
            / "debug_3_切换为KISS-ICP/summary/car/scene-0001.npz"
        )
    else:
        result_npz_path = Path(result_npz_path).expanduser().resolve()

    # 原始检测结果与输出文件均基于 data_folder
    original_npz_path = (
        data_root / "detection" / "detector" / "dets" / "scene-0001.npz"
    )
    output_npz_path = data_root / "detection/detector/dets/smoothing_spline_fitting_results.npz"

    # 加载结果npz
    ids, result_bboxes, types = load_result_npz(result_npz_path)

    # 加载原始npz
    original_bboxes = load_original_npz(original_npz_path)

    # 匹配结果与原始数据
    matched_ids, matched_bboxes, matched_types = match_bboxes(ids, result_bboxes, types, original_bboxes)

    # 保存新的npz文件
    save_new_npz(output_npz_path, matched_ids, matched_bboxes, matched_types)
    print(f"新文件已保存到: {output_npz_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_folder",
        type=str,
        default="./datasets/kitti",
        help="KITTI 数据根目录",
    )
    parser.add_argument(
        "--result_npz_path",
        type=str,
        default=None,
        help="已有跟踪结果 NPZ；不指定时使用默认实验结果",
    )
    args = parser.parse_args()

    main(args.data_folder, args.result_npz_path)
