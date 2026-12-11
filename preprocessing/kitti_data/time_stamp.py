#!/usr/bin/env python
# -*- coding: utf-8 -*-

import rosbag
import json
import argparse
from sensor_msgs.msg import PointCloud2


def read_bag_and_get_timestamps(bag_file, topic_name, timestamp_source):
    """
    This function reads a ROS bag file and retrieves the timestamps of the PointCloud2 messages.

    该函数读取ROS bag文件并检索PointCloud2消息的时间戳。

    Parameters:
    bag_file (str): Path to the ROS bag file.
                    ROS bag文件的路径。
    topic_name (str): Name of the topic to read from.
                      要读取的主题名称。
    timestamp_source (str): Source of the timestamp to use ('bag' or 'topic').
                            时间戳来源 ('bag' 或 'topic')。

    Returns:
    list of int: List of timestamps in microseconds.
                 包含微秒级时间戳的列表。
    """
    bag = rosbag.Bag(bag_file)
    timestamps = []

    total_messages = bag.get_message_count(topic_filters=[topic_name])
    message_counter = 0

    for topic, msg, t in bag.read_messages(topics=[topic_name]):
        if timestamp_source == 'topic':
            timestamp_ns = msg.header.stamp.to_nsec()
        else:
            timestamp_ns = t.to_nsec()

        timestamps.append(timestamp_ns // 1000)  # 记录消息的时间戳，并转换为微秒
        message_counter += 1
        # if message_counter % 100 == 0:
        print("Processed {}/{} messages... Bag timestamp: {} ns, Topic timestamp: {} ns".format(
            message_counter, total_messages, t.to_nsec(), msg.header.stamp.to_nsec()))

    bag.close()
    print("Finished processing {} messages.".format(total_messages))
    return timestamps


def save_timestamps_to_json(timestamps, output_file):
    """
    Save the list of timestamps to a JSON file.

    将时间戳列表保存到JSON文件。

    Parameters:
    timestamps (list of int): List of timestamps in microseconds.
                              包含微秒级时间戳的列表。
    output_file (str): Path to the output JSON file.
                       输出JSON文件的路径。
    """
    with open(output_file, 'w') as f:
        json.dump(timestamps, f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract timestamps from a ROS bag file.")
    parser.add_argument('--bag_file', type=str, default="datasets/kitti/custome.bag",
                        help="Path to the ROS bag file. (Default: %(default)s)")
    parser.add_argument('--topic_name', type=str, default="/zvision_lidar_points",
                        help="Name of the topic to read from. (Default: %(default)s)")
    parser.add_argument('--output_file', type=str, default="timestamps.json",
                        help="Path to the output JSON file. (Default: %(default)s)")
    parser.add_argument('--timestamp_source', type=str, choices=['bag', 'topic'], default='bag',
                        help="Source of the timestamp to use ('bag' or 'topic'). (Default: %(default)s)")

    args = parser.parse_args()

    timestamps = read_bag_and_get_timestamps(args.bag_file, args.topic_name, args.timestamp_source)
    save_timestamps_to_json(timestamps, args.output_file)

    print("Timestamps saved to {}".format(args.output_file))