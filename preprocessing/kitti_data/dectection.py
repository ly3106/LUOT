import numpy as np
import os
import argparse
from scipy.spatial.transform import Rotation as R


def load_kitti_detection(file_path):
    detections = []
    with open(file_path, 'r') as f:
        for line in f:
            parts = line.strip().split(' ')
            obj_type = parts[0]
            bbox = list(map(float, parts[4:8]))  # 2D bbox
            dimensions = list(map(float, parts[8:11]))  # 3D bbox dimensions h,w,l
            location = list(map(float, parts[11:14]))  # location x,y,z
            rotation_y = float(parts[14])  # rotation around Y-axis
            score = float(parts[15]) if len(parts) > 15 else 1.0
            detections.append({
                'type': obj_type,
                'bbox': bbox,
                'dimensions': dimensions,
                'location': location,
                'rotation_y': rotation_y,
                'score': score
            })
    return detections


def apply_transform(location, rotation, transform):
    # Apply rotation and then translation
    r = R.from_quat(transform[3:])  # [qx, qy, qz, qw]
    rotated_location = r.apply(location)
    transformed_location = rotated_location + np.array(transform[:3])  # [x, y, z]
    return transformed_location


def convert_to_world(detections, calib_info, ego_info):
    world_detections = []
    for det in detections:
        location_vehicle = apply_transform(det['location'], det['rotation_y'], calib_info)
        location_world = apply_transform(location_vehicle, 0, ego_info)

        # 物体的旋转四元数
        object_rotation_quat = R.from_euler('y', det['rotation_y']).as_quat()

        # 应用自车旋转
        ego_rotation = R.from_quat(ego_info[3:])
        world_rotation = ego_rotation * R.from_quat(object_rotation_quat)

        # world_detections.append({
        #     'translation': location_world,
        #     'size': det['dimensions'][::-1],  # TODO： Convert to l,w,h order
        #     'rotation': world_rotation.as_quat(),
        #     'detection_score': det['score']
        # })

        world_detections.append(list(location_world) + list(det['dimensions'][::-1]) + list(world_rotation.as_quat()) + [
            det['score']])

    return world_detections

def save_to_npz(output_file, world_detections, types):
    bboxes = []
    # for det in world_detections:
    #     bbox = np.concatenate([
    #         det['translation'],  # x, y, z
    #         det['size'],         # l, w, h
    #         det['rotation'],     # qx, qy, qz, qw
    #         [det['detection_score']]  # score, needs to be a list for concatenation
    #     ])
    #     bboxes.append(bbox)

    bboxes = np.array(world_detections, dtype=object)  # 将列表转换为numpy数组
    types = np.array(types, dtype=object)

    np.savez(output_file,
             bboxes=bboxes,
             types=types)



def main(pred_dir, calib_file, ego_file, output_file):
    calib_info = np.load(calib_file)
    ego_info = np.load(ego_file)

    types = []
    world_detections = []

    for filename in sorted(os.listdir(pred_dir)):
        if filename.endswith('.txt'):
            filename_num = str(int(filename.split('.')[0]))
            if int(filename.split('.')[0]) >= 2226 : break # TODO:
            detections = load_kitti_detection(os.path.join(pred_dir, filename))
            types.append([det['type'] for det in detections])
            world_detections.append(
                convert_to_world(detections, calib_info[filename_num], ego_info[filename_num]))

    save_to_npz(output_file, world_detections, types)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert KITTI detections to world coordinates.")
    parser.add_argument('--pred_dir', type=str, default='../../datasets/kitti/detection/pointpillars/dets/pred_instances_3d',
                        help='Directory containing KITTI format detection results')
    parser.add_argument('--calib_file', type=str, default='../../datasets/kitti/calib_info/scene-0001.npz', help='Calibration file') # TODO：还差 velo2cam的calib信息
    parser.add_argument('--ego_file', type=str, default='../../datasets/kitti/ego_info/scene-0001.npz', help='Ego information file')
    parser.add_argument('--output_file', type=str, default='../../datasets/kitti/detection/pointpillars/dets/scene-0001.npz', help='Output file')

    args = parser.parse_args()

    main(args.pred_dir, args.calib_file, args.ego_file, args.output_file)
