import os
import numpy as np
import argparse

parser = argparse.ArgumentParser(description='Convert and merge KITTI point cloud bin files to a single npz file.')
parser.add_argument('--pointcloud_bin_folder', type=str, default='../../datasets/kitti/pc/bin/',
                    help='Folder containing the KITTI point cloud bin files.')
parser.add_argument('--output_folder', type=str, default='../../datasets/kitti/pc/raw_pc/',
                    help='Folder to save the merged npz file.')
parser.add_argument('--start_index', type=int, default=1, # NOTE: 47 for LOAM+LeGO-LOAM. 1st index = 0.
                    help='Start index of the files to be processed (inclusive).')
parser.add_argument('--end_index', type=int, default=2272, # NOTE: None
                    help='End index of the files to be processed (inclusive). If not specified, process till the end.')
args = parser.parse_args()

def load_pc_bin(path):
    """ Load KITTI point cloud bin file """
    pc = np.fromfile(path, dtype=np.float32).reshape(-1, 4)
    return pc

def save_npz(pc_data, save_path):
    """ Save point cloud as npz file """
    np.savez_compressed(save_path, **pc_data)

def main(pointcloud_bin_folder, output_folder, start_index, end_index):
    """ Main function to process and merge selected bin files in the specified folder """
    files = sorted([f for f in os.listdir(pointcloud_bin_folder) if f.endswith('.bin')])

    total_files = len(files)
    if end_index is None or end_index >= total_files:
        end_index = total_files - 1

    selected_files = files[start_index:end_index+1]

    # Print details for verification
    print(f"Total files in folder: {total_files}")
    print(f"Selected file index range ∈ [{start_index}, {end_index}]")
    if selected_files:
        print(f"Selected file name ∈ [{selected_files[0]}, {selected_files[-1]}]")
    print(f"Total files selected for processing: {len(selected_files)}")
    print(f"Files not used before range: {start_index}")
    print(f"Files not used after range: {total_files - end_index - 1}")

    pc_data = {}
    for i, file in enumerate(selected_files):
        bin_path = os.path.join(pointcloud_bin_folder, file)

        # Load point cloud from bin file
        pc = load_pc_bin(bin_path)

        # Store the point cloud data in a dictionary
        pc_data[f'{i}'] = pc

        print(f'Loaded {bin_path}')

    # Generate the output npz file path
    output_filename = os.path.basename(os.path.normpath(pointcloud_bin_folder)) + '.npz'
    npz_path = os.path.join(output_folder, output_filename)

    # Create output directory if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)

    # Save all point clouds as a single npz file
    save_npz(pc_data, npz_path)

    print(f'Saved merged point cloud data to {npz_path}')

if __name__ == '__main__':
    main(args.pointcloud_bin_folder, args.output_folder, args.start_index, args.end_index)
