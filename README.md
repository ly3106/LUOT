# LUOT: LiDAR-UWB Object Tracking With Zero ID Switches and Centimeter-Level Precision
This is the repository for our paper [LUOT: LiDAR-UWB Object Tracking With Zero ID Switches and Centimeter-Level Precision](https://doi.org/10.1109/JIOT.2025.3608808). It was developed based on [SimpleTrack](https://github.com/tusen-ai/simpletrack). Following is its original README.md.

# SimpleTrack: Simple yet Effective 3D Multi-object Tracking

This is the repository for our paper [SimpleTrack: Understanding and Rethinking 3D Multi-object Tracking](https://arxiv.org/abs/2111.09621). We are still working on writing the documentations and cleaning up the code, but the following parts are sufficient for you to replicate the results in our paper. For more variants of the model, we have already moved all of our code onto the `dev` branch, so please feel free to check it out if you really need to delve deep recently. We will try our best to get everything ready as soon as possible.

If you find our paper or code useful for you, please consider cite us by:
```
@article{pang2021simpletrack,
  title={SimpleTrack: Understanding and Rethinking 3D Multi-object Tracking},
  author={Pang, Ziqi and Li, Zhichao and Wang, Naiyan},
  journal={arXiv preprint arXiv:2111.09621},
  year={2021}
}
```

<img src="docs/simpletrack_gif.gif">

- [ ] Accelerating the code, make the IoU/GIoU computation parallel.
- [ ] Add documentation for codebase.

## Installation

### Environment Requirements

`SimpleTrack` requires `python>=3.6` and the packages of `pip install -r requirements.txt`. For the experiments on Waymo Open Dataset, please install the devkit following the instructions at [waymo open dataset devkit](https://github.com/waymo-research/waymo-open-dataset).

### Installation

We implement the `SimpleTrack` algorithm as a library `mot_3d`. Please run `pip install -e ./` to install it locally.

## Demo and API Example

### Demo

We provide a demo based on the first sequence with ID `10203656353524179475_7625_000_7645_000` from the validation set of [Waymo Open Dataset](https://waymo.com/open/) and the detection from [CenterPoint](https://github.com/tianweiy/CenterPoint). (We are thankful and hope that we are not violating any terms here.)

First, download the [demo_data](https://www.dropbox.com/s/m8vt7t7tqofaoq2/demo_data.zip?dl=0) and extract it locally. It contains the necessary information and is already preprocessed according to [our preprocessing programs](./docs/data_preprocess.md). To run the demo, please run the following command. It will provide interactive visualization with `matplotlib.pyplt`. Therefore, it is recommended to run this demo locally.

```bash
python tools/demo.py \
    --name demo \
    --det_name cp \
    --obj_type vehicle \
    --config_path configs/waymo_configs/vc_kf_giou.yaml \
    --data_folder ./demo_data/ \
    --visualize
```

An example output for the visualization is the following figure.

<img width=70% src="docs/demo.png" >

In the visualization, the red bounding boxes are the output tracking results with their IDs. The blue ones are the tracking results that are not output due to low confidence score. The green ones are the detection bounding boxes with scores. The black ones are the ground truth bounding boxes.

### API Example

The most important function is `tracker.frame_mot()`. An object of `MOTModel` iteratively digests the information from each frame `FrameData` and infers the tracking result on each frame.

## Inference on Waymo Open Dataset and nuScenes

Refer to the documentation of [Waymo Open Dataset Inference](./docs/waymo.md) and [nuScenes Inference](./docs/nuScenes.md). **Important: please rigorously follow the config file path and instructions in the documentation to reproduce the results.**

The detailed metrics and files are at [Dropbox Link](https://www.dropbox.com/sh/2zcpf7wyho7x21q/AABRtGP75KHghr0wyoVqzFFXa?dl=0), Waymo Open Dataset in [Dropbox link](https://www.dropbox.com/sh/u6o8dcwmzya04uk/AAAUsNvTt7ubXul9dx5Xnp4xa?dl=0), nuScenes in [Dropbox Link](https://www.dropbox.com/sh/8906exnes0u5e89/AAD0xLwW1nq_QiuUBaYDrQVna?dl=0).

For the metrics on test set, please refer to our paper or the leaderboard.

## Related Documentations

To enable the better usages of our `mot_3d` library, we provide a list useful documentations, and will add more in the future.

* [Read and Use the Configurations](./docs/config.md). We explain how to specify the behaviors of trackers in this documentation, such as two-stage association, the thresholds for association, etc.
* [Format of Output](./docs/output_format.md). We explain the output format for the APIs in `SimpleTrack`, so that you may directly use the functions provided. (in progress)
* Visualization with `mot_3d` (in progress)
* Structure of `mot_3d` (in progress)

# Added by LUOT
# Additional Requierments
You also need install other library as followings
```shell
pip install openpyxl
pip install pandas
pip install csaps
pip install seaborn
```

# Run LUOT
If you have created a evironment of anaconda named `LUOT`, you can run the following instructions
```shell
conda activate LUOT
cd ./SimpleTrack/
python ./tools/main_kitti_uwb.py
```

运行结束之后会打印下面的报错，可以忽略它，它是数据集适配不彻底导致的，不影响算法的运行效果。
```shell
…
Traceback (most recent call last):
  File "./tools/main_kitti_uwb.py", line 1950, in <module>
    det_data_folder, result_folder, args.start_frame, 0, 1)
  File "./tools/main_kitti_uwb.py", line 1914, in main
    img_folder, visualize=args.visualize)
TypeError: 'NoneType' object is not iterable
```
算法运行效果图在这里：
```shell
./figures
```

# 自定义数据集
由于LUOT使用UWB数据，因此需要将包含UWB测距数据的自定义数据集改为支持的数据集格式。

1. 目标检测算法生成点云的KITTI格式的检测结果。

先使用`LUGOTv2`制作对应的`.npz`文件
然后运行`preprocessing`下对应的工具，本处为`kitti_data`下的工具

2. `detection.py`将逐帧 KITTI 检测结果转换为 NPZ 的预处理脚本
```shell
cd /home/bit202/Programs/SimpleTrack
python preprocessing/kitti_data/dectection.py \
--pred_dir datasets/kitti/detection/detector/dets/pred_instances_3d \
--calib_file datasets/kitti/calib_info/scene-0001.npz \
--ego_file datasets/kitti/ego_info/scene-0001.npz \
--output_file ./preprocessing/kitti_data/dets_scene-0001.npz
```
3. `time_stamp.py`
需要在ROS1环境下操作
```shell
python preprocessing/kitti_data/time_stamp.py
```
程序会读取ZVISION点云topic生成每一帧点云的时间戳保存到主目录下的`timestamps.json`中，将其拷贝到[ts_info](datasets/kitti/ts_info)，并根据ZVISION对齐的时间戳进行裁剪使此处的时间戳也对齐。记住此时对齐起止时间戳对应的点云帧索引（从0开始）
3. [raw_pc.py](preprocessing/kitti_data/raw_pc.py)
运行之前修改`--start_index`和`--end_index`参数为上一步确定的“起止时间戳对应的点云帧索引”。
运行在python3下，完毕之后在打印信息中获得存储路径，并将文件修改为`scene-0001.npz`
4. [token_info.py](preprocessing/kitti_data/token_info.py)
运行完毕之后在打印信息中获得存储路径，并将文件修改为`scene-0001.json`，根据上一步确定的“起止时间戳对应的点云帧索引”裁剪文件内的文件名。

# 拟合数据
1. 运行[get_npz_target_from_dets.py](tools/get_npz_target_from_dets.py)从SimpleTrack结果npz文件获得原始数据全局的npz文件
2. 运行[get_npz_target_for_smoothing_spline_fit.py](tools/get_npz_target_for_smoothing_spline_fit.py)进行拟合

其会保存fitted_bboxes.npz



