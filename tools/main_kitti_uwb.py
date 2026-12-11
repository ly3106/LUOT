""" inference on the kitti dataset with uwb data
"""
import os, numpy as np, argparse, json, sys, numba, yaml, multiprocessing, shutil

from prompt_toolkit.key_binding.bindings.named_commands import self_insert

import mot_3d.visualization as visualization, mot_3d.utils as utils
from configs.kitti_uwb_configs.config import SensorType, UwbBaseline, VehicleParams, FitPUwb
from mot_3d.data_protos import BBox, Validity
from mot_3d.mot import MOTModel
from mot_3d.frame_data import FrameData
from data_loader import KittiLoader, UwbLoader, PoseLoader, KittiUwbLoader
from pyquaternion import Quaternion
from nuscenes.utils.data_classes import Box # FIXME: 应该修改或移除
import matplotlib.pyplot as plt
from get_npz_target_for_smoothing_spline_fit import get_fitting_results, fit_smoothing_spline
from tools.nuscenes_result_creation import bbox_array2nuscenes_format
import seaborn as sns
import pandas as pd
from itertools import cycle, islice
from mot_3d.motion_model.bilateration import get_global_xy
import matplotlib.collections as mcoll
import matplotlib.gridspec as gridspec
from matplotlib.patches import Rectangle, ConnectionPatch
from matplotlib.font_manager import FontProperties
import time

parser = argparse.ArgumentParser()
# running configurations
parser.add_argument('--name', type=str, default='debug')
parser.add_argument('--det_name', type=str, default='detector')
parser.add_argument('--process', type=int, default=1)
parser.add_argument('--visualize', action='store_false', default=True) # FIXME: true False
parser.add_argument('--start_frame', type=int, default=0, help='start at a middle frame for debug')
parser.add_argument('--obj_types', default='car,pedestrian,cyclist')
# paths
parser.add_argument('--config_path', type=str, default='configs/kitti_uwb_configs/giou.yaml',
                    help='config file path, follow the path in the documentation')
parser.add_argument('--result_folder', type=str, default='./mot_results/kitti_uwb/')
parser.add_argument('--data_folder', type=str, default='./datasets/kitti/')
parser.add_argument('--uwb_xlsx_file', type=str, default='./datasets/uwb/uwb_distances.xlsx')
parser.add_argument('--anchor_pose_xlsx_file', type=str, default='./datasets/uwb/pose_uwb_in_velodyne0_kiss_icp_at_uwb_anchors.xlsx')
args = parser.parse_args()


def kitti_array2mot_bbox(b): # TODO: 名字改了
    kitti_box = Box(b[:3], b[3:6], Quaternion(b[6:10])) # TODO: 名字改了
    mot_bbox = BBox(
        x=kitti_box.center[0], y=kitti_box.center[1], z=kitti_box.center[2],
        w=kitti_box.wlh[0], l=kitti_box.wlh[1], h=kitti_box.wlh[2],
        o=kitti_box.orientation.yaw_pitch_roll[0]
    )
    if len(b) == 11:
        mot_bbox.s = b[-1]
    return mot_bbox

def load_gt_bboxes(data_folder, type_token, segment_name):
    gt_info = np.load(os.path.join(data_folder, 'gt_info', '{:}.npz'.format(segment_name)), allow_pickle=True)
    ids, inst_types, bboxes = gt_info['ids'], gt_info['types'], gt_info['bboxes']

    mot_bboxes = list()
    for _, frame_bboxes in enumerate(bboxes):
        mot_bboxes.append([])
        for _, b in enumerate(frame_bboxes):
            mot_bboxes[-1].append(BBox.bbox2array(kitti_array2mot_bbox(b)))
    gt_ids, gt_bboxes = utils.inst_filter(ids, mot_bboxes, inst_types,
                                          type_field=type_token, id_trans=True)
    return gt_bboxes, gt_ids


class LidarUWBPlotter0:
    def __init__(self, data_tracked, data_when_lidar, lidar_fitted):
        """
        初始化时传入三个数据：
         - data_tracked: 每一项格式为 [timestamp, state, bbox]
         - data_when_lidar: 每一项格式为 [timestamp, measurement, bbox]
         - lidar_fitted: (timestamps_fit, bboxes_fit, ids_fit, splines)
        """
        # 存储原始数据
        self.data_tracked = np.array(data_tracked, dtype=object)
        self.data_when_lidar = np.array(data_when_lidar, dtype=object)
        self.timestamps_fit, self.bboxes_fit, self.ids_fit, self.splines = lidar_fitted
        self.bboxes_fit = np.array(self.bboxes_fit)
        self.z_his_uwb = None
        self.z_uwb_tracked = None
        self.uwb_pose_xyyaw = None

        # 数据预处理
        self._prepare_data()

    def _prepare_data(self):
        # 处理 data_tracked 数据
        self.timestamps_s = self.data_tracked[:, 0]
        self.timestamps_s = self.timestamps_s.astype(float)
        self.states_tracked = np.stack(self.data_tracked[:, 1], axis=0)
        self.states_tracked = np.squeeze(self.states_tracked, axis=-1)
        self.bbox_tracked = np.stack(self.data_tracked[:, 2], axis=0)
        self.bbox_tracked = np.squeeze(self.bbox_tracked, axis=-1)

        # 处理 data_when_lidar 数据
        self.timestamps_lidar = self.data_when_lidar[:, 0]
        self.timestamps_lidar = self.timestamps_lidar.astype(float)
        self.measurement_when_lidar = np.stack(self.data_when_lidar[:, 1], axis=0)
        self.measurement_when_lidar = np.squeeze(self.measurement_when_lidar, axis=-1)
        self.bbox_tracked_l_measure = np.stack(self.data_when_lidar[:, 2], axis=0)
        self.bbox_tracked_l_measure = np.squeeze(self.bbox_tracked_l_measure, axis=-1)

        # 找到 data_tracked 与 fitted 数据的交集及其索引
        intersection, idx_t_trk, idx_t_fit = np.intersect1d(self.timestamps_s, self.timestamps_fit, return_indices=True)
        self.intersection = intersection
        self.states_tracked = self.states_tracked[idx_t_trk]
        self.bbox_tracked = self.bbox_tracked[idx_t_trk]
        self.bboxes_fit_tracked = self.bboxes_fit[idx_t_fit]

        # 找到 data_when_lidar 与 fitted 数据的交集及其索引
        intersection_lidar, idx_lidar, idx_t_fit_lidar = np.intersect1d(self.timestamps_lidar, self.timestamps_fit,
                                                                        return_indices=True)
        self.intersection_lidar = intersection_lidar
        self.measurement_when_lidar = self.measurement_when_lidar[idx_lidar]
        self.bbox_tracked_l_measure = self.bbox_tracked_l_measure[idx_lidar]
        self.bboxex_fit_lidar = self.bboxes_fit[idx_t_fit_lidar]

    def prepare_uwb_data(self, z_his_uwb):
        z_his_uwb = np.array(z_his_uwb, dtype=object)
        timestamps_uwb, z_uwb_raw, uwb_pose_xyyaw, z_uwb_tracked, is_outlier = z_his_uwb.T

        timestamps_uwb = timestamps_uwb.astype(float)
        z_uwb_raw = np.stack(z_uwb_raw, axis=0)
        z_uwb_raw = np.squeeze(z_uwb_raw, axis=-1)
        z_uwb_tracked = np.stack(z_uwb_tracked, axis=0)
        z_uwb_tracked = np.squeeze(z_uwb_tracked, axis=-1)
        uwb_pose_xyyaw = np.stack(uwb_pose_xyyaw, axis=0)
        is_outlier = is_outlier.astype(bool)

        DELTA_H = VehicleParams.DELTA_H.value
        A1A2_HALF = UwbBaseline.A1A2_HALF.value
        x1_tag, y1_tag = get_global_xy(z_uwb_raw[:,0], z_uwb_raw[:,1], uwb_pose_xyyaw, DELTA_H, A1A2_HALF)
        self.xy_his_uwb = np.column_stack((x1_tag, y1_tag))
        x1_tag, y1_tag = get_global_xy(z_uwb_tracked[:,0], z_uwb_tracked[:,1], uwb_pose_xyyaw, DELTA_H, A1A2_HALF)
        self.xy_uwb_tracked = np.column_stack((x1_tag, y1_tag))

        time_in = timestamps_uwb[~is_outlier]
        x_in, y_in = self.xy_his_uwb[~is_outlier].T
        fitted_x, _, _ = fit_smoothing_spline(time_in, x_in, time_in, FitPUwb.X.value)
        fitted_y, _, _ = fit_smoothing_spline(time_in, y_in, time_in, FitPUwb.Y.value)

        xy_uwb_tracked_valid = self.xy_uwb_tracked[~is_outlier]
        fitted_xy = np.column_stack((fitted_x, fitted_y))
        self.xy_uwb_res = xy_uwb_tracked_valid - fitted_xy
        pass


    def _set_plot_defaults(self):
        # 设置全局网格、刻度方向以及颜色和线型循环
        plt.rc('axes', grid=True)
        plt.rc('xtick', direction='in')
        plt.rc('ytick', direction='in')
        colors = plt.get_cmap('Set1').colors
        linestyles = ['-', '--', '-.', ':']
        linestyle_cycle = list(islice(cycle(linestyles), len(colors)))
        plt.rcParams['axes.prop_cycle'] = (plt.cycler('color', colors) +
                                           plt.cycler('linestyle', linestyle_cycle))

    def _reset_plot_defaults(self):
        # 重置颜色与线型设置
        plt.rcParams['axes.prop_cycle'] = plt.rcParamsDefault['axes.prop_cycle']

    def plot_residuals_fig1(self):
        """
        绘制单幅图：x方向残差对比（图例包含 LiDAR Raw、Tracked BBox、states_tracked x、bbox_tracked_l_measure x）
        """
        self._set_plot_defaults()
        fig = plt.figure(figsize=(8.27, 4))
        plt.plot(self.intersection_lidar[5:],
                 self.measurement_when_lidar[5:, 0] - self.bboxex_fit_lidar[5:, 0],
                 label='LiDAR Raw')
        plt.plot(self.intersection[5:],
                 self.bbox_tracked[5:, 0] - self.bboxes_fit_tracked[5:, 0],
                 label='Tracked BBox')
        plt.plot(self.intersection[5:],
                 self.states_tracked[5:, 0] - self.bboxes_fit_tracked[5:, 0],
                 label='states_tracked x')
        plt.plot(self.intersection_lidar[5:],
                 self.bbox_tracked_l_measure[5:, 0] - self.bboxex_fit_lidar[5:, 0],
                 label='bbox_tracked_l_measure x')
        plt.legend(ncol=4)
        plt.xlabel('Time (s)')
        plt.ylabel('$x$ Residual (m)')
        plt.title('(a)')
        plt.grid(True)
        plt.tight_layout()
        self._reset_plot_defaults()

    def plot_residuals_subplots(self):
        """
        绘制4幅子图，分别展示 x, y, z, psi 的残差对比
        """
        self._set_plot_defaults()
        fig, (ax_x, ax_y, ax_z, ax_psi) = plt.subplots(4, 1, figsize=(8.27, 8))

        # x残差
        ax_x.plot(self.intersection_lidar[5:],
                  self.measurement_when_lidar[5:, 0] - self.bboxex_fit_lidar[5:, 0],
                  label='LiDAR Raw')
        ax_x.plot(self.intersection[5:],
                  self.bbox_tracked[5:, 0] - self.bboxes_fit_tracked[5:, 0],
                  label='Tracked BBox')
        ax_x.plot(self.intersection_lidar[5:],
                  self.bbox_tracked_l_measure[5:, 0] - self.bboxex_fit_lidar[5:, 0],
                  label='Tracked BBox with Raw $l$')
        ax_x.set_xlabel('Time (s)')
        ax_x.set_ylabel('$x$ Residual (m)')
        ax_x.set_title('(a)')
        ax_x.legend(ncol=3)
        ax_x.grid(True)

        # y残差
        ax_y.plot(self.intersection_lidar[5:],
                  self.measurement_when_lidar[5:, 1] - self.bboxex_fit_lidar[5:, 1],
                  label='LiDAR Raw')
        ax_y.plot(self.intersection[5:],
                  self.bbox_tracked[5:, 1] - self.bboxes_fit_tracked[5:, 1],
                  label='Tracked BBox')
        ax_y.plot(self.intersection_lidar[5:],
                  self.bbox_tracked_l_measure[5:, 1] - self.bboxex_fit_lidar[5:, 1],
                  label='Tracked BBox with Raw $l$')
        ax_y.set_xlabel('Time (s)')
        ax_y.set_ylabel('$y$ Residual (m)')
        ax_y.set_title('(b)')
        ax_y.legend(ncol=3)
        ax_y.grid(True)

        # z残差
        ax_z.plot(self.intersection_lidar[5:],
                  self.measurement_when_lidar[5:, 2] - self.bboxex_fit_lidar[5:, 2],
                  label='LiDAR Raw')
        ax_z.plot(self.intersection[5:],
                  self.bbox_tracked[5:, 2] - self.bboxes_fit_tracked[5:, 2],
                  label='Tracked BBox')
        ax_z.plot(self.intersection_lidar[5:],
                  self.bbox_tracked_l_measure[5:, 2] - self.bboxex_fit_lidar[5:, 2],
                  label='Tracked BBox with Raw $l$')
        ax_z.set_xlabel('Time (s)')
        ax_z.set_ylabel('$z$ Residual (m)')
        ax_z.set_title('(c)')
        ax_z.legend(ncol=3)
        ax_z.grid(True)

        # psi残差
        ax_psi.plot(self.intersection_lidar[5:],
                    self.measurement_when_lidar[5:, 3] - self.bboxex_fit_lidar[5:, 3],
                    label='LiDAR Raw')
        ax_psi.plot(self.intersection[5:],
                    self.bbox_tracked[5:, 3] - self.bboxes_fit_tracked[5:, 3],
                    label='Tracked BBox')
        ax_psi.plot(self.intersection_lidar[5:],
                    self.bbox_tracked_l_measure[5:, 3] - self.bboxex_fit_lidar[5:, 3],
                    label='Tracked BBox with Raw $l$')
        ax_psi.set_xlabel('Time (s)')
        ax_psi.set_ylabel('$\psi$ Residual (rad)')
        ax_psi.set_title('(d)')
        ax_psi.legend(ncol=3)
        ax_psi.grid(True)

        plt.tight_layout()
        self._reset_plot_defaults()

    def plot_positions(self):
        """
        绘制位置和航向角随时间的变化图（4幅子图）
        """
        self._set_plot_defaults()
        fig, (ax_tx, ax_ty, ax_tz, ax_tpsi) = plt.subplots(4, 1, figsize=(8.27, 8))

        # x位置
        ax_tx.plot(self.intersection_lidar[5:], self.measurement_when_lidar[5:, 0], label='LiDAR Raw')
        ax_tx.plot(self.intersection[5:], self.bboxes_fit_tracked[5:, 0], label='Fitted')
        ax_tx.plot(self.intersection[5:], self.bbox_tracked[5:, 0], label='Tracked BBox')
        ax_tx.plot(self.intersection_lidar[5:], self.bbox_tracked_l_measure[5:, 0], label='Tracked BBox with Raw $l$')
        ax_tx.set_xlabel('Time (s)')
        ax_tx.set_ylabel('$x$ (m)')
        ax_tx.set_title('(a)')
        ax_tx.legend(ncol=4)
        ax_tx.grid(True)

        # y位置
        ax_ty.plot(self.intersection_lidar[5:], self.measurement_when_lidar[5:, 1], label='LiDAR Raw')
        ax_ty.plot(self.intersection[5:], self.bboxes_fit_tracked[5:, 1], label='Fitted')
        ax_ty.plot(self.intersection[5:], self.bbox_tracked[5:, 1], label='Tracked BBox')
        ax_ty.plot(self.intersection_lidar[5:], self.bbox_tracked_l_measure[5:, 1], label='Tracked BBox with Raw $l$')
        ax_ty.set_xlabel('Time (s)')
        ax_ty.set_ylabel('$y$ (m)')
        ax_ty.set_title('(b)')
        ax_ty.legend(ncol=4)
        ax_ty.grid(True)

        # z位置
        ax_tz.plot(self.intersection_lidar[5:], self.measurement_when_lidar[5:, 2], label='LiDAR Raw')
        ax_tz.plot(self.intersection[5:], self.bboxes_fit_tracked[5:, 2], label='Fitted')
        ax_tz.plot(self.intersection[5:], self.bbox_tracked[5:, 2], label='Tracked BBox')
        ax_tz.plot(self.intersection_lidar[5:], self.bbox_tracked_l_measure[5:, 2], label='Tracked BBox with Raw $l$')
        ax_tz.set_xlabel('Time (s)')
        ax_tz.set_ylabel('$z$ (m)')
        ax_tz.set_title('(c)')
        ax_tz.legend(ncol=4)
        ax_tz.grid(True)

        # 航向角
        ax_tpsi.plot(self.intersection_lidar[5:], self.measurement_when_lidar[5:, 3], label='LiDAR Raw')
        ax_tpsi.plot(self.intersection[5:], self.bbox_tracked[5:, 3], label='Tracked BBox')
        ax_tpsi.plot(self.intersection[5:], self.bboxes_fit_tracked[5:, 3], label='Fitted')
        ax_tpsi.plot(self.intersection_lidar[5:], self.bbox_tracked_l_measure[5:, 3], label='Tracked BBox with Raw $l$')
        ax_tpsi.set_xlabel('Time (s)')
        ax_tpsi.set_ylabel('$\psi$ (rad)')
        ax_tpsi.set_title('(d)')
        ax_tpsi.legend(ncol=4)
        ax_tpsi.grid(True)

        plt.tight_layout()
        self._reset_plot_defaults()

    def plot_xy(self):
        """
        绘制 x-y 平面轨迹图
        """
        self._set_plot_defaults()
        fig = plt.figure(figsize=(8.27, 4))
        plt.plot(self.measurement_when_lidar[5:, 0], self.measurement_when_lidar[5:, 1], label='LiDAR Raw')
        plt.plot(self.bboxex_fit_lidar[5:, 0], self.bboxex_fit_lidar[5:, 1], label='Fitted')
        plt.plot(self.bbox_tracked[5:, 0], self.bbox_tracked[5:, 1], label='Tracked BBox')
        plt.plot(self.bbox_tracked_l_measure[5:, 0], self.bbox_tracked_l_measure[5:, 1],
                 label='Tracked BBox with Raw $l$')
        plt.legend(ncol=4)
        plt.xlabel('$x$ (m)')
        plt.ylabel('$y$ (m)')
        plt.title('(b)')
        plt.grid(True)
        plt.axis('equal')
        plt.tight_layout()
        self._reset_plot_defaults()

    def plot_violin(self):
        """
        绘制小提琴图，展示各个方法在 x, y, z, psi 四个维度的残差分布
        """
        self._set_plot_defaults()
        self._reset_plot_defaults()
        fig, axes = plt.subplots(4, 1, figsize=(8.27, 8))
        titles = ['(a)', '(b)', '(c)', '(d)']
        ylabels = ['$x$ Residual (m)', '$y$ Residual (m)', '$z$ Residual (m)', '$\psi$ Residual (rad)']
        for idx, (ax, title, ylabel) in enumerate(zip(axes, titles, ylabels)):
            residual_1 = self.measurement_when_lidar[5:, idx] - self.bboxex_fit_lidar[5:, idx]
            residual_2 = self.bbox_tracked[5:, idx] - self.bboxes_fit_tracked[5:, idx]
            residual_3 = self.bbox_tracked_l_measure[5:, idx] - self.bboxex_fit_lidar[5:, idx]
            data = {
                'Residual': np.concatenate([residual_1, residual_2, residual_3]),
                'Type': (['LiDAR Raw'] * len(residual_1) +
                         ['Tracked BBox'] * len(residual_2) +
                         ['Tracked BBox with Raw $l$'] * len(residual_3))
            }
            df = pd.DataFrame(data)
            sns.violinplot(x='Type', y='Residual', data=df, inner='box', native_scale=True, ax=ax)
            ax.set_ylabel(ylabel)
            ax.set_xlabel('')
            ax.set_title(title)
        plt.tight_layout()

    def calculate_rmse(self):
        """
        计算各组数据与拟合值之间的 RMSE，并打印结果
        """
        rmse_x_y_state = np.sqrt(np.mean((self.states_tracked[5:, :2] - self.bboxes_fit_tracked[5:, :2]) ** 2, axis=0))
        rmse_d_state = np.sqrt(
            np.mean(np.sum((self.states_tracked[5:, :2] - self.bboxes_fit_tracked[5:, :2]) ** 2, axis=1)))
        rmse_x_y = np.sqrt(np.mean((self.bbox_tracked[5:, :2] - self.bboxes_fit_tracked[5:, :2]) ** 2, axis=0))
        rmse_d = np.sqrt(np.mean(np.sum((self.bbox_tracked[5:, :2] - self.bboxes_fit_tracked[5:, :2]) ** 2, axis=1)))

        rmse_x_y_lidar = np.sqrt(
            np.mean((self.measurement_when_lidar[5:, :2] - self.bboxex_fit_lidar[5:, :2]) ** 2, axis=0))
        rmse_d_lidar = np.sqrt(
            np.mean(np.sum((self.measurement_when_lidar[5:, :2] - self.bboxex_fit_lidar[5:, :2]) ** 2, axis=1)))

        rmse_x_y_l_measure = np.sqrt(
            np.mean((self.bbox_tracked_l_measure[5:, :2] - self.bboxex_fit_lidar[5:, :2]) ** 2, axis=0))
        rmse_d_l_measure = np.sqrt(
            np.mean(np.sum((self.bbox_tracked_l_measure[5:, :2] - self.bboxex_fit_lidar[5:, :2]) ** 2, axis=1)))

        print("RMSE_xy_state:", rmse_x_y_state)
        print("RMSE_d_state:", rmse_d_state)
        print("RMSE_xy:", rmse_x_y)
        print("RMSE_d:", rmse_d)
        print("RMSE_x_y_lidar:", rmse_x_y_lidar)
        print("RMSE_d_lidar:", rmse_d_lidar)
        print("rmse_x_y_l_measure:", rmse_x_y_l_measure)
        print("rmse_d_l_measure:", rmse_d_l_measure)

        return {
            "rmse_xy_state": rmse_x_y_state,
            "rmse_d_state": rmse_d_state,
            "rmse_xy": rmse_x_y,
            "rmse_d": rmse_d,
            "rmse_x_y_lidar": rmse_x_y_lidar,
            "rmse_d_lidar": rmse_d_lidar,
            "rmse_x_y_l_measure": rmse_x_y_l_measure,
            "rmse_d_l_measure": rmse_d_l_measure,
        }

    def plot(self):
        self.plot_residuals_fig1()
        self.plot_residuals_subplots()
        self.plot_positions()
        self.plot_xy()
        self.plot_violin()
        self.calculate_rmse()
        self.show()

    def show(self):
        """
        调用 plt.show() 显示所有绘制的图形
        """
        plt.show()


class LidarUWBPlotter:
    def unpack_lidar_fitted(self, lidar_fitted):
        """
        传入数据：
         - lidar_fitted: (timestamps_fit, bboxes_fit, ids_fit, splines)
        """
        timestamps_fit, bboxes_fit, ids_fit, splines_domain = lidar_fitted
        self.timestamps_fit = np.array(timestamps_fit) # timestamps_fit.astype(float)
        self.bboxes_fit = np.array(bboxes_fit)[:,:7]
        splines_domain = np.array(splines_domain, dtype=object)
        splines = splines_domain[:,:8]
        time_domain = splines_domain[:,8]
        self.time_domain = np.stack(time_domain)

    def preprocess_lidar_uwb_tracker(self, states_and_derivatives, z_his_lidar_and_derivatives,
                                     z_his_uwb_and_derivatives):
        timestamps_state, self.states_lu, bboxes = self.unpack_states_and_derivatives(states_and_derivatives)
        timestamps_lidar, z_lidar, bboxes_with_l_measure = self.unpack_z_his_lidar_and_derivatives(
            z_his_lidar_and_derivatives)
        self.timestamps_uwb_lu, self.is_outlier_lu, self.xy_his_uwb_lu, _ = self.unpack_uwb_data(
            z_his_uwb_and_derivatives)
        # 找到 data_tracked 与 fitted 数据的交集及其索引
        t_intersection, idx_t_trk, idx_t_fit = np.intersect1d(timestamps_state, self.timestamps_fit,
                                                              return_indices=True)
        self.t_intersection_trk_lu = t_intersection
        states_lu = self.states_lu[idx_t_trk]
        self.bboxes_trk_lu = bboxes[idx_t_trk]
        self.bboxes_fit_trk_lu = self.bboxes_fit[idx_t_fit]

        # 找到 data_when_lidar 与 fitted 数据的交集及其索引
        t_intersection_lidar, idx_t_lidar, idx_t_fit_lidar = np.intersect1d(timestamps_lidar, self.timestamps_fit,
                                                                            return_indices=True)
        self.t_intersection_lidar_lu = t_intersection_lidar
        self.measurement_lidar_lu = z_lidar[idx_t_lidar]
        self.bbox_trk_l_measure_lu = bboxes_with_l_measure[idx_t_lidar]
        self.bboxes_fit_lidar_lu = self.bboxes_fit[idx_t_fit_lidar]
        self.bboxes_fit_lidar_lu = self.bboxes_fit[idx_t_fit_lidar]

        # 计算残差 Calculate residual
        self.res_xyzolwh_lidar_raw = self.measurement_lidar_lu - self.bboxes_fit_lidar_lu
        self.res_xyzolwh_trk_lu = self.bboxes_trk_lu - self.bboxes_fit_trk_lu
        self.res_xyzolwh_trk_l_measure_lu = self.bbox_trk_l_measure_lu - self.bboxes_fit_lidar_lu

        # (中)插入nan用于除飞线可视化 # (En) Insert nan for visualization without flying line
        self.t_intersection_lidar_lu_nan, self.measurement_lidar_lu_nan = self.combine_intervals_with_nan(
            self.t_intersection_lidar_lu, self.measurement_lidar_lu, self.time_domain)
        self.t_intersection_trk_lu_nan, self.bboxes_fit_trk_lu_nan = self.combine_intervals_with_nan(
            self.t_intersection_trk_lu, self.bboxes_fit_trk_lu, self.time_domain)
        self.t_intersection_trk_lu_nan, self.bboxes_trk_lu_nan = self.combine_intervals_with_nan(
            self.t_intersection_trk_lu, self.bboxes_trk_lu, self.time_domain)
        self.t_intersection_lidar_lu_nan, self.bbox_trk_l_measure_lu_nan = self.combine_intervals_with_nan(
            self.t_intersection_lidar_lu, self.bbox_trk_l_measure_lu, self.time_domain)

        self.t_intersection_lidar_lu_nan, self.res_xyzolwh_lidar_raw_nan = self.combine_intervals_with_nan(
            self.t_intersection_lidar_lu, self.res_xyzolwh_lidar_raw, self.time_domain)
        self.t_intersection_trk_lu_nan, self.res_xyzolwh_trk_lu_nan = self.combine_intervals_with_nan(
            self.t_intersection_trk_lu, self.res_xyzolwh_trk_lu, self.time_domain)
        self.t_intersection_lidar_lu_nan, self.res_xyzolwh_trk_l_measure_lu_nan = self.combine_intervals_with_nan(
            self.t_intersection_lidar_lu, self.res_xyzolwh_trk_l_measure_lu, self.time_domain)


    def preprocess_lidar_tracker(self, states_and_derivatives, z_his_lidar_and_derivatives):
        timestamps_state, states, bboxes = self.unpack_states_and_derivatives(states_and_derivatives)
        timestamps_lidar, z_lidar, bboxes_with_l_measure = (
            self.unpack_z_his_lidar_and_derivatives(z_his_lidar_and_derivatives))

        # 找到 data_tracked 与 fitted 数据的交集及其索引
        t_intersection, idx_t_trk, idx_t_fit = np.intersect1d(timestamps_state, self.timestamps_fit,
                                                              return_indices=True)
        self.t_intersection_trk_li = t_intersection
        states = states[idx_t_trk]
        self.bboxes_trk_li = bboxes[idx_t_trk]
        self.bboxes_fit_trk_li = self.bboxes_fit[idx_t_fit]

        # 找到 data_when_lidar 与 fitted 数据的交集及其索引
        t_intersection_lidar, idx_t_lidar, idx_t_fit_lidar = np.intersect1d(timestamps_lidar, self.timestamps_fit,
                                                                            return_indices=True)
        self.t_intersection_lidar_li = t_intersection_lidar
        self.measurement_lidar_li = z_lidar[idx_t_lidar]
        self.bboxes_trk_l_measure_li = bboxes_with_l_measure[idx_t_lidar]
        self.bboxes_fit_lidar_li = self.bboxes_fit[idx_t_fit_lidar]

        # 计算残差 Calculate residual
        self.res_xyzolwh_trk_li = self.bboxes_trk_li - self.bboxes_fit_trk_li
        self.res_xyzolwh_trk_l_measure_li = self.bboxes_trk_l_measure_li - self.bboxes_fit_lidar_li

        # (中)插入nan用于除飞线可视化 # (En) Insert nan for visualization without flying line
        self.t_intersection_trk_li_nan, self.bboxes_trk_li_nan = self.combine_intervals_with_nan(
            self.t_intersection_trk_li, self.bboxes_trk_li, self.time_domain)
        self.t_intersection_lidar_li_nan, self.bboxes_trk_l_measure_li_nan = self.combine_intervals_with_nan(
            self.t_intersection_lidar_li, self.bboxes_trk_l_measure_li, self.time_domain)

        self.t_intersection_trk_li_nan, self.res_xyzolwh_trk_li_nan = self.combine_intervals_with_nan(
            self.t_intersection_trk_li, self.res_xyzolwh_trk_li, self.time_domain)
        self.t_intersection_lidar_li_nan, self.res_xyzolwh_trk_l_measure_li_nan = self.combine_intervals_with_nan(
            self.t_intersection_lidar_li, self.res_xyzolwh_trk_l_measure_li, self.time_domain)

    @staticmethod
    def unpack_states_and_derivatives(states_and_derivatives):
        """
         - states_and_derivatives: 每一项格式为 [timestamp, state, bbox]
        """
        states_and_derivatives = np.array(states_and_derivatives, dtype=object)
        timestamps_s, states, bbox = states_and_derivatives.T

        timestamps_s = timestamps_s.astype(float)
        states = np.stack(states, axis=0)
        states = np.squeeze(states, axis=-1)
        bbox = np.stack(bbox, axis=0)
        bbox = np.squeeze(bbox, axis=-1)
        return timestamps_s, states, bbox

    @staticmethod
    def unpack_z_his_lidar_and_derivatives(z_his_lidar_and_derivatives):
        """
         - z_his_lidar_and_derivatives: 每一项格式为 [timestamp, measurement, bbox]
        """
        z_his_lidar_and_derivatives = np.array(z_his_lidar_and_derivatives, dtype=object)
        timestamps_lidar, z_lidar, bbox_with_l_measure = z_his_lidar_and_derivatives.T

        timestamps_lidar = timestamps_lidar.astype(float)
        z_lidar = np.stack(z_lidar, axis=0)
        z_lidar = np.squeeze(z_lidar, axis=-1)
        bbox_with_l_measure = np.stack(bbox_with_l_measure, axis=0)
        bbox_with_l_measure = np.squeeze(bbox_with_l_measure, axis=-1)
        return timestamps_lidar, z_lidar, bbox_with_l_measure

    @staticmethod
    def unpack_uwb_data(z_his_uwb):
        z_his_uwb = np.array(z_his_uwb, dtype=object)
        timestamps_uwb, z_uwb_raw, uwb_pose_xyyaw, z_uwb_tracked, is_outlier = z_his_uwb.T

        timestamps_uwb = timestamps_uwb.astype(float)
        z_uwb_raw = np.stack(z_uwb_raw, axis=0)
        z_uwb_raw = np.squeeze(z_uwb_raw, axis=-1)
        z_uwb_tracked = np.stack(z_uwb_tracked, axis=0)
        z_uwb_tracked = np.squeeze(z_uwb_tracked, axis=-1)
        uwb_pose_xyyaw = np.stack(uwb_pose_xyyaw, axis=0)
        is_outlier = is_outlier.astype(bool)

        DELTA_H = VehicleParams.DELTA_H.value
        A1A2_HALF = UwbBaseline.A1A2_HALF.value
        x1_tag, y1_tag = get_global_xy(z_uwb_raw[:,0], z_uwb_raw[:,1], uwb_pose_xyyaw, DELTA_H, A1A2_HALF)
        xy_his_uwb = np.column_stack((x1_tag, y1_tag))
        x1_tag, y1_tag = get_global_xy(z_uwb_tracked[:,0], z_uwb_tracked[:,1], uwb_pose_xyyaw, DELTA_H, A1A2_HALF)
        xy_uwb_tracked = np.column_stack((x1_tag, y1_tag))

        return timestamps_uwb, is_outlier, xy_his_uwb, xy_uwb_tracked

    def preprocess_uwb_data(self, z_his_uwb):
        self.timestamps_uwb, self.is_outlier, self.xy_his_uwb, xy_uwb_tracked = self.unpack_uwb_data(z_his_uwb)

        self.t_uwb_valid = self.timestamps_uwb[~self.is_outlier]
        self.xy_his_uwb_valid = self.xy_his_uwb[~self.is_outlier]
        x_in, y_in = self.xy_his_uwb_valid.T
        fitted_x, spline_x, _ = fit_smoothing_spline(self.t_uwb_valid, x_in, self.t_uwb_valid, FitPUwb.X.value)
        fitted_y, spline_y, _ = fit_smoothing_spline(self.t_uwb_valid, y_in, self.t_uwb_valid, FitPUwb.Y.value)

        # fitted_x_all = spline_x(self.timestamps_uwb)
        # fitted_y_all = spline_y(self.timestamps_uwb)
        # self.fitted_xy_uwb_all = np.column_stack((fitted_x_all, fitted_y_all))
        # self.res_xy_uwb_all = xy_uwb_tracked - self.fitted_xy_uwb_all

        self.xy_uwb_tracked_valid = xy_uwb_tracked[~self.is_outlier]
        self.fitted_xy_uwb_valid = np.column_stack((fitted_x, fitted_y))
        self.res_xy_uwb_raw_valid = self.xy_his_uwb_valid - self.fitted_xy_uwb_valid
        self.res_xy_uwb = self.xy_uwb_tracked_valid - self.fitted_xy_uwb_valid

    @staticmethod
    def combine_intervals_with_nan(time_array, data_array, intervals):
        """
        将多个连续时间区间的数据合并成一个数组，在各区间之间插入 np.nan 以断开连接。

        参数：
            time_array: numpy 数组，包含所有时间点
            data_array: numpy 数组，对应的数值数据（1D 数组）
            intervals: numpy 数组或列表，形状为 (n, 2)，每一行为 [开始时间, 结束时间]

        返回：
            x_combined, y_combined: 合并后的时间和数据数组，可以直接用于绘图
        """
        x_list = []
        y_list = []

        # 遍历每个区间，提取该区间内的数据并在末尾添加 NaN 断开
        for start, end in intervals:
            mask = (time_array >= start) & (time_array <= end)
            x_segment = time_array[mask]
            y_segment = data_array[mask]

            # 如果该区间内有数据，则添加到列表中
            if x_segment.size > 0:
                x_list.append(x_segment)
                y_list.append(y_segment)
                # 在区间末尾添加 NaN
                x_list.append(np.array([np.nan]))
                # y_list.append(np.array([np.nan]))
                # (中)一维时生成形状 (1,)，多维时生成 (1,...,data_array.shape[-1])
                # (En)For 1D: creates shape (1,); for multi-D: creates shape (1,...,data_array.shape[-1])
                shape = (1,) * (data_array.ndim - 1) + (data_array.shape[-1] ** int(np.sign(data_array.ndim - 1)),)
                y_list.append(np.full(shape, np.nan))

        if x_list:
            x_combined = np.concatenate(x_list)
            y_combined = np.concatenate(y_list)
        else:
            x_combined = np.array([])
            y_combined = np.array([])

        return x_combined, y_combined

    def _set_plot_defaults(self):
        # 设置全局网格、刻度方向以及颜色和线型循环
        plt.rc('axes', grid=True)
        plt.rc('xtick', direction='in')
        plt.rc('ytick', direction='in')
        colors = plt.get_cmap('tab20b').colors
        linestyles = ['-', '--', '-.', ':']
        custom_linestyles =  [(5, (10, 3)), # 'long dash with offset',
                              (0, (3, 1, 1, 1, 1, 1)), # 'densely dashdotdotted',
                              (0, (3, 1, 3, 1, 1, 1)),
                              (0, (10, 1, 1, 1)),
                              (0, (3, 1, 1, 1, 1, 1, 1, 1)),
                              (0, (3, 1, 3, 1, 3, 1, 1, 1))]
        # [(0, (1, 5)), (0, (3, 1, 1, 1)), (0, (5, 10))]
        linestyles.extend(custom_linestyles) # 将原有的线型与自定义线型合并
        linestyle_cycle = list(islice(cycle(linestyles), len(colors)))
        plt.rcParams['axes.prop_cycle'] = (plt.cycler('color', colors) +
                                           plt.cycler('linestyle', linestyle_cycle))
        # plt.rcParams['font.family'] = 'STIXGeneral'  # 设置整体字体为
        # plt.rcParams['mathtext.fontset'] = 'cm'
        font_size = 10.5
        plt.rcParams['font.family'] = 'serif'
        plt.rcParams['font.serif'] = ['STIXGeneral']
        fp = FontProperties(family='AR PL UMing CN', size=font_size)  # Noto Serif CJK JP
        plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
        plt.rcParams['mathtext.fontset'] = 'stix'  # cm
        # —— 全局字号都设成 10.5 磅 —— #
        plt.rcParams['font.size'] = font_size  # 文字（图例、注释等）默认大小
        plt.rcParams['axes.titlesize'] = font_size  # 坐标轴标题
        plt.rcParams['axes.labelsize'] = font_size  # 坐标轴刻度名字
        plt.rcParams['xtick.labelsize'] = font_size  # x/y 刻度数字
        plt.rcParams['ytick.labelsize'] = font_size
        plt.rcParams['legend.fontsize'] = font_size  # 图例文字
        plt.rcParams['figure.titlesize'] = font_size  # plt.suptitle 的字号

    def _set_2font_size(self):
        # plt.rcParams['font.family'] = 'STIXGeneral'  # 设置整体字体为
        # plt.rcParams['mathtext.fontset'] = 'cm'
        font_size = 10.5 * 2
        plt.rcParams['font.family'] = 'serif'
        plt.rcParams['font.serif'] = ['STIXGeneral']
        fp = FontProperties(family='AR PL UMing CN', size=font_size)  # Noto Serif CJK JP
        plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
        plt.rcParams['mathtext.fontset'] = 'stix'  # cm
        # —— 全局字号都设成 10.5 磅 —— #
        plt.rcParams['font.size'] = font_size  # 文字（图例、注释等）默认大小
        plt.rcParams['axes.titlesize'] = font_size  # 坐标轴标题
        plt.rcParams['axes.labelsize'] = font_size  # 坐标轴刻度名字
        plt.rcParams['xtick.labelsize'] = font_size  # x/y 刻度数字
        plt.rcParams['ytick.labelsize'] = font_size
        plt.rcParams['legend.fontsize'] = font_size  # 图例文字
        plt.rcParams['figure.titlesize'] = font_size  # plt.suptitle 的字号

    def _reset_plot_defaults(self):
        # 重置颜色与线型设置
        plt.rcParams['axes.prop_cycle'] = plt.rcParamsDefault['axes.prop_cycle']

    def plot_residuals_(self):
        """
        绘制4幅子图，分别展示 x, y, z, psi 的残差对比，
        图例放在单独的子图中，其他子图共用一套图例。
        """
        self._set_plot_defaults()
        # 创建5个子图，第一个用于图例；调整高度比例，使图例区域较小
        fig, axes = plt.subplots(5, 1, figsize=(8.27, 8), gridspec_kw={'height_ratios': [0.001, 1, 1, 1, 1]})
        ax_leg, ax_x, ax_y, ax_z, ax_psi = axes

        # x残差
        ax_x.plot(self.t_intersection_lidar_lu[5:], self.res_xyzolwh_lidar_raw[5:, 0], label='LiDAR Raw')
        ax_x.plot(self.t_intersection_trk_lu[5:], self.res_xyzolwh_trk_lu[5:, 0], label='LiDAR&UWB')
        ax_x.plot(self.t_intersection_lidar_lu[5:], self.res_xyzolwh_trk_l_measure_lu[5:, 0],
                  label='LiDAR&UWB $l_{\mathrm{m}}$')
        ax_x.plot(self.t_intersection_trk_li[5:], self.res_xyzolwh_trk_li[5:, 0], label='Fused LiDAR (ours)')
        ax_x.plot(self.t_intersection_lidar_li[5:], self.res_xyzolwh_trk_l_measure_li[5:, 0],
                  label='Fused LiDAR $l_{\mathrm{m}}$')
        ax_x.plot(self.t_uwb_valid[5:], self.res_xy_uwb_raw_valid[5:, 0], label='UWB Raw')
        ax_x.plot(self.t_uwb_valid[5:], self.res_xy_uwb[5:, 0], label='Only UWB')
        # ax_x.set_xticklabels([])
        ax_x.set_xlabel('Time (s)')
        ax_x.set_ylabel('$x$ Residual (m)')
        # ax_x.set_title('(a)')
        # ax_x.text(0.05, 0.95, '(a)', transform=ax_x.transAxes, verticalalignment='top', horizontalalignment='left')
        ax_x.annotate('(a)', xy=(0, 1), xycoords='axes fraction', xytext=(5, -5), textcoords='offset points',
                    ha='left', va='top')

        # y残差
        ax_y.plot(self.t_intersection_lidar_lu[5:], self.res_xyzolwh_lidar_raw[5:, 1], label='LiDAR Raw')
        ax_y.plot(self.t_intersection_trk_lu[5:], self.res_xyzolwh_trk_lu[5:, 1], label='LiDAR&UWB')
        ax_y.plot(self.t_intersection_lidar_lu[5:], self.res_xyzolwh_trk_l_measure_lu[5:, 1],
                  label='LiDAR&UWB $l_{\mathrm{m}}$')
        ax_y.plot(self.t_intersection_trk_li[5:], self.res_xyzolwh_trk_li[5:, 1], label='Fused LiDAR (ours)')
        ax_y.plot(self.t_intersection_lidar_li[5:], self.res_xyzolwh_trk_l_measure_li[5:, 1],
                  label='Fused LiDAR $l_{\mathrm{m}}$')
        ax_y.plot(self.t_uwb_valid[5:], self.res_xy_uwb_raw_valid[5:, 1], label='UWB Raw')
        ax_y.plot(self.t_uwb_valid[5:], self.res_xy_uwb[5:, 1], label='Only UWB')
        ax_y.set_xlabel('Time (s)')
        ax_y.set_ylabel('$y$ Residual (m)')
        # ax_y.set_title('(b)')
        # ax_y.text(0.05, 0.95, '(b)', transform=ax_y.transAxes, verticalalignment='top', horizontalalignment='left')
        ax_y.annotate('(b)', xy=(0, 1), xycoords='axes fraction', xytext=(5, -5), textcoords='offset points',
                      ha='left', va='top')

        # z残差
        ax_z.plot(self.t_intersection_lidar_lu[5:], self.res_xyzolwh_lidar_raw[5:, 2], label='LiDAR Raw')
        ax_z.plot(self.t_intersection_trk_lu[5:], self.res_xyzolwh_trk_lu[5:, 2], label='LiDAR&UWB')
        ax_z.plot(self.t_intersection_lidar_lu[5:], self.res_xyzolwh_trk_l_measure_lu[5:, 2],
                  label='LiDAR&UWB $l_{\mathrm{m}}$')
        ax_z.plot(self.t_intersection_trk_li[5:], self.res_xyzolwh_trk_li[5:, 2], label='Fused LiDAR (ours)')
        ax_z.plot(self.t_intersection_lidar_li[5:], self.res_xyzolwh_trk_l_measure_li[5:, 2],
                  label='Fused LiDAR $l_{\mathrm{m}}$')
        # ax_z.set_xticklabels([])
        ax_z.set_xlabel('Time (s)')
        ax_z.set_ylabel('$z$ Residual (m)')
        # ax_z.set_title('(c)')
        # ax_z.text(0.05, 0.95, '(c)', transform=ax_z.transAxes, verticalalignment='top', horizontalalignment='left')
        ax_z.annotate('(c)', xy=(0, 1), xycoords='axes fraction', xytext=(5, -5), textcoords='offset points',
                      ha='left', va='top')

        # psi残差
        ax_psi.plot(self.t_intersection_lidar_lu[5:], self.res_xyzolwh_lidar_raw[5:, 3], label='LiDAR Raw')
        ax_psi.plot(self.t_intersection_trk_lu[5:], self.res_xyzolwh_trk_lu[5:, 3], label='LiDAR&UWB')
        ax_psi.plot(self.t_intersection_lidar_lu[5:], self.res_xyzolwh_trk_l_measure_lu[5:, 3],
                    label='LiDAR&UWB $l_{\mathrm{m}}$')
        ax_psi.plot(self.t_intersection_trk_li[5:], self.res_xyzolwh_trk_li[5:, 3], label='Fused LiDAR (ours)')
        ax_psi.plot(self.t_intersection_lidar_li[5:], self.res_xyzolwh_trk_l_measure_li[5:, 3],
                    label='Fused LiDAR $l_{\mathrm{m}}$')
        ax_psi.set_xlabel('Time (s)')
        ax_psi.set_ylabel('$\psi$ Residual (rad)')
        # ax_psi.set_title('(d)')
        # ax_psi.text(0.05, 0.95, '(d)', transform=ax_psi.transAxes, verticalalignment='top', horizontalalignment='left')
        ax_psi.annotate('(d)', xy=(0, 1), xycoords='axes fraction', xytext=(5, -5), textcoords='offset points',
                      ha='left', va='top')

        handles, labels = ax_x.get_legend_handles_labels() # 从第一个子图获取所有图例句柄和标签（前提是各子图使用的标签一致）
        ax_leg.legend(handles, labels, loc='center', ncol=5)
        ax_leg.axis('off') # 隐藏图例子图的坐标轴

        plt.tight_layout()
        self._reset_plot_defaults()

    def plot_residuals__(self):
        """
        绘制4幅子图，分别展示 x, y, z, psi 的残差对比，
        同时在每个残差图右侧绘制一张5秒局部放大图，
        两者分为左右两个子图，不会互相遮挡。
        """
        self._set_plot_defaults()
        import matplotlib.gridspec as gridspec

        # 创建一个总共5行2列的网格
        # 第一行用于图例，其余4行分别对应 x, y, z, psi
        # 宽度比例设置为 [4, 1]，左边子图宽度较大，右边为局部放大图
        gs = gridspec.GridSpec(nrows=5, ncols=2, width_ratios=[4, 1],
                               height_ratios=[0.1, 1, 1, 1, 1])
        fig = plt.figure(figsize=(10, 8))

        # 第一行跨两列的子图用于图例
        ax_leg = fig.add_subplot(gs[0, :])

        # 创建每行的原始残差图和局部放大图
        ax_x = fig.add_subplot(gs[1, 0])
        ax_x_zoom = fig.add_subplot(gs[1, 1])

        ax_y = fig.add_subplot(gs[2, 0])
        ax_y_zoom = fig.add_subplot(gs[2, 1])

        ax_z = fig.add_subplot(gs[3, 0])
        ax_z_zoom = fig.add_subplot(gs[3, 1])

        ax_psi = fig.add_subplot(gs[4, 0])
        ax_psi_zoom = fig.add_subplot(gs[4, 1])

        # 统一选取放大区间（以 self.t_intersection_lidar_lu[5] 为起点，5秒区间）
        zoom_start = self.t_intersection_lidar_lu[5]
        zoom_end = zoom_start + 5

        # ------------------------ x 残差 ------------------------
        ax_x.plot(self.t_intersection_lidar_lu[5:], self.res_xyzolwh_lidar_raw[5:, 0], label='LiDAR Raw')
        ax_x.plot(self.t_intersection_trk_lu[5:], self.res_xyzolwh_trk_lu[5:, 0], label='LiDAR&UWB')
        ax_x.plot(self.t_intersection_lidar_lu[5:], self.res_xyzolwh_trk_l_measure_lu[5:, 0],
                  label='LiDAR&UWB $l_{\\mathrm{m}}$')
        ax_x.plot(self.t_intersection_trk_li[5:], self.res_xyzolwh_trk_li[5:, 0], label='Fused LiDAR (ours)')
        ax_x.plot(self.t_intersection_lidar_li[5:], self.res_xyzolwh_trk_l_measure_li[5:, 0],
                  label='Fused LiDAR $l_{\\mathrm{m}}$')
        ax_x.plot(self.t_uwb_valid[5:], self.res_xy_uwb_raw_valid[5:, 0], label='UWB Raw')
        ax_x.plot(self.t_uwb_valid[5:], self.res_xy_uwb[5:, 0], label='Only UWB')
        ax_x.set_xlabel('Time (s)')
        ax_x.set_ylabel('$x$ Residual (m)')
        ax_x.annotate('(a)', xy=(0, 1), xycoords='axes fraction',
                      xytext=(5, -5), textcoords='offset points', ha='left', va='top')

        # 局部放大图：对各条曲线筛选出放大区间内的数据
        mask = (self.t_intersection_lidar_lu[5:] >= zoom_start) & (self.t_intersection_lidar_lu[5:] <= zoom_end)
        ax_x_zoom.plot(self.t_intersection_lidar_lu[5:][mask], self.res_xyzolwh_lidar_raw[5:, 0][mask])
        mask = (self.t_intersection_trk_lu[5:] >= zoom_start) & (self.t_intersection_trk_lu[5:] <= zoom_end)
        ax_x_zoom.plot(self.t_intersection_trk_lu[5:][mask], self.res_xyzolwh_trk_lu[5:, 0][mask])
        mask = (self.t_intersection_lidar_lu[5:] >= zoom_start) & (self.t_intersection_lidar_lu[5:] <= zoom_end)
        ax_x_zoom.plot(self.t_intersection_lidar_lu[5:][mask], self.res_xyzolwh_trk_l_measure_lu[5:, 0][mask])
        mask = (self.t_intersection_trk_li[5:] >= zoom_start) & (self.t_intersection_trk_li[5:] <= zoom_end)
        ax_x_zoom.plot(self.t_intersection_trk_li[5:][mask], self.res_xyzolwh_trk_li[5:, 0][mask])
        mask = (self.t_intersection_lidar_li[5:] >= zoom_start) & (self.t_intersection_lidar_li[5:] <= zoom_end)
        ax_x_zoom.plot(self.t_intersection_lidar_li[5:][mask], self.res_xyzolwh_trk_l_measure_li[5:, 0][mask])
        mask = (self.t_uwb_valid[5:] >= zoom_start) & (self.t_uwb_valid[5:] <= zoom_end)
        ax_x_zoom.plot(self.t_uwb_valid[5:][mask], self.res_xy_uwb_raw_valid[5:, 0][mask])
        mask = (self.t_uwb_valid[5:] >= zoom_start) & (self.t_uwb_valid[5:] <= zoom_end)
        ax_x_zoom.plot(self.t_uwb_valid[5:][mask], self.res_xy_uwb[5:, 0][mask])
        ax_x_zoom.set_xlim(zoom_start, zoom_end)
        ax_x_zoom.autoscale(enable=True, axis='y')

        # ------------------------ y 残差 ------------------------
        ax_y.plot(self.t_intersection_lidar_lu[5:], self.res_xyzolwh_lidar_raw[5:, 1], label='LiDAR Raw')
        ax_y.plot(self.t_intersection_trk_lu[5:], self.res_xyzolwh_trk_lu[5:, 1], label='LiDAR&UWB')
        ax_y.plot(self.t_intersection_lidar_lu[5:], self.res_xyzolwh_trk_l_measure_lu[5:, 1],
                  label='LiDAR&UWB $l_{\\mathrm{m}}$')
        ax_y.plot(self.t_intersection_trk_li[5:], self.res_xyzolwh_trk_li[5:, 1], label='Fused LiDAR (ours)')
        ax_y.plot(self.t_intersection_lidar_li[5:], self.res_xyzolwh_trk_l_measure_li[5:, 1],
                  label='Fused LiDAR $l_{\\mathrm{m}}$')
        ax_y.plot(self.t_uwb_valid[5:], self.res_xy_uwb_raw_valid[5:, 1], label='UWB Raw')
        ax_y.plot(self.t_uwb_valid[5:], self.res_xy_uwb[5:, 1], label='Only UWB')
        ax_y.set_xlabel('Time (s)')
        ax_y.set_ylabel('$y$ Residual (m)')
        ax_y.annotate('(b)', xy=(0, 1), xycoords='axes fraction',
                      xytext=(5, -5), textcoords='offset points', ha='left', va='top')

        mask = (self.t_intersection_lidar_lu[5:] >= zoom_start) & (self.t_intersection_lidar_lu[5:] <= zoom_end)
        ax_y_zoom.plot(self.t_intersection_lidar_lu[5:][mask], self.res_xyzolwh_lidar_raw[5:, 1][mask])
        mask = (self.t_intersection_trk_lu[5:] >= zoom_start) & (self.t_intersection_trk_lu[5:] <= zoom_end)
        ax_y_zoom.plot(self.t_intersection_trk_lu[5:][mask], self.res_xyzolwh_trk_lu[5:, 1][mask])
        mask = (self.t_intersection_lidar_lu[5:] >= zoom_start) & (self.t_intersection_lidar_lu[5:] <= zoom_end)
        ax_y_zoom.plot(self.t_intersection_lidar_lu[5:][mask], self.res_xyzolwh_trk_l_measure_lu[5:, 1][mask])
        mask = (self.t_intersection_trk_li[5:] >= zoom_start) & (self.t_intersection_trk_li[5:] <= zoom_end)
        ax_y_zoom.plot(self.t_intersection_trk_li[5:][mask], self.res_xyzolwh_trk_li[5:, 1][mask])
        mask = (self.t_intersection_lidar_li[5:] >= zoom_start) & (self.t_intersection_lidar_li[5:] <= zoom_end)
        ax_y_zoom.plot(self.t_intersection_lidar_li[5:][mask], self.res_xyzolwh_trk_l_measure_li[5:, 1][mask])
        mask = (self.t_uwb_valid[5:] >= zoom_start) & (self.t_uwb_valid[5:] <= zoom_end)
        ax_y_zoom.plot(self.t_uwb_valid[5:][mask], self.res_xy_uwb_raw_valid[5:, 1][mask])
        mask = (self.t_uwb_valid[5:] >= zoom_start) & (self.t_uwb_valid[5:] <= zoom_end)
        ax_y_zoom.plot(self.t_uwb_valid[5:][mask], self.res_xy_uwb[5:, 1][mask])
        ax_y_zoom.set_xlim(zoom_start, zoom_end)
        ax_y_zoom.autoscale(enable=True, axis='y')

        # ------------------------ z 残差 ------------------------
        ax_z.plot(self.t_intersection_lidar_lu[5:], self.res_xyzolwh_lidar_raw[5:, 2], label='LiDAR Raw')
        ax_z.plot(self.t_intersection_trk_lu[5:], self.res_xyzolwh_trk_lu[5:, 2], label='LiDAR&UWB')
        ax_z.plot(self.t_intersection_lidar_lu[5:], self.res_xyzolwh_trk_l_measure_lu[5:, 2],
                  label='LiDAR&UWB $l_{\\mathrm{m}}$')
        ax_z.plot(self.t_intersection_trk_li[5:], self.res_xyzolwh_trk_li[5:, 2], label='Fused LiDAR (ours)')
        ax_z.plot(self.t_intersection_lidar_li[5:], self.res_xyzolwh_trk_l_measure_li[5:, 2],
                  label='Fused LiDAR $l_{\\mathrm{m}}$')
        ax_z.set_xlabel('Time (s)')
        ax_z.set_ylabel('$z$ Residual (m)')
        ax_z.annotate('(c)', xy=(0, 1), xycoords='axes fraction',
                      xytext=(5, -5), textcoords='offset points', ha='left', va='top')

        mask = (self.t_intersection_lidar_lu[5:] >= zoom_start) & (self.t_intersection_lidar_lu[5:] <= zoom_end)
        ax_z_zoom.plot(self.t_intersection_lidar_lu[5:][mask], self.res_xyzolwh_lidar_raw[5:, 2][mask])
        mask = (self.t_intersection_trk_lu[5:] >= zoom_start) & (self.t_intersection_trk_lu[5:] <= zoom_end)
        ax_z_zoom.plot(self.t_intersection_trk_lu[5:][mask], self.res_xyzolwh_trk_lu[5:, 2][mask])
        mask = (self.t_intersection_lidar_lu[5:] >= zoom_start) & (self.t_intersection_lidar_lu[5:] <= zoom_end)
        ax_z_zoom.plot(self.t_intersection_lidar_lu[5:][mask], self.res_xyzolwh_trk_l_measure_lu[5:, 2][mask])
        mask = (self.t_intersection_trk_li[5:] >= zoom_start) & (self.t_intersection_trk_li[5:] <= zoom_end)
        ax_z_zoom.plot(self.t_intersection_trk_li[5:][mask], self.res_xyzolwh_trk_li[5:, 2][mask])
        mask = (self.t_intersection_lidar_li[5:] >= zoom_start) & (self.t_intersection_lidar_li[5:] <= zoom_end)
        ax_z_zoom.plot(self.t_intersection_lidar_li[5:][mask], self.res_xyzolwh_trk_l_measure_li[5:, 2][mask])
        ax_z_zoom.set_xlim(zoom_start, zoom_end)
        ax_z_zoom.autoscale(enable=True, axis='y')

        # ------------------------ ψ 残差 ------------------------
        ax_psi.plot(self.t_intersection_lidar_lu[5:], self.res_xyzolwh_lidar_raw[5:, 3], label='LiDAR Raw')
        ax_psi.plot(self.t_intersection_trk_lu[5:], self.res_xyzolwh_trk_lu[5:, 3], label='LiDAR&UWB')
        ax_psi.plot(self.t_intersection_lidar_lu[5:], self.res_xyzolwh_trk_l_measure_lu[5:, 3],
                    label='LiDAR&UWB $l_{\\mathrm{m}}$')
        ax_psi.plot(self.t_intersection_trk_li[5:], self.res_xyzolwh_trk_li[5:, 3], label='Fused LiDAR (ours)')
        ax_psi.plot(self.t_intersection_lidar_li[5:], self.res_xyzolwh_trk_l_measure_li[5:, 3],
                    label='Fused LiDAR $l_{\\mathrm{m}}$')
        ax_psi.set_xlabel('Time (s)')
        ax_psi.set_ylabel('$\\psi$ Residual (rad)')
        ax_psi.annotate('(d)', xy=(0, 1), xycoords='axes fraction',
                        xytext=(5, -5), textcoords='offset points', ha='left', va='top')

        mask = (self.t_intersection_lidar_lu[5:] >= zoom_start) & (self.t_intersection_lidar_lu[5:] <= zoom_end)
        ax_psi_zoom.plot(self.t_intersection_lidar_lu[5:][mask], self.res_xyzolwh_lidar_raw[5:, 3][mask])
        mask = (self.t_intersection_trk_lu[5:] >= zoom_start) & (self.t_intersection_trk_lu[5:] <= zoom_end)
        ax_psi_zoom.plot(self.t_intersection_trk_lu[5:][mask], self.res_xyzolwh_trk_lu[5:, 3][mask])
        mask = (self.t_intersection_lidar_lu[5:] >= zoom_start) & (self.t_intersection_lidar_lu[5:] <= zoom_end)
        ax_psi_zoom.plot(self.t_intersection_lidar_lu[5:][mask], self.res_xyzolwh_trk_l_measure_lu[5:, 3][mask])
        mask = (self.t_intersection_trk_li[5:] >= zoom_start) & (self.t_intersection_trk_li[5:] <= zoom_end)
        ax_psi_zoom.plot(self.t_intersection_trk_li[5:][mask], self.res_xyzolwh_trk_li[5:, 3][mask])
        mask = (self.t_intersection_lidar_li[5:] >= zoom_start) & (self.t_intersection_lidar_li[5:] <= zoom_end)
        ax_psi_zoom.plot(self.t_intersection_lidar_li[5:][mask], self.res_xyzolwh_trk_l_measure_li[5:, 3][mask])
        ax_psi_zoom.set_xlim(zoom_start, zoom_end)
        ax_psi_zoom.autoscale(enable=True, axis='y')

        # 图例：从 ax_x 中获取句柄和标签，然后绘制在图例子图中
        handles, labels = ax_x.get_legend_handles_labels()
        ax_leg.legend(handles, labels, loc='center', ncol=5)
        ax_leg.axis('off')

        plt.tight_layout()
        self._reset_plot_defaults()

    def plot_residuals(self):
        """
        绘制4幅子图，分别展示 x, y, z, ψ 的残差对比，
        每个残差图旁边显示对应的5秒局部放大图，
        并添加导引线标记放大区域。
        """
        self._set_plot_defaults()

        # 辅助函数：在主图和局部放大图之间添加导引线和矩形框
        def add_zoom_lines(ax_main, ax_zoom, zoom_start, zoom_end, color="red", clip_on=False):
            y_min, y_max = ax_zoom.get_ylim() # 获取局部放大图的 y 轴范围
            # 在主图中绘制一个矩形框标记放大区域
            rect = Rectangle((zoom_start, y_min), zoom_end - zoom_start, y_max - y_min,
                             linewidth=0.8, edgecolor=color, facecolor="none", linestyle="--",
                             clip_on=clip_on)
            ax_main.add_patch(rect)
            # 添加连接线，将矩形框的左上角和右下角分别与局部图对应位置连接
            con_top = ConnectionPatch(xyA=(zoom_end, y_max), coordsA=ax_main.transData,
                                      xyB=(zoom_start, y_max), coordsB=ax_zoom.transData,
                                      color=color, linewidth=0.7, linestyle="--", clip_on=clip_on)
            con_bottom = ConnectionPatch(xyA=(zoom_end, y_min), coordsA=ax_main.transData,
                                         xyB=(zoom_start, y_min), coordsB=ax_zoom.transData,
                                         color=color, linewidth=0.7, linestyle="--", clip_on=clip_on)
            ax_zoom.add_artist(con_top)
            ax_zoom.add_artist(con_bottom)

        # 使用 GridSpec 创建5行2列的布局
        # 第一行用于图例，其余4行分别对应 x, y, z, ψ 四个残差图，
        # 左侧为完整图，右侧为对应的局部放大图（宽度比例 [4, 1]）
        gs = gridspec.GridSpec(nrows=5, ncols=2, width_ratios=[3, 2],
                               height_ratios=[0.001, 1, 1, 1, 1])
        fig = plt.figure(figsize=(15.6 / 2.54, 18 / 2.54),  # (8.27, 8)
                         # constrained_layout = True
                         )
        ax_leg = fig.add_subplot(gs[0, :]) # 第一行跨两列用于图例
        # 分别创建每一行的原始残差图和局部放大图
        ax_x = fig.add_subplot(gs[1, 0])
        ax_x_zoom = fig.add_subplot(gs[1, 1])
        ax_y = fig.add_subplot(gs[2, 0])
        ax_y_zoom = fig.add_subplot(gs[2, 1])
        ax_z = fig.add_subplot(gs[3, 0])
        ax_z_zoom = fig.add_subplot(gs[3, 1])
        ax_psi = fig.add_subplot(gs[4, 0])
        ax_psi_zoom = fig.add_subplot(gs[4, 1])

        # 统一放大区间：以 self.t_intersection_lidar_lu 1/3 处为起点，展示后1秒数据
        zoom_start = self.t_intersection_lidar_lu[int(len(self.t_intersection_lidar_lu) * 1 / 3)]
        zoom_end = zoom_start + 1

        # ------------------------ x 残差 ------------------------
        ax_x.plot(self.t_intersection_lidar_lu_nan[5:], self.res_xyzolwh_lidar_raw_nan[5:, 0], label='LiDAR Raw')
        ax_x.plot(self.t_intersection_trk_lu_nan[5:], self.res_xyzolwh_trk_lu_nan[5:, 0], label='LiDAR&UWB')
        ax_x.plot(self.t_intersection_lidar_lu_nan[5:], self.res_xyzolwh_trk_l_measure_lu_nan[5:, 0],
                  label='LiDAR&UWB $l_{\\mathrm{m}}$')
        ax_x.plot(self.t_intersection_trk_li_nan[5:], self.res_xyzolwh_trk_li_nan[5:, 0], label='Fused LiDAR (ours)')
        ax_x.plot(self.t_intersection_lidar_li_nan[5:], self.res_xyzolwh_trk_l_measure_li_nan[5:, 0],
                  label='Fused LiDAR $l_{\\mathrm{m}}$')
        ax_x.plot(self.t_uwb_valid[5:], self.res_xy_uwb_raw_valid[5:, 0], label='UWB Raw')
        ax_x.plot(self.t_uwb_valid[5:], self.res_xy_uwb[5:, 0], label='Only UWB')
        ax_x.set_xlabel('Time (s)')
        ax_x.set_ylabel('$x$ Residual (m)')
        ax_x.annotate('(a)', xy=(0, 1), xycoords='axes fraction',
                      xytext=(5, -5), textcoords='offset points', ha='left', va='top')

        # 局部放大图（x方向）
        mask = (self.t_intersection_lidar_lu[5:] >= zoom_start) & (self.t_intersection_lidar_lu[5:] <= zoom_end)
        ax_x_zoom.plot(self.t_intersection_lidar_lu[5:][mask], self.res_xyzolwh_lidar_raw[5:, 0][mask])
        mask = (self.t_intersection_trk_lu[5:] >= zoom_start) & (self.t_intersection_trk_lu[5:] <= zoom_end)
        ax_x_zoom.plot(self.t_intersection_trk_lu[5:][mask], self.res_xyzolwh_trk_lu[5:, 0][mask])
        mask = (self.t_intersection_lidar_lu[5:] >= zoom_start) & (self.t_intersection_lidar_lu[5:] <= zoom_end)
        ax_x_zoom.plot(self.t_intersection_lidar_lu[5:][mask], self.res_xyzolwh_trk_l_measure_lu[5:, 0][mask])
        mask = (self.t_intersection_trk_li[5:] >= zoom_start) & (self.t_intersection_trk_li[5:] <= zoom_end)
        ax_x_zoom.plot(self.t_intersection_trk_li[5:][mask], self.res_xyzolwh_trk_li[5:, 0][mask])
        mask = (self.t_intersection_lidar_li[5:] >= zoom_start) & (self.t_intersection_lidar_li[5:] <= zoom_end)
        ax_x_zoom.plot(self.t_intersection_lidar_li[5:][mask], self.res_xyzolwh_trk_l_measure_li[5:, 0][mask])
        mask = (self.t_uwb_valid[5:] >= zoom_start) & (self.t_uwb_valid[5:] <= zoom_end)
        ax_x_zoom.plot(self.t_uwb_valid[5:][mask], self.res_xy_uwb_raw_valid[5:, 0][mask])
        mask = (self.t_uwb_valid[5:] >= zoom_start) & (self.t_uwb_valid[5:] <= zoom_end)
        ax_x_zoom.plot(self.t_uwb_valid[5:][mask], self.res_xy_uwb[5:, 0][mask])
        ax_x_zoom.set_xlim(zoom_start, zoom_end)
        ax_x_zoom.autoscale(enable=True, axis='y')
        ax_x_zoom.annotate('(e)', xy=(0, 1), xycoords='axes fraction', xytext=(5, -5), textcoords='offset points',
                           ha='left', va='top')

        # ------------------------ y 残差 ------------------------
        ax_y.plot(self.t_intersection_lidar_lu_nan[5:], self.res_xyzolwh_lidar_raw_nan[5:, 1], label='LiDAR Raw')
        ax_y.plot(self.t_intersection_trk_lu_nan[5:], self.res_xyzolwh_trk_lu_nan[5:, 1], label='LiDAR&UWB')
        ax_y.plot(self.t_intersection_lidar_lu_nan[5:], self.res_xyzolwh_trk_l_measure_lu_nan[5:, 1],
                  label='LiDAR&UWB $l_{\\mathrm{m}}$')
        ax_y.plot(self.t_intersection_trk_li_nan[5:], self.res_xyzolwh_trk_li_nan[5:, 1], label='Fused LiDAR (ours)')
        ax_y.plot(self.t_intersection_lidar_li_nan[5:], self.res_xyzolwh_trk_l_measure_li_nan[5:, 1],
                  label='Fused LiDAR $l_{\\mathrm{m}}$')
        ax_y.plot(self.t_uwb_valid[5:], self.res_xy_uwb_raw_valid[5:, 1], label='UWB Raw', zorder=1)
        ax_y.plot(self.t_uwb_valid[5:], self.res_xy_uwb[5:, 1], label='Only UWB', zorder=1)
        ax_y.set_xlabel('Time (s)')
        ax_y.set_ylabel('$y$ Residual (m)')
        ax_y.annotate('(b)', xy=(0, 1), xycoords='axes fraction',
                      xytext=(5, -5), textcoords='offset points', ha='left', va='top')

        mask = (self.t_intersection_lidar_lu[5:] >= zoom_start) & (self.t_intersection_lidar_lu[5:] <= zoom_end)
        ax_y_zoom.plot(self.t_intersection_lidar_lu[5:][mask], self.res_xyzolwh_lidar_raw[5:, 1][mask])
        mask = (self.t_intersection_trk_lu[5:] >= zoom_start) & (self.t_intersection_trk_lu[5:] <= zoom_end)
        ax_y_zoom.plot(self.t_intersection_trk_lu[5:][mask], self.res_xyzolwh_trk_lu[5:, 1][mask])
        mask = (self.t_intersection_lidar_lu[5:] >= zoom_start) & (self.t_intersection_lidar_lu[5:] <= zoom_end)
        ax_y_zoom.plot(self.t_intersection_lidar_lu[5:][mask], self.res_xyzolwh_trk_l_measure_lu[5:, 1][mask])
        mask = (self.t_intersection_trk_li[5:] >= zoom_start) & (self.t_intersection_trk_li[5:] <= zoom_end)
        ax_y_zoom.plot(self.t_intersection_trk_li[5:][mask], self.res_xyzolwh_trk_li[5:, 1][mask])
        mask = (self.t_intersection_lidar_li[5:] >= zoom_start) & (self.t_intersection_lidar_li[5:] <= zoom_end)
        ax_y_zoom.plot(self.t_intersection_lidar_li[5:][mask], self.res_xyzolwh_trk_l_measure_li[5:, 1][mask])
        mask = (self.t_uwb_valid[5:] >= zoom_start) & (self.t_uwb_valid[5:] <= zoom_end)
        ax_y_zoom.plot(self.t_uwb_valid[5:][mask], self.res_xy_uwb_raw_valid[5:, 1][mask])
        mask = (self.t_uwb_valid[5:] >= zoom_start) & (self.t_uwb_valid[5:] <= zoom_end)
        ax_y_zoom.plot(self.t_uwb_valid[5:][mask], self.res_xy_uwb[5:, 1][mask])
        ax_y_zoom.set_xlim(zoom_start, zoom_end)
        ax_y_zoom.autoscale(enable=True, axis='y')
        ax_y_zoom.annotate('(f)', xy=(0, 1), xycoords='axes fraction', xytext=(5, -5), textcoords='offset points',
                           ha='left', va='top')

        # ------------------------ z 残差 ------------------------
        ax_z.plot(self.t_intersection_lidar_lu_nan[5:], self.res_xyzolwh_lidar_raw_nan[5:, 2], label='LiDAR Raw')
        ax_z.plot(self.t_intersection_trk_lu_nan[5:], self.res_xyzolwh_trk_lu_nan[5:, 2], label='LiDAR&UWB')
        ax_z.plot(self.t_intersection_lidar_lu_nan[5:], self.res_xyzolwh_trk_l_measure_lu_nan[5:, 2],
                  label='LiDAR&UWB $l_{\\mathrm{m}}$')
        ax_z.plot(self.t_intersection_trk_li_nan[5:], self.res_xyzolwh_trk_li_nan[5:, 2], label='Fused LiDAR (ours)')
        ax_z.plot(self.t_intersection_lidar_li_nan[5:], self.res_xyzolwh_trk_l_measure_li_nan[5:, 2],
                  label='Fused LiDAR $l_{\\mathrm{m}}$')
        ax_z.set_xlabel('Time (s)')
        ax_z.set_ylabel('$z$ Residual (m)')
        ax_z.annotate('(c)', xy=(0, 1), xycoords='axes fraction',
                      xytext=(5, -5), textcoords='offset points', ha='left', va='top')

        mask = (self.t_intersection_lidar_lu[5:] >= zoom_start) & (self.t_intersection_lidar_lu[5:] <= zoom_end)
        ax_z_zoom.plot(self.t_intersection_lidar_lu[5:][mask], self.res_xyzolwh_lidar_raw[5:, 2][mask])
        mask = (self.t_intersection_trk_lu[5:] >= zoom_start) & (self.t_intersection_trk_lu[5:] <= zoom_end)
        ax_z_zoom.plot(self.t_intersection_trk_lu[5:][mask], self.res_xyzolwh_trk_lu[5:, 2][mask])
        mask = (self.t_intersection_lidar_lu[5:] >= zoom_start) & (self.t_intersection_lidar_lu[5:] <= zoom_end)
        ax_z_zoom.plot(self.t_intersection_lidar_lu[5:][mask], self.res_xyzolwh_trk_l_measure_lu[5:, 2][mask])
        mask = (self.t_intersection_trk_li[5:] >= zoom_start) & (self.t_intersection_trk_li[5:] <= zoom_end)
        ax_z_zoom.plot(self.t_intersection_trk_li[5:][mask], self.res_xyzolwh_trk_li[5:, 2][mask])
        mask = (self.t_intersection_lidar_li[5:] >= zoom_start) & (self.t_intersection_lidar_li[5:] <= zoom_end)
        ax_z_zoom.plot(self.t_intersection_lidar_li[5:][mask], self.res_xyzolwh_trk_l_measure_li[5:, 2][mask])
        ax_z_zoom.set_xlim(zoom_start, zoom_end)
        ax_z_zoom.autoscale(enable=True, axis='y')
        ax_z_zoom.annotate('(g)', xy=(0, 1), xycoords='axes fraction', xytext=(5, -5), textcoords='offset points',
                           ha='left', va='top')

        # ------------------------ ψ 残差 ------------------------
        ax_psi.plot(self.t_intersection_lidar_lu_nan[5:], self.res_xyzolwh_lidar_raw_nan[5:, 3], label='LiDAR Raw')
        ax_psi.plot(self.t_intersection_trk_lu_nan[5:], self.res_xyzolwh_trk_lu_nan[5:, 3], label='LiDAR&UWB')
        ax_psi.plot(self.t_intersection_lidar_lu_nan[5:], self.res_xyzolwh_trk_l_measure_lu_nan[5:, 3],
                    label='LiDAR&UWB $l_{\\mathrm{m}}$')
        ax_psi.plot(self.t_intersection_trk_li_nan[5:], self.res_xyzolwh_trk_li_nan[5:, 3], label='Fused LiDAR (ours)')
        ax_psi.plot(self.t_intersection_lidar_li_nan[5:], self.res_xyzolwh_trk_l_measure_li_nan[5:, 3],
                    label='Fused LiDAR $l_{\\mathrm{m}}$')
        ax_psi.set_xlabel('Time (s)')
        ax_psi.set_ylabel('$\\psi$ Residual (rad)')
        ax_psi.annotate('(d)', xy=(0, 1), xycoords='axes fraction',
                        xytext=(5, -5), textcoords='offset points', ha='left', va='top')

        mask = (self.t_intersection_lidar_lu[5:] >= zoom_start) & (self.t_intersection_lidar_lu[5:] <= zoom_end)
        ax_psi_zoom.plot(self.t_intersection_lidar_lu[5:][mask], self.res_xyzolwh_lidar_raw[5:, 3][mask])
        mask = (self.t_intersection_trk_lu[5:] >= zoom_start) & (self.t_intersection_trk_lu[5:] <= zoom_end)
        ax_psi_zoom.plot(self.t_intersection_trk_lu[5:][mask], self.res_xyzolwh_trk_lu[5:, 3][mask])
        mask = (self.t_intersection_lidar_lu[5:] >= zoom_start) & (self.t_intersection_lidar_lu[5:] <= zoom_end)
        ax_psi_zoom.plot(self.t_intersection_lidar_lu[5:][mask], self.res_xyzolwh_trk_l_measure_lu[5:, 3][mask])
        mask = (self.t_intersection_trk_li[5:] >= zoom_start) & (self.t_intersection_trk_li[5:] <= zoom_end)
        ax_psi_zoom.plot(self.t_intersection_trk_li[5:][mask], self.res_xyzolwh_trk_li[5:, 3][mask])
        mask = (self.t_intersection_lidar_li[5:] >= zoom_start) & (self.t_intersection_lidar_li[5:] <= zoom_end)
        ax_psi_zoom.plot(self.t_intersection_lidar_li[5:][mask], self.res_xyzolwh_trk_l_measure_li[5:, 3][mask])
        ax_psi_zoom.set_xlim(zoom_start, zoom_end)
        ax_psi_zoom.autoscale(enable=True, axis='y')
        ax_psi_zoom.annotate('(h)', xy=(0, 1), xycoords='axes fraction', xytext=(5, -5), textcoords='offset points',
                             ha='left', va='top')

        # 图例：从 ax_x 中获取句柄和标签，然后绘制在图例子图中
        handles, labels = ax_x.get_legend_handles_labels()
        ax_leg.legend(handles, labels, loc='center', ncol=3)
        ax_leg.axis('off')

        # 先调用 tight_layout 布局各子图再添加导引线,防止布局出现大量空白
        plt.tight_layout()

        # 然后添加导引线（此时导引线不会被布局算法考虑，也不会裁剪掉）
        add_zoom_lines(ax_x, ax_x_zoom, zoom_start, zoom_end, color="red", clip_on=False)
        add_zoom_lines(ax_y, ax_y_zoom, zoom_start, zoom_end, color="red", clip_on=False)
        add_zoom_lines(ax_z, ax_z_zoom, zoom_start, zoom_end, color="red", clip_on=False)
        add_zoom_lines(ax_psi, ax_psi_zoom, zoom_start, zoom_end, color="red", clip_on=False)

        self._reset_plot_defaults()

    def plot_t_xyzpsi(self):
        """
        绘制位置和航向角随时间的变化图（4幅子图）
        """
        self._set_plot_defaults()
        fig, (ax_leg, ax_tx, ax_ty, ax_tz, ax_tpsi) = plt.subplots(5, 1,
                                                        figsize=(15.6 / 2.54, 18 / 2.54),  # (8.27, 8)
                                                        gridspec_kw = {'height_ratios': [0.001, 1, 1, 1, 1]},
                                                        # constrained_layout = True
                                                                   )

        # x位置
        ax_tx.plot(self.t_intersection_lidar_lu_nan[5:], self.measurement_lidar_lu_nan[5:, 0], label='LiDAR Raw')
        ax_tx.plot(self.t_intersection_trk_lu_nan[5:], self.bboxes_fit_trk_lu_nan[5:, 0], label='Fitted LiDAR')
        ax_tx.plot(self.t_intersection_trk_lu_nan[5:], self.bboxes_trk_lu_nan[5:, 0], label='LiDAR&UWB')
        ax_tx.plot(self.t_intersection_lidar_lu_nan[5:], self.bbox_trk_l_measure_lu_nan[5:, 0],
                   label='LiDAR&UWB $l_{\mathrm{m}}$')

        ax_tx.plot(self.t_intersection_trk_li_nan[5:], self.bboxes_trk_li_nan[5:, 0], label='Fused LiDAR (ours)')
        ax_tx.plot(self.t_intersection_lidar_li_nan[5:], self.bboxes_trk_l_measure_li_nan[5:, 0],
                   label='Fused LiDAR $l_{\mathrm{m}}$')

        ax_tx.plot(self.timestamps_uwb[5:], self.xy_his_uwb[5:, 0], label='UWB Raw')
        ax_tx.plot(self.t_uwb_valid[5:], self.fitted_xy_uwb_valid[5:, 0], label='Fitted UWB')
        ax_tx.plot(self.t_uwb_valid[5:], self.xy_uwb_tracked_valid[5:, 0], label='Only UWB')
        ax_tx.scatter(self.timestamps_uwb_lu[self.is_outlier_lu], self.xy_his_uwb_lu[self.is_outlier_lu, 1],
                label='LiDAR&UWB Outliers', color='g', facecolors='none', marker='v')
        ax_tx.scatter(self.timestamps_uwb[self.is_outlier], self.xy_his_uwb[self.is_outlier, 0], label='UWB Outliers',
                      color='r', facecolors='none', marker='D')

        # ax_tx.set_xticklabels([])
        ax_tx.set_xlabel('Time (s)')
        ax_tx.set_ylabel('$x$ (m)')
        # ax_tx.set_title('(a)')
        # ax_tx.text(0.05, 0.95, '(a)', transform=ax_tx.transAxes, verticalalignment='top', horizontalalignment='left')
        ax_tx.annotate('(a)', xy=(0, 1), xycoords='axes fraction', xytext=(5, -5), textcoords='offset points',
                      ha='left', va='top')
        # ax_tx.legend(ncol=4)

        # y位置
        ax_ty.plot(self.t_intersection_lidar_lu_nan[5:], self.measurement_lidar_lu_nan[5:, 1], label='LiDAR Raw')
        ax_ty.plot(self.t_intersection_trk_lu_nan[5:], self.bboxes_fit_trk_lu_nan[5:, 1], label='Fitted LiDAR')
        ax_ty.plot(self.t_intersection_trk_lu_nan[5:], self.bboxes_trk_lu_nan[5:, 1], label='LiDAR&UWB')
        ax_ty.plot(self.t_intersection_lidar_lu_nan[5:], self.bbox_trk_l_measure_lu_nan[5:, 1],
                   label='LiDAR&UWB $l_{\mathrm{m}}$')

        ax_ty.plot(self.t_intersection_trk_li_nan[5:], self.bboxes_trk_li_nan[5:, 1], label='Fused LiDAR (ours)')
        ax_ty.plot(self.t_intersection_lidar_li_nan[5:], self.bboxes_trk_l_measure_li_nan[5:, 1],
                   label='Fused LiDAR $l_{\mathrm{m}}$')

        ax_ty.plot(self.timestamps_uwb[5:], self.xy_his_uwb[5:, 1], label='UWB Raw', zorder=1)
        ax_ty.plot(self.t_uwb_valid[5:], self.fitted_xy_uwb_valid[5:, 1], label='Fitted UWB', zorder=1)
        ax_ty.plot(self.t_uwb_valid[5:], self.xy_uwb_tracked_valid[5:, 1], label='Only UWB', zorder=1)
        ax_ty.scatter(self.timestamps_uwb_lu[self.is_outlier_lu], self.xy_his_uwb_lu[self.is_outlier_lu, 1],
                      label='LiDAR&UWB Outliers', color = 'g', facecolors = 'none', marker = 'v')
        ax_ty.scatter(self.timestamps_uwb[self.is_outlier], self.xy_his_uwb[self.is_outlier, 1], label='UWB Outliers',
                      color='r', facecolors='none', marker='D')
        ax_ty.set_xlabel('Time (s)')
        ax_ty.set_ylabel('$y$ (m)')
        # ax_ty.set_title('(b)')
        # ax_ty.text(0.05, 0.95, '(b)', transform=ax_ty.transAxes, verticalalignment='top', horizontalalignment='left')
        ax_ty.annotate('(b)', xy=(0, 1), xycoords='axes fraction', xytext=(5, -5), textcoords='offset points',
                      ha='left', va='top')
        # ax_ty.legend(ncol=4)

        # z位置
        ax_tz.plot(self.t_intersection_lidar_lu_nan[5:], self.measurement_lidar_lu_nan[5:, 2], label='LiDAR Raw')
        ax_tz.plot(self.t_intersection_trk_lu_nan[5:], self.bboxes_fit_trk_lu_nan[5:, 2], label='Fitted LiDAR')
        ax_tz.plot(self.t_intersection_trk_lu_nan[5:], self.bboxes_trk_lu_nan[5:, 2], label='LiDAR&UWB')
        ax_tz.plot(self.t_intersection_lidar_lu_nan[5:], self.bbox_trk_l_measure_lu_nan[5:, 2],
                   label='LiDAR&UWB $l_{\mathrm{m}}$')

        ax_tz.plot(self.t_intersection_trk_li_nan[5:], self.bboxes_trk_li_nan[5:, 2], label='Fused LiDAR (ours)')
        ax_tz.plot(self.t_intersection_lidar_li_nan[5:], self.bboxes_trk_l_measure_li_nan[5:, 2],
                   label='Fused LiDAR $l_{\mathrm{m}}$')
        # ax_tz.set_xticklabels([])
        ax_tz.set_xlabel('Time (s)')
        ax_tz.set_ylabel('$z$ (m)')
        # ax_tz.set_title('(c)')
        # ax_tz.text(0.05, 0.95, '(c)', transform=ax_tz.transAxes, verticalalignment='top', horizontalalignment='left')
        ax_tz.annotate('(c)', xy=(0, 1), xycoords='axes fraction', xytext=(5, -5), textcoords='offset points',
                      ha='left', va='top')
        # ax_tz.legend(ncol=4)

        # 航向角
        ax_tpsi.plot(self.t_intersection_lidar_lu_nan[5:], self.measurement_lidar_lu_nan[5:, 3], label='LiDAR Raw')
        ax_tpsi.plot(self.t_intersection_trk_lu_nan[5:], self.bboxes_fit_trk_lu_nan[5:, 3], label='Fitted LiDAR')
        ax_tpsi.plot(self.t_intersection_trk_lu_nan[5:], self.bboxes_trk_lu_nan[5:, 3], label='LiDAR&UWB')
        ax_tpsi.plot(self.t_intersection_lidar_lu_nan[5:], self.bbox_trk_l_measure_lu_nan[5:, 3],
                     label='LiDAR&UWB $l_{\mathrm{m}}$')

        ax_tpsi.plot(self.t_intersection_trk_li_nan[5:], self.bboxes_trk_li_nan[5:, 3], label='Fused LiDAR (ours)')
        ax_tpsi.plot(self.t_intersection_lidar_li_nan[5:], self.bboxes_trk_l_measure_li_nan[5:, 3],
                     label='Fused LiDAR $l_{\mathrm{m}}$')
        ax_tpsi.set_xlabel('Time (s)')
        ax_tpsi.set_ylabel('$\psi$ (rad)')
        # ax_tpsi.set_title('(d)')
        # ax_tpsi.text(0.05, 0.95, '(d)', transform=ax_tpsi.transAxes, verticalalignment='top', horizontalalignment='left')
        ax_tpsi.annotate('(d)', xy=(0, 1), xycoords='axes fraction', xytext=(5, -5), textcoords='offset points',
                      ha='left', va='top')
        # ax_tpsi.legend(ncol=4)

        handles, labels = ax_tx.get_legend_handles_labels()  # 从第一个子图获取所有图例句柄和标签（前提是各子图使用的标签一致）
        ax_leg.legend(handles, labels, loc='center', ncol=3)
        ax_leg.axis('off')  # 隐藏图例子图的坐标轴

        plt.tight_layout()
        self._reset_plot_defaults()

    def plot_xy_(self):
        """
        绘制 x-y 平面轨迹图
        """
        self._set_plot_defaults()
        fig = plt.figure(figsize=(8.27, 4))
        plt.plot(*self.measurement_lidar_lu_nan[5:, :2].T, label='LiDAR Raw')
        plt.plot(*self.bboxes_fit_trk_lu_nan[5:, :2].T, label='Fitted LiDAR')
        plt.plot(*self.bboxes_trk_lu_nan[5:, :2].T, label='LiDAR&UWB')
        plt.plot(*self.bbox_trk_l_measure_lu_nan[5:, :2].T, label='LiDAR&UWB $l_{\mathrm{m}}$')

        plt.plot(*self.bboxes_trk_li_nan[5:, :2].T, label='Fused LiDAR (ours)')
        plt.plot(*self.bboxes_trk_l_measure_li_nan[5:, :2].T, label='Fused LiDAR $l_{\mathrm{m}}$')

        plt.plot(*self.xy_his_uwb[5:, :2].T, label='UWB Raw', zorder=1)
        plt.plot(*self.fitted_xy_uwb_valid[5:, :2].T, label='Fitted UWB', zorder=1)
        plt.plot(*self.xy_uwb_tracked_valid[5:, :2].T, label='Only UWB', zorder=1)
        plt.scatter(*self.xy_his_uwb_lu[self.is_outlier_lu, :2].T, label='LiDAR&UWB Outliers', color='g',
                    facecolors='none', marker='v')
        plt.scatter(*self.xy_his_uwb[self.is_outlier, :2].T, label='UWB Outliers', color='r', facecolors='none',
                    marker='D')

        plt.legend(ncol=4)
        plt.xlabel('$x$ (m)')
        plt.ylabel('$y$ (m)')
        plt.title('')
        plt.axis('equal')
        plt.tight_layout()
        self._reset_plot_defaults()

    def plot_xy(self):
        """
        绘制 x-y 平面轨迹图：
          - 最下方为原图，
          - 原图上方绘制一个局部放大图，
          - 再在其上方绘制一个更大倍率的放大图，
          - 最上方放置图例。
        """
        self._set_plot_defaults()

        # 辅助函数：在两个坐标系间添加导引线和矩形框
        def add_zoom_lines(ax_from, ax_to, zoom_xlim, zoom_ylim, color="red", clip_on=False):
            # 在来源坐标系(ax_from)中绘制矩形框
            rect = Rectangle((zoom_xlim[0], zoom_ylim[0]),
                             zoom_xlim[1] - zoom_xlim[0],
                             zoom_ylim[1] - zoom_ylim[0],
                             linewidth=0.8, edgecolor=color, facecolor="none",
                             linestyle="--", clip_on=clip_on)
            ax_from.add_patch(rect)
            # 添加连接线：左上和右上分别连接左下和右下角点
            con_top = ConnectionPatch(xyA=(zoom_xlim[0], zoom_ylim[1]),
                                      coordsA=ax_from.transData,
                                      xyB=(zoom_xlim[0], zoom_ylim[0]),
                                      coordsB=ax_to.transData,
                                      color=color, linewidth=0.7, linestyle="--", zorder=10,
                                      clip_on=clip_on)
            con_bottom = ConnectionPatch(xyA=(zoom_xlim[1], zoom_ylim[1]),
                                         coordsA=ax_from.transData,
                                         xyB=(zoom_xlim[1], zoom_ylim[0]),
                                         coordsB=ax_to.transData,
                                         color=color, linewidth=0.7, linestyle="--", zorder=10,
                                         clip_on=clip_on)
            ax_to.add_artist(con_top)
            ax_to.add_artist(con_bottom)

        # 创建 4 行 1 列的布局：第一行为图例，第二行为放大图（放大图的放大图），
        # 第三行为放大图，第四行为原图。可根据需求调整 height_ratios。
        gs = gridspec.GridSpec(nrows=4, ncols=1, height_ratios=[0.001, 1, 1, 1])
        fig = plt.figure(figsize=(15.6 / 2.54, 18 / 2.54),  # (8.27, 8)
                         # constrained_layout = True
                         )
        ax_leg = fig.add_subplot(gs[0, 0])  # 图例
        ax_zoom2 = fig.add_subplot(gs[1, 0])  # 放大图的放大图（最高层）
        ax_zoom1 = fig.add_subplot(gs[2, 0])  # 放大图
        ax_main = fig.add_subplot(gs[3, 0])  # 原图

        # 在原图中绘制所有轨迹数据（与原函数基本一致）
        ax_main.plot(*self.states_lu[5:, :2].T, label='LiDAR&UWB Vehicle')
        ax_main.plot(*self.measurement_lidar_lu_nan[5:, :2].T, label='LiDAR Raw')
        ax_main.plot(*self.bboxes_fit_trk_lu_nan[5:, :2].T, label='Fitted LiDAR')
        ax_main.plot(*self.bboxes_trk_lu_nan[5:, :2].T, label='LiDAR&UWB')
        ax_main.plot(*self.bbox_trk_l_measure_lu_nan[5:, :2].T, label='LiDAR&UWB $l_{\\mathrm{m}}$')
        ax_main.plot(*self.bboxes_trk_li_nan[5:, :2].T, label='Fused LiDAR (ours)')
        ax_main.plot(*self.bboxes_trk_l_measure_li_nan[5:, :2].T, label='Fused LiDAR $l_{\\mathrm{m}}$')
        ax_main.plot(*self.xy_his_uwb[5:, :2].T, label='UWB Raw', zorder=1)
        ax_main.plot(*self.fitted_xy_uwb_valid[5:, :2].T, label='Fitted UWB', zorder=1)
        ax_main.plot(*self.xy_uwb_tracked_valid[5:, :2].T, label='Only UWB', zorder=1)
        ax_main.scatter(*self.xy_his_uwb_lu[self.is_outlier_lu, :2].T, label='LiDAR&UWB Outliers',
                        color='g', facecolors='none', marker='v')
        ax_main.scatter(*self.xy_his_uwb[self.is_outlier, :2].T, label='UWB Outliers',
                        color='r', facecolors='none', marker='D')
        ax_main.set_xlabel('$x$ (m)')
        ax_main.set_ylabel('$y$ (m)')
        ax_main.set_title('')
        ax_main.axis('equal')
        ax_main.annotate('(a)', xy=(0, 1), xycoords='axes fraction', xytext=(5, -5), textcoords='offset points',
                         ha='left', va='top')

        # 从原图中获取图例，并绘制到图例子图中
        handles, labels = ax_main.get_legend_handles_labels()
        ax_leg.legend(handles, labels, loc='center', ncol=3)
        ax_leg.axis('off')

        # 先调用 draw 更新原图的坐标范围
        fig.canvas.draw()
        xlim_main = ax_main.get_xlim()
        ylim_main = ax_main.get_ylim()
        center_x = (xlim_main[0] + xlim_main[1]) / 2.0
        center_y = (ylim_main[0] + ylim_main[1]) / 2.0
        width_main = xlim_main[1] - xlim_main[0]
        height_main = ylim_main[1] - ylim_main[0]

        # 定义第一层放大区域（ax_zoom1）：取原图范围的 1/8
        zoom1_width = width_main / 8.0
        zoom1_height = height_main / 8.0
        zoom1_xlim = (50, 50 + zoom1_width) # (center_x/2 - zoom1_width / 2.0, center_x/2 + zoom1_width / 2.0)
        zoom1_ylim = (-3, -3 + zoom1_height) # (center_y/2 - zoom1_height / 2.0, center_y/2 + zoom1_height / 2.0)

        # 定义第二层放大区域（ax_zoom2）：在 zoom1 的基础上进一步取其 1/4
        zoom2_width = zoom1_width / 16.0
        zoom2_height = zoom1_height / 16.0
        zoom2_xlim = (72.74, 72.74 + zoom2_width) # (center_x/2 - zoom2_width / 2.0, center_x/2 + zoom2_width / 2.0)
        zoom2_xlim_big = (72.74 - zoom2_width * 0.2, 72.74 + zoom2_width*1.05) # 用于防止两侧有些来回跳变点没有按照正确顺序绘制
        zoom2_ylim = (0.72, 0.72 + zoom2_height) # (center_y/2 - zoom2_height / 2.0, center_y/2 + zoom2_height / 2.0)

        # 辅助函数：对数据进行过滤，保留落在给定 zoom 区域内的点，并调用绘图函数
        def plot_zoom(ax, data, kind="line", **kwargs):
            # 取出缩放区间参数
            zoom_xlim = kwargs.pop('zoom_xlim')
            zoom_ylim = kwargs.pop('zoom_ylim')
            mask = (data[:, 0] >= zoom_xlim[0]) & (data[:, 0] <= zoom_xlim[1]) # &
                    # (data[:, 1] >= zoom_ylim[0]) & (data[:, 1] <= zoom_ylim[1]))
            if np.any(mask):
                if kind == "line":
                    ax.plot(data[mask, 0], data[mask, 1], **kwargs)
                elif kind == "scatter":
                    ax.scatter(data[mask, 0], data[mask, 1], **kwargs)

        # 在 ax_zoom1 中绘制各数据（无需图例，因此可不传 label 参数）
        plot_zoom(ax_zoom1, self.states_lu[5:, :2].copy(),
                  kind="line", zoom_xlim=zoom1_xlim, zoom_ylim=zoom1_ylim)
        plot_zoom(ax_zoom1, self.measurement_lidar_lu_nan[5:, :2].copy(),
                  kind="line", zoom_xlim=zoom1_xlim, zoom_ylim=zoom1_ylim)
        plot_zoom(ax_zoom1, self.bboxes_fit_trk_lu_nan[5:, :2].copy(),
                  kind="line", zoom_xlim=zoom1_xlim, zoom_ylim=zoom1_ylim)
        plot_zoom(ax_zoom1, self.bboxes_trk_lu_nan[5:, :2].copy(),
                  kind="line", zoom_xlim=zoom1_xlim, zoom_ylim=zoom1_ylim)
        plot_zoom(ax_zoom1, self.bbox_trk_l_measure_lu_nan[5:, :2].copy(),
                  kind="line", zoom_xlim=zoom1_xlim, zoom_ylim=zoom1_ylim)
        plot_zoom(ax_zoom1, self.bboxes_trk_li_nan[5:, :2].copy(),
                  kind="line", zoom_xlim=zoom1_xlim, zoom_ylim=zoom1_ylim)
        plot_zoom(ax_zoom1, self.bboxes_trk_l_measure_li_nan[5:, :2].copy(),
                  kind="line", zoom_xlim=zoom1_xlim, zoom_ylim=zoom1_ylim)
        plot_zoom(ax_zoom1, self.xy_his_uwb[5:, :2].copy(),
                  kind="line", zoom_xlim=zoom1_xlim, zoom_ylim=zoom1_ylim, zorder=1)
        plot_zoom(ax_zoom1, self.fitted_xy_uwb_valid[5:, :2].copy(),
                  kind="line", zoom_xlim=zoom1_xlim, zoom_ylim=zoom1_ylim, zorder=1)
        plot_zoom(ax_zoom1, self.xy_uwb_tracked_valid[5:, :2].copy(),
                  kind="line", zoom_xlim=zoom1_xlim, zoom_ylim=zoom1_ylim, zorder=1)
        plot_zoom(ax_zoom1, self.xy_his_uwb_lu[self.is_outlier_lu, :2].copy(),
                  kind="scatter", zoom_xlim=zoom1_xlim, zoom_ylim=zoom1_ylim,
                  color='g', facecolors='none', marker='v')
        plot_zoom(ax_zoom1, self.xy_his_uwb[self.is_outlier, :2].copy(),
                  kind="scatter", zoom_xlim=zoom1_xlim, zoom_ylim=zoom1_ylim,
                  color='r', facecolors='none', marker='D')
        # ax_zoom1.axis('equal')
        ax_zoom1.set_ylim(zoom1_ylim)
        # ax_zoom1.set_ylim(bottom=zoom1_ylim[0])
        # ax_zoom1.autoscale_view()
        ax_zoom1.set_xlim(zoom1_xlim)
        ax_zoom1.annotate('(b)', xy=(0, 1), xycoords='axes fraction', xytext=(5, -5), textcoords='offset points',
                          ha='left', va='top')

        # 在 ax_zoom2 中绘制更高倍率的放大图
        plot_zoom(ax_zoom2, self.states_lu[5:, :2].copy(),
                  kind="line", zoom_xlim=zoom2_xlim_big, zoom_ylim=zoom2_ylim)
        plot_zoom(ax_zoom2, self.measurement_lidar_lu_nan[5:, :2].copy(),
                  kind="line", zoom_xlim=zoom2_xlim_big, zoom_ylim=zoom2_ylim)
        plot_zoom(ax_zoom2, self.bboxes_fit_trk_lu_nan[5:, :2].copy(),
                  kind="line", zoom_xlim=zoom2_xlim_big, zoom_ylim=zoom2_ylim)
        plot_zoom(ax_zoom2, self.bboxes_trk_lu_nan[5:, :2].copy(),
                  kind="line", zoom_xlim=zoom2_xlim_big, zoom_ylim=zoom2_ylim)
        plot_zoom(ax_zoom2, self.bbox_trk_l_measure_lu_nan[5:, :2].copy(),
                  kind="line", zoom_xlim=zoom2_xlim_big, zoom_ylim=zoom2_ylim)
        plot_zoom(ax_zoom2, self.bboxes_trk_li_nan[5:, :2].copy(),
                  kind="line", zoom_xlim=zoom2_xlim_big, zoom_ylim=zoom2_ylim)
        plot_zoom(ax_zoom2, self.bboxes_trk_l_measure_li_nan[5:, :2].copy(),
                  kind="line", zoom_xlim=zoom2_xlim_big, zoom_ylim=zoom2_ylim)
        plot_zoom(ax_zoom2, self.xy_his_uwb[5:, :2].copy(),
                  kind="line", zoom_xlim=zoom2_xlim_big, zoom_ylim=zoom2_ylim, zorder=1)
        plot_zoom(ax_zoom2, self.fitted_xy_uwb_valid[5:, :2].copy(),
                  kind="line", zoom_xlim=zoom2_xlim_big, zoom_ylim=zoom2_ylim, zorder=1)
        plot_zoom(ax_zoom2, self.xy_uwb_tracked_valid[5:, :2].copy(),
                  kind="line", zoom_xlim=zoom2_xlim_big, zoom_ylim=zoom2_ylim, zorder=1)
        plot_zoom(ax_zoom2, self.xy_his_uwb_lu[self.is_outlier_lu, :2].copy(),
                  kind="scatter", zoom_xlim=zoom2_xlim_big, zoom_ylim=zoom2_ylim,
                  color='g', facecolors='none', marker='v')
        plot_zoom(ax_zoom2, self.xy_his_uwb[self.is_outlier, :2].copy(),
                  kind="scatter", zoom_xlim=zoom2_xlim_big, zoom_ylim=zoom2_ylim,
                  color='r', facecolors='none', marker='D')
        # ax_zoom2.axis('equal')
        ax_zoom2.set_ylim(zoom2_ylim)
        # ax_zoom2.set_ylim(bottom=zoom2_ylim[0])
        # ax_zoom2.autoscale_view()
        ax_zoom2.set_xlim(zoom2_xlim)
        ax_zoom2.annotate('(c)', xy=(0, 1), xycoords='axes fraction', xytext=(5, -5), textcoords='offset points',
                          ha='left', va='top')

        # 先调用 tight_layout 布局各子图再添加导引线,防止布局出现大量空白
        plt.tight_layout()
        # 添加导引线：原图与第一层放大图，第一层放大图与第二层放大图之间
        add_zoom_lines(ax_main, ax_zoom1, zoom1_xlim, zoom1_ylim, color="red", clip_on=False)
        add_zoom_lines(ax_zoom1, ax_zoom2, zoom2_xlim, zoom2_ylim, color="red", clip_on=False)

        self._reset_plot_defaults()

    def plot_violin(self):
        """
        绘制小提琴图，展示各个方法在 x, y, z, psi 四个维度的残差分布
        """
        self._set_plot_defaults()
        self._reset_plot_defaults()
        self._set_2font_size()
        fig, axes = plt.subplots(2, 2, figsize=(15.6 * 2 *2 / 3 / 2.54, 15 * 2 * 2 / 3 / 2.54),  # (8.27, 8)
                                 constrained_layout = True)
        titles = ['(a)', '(b)', '(c)', '(d)']
        ylabels = ['$x$ Residual (m)', '$y$ Residual (m)', '$z$ Residual (m)', '$\psi$ Residual (rad)']

        # 对于 x 和 y 维度，采用7种方法；z 和 psi 采用5种方法
        # x 方向残差数据
        methods_labels_xy = ['LiDAR Raw', 'LiDAR&UWB', 'LiDAR&UWB $l_{\mathrm{m}}$',
                             'Fused LiDAR (ours)', 'Fused LiDAR $l_{\mathrm{m}}$', 'UWB Raw', 'Only UWB']
        data_x = [
            self.res_xyzolwh_lidar_raw[5:, 0],
            self.res_xyzolwh_trk_lu[5:, 0],
            self.res_xyzolwh_trk_l_measure_lu[5:, 0],
            self.res_xyzolwh_trk_li[5:, 0],
            self.res_xyzolwh_trk_l_measure_li[5:, 0],
            # self.res_xy_uwb_raw_valid[5:, 0],
            # self.res_xy_uwb[5:, 0],
        ]
        # y 方向残差数据（与 x 同理）
        data_y = [
            self.res_xyzolwh_lidar_raw[5:, 1],
            self.res_xyzolwh_trk_lu[5:, 1],
            self.res_xyzolwh_trk_l_measure_lu[5:, 1],
            self.res_xyzolwh_trk_li[5:, 1],
            self.res_xyzolwh_trk_l_measure_li[5:, 1],
            # self.res_xy_uwb_raw_valid[5:, 1],
            # self.res_xy_uwb[5:, 1],
        ]
        # z 和 psi 方向残差数据（5种方法）
        methods_labels_zpsi = ['LiDAR Raw', 'LiDAR&UWB', 'LiDAR&UWB $l_{\mathrm{m}}$',
                               'Fused LiDAR (ours)', 'Fused LiDAR $l_{\mathrm{m}}$']
        data_z = [
            self.res_xyzolwh_lidar_raw[5:, 2],
            self.res_xyzolwh_trk_lu[5:, 2],
            self.res_xyzolwh_trk_l_measure_lu[5:, 2],
            self.res_xyzolwh_trk_li[5:, 2],
            self.res_xyzolwh_trk_l_measure_li[5:, 2],
        ]
        data_psi = [
            self.res_xyzolwh_lidar_raw[5:, 3],
            self.res_xyzolwh_trk_lu[5:, 3],
            self.res_xyzolwh_trk_l_measure_lu[5:, 3],
            self.res_xyzolwh_trk_li[5:, 3],
            self.res_xyzolwh_trk_l_measure_li[5:, 3],
        ]

        # 遍历四个子图分别绘制
        for idx, ax in enumerate(axes.flatten()):
            if idx == 0:
                data_list = data_x
                labels = methods_labels_xy
            elif idx == 1:
                data_list = data_y
                labels = methods_labels_xy
            elif idx == 2:
                data_list = data_z
                labels = methods_labels_zpsi
            else:  # idx == 3
                data_list = data_psi
                labels = methods_labels_zpsi

            # 拼接数据，构造 DataFrame 用于 Seaborn 绘图
            residuals_all = np.concatenate(data_list)
            types = []
            for label, arr in zip(labels, data_list):
                types.extend([label] * len(arr))
            df = pd.DataFrame({'Residual': residuals_all, 'Type': types})
            sns.violinplot(x='Type', y='Residual', data=df, inner='box', split=True, ax=ax) # native_scale=True, , cut=0
            # # 遍历所有绘图对象，找到 violin 主体的 PolyCollection 并取消其边框颜色
            # for pc in ax.collections:
            #     if isinstance(pc, mcoll.PolyCollection):
            #         pc.set_edgecolor('none')
            # 遍历所有 PolyCollection 对象，修改其边框宽度
            for pc in ax.collections:
                if isinstance(pc, mcoll.PolyCollection):
                    pc.set_linewidth(0.5)  # 修改这里的数值来设置期望的边框宽度
            ax.set_ylabel(ylabels[idx])
            ax.set_xlabel('')
            # ax.set_title(titles[idx])
            # ax.text(0.05, 0.95, titles[idx], transform=ax.transAxes, verticalalignment='top', horizontalalignment='left')
            ax.annotate(titles[idx], xy=(0, 1), xycoords='axes fraction', xytext=(5, -5), textcoords='offset points',
                        ha='left', va='top')
            ax.set_xticklabels(ax.get_xticklabels(), rotation=45)

        # plt.tight_layout()

    def plot_violin_uwb(self):
        """
        绘制小提琴图，展示各个方法在 x, y, z, psi 四个维度的残差分布
        """
        self._set_plot_defaults()
        self._reset_plot_defaults()
        self._set_2font_size()
        fig, axes = plt.subplots(1, 2, figsize=(17.57/2.54,9.82/2.54), #(15.6 * 2 * 2 / 3 / 2.54, 7 * 2 * 2 / 3 / 2.54),  # (8.27, 4)
                                 constrained_layout = True)
        titles = ['(e)', '(f)']
        ylabels = ['$x$ Residual (m)', '$y$ Residual (m)']

        # 对于 x 和 y 维度，采用7种方法；z 和 psi 采用5种方法
        # x 方向残差数据
        methods_labels_xy = ['Fused LiDAR (ours)', 'UWB Raw', 'Only UWB']
        data_x = [
            self.res_xyzolwh_trk_li[5:, 0],
            self.res_xy_uwb_raw_valid[5:, 0],
            self.res_xy_uwb[5:, 0],
        ]
        # y 方向残差数据（与 x 同理）
        data_y = [
            self.res_xyzolwh_trk_li[5:, 1],
            self.res_xy_uwb_raw_valid[5:, 1],
            self.res_xy_uwb[5:, 1],
        ]

        # 遍历四个子图分别绘制
        for idx, ax in enumerate(axes.flatten()):
            if idx == 0:
                data_list = data_x
                labels = methods_labels_xy
            elif idx == 1:
                data_list = data_y
                labels = methods_labels_xy

            # 拼接数据，构造 DataFrame 用于 Seaborn 绘图
            residuals_all = np.concatenate(data_list)
            types = []
            for label, arr in zip(labels, data_list):
                types.extend([label] * len(arr))
            df = pd.DataFrame({'Residual': residuals_all, 'Type': types})
            sns.violinplot(x='Type', y='Residual', data=df, inner='box', split=True, ax=ax) # native_scale=True, , cut=0
            # # 遍历所有绘图对象，找到 violin 主体的 PolyCollection 并取消其边框颜色
            # for pc in ax.collections:
            #     if isinstance(pc, mcoll.PolyCollection):
            #         pc.set_edgecolor('none')
            # 遍历所有 PolyCollection 对象，修改其边框宽度
            for pc in ax.collections:
                if isinstance(pc, mcoll.PolyCollection):
                    pc.set_linewidth(0.5)  # 修改这里的数值来设置期望的边框宽度
            ax.set_ylabel(ylabels[idx])
            ax.set_xlabel('')
            ax.set_xticklabels(ax.get_xticklabels(), rotation=45)
            ax.annotate(titles[idx], xy=(0, 1), xycoords='axes fraction', xytext=(5, -5), textcoords='offset points',
                        ha='left', va='top')

        # plt.tight_layout()

    def calculate_plot_rmse(self):
        """
        计算各组数据与拟合值之间的 RMSE，并打印结果，同时绘制柱状图
        采用与 plot_residuals2 相同的图形设置风格
        """
        self._set_plot_defaults()
        self._reset_plot_defaults()
        # 计算 RMSE（仅对有效数据段 [5:] 计算）
        rmse_x_y_lidar_raw = np.sqrt(np.mean(self.res_xyzolwh_lidar_raw[5:, :2] ** 2, axis=0))
        rmse_d_lidar_raw = np.sqrt(np.mean(np.sum(self.res_xyzolwh_lidar_raw[5:, :2] ** 2, axis=1)))

        rmse_x_y_trk_lu = np.sqrt(np.mean(self.res_xyzolwh_trk_lu[5:, :2] ** 2, axis=0))
        rmse_d_trk_lu = np.sqrt(np.mean(np.sum(self.res_xyzolwh_trk_lu[5:, :2] ** 2, axis=1)))
        rmse_x_y_trk_l_measure_lu = np.sqrt(np.mean(self.res_xyzolwh_trk_l_measure_lu[5:, :2] ** 2, axis=0))
        rmse_d_trk_l_measure_lu = np.sqrt(np.mean(np.sum(self.res_xyzolwh_trk_l_measure_lu[5:, :2] ** 2, axis=1)))

        rmse_x_y_trk_li = np.sqrt(np.mean(self.res_xyzolwh_trk_li[5:, :2] ** 2, axis=0))
        rmse_d_trk_li = np.sqrt( np.mean(np.sum(self.res_xyzolwh_trk_li[5:, :2] ** 2, axis=1)))
        rmse_x_y_trk_l_measure_li = np.sqrt(np.mean(self.res_xyzolwh_trk_l_measure_li[5:, :2] ** 2, axis=0))
        rmse_d_trk_l_measure_li = np.sqrt(np.mean(np.sum(self.res_xyzolwh_trk_l_measure_li[5:, :2] ** 2, axis=1)))

        rmse_x_y_raw_valid = np.sqrt(np.mean(self.res_xy_uwb_raw_valid[5:, :2] ** 2, axis=0))
        rmse_d_raw_valid = np.sqrt(np.mean(np.sum(self.res_xy_uwb_raw_valid[5:, :2] ** 2, axis=1)))
        rmse_x_y_uwb = np.sqrt(np.mean(self.res_xy_uwb[5:, :2] ** 2, axis=0))
        rmse_d_uwb = np.sqrt(np.mean(np.sum(self.res_xy_uwb[5:, :2] ** 2, axis=1)))

        # 打印结果
        print("RMSE_x_y_lidar_raw:", rmse_x_y_lidar_raw)
        print("RMSE_d_lidar_raw:", rmse_d_lidar_raw)
        print("RMSE_x_y_trk_lu:", rmse_x_y_trk_lu)
        print("RMSE_d_trk_lu:", rmse_d_trk_lu)
        print("RMSE_x_y_trk_l_measure_lu:", rmse_x_y_trk_l_measure_lu)
        print("RMSE_d_trk_l_measure_lu:", rmse_d_trk_l_measure_lu)
        print("RMSE_x_y_trk_li:", rmse_x_y_trk_li)
        print("RMSE_d_trk_li:", rmse_d_trk_li)
        print("RMSE_x_y_trk_l_measure_li:", rmse_x_y_trk_l_measure_li)
        print("RMSE_d_trk_l_measure_li:", rmse_d_trk_l_measure_li)
        print("RMSE_x_y_raw_valid:", rmse_x_y_raw_valid)
        print("RMSE_d_raw_valid:", rmse_d_raw_valid)
        print("RMSE_x_y_uwb:", rmse_x_y_uwb)
        print("RMSE_d_uwb:", rmse_d_uwb)
        print('')

        # 整理 RMSE 数据用于绘制柱状图（针对 x, y 分量分别绘制）
        rmse_values = {
            "$x$ LiDAR Raw": rmse_x_y_lidar_raw[0],
            "$y$ LiDAR Raw": rmse_x_y_lidar_raw[1],
            "$d$ LiDAR Raw": rmse_d_lidar_raw,
            "$x$ LiDAR&UWB": rmse_x_y_trk_lu[0],
            "$y$ LiDAR&UWB": rmse_x_y_trk_lu[1],
            "$d$ LiDAR&UWB": rmse_d_trk_lu,
            "$x$ LiDAR&UWB $l_{\mathrm{m}}$": rmse_x_y_trk_l_measure_lu[0],
            "$y$ LiDAR&UWB $l_{\mathrm{m}}$": rmse_x_y_trk_l_measure_lu[1],
            "$d$ LiDAR&UWB $l_{\mathrm{m}}$": rmse_d_trk_l_measure_lu,
            "$x$ Fused LiDAR (ours)": rmse_x_y_trk_li[0],
            "$y$ Fused LiDAR (ours)": rmse_x_y_trk_li[1],
            "$d$ Fused LiDAR (ours)": rmse_d_trk_li,
            "$x$ Fused LiDAR $l_{\mathrm{m}}$": rmse_x_y_trk_l_measure_li[0],
            "$y$ Fused LiDAR $l_{\mathrm{m}}$": rmse_x_y_trk_l_measure_li[1],
            "$d$ Fused LiDAR $l_{\mathrm{m}}$": rmse_d_trk_l_measure_li,
            "$x$ UWB Raw": rmse_x_y_raw_valid[0],
            "$y$ UWB Raw": rmse_x_y_raw_valid[1],
            "$d$ UWB Raw": rmse_d_raw_valid,
            "$x$ Only UWB": rmse_x_y_uwb[0],
            "$y$ Only UWB": rmse_x_y_uwb[1],
            "$d$ Only UWB": rmse_d_uwb,
        }

        # 将数据转换为长格式 DataFrame
        data = []
        for key, value in rmse_values.items():
            parts = key.split(maxsplit=1)  # 拆分为维度和方法
            if len(parts) < 2:
                continue
            dim, method = parts[0], parts[1]
            data.append({"Dimension": dim, "Method": method, "RMSE": value})
        df = pd.DataFrame(data)
        # sns.set(style="whitegrid") # 设置 seaborn 风格
        plt.figure(figsize=(14.74 / 2.54, 7.67 / 2.54),  # (8.27, 4)
                   constrained_layout = True)
        ax = sns.barplot(data=df, x="Dimension", y="RMSE", hue="Method") # x 轴为 Dimension, y 轴为 RMSE, hue 为不同方法
        ax.legend(bbox_to_anchor=(1.01, 0.5), loc='center left', frameon=False).set_title("")
        ax.set_title("")
        ax.set_xlabel('')
        max_height = max(p.get_height() for p in ax.patches) # 根据所有柱子的最大值计算 y 轴上限，增加 10% 作为余量
        coefficient = 1.2  # 系数 1.1 表示在最大值基础上增加 10%
        ax.set_ylim(0, max_height * coefficient)

        # 为每个柱子添加外框，并调整柱子宽度以增加组内间隔
        for p in ax.patches:
            # 添加外框
            p.set_edgecolor('black')
            p.set_linewidth(1)
            # 缩小柱子宽度（例如缩小至 90%）
            orig_width = p.get_width()
            new_width = orig_width * 0.9
            p.set_width(new_width)
            # 调整 x 位置使柱子居中（产生组内间隔）
            p.set_x(p.get_x() + (orig_width - new_width) / 2)

        min_rmse_by_dim = df.groupby("Dimension")["RMSE"].min() # 获取每个 Dimension 的最小 RMSE 值
        # 获取 x 轴分组信息：位置和对应标签
        xtick_positions = ax.get_xticks()  # 分组中心的 x 坐标
        dimensions = [label.get_text() for label in ax.get_xticklabels()]
        # 为每个柱子添加数字标签，若该柱子属于其分组最小值则加粗
        for p in ax.patches:
            height = p.get_height()
            center_x = p.get_x() + p.get_width() / 2
            # 计算该柱子中心点与各分组中心的距离，选取最近的分组
            idx = np.argmin(np.abs(xtick_positions - center_x))
            current_dim = dimensions[idx]
            # 如果当前柱子的高度与该分组最小值相等（允许微小误差）
            if abs(height - min_rmse_by_dim[current_dim]) < 1e-6:
                font_weight = 'bold'
            else:
                font_weight = 'normal'
            ax.text(
                center_x,  # X 坐标居中
                height + (max_height * 0.02),  # Y 坐标位于柱子顶端,向上偏移 2% 的最大高度
                f'{height:.4f}',  # 显示数值，保留两位小数
                ha='center',  # 水平居中
                va='bottom',  # 垂直置于柱子上方
                rotation=90,  # 文字旋转 180 度 fontsize=10,
                color='black',
                fontweight=font_weight
            )
        # plt.tight_layout()

    def _save(self, fig_name):
        # 获取当前激活的图
        fig = plt.gcf()

        # 格式列表
        formats = ["eps", "ps", "svg", "pdf", "png", "tif", "jpg"]
        for fmt in formats:
            dir_path = os.path.join("figures", fmt)
            os.makedirs(dir_path, exist_ok=True)
            file_path = os.path.join(dir_path, f"{fig_name}.{fmt}")
            # ps 和 eps 不支持透明背景，去掉 transparent=True
            if fmt in ['ps', 'eps']:
                fig.savefig(file_path, format=fmt, dpi=300)
            else:
                fig.savefig(file_path, format=fmt, dpi=300, transparent=True)

    def plot(self):
        self.plot_residuals()
        self.plot_t_xyzpsi()
        self.plot_xy()
        self.plot_violin()
        self.calculate_plot_rmse()
        self.show()

    def plot_and_save(self):
        self.plot_residuals()
        self._save("1_residuals")
        self.plot_t_xyzpsi()
        self._save("2_t_xyzpsi")
        self.plot_xy()
        self._save("3_xy")
        self.plot_violin()
        self._save("4_violin")
        self.plot_violin_uwb()
        self._save("4_violin_uwb")
        self.calculate_plot_rmse()
        self._save("5_rmse")
        self.show()

    def show(self):
        """
        调用 plt.show() 显示所有绘制的图形
        """
        plt.show()


def frame_visualization(bboxes, ids, states, gt_bboxes=None, gt_ids=None, pc=None, dets=None, name='', save_path=None):
    visualizer = visualization.Visualizer2D(name=name, figsize=(12, 12))
    if pc is not None:
        visualizer.handler_pc(pc)

    if gt_bboxes is not None:
        for _, bbox in enumerate(gt_bboxes):
            visualizer.handler_box(bbox, message='', color='black')
    dets = [d for d in dets if d.s >= 0.01]
    for det in dets:
        visualizer.handler_box(det, message='%.2f' % det.s, color='gray', linestyle='dashed')
    for _, (bbox, id, state_string) in enumerate(zip(bboxes, ids, states)):
        if Validity.valid(state_string):
            visualizer.handler_box(bbox, message='%.2f %s' % (bbox.s, id), color='red')
        else:
            visualizer.handler_box(bbox, message='%.2f %s' % (bbox.s, id), color='light_blue')

    # Save the image if save_path is provided
    if save_path:
        visualizer.save(save_path)
    # Show the image
    # visualizer.show()
    # Close the visualizer
    visualizer.close()


def sequence_mot(configs, data_loader, uwb_loader, kitti_uwb_loader, obj_type, sequence_id, img_folder, gt_bboxes=None,
                 gt_ids=None, visualize=False):
    os.makedirs(img_folder, exist_ok=True)

    tracker = MOTModel(configs)
    frame_num = len(data_loader)
    IDs, bboxes, states, types = list(), list(), list(), list()

    for timestamp, sensor, kitti_or_uwb_data in kitti_uwb_loader:
        if timestamp < 1593681370.855861162: # TODO: # 调试时所用，记得删除
            continue
        # if timestamp > 1593681370 + 5: # TODO: # 调试时所用，记得删除
        #     break
        frame_data = None
        uwb_data = None
        start = time.perf_counter()
        if sensor == SensorType.UWB_WITH_POSE:
            # Process the data from uwb_loader
            uwb_data = kitti_or_uwb_data
            tracker.frame_mot(None, uwb_data)
            end = time.perf_counter()
            print(f"UWB运行时间: {timestamp:.9f} {end - start:.9f} 秒")

        elif sensor == SensorType.LIDAR:
            lidar_frame_idx = data_loader.cur_frame - 1
            frame_data = kitti_or_uwb_data
            frame_data = FrameData(dets=frame_data['dets'], ego=frame_data['ego'], pc=frame_data['pc'],
                                   det_types=frame_data['det_types'], aux_info=frame_data['aux_info'],
                                   time_stamp=frame_data['time_stamp'])

            # mot
            results = tracker.frame_mot(frame_data, None)
            end = time.perf_counter()
            print(f"LIDAR运行时间: {timestamp:.9f} {end - start:.9f} 秒")
            # result_pred_bboxes = [trk[0] for trk in results]
            # result_pred_ids = [trk[1] for trk in results]
            # result_pred_states = [trk[2] for trk in results]
            # result_types = [trk[3] for trk in results]

            # visualization
            # img_save_path = os.path.join(img_folder, 'SEQ_{:}_Frame_{:}_of_{:}.png'.format(sequence_id, lidar_frame_idx + 1, frame_num))
            # visualize = False # TODO：调试使用，记得删除
            # if visualize:
            #     if gt_bboxes is not None and gt_ids is not None:
            #         frame_visualization(result_pred_bboxes, result_pred_ids, result_pred_states,
            #                             gt_bboxes[lidar_frame_idx], gt_ids[lidar_frame_idx], frame_data.pc, dets=frame_data.dets,
            #                             name='{:}_{:}'.format(args.name, lidar_frame_idx), save_path=img_save_path)
            #     else:
            #         frame_visualization(result_pred_bboxes, result_pred_ids, result_pred_states,
            #                             gt_bboxes=None, gt_ids=None, pc=frame_data.pc, dets=frame_data.dets,
            #                             name='{:}_{:}'.format(args.name, lidar_frame_idx), save_path=img_save_path)

            # # Wrap for output
            # IDs.append(result_pred_ids)
            # result_pred_bboxes = [BBox.bbox2array(bbox) for bbox in result_pred_bboxes]
            # bboxes.append(result_pred_bboxes)
            # states.append(result_pred_states)
            # types.append(result_types)
        else:
            raise ValueError("未定义的数据来源。")

    for trk in tracker.lidar_uwb_trackers:
        lidar_fitted = get_fitting_results(args.data_folder)
        # plotter = LidarUWBPlotter0(trk.states_and_derivatives, trk.z_his_lidar_and_derivatives, lidar_fitted)
        plotter2 = LidarUWBPlotter()
        plotter2.unpack_lidar_fitted(lidar_fitted)
        plotter2.preprocess_lidar_uwb_tracker(trk.states_and_derivatives, trk.z_his_lidar_and_derivatives,
                                              trk.z_his_uwb_and_derivatives)
        # plotter.plot()
        # plotter.show() # 显示所有图形
    for trk in tracker.lidar_trackers:
        lidar_fitted = get_fitting_results(args.data_folder)
        # plotter = LidarUWBPlotter0(trk.states_and_derivatives, trk.z_his_lidar_and_derivatives, lidar_fitted)
        plotter2.preprocess_lidar_tracker(trk.states_and_derivatives, trk.z_his_lidar_and_derivatives)
        # plotter.plot()
        # plotter.show()
    for trk in tracker.uwb_trackers:
        lidar_fitted = get_fitting_results(args.data_folder)
        plotter2.preprocess_uwb_data(trk.z_his_uwb_and_derivatives)
        plotter2.plot_and_save()


    # return IDs, bboxes, states, types

def main(name, obj_types, config_path, data_folder, uwb_xlsx_file, uwb_anchor_pose_xlsx_file, det_data_folder,
         result_folder, start_frame=0, token=0, process=1):
    for obj_type in obj_types:
        summary_folder = os.path.join(result_folder, 'summary', obj_type)
        img_folder = os.path.join(result_folder, 'img', obj_type)
        # simply knowing about all the segments
        file_names = sorted(os.listdir(os.path.join(data_folder, 'ego_info')))

        # load model configs
        configs = yaml.load(open(config_path, 'r'), Loader=yaml.Loader)

        for file_index, file_name in enumerate(file_names[:]):
            if file_index % process != token:
                continue
            print('START TYPE {:} SEQ {:} / {:}'.format(obj_type, file_index + 1, len(file_names)))
            segment_name = file_name.split('.')[0]

            # data_loader = NuScenesLoader(configs, [obj_type], segment_name, data_folder, det_data_folder, start_frame)
            data_loader = KittiLoader(configs, [obj_type], segment_name, data_folder, det_data_folder, start_frame)
            uwb_loader = UwbLoader(uwb_xlsx_file, configs['uwb_loader']['anchor_positions'])
            anchor_pose_loader = PoseLoader(uwb_anchor_pose_xlsx_file, batch_size=1)
            kitti_uwb_loader = KittiUwbLoader(data_loader, uwb_loader, anchor_pose_loader)

            # gt_bboxes, gt_ids = load_gt_bboxes(data_folder, [obj_type], segment_name)
            # ids, bboxes, states, types = sequence_mot(configs, data_loader, obj_type, file_index, gt_bboxes, gt_ids,
            #                                           args.visualize) # TODO: 是否补充另外两个参数
            ids, bboxes, states, types = sequence_mot(configs, data_loader, uwb_loader, kitti_uwb_loader, obj_type, file_index,
                                                      img_folder, visualize=args.visualize)

            frame_num = len(ids)
            for frame_index in range(frame_num):
                id_num = len(ids[frame_index])
                for i in range(id_num):
                    ids[frame_index][i] = '{:}_{:}'.format(file_index, ids[frame_index][i])

            np.savez_compressed(os.path.join(summary_folder, '{}.npz'.format(segment_name)),
                                ids=ids, bboxes=bboxes, states=states, types=types)

if __name__ == '__main__':
    result_folder = os.path.join(args.result_folder, args.name)
    os.makedirs(result_folder, exist_ok=True)
    summary_folder = os.path.join(result_folder, 'summary')
    os.makedirs(summary_folder, exist_ok=True)
    img_folder = os.path.join(result_folder, 'img')
    os.makedirs(img_folder, exist_ok=True)
    det_data_folder = os.path.join(args.data_folder, 'detection', args.det_name)

    obj_types = args.obj_types.split(',')
    for obj_type in obj_types:
        tmp_summary_folder = os.path.join(summary_folder, obj_type)
        os.makedirs(tmp_summary_folder, exist_ok=True)

    if args.process > 1:
        pool = multiprocessing.Pool(args.process)
        for token in range(args.process):
            result = pool.apply_async(main,
                                      args=(args.name, obj_types, args.config_path, args.data_folder,
                                            args.uwb_xlsx_file, args.anchor_pose_xlsx_file, det_data_folder,
                                            result_folder, 0, token, args.process))
        pool.close()
        pool.join()
    else:
        main(args.name, obj_types, args.config_path, args.data_folder, args.uwb_xlsx_file, args.anchor_pose_xlsx_file,
             det_data_folder, result_folder, args.start_frame, 0, 1)
