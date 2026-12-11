"""
程序功能：
将生成的对应id 3D目标的x,y,z,o,l,w,h,s，进行可视化手动拟合调试
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from csaps import csaps
import json
from scipy import stats
from distribution_test import perform_tests
from enum import Enum
from mpl_toolkits.axes_grid1.inset_locator import zoomed_inset_axes, mark_inset
from cycler import cycler
from pathlib import Path


class FitP(Enum):
    X = 0.913
    Y = 0.915
    Z = 0.974
    O = 0.9
    L = 0.9871794871794872
    W = 0.07692307692307693
    H = 0.9871794871794872
    SCORE = 0.9

class Residuals:
    def __init__(self):
        self.x = []
        self.y = []
        self.z = []
        self.o = []
        self.l = []
        self.w = []
        self.h = []
        self.score = []

        self.error_l = []
        self.error_w = []
        self.error_h = []


def load_lidar_with_timestamp(data_folder, target_ids=None):
    # If target_ids is None or empty, use all IDs
    if target_ids is None or len(target_ids) == 0:
        target_ids = []  # Initialize an empty list to load all IDs

    data_root = Path(data_folder).expanduser().resolve()
    npz_path = data_root / "detection/detector/dets/smoothing_spline_fitting_results.npz" # Path to the data file
    timestamp_path = data_root / "ts_info" / "scene-0001.json"

    data = np.load(npz_path, allow_pickle=True)

    with open(timestamp_path, 'r', encoding='utf-8') as file:
        timestamps_us = json.load(file)
        timestamps_s = np.array(timestamps_us) * 1e-6  # Convert μs to seconds

    ids = data['ids']
    bboxes = data['bboxes']

    # If target_ids is empty, use all IDs present in the data
    all_ids = set(id_str.split('_')[-1] for frame_ids in ids for id_str in frame_ids)
    if not target_ids:
        target_ids = list(map(int, all_ids))  # Include all IDs if target_ids is empty

    t_bbox = {id_: [] for id_ in target_ids}
    frame_idxs_target = {id_: [] for id_ in target_ids}
    for frame_idx, (frame_ids, frame_bboxes) in enumerate(zip(ids, bboxes)):
        for id_str, bbox in zip(frame_ids, frame_bboxes):
            try:
                numerical_id = int(id_str.split('_')[-1])
            except (IndexError, ValueError):
                continue

            if numerical_id in target_ids:
                x, y, z, o, l, w, h, score = bbox
                t_bbox[numerical_id].append([timestamps_s[frame_idx], x, y, z, o, l, w, h, score])
                frame_idxs_target[numerical_id].append(frame_idx)

    return frame_idxs_target, t_bbox, target_ids


def fit_smoothing_spline(time_in, x_in, time_out, p_x):
    if len(time_in) < 2: # Check if we have at least two data points to fit the spline
        return None  # Return None if not enough data points
    # Fit smoothing spline using csaps
    spline_x = csaps(time_in, x_in, smooth=p_x)     # Smoothing spline for x
    fitted_x = spline_x(time_out)                   # Evaluate the spline at the time points
    time_domain = [min(time_in), max(time_in)]
    return fitted_x, spline_x, time_domain


def compute_rmse(x_raw, y_raw, x_fitted, y_fitted):
    rmse_x = np.sqrt(np.mean((x_raw - x_fitted) ** 2))
    rmse_y = np.sqrt(np.mean((y_raw - y_fitted) ** 2))
    rmse_distance = np.sqrt(np.mean((x_raw - x_fitted) ** 2 + (y_raw - y_fitted) ** 2))
    return rmse_x, rmse_y, rmse_distance


def plot_residuals(ax, residuals, title, xlabel, ylabel='Density', x_unit=''):
    ax.hist(residuals, bins=150, density=True, alpha=0.6, color='g', label='FDH') # Frequency Distribution Histogram
    xmin, xmax = ax.get_xlim()
    x_range = np.linspace(xmin, xmax, 100)
    mean, std = np.mean(residuals), np.std(residuals)
    p = stats.norm.pdf(x_range, mean, std)
    ax.plot(x_range, p, 'k', linewidth=1, label='PDF')
    # ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    import re
    match = re.search(r'\([^)]+\)', title) # Use regex to extract the part within parentheses, including the parentheses
    number = match.group(0) if match else ''
    ax.annotate(number, xy=(0, 1), xycoords='axes fraction',
                xytext=(5, -5), textcoords='offset points', ha='left', va='top')
    ax.legend()
    ax.grid(True)
    ax.tick_params(direction='in')
    ax.text(0.05, 0.75, f'$\mu$: {mean:.4f}{x_unit}\n$\sigma$: {std:.4f}{x_unit}', transform=ax.transAxes,
            fontsize=12, verticalalignment='top')


def update_fit(frame_idxs_target, timestamp_bbox, target_ids):
    p_x, p_y, p_z, p_o, p_l, p_w, p_h, p_score = (slider.val for slider in
                                                  [slider_px, slider_py, slider_pz, slider_po,
                                                   slider_pl, slider_pw, slider_ph, slider_pscore]
                                                  )

    print(f"p_x={p_x}, p_y={p_y}, p_z={p_z}, p_o={p_o}, p_l={p_l}, p_w={p_w}, p_h={p_h}, p_score={p_score}")

    for ax in [ax1, ax2, ax3,  ax4, ax5, ax6, ax7, ax8, ax9,  ax11, ax12, ax13,  ax14, ax15, ax16, ax17, ax18,
               ax_l2gt, ax_w2gt, ax_h2gt,  ax_l2gt_pdf, ax_w2gt_pdf, ax_h2gt_pdf]:
        ax.clear()

    # Variables to accumulate errors for total RMSE calculation
    residuals = Residuals()

    total_rmse_distance = 0
    total_points = 0

    frame_idxs_fitted = []
    bboxes_fitted = []
    timestamps_s = []
    ids = []
    for id_target in target_ids:
        frame_ids, time, x, y, z, o, l, w, h, score = extract_t_bbox(frame_idxs_target, id_target, timestamp_bbox)
        o = np.unwrap(o)

        # Only perform fitting if there are at least 2 data points
        if len(time) >= 2:
            (fitted_x, fitted_y, fitted_z, fitted_o, fitted_l, fitted_w, fitted_h, fitted_score,
             spline_x, spline_y, spline_z, spline_o, spline_l, spline_w, spline_h, spline_score,
             time_domain) = fit_bbox(time, x, y, z, o, l, w, h, score,
                                     p_x, p_y, p_z, p_o, p_l, p_w, p_h, p_score)

            bbox_fitted = np.vstack(
                [fitted_x, fitted_y, fitted_z, fitted_o, fitted_l, fitted_w, fitted_h, fitted_score]).T.tolist()
            bboxes_fitted.extend(bbox_fitted)
            frame_idxs_fitted.extend(frame_ids)
            timestamps_s.extend(time.tolist())
            ids.extend([id_target] * len(time))

            total_points, total_rmse_distance \
                = draw_residual(x, y, z, o, l, w, h, score, fitted_x, fitted_y, fitted_z, fitted_o, fitted_l, fitted_w,
                                fitted_h, fitted_score, residuals, total_rmse_distance, total_points, time, id_target)
        else:
            print(f"ID {id_target} has insufficient data for spline fitting.")

    # Perform normality test on residuals
    (residuals_x, residuals_y, residuals_z, residuals_o, residuals_l, residuals_w, residuals_h, residuals_score,
     error_l, error_w, error_h) = [np.array(res) for res in
         [residuals.x, residuals.y, residuals.z, residuals.o, residuals.l, residuals.w, residuals.h, residuals.score,
          residuals.error_l, residuals.error_w, residuals.error_h]]
    # residuals_o = residuals_o[(residuals_o > -0.05) & (residuals_o < 0.05)] # FIXME: Remove outliers
    residuals_o = residuals_o[(residuals_o > -0.1) & (residuals_o < 0.1)]  # FIXME: Remove outliers

    total_rmse_x, total_rmse_y, total_rmse_z, total_rmse_o, total_rmse_l, total_rmse_w, total_rmse_h, total_rmse_score \
        = [np.sqrt(np.mean(res ** 2)) for res in
           [residuals_x, residuals_y, residuals_z, residuals_o, residuals_l, residuals_w, residuals_h, residuals_score]]
    total_rmse_distance /= total_points # Compute total RMSE for all IDs

    print(f"\nTotal RMSE - x: {total_rmse_x:.4f}, y: {total_rmse_y:.4f}, distance: {total_rmse_distance:.4f}")
    print(f"Total RMSE - z: {total_rmse_z:.4f}, o: {total_rmse_o:.4f}, l: {total_rmse_l:.4f}")
    print(f"Total RMSE - w: {total_rmse_w:.4f}, h: {total_rmse_h:.4f}, score: {total_rmse_score:.4f}")

    perform_tests(residuals_x, "res_x")
    perform_tests(residuals_y, "res_y")
    perform_tests(residuals_z, "res_z")
    perform_tests(residuals_o, "res_o")
    perform_tests(residuals_l, "res_l")
    perform_tests(residuals_w, "res_w")
    perform_tests(residuals_h, "res_h")
    perform_tests(residuals_score, "res_score")

    perform_tests(error_l, "error_l")
    perform_tests(error_w, "error_w")
    perform_tests(error_h, "error_h")

    plot_residuals(ax11, residuals_x, '(a) $x$ Normal Distribution Fit', '$x$ Residuals (m)', x_unit=' m')
    plot_residuals(ax12, residuals_y, '(b) $y$ Normal Distribution Fit', '$y$ Residuals (m)', x_unit=' m')
    plot_residuals(ax13, residuals_z, '(c) $z$ Normal Distribution Fit', '$z$ Residuals (m)', x_unit=' m')
    plot_residuals(ax14, residuals_o, '(d) $\psi$ Normal Distribution Fit', '$\psi$ Residuals (rad)', x_unit=' rad') # o
    plot_residuals(ax15, residuals_l, '(e) $l$ Normal Distribution Fit', '$l$ Residuals (m)', x_unit=' m')
    plot_residuals(ax16, residuals_w, '(f) $w$ Normal Distribution Fit', '$w$ Residuals (m)', x_unit=' m')
    plot_residuals(ax17, residuals_h, '(g) $h$ Normal Distribution Fit', '$h$ Residuals (m)', x_unit=' m')
    plot_residuals(ax18, residuals_score, '(h) $score$ Normal Distribution Fit', '$score$ Residuals')

    plot_residuals(ax_l2gt_pdf, error_l, '(a) $l$ Normal Distribution Fit', '$l$ Error (m)', x_unit=' m')
    plot_residuals(ax_w2gt_pdf, error_w, '(b) $w$ Normal Distribution Fit', '$w$ Error (m)', x_unit=' m')
    plot_residuals(ax_h2gt_pdf, error_h, '(c) $h$ Normal Distribution Fit', '$h$ Error (m)', x_unit=' m')


    # 创建局部放大图
    ax_xy_inset_1.set_xlim(26, 30)
    ax_xy_inset_1.set_ylim(-1, 1)
    mark_inset(ax_xy, ax_xy_inset_1, loc1=3, loc2=4, fc="none", ec="0.5") # 添加连接线

    ax_xy_inset_2.set_xlim(170, 174)
    ax_xy_inset_2.set_ylim(4.0, 5.5)
    mark_inset(ax_xy, ax_xy_inset_2, loc1=3, loc2=4, fc="none", ec="0.5") # 添加连接线

    # Set the labels and titles for each plot
    ax1.set_title('Raw and Fitted $x$')
    ax2.set_title('Raw and Fitted $y$')
    ax3.set_title('2D $xy$ Raw and Fitted')
    ax4.set_title('Raw and Fitted $z$')
    ax5.set_title('Raw and Fitted $\psi$') # o
    ax6.set_title('Raw and Fitted $l$')
    ax7.set_title('Raw and Fitted $w$')
    ax8.set_title('Raw and Fitted $h$')
    ax9.set_title('Raw and Fitted $score$')
    ax_l2gt.set_title('$l$ Error')
    ax_w2gt.set_title('$w$ Error')
    ax_h2gt.set_title('$h$ Error')
    # ax_xy.set_title('(a) 2D Raw and Fitted Trajectory')
    # ax_xy_inset_1.set_title('(b)')
    # ax_xy_inset_2.set_title('(c)')

    ax_xy.annotate('(a)', xy=(0, 1), xycoords='axes fraction', xytext=(5, -5), textcoords='offset points',
                   ha='left', va='top')
    ax_xy_inset_1.annotate('(b)', xy=(0, 1), xycoords='axes fraction', xytext=(5, -5), textcoords='offset points',
                           ha='left', va='top')
    ax_xy_inset_2.annotate('(c)', xy=(0, 1), xycoords='axes fraction', xytext=(5, -5), textcoords='offset points',
                           ha='left', va='top')

    ax1.set_ylabel('$x$ (m)')
    ax2.set_ylabel('$y$ (m)')
    ax3.set_ylabel('$y$ (m)')
    ax4.set_ylabel('$z$ (m)')
    ax5.set_ylabel('$\psi$ (rad)') # o
    ax6.set_ylabel('$l$ (m)')
    ax7.set_ylabel('$w$ (m)')
    ax8.set_ylabel('$h$ (m)')
    ax9.set_ylabel('$score$')
    ax_l2gt.set_ylabel('$l$ Error (m)')
    ax_w2gt.set_ylabel('$w$ Error (m)')
    ax_h2gt.set_ylabel('$h$ Error (m)')
    ax_xy.set_ylabel('$y$ (m)')

    ax3.set_xlabel('$x$ (m)')
    ax_xy.set_xlabel('$x$ (m)')
    for ax in [ax1, ax2, ax4, ax5, ax6, ax7, ax8, ax9, ax_l2gt, ax_w2gt, ax_h2gt]:
        ax.set_xlabel('Time (s)')

    ax1.legend(ncol=4)

    for ax in [ax1, ax2, ax3, ax4, ax5, ax6, ax7, ax8, ax9, ax_l2gt, ax_w2gt, ax_h2gt,
               ax_xy_inset_1, ax_xy_inset_2]:
        ax.grid(True)
        ax.tick_params(direction='in')

    ax_xy.patch.set_alpha(0)
    ax_xy.tick_params(direction='in')

    y_ticks = np.arange(-1.5 * np.pi, 1.5 * np.pi, 0.5 * np.pi)
    ax5.set_yticks(y_ticks)
    ax5.set_yticklabels([f'{int(y / np.pi)}π' if y % np.pi == 0 else f'{y / np.pi:.1f}π' for y in y_ticks])


    # fig_x_y.tight_layout()  # Adjust spacing between subplots
    # fig_zolwhs.tight_layout()
    # fig_pdf.tight_layout(pad=3.0)
    # fig_lwh2gt.tight_layout()
    # fig_lwh2gt_pdf.tight_layout(pad=3.0)
    # fig_xy.tight_layout()

    # Redraw the new plots
    for f in [fig_x_y, fig_zolwhs, fig_pdf, fig_lwh2gt, fig_lwh2gt_pdf, fig_xy]:
        f.canvas.draw_idle()

    Path("./mot_results/kitti_uwb/output_imgs/").mkdir(parents=True, exist_ok=True)
    for idx, f in enumerate([fig_x_y, fig_zolwhs, fig_pdf, fig_lwh2gt, fig_lwh2gt_pdf, fig_xy], 1):
        f.savefig(f"./mot_results/kitti_uwb/output_imgs/figure_{idx}.svg", transparent=True)
    for idx, f in enumerate([fig_x_y, fig_zolwhs, fig_pdf, fig_lwh2gt, fig_lwh2gt_pdf, fig_xy], 1):
        f.savefig(f"./mot_results/kitti_uwb/output_imgs/figure_{idx}.pdf", transparent=True)
    for idx, f in enumerate([fig_x_y, fig_zolwhs, fig_pdf, fig_lwh2gt, fig_lwh2gt_pdf, fig_xy], 1):
        f.savefig(f"./mot_results/kitti_uwb/output_imgs/figure_{idx}.eps", transparent=True)
    for idx, f in enumerate([fig_x_y, fig_zolwhs, fig_pdf, fig_lwh2gt, fig_lwh2gt_pdf, fig_xy], 1):
        f.savefig(f"./mot_results/kitti_uwb/output_imgs/figure_{idx}.png", transparent=True)

    frame_idxs_full, bboxes_full, timestamps_full, ids_full \
        = fill_empty_frames(bboxes_fitted, frame_idxs_fitted, timestamps_s, ids)

    # return frame_idxs_fitted, bboxes_fitted, timestamps_s, ids
    return timestamps_full, bboxes_full, ids_full


def fit_bbox_for_output(frame_idxs_target, timestamp_bbox, target_ids):
    p_x, p_y, p_z, p_o, p_l, p_w, p_h, p_score = (p.value for p in
                                                  [FitP.X, FitP.Y, FitP.Z, FitP.O, FitP.L, FitP.W, FitP.H, FitP.SCORE]
                                                  )

    frame_idxs_fitted = []
    bboxes_fitted = []
    timestamps_s = []
    ids = []
    splines = []
    for id_target in target_ids:
        frame_ids, time, x, y, z, o, l, w, h, score = extract_t_bbox(frame_idxs_target, id_target, timestamp_bbox)
        o = np.unwrap(o)

        # Only perform fitting if there are at least 2 data points
        if len(time) >= 2:
            (fitted_x, fitted_y, fitted_z, fitted_o, fitted_l, fitted_w, fitted_h, fitted_score,
             spline_x, spline_y, spline_z, spline_o, spline_l, spline_w, spline_h, spline_score,
             time_domain) = fit_bbox(time, x, y, z, o, l, w, h, score,
                                     p_x, p_y, p_z, p_o, p_l, p_w, p_h, p_score)

            bbox_fitted = np.vstack(
                [fitted_x, fitted_y, fitted_z, fitted_o, fitted_l, fitted_w, fitted_h, fitted_score]).T.tolist()
            bboxes_fitted.extend(bbox_fitted)
            frame_idxs_fitted.extend(frame_ids)
            timestamps_s.extend(time.tolist())
            ids.extend([id_target] * len(time))
            splines.append([spline_x, spline_y, spline_z, spline_o, spline_l, spline_w, spline_h, spline_score,
                            time_domain])
        else:
            print(f"ID {id_target} has insufficient data for spline fitting.")

    # frame_idxs_full, bboxes_full, timestamps_full, ids_full = fill_empty_frames(
    #     bboxes_fitted, frame_idxs_fitted, timestamps_s, ids)

    return timestamps_s, bboxes_fitted, ids, splines # timestamps_s, frame_idxs_fitted, bboxes_fitted, ids
    # return timestamps_full, bboxes_full, ids_full


def fit_bbox(time, x, y, z, o, l, w, h, score, p_x, p_y, p_z, p_o, p_l, p_w, p_h, p_score):
    fitted_x, spline_x, time_domain = fit_smoothing_spline(time, x, time, p_x)
    fitted_y, spline_y, _ = fit_smoothing_spline(time, y, time, p_y)
    fitted_z, spline_z, _ = fit_smoothing_spline(time, z, time, p_z)
    fitted_o, spline_o, _ = fit_smoothing_spline(time, o, time, p_o)
    fitted_l, spline_l, _ = fit_smoothing_spline(time, l, time, p_l)
    fitted_w, spline_w, _ = fit_smoothing_spline(time, w, time, p_w)
    fitted_h, spline_h, _ = fit_smoothing_spline(time, h, time, p_h)
    fitted_score, spline_score, _ = fit_smoothing_spline(time, score, time, p_score)
    return (fitted_x, fitted_y, fitted_z, fitted_o, fitted_l, fitted_w, fitted_h, fitted_score,
            spline_x, spline_y, spline_z, spline_o, spline_l, spline_w, spline_h, spline_score,
            time_domain)


def extract_t_bbox(frame_idxs_target, id_target, timestamp_bbox):
    frame_ids = frame_idxs_target[id_target]
    t_bbox = timestamp_bbox[id_target]
    t_bbox = np.array(t_bbox)
    time = t_bbox[:, 0]
    x = t_bbox[:, 1]
    y = t_bbox[:, 2]
    z = t_bbox[:, 3]
    o = t_bbox[:, 4]
    l = t_bbox[:, 5]
    w = t_bbox[:, 6]
    h = t_bbox[:, 7]
    score = t_bbox[:, 8]
    return frame_ids, time, x, y, z, o, l, w, h, score


def draw_residual(x, y, z, o, l, w, h, score, fitted_x, fitted_y, fitted_z, fitted_o, fitted_l, fitted_w, fitted_h,
                  fitted_score, residuals, total_rmse_distance, total_points, time,
                  id_target):
    # Plot raw data and fitted data for x, y, z, o, l, w, h, score
    ax1.plot(time, x, label=f'Raw $x$ {id_target}')
    ax1.plot(time, fitted_x, '--', label=f'Fitted $x$ {id_target}')
    ax2.plot(time, y, label=f'Raw $y$ {id_target}')
    ax2.plot(time, fitted_y, '--', label=f'Fitted $y$ {id_target}')
    ax3.plot(x, y, label=f'$xy$ {id_target} Raw')
    ax3.plot(fitted_x, fitted_y, '--', label=f'$xy$ {id_target} Fitted')
    ax4.plot(time, z, label=f'Raw $z$ {id_target}')
    ax4.plot(time, fitted_z, '--', label=f'Fitted $z$ {id_target}')
    ax5.plot(time, o, label=f'Raw $\psi$ {id_target}') # o
    ax5.plot(time, fitted_o, '--', label=f'Fitted $\psi$ {id_target}') # o
    ax6.plot(time, l, label=f'Raw $l$ {id_target}')
    ax6.plot(time, fitted_l, '--', label=f'Fitted $l$ {id_target}')
    ax7.plot(time, w, label=f'Raw $w$ {id_target}')
    ax7.plot(time, fitted_w, '--', label=f'Fitted $w$ {id_target}')
    ax8.plot(time, h, label=f'Raw $h$ {id_target}')
    ax8.plot(time, fitted_h, '--', label=f'Fitted $h$ {id_target}')
    ax9.plot(time, score, label=f'Raw $score$ {id_target}')
    ax9.plot(time, fitted_score, '--', label=f'Fitted $score$ {id_target}')
    ax_l2gt.plot(time, l - 4.631, label=f'l$ {id_target} Raw')
    ax_w2gt.plot(time, w - 1.789, label=f'w$ {id_target} Raw')
    ax_h2gt.plot(time, h - 1.495, label=f'h$ {id_target} Raw')

    ax_xy.plot(x, y, label=f'{id_target} Raw')
    ax_xy.plot(fitted_x, fitted_y, '--', label=f'{id_target} Fitted')
    ax_xy.set_aspect('equal')
    ax_xy.set_ylim(-3, 100)
    ax_xy_inset_1.plot(x, y, label=f'{id_target} Raw')
    ax_xy_inset_1.plot(fitted_x, fitted_y, '--', label=f'{id_target} Fitted')
    ax_xy_inset_2.plot(x, y, label=f'{id_target} Raw')
    ax_xy_inset_2.plot(fitted_x, fitted_y, '--', label=f'{id_target} Fitted')
    ax_xy.legend(ncol=4)

    # Compute RMSE for this ID and add to total
    rmse_x, rmse_y, rmse_distance = compute_rmse(x, y, fitted_x, fitted_y)
    print(f'ID {id_target} - RMSE x: {rmse_x:.4f}, RMSE y: {rmse_y:.4f}, RMSE distance: {rmse_distance:.4f}')
    # Calculate residuals (difference between raw and fitted values)
    residuals.x.extend(x - fitted_x)  # Add residuals for x
    residuals.y.extend(y - fitted_y)  # Add residuals for y
    residuals.z.extend(z - fitted_z)  # Add residuals for z
    residuals.o.extend(o - fitted_o)  # Add residuals for o
    residuals.l.extend(l - fitted_l)  # Add residuals for l
    residuals.w.extend(w - fitted_w)  # Add residuals for w
    residuals.h.extend(h - fitted_h)  # Add residuals for h
    residuals.score.extend(score - fitted_score)  # Add residuals for score

    residuals.error_l.extend(l - 4.631)  # FIXME: hyperparameter needs to set in advance
    residuals.error_w.extend(w - 1.789)
    residuals.error_h.extend(h - 1.495)
    # Accumulate RMSE
    total_rmse_distance += rmse_distance * len(x)  # Multiply by number of points to weight
    total_points += len(x)
    return total_points, total_rmse_distance


def fill_empty_frames(bboxes_fitted, frame_idxs_fitted, timestamps_s, ids):
    """
    实现缺失帧的补全空内容。

    参数:
      bboxes_fitted: 每一帧目标框数据的列表，每个元素为列表或数组。
      frame_idxs_fitted: 已排序的帧号列表。
      timestamps_s: 时间戳列表。
      ids: 与帧对应的ID列表。

    返回:
      补全后的四个变量，其中帧索引以完整的NumPy数组形式返回：
        frame_idxs_full, bboxes_full, timestamps_full, ids_full

    Complete missing frames with empty.

    Parameters:
      bboxes_fitted: List storing bounding box data for each frame.
      frame_idxs_fitted: Sorted list of frame numbers.
      timestamps_s: List of timestamps.
      ids: List of IDs corresponding to frames.

    Returns:
      Four variables after completion, with frame indices returned as a complete NumPy array:
        frame_idxs_full, bboxes_full, timestamps_full, ids_full
    """
    # 转换帧号列表为NumPy数组 Convert frame_idxs_fitted to a NumPy array
    frame_idxs_arr = np.array(frame_idxs_fitted)

    # 获取最大帧索引 Get the maximum frame index
    frame_idxs_max = frame_idxs_arr[-1]

    # 构建完整帧索引区间 Build the complete frame index range
    frame_idxs_full = np.arange(0, frame_idxs_max + 1)
    n_frames = len(frame_idxs_full)

    # 初始化存放数据的结果数组，dtype为object（用于存储列表或其他对象）
    # Initialize result arrays with dtype=object to store lists or objects
    bboxes_full = np.empty(n_frames, dtype=object)
    timestamps_full = np.empty(n_frames, dtype=object)
    ids_full = np.empty(n_frames, dtype=object)

    # 默认填充每个位置为独立的空列表（不能用np.full直接填充，避免所有元素为同一个列表）
    # Fill each position with an individual empty list (np.full would fill with the same list instance)
    bboxes_full[:] = [[] for _ in range(n_frames)]
    # timestamps_full[:] = [[] for _ in range(n_frames)]
    # ids_full[:] = [[] for _ in range(n_frames)]

    # 利用数组索引将已有数据赋值到对应位置，避免了显式for循环
    # Use array indexing to assign existing data to corresponding positions, avoiding explicit loops
    bboxes_full[frame_idxs_arr] = bboxes_fitted
    timestamps_full[frame_idxs_arr] = timestamps_s
    ids_full[frame_idxs_arr] = ids

    return frame_idxs_full, bboxes_full, timestamps_full, ids_full


def define_sliders(frame_idxs_target, timestamp_bbox, target_ids):
    global slider_px, slider_py, slider_pz, slider_po, slider_pl, slider_pw, slider_ph, slider_pscore
    fig_slider = plt.figure(figsize=(6, 3))
    # Create sliders for adjusting smoothing parameters
    ax_slider_px = fig_slider.add_axes([0.25, 0.1, 0.65, 0.03], facecolor='lightgoldenrodyellow')
    ax_slider_py = fig_slider.add_axes([0.25, 0.2, 0.65, 0.03], facecolor='lightgoldenrodyellow')
    ax_slider_pz = fig_slider.add_axes([0.25, 0.3, 0.65, 0.03], facecolor='lightgoldenrodyellow')
    ax_slider_po = fig_slider.add_axes([0.25, 0.4, 0.65, 0.03], facecolor='lightgoldenrodyellow')
    ax_slider_pl = fig_slider.add_axes([0.25, 0.5, 0.65, 0.03], facecolor='lightgoldenrodyellow')
    ax_slider_pw = fig_slider.add_axes([0.25, 0.6, 0.65, 0.03], facecolor='lightgoldenrodyellow')
    ax_slider_ph = fig_slider.add_axes([0.25, 0.7, 0.65, 0.03], facecolor='lightgoldenrodyellow')
    ax_slider_pscore = fig_slider.add_axes([0.25, 0.8, 0.65, 0.03], facecolor='lightgoldenrodyellow')
    slider_px = Slider(ax_slider_px, 'Smoothing p_x', 0, 1, valinit=FitP.X.value)
    slider_py = Slider(ax_slider_py, 'Smoothing p_y', 0, 1, valinit=FitP.Y.value)
    slider_pz = Slider(ax_slider_pz, 'Smoothing p_z', 0, 1, valinit=FitP.Z.value)
    slider_po = Slider(ax_slider_po, 'Smoothing p_o', 0, 1, valinit=FitP.O.value)
    slider_pl = Slider(ax_slider_pl, 'Smoothing p_l', 0, 1, valinit=FitP.L.value)
    slider_pw = Slider(ax_slider_pw, 'Smoothing p_w', 0, 1, valinit=FitP.W.value)
    slider_ph = Slider(ax_slider_ph, 'Smoothing p_h', 0, 1, valinit=FitP.H.value)
    slider_pscore = Slider(ax_slider_pscore, 'Smoothing p_score', 0, 1, valinit=FitP.SCORE.value)
    # Connect the sliders to the update function
    slider_px.on_changed(lambda val: update_fit(frame_idxs_target, timestamp_bbox, target_ids))
    slider_py.on_changed(lambda val: update_fit(frame_idxs_target, timestamp_bbox, target_ids))
    slider_pz.on_changed(lambda val: update_fit(frame_idxs_target, timestamp_bbox, target_ids))
    slider_po.on_changed(lambda val: update_fit(frame_idxs_target, timestamp_bbox, target_ids))
    slider_pl.on_changed(lambda val: update_fit(frame_idxs_target, timestamp_bbox, target_ids))
    slider_pw.on_changed(lambda val: update_fit(frame_idxs_target, timestamp_bbox, target_ids))
    slider_ph.on_changed(lambda val: update_fit(frame_idxs_target, timestamp_bbox, target_ids))
    slider_pscore.on_changed(lambda val: update_fit(frame_idxs_target, timestamp_bbox, target_ids))


def main(data_folder):
    # Load data
    frame_idxs_target, timestamp_bbox, target_ids = load_lidar_with_timestamp(data_folder, [0, 144, 160, 165, 170, 172, 179, 675, 736])
    create_figs()
    define_sliders(frame_idxs_target, timestamp_bbox, target_ids)
    timestamps_s, bboxes, ids = update_fit(frame_idxs_target, timestamp_bbox, target_ids) # Display the initial plot
    plt.show()
    # np.savez('fitted_bboxes.npz', timestamps=timestamps_s, bboxes=bboxes, ids=ids)
    # print("Fitted bboxes saved to 'fitted_bboxes.npz'")
    project_root = Path(__file__).resolve().parents[1]
    output_dir = project_root / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "fitted_bboxes.npz"
    np.savez(
        output_path,
        timestamps=timestamps_s,
        bboxes=bboxes,
        ids=ids,
    )
    print(f"拟合结果已保存到: {output_path}")


def create_figs():
    global fig_x_y, ax1, ax2, ax3, \
        fig_zolwhs, ax4, ax5, ax6, ax7, ax8, ax9, \
        fig_pdf, ax11, ax12, ax13, ax14, ax15, ax16, ax17, ax18, \
        fig_lwh2gt, ax_l2gt, ax_w2gt, ax_h2gt, \
        fig_lwh2gt_pdf, ax_l2gt_pdf, ax_w2gt_pdf, ax_h2gt_pdf, \
        fig_xy, ax_xy, ax_xy_inset_1, ax_xy_inset_2

    # plt.rc('lines', linewidth=1.5 * 0.5)
    # plt.rc('axes', linewidth=1.0 * 0.5)
    # plt.rc('grid', linewidth=0.8 * 0.5)

    dark2 = plt.get_cmap('Dark2').colors # 获取两个调色板的颜色列表
    set1 = plt.get_cmap('Set1').colors # 将两个颜色列表拼接为一个新的列表
    combined_colors = list(dark2) + list(set1) # 使用拼接后的颜色列表创建颜色循环
    combined_cycler = cycler(color=combined_colors)
    plt.rc('axes', prop_cycle=combined_cycler)
    # plt.rcParams['font.family'] = 'STIXGeneral' # 设置整体字体为
    plt.rcParams['mathtext.fontset'] = 'cm'
    # n_colors = 17
    # colors = plt.cm.viridis(np.linspace(0, 1, n_colors))
    # order = alternating_order(n_colors)
    # colors = colors[order]
    # plt.rcParams['axes.prop_cycle'] = cycler(color=colors)
    # Create figure and subplots
    fig_x_y, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(8.27, 8), constrained_layout=True)
    fig_zolwhs, ((ax4, ax5), (ax6, ax7), (ax8, ax9)) = plt.subplots(3, 2, figsize=(8.27 * 2, 6),
                                                                    constrained_layout=True)
    # fig_pdf, ((ax11, ax12), (ax13, ax14), (ax15, ax16), (ax17, ax18)) = plt.subplots(4, 2, figsize=(8.27, 12))
    fig_pdf, ((ax11, ax12, ax13, ax14), (ax15, ax16, ax17, ax18)) = plt.subplots(2, 4, figsize=(8.27*3/2, 6),
                                                                                 constrained_layout=True)
    fig_lwh2gt, (ax_l2gt, ax_w2gt, ax_h2gt) = plt.subplots(3, 1, figsize=(8.27, 8), constrained_layout=True)
    fig_lwh2gt_pdf, ((ax_l2gt_pdf, ax_w2gt_pdf), (ax_h2gt_pdf, _)) = plt.subplots(2, 2, figsize=(8.27, 6),
                                                                                  constrained_layout=True)
    fig_xy, ax_xy = plt.subplots(figsize=(8.27, 5), constrained_layout=True)
    ax_xy_inset_1 = zoomed_inset_axes(ax_xy, zoom=20, loc="upper left", bbox_to_anchor=(0.06, 0.6), bbox_transform=ax_xy.transAxes)  # zoom 控制放大倍数
    ax_xy_inset_2 = zoomed_inset_axes(ax_xy, zoom=20, loc="upper right", bbox_to_anchor=(0.98, 0.6), bbox_transform=ax_xy.transAxes)  # zoom 控制放大倍数


def alternating_order(n):
    order = []
    i, j = 0, n - 1
    while i <= j:
        if i == j:
            order.append(i)
        else:
            order.extend([i, j])
        i += 1
        j -= 1
    return order


def get_fitting_results(data_folder):
    frame_idxs_target, timestamp_bbox, target_ids = load_lidar_with_timestamp(data_folder, [0, 144, 160, 165, 170, 172, 179, 675, 736])
    timestamps_s, bboxes, ids, splines = fit_bbox_for_output(frame_idxs_target, timestamp_bbox, target_ids)
    return timestamps_s, bboxes, ids, splines

# TODO： 将拟合数据转换到ZVISION坐标系下，与使用ZVISION原始观测值进行对比，计算卒噪声标准差

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_folder",
        type=str,
        default="./datasets/kitti",
    )
    args = parser.parse_args()

    get_fitting_results(args.data_folder)
    main(args.data_folder)
