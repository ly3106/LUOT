# _用于删除SimpleTrack的程序，保留LUOT数据记录
from copy import deepcopy
import numpy as np, mot_3d.tracklet as tracklet, mot_3d.utils as utils
from .redundancy import RedundancyModule
from scipy.optimize import linear_sum_assignment
from .frame_data import FrameData
from .update_info_data import UpdateInfoData
from .data_protos import BBox, Validity
from .association import associate_dets_to_tracks
from . import visualization
from mot_3d import redundancy
import pdb, os
from mot_3d.tracklet import UWBTracklet
from configs.kitti_uwb_configs.config import MotionModel


class MOTModel:
    def __init__(self, configs):
        self.trackers = list()              # tracker for each single tracklet
        self.lidar_uwb_trackers = list()    # tracker for LiDAR and UWB fusion tracklet
        self.uwb_trackers = list()          # tracker for each single UWB tracklet
        self.lidar_trackers = list()        # tracker for each single LiDAR tracklet
        self.frame_count = 0                # record for the frames
        self.count = 0                      # record the obj number to assign ids
        self.time_stamp = None              # the previous time stamp
        self.redundancy = RedundancyModule(configs) # module for no detection cases

        non_key_redundancy_config = deepcopy(configs)
        non_key_redundancy_config['redundancy'] = {
            'mode': 'mm',
            'det_score_threshold': {'giou': 0.1, 'iou': 0.1, 'euler': 0.1},
            'det_dist_threshold': {'giou': -0.5, 'iou': 0.1, 'euler': 4}
        }
        self.non_key_redundancy = RedundancyModule(non_key_redundancy_config)

        self.configs = configs
        self.match_type = configs['running']['match_type']
        self.score_threshold = configs['running']['score_threshold']
        self.asso = configs['running']['asso']
        self.asso_thres = configs['running']['asso_thres'][self.asso]
        self.motion_model = configs['running']['motion_model']

        self.max_age = configs['running']['max_age_since_update']
        self.min_hits = configs['running']['min_hits_to_birth']

    @property
    def has_velo(self):
        return not (self.motion_model == 'kf' or self.motion_model == 'fbkf' or self.motion_model == 'ma')

    def frame_mot(self, input_data: FrameData, input_uwb_data):
        """ For each frame input, generate the latest mot results
        Args:
            input_data (FrameData): input data, including detection bboxes and ego information
            input_uwb_data: # TODO
        Returns:
            tracks on this frame: [(bbox0, id0), (bbox1, id1), ...]
        """
        if input_uwb_data is not None:
            timestamp_uwb = input_uwb_data['timestamp_s']
            uwb_pose_xyyaw = list(input_uwb_data['position'][:2]) + [input_uwb_data['yaw']]  # 提取 UWB Pose 数据
            distances = input_uwb_data['distances']  # 提取测距数据
            z = np.array(distances).reshape(-1, 1)
            if not self.lidar_uwb_trackers:
                lidar_uwb_tracker = UWBTracklet(
                    dim_x=MotionModel.DIM_X_CTRV_ZCV_3DBBOX.value,
                    dim_z_lidar=len(MotionModel.R_LIDAR_CTRV_3DBBOX.value),
                    dim_z_uwb=len(MotionModel.R_UWB.value), Q_w=np.diag(MotionModel.QW_CTRV_ZCV.value),
                    P=np.array(MotionModel.P_CTRV_ZCV_3DBBOX.value),
                    R_lidar=np.diag(MotionModel.R_LIDAR_CTRV_3DBBOX.value),
                    R_uwb=np.diag(MotionModel.R_UWB.value), dt=0.05)
                initial_state = lidar_uwb_tracker.init_state_with_uwb(input_uwb_data)
                lidar_uwb_tracker.x = initial_state.reshape([lidar_uwb_tracker.dim_x, 1])
                lidar_uwb_tracker.x_post = lidar_uwb_tracker.x.copy()
                # lidar_uwb_tracker.z = deepcopy(z)
                lidar_uwb_tracker.last_timestamp = lidar_uwb_tracker.current_timestamp = input_uwb_data['timestamp_s']
                lidar_uwb_tracker.record_states_and_derivatives()
                lidar_uwb_tracker.record_z_derivatives_uwb(z, uwb_pose_xyyaw, False)
                self.lidar_uwb_trackers.append(lidar_uwb_tracker)
                uwb_tracker = deepcopy(lidar_uwb_tracker)
                uwb_tracker.outlier_detector = uwb_tracker.outlier_detector_residual
                # uwb_tracker.Q_w = np.diag(MotionModel.QW_CTRV_ZCV_UWB.value)
                self.uwb_trackers.append(uwb_tracker)
            else:
                for trk in self.lidar_uwb_trackers + self.uwb_trackers:
                    is_outlier = trk.predict_update_uwb(timestamp_uwb, z, uwb_pose_xyyaw)
                    trk.record_states_and_derivatives()
                    trk.record_z_derivatives_uwb(z, uwb_pose_xyyaw, is_outlier)

            return None

        self.frame_count += 1

        # initialize the time stamp on frame 0
        if self.time_stamp is None:
            self.time_stamp = input_data.time_stamp

        if not input_data.aux_info['is_key_frame']:
            result = self.non_key_frame_mot(input_data)
            return result

        if 'kf' in self.motion_model:
            matched, unmatched_dets, unmatched_trks, matched_with_uwb, unmatched_dets_with_uwb, unmatched_trks_uwb \
                = self.forward_step_trk(input_data, input_uwb_data)

        # time_lag = input_data.time_stamp - self.time_stamp
        # # update the matched tracks
        # for t, trk in enumerate(self.trackers):
        #     if t not in unmatched_trks:
        #         for k in range(len(matched)):
        #             if matched[k][1] == t:
        #                 d = matched[k][0]
        #                 break
        #         if self.has_velo:
        #             aux_info = {
        #                 'velo': list(input_data.aux_info['velos'][d]),
        #                 'is_key_frame': input_data.aux_info['is_key_frame']}
        #         else:
        #             aux_info = {'is_key_frame': input_data.aux_info['is_key_frame']}
        #         update_info = UpdateInfoData(mode=1, bbox=input_data.dets[d], ego=input_data.ego,
        #             frame_index=self.frame_count, pc=input_data.pc,
        #             dets=input_data.dets, aux_info=aux_info)
        #         trk.update(update_info)
        #     else:
        #         result_bbox, update_mode, aux_info = self.redundancy.infer(trk, input_data, time_lag)
        #         aux_info = {'is_key_frame': input_data.aux_info['is_key_frame']}
        #         update_info = UpdateInfoData(mode=update_mode, bbox=result_bbox,
        #             ego=input_data.ego, frame_index=self.frame_count,
        #             pc=input_data.pc, dets=input_data.dets, aux_info=aux_info)
        #         trk.update(update_info)
        # Update the UWB trackers with LiDAR
        for t, trk in enumerate(self.lidar_uwb_trackers):
            if t not in unmatched_trks_uwb:
                for k in range(len(matched_with_uwb)):
                    if matched_with_uwb[k][1] == t:
                        d = matched_with_uwb[k][0]
                        break
                bbox_xyzolwhs = BBox.bbox2array(input_data.dets[d])
                bbox_txyzolwhs = np.hstack((input_data.time_stamp, bbox_xyzolwhs))
                z = np.array(bbox_txyzolwhs[1:8]).reshape(-1, 1)
                trk.predict_update_lidar(input_data.time_stamp, z, None, None)  # FIXME：补全[0., 0., 0., 0.]占位符
                trk.record_states_and_derivatives()
                trk.record_z_derivatives_lidar()
                # Update the LiDAR trackers only with LiDAR
                if not self.lidar_trackers:
                    lidar_tracker = UWBTracklet(
                        dim_x=MotionModel.DIM_X_CTRV_ZCV_3DBBOX.value,
                        dim_z_lidar=len(MotionModel.R_LIDAR_CTRV_3DBBOX.value),
                        dim_z_uwb=len(MotionModel.R_UWB.value), Q_w=np.diag(MotionModel.QW_CTRV_ZCV.value),
                        P=np.array(MotionModel.P_CTRV_ZCV_3DBBOX.value),
                        R_lidar=np.diag(MotionModel.R_LIDAR_CTRV_3DBBOX.value),
                        R_uwb=np.diag(MotionModel.R_UWB.value), dt=0.05)
                    initial_state = lidar_tracker.init_state_with_lidar(bbox_txyzolwhs)
                    lidar_tracker.x = initial_state.reshape([lidar_tracker.dim_x, 1])
                    lidar_tracker.x_post = lidar_tracker.x.copy()
                    lidar_tracker.last_timestamp = lidar_tracker.current_timestamp = input_data.time_stamp
                    lidar_tracker.record_states_and_derivatives()
                    lidar_tracker.z = deepcopy(z)
                    trk.record_z_derivatives_lidar()
                    self.lidar_trackers.append(lidar_tracker)
                else:
                    for trk in self.lidar_trackers:
                        trk.predict_update_lidar(input_data.time_stamp, z, None, None)  # FIXME：补全[0., 0., 0., 0.]占位符
                        trk.record_states_and_derivatives()
                        trk.record_z_derivatives_lidar()


        # # create new tracks for unmatched detections
        # for index in unmatched_dets:
        #     if self.has_velo:
        #         aux_info = {
        #             'velo': list(input_data.aux_info['velos'][index]),
        #             'is_key_frame': input_data.aux_info['is_key_frame']}
        #     else:
        #         aux_info = {'is_key_frame': input_data.aux_info['is_key_frame']}
        #
        #     track = tracklet.Tracklet(self.configs, self.count, input_data.dets[index], input_data.det_types[index],
        #         self.frame_count, aux_info=aux_info, time_stamp=input_data.time_stamp)
        #     self.trackers.append(track)
        #     self.count += 1

        # # remove dead tracks
        # track_num = len(self.trackers)
        # for index, trk in enumerate(reversed(self.trackers)):
        #     if trk.death(self.frame_count):
        #         self.trackers.pop(track_num - 1 - index)

        # # output the results
        # result = list()
        # for trk in self.trackers:
        #     state_string = trk.state_string(self.frame_count)
        #     result.append((trk.get_state(), trk.id, state_string, trk.det_type))

        result_uwb = list()
        for trk in self.lidar_uwb_trackers:
            result_uwb.append((trk.get_state(), 0))

        # # wrap up and update the information about the mot trackers
        # self.time_stamp = input_data.time_stamp
        # for trk in self.trackers:
        #     trk.sync_time_stamp(self.time_stamp)

        # return result

    def forward_step_trk(self, input_data: FrameData, input_uwb_data):
        dets = input_data.dets
        det_indexes = [i for i, det in enumerate(dets) if det.s >= self.score_threshold]
        dets = [dets[i] for i in det_indexes]

        # prediction and association
        # trk_preds = list()
        trk_uwb_preds = list()
        # for trk in self.trackers:
        #     trk_preds.append(trk.predict(input_data.time_stamp, input_data.aux_info['is_key_frame']))
        for trk in self.lidar_uwb_trackers:
            x, y, v_mag, yaw, yaw_rate, z, v_z, l, w, h = trk.state_transition(dt=input_data.time_stamp - trk.last_timestamp).flatten()
            trk_uwb_pred = BBox.array2bbox([x, y, z, yaw, l, w, h])
            trk_uwb_pred.s = 0.8
            trk_uwb_preds.append(trk_uwb_pred) # FIXME: 补充逻辑

        # for m-distance association
        trk_innovation_matrix = None
        uwb_trk_innovation_matrix = None
        if self.asso == 'm_dis':
            # trk_innovation_matrix = [trk.compute_innovation_matrix() for trk in self.trackers]
            uwb_trk_innovation_matrix = [trk.compute_innovation_matrix() for trk in self.lidar_uwb_trackers]

        # matched, unmatched_dets, unmatched_trks = associate_dets_to_tracks(dets, trk_preds,
        #     self.match_type, self.asso, self.asso_thres, trk_innovation_matrix)
        matched, unmatched_dets, unmatched_trks = (None,None,None)
        matched_with_uwb, unmatched_dets_with_uwb, unmatched_trks_uwb = associate_dets_to_tracks(
            dets, trk_uwb_preds, self.match_type, self.asso, self.asso_thres, uwb_trk_innovation_matrix)

        # for k in range(len(matched)):
        #     matched[k][0] = det_indexes[matched[k][0]]
        # for k in range(len(unmatched_dets)):
        #     unmatched_dets[k] = det_indexes[unmatched_dets[k]]
        for k in range(len(matched_with_uwb)):
            matched_with_uwb[k][0] = det_indexes[matched_with_uwb[k][0]]
        return matched, unmatched_dets, unmatched_trks, matched_with_uwb, unmatched_dets_with_uwb, unmatched_trks_uwb

    def non_key_forward_step_trk(self, input_data: FrameData):
        """ tracking on non-key frames (for nuScenes)
        """
        dets = input_data.dets
        det_indexes = [i for i, det in enumerate(dets) if det.s >= 0.5]
        dets = [dets[i] for i in det_indexes]

        # prediction and association
        trk_preds = list()
        for trk in self.trackers:
            trk_preds.append(trk.predict(input_data.time_stamp, input_data.aux_info['is_key_frame']))

        # for m-distance association
        trk_innovation_matrix = None
        if self.asso == 'm_dis':
            trk_innovation_matrix = [trk.compute_innovation_matrix() for trk in self.trackers]

        matched, unmatched_dets, unmatched_trks = associate_dets_to_tracks(dets, trk_preds,
            self.match_type, self.asso, self.asso_thres, trk_innovation_matrix)

        for k in range(len(matched)):
            matched[k][0] = det_indexes[matched[k][0]]
        for k in range(len(unmatched_dets)):
            unmatched_dets[k] = det_indexes[unmatched_dets[k]]
        return matched, unmatched_dets, unmatched_trks

    def non_key_frame_mot(self, input_data: FrameData):
        """ tracking on non-key frames (for nuScenes)
        """
        self.frame_count += 1
        # initialize the time stamp on frame 0
        if self.time_stamp is None:
            self.time_stamp = input_data.time_stamp

        if 'kf' in self.motion_model:
            matched, unmatched_dets, unmatched_trks = self.non_key_forward_step_trk(input_data)
        time_lag = input_data.time_stamp - self.time_stamp

        redundancy_bboxes, update_modes = self.non_key_redundancy.bipartite_infer(input_data, self.trackers)
        # update the matched tracks
        for t, trk in enumerate(self.trackers):
            if t not in unmatched_trks:
                for k in range(len(matched)):
                    if matched[k][1] == t:
                        d = matched[k][0]
                        break
                if self.has_velo:
                    aux_info = {
                        'velo': list(input_data.aux_info['velos'][d]),
                        'is_key_frame': input_data.aux_info['is_key_frame']}
                else:
                    aux_info = {'is_key_frame': input_data.aux_info['is_key_frame']}
                update_info = UpdateInfoData(mode=1, bbox=input_data.dets[d], ego=input_data.ego,
                    frame_index=self.frame_count, pc=input_data.pc,
                    dets=input_data.dets, aux_info=aux_info)
                trk.update(update_info)
            else:
                aux_info = {'is_key_frame': input_data.aux_info['is_key_frame']}
                update_info = UpdateInfoData(mode=update_modes[t], bbox=redundancy_bboxes[t],
                    ego=input_data.ego, frame_index=self.frame_count,
                    pc=input_data.pc, dets=input_data.dets, aux_info=aux_info)
                trk.update(update_info)

        # output the results
        result = list()
        for trk in self.trackers:
            state_string = trk.state_string(self.frame_count)
            result.append((trk.get_state(), trk.id, state_string, trk.det_type))

        # wrap up and update the information about the mot trackers
        self.time_stamp = input_data.time_stamp
        for trk in self.trackers:
            trk.sync_time_stamp(self.time_stamp)

        return result