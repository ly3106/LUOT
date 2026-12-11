import numpy as np
from .. import motion_model
from .. import life as life_manager
from ..update_info_data import UpdateInfoData
from ..frame_data import FrameData
from ..data_protos import BBox


class Tracklet:
    def __init__(self, configs, id, bbox: BBox, det_type, frame_index, time_stamp=None, aux_info=None):
        self.id = id
        self.time_stamp = time_stamp
        self.asso = configs['running']['asso']

        self.configs = configs
        self.det_type = det_type
        self.aux_info = aux_info

        # initialize different types of motion model
        self.motion_model_type = configs['running']['motion_model']
        # simple kalman filter
        if self.motion_model_type == 'kf':
            self.motion_model = motion_model.KalmanFilterMotionModel(
                bbox=bbox, inst_type=self.det_type, time_stamp=time_stamp, covariance=configs['running']['covariance'])

        # life and death management
        self.life_manager = life_manager.HitManager(configs, frame_index)
        # store the score for the latest bbox
        self.latest_score = bbox.s

    def predict(self, time_stamp=None, is_key_frame=True):
        """ in the prediction step, the motion model predicts the state of bbox
            the other components have to be synced
            the result is a BBox

            the ussage of time_stamp is optional, only if you use velocities
        """
        result = self.motion_model.get_prediction(time_stamp=time_stamp)
        self.life_manager.predict(is_key_frame=is_key_frame)
        self.latest_score = self.latest_score * 0.01
        result.s = self.latest_score
        return result

    def update(self, update_info: UpdateInfoData):
        """ update the state of the tracklet
        """
        self.latest_score = update_info.bbox.s
        is_key_frame = update_info.aux_info['is_key_frame']

        # only the direct association update the motion model
        if update_info.mode == 1 or update_info.mode == 3:
            self.motion_model.update(update_info.bbox, update_info.aux_info)
        else:
            pass
        self.life_manager.update(update_info, is_key_frame)
        return

    def get_state(self):
        """ current state of the tracklet
        """
        result = self.motion_model.get_state()
        result.s = self.latest_score
        return result

    def valid_output(self, frame_index):
        return self.life_manager.valid_output(frame_index)

    def death(self, frame_index):
        return self.life_manager.death(frame_index)

    def state_string(self, frame_index):
        """ the string describes how we get the bbox (e.g. by detection or motion model prediction)
        """
        return self.life_manager.state_string(frame_index)

    def compute_innovation_matrix(self):
        """ compute the innovation matrix for association with mahalonobis distance
        """
        return self.motion_model.compute_innovation_matrix()

    def sync_time_stamp(self, time_stamp):
        """ sync the time stamp for motion model
        """
        self.motion_model.sync_time_stamp(time_stamp)
        return

class UWBTracklet(motion_model.ExtendedKalmanFilterMotionModel):
    def __init__(self, dim_x, dim_z_lidar, dim_z_uwb, Q_w, P, R_lidar, R_uwb, dt=1.):
        super().__init__(dim_x, dim_z_lidar, dim_z_uwb, Q_w, P, R_lidar, R_uwb, dt)
        self.states_and_derivatives = []
        self.z_his_lidar_and_derivatives = []
        self.z_his_uwb_and_derivatives = []

    def record_states_and_derivatives(self):
        hx_xyzolwh = self.H_lidar(x = self.x_post, l=self.x_post[7], pose_lidar_mems=None)
        self.states_and_derivatives.append([self.last_timestamp, self.x_post, hx_xyzolwh])

    def record_z_derivatives_lidar(self):
        hx_xyzolwh = self.H_lidar(x=self.x_post, l=self.z[4], pose_lidar_mems=None)
        self.z_his_lidar_and_derivatives.append([self.last_timestamp, self.z, hx_xyzolwh])

    def record_z_derivatives_uwb(self, z, uwb_pose_xyyaw, is_outlier):
        hx_d1d2 = self.H_uwb_ctrv(x=self.x_post, pose_ac=uwb_pose_xyyaw)
        self.z_his_uwb_and_derivatives.append([self.last_timestamp, z, uwb_pose_xyyaw, hx_d1d2, is_outlier])

    def get_state(self):
        x, y, v_mag, yaw, yaw_rate, pz, v_z, l, w, h = self.x.flatten()
        result_state_uwb = BBox.array2bbox([x, y, pz, yaw, l, w, h])
        result_state_uwb.s = 0.8 # FIXME 临时设置
        return result_state_uwb