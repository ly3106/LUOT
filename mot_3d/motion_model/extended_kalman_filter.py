"""
Many parts are borrowed from https://github.com/xinshuoweng/AB3DMOT

Modified to use Extended Kalman Filter and include new nonlinear observation functions d1 and d2.
"""

import numpy as np
from filterpy.kalman import ExtendedKalmanFilter
from ..data_protos import BBox


class ExtendedKalmanFilterMotionModel:
    def __init__(self, bbox: BBox, inst_type, time_stamp, covariance='default'):
        # The time stamp of last observation
        self.prev_time_stamp = time_stamp
        self.latest_time_stamp = time_stamp
        # Define constant velocity model
        self.score = bbox.s
        self.inst_type = inst_type

        # Initialize Extended Kalman Filter with state dimension 10 and measurement dimension 9
        self.kf = ExtendedKalmanFilter(dim_x=10, dim_z=9)

        # Initialize state vector with the first 7 elements from the bounding box and zeros for velocities
        self.kf.x[:7] = BBox.bbox2array(bbox)[:7].reshape((7, 1))
        self.kf.x[7:] = 0.0  # Initialize velocities to zero

        # State Transition Matrix (F)
        # Assuming a constant velocity model for the first 7 state variables and constant for velocities
        self.kf.F = np.array([
            [1, 0, 0, 0, 0, 0, 0, 1, 0, 0],
            [0, 1, 0, 0, 0, 0, 0, 0, 1, 0],
            [0, 0, 1, 0, 0, 0, 0, 0, 0, 1],
            [0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 1]
        ])

        # Initial Observation Matrix (H) for the linear part (first 7 measurements)
        self.linear_H = np.array([
            [1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 1, 0, 0, 0]
        ])

        # Initialize the Jacobian for nonlinear measurements as zeros
        self.nonlinear_H = np.zeros((2, 10))

        # Combine linear and nonlinear observation matrices
        # Final H_jacobian will be 9x10
        self.kf.H = np.vstack((self.linear_H, self.nonlinear_H))

        # No control input
        self.kf.B = np.zeros((10, 1))

        # Initial covariance matrices
        self.kf.P[7:, 7:] *= 1000.  # state uncertainty for velocities
        self.kf.P *= 10.  # overall state uncertainty

        # Process noise covariance
        # Adjust as necessary for your application
        self.kf.Q[-1, -1] *= 0.01
        self.kf.Q[7:, 7:] *= 0.01

        # Measurement noise covariance
        # Adjust these values based on sensor accuracy
        self.kf.R = np.eye(9)  # 9x9 measurement noise covariance

        self.covariance_type = covariance
        self.history = [bbox]

    def predict(self, time_stamp=None):
        """ Perform the prediction step of EKF """
        # Update the state transition matrix F with the time lag
        if time_stamp is not None:
            time_lag = time_stamp - self.prev_time_stamp
            self.kf.F = np.array([
                [1, 0, 0, 0, 0, 0, 0, time_lag, 0, 0],
                [0, 1, 0, 0, 0, 0, 0, 0, time_lag, 0],
                [0, 0, 1, 0, 0, 0, 0, 0, 0, time_lag],
                [0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 1, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 1]
            ])
            self.prev_time_stamp = time_stamp

        self.kf.predict()

        # Normalize angle theta to be within [-pi, pi]
        self.kf.x[3] = self.normalize_angle(self.kf.x[3])
        return

    def H_uwb_cv(self, x, pose_ac, aux_info):
        """
        Nonlinear observation functions h1 and h2.
        x: state vector
        aux_info: dictionary containing necessary auxiliary information
        Returns a 2-element array [h1, h2]
        """
        # Extract necessary state variables
        x_k = x[0]
        y_k = x[1]
        theta_k = x[3]

        x_ac_k = pose_ac[0]
        y_ac_k = pose_ac[1]
        psi_ac_k = pose_ac[00] # TODO: 确定这个值

        # Extract auxiliary information
        l_v2T = aux_info.get('l_v2T', 1.0)  # Default value 1.0 if not provided
        a = aux_info.get('a', 0.0)
        delta_h = aux_info.get('delta_h', 1.0)

        # Compute terms for h1
        term1_h1 = x_k - l_v2T * np.cos(psi_ac_k + theta_k) - x_ac_k - a * np.sin(psi_ac_k)
        term2_h1 = y_k - l_v2T * np.sin(psi_ac_k + theta_k) - y_ac_k + a * np.cos(psi_ac_k)
        h1 = np.sqrt(term1_h1 ** 2 + term2_h1 ** 2 + delta_h ** 2)

        # Compute terms for h2
        term1_h2 = x_k - l_v2T * np.cos(psi_ac_k + theta_k) - x_ac_k + a * np.sin(psi_ac_k)
        term2_h2 = y_k - l_v2T * np.sin(psi_ac_k + theta_k) - y_ac_k - a * np.cos(psi_ac_k)
        h2 = np.sqrt(term1_h2 ** 2 + term2_h2 ** 2 + delta_h ** 2)

        return np.array([h1, h2])

    def H_jacobian_uwb_cv(self, x, pose_ac, aux_info):
        """
        Compute the Jacobian matrix C_k for the nonlinear observation functions h1 and h2.
        x: state vector
        aux_info: dictionary containing necessary auxiliary information
        Returns a 2x10 Jacobian matrix
        """
        # Extract necessary state variables
        x_k = x[0]
        y_k = x[1]
        theta_k = x[3]

        x_ac_k = pose_ac[0]
        y_ac_k = pose_ac[1]
        psi_ac_k = pose_ac[00]  # TODO: 确定这个值

        # Extract auxiliary information
        l_v2T = aux_info.get('l_v2T', 1.0)
        a = aux_info.get('a', 0.0)
        delta_h = aux_info.get('delta_h', 1.0)

        # Compute h1 and h2 denominators
        term1_h1 = x_k - l_v2T * np.cos(psi_ac_k + theta_k) - x_ac_k - a * np.sin(psi_ac_k)
        term2_h1 = y_k - l_v2T * np.sin(psi_ac_k + theta_k) - y_ac_k + a * np.cos(psi_ac_k)
        h1 = np.sqrt(term1_h1 ** 2 + term2_h1 ** 2 + delta_h ** 2)

        term1_h2 = x_k - l_v2T * np.cos(psi_ac_k + theta_k) - x_ac_k + a * np.sin(psi_ac_k)
        term2_h2 = y_k - l_v2T * np.sin(psi_ac_k + theta_k) - y_ac_k - a * np.cos(psi_ac_k)
        h2 = np.sqrt(term1_h2 ** 2 + term2_h2 ** 2 + delta_h ** 2)

        # Prevent division by zero
        if h1 == 0:
            h1 = 1e-5
        if h2 == 0:
            h2 = 1e-5

        # Compute partial derivatives for h1
        dh1_dx = term1_h1 / h1
        dh1_dy = term2_h1 / h1
        dh1_dtheta = (l_v2T * ((x_k - x_ac_k) * np.sin(psi_ac_k + theta_k) -
                               (y_k - y_ac_k) * np.cos(psi_ac_k + theta_k) -
                               a * np.cos(theta_k))
                     ) / h1

        # Compute partial derivatives for h2
        dh2_dx = term1_h2 / h2
        dh2_dy = term2_h2 / h2
        dh2_dtheta = (l_v2T * ((x_k - x_ac_k) * np.sin(psi_ac_k + theta_k) -
                               (y_k - y_ac_k) * np.cos(psi_ac_k + theta_k) +
                               a * np.cos(theta_k))
                     ) / h2

        # Construct the Jacobian matrix C_k
        C_k = np.zeros((2, 10))
        C_k[0, 0] = dh1_dx
        C_k[0, 1] = dh1_dy
        C_k[0, 3] = dh1_dtheta

        C_k[1, 0] = dh2_dx
        C_k[1, 1] = dh2_dy
        C_k[1, 3] = dh2_dtheta

        return C_k

    def update(self, det_bbox: BBox, aux_info=None):
        """
        Updates the state vector with observed bbox and additional nonlinear measurements.
        """
        # Convert detected bbox to measurement vector (first 7 measurements are linear)
        linear_measurement = BBox.bbox2array(det_bbox)[:7]

        # Predict step
        self.predict()

        # Normalize angles in state
        self.kf.x[3] = self.normalize_angle(self.kf.x[3])

        # Normalize angles in measurement
        new_theta = self.normalize_angle(linear_measurement[3])

        # Angle correction to ensure the update is consistent
        predicted_theta = self.kf.x[3]
        angle_diff = self.normalize_angle(new_theta - predicted_theta)

        if np.abs(angle_diff) > np.pi / 2.0:
            # Adjust the angle to minimize the difference
            self.kf.x[3] += np.pi
            self.kf.x[3] = self.normalize_angle(self.kf.x[3])

        # Update the linear part of the measurement
        linear_measurement[3] = new_theta

        # Compute nonlinear measurements h1 and h2
        nonlinear_measurements = self.H_uwb_cv(self.kf.x, aux_info if aux_info else {})

        # Prepare the full measurement vector
        # First 7 are linear, last 2 are nonlinear h1 and h2
        measurement = np.hstack((linear_measurement, nonlinear_measurements))

        # Compute the Jacobian for the nonlinear part
        H_nonlinear = self.H_jacobian_uwb_cv(self.kf.x, aux_info if aux_info else {})

        # Update the full Jacobian matrix
        self.kf.H = np.vstack((self.linear_H, H_nonlinear))

        # Perform the EKF update with the full measurement
        # In filterpy, ExtendedKalmanFilter.update expects the measurement and the measurement function
        self.kf.update(measurement, HJacobian=self.kf.H, Hx=np.hstack((linear_measurement, nonlinear_measurements)))

        # Update the timestamp
        self.prev_time_stamp = self.latest_time_stamp

        # Normalize the updated angle
        self.kf.x[3] = self.normalize_angle(self.kf.x[3])

        # Update the score
        if det_bbox.s is None:
            self.score *= 0.01
        else:
            self.score = det_bbox.s

        # Convert state vector back to bounding box
        cur_bbox = self.kf.x[:7].reshape(-1).tolist()
        cur_bbox = BBox.array2bbox(cur_bbox + [self.score])
        self.history[-1] = cur_bbox
        return

    def get_prediction(self, time_stamp=None):
        """
        Advances the state vector and returns the predicted bounding box estimate.
        """
        self.predict(time_stamp)

        pred_x = self.kf.x.copy()
        pred_x[3] = self.normalize_angle(pred_x[3])
        pred_bbox = BBox.array2bbox(pred_x[:7].reshape(-1))

        self.history.append(pred_bbox)
        return pred_bbox

    def get_state(self):
        """
        Returns the current bounding box estimate.
        """
        return self.history[-1]

    def compute_innovation_matrix(self):
        """
        Compute the innovation matrix for association with Mahalanobis distance.
        """
        return np.matmul(np.matmul(self.kf.H, self.kf.P), self.kf.H.T) + self.kf.R

    def sync_time_stamp(self, time_stamp):
        self.time_stamp = time_stamp
        return

    @staticmethod
    def normalize_angle(angle):
        """
        Normalize an angle to be within [-pi, pi].
        """
        while angle > np.pi:
            angle -= 2.0 * np.pi
        while angle < -np.pi:
            angle += 2.0 * np.pi
        return angle
