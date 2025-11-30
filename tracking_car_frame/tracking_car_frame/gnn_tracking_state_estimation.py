"""
Global Nearest Neighbor (GNN) data association + 3D Kalman tracking (CV model)
with 6D state [x, y, z, vx, vy, vz], measurement [x, y, z], and STATIC/DYNAMIC tagging.
"""

import math
import numpy as np
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
from filterpy.kalman import KalmanFilter
from scipy.optimize import linear_sum_assignment
from vision_msgs.msg import BoundingBox2D

############################## TUNABLE GNN / GATING PARAMETERS ##############################

# Chi-square threshold for 3D (df=3) at 99% => ~11.345
GATE_D2_CHI2_3D_99 = 11.345

# Track logic defaults
MAX_MISSES     = 2          # delete after > 2 consecutive track misses
CONFIRM_HITS   = 2          # initial tent => confirmed at the 2nd hits

# Motion state tuning
DYN_SPEED_THRESH  = 0.30    # m/s => 30 cm/s above the peak noise

DYN_CONF_RATIO    = 1.5     # speed must be > 1.5 × vel_std
POS_JITTER_THRESH = 0.03    # meters of recent position jitter
MAX_POS_HIST_LEN  = 6       # max frames of position history
DISP_THRESH       = 0.10    # meters of end-to-start displacement over window


############################## TRACK CLASS (3D) ##############################

@dataclass
class Track3D:
    track_id: int
    kf: KalmanFilter
    hits: int = 0
    misses: int = 0
    confirmed: bool = False
    last_meas_xyz: Optional[np.ndarray] = None
    last_meas_xyz_map: Optional[np.ndarray] = None
    classification: str = "UNKNOWN" # default class name until classification process in main.py
    bbox: Optional[BoundingBox2D] = None # bbox
    # Motion state helpers in map frame
    state: str = "STATIC"      # "STATIC" or "DYNAMIC"
    pos_history: deque = None  # stores recent (x, y, z) for jitter

    def __post_init__(self):
        if self.pos_history is None:
            self.pos_history = deque(maxlen=MAX_POS_HIST_LEN)

    def predict_prior(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return x_prior, P_prior without mutating the KF yet
        """
        x_prior = self.kf.F @ self.kf.x
        P_prior = self.kf.F @ self.kf.P @ self.kf.F.T + self.kf.Q
        return x_prior, P_prior

    def apply_update(self, z: np.ndarray, x_prior: np.ndarray, P_prior: np.ndarray):
        """
        Set prior then run the standard KF update with z=(x,y,z)
        """
        self.kf.x = x_prior
        self.kf.P = P_prior
        self.kf.update(z)
        self.last_meas_xyz = z.copy()
    
    @property
    def position_car(self) -> Tuple[float, float, float]:
        """
        Track Position in car_frame
        """
        return float(self.kf.x[0]), float(self.kf.x[1]), float(self.kf.x[2])

    @property
    def velocity_car(self) -> Tuple[float, float, float]:
        """
        Track Velocity in car_frame
        """
        return float(self.kf.x[3]), float(self.kf.x[4]), float(self.kf.x[5])

############################## TRACKER MANAGER (3D) ##############################

class GNNMultiTracker3DinCarFrame:
    def __init__(self,
                 dt: float = 1.0,
                 gate_d2: float = GATE_D2_CHI2_3D_99,
                 max_misses: int = MAX_MISSES,
                 confirm_hits: int = CONFIRM_HITS,
                 # motion classification params:
                 dyn_speed_thresh: float = DYN_SPEED_THRESH,
                 dyn_conf_ratio: float = DYN_CONF_RATIO,
                 pos_jitter_thresh: float = POS_JITTER_THRESH,
                 history_len: int = MAX_POS_HIST_LEN,
                 accel_var: float = 0.05,
                 meas_std: float = 0.04,
                 logger=None):
        self.dt = dt
        self.gate_d2 = gate_d2
        self.max_misses = max_misses
        self.confirm_hits = confirm_hits
        self.next_track_id = 1
        self.tracks: Dict[int, Track3D] = {}

        # motion classification params
        self.dyn_speed_thresh = dyn_speed_thresh
        self.dyn_conf_ratio = dyn_conf_ratio
        self.pos_jitter_thresh = pos_jitter_thresh
        self.history_len = history_len

        # model params to rebuild F/Q on dt change
        self.accel_var = accel_var
        self.meas_std = meas_std

        # store logger
        self.logger = logger
    
    def push_map_position(self, track_id: int, x_map: float, y_map: float, z_map: float) -> None:
        """
        Store the latest Kalman position of this track in map frame.
        Used for STATIC/DYNAMIC classification based on displacement/jitter.
        """
        tr = self.tracks.get(track_id)
        if tr is None:
            return
        tr.pos_history.append((float(x_map), float(y_map), float(z_map)))

    def set_track_state_from_abs_velocity(self,
                                        track_id: int,
                                        abs_vx: float,
                                        abs_vy: float,
                                        abs_vz: float,
                                        speed_thresh: float = DYN_SPEED_THRESH) -> None:
        """
        Update STATIC/DYNAMIC state using only the absolute velocity (in any inertial frame)
        If speed > speed_thresh -> DYNAMIC, else STATIC.
        """
        tr = self.tracks.get(track_id)
        if tr is None:
            return

        speed = math.sqrt(abs_vx * abs_vx + abs_vy * abs_vy + abs_vz * abs_vz)

        if self.logger is not None:
            self.logger.info(
                f"[STATE] track_id={track_id} | speed={speed:.3f} m/s "
                f"(vx={abs_vx:.3f}, vy={abs_vy:.3f}, vz={abs_vz:.3f})"
            )

        tr.state = "DYNAMIC" if speed > speed_thresh else "STATIC"

    # def set_track_state_from_abs_velocity(self,
    #                                       track_id: int,
    #                                       abs_vx: float,
    #                                       abs_vy: float,
    #                                       abs_vz: float,
    #                                       speed_thresh: float = DYN_SPEED_THRESH,
    #                                       disp_thresh: float = DISP_THRESH,
    #                                       min_history: int = 3) -> None:
    #     """
    #     Update STATIC/DYNAMIC state using:
    #       - absolute obstacle speed in car frame (abs_vx, abs_vy, abs_vz)
    #       - displacement in map frame over recent history.

    #     An object is marked DYNAMIC only if:
    #       - speed > speed_thresh  AND
    #       - displacement in map frame > disp_thresh
    #     Otherwise we treat it as STATIC (or keep previous state early on).
    #     """
    #     tr = self.tracks.get(track_id)
    #     if tr is None:
    #         return

    #     # speed from absolute velocity in car frame
    #     speed = math.sqrt(abs_vx * abs_vx + abs_vy * abs_vy + abs_vz * abs_vz)

    #     # optional debug logging
    #     if self.logger is not None:
    #         self.logger.info(
    #             f"[CarFrame] track_id={track_id} | speed={speed:.3f} m/s "
    #             f"(vx={abs_vx:.3f}, vy={abs_vy:.3f}, vz={abs_vz:.3f})"
    #         )

    #     # displacement in map frame from position history
    #     disp = 0.0
    #     if len(tr.pos_history) >= 2:
    #         a = np.array(tr.pos_history[0], dtype=float)
    #         b = np.array(tr.pos_history[-1], dtype=float)
    #         disp = float(np.linalg.norm(b - a))

    #     # If not enough history yet, be conservative (default STATIC)
    #     if len(tr.pos_history) < min_history:
    #         # only flip to DYNAMIC if speed is clearly large AND disp already big
    #         if (speed > speed_thresh) and (disp > disp_thresh):
    #             tr.state = "DYNAMIC"
    #         else:
    #             # keep whatever it was; initial default is STATIC
    #             pass
    #         return

    #     # Full decision once we have enough history
    #     if (speed > speed_thresh) and (disp > disp_thresh):
    #         tr.state = "DYNAMIC"
    #     else:
    #         tr.state = "STATIC"
    
    def set_track_defaults(self, tr : dict):
        """ 
        Sets defaults for params that are not estimated in main_track_processor()
        """
        if tr is None:
            return
        
        tr.setdefault('bbox', None)
        tr.setdefault('meas_x_map', None); tr.setdefault('meas_y_map', None); tr.setdefault('meas_z_map', None)
        tr.setdefault('kal_x_map', None); tr.setdefault('kal_y_map', None); tr.setdefault('kal_z_map', None)
        tr.setdefault('Pxx_map', None); tr.setdefault('Pxy_map', None); tr.setdefault('Pxz_map', None)
        tr.setdefault('Pyx_map', None); tr.setdefault('Pyy_map', None); tr.setdefault('Pyz_map', None)
        tr.setdefault('Pzx_map', None); tr.setdefault('Pzy_map', None); tr.setdefault('Pzz_map', None)


    def main_track_processor(self, meas_xyz: List[Tuple[float, float, float]]):
        """
        One frame of measurements: [(x,y,z)].
        Returns: list of dicts ==> Each Track{track_id, confirmed, misses,
                                              meas_x, meas_y, meas_z,
                                              kal_x,kal_y,kal_z, kal_vx, kal_vy,kal_vz,
                                              state, class_name, Pxx...Pzz}.
        """
        tids = list(self.tracks.keys())

        # Predict all track priors
        priors: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        for tid in tids:
            priors[tid] = self.tracks[tid].predict_prior()

        # Pack measurements as 1-D arrays
        Z = [np.array([mx, my, mz], dtype=float) for (mx, my, mz) in meas_xyz]

        # Build cost matrix with Mahalanobis gating (3D)
        cost_mat = None
        if tids and Z:
            cost_mat = np.full((len(tids), len(Z)), 1e9, dtype=float)
            for i, tid in enumerate(tids):
                tr = self.tracks[tid]
                x_prior, P_prior = priors[tid]
                for j, z in enumerate(Z):
                    d2 = mahalanobis_d2(z, x_prior, P_prior, tr.kf.H, tr.kf.R)
                    if d2 <= self.gate_d2:
                        cost_mat[i, j] = math.sqrt(d2)  # cost

        # Solve global assignment
        assigned_rows, assigned_cols = set(), set()
        pairs: List[Tuple[int, int]] = []
        if cost_mat is not None:
            pairs = self._solve_global_assignment(cost_mat)
            pairs = [(ri, cj) for (ri, cj) in pairs if cost_mat[ri, cj] < 1e9]

        # Update matched tracks
        for (ri, cj) in pairs:
            tid = tids[ri]
            tr = self.tracks[tid]
            x_prior, P_prior = priors[tid]
            z = Z[cj]
            # Correction update based on recent measurement of that track
            tr.apply_update(z, x_prior, P_prior)
            tr.hits += 1
            tr.misses = 0
            if not tr.confirmed and tr.hits >= self.confirm_hits:
                tr.confirmed = True
            assigned_rows.add(ri)
            assigned_cols.add(cj)

        # Birth tracks from unassigned measurements
        for j, z in enumerate(Z):
            if j in assigned_cols:
                continue
            kf = create_kalman_filter_3d(self.dt, meas_std=self.meas_std, accel_var=self.accel_var)
            # Initialize at measurement with zero velocity
            kf.x = np.array([z[0], z[1], z[2], 0.0, 0.0, 0.0], dtype=float)
            tid = self.next_track_id
            self.next_track_id += 1
            tr = Track3D(track_id=tid, kf=kf, hits=1, misses=0,
                         confirmed=(self.confirm_hits == 1),
                         pos_history=deque(maxlen=self.history_len))
            tr.last_meas_xyz = z.copy()
            self.tracks[tid] = tr

        # Age & delete unassigned tracks (keep prediction)
        for i, tid in enumerate(tids):
            if i in assigned_rows:
                continue
            tr = self.tracks.get(tid)
            if tr is None:
                continue
            x_prior, P_prior = priors[tid]
            tr.kf.x = x_prior
            tr.kf.P = P_prior
            tr.misses += 1
            tr.last_meas_xyz = None
            if tr.misses > self.max_misses:
                del self.tracks[tid]

        # Snapshot of the estimated track data in car_frame
        tracks_per_frame = []
        for tid, tr in sorted(self.tracks.items()):

            # Filtered state vector in car_frame
            x_car, y_car, z_car = tr.position_car
            vx_car, vy_car, vz_car = tr.velocity_car

            # Measured position used for this track in car_frame
            if tr.last_meas_xyz is not None:
                raw_x_car, raw_y_car, raw_z_car = map(float, tr.last_meas_xyz)
            else:
                raw_x_car = raw_y_car = raw_z_car = None
            
            # Position covariance block in car_frame
            P_pos_car = tr.kf.P[:3, :3].copy()
            # Velocity covariance block in car_frame
            P_vel_car = tr.kf.P[3:6, 3:6].copy()

            tracks_per_frame.append(dict(track_id=tid,
                                         confirmed=tr.confirmed,
                                         misses=tr.misses,
                                         # Raw position measurement in car_frame
                                         meas_x_car=raw_x_car, meas_y_car=raw_y_car, meas_z_car=raw_z_car,
                                         # Filtered pose in car_frame(Kalman)
                                         kal_x_car=x_car, kal_y_car=y_car, kal_z_car=z_car, kal_vx_car=vx_car, kal_vy_car=vy_car, kal_vz_car=vz_car,
                                         # Estimated State
                                         state=tr.state,
                                         # Track Classification
                                         class_name = tr.classification,
                                         # Position covariance in car_frame
                                         Pxx_car=float(P_pos_car[0,0]), Pxy_car=float(P_pos_car[0,1]), Pxz_car=float(P_pos_car[0,2]),
                                         Pyx_car=float(P_pos_car[1,0]), Pyy_car=float(P_pos_car[1,1]), Pyz_car=float(P_pos_car[1,2]),
                                         Pzx_car=float(P_pos_car[2,0]), Pzy_car=float(P_pos_car[2,1]), Pzz_car=float(P_pos_car[2,2]),
                                         # Velocity covariance in car_frame
                                         Vxx_car=float(P_vel_car[0,0]), Vxy_car=float(P_vel_car[0,1]), Vxz_car=float(P_vel_car[0,2]),
                                         Vyx_car=float(P_vel_car[1,0]), Vyy_car=float(P_vel_car[1,1]), Vyz_car=float(P_vel_car[1,2]),
                                         Vzx_car=float(P_vel_car[2,0]), Vzy_car=float(P_vel_car[2,1]), Vzz_car=float(P_vel_car[2,2]),
                                        ))
        return tracks_per_frame
    
    
    def _make_F(self, dt: float) -> np.ndarray:
        F = np.eye(6, dtype=float)
        F[0, 3] = dt
        F[1, 4] = dt
        F[2, 5] = dt
        return F

    def update_dt(self, dt: float):
        """
        Update dt and refresh F, Q for every active track
        """
        if dt <= 0:
            return
        self.dt = float(dt)
        for tr in self.tracks.values():
            tr.kf.F = self._make_F(self.dt)
            tr.kf.Q = _build_process_noise_3d(self.dt, accel_var=self.accel_var)

    def _solve_global_assignment(self, C: np.ndarray) -> List[Tuple[int, int]]:
        rows, cols = linear_sum_assignment(C)
        return list(zip(rows, cols))
    
############################## Noise & model builders ##############################

def _build_process_noise_3d(dt: float, accel_var: float) -> np.ndarray:
    """
    Continuous white-noise acceleration (CV) process noise for state:
        [x, y, z, vx, vy, vz]
    """
    dt2 = math.pow(dt,2)
    dt3 = math.pow(dt,3)
    dt4 = math.pow(dt,4)

    q11 = (dt4 / 4.0) * accel_var
    q13 = (dt3 / 2.0) * accel_var
    q33 = (dt2)       * accel_var

    Q = np.zeros((6, 6), dtype=float)
    # x axis (x, vx)
    Q[0, 0] = q11
    Q[0, 3] = q13
    Q[3, 0] = q13
    Q[3, 3] = q33
    
    # y axis (y, vy)
    Q[1, 1] = q11
    Q[1, 4] = q13
    Q[4, 1] = q13
    Q[4, 4] = q33
    
    # z axis (z, vz)
    Q[2, 2] = q11
    Q[2, 5] = q13
    Q[5, 2] = q13
    Q[5, 5] = q33

    return Q

def create_kalman_filter_3d(dt: float, meas_std: float = 0.03, accel_var: float = 0.3) -> KalmanFilter:
    """
    3D constant-velocity KF:
        state x = [x, y, z, vx, vy, vz]
        measurement z = [x, y, z]
    """
    kf = KalmanFilter(dim_x=6, dim_z=3)

    # State transition (CV in 3D)
    F = np.eye(6, dtype=float)
    F[0, 3] = dt  # x += vx*dt
    F[1, 4] = dt  # y += vy*dt
    F[2, 5] = dt  # z += vz*dt
    kf.F = F

    # Measurement model
    H = np.zeros((3, 6), dtype=float)
    H[0, 0] = 1.0  # position_x
    H[1, 1] = 1.0  # position_y
    H[2, 2] = 1.0  # position_z
    kf.H = H

    # Measurement covariance
    kf.R = np.diag([meas_std**2, meas_std**2, meas_std**2]).astype(float)

    # Process noise (CV3D)
    kf.Q = _build_process_noise_3d(dt, accel_var)

    # Initial Posterior State Covariance
    kf.P = np.diag([
        0.05**2, 0.05**2, 0.05**2,   # around 5 cm position std
        0.5**2,  0.5**2,  0.5**2     # around 0.5 m/s velocity std
    ]).astype(float)
    return kf


def mahalanobis_d2(z: np.ndarray, x_prior: np.ndarray, P_prior: np.ndarray,
                   H: np.ndarray, R: np.ndarray) -> float:
    """
    Computes Normalized Innovation Square Distance
    """
    # Innovation of Covariance
    S = H @ P_prior @ H.T + R
    y = z - (H @ x_prior)
    try:
        invS = np.linalg.inv(S)
    except np.linalg.LinAlgError:
        return 1e12
    return float(y @ invS @ y)

