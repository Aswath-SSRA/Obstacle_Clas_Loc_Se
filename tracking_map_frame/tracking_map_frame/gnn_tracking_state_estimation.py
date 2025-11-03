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

############################## TUNABLE GNN / GATING PARAMETERS ##############################

# Chi-square threshold for 3D (df=3) at 99% => ~11.345
GATE_D2_CHI2_3D_99 = 11.345

# Track logic defaults
MAX_MISSES     = 2          # delete after > 2 consecutive track misses
CONFIRM_HITS   = 2          # initial tent => confirmed at the 2nd hits

# Motion state tuning
DYN_SPEED_THRESH  = 0.02    # m/s
DYN_CONF_RATIO    = 1.5     # speed must be > 1.5× vel_std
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
    classification: str = "UNKNOWN" # default class name until classification process in main.py
    # Motion state helpers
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

    def push_history(self):
        self.pos_history.append((float(self.kf.x[0]),
                                 float(self.kf.x[1]),
                                 float(self.kf.x[2])))

    def classify_motion(self,
                        dyn_speed_thresh: float = DYN_SPEED_THRESH,
                        dyn_conf_ratio: float = DYN_CONF_RATIO,
                        pos_jitter_thresh: float = POS_JITTER_THRESH,
                        min_history: int = 3,
                        disp_thresh: float = DISP_THRESH):
        """
        STATIC/DYNAMIC decision based on:
          => speed magnitude vs threshold
          => confidence ratio: speed / sqrt(P_vx + P_vy + P_vz)
          => recent 3D position jitter as stabilizer
        """
        vx, vy, vz = float(self.kf.x[3]), float(self.kf.x[4]), float(self.kf.x[5])
        # Compute the Magnitude of the velocity vector using the 3D Pythagorean theorem
        speed = math.sqrt(vx*vx + vy*vy + vz*vz)

        # Total Velocity Uncertainty
        Pv = float(self.kf.P[3, 3] + self.kf.P[4, 4] + self.kf.P[5, 5])
        # Compute the Velocity Standard Deviation
        vel_std = math.sqrt(max(Pv, 1e-12))
        conf_ratio = speed / max(vel_std, 1e-9)

        jitter = disp = 0.0
        if len(self.pos_history) >= min_history:
            arr = np.array(self.pos_history, dtype=float)  # (N,3)
            center = np.mean(arr, axis=0)
            dists = np.linalg.norm(arr - center, axis=1)    # Euclidean jitter
            jitter = float(np.std(dists))
            disp = float(np.linalg.norm(arr[-1] - arr[0]))

        # Strong evidence: velocity is significant vs. its uncertainty
        if (speed > dyn_speed_thresh) and (conf_ratio > dyn_conf_ratio):
            self.state = "DYNAMIC"
            return

        # Fallback: it physically moved enough across the window
        if disp > disp_thresh:
            self.state = "DYNAMIC"
            return

        # Otherwise, stabilize to STATIC if recent scatter is small
        if jitter <= pos_jitter_thresh:
            self.state = "STATIC"
        # else keep previous to avoid flip-flops

    @property
    def position(self) -> Tuple[float, float, float]:
        return float(self.kf.x[0]), float(self.kf.x[1]), float(self.kf.x[2])

    @property
    def velocity(self) -> Tuple[float, float, float]:
        return float(self.kf.x[3]), float(self.kf.x[4]), float(self.kf.x[5])


############################## TRACKER MANAGER (3D) ##############################

class GNNMultiTracker3DinMapFrame:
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
                 accel_var: float = 0.3,
                 meas_std: float = 0.03):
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

        # Motion classification and snapshot
        tracks_per_frame = []
        for tid, tr in sorted(self.tracks.items()):
            tr.push_history()
            tr.classify_motion(dyn_speed_thresh=self.dyn_speed_thresh,
                               dyn_conf_ratio=self.dyn_conf_ratio,
                               pos_jitter_thresh=self.pos_jitter_thresh,
                               min_history=3)

            # Filtered state vector (Kalman)
            x, y, z = tr.position
            vx, vy, vz = tr.velocity

            # Measured position used for this track in this frame
            if tr.last_meas_xyz is not None:
                meas_x, meas_y, meas_z = map(float, tr.last_meas_xyz)
            else:
                meas_x = meas_y = meas_z = None
            
            # Position covariance block P_pos (3x3)
            P_pos = tr.kf.P[:3, :3].copy()
            # Velocity covariance block P_pos (3x3)
            P_vel = tr.kf.P[3:6, 3:6].copy()

            tracks_per_frame.append(dict(track_id=tid,
                                         confirmed=tr.confirmed,
                                         misses=tr.misses,
                                         # Raw position measurement
                                         meas_x=meas_x, meas_y=meas_y, meas_z=meas_z,
                                         # Filtered pose (Kalman)
                                         kal_x=x, kal_y=y, kal_z=z, kal_vx=vx, kal_vy=vy, kal_vz=vz,
                                         # Estimated State
                                         state=tr.state,
                                         # Track Classification
                                         class_name = tr.classification,
                                         # Position covariance
                                         Pxx=float(P_pos[0,0]), Pxy=float(P_pos[0,1]), Pxz=float(P_pos[0,2]),
                                         Pyx=float(P_pos[1,0]), Pyy=float(P_pos[1,1]), Pyz=float(P_pos[1,2]),
                                         Pzx=float(P_pos[2,0]), Pzy=float(P_pos[2,1]), Pzz=float(P_pos[2,2]),
                                         # Velocity covariance
                                         Vxx=float(P_vel[0,0]), Vxy=float(P_vel[0,1]), Vxz=float(P_vel[0,2]),
                                         Vyx=float(P_vel[1,0]), Vyy=float(P_vel[1,1]), Vyz=float(P_vel[1,2]),
                                         Vzx=float(P_vel[2,0]), Vzy=float(P_vel[2,1]), Vzz=float(P_vel[2,2]),
                                        ))
        return tracks_per_frame
    
    def set_track_classification(self, track_id: int, class_name: str) -> None:
        """
        CLassification of the track based on Detectnet information in main.py
        """
        tr = self.tracks.get(track_id)
        if tr is not None:
            tr.classification = class_name
    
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

    # Initial Posterior State Covariance: assumed pos ~ 0.1m, vel ~ 1 m/s
    kf.P = np.diag([0.10**2, 0.10**2, 0.10**2, 1.0**2, 1.0**2, 1.0**2]).astype(float)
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


############################## Demo with your frames (3D) ##############################

if __name__ == "__main__":
    frames = [
        [(3.0030, 4.7751, 0.1730)],
        [(3.0035, 4.7755, 0.1735)],
        [(3.0032, 4.7753, 0.1732)],
        [(3.0035, 4.7752, 0.1728), (2.9865, 4.2933, 0.1781)],
        [(2.9860, 4.2935, 0.1778), (3.0040, 4.7749, 0.1734)],
        [(3.0039, 4.7748, 0.1731), (2.9863, 4.2932, 0.1779)],
        [(2.9862, 4.2934, 0.1783), (3.0042, 4.7750, 0.1729)],
        [(2.9865, 4.2933, 0.1785)],
        [(2.9860, 4.2935, 0.1782)],
        [(2.9863, 4.2932, 0.1777)],
        [(2.9862, 4.2934, 0.1779)],
        [(3.0035, 4.7752, 0.1727), (2.9865, 4.2933, 0.1782)],
        [(2.7005, 4.2935, 0.1785), (3.0040, 4.7749, 0.1730)],
        [(3.0039, 4.7748, 0.1732), (2.5020, 4.2932, 0.1782)],
        [(2.3067, 4.2934, 0.1779), (3.0042, 4.7750, 0.1735)],
    ]

    tracker = GNNMultiTracker3DinMapFrame(dt=1.0)

    for t, meas in enumerate(frames, start=1):
        tracks = tracker.main_track_processor(meas)
        print(f"\nFrame {t} | measurements={[(round(x,4), round(y,4), round(z,4)) for (x,y,z) in meas]}")
        for tr in tracks:
            def fmt(v):
                return f"{v:.4f}" if isinstance(v, (float, int)) else None
            print(f"  track_id={tr['track_id']:2d} "
                  f"CLASS = {tr['class_name']} "
                  f"state={tr['state']:<7}  "
                  f"meas=({fmt(tr['meas_x'])}, {fmt(tr['meas_y'])}, {fmt(tr['meas_z'])})  "
                  f"kal=({tr['kal_x']:.4f}, {tr['kal_y']:.4f}, {tr['kal_z']:.4f})  "
                  f"vel=({tr['kal_vx']:.4f}, {tr['kal_vy']:.4f}, {tr['kal_vz']:.4f})  "
                  f"({'CONF' if tr['confirmed'] else 'TENT'}) "
                  f"misses={tr['misses']}"
                  )
            
            # # Visualize the posterior state covariance P (6x6)
            # P = tracker.tracks[tr['track_id']].kf.P
            # print("    P (state covariance 6x6):\n", P)

            # # Sub-blocks
            # P_pos   = P[:3, :3]      # position covariance
            # P_cross = P[:3, 3:6]     # position-velocity cross covariance
            # P_vel   = P[3:6, 3:6]    # velocity covariance
            # print("    P_pos (3x3):\n", P_pos)
            # print("    P_cross (3x3):\n", P_cross)
            # print("    P_vel (3x3):\n", P_vel)

            # # Exact 3x3 chunks for ROS covariances:
            # pose_cov_block  = [P[0,0], P[0,1], P[0,2], P[1,0], P[1,1], P[1,2], P[2,0], P[2,1], P[2,2]]
            # twist_cov_block = [P[3,3], P[3,4], P[3,5], P[4,3], P[4,4], P[4,5], P[5,3], P[5,4], P[5,5]]
            # print("    pose 3x3 block (row-major):", pose_cov_block)
            # print("    twist 3x3 block (row-major):", twist_cov_block)

            # P = tracker.tracks[tr['track_id']].kf.P
            # P_pos = P[:3,:3]; P_vel = P[3:,3:]

            # # Position Standard Deviation
            # sig_pos = tuple(math.sqrt(P_pos[i,i]) for i in range(3))
            # # Velocity Standard Deviation
            # sig_vel = tuple(math.sqrt(P_vel[i,i]) for i in range(3))
            # # Total Position Uncertainty
            # tr_pos = float(P_pos.trace())
            # # Total Velocity Uncertainty
            # tr_vel = float(P_vel.trace())

            # print(f"sig_pos (m)={sig_pos}, sig_vel (m/s)={sig_vel}, trace(P_pos)={tr_pos:.4g}, trace(P_vel)={tr_vel:.4g}\n")