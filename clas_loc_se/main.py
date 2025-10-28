"""
Main Class for Obstacle Classification, Localization and State Estimation
"""
import os
import math
import rclpy
import yaml
import numpy as np
from rclpy.node import Node
from rclpy.duration import Duration
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan , CameraInfo
from vision_msgs.msg import Detection2DArray
from sklearn.cluster import DBSCAN
from tf2_ros import Buffer, TransformListener
from ament_index_python.packages import get_package_share_directory
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PointStamped, PoseWithCovarianceStamped, TwistWithCovarianceStamped, Vector3Stamped
from tf2_geometry_msgs.tf2_geometry_msgs import do_transform_point, do_transform_pose_with_covariance_stamped, do_transform_vector3, transform_covariance
from clas_loc_se.gnn_tracking_state_estimation import GNNMultiTracker3D
from obst_clas_loc_se_msgs.msg import TrackArray, Track

class Obst_Class_Loc_Se(Node):
    def __init__(self):
        super().__init__("obst_class_loc_se")
        self.get_logger().info("Obstacle Classification, Localization and State Estimation node Started")
        pkg_share = get_package_share_directory('clas_loc_se')

        # Subcriptions
        self.sub_scan = self.create_subscription(
            LaserScan,
            '/scan',
            self.lidar_callback,
            qos_profile_sensor_data
        )
        self.sub_detections = self.create_subscription(
                                Detection2DArray, "/detectnet/detections",
                                self.detection_callback, 10)
        self.sub_camera_info = self.create_subscription(
                                CameraInfo, "/camera/camera/color/camera_info",
                                self.camera_info_callback, 10)
        self.sub_ego_odom = self.create_subscription(
                                Odometry, "/ego_odom",
                                self.ego_odom_callback, 10)
        
        # Publishers
        self.pub_roi_scan = self.create_publisher(
            LaserScan, "/roi_cam_scan", 10)
        self.pub_tracks = self.create_publisher(
            TrackArray, "/tracks", 10)
        
        #### TF LISTENER  PARAMETERS ####
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.car_lidar_frame = '7/laser_frame'
        self.car_frame = '7/base_link'
        self.global_frame = 'map'
        self.camera_frame = 'camera_color_optical_frame'

        #### LIDAR PROCESSING PARAMETERS ####
        # ROI and range filtering
        self.roi_range_min = 0.3
        self.roi_range_max = 3.0
        """Based on Extrinsic Calibration of yaw offset(in degs) of -60 in
        car_description -> publish_model.launch.py file for CAR ID = 7"""
        self.roi_angle_min = math.radians(40)
        self.roi_angle_max = math.radians(80)

        # DBSCAN clustering parameters
        self.dbscan_eps = 0.15  # epsilon radius in meters
        self.dbscan_min_samples = 3

        # timing parameter
        self.last_time = 0.0
        self.lidar_stamp = 0.0

        #### CLUSTER CLASSIFICATION PARAMETERS ####
        self.current_detections = None
        label_file_path = os.path.join(pkg_share, 'labels.txt')
        with open(label_file_path, 'r') as f:
            self.labels = [line.strip() for line in f.readlines()]

        remap_yaml_path = os.path.join(pkg_share, 'class_remapping.yaml')
        with open(remap_yaml_path, 'r') as f:
            remap_data = yaml.safe_load(f)
            self.remap = remap_data['remap']
            self.custom_classes = remap_data['custom_classes']

        #### GNN TRACKING and STATE ESTIMATION PARAMETERS ####
        self.tracker = GNNMultiTracker3D()
        
        # Camera intrinsic parameters
        self.fx = self.fy = self.cx = self.cy = None

        # Ego Vehicle Paratmeters
        self.ego_twist_glb = None
        self.ego_stamp = None

    def lidar_callback(self, msg:LaserScan):

        # Computing the time difference(dt) using the header stamp
        self.lidar_stamp = msg.header.stamp
        current_time = self.lidar_stamp.sec + self.lidar_stamp.nanosec * 1e-9
        if self.last_time <= 0.0:
            self.last_time = current_time
            return
        dt = current_time - self.last_time
        self.last_time = current_time

        # Extract ROI points with time
        points, roi_ranges, roi_intensities = self.extract_roi_points(msg)
        # Publish lidar points in ROI
        self._publish_roi(msg, roi_ranges, roi_intensities)

        # If no valid Cartesian points, skip clustering
        if points is None or len(points) == 0:
            self.get_logger().info("No valid points in ROI; skipping clustering.")
            return

        labels, n_clusters = self.perform_clustering(points)
        if labels is None:
            self.get_logger().info("No labels in ROI")
            return
        self.get_logger().info(f"No. of clusters formed:{n_clusters}")
        
        # Localize cluster centroids in global frame
        centroids_in_car_frame = self.loc_cluster_centroids(points, labels)

        if centroids_in_car_frame is None:
            self.get_logger().info("No centroids found in car frame")
            return
        
        # Combine all current measurement data of the current frame
        current_meas = [] # measurements in car_frame
        for cent_car in centroids_in_car_frame:
            current_meas.append(cent_car['pt'])

        # Tracking, State Estimation and Classification
        self.tracker.update_dt(dt)
        tracks_car = self.tracker.main_track_processor(current_meas)
        for tr in tracks_car:
            # Performs obstacle classification of the track
            track_class_name = self.clas_tracks(tr)
            self.tracker.set_track_classification(tr['track_id'], track_class_name)

            # Store the raw measurement in global frame
            if(tr['meas_x_car'] is not None) and (tr['meas_y_car'] is not None) and (tr['meas_z_car'] is not None):
                raw_meas_glb = self.transform_point_sr_tr_frame(tr['meas_x_car'], tr['meas_y_car'], tr['meas_z_car'],
                                                                self.lidar_stamp,
                                                                self.car_frame, self.global_frame)
                if raw_meas_glb is not None:
                    self.tracker.set_track_last_meas_xyz_glb(track_id=tr['track_id'], meas_xyz= (raw_meas_glb.point.x,
                                                                                                raw_meas_glb.point.y,
                                                                                                raw_meas_glb.point.z))
            
            # Transform from car_frame to global_frame for state estimation
            tr_glb_transform = self.transform_pose_twist_cov_sr_tr_frame(x = tr['kal_x_car'], y = tr['kal_y_car'] , z = tr['kal_z_car'],
                                                                  p_xx = tr['Pxx_car'], p_xy = tr['Pxy_car'], p_xz = tr['Pxz_car'],
                                                                  p_yx = tr['Pyx_car'], p_yy = tr['Pyy_car'], p_yz = tr['Pyz_car'],
                                                                  p_zx = tr['Pzx_car'], p_zy = tr['Pzy_car'], p_zz = tr['Pzz_car'],
                                                                  vx = tr['kal_vx_car'], vy = tr['kal_vy_car'] , vz = tr['kal_vz_car'],
                                                                  v_xx = tr['Vxx_car'], v_xy = tr['Vxy_car'], v_xz = tr['Vxz_car'],
                                                                  v_yx = tr['Vyx_car'], v_yy = tr['Vyy_car'], v_yz = tr['Vyz_car'],
                                                                  v_zx = tr['Vzx_car'], v_zy = tr['Vzy_car'], v_zz = tr['Vzz_car'],
                                                                  stamp = self.lidar_stamp, source_frame = self.car_frame,
                                                                  target_frame = self.global_frame)
            if not tr_glb_transform:
                continue

            tr_pose_cov_glb, tr_twist_cov_glb = tr_glb_transform
            if tr_pose_cov_glb is not None and tr_twist_cov_glb is not None:
                self.tracker.set_track_pose_cov_in_glb(track_id=tr['track_id'], pose_cov = tr_pose_cov_glb.pose)
                self.tracker.set_track_twist_cov_in_glb(track_id=tr['track_id'], twist_cov = tr_twist_cov_glb.twist)
                self.tracker.set_track_state_estimation(track_id=tr['track_id'])


            def fmt(val):
                return f"{val:.4f}" if isinstance(val, (float, int)) else None
            
            self.get_logger().info(
                f"\ntrack_id={tr['track_id']:2d} "
                f"CLASS = {tr['class_name']}  "
                f"state={tr['state']:<7} "
                f"({'CONF' if tr['confirmed'] else 'TENT'}) "
                f"misses={tr['misses']} \n"
                f"   meas_car=({fmt(tr['meas_x_car'])}, {fmt(tr['meas_y_car'])}, {fmt(tr['meas_z_car'])}) "
                f"meas_glb=({fmt(tr['meas_x_glb'])}, {fmt(tr['meas_y_glb'])}, {fmt(tr['meas_z_glb'])}) "
                f"vel_car=({fmt(tr['kal_vx_car'])}, {fmt(tr['kal_vy_car'])}, {fmt(tr['kal_vz_car'])})\n"
                f"   kal_car=({fmt(tr['kal_x_car'])}, {fmt(tr['kal_y_car'])}, {fmt(tr['kal_z_car'])}) "
                f"kal_glb=({fmt(tr['kal_x_glb'])}, {fmt(tr['kal_y_glb'])}, {fmt(tr['kal_z_glb'])}) "
                f"vel_glb=({fmt(tr['kal_vx_glb'])}, {fmt(tr['kal_vy_glb'])}, {fmt(tr['kal_vz_glb'])})\n"
            )
      
        # # Publish tracks in the current frame
        # self._publish_tracks(tracks)
        

    def detection_callback(self, msg):
        """
        Callback to receive the latest Detectnet information
        """
        self.current_detections = msg.detections
    
    def camera_info_callback(self, msg):
        """
        Callback to extract camera intrinsic parameters
        """
        self.fx = msg.k[0]
        self.fy = msg.k[4]
        self.cx = msg.k[2]
        self.cy = msg.k[5]
    
    def ego_odom_callback(self, msg: Odometry):
        """
        Callback to extract ego_vehicle twist information
        """
        self.ego_twist_glb = (float(msg.twist.twist.linear.x),
                              float(msg.twist.twist.linear.y),
                              float(msg.twist.twist.linear.z))
        self.ego_stamp = msg.header.stamp
    
    ############################## Helper Functions for Lidar Callback ##############################
    
    def extract_roi_points(self, msg):
        """
        Extract and filter points within ROI
        """
        angle_min = msg.angle_min
        angle_increment = msg.angle_increment
        total_angles = len(msg.ranges)

        # Calculate ROI indexes
        idx_min = max(
            0, int(
                (self.roi_angle_min - angle_min) / angle_increment))
        idx_max = min(
            total_angles - 1, int((self.roi_angle_max -
                                  angle_min) / angle_increment)
        )

        if idx_max <= idx_min:
            # Degenerate ROI, nothing to do
            return None, [], []
        
        roi_ranges = np.array(msg.ranges[idx_min: idx_max + 1])
        roi_intensities = (
            msg.intensities[idx_min: idx_max + 1] if msg.intensities else []
        )

        # Filter valid points
        finite_mask = np.isfinite(roi_ranges)
        range_mask = (roi_ranges > self.roi_range_min) & (roi_ranges < self.roi_range_max)
        valid_indexes = np.where(finite_mask & range_mask)[0]

        if len(valid_indexes) == 0:
            return None, [], []

        # Convert to Cartesian coordinates using valid indexes
        abs_idx = idx_min + valid_indexes
        angles  = angle_min + abs_idx * angle_increment
        x_val = roi_ranges[valid_indexes] * np.cos(angles)
        y_val = roi_ranges[valid_indexes] * np.sin(angles)
        points = np.vstack((x_val, y_val)).T

        return points, roi_ranges, roi_intensities
    
    def perform_clustering(self, points):
        """
        Perform DBSCAN clustering on points
        """
        dbscan = DBSCAN(
            eps=self.dbscan_eps,
            min_samples=self.dbscan_min_samples)
        labels = dbscan.fit_predict(points) # Each point gets a cluster label

        n_clusters = len(set(labels)) - (1 if -1 in labels else 0) # counts unique clusters, excluding noise (-1)
        if n_clusters == 0:
            return None, 0

        return labels, n_clusters
    
    def _publish_roi(self, msg, roi_ranges, roi_intensities):
        """
        Publish the lidar points present in ROI
        """
        roi_scan = LaserScan()
        roi_scan.header = msg.header
        roi_scan.angle_min = self.roi_angle_min
        roi_scan.angle_max = self.roi_angle_max
        roi_scan.angle_increment = msg.angle_increment
        roi_scan.range_min = self.roi_range_min
        roi_scan.range_max = self.roi_range_max
        roi_scan.ranges = list(map(float, roi_ranges)) if len(roi_ranges) else []
        roi_scan.intensities = roi_intensities if len(roi_intensities) else []
        self.pub_roi_scan.publish(roi_scan)
    
    def _publish_tracks(self, tracks):
        """
        Publish the tracks in the current frame
        """
        tr_array = TrackArray()
        tr_array.header.stamp = self.lidar_stamp
        tr_array.header.frame_id = self.global_frame
        tr_array.no_of_tracks = len(tracks)
        for track in sorted(tracks.items()):
            tr = Track()
            tr.track_id = track['track_id']
            tr.obs_classification = str(track['class_name'])
            tr.obs_state = str(track['state'])

            tr.raw_meas.x = float(track['meas_x']) if track['meas_x'] is not None else float('nan')
            tr.raw_meas.y = float(track['meas_y']) if track['meas_y'] is not None else float('nan')
            tr.raw_meas.z = float(track['meas_z']) if track['meas_z'] is not None else float('nan')

            tr.kalman_odom.header.stamp = self.lidar_stamp
            tr.kalman_odom.header.frame_id = self.global_frame
            tr.kalman_odom.child_frame_id = f"Track_{track['track_id']}"

            kal_position = tr.kalman_odom.pose.pose.position
            kal_position.x = track['kal_x']
            kal_position.y = track['kal_y']
            kal_position.z = track['kal_z']

            kal_orient = tr.kalman_odom.pose.pose.orientation
            kal_orient.x = kal_orient.y = kal_orient.z = 0.0
            kal_orient.w = 1.0

            kal_tw_linear = tr.kalman_odom.twist.twist.linear
            kal_tw_linear.x = track['kal_vx']
            kal_tw_linear.y = track['kal_vy']
            kal_tw_linear.z = track['kal_vz']

            pose_cov = tr.kalman_odom.pose.covariance
            pose_cov[:] = [0.0]*36
            pose_cov[0] = track['Pxx']; pose_cov[1] = track['Pxy']; pose_cov[2] = track['Pxz']
            pose_cov[6] = track['Pyx']; pose_cov[7] = track['Pyy']; pose_cov[8] = track['Pyz']
            pose_cov[12] = track['Pzx']; pose_cov[13] = track['Pzy']; pose_cov[14] = track['Pzz']

            twist_cov = tr.kalman_odom.twist.covariance
            twist_cov[:] = [0.0]*36
            twist_cov[0] = track['Vxx']; twist_cov[1] = track['Vxy']; twist_cov[2] = track['Vxz']
            twist_cov[6] = track['Vyx']; twist_cov[7] = track['Vyy']; twist_cov[8] = track['Vyz']
            twist_cov[12] = track['Vzx']; twist_cov[13] = track['Vzy']; twist_cov[14] = track['Vzz']

            tr_array.tracks.append(tr)
        
        self.pub_tracks.publish(tr_array)

    ############################## Transformation from Source to Target Frame using tf2_ros Listener ##############################

    def transform_point_sr_tr_frame(self, x, y, z, stamp, source_frame, target_frame):
        """
        Performs Coordinate Transformation from source_frame to target_frame.
        Returns a PointStamped in the target frame.
        """

        # Create PointStamped in source frame
        point_stamped = PointStamped()
        point_stamped.header.stamp = stamp
        point_stamped.header.frame_id = source_frame
        point_stamped.point.x = float(x)
        point_stamped.point.y = float(y)
        point_stamped.point.z = float(z) if z is not None else 0.0  # Default to 0 if z is None

        msg_t = rclpy.time.Time.from_msg(stamp)

        # Prefer stamped transform and fall back to latest if not available yet
        try:
            if hasattr(self.tf_buffer, "can_transform") and not self.tf_buffer.can_transform(
                target_frame, source_frame, msg_t, timeout=Duration(seconds = 0.3)
            ):
                transform = self.tf_buffer.lookup_transform(
                    target_frame, source_frame, rclpy.time.Time()
                )
                # self.get_logger().warning(
                #         'Transformed with rclpy.time')
            else:
                transform = self.tf_buffer.lookup_transform(
                    target_frame, source_frame, msg_t
                )
                # self.get_logger().warning(
                #         'Transformed with stamp')
        except Exception as e:
            self.get_logger().warning(
                        f'Could not transform from {source_frame} to {target_frame}: {e}')
            return None
        
        try:
            # Transform the point to the target frame
            transformed_point = do_transform_point(point_stamped, transform)
            return transformed_point
        except Exception as e:
            self.get_logger().warning(
                f'Error transforming point from {source_frame} to {target_frame}: {e}')
            return None

    def transform_pose_twist_cov_sr_tr_frame(self, x, y, z,
                                             p_xx, p_xy, p_xz,
                                             p_yx, p_yy, p_yz,
                                             p_zx, p_zy, p_zz,
                                             vx, vy, vz,
                                             v_xx, v_xy, v_xz,
                                             v_yx, v_yy, v_yz,
                                             v_zx, v_zy, v_zz,
                                             stamp, source_frame, target_frame):
        """
        Performs Coordinate Transformation from source_frame to target_frame.
        Returns a PoseWithCovarianceStamped and TwistWithCovarianceStamped in the target frame.
        """

        # Create PoseWithCovarianceStamped in source frame
        pose_cov_stamped = PoseWithCovarianceStamped()
        pose_cov_stamped.header.stamp = stamp
        pose_cov_stamped.header.frame_id = source_frame
        pose_cov_stamped.pose.pose.position.x = float(x)
        pose_cov_stamped.pose.pose.position.y = float(y)
        pose_cov_stamped.pose.pose.position.z = float(z) if z is not None else 0.0  # Default to 0 if z is None
        pose_cov = pose_cov_stamped.pose.covariance
        pose_cov[:] = [0.0]*36
        pose_cov[0] = p_xx; pose_cov[1] = p_xy; pose_cov[2] = p_xz
        pose_cov[6] = p_yx; pose_cov[7] = p_yy; pose_cov[8] = p_yz
        pose_cov[12] = p_zx; pose_cov[13] = p_zy; pose_cov[14] = p_zz

        # Create TwistWithCovarianceStamped in source frame
        tw_cov_stamped = TwistWithCovarianceStamped()
        tw_cov_stamped.header.stamp = stamp
        tw_cov_stamped.header.frame_id = source_frame
        tw_cov_stamped.twist.twist.linear.x = float(vx)
        tw_cov_stamped.twist.twist.linear.y = float(vy)
        tw_cov_stamped.twist.twist.linear.z = float(vz)
        tw_cov = tw_cov_stamped.twist.covariance
        tw_cov[:] = [0.0]*36
        tw_cov[0]  = v_xx; tw_cov[1]  = v_xy; tw_cov[2]  = v_xz
        tw_cov[6]  = v_yx; tw_cov[7]  = v_yy; tw_cov[8]  = v_yz
        tw_cov[12] = v_zx; tw_cov[13] = v_zy; tw_cov[14] = v_zz

        msg_t = rclpy.time.Time.from_msg(stamp)

        # Prefer stamped transform and fall back to latest if not available yet
        try:
            if hasattr(self.tf_buffer, "can_transform") and not self.tf_buffer.can_transform(
                target_frame, source_frame, msg_t, timeout=Duration(seconds = 0.3)
            ):
                transform = self.tf_buffer.lookup_transform(
                    target_frame, source_frame, rclpy.time.Time()
                )
                # self.get_logger().warning(
                #         'Transformed with rclpy.time')
            else:
                transform = self.tf_buffer.lookup_transform(
                    target_frame, source_frame, msg_t
                )
                # self.get_logger().warning(
                #         'Transformed with stamp')
        except Exception as e:
            self.get_logger().warning(
                        f'Could not transform from {source_frame} to {target_frame}: {e}')
            return None
        
        try:
            # Transform the point to the target frame
            transformed_pose_cov = do_transform_pose_with_covariance_stamped(pose_cov_stamped, transform)
            transformed_twist_cov = self.do_transform_twist_with_covariance_stamped(tw_cov_stamped, transform)

            # Adding ego_velocity in global_frame
            vx_glb = transformed_twist_cov.twist.twist.linear.x
            vy_glb = transformed_twist_cov.twist.twist.linear.y
            vz_glb = transformed_twist_cov.twist.twist.linear.z

            if self.ego_twist_glb is not None:
                ego_vx, ego_vy, ego_vz = self.ego_twist_glb
                vx_glb += ego_vx; vy_glb += ego_vy; vz_glb += ego_vz

            transformed_twist_cov.twist.twist.linear.x = vx_glb
            transformed_twist_cov.twist.twist.linear.y = vy_glb
            transformed_twist_cov.twist.twist.linear.z = vz_glb
            
            return transformed_pose_cov, transformed_twist_cov
        except Exception as e:
            self.get_logger().warning(
                f'Error transforming pose_cov and twist_cov from {source_frame} to {target_frame}: {e}')
            return None, None
        
    def do_transform_twist_with_covariance_stamped(self, twist: TwistWithCovarianceStamped, transform, ang_var: float = 1e6):
        """
        Perform Coordinate Transformation of TwistWithCovariance(only linear) based on transform
        Assumed Angular Variance since not estimated in Tracking
        Returns TwistWithCovarianceStamped based on transformation frame
        """

        # Rotate linear velocity
        lin_src = Vector3Stamped()
        lin_src.header = twist.header
        lin_src.vector = twist.twist.twist.linear
        lin_trg = do_transform_vector3(lin_src, transform)

        # Set angular velocity to zero(not estimated)
        ang_trg = Vector3Stamped()
        ang_trg.header = transform.header
        ang_trg.vector.x = 0.0
        ang_trg.vector.y = 0.0
        ang_trg.vector.z = 0.0

        # Build Covariance
        tw_cov = list(twist.twist.covariance)
        cov_src = [0.0] * 36

        # Fill Linear Variance
        cov_src[0]  = tw_cov[0];  cov_src[1]  = tw_cov[1];  cov_src[2]  = tw_cov[2]
        cov_src[6]  = tw_cov[6];  cov_src[7]  = tw_cov[7];  cov_src[8]  = tw_cov[8]
        cov_src[12] = tw_cov[12]; cov_src[13] = tw_cov[13]; cov_src[14] = tw_cov[14]
        # Fill Angular Variance
        cov_src[21] = ang_var; cov_src[28] = ang_var; cov_src[35] = ang_var

        cov_trg = transform_covariance(cov_src, transform)

        transformed_tw_cov_stamped = TwistWithCovarianceStamped()
        transformed_tw_cov_stamped.header = transform.header
        transformed_tw_cov_stamped.twist.twist.linear = lin_trg.vector
        transformed_tw_cov_stamped.twist.twist.angular = ang_trg.vector
        transformed_tw_cov_stamped.twist.covariance = cov_trg

        return transformed_tw_cov_stamped
    
    ############################## Localization of Cluster Centroids in Map Frame ##############################

    def loc_cluster_centroids(self, points, labels):
        """
        Compute cluster centroids and transform them to the car frame.
        """
        # Centroids in global frame
        centroids_car = [] # list of {"id": int, "stamp": Time, "pt": (x,y,z)}

        for cluster_label in sorted(set(labels)):
            if cluster_label == -1:
                continue
            cluster_points = points[labels == cluster_label]

            if len(cluster_points) == 0:
                continue

            # Compute centroid of the cluster in lidar_frame
            cent_x_lidar, cent_y_lidar = cluster_points.mean(axis=0)
            self.get_logger().info(f"Cluster {cluster_label} centroid in lidar_frame: ({cent_x_lidar}, {cent_y_lidar})")

            # Transform to global frame
            cent_car = self.transform_point_sr_tr_frame(cent_x_lidar, cent_y_lidar, None, self.lidar_stamp, self.car_lidar_frame, self.car_frame)

            if cent_car is None:
                continue

            # Centroid of the cluster in car frame
            cent_x_car = float(cent_car.point.x)
            cent_y_car = float(cent_car.point.y)
            cent_z_car = float(cent_car.point.z)
            # self.get_logger().info(f"Cluster {cluster_label} centroid in car_frame: ({cent_x_car}, {cent_y_car}, {cent_z_car})")

            centroids_car.append({
                "id": cluster_label,
                "pt": (cent_x_car, cent_y_car, cent_z_car)
            })
        # self.get_logger().info(f"No. of centroids in car before return in loc_cluster_centroids = {len(centroids_car)}")
        return centroids_car or None

    ############################## Classification of Tracks in Camera Intrinsic Frame ##############################

    def clas_tracks(self, track_in_car):
        """
        Classify each tracks based on the latest detections.
        """
        if self.current_detections is None:
            self.get_logger().info("No current detections available for classification")
            return "UNKNOWN"
        
        tr_x_car, tr_y_car, tr_z_car = track_in_car['kal_x_car'], track_in_car['kal_y_car'], track_in_car['kal_z_car']

        # Transform track to camera intrinsic frame
        track_cam = self.transform_point_sr_tr_frame(tr_x_car, tr_y_car, tr_z_car,
                                                        self.lidar_stamp,
                                                        self.car_frame, self.camera_frame)
        if track_cam is None:
            self.get_logger().info("No track_cam in clas_tracks()")
            return "UNKNOWN"
        
        # Classify based on the latest detections
        return self.classify_track(track_cam)
    
    def classify_track(self, tr_cam):
        """
        Given a track already transformed into the camera optical frame,
        project to pixel and match with the latest 2D detections.
        Returns a final label string (after remap) or None.
        """
        if self.current_detections is None or len(self.current_detections) == 0:
            return "UNKNOWN"

        # Project to pixel_coordinates
        pixel_coords = self.project_to_pixel(tr_cam)
        if pixel_coords is None:
            return None

        u, v = pixel_coords

        for detection in self.current_detections:
            cent_x = detection.bbox.center.position.x
            cent_y = detection.bbox.center.position.y
            width = detection.bbox.size_x
            height = detection.bbox.size_y

            # Check if pixel is within the bounding box
            x0 = cent_x - width /2
            x1 = cent_x + width /2
            y0 = cent_y - height /2
            y1 = cent_y + height /2

            if not (x0 <= u <= x1 and y0 <= v <= y1):
                continue

            # Extracting the raw class ID and remapping it
            raw_id = detection.results[0].hypothesis.class_id
            label_index = int(raw_id.encode('latin1')[0])
            remapped_id = self.remap.get(label_index, 0)
            class_name = self.custom_classes[remapped_id]
            return class_name
        
        return "UNKNOWN"  # If no match found, return UNKNOWN

    
    def project_to_pixel(self, tr_cam):
        """
        Project a camera-frame 3D point to image pixel using intrinsics.
        Expects tr_cam in the *camera optical* frame.
        Returns (u, v) ints, or None if intrinsics missing / behind camera.
        """
        if self.fx is None or self.fy is None or self.cx is None or self.cy is None:
            self.get_logger().info("Camera intrinsic parameters not available for classification")
            return None
        
        # Extract 3D coordinates
        x, y, z = float(tr_cam.point.x), float(tr_cam.point.y), float(tr_cam.point.z)

        # Check if point is behind the camera
        if z <= 0:
            self.get_logger().info("Point is behind the camera, cannot project to pixel")
            return None
        
        # Project to pixel coordinates (u, v)
        u = int((x * self.fx / z) + self.cx)
        v = int((y * self.fy / z) + self.cy)
        return u, v


def main(args=None):
    """
    Entry point for the Obst_Class_Loc_Se node.
    Initializes ROS 2, creates the node, and spins.
    """
    rclpy.init(args=args)
    node = Obst_Class_Loc_Se()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()