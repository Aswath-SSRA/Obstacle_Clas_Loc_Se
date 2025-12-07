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
from vision_msgs.msg import Detection2DArray, BoundingBox2D
from sklearn.cluster import DBSCAN
from tf2_ros import Buffer, TransformListener
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PointStamped
from tf2_geometry_msgs.tf2_geometry_msgs import do_transform_point
from tracking_map_frame.gnn_tracking_state_estimation import GNNMultiTracker3DinMapFrame
from mot_msgs.msg import TrackArray, Track
from typing import Optional, Tuple

class Obst_Class_Loc_Se(Node):
    def __init__(self):
        super().__init__("obst_class_loc_se")
        self.get_logger().info("Obstacle Classification, Localization and State Estimation node Started")
        pkg_share = get_package_share_directory('tracking_map_frame')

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
        
        # Publishers
        self.pub_roi_scan = self.create_publisher(
            LaserScan, "/roi_cam_scan", 10)
        self.pub_tracks = self.create_publisher(
            TrackArray, "/tracks", 10)
        
        #### TF LISTENER  PARAMETERS ####
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.car_lidar_frame = '7/laser_frame'
        self.map_frame = 'map'
        self.camera_frame = 'camera_color_optical_frame'

        #### LIDAR PROCESSING PARAMETERS ####
        # ROI and range filtering
        self.roi_range_min = 0.3
        self.roi_range_max = 2.5
        """Based on Extrinsic Calibration of yaw offset(in degs) of -60 in
        car_description => publish_model.launch.py file for CAR ID = 7"""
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
        self.current_detections_stamp = None
        label_file_path = os.path.join(pkg_share, 'labels.txt')
        with open(label_file_path, 'r') as f:
            self.labels = [line.strip() for line in f.readlines()]

        remap_yaml_path = os.path.join(pkg_share, 'class_remapping.yaml')
        with open(remap_yaml_path, 'r') as f:
            remap_data = yaml.safe_load(f)
            self.remap = remap_data['remap']
            self.custom_classes = remap_data['custom_classes']

        #### GNN TRACKING and STATE ESTIMATION PARAMETERS ####
        self.tracker = GNNMultiTracker3DinMapFrame()
        
        # Camera intrinsic parameters
        self.fx = self.fy = self.cx = self.cy = None

    def lidar_callback(self, msg:LaserScan):
        """
        Process one LiDAR scan: extract ROI points, cluster in map frame, update & classify tracks, then publish the current TrackArray in map frame
        """
        # Computing the time difference(dt) using the header stamp
        self.lidar_stamp = msg.header.stamp
        # Listen to all transformation required for this pipeline
        trans_lid2map, trans_map2cam = self.listen_transformations()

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
        
        # Localize cluster centroids in map frame
        if trans_lid2map is None:
            return
        centroids_in_map = self.loc_cluster_centroids(points, labels, trans_lid2map)

        if centroids_in_map is None:
            self.get_logger().info("No centroids found in map frame")
            return
        
        # Combine all current measurement data of the current frame
        current_meas = []
        for cent_map in centroids_in_map:
            current_meas.append(cent_map['pt'])

        # Tracking, State Estimation and Classification
        self.tracker.update_dt(dt)
        tracks = self.tracker.main_track_processor(current_meas)
        for tr in tracks:
            # Performs obstacle classification of the track
            if trans_map2cam is None:
                continue
            track_class_name, track_bbox = self.clas_tracks(tr, trans_map2cam)
            tr['class_name'] = track_class_name
            tr['bbox'] = track_bbox

            def fmt(v):
                return f"{v:.4f}" if isinstance(v, (float, int)) else None
            
            self.get_logger().info(f"\ntrack_id={tr['track_id']:2d} "
                                   f"CLASS = {tr['class_name']}  "
                                   f"state={tr['state']:<7}  "
                                   f"({'CONF' if tr['confirmed'] else 'TENT'}) "
                                   f"misses={tr['misses']}\n"
                                   f"  meas=({fmt(tr['meas_x'])}, {fmt(tr['meas_y'])}, {fmt(tr['meas_z'])})\n"
                                   f"  kal= ({tr['kal_x']:.4f}, {tr['kal_y']:.4f}, {tr['kal_z']:.4f})  "
                                   f"vel=({tr['kal_vx']:.4f}, {tr['kal_vy']:.4f}, {tr['kal_vz']:.4f})  "
                                   )
        # Publish tracks in the current frame
        self._publish_tracks(tracks)
        

    def detection_callback(self, msg):
        """
        Callback to receive the latest Detectnet information
        """
        self.current_detections = msg.detections
        self.current_detections_stamp = msg.header.stamp
    
    def camera_info_callback(self, msg):
        """
        Callback to extract camera intrinsic parameters
        """
        self.fx = msg.k[0]
        self.fy = msg.k[4]
        self.cx = msg.k[2]
        self.cy = msg.k[5]
    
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
        tr_array.header.frame_id = self.map_frame
        tr_array.no_of_tracks = len(tracks)
        for track in tracks:
            tr = Track()
            tr.track_id = track['track_id']
            tr.obs_classification = str(track['class_name'])
            bbox = track.get('bbox', None)
            if bbox is not None:
                tr.obs_bbox = bbox
            else:
                # explicitly clear any bbox
                tr.obs_bbox.size_x = 0.0
                tr.obs_bbox.size_y = 0.0
            tr.obs_state = str(track['state'])

            tr.raw_meas_map.x = float(track['meas_x']) if track['meas_x'] is not None else float('nan')
            tr.raw_meas_map.y = float(track['meas_y']) if track['meas_y'] is not None else float('nan')
            tr.raw_meas_map.z = float(track['meas_z']) if track['meas_z'] is not None else float('nan')

            tr.kalman_odom_map.header.stamp = self.lidar_stamp
            tr.kalman_odom_map.header.frame_id = self.map_frame
            tr.kalman_odom_map.child_frame_id = f"Track_{track['track_id']}"

            kal_position = tr.kalman_odom_map.pose.pose.position
            kal_position.x = track['kal_x']
            kal_position.y = track['kal_y']
            kal_position.z = track['kal_z']

            kal_orient = tr.kalman_odom_map.pose.pose.orientation
            kal_orient.x = kal_orient.y = kal_orient.z = 0.0
            kal_orient.w = 1.0

            kal_tw_linear = tr.kalman_odom_map.twist.twist.linear
            kal_tw_linear.x = track['kal_vx']
            kal_tw_linear.y = track['kal_vy']
            kal_tw_linear.z = track['kal_vz']

            pose_cov = tr.kalman_odom_map.pose.covariance
            pose_cov[:] = [0.0]*36
            pose_cov[0] = track['Pxx']; pose_cov[1] = track['Pxy']; pose_cov[2] = track['Pxz']
            pose_cov[6] = track['Pyx']; pose_cov[7] = track['Pyy']; pose_cov[8] = track['Pyz']
            pose_cov[12] = track['Pzx']; pose_cov[13] = track['Pzy']; pose_cov[14] = track['Pzz']

            twist_cov = tr.kalman_odom_map.twist.covariance
            twist_cov[:] = [0.0]*36
            twist_cov[0] = track['Vxx']; twist_cov[1] = track['Vxy']; twist_cov[2] = track['Vxz']
            twist_cov[6] = track['Vyx']; twist_cov[7] = track['Vyy']; twist_cov[8] = track['Vyz']
            twist_cov[12] = track['Vzx']; twist_cov[13] = track['Vzy']; twist_cov[14] = track['Vzz']

            tr_array.tracks.append(tr)
        
        self.pub_tracks.publish(tr_array)

    ############################## Transformation from Source to Target Frame using tf2_ros Listener ##############################

    def listen_transformations(self):
        """
        Listens to all transformations required in lidar_callback
        """
        trans_lid2map = trans_map2cam  = None
        # Transformation from Car_Lidar_Frame to Map_Frame
        try:
            trans_lid2map = self.tf_buffer.lookup_transform(self.map_frame, self.car_lidar_frame, rclpy.time.Time())
        except Exception as e:
            self.get_logger().warning(
                        f'No transformation from {self.car_lidar_frame} to {self.map_frame}: {e}')
        
        # Transformation from Map_Frame to Camera_Frame
        try:
            trans_map2cam = self.tf_buffer.lookup_transform(self.camera_frame, self.map_frame, rclpy.time.Time())
        except Exception as e:
            self.get_logger().warning(
                        f'No transformation from {self.map_frame} to {self.camera_frame}: {e}')

        return trans_lid2map, trans_map2cam

    def transform_point(self, x, y, z, source_frame, transform):
        """
        Performs Coordinate Transformation from source_frame to target_frame.
        Returns a PointStamped in the target frame.
        """

        # Create PointStamped in source frame
        point_stamped = PointStamped()
        point_stamped.header.stamp = transform.header.stamp
        point_stamped.header.frame_id = source_frame
        point_stamped.point.x = float(x)
        point_stamped.point.y = float(y)
        point_stamped.point.z = float(z) if z is not None else 0.0  # Default to 0 if z is None

        transformed_point = do_transform_point(point_stamped, transform)
        return transformed_point

    ############################## Localization of Cluster Centroids in Map Frame ##############################

    def loc_cluster_centroids(self, points, labels, transform):
        """
        Compute cluster centroids and transform them to the map frame.
        """
        # Centroids in map frame
        centroids_map = [] # list of {"id": int, "pt": (x,y,z)}

        for cluster_label in sorted(set(labels)):
            if cluster_label == -1:
                continue
            cluster_points = points[labels == cluster_label]

            if len(cluster_points) == 0:
                continue

            # Compute centroid of the cluster in laser_frame
            cent_x_lidar, cent_y_lidar = cluster_points.mean(axis=0)
            self.get_logger().info(f"Cluster {cluster_label} centroid in lidar_frame: ({cent_x_lidar}, {cent_y_lidar})")

            # Transform to map frame
            cent_map = self.transform_point(cent_x_lidar, cent_y_lidar, None, self.car_lidar_frame, transform)

            if cent_map is None:
                continue

            # Centroid of the cluster in map frame
            cent_x_map = float(cent_map.point.x)
            cent_y_map = float(cent_map.point.y)
            cent_z_map = float(cent_map.point.z)

            # Edge cause: ignore unwanted measurements according to map frame
            if cent_x_map < 0 or cent_y_map < 0:
                self.get_logger().info(f"Cluster {cluster_label} centroid in map_frame: ({cent_x_map}, {cent_y_map}) ignored")
                continue
            # self.get_logger().info(f"Cluster {cluster_label} centroid in map_frame: ({cent_x_map}, {cent_y_map}, {cent_z_map})")

            centroids_map.append({
                "id": cluster_label,
                "pt": (cent_x_map, cent_y_map, cent_z_map)
            })
        # self.get_logger().info(f"No. of centroids in map before return in loc_cluster_centroids = {len(centroids_map)}")
        return centroids_map or None

    ############################## Classification of Tracks in Camera Intrinsic Frame ##############################

    def clas_tracks(self, track_in_map, transform)-> Tuple[str, Optional[BoundingBox2D]]:
        """
        Classify each tracks based on the latest detections.
        """
        if self.current_detections is None:
            self.get_logger().info("No current detections available for classification")
            return "UNKNOWN", None
        
        if self.current_detections_stamp is not None:
            # Crude age check, 0.3 s tolerance
            dt = (self.lidar_stamp.sec - self.current_detections_stamp.sec) + \
                (self.lidar_stamp.nanosec - self.current_detections_stamp.nanosec) * 1e-9
            if abs(dt) > 0.3:
                self.get_logger().info(f"Detections too old (dt={dt:.3f}s), skipping classification")
                return "UNKNOWN", None
        
        tr_x_map, tr_y_map, tr_z_map = track_in_map['kal_x'], track_in_map['kal_y'], track_in_map['kal_z']

        # Transform track to camera intrinsic frame
        track_cam = self.transform_point(tr_x_map, tr_y_map, tr_z_map,
                                                        self.map_frame, transform)
        if track_cam is None:
            self.get_logger().info("No track_cam in clas_tracks()")
            return "UNKNOWN", None
        
        # Classify based on the latest detections
        return self.classify_track(track_cam)
    
    def classify_track(self, tr_cam)-> Tuple[str, Optional[BoundingBox2D]]:
        """
        Given a track already transformed into the camera optical frame,
        project to pixel and match with the latest 2D detections.
        Returns a final label string (after remap) or None.
        """
        if self.current_detections is None or len(self.current_detections) == 0:
            return "UNKNOWN", None

        # Project to pixel_coordinates
        pixel_coords = self.project_to_pixel(tr_cam)
        if pixel_coords is None:
            return "UNKNOWN", None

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
            return class_name, detection.bbox
        
        return "UNKNOWN", None  # If no match found, return UNKNOWN with no bbox

    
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
