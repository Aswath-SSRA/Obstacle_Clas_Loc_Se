import os
import math
import rclpy
import yaml
import numpy as np
# import tf_transformations as tf_trans
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan , CameraInfo
from vision_msgs.msg import Detection2DArray
from sklearn.cluster import DBSCAN
from tf2_ros import Buffer, TransformListener
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PointStamped
from rclpy.duration import Duration
from tf2_geometry_msgs.tf2_geometry_msgs import do_transform_point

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
        
        # Publishers
        self.pub_roi_scan = self.create_publisher(
            LaserScan, "/roi_cam_scan", 10)
        
        #### TF LISTENER  PARAMETERS ####
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.lidar_frame = 'laser_frame'
        self.global_frame = 'map'
        self.camera_frame = 'camera_color_optical_frame'

        #### LIDAR PROCESSING PARAMETERS ####
        # ROI and range filtering
        self.roi_range_min = 0.3
        self.roi_range_max = 3.0
        self.roi_angle_min = math.radians(40)
        self.roi_angle_max = math.radians(80)

        # DBSCAN clustering parameters
        self.dbscan_eps = 0.15  # epsilon radius in meters
        self.dbscan_min_samples = 3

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
        
        # Camera intrinsic parameters
        self.fx = self.fy = self.cx = self.cy = None
        
    
    def lidar_callback(self, msg):

        # Extract ROI points with time
        points, roi_ranges, roi_intensities = self.extract_roi_points(msg)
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
        # self.loc_cluster_centroids(points, labels, msg)
        centroids_in_global = self.loc_cluster_centroids(points, labels, msg.header.stamp)

        if centroids_in_global is None:
            self.get_logger().info("No centroids found in global frame")
            return
        
        # Classify cluster centroids in camera intrinsic frame
        classified_centroids_glb = self.clas_cluster_centroids(centroids_in_global)

    def detection_callback(self, msg):
        # if self.fx is None:
        #     self.get_logger().info("Camera intrinsic parameters not available")
        #     return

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
        """Extract and filter points within ROI"""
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
        # self.latest_roi_indexes = (idx_min, idx_max)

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
            # with self.data_lock:
            #     self.latest_roi_obst_array = ObstDetArray()
            return None, [], []

        # Convert to Cartesian coordinates using valid indexes
        abs_idx = idx_min + valid_indexes
        angles  = angle_min + abs_idx * angle_increment
        x_val = roi_ranges[valid_indexes] * np.cos(angles)
        y_val = roi_ranges[valid_indexes] * np.sin(angles)
        points = np.vstack((x_val, y_val)).T
        # self.latest_valid_points = points

        return points, roi_ranges, roi_intensities
    
    def perform_clustering(self, points):
        """Perform DBSCAN clustering on points"""
        dbscan = DBSCAN(
            eps=self.dbscan_eps,
            min_samples=self.dbscan_min_samples)
        labels = dbscan.fit_predict(points) # Each point gets a cluster label

        n_clusters = len(set(labels)) - (1 if -1 in labels else 0) # counts unique clusters, excluding noise (-1)
        if n_clusters == 0:
            # self.current_frame_clusters.clear()
            # with self.data_lock:
            #     self.latest_roi_obst_array = ObstDetArray()
            return None, 0

        return labels, n_clusters
    
    def _publish_roi(self, msg, roi_ranges, roi_intensities):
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

    # ############# Transformation from Source to Target Frame using tf2_ros Listener ############

    # def tf_listen(self, source_frame, target_frame):
    # # def tf_listen(self):
    #     try:
    #         # Use latest available transform (Time=0)
    #         tf = self.tf_buffer.lookup_transform(
    #             target_frame,  # to_frame
    #             source_frame,  # from_frame
    #             rclpy.time.Time(),  # Use latest available transform
    #         )
    #         # return tf.transform.translation, self.quat_to_rot_mat(tf.transform.rotation)
    #         return tf
    #     except Exception as e:
    #         self.get_logger().info(
    #                     f'Could not transform {target_frame} to {source_frame}: {e}')
    #                     # f'Could not transform 7/laser_frame to map: {e}')
    #         # return None, None
    #         return None
    
    # def quat_to_rot_mat(self, quat):
    #     """Convert quaternion to rotation matrix"""
    #     mat4 = tf_trans.quaternion_matrix([quat.x, quat.y, quat.z, quat.w])
    #     return mat4[:3, :3]  # Return only the 3x3

    def transform_sr_tr_frame(self, x, y, z, stamp, source_frame, target_frame):
        """
        Transform centroid coordinates from source_frame to target_frame.
        Returns a PointStamped in the target frame.
        """

        # Create PointStamped in source frame
        point_stamped = PointStamped()
        point_stamped.header.stamp = stamp
        point_stamped.header.frame_id = source_frame
        point_stamped.point.x = float(x)
        point_stamped.point.y = float(y)
        point_stamped.point.z = float(z) if z is not None else 0.0  # Default to 0 if z is None

        t = rclpy.time.Time.from_msg(stamp)

        # Prefer stamped transform and fall back to latest if not available yet
        try:
            if hasattr(self.tf_buffer, "can_transform") and not self.tf_buffer.can_transform(
                target_frame, source_frame, t, timeout=Duration(seconds = 0.3)
            ):
                transform = self.tf_buffer.lookup_transform(
                    target_frame, source_frame, rclpy.time.Time()
                )
            else:
                transform = self.tf_buffer.lookup_transform(
                    target_frame, source_frame, t
                )
        except Exception as e:
            self.get_logger().info(
                        f'Could not transform {target_frame} to {source_frame}: {e}')
            return None
        
        try:
            # Transform the point to the target frame
            transformed_point = do_transform_point(point_stamped, transform)
            return transformed_point
        except Exception as e:
            self.get_logger().info(
                f'Error transforming point from {source_frame} to {target_frame}: {e}')
            return None

    ############################## Localization of Cluster Centroids in Map Frame ##############################

    # def loc_cluster_centroids(self, points, labels):
    #     """Compute centroids of clusters"""

    #     # Transformation info from lidar_frame to global_frame
    #     trans, rot_mat = self.tf_listen(self.lidar_frame, self.global_frame)
    #     if trans is None or rot_mat is None:
    #         self.get_logger().info("Failed to get transformation from lidar_frame to global_frame")
    #         return
        
    #     for cluster_label in set(labels):
    #         if cluster_label == -1: # Skip noise points
    #             continue
    #         cluster_points = points[labels == cluster_label]

    #         if len(cluster_points) == 0:
    #             continue

    #         # Compute centroid of the cluster in laser_frame
    #         cent_x_lidar, cent_y_lidar = cluster_points.mean(axis=0)

    #         self.get_logger().info(f"Cluster {cluster_label} centroid in lidar_frame: ({cent_x_lidar}, {cent_y_lidar})")

    #         # Transform to map frame
    #         cent_x_map, cent_y_map = self.transform_to_map_frame(
    #             cent_x_lidar, cent_y_lidar, trans, rot_mat
    #         )

    #         self.get_logger().info(f"Cluster {cluster_label} centroid in map_frame: ({cent_x_map}, {cent_y_map})")

    # def transform_to_map_frame(self, cent_x, cent_y, trans, rot_mat):
    #     """Transform centroid coordinates from lidar_frame to global_frame"""

    #     # Transform centroid coordinates
    #     cent_x_map = rot_mat[0, 0] * cent_x + rot_mat[0, 1] * cent_y + trans.x
    #     cent_y_map = rot_mat[1, 0] * cent_x + rot_mat[1, 1] * cent_y + trans.y

    #     # self.get_logger().info(f"Centroid in map frame: ({cent_x_map}, {cent_y_map})")
    #     return cent_x_map, cent_y_map

    def loc_cluster_centroids(self, points, labels, stamp):
        """
        Compute cluster centroids and transform them to the global frame.
        """
        # Centroids in global frame
        centroids_glb = [] # list of {"id": int, "stamp": Time, "pt": (x,y,z)}

        for cluster_label in sorted(set(labels)):
            if cluster_label == -1:
                continue
            cluster_points = points[labels == cluster_label]

            if len(cluster_points) == 0:
                continue

            # Compute centroid of the cluster in laser_frame
            cent_x_lidar, cent_y_lidar = cluster_points.mean(axis=0)
            self.get_logger().info(f"Cluster {cluster_label} centroid in lidar_frame: ({cent_x_lidar}, {cent_y_lidar})")

            # Transform to global frame
            cent_glb = self.transform_sr_tr_frame(cent_x_lidar, cent_y_lidar, None, stamp, self.lidar_frame, self.global_frame)

            if cent_glb is None:
                continue

            cent_x_glb, cent_y_glb, cent_z_glb = cent_glb.point.x, cent_glb.point.y, cent_glb.point.z
            self.get_logger().info(f"Cluster {cluster_label} centroid in global_frame: ({cent_x_glb}, {cent_y_glb}, {cent_z_glb})") 

            centroids_glb.append({
                "id": cluster_label,
                "stamp": stamp,
                "pt": (cent_x_glb, cent_y_glb, cent_z_glb)
            })
        # self.get_logger().info(f"No. of centroids in global before return in loc_cluster_centroids = {len(centroids_glb)}")
        return centroids_glb or None

    ############################## Classification of Cluster Centroids in Camera Intrinsic Frame ##############################

    def clas_cluster_centroids(self, cent_in_glb):
        """
        Classify each centroid based on the latest detections.
        """
        if self.current_detections is None:
            self.get_logger().info("No current detections available for classification")
            return None
        
        clas_cent_glb = []
        flag = 0
        for centroid in cent_in_glb:
            cent_x_glb, cent_y_glb, cent_z_glb = centroid["pt"]
            # stamp = centroid["stamp"]

            # Transform centroid to camera intrinsic frame
            # cent_cam = self.transform_sr_tr_frame(cent_x_glb, cent_y_glb, cent_z_glb, stamp, self.global_frame, self.camera_frame)
            cent_cam = self.transform_sr_tr_frame(cent_x_glb, cent_y_glb, cent_z_glb,
                                                  self.current_detections_stamp,
                                                  self.global_frame, self.camera_frame)

            if cent_cam is None:
                self.get_logger().info(f"No cent_cam in clas_cluster_centroids()")
                continue

            # Classify based on the latest detections
            classified_label = self.classify_centroid(cent_cam)

            if classified_label is not None:
                clas_cent_glb.append({
                    "id": centroid["id"],
                    # "stamp": stamp,
                    "stamp": self.current_detections_stamp,
                    "pt": (cent_x_glb, cent_y_glb, cent_z_glb),
                    "label": classified_label
                })

        
        if len(clas_cent_glb) == 0:
            self.get_logger().info(f"No centroids classified in clas_cluster_centroids()")
            return None
        for cl_cent_glb in clas_cent_glb:
            self.get_logger().info(f"Centroid {cl_cent_glb['id']} classified as {cl_cent_glb['label']}")
        
        return clas_cent_glb
    
    def classify_centroid(self, cent_cam):
        """
        Given a centroid already transformed into the camera optical frame,
        project to pixel and match with the latest 2D detections.
        Returns a final label string (after remap) or None.
        """
        # Project to pixel_coordinates
        pixel_coords = self.project_to_pixel(cent_cam)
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
            # idx = self.normalize_raw_id(raw_id)
            # if idx is None:
            #     return "UNKNOWN"
            # mapped = self.remap.get(idx, 0)  # default UNKNOWN (0)
            # class_name = self.custom_classes[mapped]
            # return class_name
        
        return "UNKNOWN"  # If no match found, return UNKNOWN

    
    def project_to_pixel(self, cent_cam):
        """
        Project a camera-frame 3D point to image pixel using intrinsics.
        Expects cent_cam in the *camera optical* frame.
        Returns (u, v) ints, or None if intrinsics missing / behind camera.
        """
        if self.fx is None or self.fy is None or self.cx is None or self.cy is None:
            self.get_logger().info("Camera intrinsic parameters not available for classification")
            return None
        
        # Extract 3D coordinates
        x, y, z = float(cent_cam.point.x), float(cent_cam.point.y), float(cent_cam.point.z)

        # Check if point is behind the camera
        if z <= 0:
            self.get_logger().info("Point is behind the camera, cannot project to pixel")
            return None
        
        # Project to pixel coordinates (u, v)
        u = int((x * self.fx / z) + self.cx)
        v = int((y * self.fy / z) + self.cy)
        return u, v
    
    # def normalize_raw_id(self, raw):
    #     # int already?
    #     if isinstance(raw, (int, np.integer)):
    #         idx = int(raw)
    #     else:
    #         s = str(raw) if raw is not None else ""
    #         try:
    #             idx = int(s)            # numeric string
    #         except ValueError:
    #             if len(s) == 1:         # single-byte like "\x07"
    #                 idx = ord(s)
    #             elif s in self.labels:  # label name from labels.txt
    #                 idx = self.labels.index(s)
    #             else:
    #                 return None
    #     return idx if 0 <= idx < len(self.labels) else None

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