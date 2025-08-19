import math
import rclpy
import numpy as np
import tf_transformations as tf_trans
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan #, CameraInfo
# from vision_msgs.msg import Detection2DArray
from sklearn.cluster import DBSCAN
from tf2_ros import Buffer, TransformListener

class Obst_Class_Loc_Se(Node):
    def __init__(self):
        super().__init__("obst_class_loc_se")
        self.get_logger().info("Obstacle Classification, Localization and State Estimation node Started")

        # Subcriptions
        self.sub_scan = self.create_subscription(
            LaserScan,
            '/scan',
            self.lidar_callback,
            qos_profile_sensor_data
        )
        # self.sub_detections = self.create_subscription(
        #                         Detection2DArray, "/detectnet/detections",
        #                         self.detection_callback, 10)
        # self.sub_camera_info = self.create_subscription(
        #                         CameraInfo, "/camera/camera/color/camera_info",
        #                         self.camera_info_callback, 10)
        
        # Publishers
        self.pub_roi_scan = self.create_publisher(
            LaserScan, "/roi_cam_scan", 10)
        
        #### TF LISTENER  PARAMETERS ####
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.lidar_frame = '7/laser_frame'
        self.global_frame = 'map'
        self.camera_frame = 'camera_color_optical_frame'

        #### LIDAR PROCESSING PARAMETERS ####
        # ROI and range filtering
        self.roi_range_min = 0.3
        self.roi_range_max = 2.0
        self.roi_angle_min = math.radians(40)
        self.roi_angle_max = math.radians(80)

        # DBSCAN clustering parameters
        self.dbscan_eps = 0.15  # epsilon radius in meters
        self.dbscan_min_samples = 3
    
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

        self.loc_cluster_centroids(points, labels)

    # def detection_callback(self, msg):
    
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
        angles = self.roi_angle_min + valid_indexes * angle_increment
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

    ############# Transformation from Source to Target Frame using tf2_ros Listener ############

    def tf_listen(self, source_frame, target_frame):
    # def tf_listen(self):
        try:
            # Use latest available transform (Time=0)
            tf = self.tf_buffer.lookup_transform(
                target_frame,  # to_frame
                source_frame,  # from_frame
                rclpy.time.Time(),  # Use latest available transform
            )
            return tf.transform.translation, self.quat_to_rot_mat(tf.transform.rotation)
        except Exception as e:
            self.get_logger().info(
                        # f'Could not transform {target_frame} to {source_frame}: {e}')
                        f'Could not transform 7/laser_frame to map: {e}')
            return None, None
    
    def quat_to_rot_mat(self, quat):
        """Convert quaternion to rotation matrix"""
        mat4 = tf_trans.quaternion_matrix([quat.x, quat.y, quat.z, quat.w])
        return mat4[:3, :3]  # Return only the 3x3

    ############################## Localization of Cluster Centroids in Map Frame ##############################

    def loc_cluster_centroids(self, points, labels):
        """Compute centroids of clusters"""

        # Transformation info from lidar_frame to global_frame
        trans, rot_mat = self.tf_listen(self.lidar_frame, self.global_frame)
        if trans is None or rot_mat is None:
            self.get_logger().info("Failed to get transformation from lidar_frame to global_frame")
            return
        
        for cluster_label in set(labels):
            if cluster_label == -1: # Skip noise points
                continue
            cluster_points = points[labels == cluster_label]

            if len(cluster_points) == 0:
                continue

            # Compute centroid of the cluster in laser_frame
            cent_x_lidar, cent_y_lidar = cluster_points.mean(axis=0)

            self.get_logger().info(f"Cluster {cluster_label} centroid in lidar_frame: ({cent_x_lidar}, {cent_y_lidar})")

            # Transform to map frame
            cent_x_map, cent_y_map = self.transform_to_map_frame(
                cent_x_lidar, cent_y_lidar, trans, rot_mat
            )

            self.get_logger().info(f"Cluster {cluster_label} centroid in map_frame: ({cent_x_map}, {cent_y_map})")

    def transform_to_map_frame(self, cent_x, cent_y, trans, rot_mat):
        """Transform centroid coordinates from lidar_frame to global_frame"""

        # Transform centroid coordinates
        cent_x_map = rot_mat[0, 0] * cent_x + rot_mat[0, 1] * cent_y + trans.x
        cent_y_map = rot_mat[1, 0] * cent_x + rot_mat[1, 1] * cent_y + trans.y

        # self.get_logger().info(f"Centroid in map frame: ({cent_x_map}, {cent_y_map})")
        return cent_x_map, cent_y_map
    
    ############################## Classification of Cluster Centroids in Camera Intrinsic Frame ##############################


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