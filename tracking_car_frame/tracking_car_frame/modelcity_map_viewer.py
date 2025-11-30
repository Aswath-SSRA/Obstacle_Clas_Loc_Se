import os
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from mot_msgs.msg import TrackArray
from ament_index_python.packages import get_package_share_directory

class ModelCityMapViewer(Node):
    def __init__(self):
        super().__init__("modelcity_map_viewer")
        self.get_logger().info("ModelCity Map Viewer node started")
        pkg_share = get_package_share_directory("tracking_car_frame")

        # Pixels correspond to 1 meter in map frame
        self.pixels_per_meter = self.declare_parameter(
            "pixels_per_meter", 129.0  # tunable param
        ).value

        self.origin_x_px = self.declare_parameter("origin_x_px", 7.5).value
        self.origin_y_px = self.declare_parameter("origin_y_px", 5.0).value

        # track timeout
        self.tracks_timeout_sec = self.declare_parameter(
            "tracks_timeout_sec", 1.0   # tunable param
        ).value

        # Load background map image
        map_path = os.path.join(pkg_share, "Modelcity_2025.png")

        self.base_map = cv2.imread(map_path, cv2.IMREAD_COLOR)
        if self.base_map is None:
            raise RuntimeError(f"Could not load map image at {map_path}")

        self.map_h, self.map_w = self.base_map.shape[:2]
        self.get_logger().info(f"Loaded map image {self.map_w}x{self.map_h}px")

        # State
        self.last_ego_odom = None
        self.last_tracks = []
        self.last_tracks_stamp = None 

        # Subscriptions
        self.sub_odom = self.create_subscription(
            Odometry, "/ego_odom", self.odom_callback, 10
        )
        self.sub_tracks = self.create_subscription(
            TrackArray, "/tracks", self.tracks_callback, 10
        )

        #Timer to refresh visualization
        self.timer = self.create_timer(0.1, self.timer_callback)

    def odom_callback(self, msg: Odometry):
        # Odometry data in map_frame
        self.last_ego_odom = msg

    def tracks_callback(self, msg: TrackArray):
        # TrackArray in map_frame
        self.last_tracks = msg.tracks
        self.last_tracks_stamp = self.get_clock().now() 

    def map_to_pixel(self, x_m: float, y_m: float):
        """
        Convert map-frame coordinates (meters, origin at bottom-left)
        to image pixel coordinates (origin at top-left).
        """
        px = int(x_m * self.pixels_per_meter + self.origin_x_px)

        # Flip Y because image y grows down while map y grows up
        py = int(self.map_h - (y_m * self.pixels_per_meter + self.origin_y_px))

        return px, py
    
    def draw_covariance_ellipse(self, img, mean_x_m, mean_y_m, cov_flat, color):
        """
        Draw a covariance ellipse for position (x,y) in map frame.

        cov_flat is the 36-element pose.covariance from nav_msgs/Odometry.
        We only use the x,y block:
            [ Pxx  Pxy ]
            [ Pyx  Pyy ]
        """
        if cov_flat is None or len(cov_flat) < 8:
            return

        # Extract 2x2 covariance in map frame
        Pxx = cov_flat[0]
        Pxy = cov_flat[1]
        Pyx = cov_flat[6]
        Pyy = cov_flat[7]

        cov_xy = np.array([[Pxx, Pxy],
                           [Pyx, Pyy]], dtype=float)

        # Guard against garbage / non-PD matrices
        try:
            vals, vecs = np.linalg.eigh(cov_xy)
        except np.linalg.LinAlgError:
            return

        # Clamp negative eigenvalues (numerical noise)
        vals = np.maximum(vals, 1e-9)

        # Sort largest first
        order = vals.argsort()[::-1]
        vals = vals[order]
        vecs = vecs[:, order]

        # n-sigma ellipse
        n_sigma = 2.0
        axis1_m = n_sigma * np.sqrt(vals[0])
        axis2_m = n_sigma * np.sqrt(vals[1])

        # Convert axes to pixels
        axis1_px = int(axis1_m * self.pixels_per_meter)
        axis2_px = int(axis2_m * self.pixels_per_meter)

        if axis1_px <= 0 or axis2_px <= 0:
            return

        # Orientation of major axis in map frame
        angle_rad = np.arctan2(vecs[1, 0], vecs[0, 0])
        angle_deg = np.degrees(angle_rad)

        # Due to the y-flip in map_to_pixel, flip angle sign
        angle_img_deg = -angle_deg

        # Center in pixels
        cx, cy = self.map_to_pixel(mean_x_m, mean_y_m)

        # Actually draw ellipse
        cv2.ellipse(
            img,
            (int(cx), int(cy)),
            (axis1_px, axis2_px),
            angle_img_deg,
            0,
            360,
            color,
            2,
            cv2.LINE_AA,
        )

    def timer_callback(self):
        """
        Periodically render the ego vehicle and recent tracks on the ModelCity map image
        """
        # Work on a copy so we don't overwrite the original image
        vis = self.base_map.copy()

        # Draw ego car
        if self.last_ego_odom is not None:
            ex = self.last_ego_odom.pose.pose.position.x
            ey = self.last_ego_odom.pose.pose.position.y

            car_px, car_py = self.map_to_pixel(ex, ey)

            # Only draw if on canvas
            if 0 <= car_px < self.map_w and 0 <= car_py < self.map_h:
                cv2.circle(vis, (car_px, car_py), 8, (255, 0, 0), -1)  # blue car
                cv2.putText(vis, "CAR", (car_px + 10, car_py - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1, cv2.LINE_AA)

        # Decide which tracks are "fresh" enough to draw
        tracks_to_draw = []
        if self.last_tracks_stamp is not None:
            age = (self.get_clock().now() - self.last_tracks_stamp).nanoseconds * 1e-9
            if age <= self.tracks_timeout_sec:
                tracks_to_draw = self.last_tracks
            # else: too old => treat as no tracks
        
        # Draw tracks 
        for tr in tracks_to_draw:
            tx = tr.kalman_odom_map.pose.pose.position.x
            ty = tr.kalman_odom_map.pose.pose.position.y

            px, py = self.map_to_pixel(tx, ty)

            if not (0 <= px < self.map_w and 0 <= py < self.map_h):
                continue

            # Color by state: green static, red dynamic
            if tr.obs_state.upper() == "STATIC":
                center_color = (0, 150, 0)       # green dot + text
                cov_color    = (200, 100, 200)     # violet ellipse
            else:
                center_color = (0, 0, 255)       # red dot + text
                cov_color    = (200, 100, 200)     # violet ellipse

            # Draw track center
            cv2.circle(vis, (px, py), 8, center_color, -1)

            # Draw covariance ellipse around the track
            pose_cov = tr.kalman_odom_map.pose.covariance
            self.draw_covariance_ellipse(vis, tx, ty, pose_cov, cov_color)

            # Label (id:class)
            label = f"{tr.track_id}:{tr.obs_classification}"
            cv2.putText(vis, label, (px + 8, py - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, center_color, 1, cv2.LINE_AA)

        # Show window 
        cv2.imshow("ModelCity Map Viewer(tracking_car_frame)", vis)
        cv2.waitKey(1)


def main(args=None):
    rclpy.init(args=args)
    node = ModelCityMapViewer()
    rclpy.spin(node)
    node.destroy_node()
    cv2.destroyAllWindows()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
