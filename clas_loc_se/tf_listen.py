#!/usr/bin/env python3

import math
import rclpy
from rclpy.node import Node
from tf2_ros import Buffer, TransformListener
from geometry_msgs.msg import PointStamped
from tf_transformations import euler_from_quaternion
from tf2_geometry_msgs.tf2_geometry_msgs import do_transform_point
import numpy as np
import tf_transformations as tf_trans
from rclpy.duration import Duration
from rclpy.qos import QoSProfile, QoSDurabilityPolicy, ReliabilityPolicy, HistoryPolicy
from visualization_msgs.msg import Marker


class TFListener(Node):
    def __init__(self):
        super().__init__('tf_listener')
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.timer = self.create_timer(1.0, self.on_timer)

        # laser_frame to map
        # self.source_frame = 'laser_frame'
        # self.target_frame = 'map'
        # map to laser_frame
        self.source_frame = 'map'
        self.target_frame = 'laser_frame'

        #Point Marker
        qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,  # “latched” so RViz sees last marker
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.pub_mark_point = self.create_publisher(Marker, '/point_marker', qos)

    def on_timer(self):
        try:
            # Use latest available transform (Time=0)
            transform = self.tf_buffer.lookup_transform(
                self.target_frame,  # target frame
                self.source_frame, # source frame
                rclpy.time.Time()  # get the latest available transform
            )
            roll, pitch, yaw = euler_from_quaternion([
                transform.transform.rotation.x,
                transform.transform.rotation.y,
                transform.transform.rotation.z,
                transform.transform.rotation.w
            ])
            self.get_logger().info(
                f"Translation: x={transform.transform.translation.x:.2f}, "
                f"y={transform.transform.translation.y:.2f}, "
                f"z={transform.transform.translation.z:.2f} \n "
                f"Rotation (rpy): roll={roll:.2f}, pitch={pitch:.2f}, yaw={yaw:.2f} \n"
                f"Rotation (degrees): roll={math.degrees(roll):.2f}, "
                f"pitch={math.degrees(pitch):.2f}, yaw={math.degrees(yaw):.2f}"
            )

            self.point_to_transform(transform)

        except Exception as e:
            self.get_logger().warn(f"Could not get transform: {e}")
        
    def point_to_transform(self, transform):
        p_src = PointStamped()
        p_src.header.frame_id = self.source_frame
        p_src.header.stamp = transform.header.stamp
        # Point in laser_frame ==> laser_frame to map
        # p_src.point.x, p_src.point.y, p_src.point.z = 0.288, 0.427, 0.0
        # Point in map ==> map to laser_frame
        p_src.point.x, p_src.point.y, p_src.point.z = 3.0, 4.5, 0.0

        self.get_logger().info(f"[O] Point in {self.source_frame}: x={p_src.point.x:.2f}, y={p_src.point.y:.2f}, z={p_src.point.z:.2f}")
        # Publish Source Frame Point
        self.mark_point(p_src, 0.0, 0.8, 1.0, 1.0) # Blue color


        # Option A : With do_transform_point function
        self.get_logger().info("[A] with do_transform_point function")
        pt_in_tr_a = do_transform_point(p_src, transform)
        self.get_logger().info(f"[A] Point in {self.target_frame}: x={pt_in_tr_a.point.x:.2f}, y={pt_in_tr_a.point.y:.2f}, z={pt_in_tr_a.point.z:.2f}")


        # Option B : Manual computation of transformed point
        self.get_logger().info("[B] Manual computation of transformed point: wit yaw only")

        tx = transform.transform.translation.x
        ty = transform.transform.translation.y
        tz = transform.transform.translation.z
        qx = transform.transform.rotation.x
        qy = transform.transform.rotation.y
        qz = transform.transform.rotation.z
        qw = transform.transform.rotation.w
        roll, pitch, yaw = euler_from_quaternion([qx, qy, qz, qw])

        point_mat = np.array([p_src.point.x, p_src.point.y, p_src.point.z])
        rot_mat = np.array([[math.cos(yaw), -math.sin(yaw), 0],
                     [math.sin(yaw),  math.cos(yaw), 0],
                     [0,               0,            1]])
        
        trans_mat = np.array([tx, ty, tz])

        pt_in_tr_b = rot_mat @ point_mat + trans_mat

        self.get_logger().info(f"[B] Point in {self.target_frame}(manual): x={pt_in_tr_b[0]:.2f}, y={pt_in_tr_b[1]:.2f}, z={pt_in_tr_b[2]:.2f}")


        # Option C : Manual computation of transformed point with tf_transformations
        self.get_logger().info("[C] Manual computation of transformed point: tf_transformations")

        R = tf_trans.quaternion_matrix([qx, qy, qz, qw])[:3, :3] # 3x3 rotation from quaternion

        pt_in_tr_c = R @ point_mat + trans_mat

        self.get_logger().info(f"[C] Point in {self.target_frame} (manual 2): x={pt_in_tr_c[0]:.2f}, y={pt_in_tr_c[1]:.2f}, z={pt_in_tr_c[2]:.2f}")


        # Option D : Let the buffer transform the message directly
        self.get_logger().info("[D] Direct transform with buffer")
        pt_in_tr_d = self.tf_buffer.transform(
            p_src, self.target_frame, timeout=Duration(seconds=0.5)
        )
        self.get_logger().info(
                f"[D] {self.source_frame} → {self.target_frame}: "
                f"({pt_in_tr_d.point.x:.3f},{pt_in_tr_d.point.y:.3f},{pt_in_tr_d.point.z:.3f})"
        )

        # Publish Target Frame Point
        valid_point = pt_in_tr_d
        p_tr = PointStamped()
        p_tr.header.frame_id = self.target_frame
        p_tr.header.stamp = transform.header.stamp
        p_tr.point.x, p_tr.point.y, p_tr.point.z = valid_point.point.x, valid_point.point.y, valid_point.point.z

        self.mark_point(p_tr, 1.0, 0.2, 0.2, 1.0) # Red color
    
    def mark_point(self, point, r, g, b, a):
        m = Marker()
        m.type = Marker.SPHERE
        m.header.frame_id = point.header.frame_id
        m.header.stamp = point.header.stamp
        m.ns = "Point in "+ point.header.frame_id

        m.pose.position.x = point.point.x
        m.pose.position.y = point.point.y
        m.pose.position.z = point.point.z
        m.pose.orientation.w = 1.0

        m.scale.x = m.scale.y = m.scale.z = 0.03

        m.color.r, m.color.g, m.color.b, m.color.a = r, g, b, a

        # If the frame moves (e.g., laser on a vehicle), keep the marker “locked” to that frame:
        m.frame_locked = True

        self.pub_mark_point.publish(m)


def main(args=None):
    rclpy.init(args=args)
    node = TFListener()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    rclpy.shutdown()

if __name__ == '__main__':
    main()